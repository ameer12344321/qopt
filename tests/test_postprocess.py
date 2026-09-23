"""Postprocess honesty-layer tests (SPEC section 11 ``test_postprocess`` row).

Feasible-first pick; violation ranking by magnitude (never energy); every
repair family on hand-built infeasible samples; a repair that fixes one_hot
but breaks linear_le is rejected; the baseline is gated by the audit; the
baseline swaps in when feasibly better; the certificate downgrades to
``heuristic`` on an uncertified penalty and when the backend hint says
"optimal" but the sample is infeasible; the maximize golden (portfolio);
the tamper test (energies / norm_scale / offset corrupted -> no reported
number changes); slack bits never affect feasibility; certificate/gap math.
"""

from __future__ import annotations

import copy
import json
import math
from fractions import Fraction
from typing import Any, Optional

import pytest

from app.compiler import VariableMap, compile_ir
from app.config import Settings
from app.ir.model import (
    IR,
    Constraint,
    DecodeSpec,
    LinearTerm,
    Objective,
    QuadraticTerm,
    Variable,
)
from app.ir.validate import normalize_sense, validate_ir
from app.postprocess import (
    PostprocessResult,
    audit,
    decode_samples,
    enumerate_ir_space,
    postprocess,
    repair_candidate,
    run_baseline,
)
from app.postprocess import baseline as baseline_module
from app.solvers import AnnealerBackend, ExactBackend, SolveParams, SolveResult
from app.templates import get_template

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def S(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


#: enumeration disabled -> the template / generic baseline path and certificate rule (a)
NO_ENUM = S(exact_max_vars=0)


def build_ir(
    names: list[str],
    linear: Optional[dict[str, float]] = None,
    quadratic: Optional[list[tuple[str, str, float]]] = None,
    constraints: Optional[list[Constraint]] = None,
    *,
    sense: str = "minimize",
    shape: str = "selection",
    constant: float = 0.0,
) -> IR:
    """Hand-built IR (lint bypassed on purpose so contradictory constraints
    can be modelled), sense-normalized like the pipeline does."""
    ir = IR(
        problem_type="generic",
        sense=sense,
        variables=[Variable(name=n, meaning=n) for n in names],
        objective=Objective(
            linear=[LinearTerm(var=v, coef=c) for v, c in (linear or {}).items()],
            quadratic=[QuadraticTerm(var_a=a, var_b=b, coef=c) for a, b, c in (quadratic or [])],
            constant=constant,
        ),
        constraints=list(constraints or []),
        decode_spec=DecodeSpec(shape=shape),
    )
    return normalize_sense(ir)


def le(label: str, terms: dict[str, float], rhs: float) -> Constraint:
    return Constraint(label=label, type="linear_le", terms=[LinearTerm(var=v, coef=c) for v, c in terms.items()], rhs=rhs)


def ge(label: str, terms: dict[str, float], rhs: float) -> Constraint:
    return Constraint(label=label, type="linear_ge", terms=[LinearTerm(var=v, coef=c) for v, c in terms.items()], rhs=rhs)


def eq(label: str, terms: dict[str, float], rhs: float) -> Constraint:
    return Constraint(label=label, type="linear_eq", terms=[LinearTerm(var=v, coef=c) for v, c in terms.items()], rhs=rhs)


def one_hot(label: str, group: list[str]) -> Constraint:
    return Constraint(label=label, type="one_hot", group=group)


def exactly_k(label: str, group: list[str], k: int) -> Constraint:
    return Constraint(label=label, type="exactly_k", group=group, k=k)


class FakeCompiled:
    """The slice of ``CompiledModel`` postprocess reads, for hand-built IRs."""

    def __init__(self, ir: IR, *, certified: bool = True) -> None:
        self.variable_map = VariableMap([v.name for v in ir.variables])
        self.verification = {"separation_certified": certified, "constraints_certified": certified}
        self.penalty_report = [
            {"constraint": c.label, "type": c.type, "M": 1.0, "method": "fake", "scale_d": 1,
             "separation_certified": certified, "margin": None, "slack_bits": 0}
            for c in ir.constraints
        ]
        self.snap_max_denom = 10**6
        self.norm_scale = 1.0
        self.offset = 0.0
        self.n_binary_vars = len(ir.variables)


def bits(ir: IR, on: list[str]) -> dict[str, int]:
    return {v.name: (1 if v.name in on else 0) for v in ir.variables}


def solve_result(samples: list[tuple[dict[str, int], float]], *, backend: str = "exact", hint: str = "heuristic") -> SolveResult:
    rows = [(dict(b), float(e), 1) for b, e in samples]
    energies = [e for _, e in samples]
    return SolveResult(samples=rows, best_energy=min(energies) if energies else 0.0, wall_ms=0,
                       backend=backend, params_used={}, certificate_hint=hint)


class StubTemplate:
    """Minimal template double: decode/kpis generic, baseline scripted."""

    id = "stub"

    def __init__(self, baseline: Optional[dict[str, int]] = None, method: str = "stub_greedy", hint=None) -> None:
        self._baseline = baseline
        self._method = method
        self._hint = hint
        self.baseline_calls = 0
        self.hint_calls: list[dict] = []

    def decode(self, assignments: dict[str, int], data: Any) -> dict:
        return {"selected": [k for k, v in assignments.items() if v == 1], "assignments": dict(assignments)}

    def kpis(self, domain: dict, data: Any) -> dict:
        return {"n_selected": len(domain["selected"])}

    def baseline(self, data: Any, budget_s: float, seed: Optional[int]) -> tuple[dict, str]:
        self.baseline_calls += 1
        if self._baseline is None:
            raise RuntimeError("no baseline available")
        return dict(self._baseline), self._method

    def repair_hint(self, ir: IR, assignments: dict[str, int], violation: dict) -> Optional[dict]:
        self.hint_calls.append(dict(violation))
        return self._hint(ir, assignments, violation) if self._hint else None


def strip_timings(d: dict) -> dict:
    out = copy.deepcopy(d)
    out.pop("timings", None)
    return out


# The recurring hand-built instance: 0/1 knapsack, maximize 3a + 4b + 5c
# subject to 2a + 3b + 4c <= 5.  Optimum {a, b} = 7 (weight 5).
def knap_ir() -> IR:
    return build_ir(["a", "b", "c"], {"a": 3, "b": 4, "c": 5},
                    constraints=[le("cap", {"a": 2, "b": 3, "c": 4}, 5)], sense="maximize")


# Real template instances (also used by tests/test_templates.py)
KNAPSACK_TOY = {
    "items": [
        {"name": "Anchor", "weight": 2, "value": 3},
        {"name": "Bolt", "weight": 3, "value": 4},
        {"name": "Cable", "weight": 4, "value": 5},
        {"name": "Drum", "weight": 5, "value": 6},
    ],
    "capacity": 5,
}
PORTFOLIO_TOY = {
    "assets": [
        {"name": "Alpha Fund", "expected_return": 0.10},
        {"name": "Beta Fund", "expected_return": 0.05},
        {"name": "Gamma Fund", "expected_return": 0.12},
    ],
    "covariance": [[0.04, 0.01, 0.02], [0.01, 0.01, 0.0], [0.02, 0.0, 0.09]],
    "budget_k": 2,
    "risk_aversion": 0.5,
}
TSP_TOY = {
    "cities": ["Alpha", "Bravo", "Charlie", "Delta"],
    "distance_matrix": [[0, 10, 15, 20], [10, 0, 35, 25], [15, 35, 0, 30], [20, 25, 30, 0]],
}


def template_round_trip(template_id: str, data: dict, *, backend=None, settings=None, seed: int = 7):
    template = get_template(template_id)
    ir = validate_ir(template.build_ir(data))
    settings = settings or S()
    compiled = compile_ir(ir, settings=settings)
    backend = backend or ExactBackend()
    sr = backend.solve(compiled.bqm, SolveParams(seed=seed, constrained=bool(ir.constraints)))
    res = postprocess(ir, compiled, sr, template=template, data=data, budget_s=10.0, seed=seed, settings=settings)
    return template, ir, compiled, sr, res


# ---------------------------------------------------------------------------
# entry point shape
# ---------------------------------------------------------------------------


def test_entry_point_shape_and_json():
    ir = knap_ir()
    sr = solve_result([(bits(ir, ["a", "b"]), -7.0)])
    res = postprocess(ir, FakeCompiled(ir), sr, budget_s=1.0, seed=0, settings=S())
    assert isinstance(res, PostprocessResult)
    d = res.to_dict()
    assert set(d) == {"solution", "objective_value", "kpis", "quality", "warnings", "timings"}
    assert set(d["solution"]) == {"domain", "assignments", "source", "produced_by", "feasible", "violations",
                                  "checks", "repair_applied", "repair_log"}
    # who produced the answer, in words: the backend that ran, since its own answer is returned
    assert d["solution"]["source"] == "solver" and d["solution"]["produced_by"] == "exact QUBO enumeration"
    # every original constraint is listed with the lhs the answer achieves
    assert [c["label"] for c in d["solution"]["checks"]] == [c.label for c in ir.constraints]
    assert all(set(c) == {"label", "type", "relation", "lhs", "rhs", "slack", "satisfied"}
               for c in d["solution"]["checks"])
    assert d["solution"]["feasible"] is all(c["satisfied"] for c in d["solution"]["checks"])
    assert set(d["quality"]) == {"certificate", "baseline_method", "baseline_objective", "baseline_wall_ms", "gap_vs_baseline",
                                 "gap_vs_baseline_pct", "optimal_objective", "baseline_feasible", "solver_feasible",
                                 # the exact classical reference (none handed in here) and the QUBO path's own answer
                                 "reference", "gap_vs_exact", "gap_vs_exact_pct", "optimality_gap_bound",
                                 "optimality_gap_bound_pct", "solver_objective", "solver_gap_vs_exact",
                                 "solver_gap_vs_exact_pct", "solver_gap_vs_baseline", "solver_gap_vs_baseline_pct"}
    assert d["quality"]["reference"] == {"method": None, "status": "skipped", "objective": None, "bound": None,
                                         "time_s": None, "reason": "no exact reference was run for this result"}
    assert all(d["quality"][k] is None for k in ("gap_vs_exact", "gap_vs_exact_pct", "optimality_gap_bound",
                                                 "optimality_gap_bound_pct", "solver_gap_vs_exact",
                                                 "solver_gap_vs_exact_pct"))
    assert d["quality"]["solver_objective"] == 7.0  # the solver's own answer, original sense
    # ... against the classical baseline (the enumeration's 7): positive = worse, 0 = equal
    assert (d["quality"]["baseline_objective"], d["quality"]["solver_gap_vs_baseline"],
            d["quality"]["solver_gap_vs_baseline_pct"]) == (7.0, 0.0, 0.0)
    assert set(d["timings"]) == {"baseline_wall_ms", "postprocess_wall_ms"}
    assert set(d["kpis"]["baseline_comparison"]) == {"baseline_objective", "solution_objective", "improvement_pct"}
    assert d["solution"]["domain"] == {"selected": ["a", "b"], "assignments": {"a": 1, "b": 1, "c": 0}}
    assert d["objective_value"] == 7.0 and isinstance(d["objective_value"], float)
    json.dumps(d)  # JSON-ready


# ---------------------------------------------------------------------------
# 1. feasible-first pick
# ---------------------------------------------------------------------------


def test_feasible_first_pick_over_hand_built_samples():
    ir = knap_ir()
    sr = solve_result([
        (bits(ir, ["a", "b", "c"]), -100.0),  # lowest energy, infeasible (weight 9)
        (bits(ir, ["c"]), -5.0),               # feasible, value 5
        (bits(ir, ["a", "b"]), -3.0),          # feasible, value 7 (best true objective)
    ], backend="annealer")
    res = postprocess(ir, FakeCompiled(ir), sr, budget_s=1.0, seed=0, settings=NO_ENUM)
    sol = res.solution
    assert sol["feasible"] is True and sol["violations"] == []
    assert sol["source"] == "solver" and sol["repair_applied"] is False
    assert sol["assignments"] == bits(ir, ["a", "b"])
    assert res.objective_value == 7.0  # original (maximize) sense, from the IR not the energy
    assert res.candidate is not None and res.candidate.index == 2
    assert res.quality["solver_feasible"] is True


def test_decode_samples_is_total_and_records_slack_for_audit_only():
    template, ir, compiled, sr, _ = template_round_trip("knapsack", KNAPSACK_TOY)
    assert compiled.n_slack_bits > 0  # the capacity inequality carries slack
    cands = decode_samples(compiled, ir, sr)
    assert len(cands) == len(sr.samples)
    for c, (row_bits, energy, _) in zip(cands, sr.samples):
        assert set(c.assignments) == {v.name for v in ir.variables}
        assert set(c.slack) == {"capacity"}
        assert c.feasible in (True, False)
        assert c.energy == energy  # provenance only
    partial = {"x_0": 1}  # a bit dict missing every other qubit still decodes
    assert compiled.variable_map.inverse(partial)["assignments"]["x_1"] == 0


# ---------------------------------------------------------------------------
# 2. violation ranking by magnitude, never energy
# ---------------------------------------------------------------------------


def ranking_ir() -> IR:
    # y == 1 and y == 0 are contradictory: every assignment violates exactly one of
    # them by 1, so no sample can be feasible and no repair can succeed.
    return build_ir(["x1", "x2", "y"], {"x1": -1, "x2": -1},
                    constraints=[eq("fix_on", {"y": 1}, 1), eq("fix_off", {"y": 1}, 0),
                                 le("cap", {"x1": 3, "x2": 5}, 4)])


def test_ranking_fallback_uses_violation_count_then_magnitude_not_energy():
    ir = ranking_ir()
    q = bits(ir, ["x1", "x2"])  # 2 violations: fix_on, cap by 4 (magnitude 1.0)
    r = bits(ir, ["x2"])        # 2 violations: fix_on, cap by 1 (magnitude 0.25)
    p = bits(ir, ["x1"])        # 1 violation: fix_on
    sr = solve_result([(q, -50.0), (r, -20.0), (p, 0.0)], backend="annealer")
    res = postprocess(ir, FakeCompiled(ir), sr, budget_s=1.0, seed=0, settings=S())
    sol = res.solution
    assert sol["feasible"] is False
    assert sol["assignments"] == p  # highest energy, fewest violations
    assert [v["label"] for v in sol["violations"]] == ["fix_on"]
    assert sol["violations"][0] == {"label": "fix_on", "type": "linear_eq", "lhs": 0.0, "rhs": 1.0, "slack": -1.0}
    assert sol["source"] == "solver" and sol["repair_applied"] is False
    assert res.quality["certificate"] == "heuristic"
    assert res.quality["baseline_feasible"] is False and res.quality["baseline_objective"] is None
    assert any("violates 1 constraint" in w for w in res.warnings)
    json.dumps(res.to_dict())  # the job still succeeds, loudly

    # same count -> smaller normalized magnitude wins, still regardless of energy
    sr2 = solve_result([(q, -50.0), (r, -20.0)], backend="annealer")
    res2 = postprocess(ir, FakeCompiled(ir), sr2, budget_s=1.0, seed=0, settings=S())
    assert res2.solution["assignments"] == r
    assert len(res2.solution["violations"]) == 2


# ---------------------------------------------------------------------------
# 3. repair families (direct), each accepted only after the full audit
# ---------------------------------------------------------------------------


def test_repair_one_hot_keeps_best_marginal_or_sets_best():
    ir = build_ir(["a", "b", "c"], {"a": 5, "b": 1, "c": 3}, constraints=[one_hot("pick", ["a", "b", "c"])])
    out = repair_candidate(ir, bits(ir, ["a", "c"]), snap_max_denom=10**6)
    assert out.success is True
    assert out.assignments == bits(ir, ["c"])  # the surviving bit with the best objective
    assert any(e["action"] == "one_hot_keep_best" and e["kept"] == "c" for e in out.log)
    assert out.log[-1]["action"] == "full_audit" and out.log[-1]["feasible"] is True

    out0 = repair_candidate(ir, bits(ir, []), snap_max_denom=10**6)
    assert out0.success is True and out0.assignments == bits(ir, ["b"])
    assert any(e["action"] == "set_cheapest" and e["variable"] == "b" for e in out0.log)


def test_repair_exactly_k_flips_cheapest_bits_toward_k():
    ir = build_ir(["a", "b", "c", "d"], {"a": 4, "b": 1, "c": 3, "d": 2},
                  constraints=[exactly_k("two", ["a", "b", "c", "d"], 2)])
    up = repair_candidate(ir, bits(ir, []), snap_max_denom=10**6)
    assert up.success and up.assignments == bits(ir, ["b", "d"])
    down = repair_candidate(ir, bits(ir, ["a", "b", "c"]), snap_max_denom=10**6)
    assert down.success and down.assignments == bits(ir, ["b", "c"])
    assert any(e["action"] == "unset_cheapest" and e["variable"] == "a" for e in down.log)


def test_repair_linear_le_unsets_worst_ratio_until_satisfied():
    ir = knap_ir()  # minimize -3a-4b-5c s.t. 2a+3b+4c <= 5
    out = repair_candidate(ir, bits(ir, ["a", "b", "c"]), snap_max_denom=10**6)
    assert out.success is True
    assert out.assignments == bits(ir, ["a", "b"])  # c has the worst value/weight ratio (5/4)
    steps = [e for e in out.log if e["action"] == "unset_best_ratio"]
    assert [e["variable"] for e in steps] == ["c"]
    assert out.objective == Fraction(-7)


def test_repair_linear_ge_and_eq():
    ir_ge = build_ir(["a", "b", "c"], {"a": 3, "b": 4, "c": 5}, constraints=[ge("cover", {"a": 2, "b": 3, "c": 4}, 5)])
    out = repair_candidate(ir_ge, bits(ir_ge, []), snap_max_denom=10**6)
    assert out.success is True
    assert audit(ir_ge, out.assignments)["feasible"] is True
    assert all(e["action"] == "set_best_ratio" for e in out.log[:-1])

    ir_eq = build_ir(["a", "b", "c"], {"a": 3, "b": 4, "c": 5}, constraints=[eq("two", {"a": 1, "b": 1, "c": 1}, 2)])
    up = repair_candidate(ir_eq, bits(ir_eq, []), snap_max_denom=10**6)
    assert up.success and up.assignments == bits(ir_eq, ["a", "b"])
    down = repair_candidate(ir_eq, bits(ir_eq, ["a", "b", "c"]), snap_max_denom=10**6)
    assert down.success and down.assignments == bits(ir_eq, ["a", "b"])


def test_repair_permutation_completion_for_tsp_shaped_decode():
    template = get_template("tsp")
    data = {"cities": ["P", "Q", "R"], "distance_matrix": [[0, 1, 9], [1, 0, 2], [9, 2, 0]]}
    ir = validate_ir(template.build_ir(data))
    assert ir.decode_spec.shape == "permutation"
    partial = {v.name: 0 for v in ir.variables}
    partial["x_0_0"] = 1
    partial["x_1_0"] = 1  # clashes with x_0_0 on position 0
    out = repair_candidate(ir, partial, snap_max_denom=10**6, template=template)
    assert out.success is True
    assert audit(ir, out.assignments)["feasible"] is True
    assert any(e["action"] == "permutation_completion" and "x_1_0" in e["dropped"] for e in out.log)
    assert template.decode(out.assignments, data)["valid_permutation"] is True


def test_template_repair_hint_is_consulted_and_logged():
    ir = build_ir(["a", "b", "c"], {"a": 5, "b": 1, "c": 3}, constraints=[one_hot("pick", ["a", "b", "c"])])

    def hint(ir_, assignments, violation):
        assert violation["label"] == "pick"
        return {"a": 0, "b": 0, "c": 1}  # domain-aware full fix

    stub = StubTemplate(hint=hint)
    out = repair_candidate(ir, bits(ir, ["a", "c"]), snap_max_denom=10**6, template=stub)
    assert out.success and out.assignments == bits(ir, ["c"])
    assert stub.hint_calls and any(e["action"] == "template_hint" for e in out.log)
    assert not any(e["action"] == "one_hot_keep_best" for e in out.log)  # the hint settled it


def test_repair_fixing_one_hot_but_breaking_linear_le_is_rejected():
    # one_hot demands a set bit; the capacity forbids any set bit -> no feasible
    # assignment; a one_hot repair "succeeds" locally but the full audit rejects it.
    ir = build_ir(["a", "b"], {"a": 1, "b": 2}, constraints=[one_hot("pick", ["a", "b"]), le("cap", {"a": 5, "b": 5}, 4)])
    out = repair_candidate(ir, bits(ir, []), snap_max_denom=10**6)
    assert out.success is False
    assert out.log[-1]["action"] == "full_audit" and out.log[-1]["feasible"] is False
    assert any(e["action"] == "set_cheapest" for e in out.log)  # the one_hot fix was attempted
    assert audit(ir, out.assignments)["feasible"] is False

    sr = solve_result([(bits(ir, []), -1.0), (bits(ir, ["a", "b"]), 0.0)], backend="exact", hint="optimal")
    res = postprocess(ir, FakeCompiled(ir), sr, budget_s=1.0, seed=0, settings=S())
    assert res.solution["feasible"] is False
    assert res.solution["repair_applied"] is False and res.solution["source"] == "solver"
    assert all(a["success"] is False for a in res.solution["repair_log"] if a.get("action") == "repair_attempt")
    assert res.quality["certificate"] == "heuristic"  # the hint said optimal; the audit did not


def test_postprocess_returns_repaired_solver_sample_when_no_sample_is_feasible():
    ir = knap_ir()
    sr = solve_result([(bits(ir, ["a", "b", "c"]), -12.0), (bits(ir, ["b", "c"]), -9.0)], backend="annealer")
    res = postprocess(ir, FakeCompiled(ir), sr, budget_s=1.0, seed=0, settings=NO_ENUM)
    sol = res.solution
    assert sol["feasible"] is True and sol["repair_applied"] is True
    assert sol["source"] == "repaired_solver"
    assert sol["assignments"] == bits(ir, ["a", "b"])  # the repaired optimum: the baseline cannot beat it
    assert res.objective_value == 7.0
    assert any(e.get("action") == "full_audit" and e["feasible"] is True for e in sol["repair_log"])
    assert audit(ir, sol["assignments"])["feasible"] is True
    assert res.quality["certificate"] == "heuristic"
    json.dumps(res.to_dict())  # repair_log entries are JSON-ready


# ---------------------------------------------------------------------------
# 5. baseline: gated by the audit, swap-in when feasibly better
# ---------------------------------------------------------------------------


def test_infeasible_template_baseline_never_swaps_in(monkeypatch):
    ir = knap_ir()
    stub = StubTemplate(baseline=bits(ir, ["a", "b", "c"]))  # "value 12" but weight 9: infeasible
    monkeypatch.setattr(baseline_module, "generic_multistart", lambda *a, **k: None)  # no fallback candidate
    sr = solve_result([(bits(ir, ["c"]), -5.0)], backend="annealer")
    res = postprocess(ir, FakeCompiled(ir), sr, template=stub, data={}, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert stub.baseline_calls == 1
    assert res.solution["source"] == "solver"
    assert res.solution["assignments"] == bits(ir, ["c"])
    assert res.objective_value == 5.0
    assert res.quality["baseline_feasible"] is False
    assert res.quality["baseline_objective"] is None and res.quality["gap_vs_baseline"] is None
    assert any("failed the feasibility audit" in w for w in res.warnings)


def test_run_baseline_audits_template_output_and_falls_back_to_generic():
    ir = knap_ir()
    stub = StubTemplate(baseline=bits(ir, ["a", "b", "c"]))
    base = run_baseline(ir, template=stub, data={}, budget_s=5.0, seed=0, settings=NO_ENUM, snap_max_denom=10**6)
    assert base.method == "multi_start_local_search"
    assert base.feasible is True and audit(ir, base.assignments)["feasible"] is True
    assert base.objective == Fraction(-7)  # the generic search reaches the optimum here
    assert any("discarded" in w for w in base.warnings)


def test_baseline_swaps_in_when_feasible_and_strictly_better():
    ir = knap_ir()
    stub = StubTemplate(baseline=bits(ir, ["a", "b"]), method="stub_greedy")
    sr = solve_result([(bits(ir, ["c"]), -5.0)], backend="annealer")
    res = postprocess(ir, FakeCompiled(ir), sr, template=stub, data={}, budget_s=1.0, seed=0, settings=NO_ENUM)
    sol = res.solution
    assert sol["source"] == "classical_baseline"
    assert sol["assignments"] == bits(ir, ["a", "b"]) and sol["feasible"] is True
    assert sol["repair_applied"] is False
    assert res.objective_value == 7.0
    assert res.quality["baseline_method"] == "stub_greedy"
    assert res.quality["baseline_objective"] == 7.0 and res.quality["gap_vs_baseline"] == 0.0
    assert res.quality["solver_feasible"] is True and res.quality["baseline_feasible"] is True
    assert any("replaced the solver answer" in w for w in res.warnings)
    assert res.kpis["baseline_comparison"]["solution_objective"] == 7.0


def test_baseline_swaps_in_when_solver_answer_is_infeasible(monkeypatch):
    import app.postprocess as pp
    from app.postprocess.repair import RepairOutcome

    ir = knap_ir()
    # make every repair fail so the solver side stays infeasible (its raw "value 12"
    # sample is over capacity); a feasible but modest baseline must still win
    monkeypatch.setattr(
        pp, "repair_candidate",
        lambda ir_, a, **k: RepairOutcome(assignments=dict(a), success=False, log=[], audit={"n_violations": 1}),
    )
    stub = StubTemplate(baseline=bits(ir, ["c"]))
    sr = solve_result([(bits(ir, ["a", "b", "c"]), -12.0)], backend="exact", hint="optimal")
    res = postprocess(ir, FakeCompiled(ir), sr, template=stub, data={}, budget_s=1.0, seed=0, settings=NO_ENUM)
    sol = res.solution
    assert sol["source"] == "classical_baseline" and sol["feasible"] is True
    assert sol["assignments"] == bits(ir, ["c"]) and res.objective_value == 5.0
    assert res.quality["solver_feasible"] is False and res.quality["baseline_feasible"] is True
    assert res.quality["certificate"] == "heuristic"
    assert any(e.get("action") == "classical_baseline_swap_in" for e in sol["repair_log"])
    assert any("failed the feasibility audit" in w for w in res.warnings)
    json.dumps(res.to_dict())


# ---------------------------------------------------------------------------
# 6. certificate rule
# ---------------------------------------------------------------------------


def test_certificate_heuristic_on_uncertified_penalty_instance():
    ir = knap_ir()
    sr = solve_result([(bits(ir, ["a", "b"]), -7.0), (bits(ir, ["c"]), -5.0)], backend="exact", hint="optimal")
    res = postprocess(ir, FakeCompiled(ir, certified=False), sr, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res.solution["feasible"] is True and res.solution["source"] == "solver"
    assert res.quality["certificate"] == "heuristic"  # hint ignored; penalty not certified
    assert res.quality["optimal_objective"] is None


def test_certificate_optimal_by_rule_a_requires_exact_ground_state_that_passed_audit():
    ir = knap_ir()
    ground = bits(ir, ["a", "b"])
    sr = solve_result([(ground, -7.0), (bits(ir, ["c"]), -5.0)], backend="exact", hint="heuristic")
    res = postprocess(ir, FakeCompiled(ir, certified=True), sr, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res.quality["certificate"] == "optimal"  # despite the hint saying heuristic
    assert res.solution["assignments"] == ground

    # same model, annealer backend -> no exact ground state -> heuristic
    sr_ann = solve_result([(ground, -7.0)], backend="annealer", hint="optimal")
    res_ann = postprocess(ir, FakeCompiled(ir, certified=True), sr_ann, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res_ann.quality["certificate"] == "heuristic"

    # exact + certified but the ground state is infeasible (hint still says optimal)
    sr_bad = solve_result([(bits(ir, ["a", "b", "c"]), -12.0), (ground, -7.0)], backend="exact", hint="optimal")
    res_bad = postprocess(ir, FakeCompiled(ir, certified=True), sr_bad, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res_bad.solution["assignments"] == ground and res_bad.solution["feasible"] is True
    assert res_bad.quality["certificate"] == "heuristic"

    # exact + certified but a later sample beats the "ground state" on the true
    # objective: the returned answer is not the ground state -> heuristic
    sr_inc = solve_result([(bits(ir, ["c"]), -99.0), (ground, -7.0)], backend="exact", hint="optimal")
    res_inc = postprocess(ir, FakeCompiled(ir, certified=True), sr_inc, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res_inc.solution["assignments"] == ground
    assert res_inc.quality["certificate"] == "heuristic"


def test_certificate_optimal_by_rule_b_ir_space_enumeration():
    ir = knap_ir()
    # annealer, uncertified penalty, but 3 variables -> the IR-space enumeration decides
    sr = solve_result([(bits(ir, ["a", "b"]), -7.0)], backend="annealer", hint="heuristic")
    res = postprocess(ir, FakeCompiled(ir, certified=False), sr, budget_s=1.0, seed=0, settings=S())
    assert res.quality["certificate"] == "optimal"
    assert res.quality["baseline_method"] == "exhaustive"
    assert res.quality["optimal_objective"] == 7.0 and res.quality["baseline_objective"] == 7.0
    assert res.solution["source"] == "solver"  # equal, not strictly better: no swap-in

    # a feasible but sub-optimal sample: the enumeration's optimum swaps in and is certified
    sr2 = solve_result([(bits(ir, ["c"]), -5.0)], backend="exact", hint="optimal")
    res2 = postprocess(ir, FakeCompiled(ir, certified=True), sr2, budget_s=1.0, seed=0, settings=S())
    assert res2.solution["source"] == "classical_baseline"
    assert res2.solution["assignments"] == bits(ir, ["a", "b"])
    assert res2.quality["certificate"] == "optimal" and res2.objective_value == 7.0
    assert res2.quality["gap_vs_baseline"] == 0.0


def test_enumerate_ir_space_is_exact_and_independent_of_the_compile():
    ir = build_ir(["p", "q", "r"], {"p": 0.1, "q": 0.2, "r": -0.3},
                  constraints=[le("dec", {"p": 0.1, "q": 0.2, "r": 0.3}, 0.3)])
    out = enumerate_ir_space(ir, 10**6)
    assert out["feasible_exists"] is True and out["n_states"] == 8
    # 0.1 + 0.2 <= 0.3 is feasible under decimal snapping; the optimum sets r alone
    assert audit(ir, {"p": 1, "q": 1, "r": 0})["feasible"] is True
    assert out["assignments"] == {"p": 0, "q": 0, "r": 1}
    assert out["objective"] == Fraction(-3, 10)
    none = enumerate_ir_space(ranking_ir(), 10**6)
    assert none["feasible_exists"] is False and none["assignments"] is None


# ---------------------------------------------------------------------------
# 7. sense: maximize golden (portfolio) + gap sign invariant
# ---------------------------------------------------------------------------


def test_maximize_golden_portfolio_original_sense_values():
    template, ir, compiled, sr, res = template_round_trip("portfolio", PORTFOLIO_TOY)
    assert ir.sense == "minimize" and ir.original_sense == "maximize"
    d = res.to_dict()
    assert d["solution"]["feasible"] is True
    assert d["solution"]["domain"]["holdings"] == ["Alpha Fund", "Gamma Fund"]
    assert d["objective_value"] == pytest.approx(0.135)  # maximize sense: positive score
    assert d["quality"]["certificate"] == "optimal"
    assert d["quality"]["optimal_objective"] == pytest.approx(0.135)
    assert d["quality"]["baseline_objective"] == pytest.approx(0.135)
    assert d["quality"]["gap_vs_baseline"] == pytest.approx(0.0)
    assert d["kpis"]["risk_adjusted_score"] == pytest.approx(0.135)
    assert d["kpis"]["baseline_comparison"]["solution_objective"] == pytest.approx(0.135)
    assert math.isnan(sr.best_energy) is False
    assert d["objective_value"] != sr.best_energy  # never the energy


def test_gap_sign_invariant_positive_means_beat_the_baseline_in_both_senses():
    # maximize: solver 7 beats a feasible baseline of 5
    ir_max = knap_ir()
    stub = StubTemplate(baseline=bits(ir_max, ["c"]))
    sr = solve_result([(bits(ir_max, ["a", "b"]), -7.0)], backend="annealer")
    res = postprocess(ir_max, FakeCompiled(ir_max), sr, template=stub, data={}, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res.solution["source"] == "solver"
    assert res.objective_value == 7.0 and res.quality["baseline_objective"] == 5.0
    assert res.quality["gap_vs_baseline"] == 2.0
    assert res.quality["gap_vs_baseline"] == res.objective_value - res.quality["baseline_objective"]
    assert res.quality["gap_vs_baseline_pct"] == pytest.approx(40.0)
    assert res.kpis["baseline_comparison"] == {"baseline_objective": 5.0, "solution_objective": 7.0,
                                               "improvement_pct": pytest.approx(40.0)}

    # minimize: solver cost 5 beats a feasible baseline cost of 7
    ir_min = build_ir(["a", "b", "c"], {"a": 3, "b": 4, "c": 5}, constraints=[ge("cover", {"a": 2, "b": 3, "c": 4}, 4)])
    stub_min = StubTemplate(baseline=bits(ir_min, ["a", "b"]))
    sr_min = solve_result([(bits(ir_min, ["c"]), 5.0)], backend="annealer")
    res_min = postprocess(ir_min, FakeCompiled(ir_min), sr_min, template=stub_min, data={}, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res_min.objective_value == 5.0 and res_min.quality["baseline_objective"] == 7.0
    assert res_min.quality["gap_vs_baseline"] == 2.0
    assert res_min.quality["gap_vs_baseline"] == res_min.quality["baseline_objective"] - res_min.objective_value


def test_minimize_golden_tsp_round_trip():
    template, ir, compiled, sr, res = template_round_trip("tsp", TSP_TOY)
    d = res.to_dict()
    assert d["objective_value"] == 80.0
    assert d["solution"]["domain"]["total_distance"] == 80.0
    assert d["solution"]["domain"]["valid_permutation"] is True
    assert d["quality"]["certificate"] == "optimal"
    assert d["quality"]["baseline_method"] == "exhaustive"
    assert d["quality"]["gap_vs_baseline"] == 0.0


def test_gap_pct_is_none_when_baseline_objective_is_zero():
    ir = build_ir(["x"], {"x": 1})  # optimum 0 at x = 0
    sr = solve_result([(bits(ir, ["x"]), 1.0)], backend="annealer")
    res = postprocess(ir, FakeCompiled(ir), sr, budget_s=1.0, seed=0, settings=S())
    assert res.solution["source"] == "classical_baseline" and res.objective_value == 0.0
    assert res.quality["baseline_objective"] == 0.0
    assert res.quality["gap_vs_baseline"] == 0.0 and res.quality["gap_vs_baseline_pct"] is None
    assert res.kpis["baseline_comparison"]["improvement_pct"] is None
    assert res.quality["certificate"] == "optimal"


# ---------------------------------------------------------------------------
# 8. real template round trip + tamper test + slack independence
# ---------------------------------------------------------------------------


def test_knapsack_round_trip_certified_optimal():
    template, ir, compiled, sr, res = template_round_trip("knapsack", KNAPSACK_TOY)
    d = res.to_dict()
    assert d["solution"]["domain"]["selected"] == ["Anchor", "Bolt"]
    assert d["solution"]["feasible"] is True and d["solution"]["source"] == "solver"
    assert d["objective_value"] == 7.0
    assert d["kpis"]["total_value"] == 7.0 and d["kpis"]["within_capacity"] is True
    assert d["quality"]["certificate"] == "optimal"
    assert d["quality"]["optimal_objective"] == 7.0
    assert d["warnings"] == []


@pytest.mark.parametrize("settings", [S(), NO_ENUM], ids=["enumeration", "rule_a"])
def test_tamper_energies_and_scale_never_change_a_reported_number(settings):
    template = get_template("knapsack")
    data = KNAPSACK_TOY
    ir = validate_ir(template.build_ir(data))
    compiled = compile_ir(ir, settings=S())
    sr = AnnealerBackend().solve(compiled.bqm, SolveParams(seed=3, constrained=True))
    assert len(sr.samples) > 1
    reference = strip_timings(postprocess(ir, compiled, sr, template=template, data=data,
                                          budget_s=5.0, seed=3, settings=settings).to_dict())
    assert reference["solution"]["feasible"] is True and reference["objective_value"] == 7.0

    def corrupt(fn):
        rows = [(dict(b), fn(e), occ) for b, e, occ in sr.samples]
        tampered = SolveResult(samples=rows, best_energy=float("nan"), wall_ms=sr.wall_ms, backend=sr.backend,
                               params_used=dict(sr.params_used),
                               certificate_hint="optimal" if sr.certificate_hint != "optimal" else "heuristic")
        bad_compiled = copy.copy(compiled)
        bad_compiled.norm_scale = 12345.678
        bad_compiled.offset = -9.5e6
        return strip_timings(postprocess(ir, bad_compiled, tampered, template=template, data=data,
                                         budget_s=5.0, seed=3, settings=settings).to_dict())

    assert corrupt(lambda e: -e) == reference
    assert corrupt(lambda e: e + 1e6) == reference
    assert corrupt(lambda e: e - 1e6) == reference
    assert corrupt(lambda e: float("nan")) == reference


def test_slack_bits_never_affect_feasibility():
    template, ir, compiled, sr, reference = template_round_trip("knapsack", KNAPSACK_TOY)
    slack_names = compiled.variable_map.slack_bit_names()
    assert slack_names
    flipped_rows = []
    for b, e, occ in sr.samples:
        nb = dict(b)
        for s in slack_names:
            nb[s] = 1 - nb.get(s, 0)
        flipped_rows.append((nb, e, occ))
    flipped = SolveResult(samples=flipped_rows, best_energy=sr.best_energy, wall_ms=0, backend=sr.backend)
    res = postprocess(ir, compiled, flipped, template=template, data=KNAPSACK_TOY, budget_s=5.0, seed=7, settings=S())
    assert strip_timings(res.to_dict()) == strip_timings(reference.to_dict())
    for a, b in zip(decode_samples(compiled, ir, sr), decode_samples(compiled, ir, flipped)):
        assert a.feasible == b.feasible and a.violations == b.violations and a.objective == b.objective
        assert a.slack != b.slack  # the audit trail does see the flip

    # the audit itself ignores any non-IR key
    good = {"x_0": 1, "x_1": 1, "x_2": 0, "x_3": 0}
    junk = dict(good, **{s: 1 for s in slack_names}, garbage=1)
    assert audit(ir, good) == audit(ir, junk) == {"feasible": True, "violations": []}
    over = {"x_0": 1, "x_1": 1, "x_2": 1, "x_3": 0}
    a = audit(ir, over)
    assert a["feasible"] is False
    assert a["violations"] == [{"label": "capacity", "type": "linear_le", "lhs": 9.0, "rhs": 5.0, "slack": -4.0}]
    assert audit(ir, dict(over, **{s: 0 for s in slack_names})) == a


def test_audit_uses_the_compiler_snapping_rule():
    ir = build_ir(["p", "q"], {"p": -1, "q": -1}, constraints=[le("dec", {"p": 0.1, "q": 0.2}, 0.3)])
    # raw binary floats say 0.1 + 0.2 > 0.3; the snapped rationals say 1/10 + 2/10 == 3/10
    assert audit(ir, {"p": 1, "q": 1}, snap_max_denom=10**6) == {"feasible": True, "violations": []}
    sr = solve_result([(bits(ir, ["p", "q"]), -2.0)], backend="exact")
    res = postprocess(ir, FakeCompiled(ir, certified=True), sr, budget_s=1.0, seed=0, settings=S())
    assert res.solution["feasible"] is True and res.solution["repair_applied"] is False
    assert res.objective_value == -2.0 and res.quality["certificate"] == "optimal"


def test_empty_sample_list_still_yields_an_answer():
    ir = knap_ir()
    sr = SolveResult(samples=[], best_energy=0.0, wall_ms=0, backend="annealer")
    res = postprocess(ir, FakeCompiled(ir), sr, budget_s=1.0, seed=0, settings=S())
    assert res.solution["source"] == "classical_baseline"
    assert res.solution["feasible"] is True and res.objective_value == 7.0
    assert res.quality["solver_feasible"] is False
    assert any("no samples" in w for w in res.warnings)
