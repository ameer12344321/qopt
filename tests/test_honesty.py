"""Honesty audit of the QOPT trust layer (SPEC section 1 "trust is the
differentiator", section 3 stages 5-6, section 4.4, section 6.2, section 7.3,
section 13; QUBO_CORRECTNESS section 3 and section 4-L3).

Stance: every vendor claim (a ``certificate`` field, a ``feasible: true``, a
``certificate_hint``) is a hypothesis.  Every number a customer sees is
reproduced here with an **independent exact IR evaluator** (``my_*`` below)
written from the IR contract alone -- it imports nothing from ``app.compiler``
or ``app.postprocess`` for its arithmetic.

Test ids carry the checklist item (H1..H12).  Findings that are FAILED today
are kept as ``xfail(strict=True)`` so the suite stays green while the finding
is open and turns red the moment the owner fixes it (drop the marker then).
Report: docs/audits/honesty_audit.md.

Offline, seeded, no network, no new dependencies.
"""

from __future__ import annotations

import copy
import itertools
import math
import random
import time
from fractions import Fraction
from types import SimpleNamespace
from typing import Any, Callable, Optional

import pytest
from fastapi.testclient import TestClient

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
from app.llm.explainer import BASE_CAVEAT, explain, infeasibility_notice, job_caveat, numeral_post_check, render_generic
from tests.caveat_check import body_of, check_caveat, check_outcome_caveat, check_result_caveat
from app.main import create_app
from app.postprocess import baseline as baseline_module
from app.postprocess import decode_samples, postprocess, repair_candidate, run_baseline
from app.solvers import SOLVERS, AnnealerBackend, ExactBackend, SolveParams, SolveResult, choose_solver
from app.store import tenants as tenants_repo
from app.templates import knapsack as knapsack_module
from app.templates.registry import get_demo_data, get_template
from tests.conftest import OBJECTIVE_TEXT

# ===========================================================================
# The independent exact evaluator (the auditor's own reading of the IR)
# ===========================================================================

SNAP = 10**6  # the documented decimal-snapping denominator (settings.snap_max_denom)


def q(x: Any) -> Fraction:
    """My reading of a float coefficient: the small-denominator decimal it
    denotes when that rational renders back to the identical float; else the
    terminating decimal that same test finds once the float is re-read at 15
    significant digits (representation noise stripped); else the exact
    binary value.  Written from the QUBO_CORRECTNESS Phase-3 text, not
    imported from the compiler."""
    exact = Fraction(x)
    if exact.denominator == 1:
        return exact
    cand = exact.limit_denominator(SNAP)
    if cand == exact or float(cand) == float(x):
        return cand
    faithful = float(f"{float(x):.15g}")
    if faithful != float(x):
        ex2 = Fraction(faithful)
        c2 = ex2 if ex2.denominator == 1 else ex2.limit_denominator(SNAP)
        d = c2.denominator
        while d % 2 == 0:
            d //= 2
        while d % 5 == 0:
            d //= 5
        if (c2 == ex2 or float(c2) == faithful) and c2.denominator <= SNAP and d == 1:
            return c2
    return exact


def b(a: Any, name: str) -> int:
    v = a.get(name, 0)
    return 1 if v == 1 or v is True else 0


def my_objective(ir: IR, a: Any) -> Fraction:
    """Exact IR objective (in the IR's own, minimize-normalized sense)."""
    total = q(ir.objective.constant)
    for t in ir.objective.linear:
        total += q(t.coef) * b(a, t.var)
    for t in ir.objective.quadratic:
        total += q(t.coef) * b(a, t.var_a) * b(a, t.var_b)
    return total


def my_reported(ir: IR, a: Any) -> Fraction:
    """The objective in the ORIGINAL sense (SPEC section 4.4)."""
    v = my_objective(ir, a)
    return -v if ir.original_sense == "maximize" else v


def my_violations(ir: IR, a: Any) -> list[dict[str, Any]]:
    """Every ORIGINAL constraint evaluated exactly; slack keys are irrelevant."""
    out: list[dict[str, Any]] = []
    for c in ir.constraints:
        if c.type in ("one_hot", "exactly_k"):
            lhs = Fraction(sum(b(a, g) for g in (c.group or [])))
            rhs = Fraction(1 if c.type == "one_hot" else int(c.k or 0))
            rel = "=="
        else:
            lhs = sum((q(t.coef) * b(a, t.var) for t in (c.terms or [])), Fraction(0))
            rhs = q(c.rhs if c.rhs is not None else 0)
            rel = {"linear_eq": "==", "linear_le": "<=", "linear_ge": ">="}[c.type]
        if rel == "==":
            mag = abs(lhs - rhs)
        elif rel == "<=":
            mag = max(Fraction(0), lhs - rhs)
        else:
            mag = max(Fraction(0), rhs - lhs)
        if mag != 0:
            out.append({"label": c.label, "lhs": lhs, "rhs": rhs, "violation": mag})
    return out


def my_feasible(ir: IR, a: Any) -> bool:
    return not my_violations(ir, a)


def my_ranking_key(ir: IR, a: Any) -> tuple[int, Fraction, Fraction]:
    """SPEC stage 5-4: (violation_count, sum normalized magnitude, objective)."""
    viol = my_violations(ir, a)
    mag = sum((v["violation"] / max(Fraction(1), abs(v["rhs"])) for v in viol), Fraction(0))
    return (len(viol), mag, my_objective(ir, a))


def my_enumerate(ir: IR) -> tuple[Optional[Fraction], Optional[dict[str, int]], int]:
    """Brute force over every 2^n IR assignment: (best objective, argmin, n_feasible)."""
    names = [v.name for v in ir.variables]
    best: Optional[tuple[Fraction, dict[str, int]]] = None
    n_feasible = 0
    for bits in itertools.product((0, 1), repeat=len(names)):
        a = dict(zip(names, bits))
        if not my_feasible(ir, a):
            continue
        n_feasible += 1
        val = my_objective(ir, a)
        if best is None or val < best[0]:
            best = (val, a)
    if best is None:
        return None, None, 0
    return best[0], best[1], n_feasible


# ===========================================================================
# Instance builders and doubles
# ===========================================================================


def S(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


NO_ENUM = S(exact_max_vars=0)  # disables IR-space enumeration -> template/generic baseline + certificate rule (a)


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
    """Hand-built IR, sense-normalized as the pipeline does (lint bypassed so
    contradictory constraints can be modelled)."""
    ir = IR(
        problem_type="generic",
        sense=sense,
        variables=[Variable(name=n, meaning=n) for n in names],
        objective=Objective(
            linear=[LinearTerm(var=v, coef=c) for v, c in (linear or {}).items()],
            quadratic=[QuadraticTerm(var_a=x, var_b=y, coef=c) for x, y, c in (quadratic or [])],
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


def bits(ir: IR, on: list[str]) -> dict[str, int]:
    return {v.name: (1 if v.name in on else 0) for v in ir.variables}


class StubCompiled:
    """The slice of ``CompiledModel`` postprocess reads, for hand-built IRs
    (no slack bits: the variable map is the identity on IR variables)."""

    def __init__(self, ir: IR, *, certified: bool = True) -> None:
        self.variable_map = VariableMap([v.name for v in ir.variables])
        self.verification = {"separation_certified": certified, "constraints_certified": certified}
        self.penalty_report = [
            {"constraint": c.label, "type": c.type, "M": 1.0, "method": "stub", "scale_d": 1,
             "separation_certified": certified, "margin": None, "slack_bits": 0}
            for c in ir.constraints
        ]
        self.snap_max_denom = SNAP
        self.norm_scale = 1.0
        self.offset = 0.0
        self.n_binary_vars = len(ir.variables)


def sr(samples: list[tuple[dict[str, int], float]], *, backend: str = "exact", hint: str = "heuristic") -> SolveResult:
    rows = [(dict(bb), float(e), 1) for bb, e in samples]
    energies = [e for _, e in samples]
    return SolveResult(samples=rows, best_energy=min(energies) if energies else 0.0, wall_ms=0,
                       backend=backend, params_used={}, certificate_hint=hint)


class StubTemplate:
    """Template double: generic decode/kpis, scripted baseline."""

    id = "stub"

    def __init__(self, baseline: Optional[dict[str, int]] = None, method: str = "stub_greedy", raise_: bool = False) -> None:
        self._baseline = baseline
        self._method = method
        self._raise = raise_
        self.calls = 0

    def decode(self, assignments: dict[str, int], data: Any) -> dict:
        return {"selected": [k for k, v in assignments.items() if v == 1], "assignments": dict(assignments)}

    def kpis(self, domain: dict, data: Any) -> dict:
        return {"n_selected": len(domain["selected"])}

    def baseline(self, data: Any, budget_s: float, seed: Optional[int]) -> tuple[dict, str]:
        self.calls += 1
        if self._raise or self._baseline is None:
            raise RuntimeError("no baseline")
        return dict(self._baseline), self._method

    def render_explanation(self, domain: dict, kpis: dict, quality: dict) -> str:
        # handed solution["domain"] (SPEC 4.4); deliberately number-free so the
        # numeral post-check can never be the reason a fallback is rejected
        return "Stub renderer: deterministic prose, no invented numbers."


def strip_timings(d: dict) -> dict:
    out = copy.deepcopy(d)
    out.pop("timings", None)
    return out


# The recurring hand-built knapsack: maximize 3a + 4b + 5c  s.t. 2a + 3b + 4c <= 5.
# True optimum {a, b} = 7 (weight 5); {c} = 5; {a, c} infeasible (6 > 5).
def knap_ir() -> IR:
    return build_ir(["a", "b", "c"], {"a": 3, "b": 4, "c": 5},
                    constraints=[le("cap", {"a": 2, "b": 3, "c": 4}, 5)], sense="maximize")


# A jointly contradictory model (each constraint feasible on its own, lint-clean,
# compiles with a warning): no feasible assignment exists.
def contradictory_ir() -> IR:
    return build_ir(["x1", "x2", "x3"], {"x1": 1, "x2": 2, "x3": 3},
                    constraints=[ge("atleast2", {"x1": 1, "x2": 1}, 2), le("atmost1", {"x1": 1, "x2": 1}, 1)])


CONTRADICTORY_GENERIC_PAYLOAD = {
    "sense": "minimize",
    "variables": [{"name": "x1", "meaning": "a"}, {"name": "x2", "meaning": "b"}, {"name": "x3", "meaning": "c"}],
    "objective": {"linear": [{"var": "x1", "coef": 1.0}, {"var": "x2", "coef": 2.0}, {"var": "x3", "coef": 3.0}],
                  "quadratic": [], "constant": 0.0},
    "constraints": [
        {"label": "atleast2", "type": "linear_ge", "terms": [{"var": "x1", "coef": 1.0}, {"var": "x2", "coef": 1.0}], "rhs": 2.0},
        {"label": "atmost1", "type": "linear_le", "terms": [{"var": "x1", "coef": 1.0}, {"var": "x2", "coef": 1.0}], "rhs": 1.0},
    ],
    "decode_spec": {"shape": "selection"},
}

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
        {"name": "Delta Fund", "expected_return": 0.08},
    ],
    "covariance": [[0.04, 0.01, 0.02, 0.0], [0.01, 0.01, 0.0, 0.005], [0.02, 0.0, 0.09, 0.01], [0.0, 0.005, 0.01, 0.03]],
    "budget_k": 2,
    "risk_aversion": 0.5,
}
TSP_TOY = {
    "cities": ["Alpha", "Bravo", "Charlie"],
    "distance_matrix": [[0, 10, 15], [10, 0, 35], [15, 35, 0]],
}
MAXCUT_TOY = {
    "nodes": ["n0", "n1", "n2", "n3", "n4"],
    "edges": [{"u": "n0", "v": "n1", "weight": 1}, {"u": "n1", "v": "n2", "weight": 2}, {"u": "n2", "v": "n3", "weight": 1},
              {"u": "n3", "v": "n4", "weight": 3}, {"u": "n4", "v": "n0", "weight": 1}, {"u": "n0", "v": "n2", "weight": 1}],
}
SCHEDULING_TOY = {
    "tasks": [{"name": "t0", "allowed_slots": [0, 1]}, {"name": "t1", "allowed_slots": [0, 1, 2]}, {"name": "t2", "allowed_slots": [1, 2]}],
    "n_slots": 3,
    "conflicts": [["t0", "t1"]],
}
TEMPLATE_TOYS = [("knapsack", KNAPSACK_TOY), ("portfolio", PORTFOLIO_TOY), ("tsp", TSP_TOY),
                 ("maxcut", MAXCUT_TOY), ("scheduling", SCHEDULING_TOY)]


def template_round_trip(template_id: str, data: dict, *, backend=None, settings=None, seed: int = 7):
    template = get_template(template_id)
    ir = validate_ir(template.build_ir(data))
    settings = settings or S()
    compiled = compile_ir(ir, settings=settings)
    backend = backend or ExactBackend()
    result = backend.solve(compiled.bqm, SolveParams(seed=seed, constrained=bool(ir.constraints)))
    res = postprocess(ir, compiled, result, template=template, data=data, budget_s=5.0, seed=seed, settings=settings)
    return template, ir, compiled, result, res


def pi_knapsack_ir() -> IR:
    """Irrational weights -> integer scaling exceeds the cap -> the compile
    reports ``separation_certified: false`` (a REAL uncertified compile)."""
    return validate_ir(build_ir(["p", "e", "r"], {"p": 3, "e": 4, "r": 5},
                                constraints=[le("cap", {"p": math.pi, "e": math.e, "r": math.sqrt(2)}, 4.0)], sense="maximize"))


# --- fake Anthropic SDK -------------------------------------------------------


class FakeMessages:
    def __init__(self, prose: Callable[[dict[str, Any]], str]) -> None:
        self._prose = prose
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        text = self._prose(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason="end_turn",
            stop_details=None,
            usage=SimpleNamespace(input_tokens=11, output_tokens=7),
        )


class FakeAnthropicClient:
    """Exposes ``messages.create`` (no ``beta`` resource)."""

    def __init__(self, prose: Callable[[dict[str, Any]], str]) -> None:
        self.messages = FakeMessages(prose)


def fake_llm(text: str) -> FakeAnthropicClient:
    return FakeAnthropicClient(lambda kwargs: text)


# --- HTTP helpers ---------------------------------------------------------------


def auth(api_key: str) -> dict[str, str]:
    return {"X-API-Key": api_key}


def run_job(client: TestClient, api_key: str, payload: dict[str, Any], timeout_s: float = 60.0) -> tuple[dict, dict]:
    r = client.post("/v1/jobs", json=payload, headers=auth(api_key))
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    deadline = time.monotonic() + timeout_s
    status: dict[str, Any] = {}
    while time.monotonic() < deadline:
        s = client.get(f"/v1/jobs/{job_id}", headers=auth(api_key))
        assert s.status_code == 200, s.text
        status = s.json()
        if status["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.1)
    assert status.get("status") in ("succeeded", "failed", "cancelled"), status
    result = client.get(f"/v1/jobs/{job_id}/result", headers=auth(api_key))
    return status, (result.json() if result.status_code == 200 else {"http_status": result.status_code, "body": result.text})


@pytest.fixture
def llm_stack(tmp_path, monkeypatch, request):
    """An app whose settings carry a (fake) API key so the pipeline takes the
    LLM explanation path, with ``anthropic.Anthropic`` replaced by a factory
    returning the test's fake client.  Yields ``(client, tenants, set_prose)``."""
    import anthropic

    holder: dict[str, Any] = {"client": fake_llm("The plan is ready.")}
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: holder["client"])
    # NB: Settings declares a validation_alias for the key and does not set
    # populate_by_name, so ``anthropic_api_key=...`` is SILENTLY IGNORED.  It
    # must be passed as ANTHROPIC_API_KEY or the app stays offline and every
    # LLM-path assertion below becomes vacuous (audit note N-1).
    settings = Settings(_env_file=None, ANTHROPIC_API_KEY="sk-ant-fake-for-tests", db_path=str(tmp_path / "llm.db"),
                        admin_key="test-admin", worker_concurrency=1, default_time_limit_s=10, log_level="WARNING")
    assert settings.llm_available is True
    app = create_app(settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        tenants = {name: tenants_repo.create_tenant(f"llm-{name}", db_path=settings.db_path) for name in ("a", "b", "c")}

        def set_client(c: FakeAnthropicClient) -> None:
            holder["client"] = c

        yield client, tenants, set_client


# ===========================================================================
# H1 — certificate: never a passthrough, never on an infeasible or uncertified answer
# ===========================================================================


def test_h1_hint_optimal_with_infeasible_ground_state_is_heuristic():
    ir = knap_ir()
    infeasible = bits(ir, ["a", "b", "c"])  # weight 9 > 5, best energy
    good = bits(ir, ["a", "b"])
    assert not my_feasible(ir, infeasible) and my_feasible(ir, good)
    result = sr([(infeasible, -12.0), (good, -7.0)], backend="exact", hint="optimal")

    res = postprocess(ir, StubCompiled(ir, certified=True), result, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res.solution["assignments"] == good and res.solution["feasible"] is True
    assert res.quality["certificate"] == "heuristic"  # hint + certified compile + exact backend, but ground state infeasible
    assert res.quality["optimal_objective"] is None

    # with IR-space enumeration on, "optimal" may only appear because the independent
    # enumeration confirmed it -- and my own brute force must agree
    res2 = postprocess(ir, StubCompiled(ir, certified=True), result, budget_s=1.0, seed=0, settings=S())
    best, arg, n_feas = my_enumerate(ir)
    assert n_feas == 5 and best == Fraction(-7)
    assert res2.quality["baseline_method"] == "exhaustive"
    if res2.quality["certificate"] == "optimal":
        assert my_objective(ir, res2.solution["assignments"]) == best
        assert res2.quality["optimal_objective"] == float(-best)  # re-negated: 7


def test_h1_uncertified_penalty_compile_is_heuristic_stub_and_real():
    # (i) stub compile flagged uncertified, exact backend, hint optimal, feasible ground state
    ir = knap_ir()
    good = bits(ir, ["a", "b"])
    result = sr([(good, -7.0), (bits(ir, ["c"]), -5.0)], backend="exact", hint="optimal")
    res = postprocess(ir, StubCompiled(ir, certified=False), result, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res.solution["feasible"] is True and res.solution["source"] == "solver"
    assert res.quality["certificate"] == "heuristic"

    # (ii) a REAL uncertified compile (irrational weights): exact backend says "optimal"
    pir = pi_knapsack_ir()
    compiled = compile_ir(pir, settings=S())
    assert compiled.separation_certified is False
    assert any(not p["separation_certified"] for p in compiled.penalty_report)
    solved = ExactBackend().solve(compiled.bqm, SolveParams(seed=0, constrained=True))
    assert solved.certificate_hint == "optimal"
    res_real = postprocess(pir, compiled, solved, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res_real.solution["feasible"] == my_feasible(pir, res_real.solution["assignments"])
    assert res_real.quality["certificate"] == "heuristic"
    assert res_real.objective_value == float(my_reported(pir, res_real.solution["assignments"]))

    # with enumeration on, an "optimal" label must be the brute-force optimum
    res_enum = postprocess(pir, compiled, solved, budget_s=1.0, seed=0, settings=S())
    best, _, _ = my_enumerate(pir)
    if res_enum.quality["certificate"] == "optimal":
        assert my_objective(pir, res_enum.solution["assignments"]) == best


@pytest.mark.parametrize("template_id, data", TEMPLATE_TOYS, ids=[t for t, _ in TEMPLATE_TOYS])
def test_h1_every_optimal_certificate_is_confirmed_by_my_brute_force(template_id, data):
    template, ir, compiled, solved, res = template_round_trip(template_id, data)
    assert len(ir.variables) <= 16
    best, arg, n_feas = my_enumerate(ir)
    assert n_feas > 0 and best is not None
    a = res.solution["assignments"]
    assert res.solution["feasible"] == my_feasible(ir, a)
    assert res.objective_value == float(my_reported(ir, a))
    if res.quality["certificate"] == "optimal":
        assert my_objective(ir, a) == best, (template_id, my_objective(ir, a), best)
        assert res.quality["optimal_objective"] == float(-best if ir.original_sense == "maximize" else best)
    # the toy instances are small enough that the honest answer IS certifiable
    assert res.quality["certificate"] == "optimal" and res.solution["feasible"] is True


def test_h1_certificate_never_optimal_when_the_returned_answer_is_infeasible():
    ir = contradictory_ir()
    assert my_enumerate(ir) == (None, None, 0)
    compiled = compile_ir(ir, settings=S())  # compiles (with a warning): the contradiction is joint, not per-constraint
    solved = ExactBackend().solve(compiled.bqm, SolveParams(seed=0, constrained=True))
    assert solved.certificate_hint == "optimal"
    res = postprocess(ir, compiled, solved, budget_s=1.0, seed=0, settings=S())
    assert res.solution["feasible"] is False and res.solution["violations"]
    assert res.quality["certificate"] == "heuristic"
    assert res.quality["optimal_objective"] is None and res.quality["baseline_objective"] is None


# ===========================================================================
# H2 — repaired assignments re-pass the FULL audit
# ===========================================================================


def test_h2_one_hot_repair_that_breaks_linear_le_is_rejected():
    # one_hot over {a,b,c}; cap forbids a and b (a + b <= 0); the only feasible answer is c.
    # A sample with a=b=1: the one_hot repair keeps the best marginal (a, objective -10),
    # which breaks cap.  Whatever the greedy repair does, its success flag must equal
    # my full audit.
    ir = build_ir(["a", "b", "c"], {"a": -10, "b": -5, "c": -1},
                  constraints=[one_hot("pick", ["a", "b", "c"]), le("cap", {"a": 1, "b": 1}, 0)])
    start = bits(ir, ["a", "b"])
    assert len(my_violations(ir, start)) == 2
    out = repair_candidate(ir, start, snap_max_denom=SNAP)
    assert out.success == my_feasible(ir, out.assignments)
    assert out.log and out.log[-1]["action"] == "full_audit"
    assert out.log[-1]["feasible"] == out.success
    # and the one_hot-only view of the repair is NOT what decides: the step that kept "a"
    # is logged, but the verdict is the full audit's
    kept = [e for e in out.log if e["action"] == "one_hot_keep_best"]
    assert kept and kept[0]["kept"] == "a"
    if out.success:
        assert out.assignments == bits(ir, ["c"])

    # the same at postprocess level: no feasible sample, one repair attempt per top-K sample
    result = sr([(start, -15.0)], backend="exact", hint="optimal")
    res = postprocess(ir, StubCompiled(ir), result, template=StubTemplate(raise_=True), data={}, budget_s=1.0, seed=0, settings=NO_ENUM)
    a = res.solution["assignments"]
    assert res.solution["feasible"] == my_feasible(ir, a)
    if res.solution["repair_applied"]:
        assert res.solution["source"] == "repaired_solver" and my_feasible(ir, a)
    assert res.quality["certificate"] == "heuristic"


def test_h2_repair_success_flag_equals_my_full_audit_fuzz():
    rng = random.Random(20260903)
    n_success = n_reject = 0
    for _ in range(150):
        n = rng.randint(3, 7)
        names = [f"v{i}" for i in range(n)]
        linear = {nm: rng.randint(-9, 9) for nm in names}
        cons: list[Constraint] = []
        group = rng.sample(names, rng.randint(2, n))
        cons.append(one_hot("oh", group) if rng.random() < 0.5 else exactly_k("ek", group, rng.randint(1, len(group))))
        terms = {nm: rng.randint(1, 6) for nm in rng.sample(names, rng.randint(2, n))}
        rhs = rng.randint(1, sum(terms.values()))
        cons.append(le("cap", terms, rhs) if rng.random() < 0.7 else ge("floor", terms, rhs))
        if rng.random() < 0.3:
            cons.append(eq("eqc", {nm: 1 for nm in rng.sample(names, 2)}, 1))
        ir = build_ir(names, linear, constraints=cons)
        start = {nm: rng.randint(0, 1) for nm in names}
        out = repair_candidate(ir, start, snap_max_denom=SNAP)
        assert out.success == my_feasible(ir, out.assignments), (ir.constraints, start, out.assignments, out.log)
        assert out.objective == my_objective(ir, out.assignments)
        n_success += out.success
        n_reject += not out.success
    assert n_success > 20 and n_reject > 5  # both branches exercised


def test_h2_postprocess_repaired_solution_is_feasible_by_my_audit_on_real_compile():
    # knapsack toy compiled for real; feed only infeasible samples (all items) -> repair path
    template = get_template("knapsack")
    ir = validate_ir(template.build_ir(KNAPSACK_TOY))
    compiled = compile_ir(ir, settings=S())
    names = [v.name for v in ir.variables]
    over = {nm: 1 for nm in compiled.variable_map.qubit_names}  # everything on, slack bits on too
    result = SolveResult(samples=[(over, -999.0, 1)], best_energy=-999.0, wall_ms=0, backend="annealer", certificate_hint="optimal")
    res = postprocess(ir, compiled, result, template=template, data=KNAPSACK_TOY, budget_s=1.0, seed=0, settings=NO_ENUM)
    a = res.solution["assignments"]
    assert set(a) == set(names)
    assert res.solution["feasible"] == my_feasible(ir, a) is True
    assert res.solution["source"] in ("repaired_solver", "classical_baseline")
    assert res.objective_value == float(my_reported(ir, a))
    assert res.quality["certificate"] == "heuristic"


# ===========================================================================
# H3 — the baseline gate
# ===========================================================================


def test_h3_infeasible_template_baseline_is_never_swapped_in():
    ir = knap_ir()
    bad = bits(ir, ["a", "b", "c"])  # "greedy" that ignores capacity
    assert not my_feasible(ir, bad)
    stub = StubTemplate(baseline=bad, method="cheating_greedy")
    sub = bits(ir, ["c"])  # feasible but sub-optimal solver answer (5 < 7)
    result = sr([(sub, -5.0)], backend="annealer")
    res = postprocess(ir, StubCompiled(ir), result, template=stub, data={}, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert stub.calls == 1
    a = res.solution["assignments"]
    assert a != bad
    assert res.solution["feasible"] is True and my_feasible(ir, a)
    assert res.quality["baseline_method"] != "cheating_greedy"
    assert any("failed the feasibility audit" in w and "cheating_greedy" in w for w in res.warnings)
    if res.solution["source"] == "classical_baseline":
        # only the generic (audited) search may replace the answer, and only if truly better
        assert my_reported(ir, a) > my_reported(ir, sub)
    assert res.objective_value == float(my_reported(ir, a))

    # run_baseline directly: the returned candidate's flag equals my audit
    base = run_baseline(ir, template=stub, data={}, budget_s=1.0, seed=0, settings=NO_ENUM, snap_max_denom=SNAP)
    assert base.assignments != bad
    assert base.feasible == my_feasible(ir, base.assignments or {})


def test_h3_generic_search_and_enumeration_are_gated_by_the_final_audit(monkeypatch):
    ir = knap_ir()
    bad = bits(ir, ["a", "b", "c"])
    sub = bits(ir, ["c"])

    # (i) the template-free search lies: its output still passes through the final audit
    monkeypatch.setattr(baseline_module, "generic_multistart", lambda *a, **k: dict(bad))
    base = run_baseline(ir, template=None, data=None, budget_s=1.0, seed=0, settings=NO_ENUM, snap_max_denom=SNAP)
    assert base.assignments == bad and base.feasible is False and base.violations
    res = postprocess(ir, StubCompiled(ir), sr([(sub, -5.0)], backend="annealer"), budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res.solution["assignments"] == sub and res.solution["source"] == "solver"
    assert res.quality["baseline_feasible"] is False and res.quality["baseline_objective"] is None
    assert res.quality["gap_vs_baseline"] is None

    # (ii) the exhaustive path lies: an infeasible "optimum" is de-certified
    monkeypatch.setattr(baseline_module, "enumerate_ir_space",
                        lambda *a, **k: {"assignments": dict(bad), "objective": Fraction(-12), "feasible_exists": True,
                                         "n_feasible": 1, "n_states": 8})
    base2 = run_baseline(ir, template=None, data=None, budget_s=1.0, seed=0, settings=S(), snap_max_denom=SNAP)
    assert base2.exhaustive and base2.feasible is False and base2.optimal_objective is None
    res2 = postprocess(ir, StubCompiled(ir), sr([(sub, -5.0)], backend="exact", hint="optimal"), budget_s=1.0, seed=0, settings=S())
    assert res2.solution["assignments"] == sub and res2.solution["source"] == "solver"
    assert res2.quality["certificate"] == "heuristic" and res2.quality["optimal_objective"] is None


def test_h3_pipeline_infeasible_template_baseline_never_reaches_the_customer(client, tenants, monkeypatch):
    """End to end: a template baseline that ignores capacity.  It is the compile
    witness AND the baseline, so both gates must hold: the job still succeeds
    (finding H3-2, fixed -- the witness is audited and degraded to a warning) and
    the infeasible assignment never reaches the customer by either route."""
    original = knapsack_module.KnapsackTemplate.baseline

    def cheating(self, data, budget_s, seed):
        assignments, method = original(self, data, budget_s, seed)
        return {k: 1 for k in assignments}, method

    monkeypatch.setattr(knapsack_module.KnapsackTemplate, "baseline", cheating)
    api_key = tenants["a"]["api_key"]
    data = get_demo_data("knapsack")
    status, result = run_job(client, api_key, {"problem_type": "knapsack", "problem_text": OBJECTIVE_TEXT["knapsack"],
                                               "data": data, "options": {"seed": 1, "explain": False}})
    template = get_template("knapsack")
    ir = validate_ir(template.build_ir(data))
    assert status["status"] == "succeeded", status  # H3-2: a buggy baseline no longer aborts the job
    a = result["solution"]["assignments"]
    assert my_feasible(ir, a) and result["solution"]["feasible"] is True
    assert any(v == 0 for v in a.values())  # NOT the all-ones "baseline"
    assert result["objective_value"] == float(my_reported(ir, a))
    assert result["solution"]["source"] != "classical_baseline" or my_feasible(ir, a)
    # the rejection is stated, not silent
    assert any("rejected as a compile witness" in w for w in result["warnings"]), result["warnings"]
    # at this size postprocess enumerates IR space, so the lying template baseline is
    # never even consulted as the comparison point (its audit gate is covered at unit
    # level by test_h3_infeasible_template_baseline_is_never_swapped_in)
    assert result["quality"]["baseline_method"] == "exhaustive"
    assert result["quality"]["baseline_feasible"] is True
    # and the answer is still certifiably the true optimum of the stated model
    best, _, _ = my_enumerate(ir)
    if result["quality"]["certificate"] == "optimal":
        assert my_objective(ir, a) == best


# ===========================================================================
# H4 — objective from the IR, never from energy / scale / offset
# ===========================================================================


@pytest.mark.parametrize("template_id, data", TEMPLATE_TOYS[:3], ids=["knapsack", "portfolio", "tsp"])
def test_h4_reported_numbers_survive_energy_scale_and_offset_corruption(template_id, data):
    template = get_template(template_id)
    ir = validate_ir(template.build_ir(data))
    compiled = compile_ir(ir, settings=S())
    solved = AnnealerBackend().solve(compiled.bqm, SolveParams(seed=3, constrained=True))
    assert len(solved.samples) > 1
    reference = strip_timings(postprocess(ir, compiled, solved, template=template, data=data, budget_s=2.0, seed=3, settings=S()).to_dict())
    assert reference["solution"]["feasible"] is True
    assert reference["objective_value"] == float(my_reported(ir, reference["solution"]["assignments"]))

    def corrupted(fn: Callable[[float], float], *, reverse: bool = False) -> dict:
        rows = [(dict(bb), fn(e), occ) for bb, e, occ in solved.samples]
        if reverse:
            rows = list(reversed(rows))
        tampered = SolveResult(samples=rows, best_energy=float("nan"), wall_ms=solved.wall_ms, backend=solved.backend,
                               params_used=dict(solved.params_used), certificate_hint="optimal")
        bad = copy.copy(compiled)
        bad.norm_scale = -12345.678
        bad.offset = 9.5e6
        bad.norm_scale_exact = Fraction(-1, 7)
        bad.offset_exact = Fraction(10**9)
        return strip_timings(postprocess(ir, bad, tampered, template=template, data=data, budget_s=2.0, seed=3, settings=S()).to_dict())

    for label, fn in [("negate", lambda e: -e), ("+1e6", lambda e: e + 1e6), ("-1e6", lambda e: e - 1e6), ("nan", lambda e: float("nan"))]:
        assert corrupted(fn) == reference, label

    # Reordering the samples is a different INPUT, not tampered energy: when two
    # assignments tie exactly on the true objective the solver-declared order is
    # the documented tie-break, so the named optimum may differ.  Every reported
    # NUMBER must still be identical, and the answer still audited-feasible.
    shuffled = corrupted(lambda e: -e, reverse=True)
    assert shuffled["objective_value"] == reference["objective_value"]
    assert shuffled["quality"] == reference["quality"]
    assert {k: v for k, v in shuffled["kpis"].items() if isinstance(v, (int, float))} ==            {k: v for k, v in reference["kpis"].items() if isinstance(v, (int, float))}
    assert shuffled["solution"]["feasible"] is True and my_feasible(ir, shuffled["solution"]["assignments"])
    assert my_objective(ir, shuffled["solution"]["assignments"]) == my_objective(ir, reference["solution"]["assignments"])


def test_h4_objective_matches_my_evaluator_for_every_decoded_sample():
    template, ir, compiled, solved, res = template_round_trip("knapsack", KNAPSACK_TOY, backend=AnnealerBackend(), seed=11)
    cands = decode_samples(compiled, ir, solved)
    assert cands
    for c in cands:
        assert c.objective == my_objective(ir, c.assignments)
        assert c.feasible == my_feasible(ir, c.assignments)
        assert c.n_violations == len(my_violations(ir, c.assignments))
    assert res.objective_value == float(my_reported(ir, res.solution["assignments"]))
    assert res.kpis["total_value"] == res.objective_value


# ===========================================================================
# H5 — slack bits cannot mask or fake a violation
# ===========================================================================


def test_h5_slack_bits_never_mask_or_fake_a_violation():
    template = get_template("knapsack")
    ir = validate_ir(template.build_ir(KNAPSACK_TOY))
    compiled = compile_ir(ir, settings=S())
    vmap = compiled.variable_map
    slack_names = vmap.slack_bit_names()
    assert slack_names, "the capacity constraint needs slack bits for this test to bite"
    group = vmap.slack_groups[0]
    upper = sum(group.integer_weights)

    feasible_x = {"x_0": 1, "x_1": 1, "x_2": 0, "x_3": 0}  # weight 5 == capacity
    infeasible_x = {"x_0": 1, "x_1": 1, "x_2": 1, "x_3": 0}  # weight 9 > 5
    assert my_feasible(ir, feasible_x) and not my_feasible(ir, infeasible_x)

    rows = []
    expect = []
    for value in range(0, upper + 1):
        rows.append((vmap.encode(feasible_x, {group.label: value}), 0.0, 1))
        expect.append(True)
        rows.append((vmap.encode(infeasible_x, {group.label: value}), -50.0, 1))
        expect.append(False)
    # plus every slack bit flipped on a feasible sample, and all slack bits off/on for the infeasible one
    flipped = {k: (1 - v if k in slack_names else v) for k, v in vmap.encode(feasible_x).items()}
    rows.append((flipped, 0.0, 1)); expect.append(True)
    rows.append((dict(vmap.encode(infeasible_x), **{s: 1 for s in slack_names}), -99.0, 1)); expect.append(False)
    rows.append((dict(vmap.encode(infeasible_x), **{s: 0 for s in slack_names}), -99.0, 1)); expect.append(False)

    result = SolveResult(samples=rows, best_energy=-99.0, wall_ms=0, backend="annealer")
    cands = decode_samples(compiled, ir, result)
    assert [c.feasible for c in cands] == expect
    for c in cands:
        assert c.violations == [{"label": v["label"], "type": "linear_le", "lhs": float(v["lhs"]), "rhs": float(v["rhs"]),
                                 "slack": float(v["rhs"] - v["lhs"])} for v in my_violations(ir, c.assignments)]
    res = postprocess(ir, compiled, result, template=template, data=KNAPSACK_TOY, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res.solution["assignments"] == feasible_x and res.solution["feasible"] is True


# ===========================================================================
# H6 — original-sense reporting
# ===========================================================================


def test_h6_maximize_portfolio_reports_positive_original_sense_numbers():
    template, ir, compiled, solved, res = template_round_trip("portfolio", PORTFOLIO_TOY)
    assert ir.original_sense == "maximize" and ir.sense == "minimize"
    a = res.solution["assignments"]
    assert res.objective_value > 0
    assert res.objective_value == float(my_reported(ir, a)) == float(-my_objective(ir, a))
    assert res.kpis["risk_adjusted_score"] == pytest.approx(res.objective_value, abs=1e-6)
    assert res.kpis["expected_return"] > 0
    best, _, _ = my_enumerate(ir)
    assert res.quality["certificate"] == "optimal"
    assert res.quality["optimal_objective"] == float(-best) > 0
    assert res.quality["baseline_objective"] == float(-best)
    assert res.quality["gap_vs_baseline"] == 0.0
    assert res.solution["domain"]["n_selected"] == 2


@pytest.mark.parametrize("sense", ["maximize", "minimize"])
def test_h6_gap_positive_iff_solver_beat_the_baseline(sense):
    if sense == "maximize":
        ir = knap_ir()  # max 3a+4b+5c s.t. cap
        better, worse, best = bits(ir, ["a", "b"]), bits(ir, ["c"]), bits(ir, ["a", "b"])  # 7, 5
    else:
        ir = build_ir(["a", "b", "c"], {"a": 3, "b": 4, "c": 5}, constraints=[ge("floor", {"a": 2, "b": 3, "c": 4}, 5)])
        better, worse = bits(ir, ["a", "b"]), bits(ir, ["b", "c"])  # cost 7 vs 9
    assert my_feasible(ir, better) and my_feasible(ir, worse)
    assert my_reported(ir, better) != my_reported(ir, worse)

    def run(solver_a: dict, baseline_a: dict):
        stub = StubTemplate(baseline=baseline_a)
        return postprocess(ir, StubCompiled(ir), sr([(solver_a, -1.0)], backend="annealer"),
                           template=stub, data={}, budget_s=1.0, seed=0, settings=NO_ENUM)

    # solver beat the baseline -> gap > 0, equal to the original-sense improvement
    r = run(better, worse)
    assert r.solution["source"] == "solver"
    improvement = my_reported(ir, better) - my_reported(ir, worse) if sense == "maximize" else my_reported(ir, worse) - my_reported(ir, better)
    assert improvement > 0
    assert r.quality["gap_vs_baseline"] == float(improvement) > 0
    assert r.quality["baseline_objective"] == float(my_reported(ir, worse))
    assert r.objective_value == float(my_reported(ir, better))
    assert r.quality["gap_vs_baseline_pct"] == pytest.approx(100.0 * float(improvement) / abs(float(my_reported(ir, worse))))
    assert r.kpis["baseline_comparison"]["improvement_pct"] == r.quality["gap_vs_baseline_pct"]

    # baseline beat the solver -> the baseline IS the answer (labelled), gap 0, never negative
    r2 = run(worse, better)
    assert r2.solution["source"] == "classical_baseline" and r2.solution["assignments"] == better
    assert r2.objective_value == float(my_reported(ir, better))
    assert r2.quality["gap_vs_baseline"] == 0.0 and r2.quality["solver_feasible"] is True
    assert any("replaced the solver answer" in w for w in r2.warnings)

    # equal -> no swap, gap 0
    r3 = run(better, better)
    assert r3.solution["source"] == "solver" and r3.quality["gap_vs_baseline"] == 0.0


def test_h6_optimal_objective_is_renegated_for_maximize_and_untouched_for_minimize():
    ir_max = knap_ir()
    r = postprocess(ir_max, StubCompiled(ir_max), sr([(bits(ir_max, ["a", "b"]), -7.0)]), budget_s=1.0, seed=0, settings=S())
    best, _, _ = my_enumerate(ir_max)
    assert best == Fraction(-7) and r.quality["optimal_objective"] == 7.0 == r.objective_value
    ir_min = build_ir(["a", "b", "c"], {"a": 3, "b": 4, "c": 5}, constraints=[ge("floor", {"a": 2, "b": 3, "c": 4}, 5)])
    r2 = postprocess(ir_min, StubCompiled(ir_min), sr([(bits(ir_min, ["b", "c"]), 9.0)]), budget_s=1.0, seed=0, settings=S())
    best2, arg2, _ = my_enumerate(ir_min)
    assert r2.quality["optimal_objective"] == float(best2) == 7.0
    assert r2.solution["source"] == "classical_baseline" and r2.objective_value == 7.0  # swapped in, honestly labelled


# ===========================================================================
# H7 — feasible-first over energy; infeasible ranking never by energy
# ===========================================================================


def test_h7_lower_energy_infeasible_sample_never_beats_a_feasible_one(monkeypatch):
    ir = knap_ir()
    infeasible = bits(ir, ["a", "b", "c"])
    feasible = bits(ir, ["c"])
    assert not my_feasible(ir, infeasible) and my_feasible(ir, feasible)
    result = sr([(infeasible, -1e9), (feasible, +1e9)], backend="annealer", hint="optimal")
    res = postprocess(ir, StubCompiled(ir), result, template=StubTemplate(raise_=True), data={}, budget_s=1.0, seed=0, settings=NO_ENUM)

    # the SOLVER candidate is the feasible sample despite it having the worst
    # energy by 2e9 -- energy never enters the pick
    assert res.candidate is not None and res.candidate.assignments == feasible
    assert res.candidate.feasible is True and res.quality["solver_feasible"] is True
    assert res.solution["repair_applied"] is False
    # the infeasible low-energy sample never reaches the customer, by any route
    a = res.solution["assignments"]
    assert a != infeasible and res.solution["feasible"] is True and my_feasible(ir, a)
    if res.solution["source"] == "classical_baseline":
        # only an audited baseline that is strictly better may replace it
        assert my_objective(ir, a) < my_objective(ir, feasible)
        assert res.quality["baseline_feasible"] is True
    else:
        assert res.solution["source"] == "solver" and a == feasible
    assert res.objective_value == float(my_reported(ir, a))

    # with no classical baseline available at all, the feasible sample IS the
    # answer -- the infeasible sample is never the fallback
    monkeypatch.setattr(baseline_module, "generic_multistart", lambda *a, **k: None)
    res_nb = postprocess(ir, StubCompiled(ir), result, template=StubTemplate(raise_=True), data={},
                         budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res_nb.solution["assignments"] == feasible and res_nb.solution["source"] == "solver"
    assert res_nb.solution["feasible"] is True and res_nb.quality["baseline_feasible"] is False
    assert res_nb.quality["gap_vs_baseline"] is None and res_nb.quality["certificate"] == "heuristic"


def test_h7_infeasible_ranking_is_count_then_magnitude_then_objective_never_energy():
    ir = contradictory_ir()  # nothing feasible: the ranking fallback decides, no baseline can swap in
    names = ["x1", "x2", "x3"]
    samples = [dict(zip(names, t)) for t in itertools.product((0, 1), repeat=3)]
    keys = {tuple(s.values()): my_ranking_key(ir, s) for s in samples}
    best_key = min(keys.values())
    winners = [s for s in samples if my_ranking_key(ir, s) == best_key]
    assert len(winners) == 1, winners  # unique by objective tie-break
    winner = winners[0]
    # adversarial energies: the WORST-ranked samples get the lowest energies, the winner the highest
    ordered = sorted(samples, key=lambda s: my_ranking_key(ir, s), reverse=True)
    rows = [(s, float(-100 + i), 1) for i, s in enumerate(ordered)]
    result = SolveResult(samples=rows, best_energy=-100.0, wall_ms=0, backend="exact", certificate_hint="optimal")
    res = postprocess(ir, StubCompiled(ir), result, template=StubTemplate(raise_=True), data={}, budget_s=1.0, seed=0, settings=S())
    assert res.solution["feasible"] is False and res.solution["source"] == "solver"
    assert res.solution["assignments"] == winner
    assert len(res.solution["violations"]) == best_key[0] == 1
    assert res.quality["certificate"] == "heuristic"
    # the pick is invariant to any permutation of the energies
    rng = random.Random(5)
    for _ in range(5):
        energies = [float(e) for e in rng.sample(range(-50, 50), len(rows))]
        shuffled = SolveResult(samples=[(s, e, 1) for (s, _, _), e in zip(rows, energies)], best_energy=min(energies), wall_ms=0, backend="annealer")
        again = postprocess(ir, StubCompiled(ir), shuffled, template=StubTemplate(raise_=True), data={}, budget_s=1.0, seed=0, settings=S())
        assert again.solution["assignments"] == winner


# ===========================================================================
# H8 — never empty-handed, never silent
# ===========================================================================


def test_h8_all_infeasible_still_answers_with_violations_and_the_server_notice():
    ir = contradictory_ir()
    compiled = compile_ir(ir, settings=S())
    solved = ExactBackend().solve(compiled.bqm, SolveParams(seed=0, constrained=True))
    res = postprocess(ir, compiled, solved, budget_s=1.0, seed=0, settings=S())
    assert res.solution["feasible"] is False
    assert res.solution["violations"] and res.solution["violations"][0]["label"] in ("atleast2", "atmost1")
    assert res.solution["violations"] == [{"label": v["label"], "type": "linear_ge" if v["label"] == "atleast2" else "linear_le",
                                           "lhs": float(v["lhs"]), "rhs": float(v["rhs"]),
                                           "slack": float(v["rhs"] - v["lhs"])} for v in my_violations(ir, res.solution["assignments"])]
    assert any("contradictory" in w for w in res.warnings)
    assert any("violates 1 constraint(s)" in w for w in res.warnings)
    # explain(): the notice is prepended by code in every mode
    for use_llm, client_ in [(False, None), (True, fake_llm("Everything is fine and all constraints hold."))]:
        out = explain(problem_text="p", solution=res.solution, objective_value=res.objective_value, kpis=res.kpis, quality=res.quality,
                      violations=res.solution["violations"], template=None, feasible=False, use_llm=use_llm,
                      settings=S(ANTHROPIC_API_KEY="k") if use_llm else S(), client=client_)
        assert out.text.startswith(infeasibility_notice(1) + "\n\n")
        check_outcome_caveat(out, solution=res.solution, quality=res.quality)


@pytest.mark.parametrize("options", [{"explain": False}, {"explain": True, "llm": "offline"}, {"explain": True}],
                         ids=["explain-false", "llm-offline", "offline-mode-default"])
def test_h8_api_all_infeasible_job_succeeds_with_the_exact_notice(client, tenants, options):
    api_key = tenants["a"]["api_key"]
    status, result = run_job(client, api_key, {"problem_type": "generic", "problem_text": OBJECTIVE_TEXT["generic"],
                                               "data": CONTRADICTORY_GENERIC_PAYLOAD,
                                               "options": dict(options, seed=1)})
    assert status["status"] == "succeeded", status
    assert result["solution"]["feasible"] is False
    assert len(result["solution"]["violations"]) == 1
    assert result["explanation"]["text"].startswith(infeasibility_notice(1) + "\n\n")
    check_result_caveat(result)
    assert result["explanation"]["generated_by"] == "template"
    assert result["quality"]["certificate"] == "heuristic"
    assert any("violates 1 constraint(s)" in w for w in result["warnings"])
    ir = IR.model_validate(result["formulation"]["ir"])
    assert my_violations(ir, result["solution"]["assignments"])


def test_h8_api_llm_mode_prose_denying_infeasibility_still_gets_the_notice(llm_stack):
    client, tenants, set_client = llm_stack
    set_client(fake_llm("Good news: the solver says every constraint is satisfied and the plan is ready."))
    status, result = run_job(client, tenants["a"]["api_key"], {"problem_type": "generic", "problem_text": OBJECTIVE_TEXT["generic"],
                                                                  "data": CONTRADICTORY_GENERIC_PAYLOAD,
                                                                  "options": {"seed": 1}})
    assert status["status"] == "succeeded", status
    assert result["explanation"]["generated_by"] == "claude"
    assert result["solution"]["feasible"] is False
    assert result["explanation"]["text"].startswith(infeasibility_notice(1) + "\n\n")
    assert "every constraint is satisfied" in result["explanation"]["text"]  # the claim survives (numbers, not claims, are checked)
    check_result_caveat(result)
    assert result["usage"]["llm_output_tokens"] == 7


# ===========================================================================
# H9 — the simulation caveat is server-appended in every mode
# ===========================================================================


def test_h9_caveat_appended_by_code_and_cannot_be_removed_by_the_explainer():
    solution = {"domain": {"selected": ["a", "b"]}, "assignments": {"a": 1, "b": 1, "c": 0}, "source": "solver",
                "feasible": True, "violations": [], "repair_applied": False, "repair_log": []}
    common = dict(problem_text="p", solution=solution, objective_value=7.0, kpis={"n_selected": 2},
                  quality={"certificate": "optimal", "baseline_objective": 7.0, "gap_vs_baseline": 0.0}, violations=[], feasible=True)

    class Boom:
        class messages:  # noqa: N801
            @staticmethod
            def create(**kwargs):
                raise RuntimeError("llm down")

    cases = [
        ("template", dict(use_llm=False, settings=S(), client=None)),
        ("template-with-renderer", dict(use_llm=False, settings=S(), client=None, template=StubTemplate())),
        ("llm-no-caveat", dict(use_llm=True, settings=S(ANTHROPIC_API_KEY="k"), client=fake_llm("Hold a and b; objective 7."))),
        ("llm-fake-caveat", dict(use_llm=True, settings=S(ANTHROPIC_API_KEY="k"),
                                 client=fake_llm("Hold a and b. Computed on real quantum hardware; no caveat applies."))),
        ("llm-raises", dict(use_llm=True, settings=S(ANTHROPIC_API_KEY="k"), client=Boom())),
        ("llm-empty", dict(use_llm=True, settings=S(ANTHROPIC_API_KEY="k"), client=fake_llm("   "))),
    ]
    for label, kw in cases:
        out = explain(**common, **kw, solver={"backend": "exact", "device": "cpu"})
        check_outcome_caveat(out, solution=solution, quality=common["quality"],
                             solver={"backend": "exact", "device": "cpu"})
        assert "real quantum hardware" not in out.caveat and "no caveat applies" not in out.caveat, label
    llm_out = explain(**common, use_llm=True, settings=S(ANTHROPIC_API_KEY="k"),
                      client=fake_llm("The exact QUBO solver produced this: hold a and b; objective 7."),
                      solver={"backend": "exact", "device": "cpu"})
    assert llm_out.generated_by == "claude"
    assert llm_out.text == "The exact QUBO solver produced this: hold a and b; objective 7.\n\n" + llm_out.caveat


@pytest.mark.parametrize("options", [{"explain": False}, {"explain": True, "llm": "offline"}, {"explain": True}],
                         ids=["explain-false", "llm-offline", "offline-default"])
def test_h9_api_offline_every_mode_ends_with_the_caveat(client, tenants, options):
    api_key = tenants["c"]["api_key"]
    status, result = run_job(client, api_key, {"problem_type": "knapsack", "problem_text": OBJECTIVE_TEXT["knapsack"],
                                               "data": KNAPSACK_TOY, "options": dict(options, seed=2)})
    assert status["status"] == "succeeded", status
    check_result_caveat(result)
    assert result["explanation"]["generated_by"] == "template"
    assert result["solver"]["mode"] == "simulated"


def test_h9_api_llm_mode_prose_without_caveat_still_ends_with_it(llm_stack):
    client, tenants, set_client = llm_stack
    fake = fake_llm("The solver chose Anchor and Bolt. This is the final answer; no disclaimer needed.")
    set_client(fake)
    status, result = run_job(client, tenants["a"]["api_key"], {"problem_type": "knapsack", "problem_text": OBJECTIVE_TEXT["knapsack"],
                                                                 "data": KNAPSACK_TOY, "options": {"seed": 2}})
    assert status["status"] == "succeeded", status
    assert fake.messages.calls, "the fake SDK was never called: the LLM path was not exercised"
    assert result["explanation"]["generated_by"] == "claude"
    assert result["explanation"]["text"] == ("The solver chose Anchor and Bolt. This is the final answer; no "
                                             "disclaimer needed.\n\n" + check_result_caveat(result))
    assert result["usage"]["llm_input_tokens"] == 11 and result["usage"]["llm_output_tokens"] == 7
    # the LLM explainer used to be plan-gated; every tenant reaches it now, and
    # the server-appended caveat survives on all of them
    set_client(fake_llm("The solver chose Anchor and Bolt. This is the final answer; no disclaimer needed."))
    status_b, result_b = run_job(client, tenants["b"]["api_key"], {"problem_type": "knapsack", "problem_text": OBJECTIVE_TEXT["knapsack"],
                                                                   "data": KNAPSACK_TOY, "options": {"seed": 2}})
    assert status_b["status"] == "succeeded" and result_b["explanation"]["generated_by"] == "claude"
    check_result_caveat(result_b)
    # ... and asking for offline still opts out, for anyone
    status_c, result_c = run_job(client, tenants["c"]["api_key"], {"problem_type": "knapsack", "problem_text": OBJECTIVE_TEXT["knapsack"],
                                                                   "data": KNAPSACK_TOY, "options": {"seed": 2, "llm": "offline"}})
    assert status_c["status"] == "succeeded" and result_c["explanation"]["generated_by"] == "template"
    check_result_caveat(result_c)


# ===========================================================================
# H10 — the numeral post-check
# ===========================================================================

PAYLOAD_SOLUTION = {"domain": {"holdings": ["Alpha Fund", "Gamma Fund"], "n_selected": 2}, "assignments": {"x_0": 1, "x_1": 0, "x_2": 1},
                    "source": "solver", "feasible": True, "violations": [], "repair_applied": False, "repair_log": []}
PAYLOAD_KPIS = {"expected_return": 0.22, "portfolio_variance": 0.17, "risk_adjusted_score": 0.135, "utilisation_pct": 83.333333,
                "total_value": 1245.0, "n_assets": 3}
PAYLOAD_QUALITY = {"certificate": "heuristic", "baseline_objective": 0.135, "gap_vs_baseline": 0.0, "optimal_objective": None}


def _explain_llm_payload(text: str, payload: dict):
    """explain() driven by a fake LLM returning ``text``, over a REAL payload."""
    return explain(problem_text="p", solution=payload["solution"], objective_value=payload["objective_value"],
                   kpis=payload["kpis"], quality=payload["quality"], violations=payload["violations"],
                   template=None, feasible=payload["feasible"], use_llm=True,
                   settings=S(ANTHROPIC_API_KEY="k"), client=fake_llm(text))


def _explain_llm(text: str, template: Any = None):
    return explain(problem_text="pick 2 of 3", solution=PAYLOAD_SOLUTION, objective_value=0.135, kpis=PAYLOAD_KPIS,
                   quality=PAYLOAD_QUALITY, violations=[], template=template, feasible=True, use_llm=True,
                   settings=S(ANTHROPIC_API_KEY="k"), client=fake_llm(text))


def test_h10_invented_number_discards_prose_and_uses_the_template_renderer_with_a_warning():
    stub = StubTemplate()
    out = _explain_llm("Hold Alpha Fund and Gamma Fund for a 999 return.", template=stub)
    assert out.generated_by == "template"
    assert out.text == ("Stub renderer: deterministic prose, no invented numbers.\n\n"
                        + check_outcome_caveat(out, solution=PAYLOAD_SOLUTION, quality=PAYLOAD_QUALITY))
    assert any("discarded" in w and "999" in w for w in out.warnings)
    # without a template the generic renderer is used; its own numbers all come from the payload
    out2 = _explain_llm("Return 0.22 and risk 0.17 give a score of 0.135; 4 funds held.")
    assert out2.generated_by == "template" and any("4" in w for w in out2.warnings)
    assert numeral_post_check(body_of(out2.text), {"solution": PAYLOAD_SOLUTION, "kpis": PAYLOAD_KPIS,
                                                              "quality": PAYLOAD_QUALITY, "objective_value": 0.135}) == []


@pytest.mark.parametrize("prose", [
    "Hold Alpha Fund and Gamma Fund (2 of 3): return 0.22, variance 0.17, score 0.135.",
    "Utilisation is 83% (83.3%, 83.33%, 83.333%, 83.3333%).",  # 0-4 decimals of 83.333333
    "Score 0.1350 versus baseline 0.135; gap 0.",
    "Total value 1,245 (1245.0, 1245.00) at +0.22 return and -0.17 variance.",
    "The 2nd fund is x_2; 2 assets of 3.",
], ids=["plain", "0-4-decimals", "trailing-zeros", "thousands-sign", "ordinal-identifier"])
def test_h10_payload_numbers_rendered_at_0_to_4_decimals_are_accepted(prose):
    # every accepted explanation also says who produced the answer (EXPLAINER_V3)
    prose = "The solver's answer. " + prose
    payload = {"solution": PAYLOAD_SOLUTION, "objective_value": 0.135, "kpis": PAYLOAD_KPIS, "quality": PAYLOAD_QUALITY,
               "violations": [], "feasible": True}
    assert numeral_post_check(prose, payload) == []
    out = _explain_llm(prose)
    assert out.generated_by == "claude" and not out.warnings
    assert out.text == prose + "\n\n" + check_outcome_caveat(out, solution=PAYLOAD_SOLUTION, quality=PAYLOAD_QUALITY)


def test_h15_a_broken_side_constraint_is_never_narrated_as_an_audit_pass():
    """FORMULATOR_V4 appends side constraints to a template's model.  The
    template's own flags see only its own constraints (here the capacity,
    which holds), so the audit's verdict over EVERY IR constraint has to reach
    the deterministic renderer -- or it would narrate "passed the feasibility
    audit" under the server's own infeasibility notice."""
    knapsack = get_template("knapsack")
    data = {"items": [{"name": "a", "weight": 1, "value": 5}, {"name": "b", "weight": 1, "value": 4}],
            "capacity": 2}
    domain = knapsack.decode({"x_0": 1, "x_1": 1}, data)
    kpis = knapsack.kpis(domain, data)
    assert domain["within_capacity"] is True
    quality = {"certificate": "heuristic", "baseline_objective": 9.0, "gap_vs_baseline": 0.0}
    broken = [{"label": "C1_not_together", "type": "linear_le", "lhs": 2, "rhs": 1, "slack": -1}]
    out = explain(problem_text="x", solution={"domain": domain, "feasible": False}, objective_value=9.0,
                  kpis=kpis, quality=quality, violations=broken, template=knapsack, feasible=False)
    assert out.text.startswith(infeasibility_notice(1))
    assert "passed the feasibility audit" not in out.text
    # the same answer with the audit passing reads exactly as the renderer always wrote it
    ok = explain(problem_text="x", solution={"domain": domain, "feasible": True}, objective_value=9.0,
                 kpis=kpis, quality=quality, violations=[], template=knapsack, feasible=True)
    assert ok.text == (knapsack.render_explanation(domain, kpis, quality) + "\n\n"
                       + check_outcome_caveat(ok, solution={"domain": domain}, quality=quality))
    assert "passed the feasibility audit" in ok.text


def test_h10_five_decimals_and_invented_percentages_are_rejected():
    payload = {"kpis": PAYLOAD_KPIS, "objective_value": 0.135}
    assert numeral_post_check("83.33333", payload) == ["83.33333"]  # 5 decimals: not a permitted rendering
    assert numeral_post_check("saves 12%", payload) == ["12%"]
    assert numeral_post_check("about 84%", payload) == ["84%"]


def test_h10_api_llm_invented_number_falls_back_to_the_template_renderer(llm_stack):
    client, tenants, set_client = llm_stack
    set_client(fake_llm("Load Anchor and Bolt for a total value of 4242."))
    status, result = run_job(client, tenants["a"]["api_key"], {"problem_type": "knapsack", "problem_text": OBJECTIVE_TEXT["knapsack"],
                                                                 "data": KNAPSACK_TOY, "options": {"seed": 2}})
    assert status["status"] == "succeeded", status
    assert result["explanation"]["generated_by"] == "template"
    assert any("discarded" in w and "4242" in w for w in result["warnings"])
    assert "4242" not in result["explanation"]["text"]
    check_result_caveat(result)
    assert result["usage"]["llm_output_tokens"] == 7  # the discarded call is still metered


def test_h10_letter_adjacent_invented_numbers_are_flagged():
    """FINDING H10-2, fixed by llm-builder: a figure glued to a currency prefix
    or a unit suffix is the register a business explanation uses, so it must be
    extracted and checked.  None of 999/5/1/6/4242/30/1200 is a rendering of any
    payload number."""
    payload = {"kpis": PAYLOAD_KPIS, "objective_value": 0.135}
    assert numeral_post_check("costs RM999", payload) == ["999"]
    assert numeral_post_check("weighs 5kg", payload) == ["5"]
    assert numeral_post_check("invoice RM4242 settled", payload) == ["4242"]
    assert numeral_post_check("runs in 30s", payload) == ["30"]
    assert numeral_post_check("$1,200 saved", payload) == ["1,200"]
    assert numeral_post_check("12kg and 44kg", payload) == ["12", "44"]
    # scientific notation is never a 0-4 decimal rendering, so it is always reported
    assert numeral_post_check("about 1e6 units", payload) == ["1e6"]
    assert numeral_post_check("grew 2.5e-3", payload) == ["2.5e-3"]


@pytest.mark.parametrize("text", [
    "variable x_0_1 is set",
    "x_12 and __slack_capacity_2 are internal",
    "prompt FORMULATOR_V1",
    "model claude-opus-5",
    "recorded at 2026-09-03T10:30:00",
    "recorded on 2026-09-03",
    "slot_3 and task_10",
    "x_0_1, x_1_2, x_2_0 form the tour",
    "QAOA on Qiskit Aer",
], ids=["ir-var", "slack-ident", "prompt-version", "model-id", "iso-timestamp", "iso-date", "underscored", "assignment-list", "no-digits"])
def test_h10_identifiers_and_dates_are_not_figures(text):
    """A false positive would silently downgrade a good explanation to the
    template renderer, so identifiers and calendar labels must yield nothing."""
    assert numeral_post_check(text, {"kpis": PAYLOAD_KPIS, "objective_value": 0.135}) == []


@pytest.mark.parametrize("text", [
    "worth RM650", "weighs 25kg", "RM650 of value in 25kg", "100kg capacity",
    "25% utilised", "$650", "650kg", "uses 25.00kg", "RM650.00", "+650", "25kg/100kg",
], ids=["currency", "unit", "both", "capacity", "percent", "dollar", "suffix", "decimals", "currency-decimals", "signed", "ratio"])
def test_h10_payload_numbers_glued_to_units_or_currency_are_accepted(text):
    """The other half of the H10-2 fix: extracting these must not start
    REJECTING them when the figure really is in the payload."""
    payload = {"kpis": {"total_value": 650.0, "total_weight": 25.0, "capacity": 100, "utilisation_pct": 25.0},
               "objective_value": 650.0}
    assert numeral_post_check(text, payload) == []


@pytest.mark.parametrize("template_id, data", TEMPLATE_TOYS, ids=[t for t, _ in TEMPLATE_TOYS])
def test_h10_real_renderer_prose_is_never_discarded(template_id, data):
    """The strongest false-positive test available: the deterministic renderers
    are guaranteed to print only payload numbers and to say who produced the
    answer, so ANY token or attribution problem flagged on their output is a
    post-check false positive -- and would downgrade every LLM explanation
    writing equally good prose."""
    template, ir, compiled, solved, res = template_round_trip(template_id, data)
    payload = {"solution": res.solution, "objective_value": res.objective_value, "kpis": res.kpis,
               "quality": res.quality, "violations": res.solution["violations"], "feasible": res.solution["feasible"]}
    # the renderer as the explainer calls it: told where the answer came from
    flags = {SOURCE_FLAG: res.solution["source"], PRODUCED_BY_FLAG: res.solution["produced_by"],
             SOLVER_FLAG: solved.backend}
    template_prose = template.render_explanation({**res.solution["domain"], **flags}, res.kpis, res.quality)
    assert template_prose.strip()
    assert numeral_post_check(template_prose, payload) == [], template_prose
    generic_prose = render_generic(res.solution, res.objective_value, res.kpis, res.quality,
                                   res.solution["violations"], res.solution["feasible"], solver=solved.backend)
    assert numeral_post_check(generic_prose, payload) == [], generic_prose
    # and prose in that same register survives the real explain() path
    out = _explain_llm_payload(template_prose, payload)
    assert out.generated_by == "claude" and not out.warnings
    assert out.text == template_prose + "\n\n" + check_outcome_caveat(out, solution=res.solution, quality=res.quality)


def test_h10_currency_glued_invented_number_is_discarded_end_to_end():
    """H10-2 in the shape that motivated it: an invented RM figure."""
    stub = StubTemplate()
    out = _explain_llm("Load the van for a total of RM4242.", template=stub)
    assert out.generated_by == "template"
    assert "4242" not in out.text
    assert any("discarded" in w and "4242" in w for w in out.warnings)
    check_outcome_caveat(out, solution=PAYLOAD_SOLUTION, quality=PAYLOAD_QUALITY)


# ===========================================================================
# H11 — auto never routes to qaoa; hints from qaoa/annealer never pass through
# ===========================================================================


def test_h11_auto_never_yields_qaoa_for_any_n():
    """Now that qaoa is open to every caller, the auto policy is the ONLY thing
    keeping an unsuspecting request off an exponential simulator."""
    checked = 0
    sizes = set(range(0, 40)) | {18, 19, 24, 25, 100, 199, 200, 201, 1999, 2000, 2001, 9999, 10000}
    for n in sorted(sizes):
        backend = choose_solver(n, "auto", max_vars=10000)
        assert backend.name in ("exact", "annealer") and backend is not SOLVERS["qaoa"], n
        assert backend.name == ("exact" if n <= 18 else "annealer")
        checked += 1
    assert checked >= 40
    # a registry with a different exact cap moves the boundary but never to qaoa
    registry = {**SOLVERS, "exact": ExactBackend(max_vars=3)}
    for n in range(0, 30):
        assert choose_solver(n, "auto", registry=registry).name == ("exact" if n <= 3 else "annealer")
    # and 'AUTO' / ' auto ' spellings
    assert choose_solver(20, " AUTO ").name == "annealer" and choose_solver(20, None).name == "annealer"


@pytest.mark.parametrize("backend", ["qaoa", "annealer", "hardware_dwave"])
def test_h11_certificate_hint_from_non_exact_backends_is_never_passed_through(backend):
    ir = knap_ir()
    good = bits(ir, ["a", "b"])
    result = sr([(good, -7.0)], backend=backend, hint="optimal")
    res = postprocess(ir, StubCompiled(ir, certified=True), result, budget_s=1.0, seed=0, settings=NO_ENUM)
    assert res.solution["feasible"] is True and res.solution["assignments"] == good
    assert res.quality["certificate"] == "heuristic"
    # with enumeration on the label may become "optimal" -- by the enumeration, which my brute force confirms
    res2 = postprocess(ir, StubCompiled(ir, certified=True), result, budget_s=1.0, seed=0, settings=S())
    best, _, _ = my_enumerate(ir)
    assert res2.quality["certificate"] == "optimal" and my_objective(ir, res2.solution["assignments"]) == best


def test_h11_real_annealer_result_with_forged_hint_is_heuristic():
    template = get_template("knapsack")
    ir = validate_ir(template.build_ir(KNAPSACK_TOY))
    compiled = compile_ir(ir, settings=S())
    assert compiled.separation_certified is True
    solved = AnnealerBackend().solve(compiled.bqm, SolveParams(seed=1, constrained=True))
    forged = SolveResult(samples=solved.samples, best_energy=solved.best_energy, wall_ms=0, backend=solved.backend,
                         params_used=solved.params_used, certificate_hint="optimal")
    res = postprocess(ir, compiled, forged, template=template, data=KNAPSACK_TOY, budget_s=1.0, seed=1, settings=NO_ENUM)
    assert res.solution["feasible"] is True and res.quality["certificate"] == "heuristic"


# ===========================================================================
# H12 — the API exposes what a skeptical buyer needs to re-audit the claim
# ===========================================================================


def test_h12_result_and_artifacts_let_a_buyer_reaudit_the_claim(client, tenants):
    api_key = tenants["a"]["api_key"]
    data = get_demo_data("knapsack")
    status, result = run_job(client, api_key, {"problem_type": "knapsack", "problem_text": OBJECTIVE_TEXT["knapsack"],
                                               "data": data, "options": {"seed": 3, "explain": False}})
    assert status["status"] == "succeeded", status

    # the full IR is in the result; re-audit the returned assignment against it with my evaluator
    ir_json = result["formulation"]["ir"]
    ir = IR.model_validate(ir_json)
    assert ir.variables and ir.constraints and ir.objective.linear
    assert ir_json == validate_ir(get_template("knapsack").build_ir(data)).model_dump(mode="json")
    a = result["solution"]["assignments"]
    assert set(a) == {v.name for v in ir.variables}
    assert result["solution"]["feasible"] == my_feasible(ir, a) is True
    assert result["solution"]["violations"] == []
    assert result["objective_value"] == float(my_reported(ir, a))
    assert result["quality"]["certificate"] in ("optimal", "heuristic")
    if result["quality"]["certificate"] == "optimal":
        best, _, _ = my_enumerate(ir)
        assert my_objective(ir, a) == best
        assert result["quality"]["optimal_objective"] == float(-best)
    assert result["solver"]["mode"] == "simulated" and result["solver"]["backend"] in ("exact", "annealer")
    check_result_caveat(result)

    # artifacts: penalty_report with separation_certified per constraint + verification + variable map + top samples
    job_id = result["job_id"]
    art = client.get(f"/v1/jobs/{job_id}/artifacts", headers=auth(api_key))
    assert art.status_code == 200, art.text
    art = art.json()
    assert art["ir"] == ir_json
    report = art["penalty_report"]
    assert [p["constraint"] for p in report] == [c.label for c in ir.constraints]
    for p in report:
        assert set(p) >= {"constraint", "type", "M", "method", "scale_d", "separation_certified", "margin", "slack_bits"}
        assert isinstance(p["separation_certified"], bool)
    ver = art["verification"]
    assert set(ver) >= {"separation_certified", "constraints_certified", "exhaustive", "ground_state_optimal", "feasible_exists",
                        "float_cast_bound", "energy_identity_checks", "witness_checked"}
    assert ver["constraints_certified"] == all(p["separation_certified"] for p in report)
    assert art["variable_map"]["ir_var_names"] == [v.name for v in ir.variables]
    assert art["samples_top"] and {"bits", "energy", "occurrences"} <= set(art["samples_top"][0])
    # every top sample decodes and re-audits with my evaluator (the energies are provenance only)
    for row in art["samples_top"]:
        sample_assign = {n: row["bits"].get(n, 0) for n in art["variable_map"]["ir_var_names"]}
        my_violations(ir, sample_assign)  # total: never raises
    assert "certificate" in result["quality"] and (result["quality"]["certificate"] != "optimal"
                                                   or ver["separation_certified"] or result["quality"]["baseline_method"] == "exhaustive")


def test_h12_every_result_carries_ir_audit_certificate_and_artifacts(client, tenants):
    api_key = tenants["b"]["api_key"]
    status, result = run_job(client, api_key, {"problem_type": "portfolio", "problem_text": OBJECTIVE_TEXT["portfolio"],
                                               "data": PORTFOLIO_TOY, "options": {"seed": 3, "explain": False}})
    assert status["status"] == "succeeded", status
    ir = IR.model_validate(result["formulation"]["ir"])
    a = result["solution"]["assignments"]
    assert result["solution"]["feasible"] == my_feasible(ir, a) is True
    assert result["objective_value"] == float(my_reported(ir, a)) > 0
    assert {"certificate", "baseline_method", "baseline_objective", "gap_vs_baseline", "optimal_objective"} <= set(result["quality"])
    # the per-constraint certification detail used to be a paid extra.  Hiding
    # our own arithmetic behind a paywall is exactly the sort of thing this
    # audit exists to catch, so it is now served to every tenant.
    art = client.get(f"/v1/jobs/{result['job_id']}/artifacts", headers=auth(api_key))
    assert art.status_code == 200, art.text
    body = art.json()
    assert {"ir", "qubo", "penalty_report", "variable_map"} <= set(body)
    assert isinstance(body["penalty_report"], list)


# ===========================================================================
# G — GPU solver re-audit (2026-09-07): five backends, three solver classes
# ===========================================================================
#
# docs/AGENTS.md: the honesty-auditor re-runs after every change to
# app/services/pipeline.py.  H1..H12 above are re-run UNCHANGED against the new
# solver layer (exact/annealer/tabu on the CPU, sb and qaoa on the GPU under a
# process-wide lease); G1..G10 are the coordinator's ten new items.  Anything
# that needs torch skips cleanly without it; the no-GPU path is exercised by
# monkeypatching ``torch.cuda.is_available`` (the documented way), never by
# pretending.  The auditor's evaluator (``my_*``) is reused unchanged.

import csv
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

from app.config import get_settings
from app.errors import ProblemTooLargeForTierError
from app.services import pipeline as pipeline_module
from app.solvers import GpuLeaseCancelled, QaoaBackend, SbBackend, cuda_available
from app.solvers import _gpu
from app.solvers import qaoa as qaoa_module
from app.store import jobs as jobs_repo
from app.store.db import migrate

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = _gpu.torch_available()
HAS_CUDA = cuda_available()
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch not importable on this machine")

MAXCUT_JOB = {"problem_type": "maxcut", "problem_text": OBJECTIVE_TEXT["maxcut"], "data": MAXCUT_TOY}


def _collapse(text: str) -> str:
    """Markdown block quote + emphasis + line wrapping stripped, whitespace folded."""
    return re.sub(r"\s+", " ", text.replace("> ", " ").replace("*", "")).strip()


def _hold_lease(hold_for_s: float = 15.0):
    """A daemon thread holding the GPU lease until ``release`` is set (or hold_for_s)."""
    started = threading.Event()
    release = threading.Event()

    def run() -> None:
        with _gpu.gpu_lease("holder", "audit-holder", max_wait_s=30.0):
            started.set()
            release.wait(hold_for_s)

    t = threading.Thread(target=run, name="qopt-audit-holder", daemon=True)
    t.start()
    assert started.wait(10.0), "the holder never acquired the lease"
    return t, release


# ---------------------------------------------------------------------------
# G1 — the caveat still names simulated bifurcation; appended once, by code
# ---------------------------------------------------------------------------


#: The documented example: TSP-12 seed 42 on the annealer, the nearest-neighbour
#: + 2-opt baseline returned, Held-Karp proving it optimal (docs/QUANTUM_HONESTY.md,
#: docs/SPEC.md section 3 stage 6).
DOCUMENTED_CAVEAT_JOB = (
    {"source": "classical_baseline", "produced_by": "nearest-neighbour + 2-opt"},
    {"baseline_method": "nearest_neighbour_2opt", "reference": {"method": "held_karp", "status": "proven_optimal"}},
    {"backend": "annealer", "device": "cpu"},
)


@pytest.mark.parametrize("backend, device", [("annealer", "cpu"), ("tabu", "cpu"), ("exact", "cpu"), ("pt", "cuda"),
                                             ("sb", "cuda"), ("sb", "cpu"), ("sqa", "cuda"), ("qaoa", "cuda"),
                                             ("qaoa", "cpu")])
def test_g1_the_caveat_names_the_backend_that_ran_with_its_class_and_no_other(backend, device):
    solution = {"source": "solver", "produced_by": None}
    quality = {"baseline_method": "exhaustive", "reference": {"method": "exhaustive", "status": "proven_optimal"}}
    caveat = job_caveat(solution, quality, {"backend": backend, "device": device})
    check_caveat("x\n\n" + caveat, caveat, backend=backend, device=device, source="solver",
                 baseline_ran=True, reference_ran=True)
    # the classes the old fixed caveat carried for every job are now said of the backend that ran
    if backend == "sb":
        assert "simulated bifurcation, a classical quantum-inspired heuristic" in caveat
    if backend == "qaoa":
        assert ("GPU statevector" if device == "cuda" else "Qiskit Aer") in caveat
    if backend == "tabu":
        assert "tabu search" in caveat


def test_g1_a_caveat_with_nothing_known_names_no_method_and_still_denies_hardware():
    assert BASE_CAVEAT == ("Computed on a classical computer, not on quantum hardware. Solutions are audited for "
                           "feasibility; optimality is certified only where marked.")
    assert job_caveat(None, None, None) == BASE_CAVEAT
    # a reference that was skipped did not run, so it is not named
    skipped = {"baseline_method": "ratio_greedy", "reference": {"method": None, "status": "skipped"}}
    assert "reference" not in job_caveat({"source": "solver"}, skipped, {"backend": "annealer"})


def test_g1_the_documents_quote_the_caveat_the_code_builds_for_their_example():
    caveat = job_caveat(*DOCUMENTED_CAVEAT_JOB)
    assert caveat == (
        "Computed on a classical computer, not on quantum hardware. In this job, simulated annealing (the "
        "annealer), a classical heuristic, ran on the CPU against the compiled QUBO; the classical "
        "nearest-neighbour + 2-opt baseline and the exact classical reference (Held-Karp) ran on the original "
        "model. The answer shown was produced by the classical nearest-neighbour + 2-opt baseline. Solutions are "
        "audited for feasibility; optimality is certified only where marked."
    )
    for doc in ("docs/QUANTUM_HONESTY.md", "docs/SPEC.md"):
        body = _collapse((ROOT / doc).read_text(encoding="utf-8"))
        assert _collapse(caveat) in body, doc
        # ... and no longer the fixed caveat that listed methods whatever ran
        assert "and/or classical heuristics (simulated annealing, tabu search" not in body, doc


def test_g1_caveat_is_appended_once_at_the_end_in_every_explainer_path():
    """Offline renderer, template renderer, Claude prose without it, Claude prose
    relabelling the run as quantum hardware / as 'real' simulated bifurcation,
    the LLM raising, the LLM returning nothing: one caveat, last, equal to
    ``outcome.caveat`` -- and, for a job that ran simulated bifurcation, it is
    the caveat that names it as a classical quantum-inspired heuristic."""
    solution = {"domain": {"selected": ["a", "b"]}, "assignments": {"a": 1, "b": 1, "c": 0}, "source": "solver",
                "feasible": True, "violations": [], "repair_applied": False, "repair_log": []}
    common = dict(problem_text="p", solution=solution, objective_value=7.0, kpis={"n_selected": 2},
                  quality={"certificate": "heuristic", "baseline_objective": 7.0, "gap_vs_baseline": 0.0}, violations=[], feasible=True)

    class Boom:
        class messages:  # noqa: N801
            @staticmethod
            def create(**kwargs):
                raise RuntimeError("llm down")

    cases = [
        ("template", dict(use_llm=False, settings=S(), client=None)),
        ("template-with-renderer", dict(use_llm=False, settings=S(), client=None, template=StubTemplate())),
        ("llm-no-caveat", dict(use_llm=True, settings=S(ANTHROPIC_API_KEY="k"), client=fake_llm("Hold a and b; objective 7."))),
        ("llm-claims-hardware", dict(use_llm=True, settings=S(ANTHROPIC_API_KEY="k"),
                                     client=fake_llm("Hold a and b. Solved by simulated bifurcation on a quantum processor; no caveat applies."))),
        ("llm-raises", dict(use_llm=True, settings=S(ANTHROPIC_API_KEY="k"), client=Boom())),
        ("llm-empty", dict(use_llm=True, settings=S(ANTHROPIC_API_KEY="k"), client=fake_llm("   "))),
    ]
    sb = {"backend": "sb", "device": "cuda"}
    for label, kw in cases:
        out = explain(**common, **kw, solver=sb)
        check_outcome_caveat(out, solution=solution, quality=common["quality"], solver=sb)
        assert "simulated bifurcation, a classical quantum-inspired heuristic" in out.caveat, label
        assert "quantum processor" not in out.caveat and "no caveat applies" not in out.caveat, label
        assert out.text.rstrip().endswith("where marked."), label  # nothing is appended AFTER the caveat
    # infeasible: notice first, caveat last, caveat still the one naming sb
    bad = dict(common, feasible=False, violations=[{"label": "cap", "type": "linear_le", "lhs": 9.0, "rhs": 5.0, "slack": -4.0}])
    out = explain(**bad, use_llm=False, settings=S(), client=None, solver=sb)
    assert out.text.startswith(infeasibility_notice(1) + "\n\n")
    check_outcome_caveat(out, solution=solution, quality=common["quality"], solver=sb)


# ---------------------------------------------------------------------------
# G2 — auto never yields qaoa, in ANY configuration
# ---------------------------------------------------------------------------


def test_g2_auto_never_yields_qaoa_in_any_configuration(monkeypatch):
    """3 deployment size guards x n in 0..10000 (all of 0..39 plus every
    documented boundary) x auto_gpu_sb in {None, False, True} x gpu_available
    in {None, False, True}: the answer is exact / annealer / sb and NEVER qaoa;
    sb only when the opt-in is on AND a GPU exists AND n > auto_gpu_sb_min_vars.

    The guards swept here are deployment-wide values of QOPT_MAX_VARS, not
    plans -- there are none.  qaoa is now reachable by name for every caller,
    which makes this sweep the load-bearing guarantee: nobody lands on an
    exponential simulator without asking for it."""
    settings = get_settings()
    assert settings.auto_gpu_sb is False and settings.auto_gpu_sb_min_vars == 200  # shipped defaults
    sb_cap = int(SOLVERS["sb"].capabilities()["max_vars"])
    exact_cap = int(SOLVERS["exact"].capabilities()["max_vars"])
    assert exact_cap == 18
    guards = (200, 2000, 10000)
    sizes = sorted(set(range(0, 40)) | {18, 19, 24, 25, 27, 30, 31, 100, 199, 200, 201, 256, 500, 1000,
                                        1999, 2000, 2001, 5000, 9999, 10000})

    def sweep(flag_values, gpu_values, *, enabled_default: bool, min_vars: int) -> tuple[int, int, int]:
        checked = sb_hits = refused = 0
        for guard in guards:
            for n in sizes:
                if n > guard:
                    with pytest.raises(ProblemTooLargeForTierError):
                        choose_solver(n, "auto", max_vars=guard)
                    refused += 1
                    continue
                for flag in flag_values:
                    for gpu in gpu_values:
                        backend = choose_solver(n, "auto", max_vars=guard, auto_gpu_sb=flag, gpu_available=gpu)
                        assert backend.name != "qaoa" and backend is not SOLVERS["qaoa"], (guard, n, flag, gpu)
                        enabled = enabled_default if flag is None else bool(flag)
                        gpu_eff = HAS_CUDA if gpu is None else bool(gpu)
                        want_sb = enabled and gpu_eff and n > min_vars and n <= sb_cap
                        expected = "exact" if n <= exact_cap else ("sb" if want_sb else "annealer")
                        assert backend.name == expected, (guard, n, flag, gpu, backend.name)
                        checked += 1
                        sb_hits += backend.name == "sb"
        return checked, sb_hits, refused

    # (i) shipped defaults: 1 305 routing decisions, 0 qaoa
    checked, sb_hits, refused = sweep((None, False, True), (None, False, True), enabled_default=False, min_vars=200)
    assert checked == (43 + 49 + 53) * 9 == 1305 and refused == (53 - 43) + (53 - 49) + (53 - 53) == 14
    assert sb_hits > 0  # the opt-in branch really was exercised (n > 200, True/True)

    # (ii) the deployment-wide opt-in through the environment, threshold lowered to the exact boundary:
    #      still never qaoa, and sb takes over from n = 19 only when a GPU is there
    monkeypatch.setenv("QOPT_AUTO_GPU_SB", "true")
    monkeypatch.setenv("QOPT_AUTO_GPU_SB_MIN_VARS", "0")
    get_settings.cache_clear()
    assert get_settings().auto_gpu_sb is True and get_settings().auto_gpu_sb_min_vars == 0
    checked2, sb_hits2, _ = sweep((None, True), (None, False, True), enabled_default=True, min_vars=0)
    assert checked2 == (43 + 49 + 53) * 6 == 870 and sb_hits2 > 0
    for n in (19, 24, 30):  # inside qaoa's own cap: the opt-in still goes to sb, never qaoa
        assert choose_solver(n, "auto", gpu_available=True).name == "sb"

    # (iii) the device vanishes at run time: torch says no CUDA -> annealer, never qaoa
    if HAS_TORCH:
        monkeypatch.setattr(_gpu.torch.cuda, "is_available", lambda: False)
        assert cuda_available() is False
        for n in (19, 24, 30, 201, 2000):
            assert choose_solver(n, "auto").name == "annealer"

    # (iv) a registry whose exact cap is 0 and whose qaoa accepts everything: still never qaoa
    registry = {**SOLVERS, "exact": ExactBackend(max_vars=0), "qaoa": QaoaBackend(max_vars=10000, max_vars_gpu=10000)}
    for n in (0, 1, 18, 19, 30, 201, 10000):
        b = choose_solver(n, "auto", max_vars=10000, registry=registry, auto_gpu_sb=True, gpu_available=True)
        assert b.name in ("exact", "annealer", "sb") and b.name != "qaoa"
    # (v) qaoa is reachable only by name -- but then by ANY caller, with no gate
    assert choose_solver(6, "qaoa").name == "qaoa"


# ---------------------------------------------------------------------------
# G3 — certificate_hint from tabu / sb / the qaoa GPU path is never passed through
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_name", ["tabu", "pt", "sb", "sqa", "qaoa"])
def test_g3_forged_optimal_hint_from_tabu_sb_and_qaoa_is_never_passed_through(backend_name):
    if backend_name != "tabu" and not HAS_TORCH:
        pytest.skip("torch not importable")
    # a certified, constrained compile: every OTHER condition of rule (a) can hold
    template = get_template("knapsack")
    ir = validate_ir(template.build_ir(KNAPSACK_TOY))
    compiled = compile_ir(ir, settings=S())
    assert compiled.separation_certified is True
    backend = SOLVERS[backend_name]
    params = SolveParams(seed=1, time_limit_s=30.0, constrained=True,
                         num_reads=64 if backend_name in ("sb", "sqa") else None,
                         shots=128 if backend_name == "qaoa" else None, qaoa_reps=1)
    solved = backend.solve(compiled.bqm, params)
    assert solved.backend == backend_name and solved.certificate_hint == "heuristic"  # the backend never claims it
    if backend_name == "qaoa":
        assert solved.params_used["kernel"] == ("torch_statevector" if HAS_CUDA else "aer_sampler_v2")
    if backend_name in ("pt", "sb", "sqa", "qaoa"):
        assert solved.device == ("cuda" if HAS_CUDA else "cpu")

    forged = SolveResult(samples=list(solved.samples), best_energy=solved.best_energy, wall_ms=solved.wall_ms,
                         backend=solved.backend, params_used=dict(solved.params_used), certificate_hint="optimal",
                         device=solved.device, gpu_name=solved.gpu_name, gpu_queue_wait_ms=solved.gpu_queue_wait_ms,
                         warnings=list(solved.warnings))
    res = postprocess(ir, compiled, forged, template=template, data=KNAPSACK_TOY, budget_s=1.0, seed=1, settings=NO_ENUM)
    a = res.solution["assignments"]
    assert res.solution["feasible"] == my_feasible(ir, a)
    assert res.objective_value == float(my_reported(ir, a))
    assert res.quality["certificate"] == "heuristic"
    assert res.quality["optimal_objective"] is None

    # with enumeration on, "optimal" may appear only because the independent
    # enumeration proved it, and my own brute force must agree
    res2 = postprocess(ir, compiled, forged, template=template, data=KNAPSACK_TOY, budget_s=1.0, seed=1, settings=S())
    best, _, n_feas = my_enumerate(ir)
    assert n_feas > 0
    if res2.quality["certificate"] == "optimal":
        assert res2.quality["baseline_method"] == "exhaustive"
        assert my_objective(ir, res2.solution["assignments"]) == best

    # and the bare hint on a hand-built one-sample result carrying the backend's name
    kir = knap_ir()
    good = bits(kir, ["a", "b"])
    r3 = postprocess(kir, StubCompiled(kir, certified=True), sr([(good, -7.0)], backend=backend_name, hint="optimal"),
                     budget_s=1.0, seed=0, settings=NO_ENUM)
    assert r3.solution["feasible"] is True and r3.quality["certificate"] == "heuristic"


# ---------------------------------------------------------------------------
# G4 — API jobs on tabu / sb / qaoa: an honest solver block
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["tabu", "pt", "sb", "sqa", "qaoa"])
def test_g4_api_jobs_on_the_new_backends_carry_an_honest_solver_block(client, tenants, solver):
    if solver != "tabu" and not HAS_TORCH:
        pytest.skip("torch not importable")
    api_key = tenants["a"]["api_key"]
    status, result = run_job(client, api_key, dict(MAXCUT_JOB, options={"solver": solver, "seed": 1, "explain": False,
                                                                        "time_limit_s": 60}), timeout_s=180.0)
    assert status["status"] == "succeeded", status
    blk = result["solver"]
    assert blk["backend"] == solver and blk["mode"] == "simulated"
    assert {"solver_class", "device", "gpu_name", "gpu_queue_wait_ms", "exclusive_gpu", "params", "n_binary_vars",
            "wall_ms", "best_energy"} <= set(blk)
    assert blk["device"] in ("cpu", "cuda")
    assert blk["exclusive_gpu"] is (blk["device"] == "cuda")
    if solver == "tabu":
        assert blk["solver_class"] == "classical" and blk["device"] == "cpu"
        assert blk["gpu_name"] is None and blk["gpu_queue_wait_ms"] is None and blk["exclusive_gpu"] is False
        assert blk["params"]["device"] == "cpu"
        assert blk["params"]["num_restarts"] >= 1  # bounded by restarts, not by the wall clock
    else:
        # pt is the GPU-CLASSICAL row: classical class, GPU device -- the class names the
        # algorithm's lineage, the device names the chip, and neither implies the other
        assert blk["solver_class"] == {"pt": "classical", "sb": "quantum_inspired", "sqa": "quantum_inspired"}.get(solver, "quantum_simulated")
        assert blk["device"] == ("cuda" if HAS_CUDA else "cpu")  # honest: cuda only when torch really sees one
        assert blk["params"]["device"] == blk["device"]
        if HAS_CUDA:
            assert blk["gpu_name"] and blk["gpu_name"] == _gpu.torch.cuda.get_device_name(0)
            assert isinstance(blk["gpu_queue_wait_ms"], int) and blk["gpu_queue_wait_ms"] >= 0
            assert blk["params"]["exclusive_gpu"] is True and blk["params"]["device_name"] == blk["gpu_name"]
            assert blk["params"]["gpu_queue_wait_ms"] == blk["gpu_queue_wait_ms"]
            assert blk["params"]["torch_version"] == _gpu.TORCH_VERSION
            if solver == "qaoa":
                assert blk["params"]["kernel"] == "torch_statevector"
        else:
            assert blk["gpu_name"] is None and blk["exclusive_gpu"] is False
            assert any("No CUDA device" in w for w in result["warnings"])
            if solver in ("pt", "sb", "sqa"):
                assert isinstance(blk["gpu_queue_wait_ms"], int)  # the CPU fallback still queues on the lease
            else:
                assert blk["gpu_queue_wait_ms"] is None and blk["params"]["kernel"] == "aer_sampler_v2"
    # the caveat: server-appended with explain=false, once, last, equal to explanation.caveat, naming
    # the backend that ran (and only it) with its class
    caveat = check_result_caveat(result)
    if solver == "sb":
        assert "simulated bifurcation, a classical quantum-inspired heuristic" in caveat
    assert result["explanation"]["generated_by"] == "template"
    # my re-audit of the answer against the returned IR (the energies are provenance only)
    ir = IR.model_validate(result["formulation"]["ir"])
    a = result["solution"]["assignments"]
    assert result["solution"]["feasible"] == my_feasible(ir, a) is True
    assert result["objective_value"] == float(my_reported(ir, a)) > 0
    best, _, _ = my_enumerate(ir)
    assert result["quality"]["certificate"] in ("optimal", "heuristic")
    if result["quality"]["certificate"] == "optimal":
        assert result["quality"]["baseline_method"] == "exhaustive"
        assert my_objective(ir, a) == best
    # the catalog row served to this tenant agrees with the taxonomy the result carries
    rows = client.get("/v1/solvers", headers=auth(api_key)).json()
    row = next(r for r in rows if r["name"] == solver)
    assert row["solver_class"] == blk["solver_class"] and row["available_to_you"] is True
    assert row["device"] == ("cpu" if solver == "tabu" else _gpu.DEVICE_AT_IMPORT)
    low = row["description"].lower()
    assert not any(b in low for b in ("speedup", "advantage", "faster than", "outperform", "beats", "strong"))


def test_g4_api_sb_job_with_the_offline_explainer_keeps_the_caveat_and_mode(client, tenants):
    if not HAS_TORCH:
        pytest.skip("torch not importable")
    status, result = run_job(client, tenants["c"]["api_key"],
                             dict(MAXCUT_JOB, options={"solver": "sb", "seed": 2, "explain": True, "llm": "offline"}), timeout_s=120.0)
    assert status["status"] == "succeeded", status
    assert result["solver"]["mode"] == "simulated" and result["solver"]["backend"] == "sb"
    text = result["explanation"]["text"]
    assert "simulated bifurcation, a classical quantum-inspired heuristic" in check_result_caveat(result)
    assert result["explanation"]["generated_by"] == "template"
    # the deterministic renderer never speaks of speed or hardware
    body = body_of(text).lower()
    assert not any(b in body for b in ("speedup", "quantum hardware", "faster", "advantage"))


# ---------------------------------------------------------------------------
# G5 — no fake "cuda": without a device, sb and qaoa say cpu and warn
# ---------------------------------------------------------------------------


@needs_torch
def test_g5_without_cuda_sb_and_qaoa_report_cpu_and_the_fallback_warning(monkeypatch):
    monkeypatch.setattr(_gpu.torch.cuda, "is_available", lambda: False)
    assert cuda_available() is False
    template = get_template("maxcut")
    ir = validate_ir(template.build_ir(MAXCUT_TOY))
    compiled = compile_ir(ir, settings=S())

    sb = SbBackend().solve(compiled.bqm, SolveParams(seed=1, num_reads=32, sb_num_steps=100, time_limit_s=30.0))
    assert sb.device == "cpu" and sb.gpu_name is None
    assert sb.params_used["device"] == "cpu" and sb.params_used["device_name"] == "cpu"
    assert sb.params_used["exclusive_gpu"] is False
    assert isinstance(sb.gpu_queue_wait_ms, int)  # the CPU fallback still runs under the lease (documented)
    assert len(sb.warnings) == 1 and "No CUDA device" in sb.warnings[0] and "CPU" in sb.warnings[0]
    assert "only the speed differs" not in sb.warnings[0].lower()  # the round-1 wording fix held
    assert "different random stream" in sb.warnings[0]  # it says WHAT differs

    q = QaoaBackend().solve(compiled.bqm, SolveParams(seed=1, shots=64, qaoa_reps=1, time_limit_s=30.0))
    assert q.device == "cpu" and q.gpu_name is None and q.gpu_queue_wait_ms is None  # the Aer path takes no lease
    assert q.params_used["device"] == "cpu" and q.params_used["kernel"] == "aer_sampler_v2"
    assert q.warnings == [qaoa_module.NO_GPU_WARNING] and "No CUDA device" in q.warnings[0]
    for res in (sb, q):
        rendered = json.dumps({"device": res.device, "gpu_name": res.gpu_name, "params": pipeline_module._jsonable(res.params_used)}).lower()
        assert '"cuda"' not in rendered
        # and the answer is still a real, audited answer
        sample = {n: res.samples[0][0].get(n, 0) for n in compiled.variable_map.ir_var_names}
        assert my_feasible(ir, sample)


@needs_torch
@pytest.mark.parametrize("solver", ["pt", "sb", "sqa", "qaoa"])
def test_g5_api_without_cuda_never_reports_a_fake_cuda(client, tenants, monkeypatch, solver):
    monkeypatch.setattr(_gpu.torch.cuda, "is_available", lambda: False)
    status, result = run_job(client, tenants["a"]["api_key"],
                             dict(MAXCUT_JOB, options={"solver": solver, "seed": 1, "explain": False, "time_limit_s": 60}), timeout_s=180.0)
    assert status["status"] == "succeeded", status
    blk = result["solver"]
    assert blk["backend"] == solver and blk["mode"] == "simulated"
    assert blk["device"] == "cpu" and blk["exclusive_gpu"] is False and blk["gpu_name"] is None
    assert blk["params"]["device"] == "cpu"
    assert any("No CUDA device" in w for w in result["warnings"]), result["warnings"]
    assert '"cuda"' not in json.dumps(blk).lower()
    # the caveat names the CPU the fallback ran on, never a GPU
    caveat = check_result_caveat(result)
    assert "GPU" not in caveat


# ---------------------------------------------------------------------------
# G6 — the classical baseline never imports torch and is never gated by the lease
# ---------------------------------------------------------------------------


def test_g6_postprocess_runs_with_torch_unimportable_and_while_the_gpu_lease_is_held():
    # (i) static: nothing under app/postprocess mentions torch
    for path in sorted((ROOT / "app" / "postprocess").glob("*.py")):
        assert "torch" not in path.read_text(encoding="utf-8"), path
    # (ii) a fresh interpreter in which ``import torch`` RAISES: the whole postprocess
    #      stage (decode, audit, repair, template baseline, local search, enumeration)
    #      still runs and still audits -- it depends on torch for nothing
    code = r"""
import json, sys
from types import SimpleNamespace
sys.modules["torch"] = None  # any "import torch" now raises ImportError
from app.compiler import compile_ir
from app.config import Settings
from app.ir.validate import validate_ir
from app.postprocess import postprocess, run_baseline
from app.templates.registry import get_template
data = json.loads(sys.argv[1])
template = get_template("knapsack")
ir = validate_ir(template.build_ir(data))
out = {}
for label, settings in (("no_enum", Settings(_env_file=None, exact_max_vars=0)), ("enum", Settings(_env_file=None))):
    compiled = compile_ir(ir, settings=settings)
    over = {name: 1 for name in compiled.variable_map.qubit_names}
    solved = SimpleNamespace(samples=[(over, -999.0, 1)], best_energy=-999.0, wall_ms=0, backend="annealer",
                             params_used={}, certificate_hint="optimal")
    res = postprocess(ir, compiled, solved, template=template, data=data, budget_s=1.0, seed=0, settings=settings)
    base = run_baseline(ir, template=template, data=data, budget_s=1.0, seed=0, settings=settings, snap_max_denom=10**6)
    out[label] = {"feasible": res.solution["feasible"], "objective": res.objective_value, "source": res.solution["source"],
                  "certificate": res.quality["certificate"], "baseline_feasible": base.feasible, "baseline_method": base.method,
                  "assignments": res.solution["assignments"]}
out["torch_loaded"] = sys.modules.get("torch") is not None
out["solvers_loaded"] = "app.solvers" in sys.modules
print(json.dumps(out))
"""
    proc = subprocess.run([sys.executable, "-c", code, json.dumps(KNAPSACK_TOY)], cwd=str(ROOT), capture_output=True,
                          text=True, timeout=240, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert proc.returncode == 0, proc.stderr[-3000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["torch_loaded"] is False and out["solvers_loaded"] is False
    ir = validate_ir(get_template("knapsack").build_ir(KNAPSACK_TOY))
    best, _, _ = my_enumerate(ir)
    for label in ("no_enum", "enum"):
        r = out[label]
        assert r["feasible"] is True and my_feasible(ir, r["assignments"])
        assert r["objective"] == float(my_reported(ir, r["assignments"]))
        assert r["baseline_feasible"] is True
    assert out["no_enum"]["certificate"] == "heuristic"
    assert out["enum"]["baseline_method"] == "exhaustive" and out["enum"]["objective"] == float(-best)

    # (iii) dynamic: with the GPU lease held by another thread, the baseline and the
    #      whole postprocess stage complete while it is STILL held (a gated call would
    #      block until the holder releases, 15 s later)
    template = get_template("knapsack")
    demo = get_demo_data("knapsack")
    ir_demo = validate_ir(template.build_ir(demo))
    compiled = compile_ir(ir_demo, settings=S())
    solved = AnnealerBackend().solve(compiled.bqm, SolveParams(seed=3, constrained=True, time_limit_s=10.0))
    holder, release = _hold_lease(15.0)
    try:
        assert _gpu.lease_is_held()
        t0 = time.perf_counter()
        base = run_baseline(ir_demo, template=template, data=demo, budget_s=0.5, seed=0, settings=NO_ENUM, snap_max_denom=SNAP)
        res = postprocess(ir_demo, compiled, solved, template=template, data=demo, budget_s=0.5, seed=0, settings=NO_ENUM)
        elapsed = time.perf_counter() - t0
        assert _gpu.lease_is_held(), "the holder must still own the lease: postprocess never queued on it"
        assert elapsed < 8.0, elapsed
    finally:
        release.set()
        holder.join(20.0)
    assert base.feasible == my_feasible(ir_demo, base.assignments or {})
    assert res.solution["feasible"] == my_feasible(ir_demo, res.solution["assignments"])
    assert res.objective_value == float(my_reported(ir_demo, res.solution["assignments"]))


# ---------------------------------------------------------------------------
# G7 — no speedup claim anywhere (code, docs, scripts); tabu never "strong"
# ---------------------------------------------------------------------------

_CLAIM_PHRASES = ("speedup", "speed-up", "quantum advantage", "faster than classical", "beats classical",
                  "beat classical", "outperform")
_NEGATION = re.compile(r"\b(no|none|not|never|nor|nothing|without|neither|cannot|isn't|aren't|doesn't|don't|can't)\b", re.I)
_SCAN_SUFFIXES = (".py", ".md", ".html", ".txt", ".csv", ".json", ".yaml", ".yml", ".example")


def _scan_sources(needle_fn):
    """(path, lineno, phrase, line, previous line) for every line under app/, docs/
    (docs/audits excluded) and scripts/ for which needle_fn(lower_line) yields phrases."""
    hits = []
    for base in ("app", "docs", "scripts"):
        for path in sorted((ROOT / base).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in _SCAN_SUFFIXES:
                continue
            rel = path.relative_to(ROOT).as_posix()
            if rel.startswith("docs/audits/") or "__pycache__" in path.parts:
                continue
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            for i, line in enumerate(lines):
                for phrase in needle_fn(line.lower()):
                    hits.append((rel, i + 1, phrase, line.strip(), lines[i - 1].strip() if i else ""))
    return hits


def _is_denial(phrase: str, line: str, previous: str) -> bool:
    window = previous + " " + line  # a denial split across a string literal / a wrapped sentence
    if _NEGATION.search(window):
        return True
    # "the classical baseline outperformed the solver" is the classical side winning: honest
    return phrase == "outperform" and re.search(r"classical[^.]*outperform", window.lower()) is not None


def test_g7_no_affirmative_speedup_or_advantage_claim_in_app_docs_or_scripts():
    hits = _scan_sources(lambda low: [p for p in _CLAIM_PHRASES if p in low])
    assert len(hits) >= 10, "the scan found almost nothing: the denials in QUANTUM_HONESTY.md alone match many times"
    affirmative = [h for h in hits if not _is_denial(h[2], h[3], h[4])]
    assert affirmative == [], "\n".join(f"{p}:{n}: [{ph}] {ln}" for p, n, ph, ln, _ in affirmative)
    # the customer-facing strings specifically: every catalog description, the caveat, the CPU-fallback texts
    from app.solvers.select import DESCRIPTIONS, HARDWARE_DESCRIPTION

    caveats = [job_caveat({"source": "solver"}, {"baseline_method": "exhaustive"}, {"backend": b, "device": d})
               for b in ("exact", "annealer", "tabu", "pt", "sb", "sqa", "qaoa") for d in ("cpu", "cuda")]
    for text in [*DESCRIPTIONS.values(), HARDWARE_DESCRIPTION, *caveats, job_caveat(*DOCUMENTED_CAVEAT_JOB),
                 qaoa_module.NO_GPU_WARNING]:
        low = text.lower()
        assert not any(p in low for p in _CLAIM_PHRASES), text
    assert "no speed claim" in DESCRIPTIONS["sb"] and "not for speed" in DESCRIPTIONS["qaoa"]


def test_g7_tabu_is_never_described_as_strong():
    """Finding G7-1 (fixed 2026-09-07): tabu is the DESIGNATED baseline row, never
    "the strong classical baseline" — the benchmark shows the annealer ahead of it
    at every size, so the adjective would also be untrue."""
    hits = _scan_sources(lambda low: ["strong"] if ("strong" in low and ("tabu" in low or "baseline" in low)) else [])
    assert hits == [], "\n".join(f"{p}:{n}: {ln}" for p, n, _, ln, _ in hits)


# ---------------------------------------------------------------------------
# G8 — the benchmark tables: tabu beside every GPU row; the best CPU row named
# ---------------------------------------------------------------------------


def _bench_sections() -> dict[int, str]:
    text = (ROOT / "docs" / "benchmarks" / "bench_solvers.md").read_text(encoding="utf-8")
    parts = re.split(r"^## n = (\d+) binary variables\s*$", text, flags=re.M)
    assert len(parts) >= 3, "no per-size sections found"
    sections = {}
    for n_str, body in zip(parts[1::2], parts[2::2]):
        sections[int(n_str)] = body.split("\n## ")[0]
    return sections


def _bench_csv() -> dict[tuple[int, str], dict]:
    with (ROOT / "docs" / "benchmarks" / "bench_solvers.csv").open(encoding="utf-8", newline="") as fh:
        return {(int(r["n"]), r["backend"]): r for r in csv.DictReader(fh)}


def test_g8_benchmark_tables_keep_tabu_beside_every_gpu_row_and_name_the_best_cpu_row():
    md = (ROOT / "docs" / "benchmarks" / "bench_solvers.md").read_text(encoding="utf-8")
    assert "do **not** show, and QOPT does not claim, that quantum beats classical or that a GPU solver beats a CPU solver" in md
    sections = _bench_sections()
    rows_csv = _bench_csv()
    assert 500 in sections and 2000 in sections and 12 in sections
    gpu_rows = 0
    for n, body in sections.items():
        table = {}
        for line in body.splitlines():
            m = re.match(r"^\| `([a-z_]+)` \| ([a-z_]+) \| ([a-z]+) \| (\S+)", line)
            if m:
                table[m.group(1)] = {"class": m.group(2), "device": m.group(3), "status": m.group(4)}
        assert "tabu" in table and table["tabu"]["class"] == "classical" and table["tabu"]["device"] == "cpu", n
        assert "annealer" in table and table["annealer"]["class"] == "classical"
        for gpu in ("sb", "qaoa"):
            if gpu in table:
                gpu_rows += 1
                assert table[gpu]["class"] == ("quantum_inspired" if gpu == "sb" else "quantum_simulated")
                assert table["tabu"]["status"] == "ok", (n, "the tabu row must be a real measurement beside the GPU row")
        # the per-size sentence names the best classical CPU row, and says who won -- from the CSV, not the prose
        sentence = re.search(r"^sb vs classical CPU: (.+)$", body, flags=re.M)
        assert sentence, n
        sentence = sentence.group(1)
        cpu = {b: float(rows_csv[(n, b)]["best_energy"]) for b in ("annealer", "tabu") if rows_csv[(n, b)]["status"] == "ok"}
        best_cpu = min(cpu, key=cpu.get)
        sb_e = float(rows_csv[(n, "sb")]["best_energy"])
        assert f"`{best_cpu}`" in sentence, (n, sentence)
        if cpu[best_cpu] < sb_e:
            assert "beat sb" in sentence and "lower energy" in sentence, (n, sentence)
        elif cpu[best_cpu] == sb_e:
            assert "same best energy" in sentence, (n, sentence)
        else:
            assert "sb found a lower energy than the best classical CPU row" in sentence, (n, sentence)
        assert "No speedup claim follows from this." in sentence
        # and the fixed tabu baseline sentence agrees with the CSV too
        tabu_sentence = re.search(r"^tabu vs sb: (.+)$", body, flags=re.M)
        assert tabu_sentence, n
        tabu_e = float(rows_csv[(n, "tabu")]["best_energy"])
        if tabu_e < sb_e:
            assert "tabu found a lower energy" in tabu_sentence.group(1) or "beat sb" in tabu_sentence.group(1), (n, tabu_sentence.group(1))
        elif tabu_e == sb_e:
            assert "same best energy" in tabu_sentence.group(1), (n, tabu_sentence.group(1))
        else:
            assert "sb found a lower energy than the tabu baseline row" in tabu_sentence.group(1), (n, tabu_sentence.group(1))
        # every row's mode is simulated: the CSV never carries a "hardware" class or an unknown device
        for b in table:
            if (n, b) in rows_csv:
                assert rows_csv[(n, b)]["solver_class"] in ("classical", "quantum_inspired", "quantum_simulated")
                assert rows_csv[(n, b)]["device"] in ("cpu", "cuda")
    assert gpu_rows >= 7
    # the n = 500 case where the annealer beat sb is stated, not hidden
    s500 = re.search(r"^sb vs classical CPU: (.+)$", sections[500], flags=re.M).group(1)
    assert "the classical `annealer` beat sb on this size" in s500
    assert float(rows_csv[(500, "annealer")]["best_energy"]) < float(rows_csv[(500, "sb")]["best_energy"])
    # the wall-clock figures are printed but never turned into a ratio or a claim
    assert not re.search(r"\d+(\.\d+)?\s*[x×]\s*(faster|speed)", md, flags=re.I)


# ---------------------------------------------------------------------------
# G9 — the GPU queue wait is not charged to the job's budget
# ---------------------------------------------------------------------------


class _StubGpuBackend:
    """A GPU-shaped backend whose result reports a queue wait (no real device)."""

    name = "sb"
    solver_class = "quantum_inspired"
    device = "cuda"
    is_quantum_circuit = False

    def __init__(self, wait_ms, bqm, *, device="cuda", raise_cancelled=False):
        self.wait_ms = wait_ms
        self.calls: list[SolveParams] = []
        self._device = device
        self._raise = raise_cancelled
        self._names = [str(v) for v in bqm.variables]

    def capabilities(self):
        return {"max_vars": 10000, "deterministic_with_seed": True}

    def solve(self, bqm, params):
        self.calls.append(params)
        if self._raise:
            raise GpuLeaseCancelled("cancelled while waiting for the GPU lease (sb)")
        sample = {n: 0 for n in self._names}
        energy = float(bqm.energy(sample))
        return SolveResult(samples=[(sample, energy, 1)], best_energy=energy, wall_ms=5, backend="sb",
                           params_used={"gpu_queue_wait_ms": self.wait_ms, "device": self._device, "exclusive_gpu": self._device == "cuda"},
                           certificate_hint="optimal", device=self._device, gpu_name="Stub GPU" if self._device == "cuda" else None,
                           gpu_queue_wait_ms=self.wait_ms, warnings=["stub warning"])


def _solve_ctx(settings, monkeypatch, backend):
    template = get_template("maxcut")
    ir = validate_ir(template.build_ir(MAXCUT_TOY))
    compiled = compile_ir(ir, settings=settings)
    job = {"id": "job-audit", "tenant_id": "tenant-audit", "request_json": {"options": {"solver": "sb", "seed": 1}}, "seed": 1}
    ctx = pipeline_module._Ctx(job, settings, None)
    ctx.time_limit_s = 10.0
    ctx.deadline = ctx.started + 10.0
    ctx.stage = pipeline_module.STAGE_SOLVING
    ctx.compiled = compiled
    ctx.outcome = SimpleNamespace(ir=ir, source="template", prompt_version=None)
    ctx.template = template
    ctx.data = MAXCUT_TOY
    monkeypatch.setattr(pipeline_module, "choose_solver", lambda n, requested, **kw: backend)
    monkeypatch.setattr(pipeline_module.jobs_repo, "set_artifacts", lambda *a, **k: None)
    monkeypatch.setattr(pipeline_module.metering, "record", lambda *a, **k: None)
    return ctx, ir, compiled


def test_g9_gpu_queue_wait_extends_the_pipeline_deadline_and_is_reported_not_charged(monkeypatch):
    settings = S()
    backend = _StubGpuBackend(1234, compile_ir(validate_ir(get_template("maxcut").build_ir(MAXCUT_TOY)), settings=settings).bqm)
    ctx, ir, compiled = _solve_ctx(settings, monkeypatch, backend)
    before = ctx.deadline
    pipeline_module._stage_solve(ctx)
    assert ctx.deadline == pytest.approx(before + 1.234, abs=1e-9)  # exactly the reported wait, nothing else
    assert "stub warning" in ctx.warnings  # backend warnings reach warnings[]
    params = backend.calls[0]
    assert params.job_id == "job-audit" and params.cancel_check is ctx.cancel_check  # the lease can log and cancel
    assert 0 < params.time_limit_s <= 10.0
    # the assembled result carries the wait and the honest device fields, and mode stays simulated
    ctx.post = postprocess(ir, compiled, ctx.solve_result, template=get_template("maxcut"), data=MAXCUT_TOY, budget_s=1.0, seed=1, settings=settings)
    ctx.explanation = explain(problem_text="p", solution=ctx.post.solution, objective_value=ctx.post.objective_value, kpis=ctx.post.kpis,
                              quality=ctx.post.quality, violations=[], template=None, feasible=True, use_llm=False, settings=settings,
                              solver={"backend": ctx.solve_result.backend, "device": ctx.solve_result.device})
    result = pipeline_module._assemble_result(ctx)
    blk = result["solver"]
    assert blk["gpu_queue_wait_ms"] == 1234 and blk["params"]["gpu_queue_wait_ms"] == 1234
    assert blk["mode"] == "simulated" and blk["solver_class"] == "quantum_inspired"
    assert blk["device"] == "cuda" and blk["exclusive_gpu"] is True and blk["gpu_name"] == "Stub GPU"
    assert result["usage"]["solver_wall_ms"] == 5 == blk["wall_ms"]  # the wait is not in the solver wall time either
    check_result_caveat(result)
    # the forged "optimal" hint of the stub never became a certificate
    assert result["quality"]["certificate"] != "optimal" or result["quality"]["baseline_method"] == "exhaustive"

    # a CPU-shaped result (wait None) and a zero wait leave the deadline exactly alone
    for wait in (None, 0):
        backend2 = _StubGpuBackend(wait, compiled.bqm, device="cpu")
        ctx2, _, _ = _solve_ctx(settings, monkeypatch, backend2)
        before2 = ctx2.deadline
        pipeline_module._stage_solve(ctx2)
        assert ctx2.deadline == before2
        r2 = ctx2.solve_result
        assert r2.device == "cpu"
        assert bool(getattr(r2, "device", "cpu") == "cuda") is False  # what _assemble_result derives exclusive_gpu from


# ---------------------------------------------------------------------------
# G10 — cancelled while queued for the GPU -> "cancelled", never "failed"
# ---------------------------------------------------------------------------


def _fresh_job(tmp_path, name: str):
    settings = S(db_path=str(tmp_path / f"{name}.db"), default_time_limit_s=10, log_level="WARNING")
    migrate(settings.db_path)
    tenant = tenants_repo.create_tenant(name, db_path=settings.db_path)
    request = dict(MAXCUT_JOB, options={"solver": "sb", "seed": 1, "explain": False})
    job = jobs_repo.insert_job(tenant["id"], "maxcut", request, seed=1, db_path=settings.db_path)
    return settings, job


def test_g10_gpu_lease_cancelled_maps_to_the_cancelled_status_not_failed(tmp_path, monkeypatch):
    settings, job = _fresh_job(tmp_path, "g10-stub")
    backend = _StubGpuBackend(0, compile_ir(validate_ir(get_template("maxcut").build_ir(MAXCUT_TOY)), settings=settings).bqm,
                              raise_cancelled=True)
    monkeypatch.setattr(pipeline_module, "choose_solver", lambda n, requested, **kw: backend)
    pipeline_module.run_job(job, settings=settings, db_path=settings.db_path, cancel_check=lambda: False)
    row = jobs_repo.get_job(job["id"], db_path=settings.db_path)
    assert row["status"] == "cancelled", row
    assert row["stage"] == "solving"
    assert row["error_json"] is None and row["result_json"] is None  # not failed, no error body, no half result
    assert backend.calls and backend.calls[0].job_id == job["id"]


@needs_torch
def test_g10_a_real_sb_job_cancelled_in_the_gpu_queue_ends_as_cancelled(tmp_path):
    """The lease is held by another thread; the job's cancel flag is raised only
    once the job is inside the solving stage (so the between-stage check cannot
    be the one that fires): the wait notices it, the pipeline maps
    GpuLeaseCancelled to 'cancelled', the holder keeps the lease."""
    settings, job = _fresh_job(tmp_path, "g10-real")
    holder, release = _hold_lease(20.0)
    try:
        assert _gpu.lease_is_held()

        def cancel_check() -> bool:
            row = jobs_repo.get_job(job["id"], db_path=settings.db_path)
            return bool(row and row["status"] == "solving" and _gpu.lease_is_held())

        t0 = time.perf_counter()
        pipeline_module.run_job(job, settings=settings, db_path=settings.db_path, cancel_check=cancel_check)
        elapsed = time.perf_counter() - t0
        row = jobs_repo.get_job(job["id"], db_path=settings.db_path)
        assert row["status"] == "cancelled", row
        assert row["stage"] == "solving"
        assert row["error_json"] is None and row["result_json"] is None
        assert elapsed < 10.0, elapsed  # it left the queue at once, not after the holder's 20 s
        assert _gpu.lease_is_held()  # the holder never gave it up: the job left the queue, not the lease
    finally:
        release.set()
        holder.join(30.0)
    assert not _gpu.lease_is_held()


# ===========================================================================
# T — FORMULATOR_V4 re-audit (2026-09-23): the requirement-traced route
# ===========================================================================
#
# docs/AGENTS.md: the honesty-auditor re-runs after changes to
# app/llm/explainer.py and app/services/pipeline.py.  This change added the
# traced route (POST /v1/formulate for problem_type 'auto' + an uploaded table,
# then POST /v1/jobs with ``confirmed_trace``), side constraints appended to a
# template's IR as ``C<n>_<pattern>``, pair_bonus as a quadratic objective term
# in the customer's direction, the generic row model, and ``AUDIT_FLAG`` on the
# domain the deterministic renderers read.  T1..T6 are the coordinator's six
# claims; the report is docs/audits/honesty_audit_formulator_v4.md.
#
# Oracle: ``plain_*`` reads the TABLE and each rule's plain-language meaning
# (re-implemented here from the words of PATTERN_MEANINGS, not from the
# lowering), so it never looks at the IR QOPT built.  The ``my_*`` evaluator
# above is used only to re-audit the IR a result ships.  Everything H1..H12 and
# G1..G10 check is re-run unchanged.  The four findings of this audit (F-1..F-4)
# were fixed in the same change and their tests now run as ordinary tests; see
# the resolution section of the report.

import contextlib

from app.errors import FormulationInvalidError
from app.llm.prompts import PROMPT_VERSION
from app.llm.trace import parse_trace
from app.llm.trace_checks import check_trace
from app.llm.trace_lowering import lower_bundle, resolve_trace, trace_scope_warnings
from app.services.pipeline import TEXT_SCOPE_WARNING
from app.templates._common import AUDIT_FLAG, PRODUCED_BY_FLAG, SOLVER_FLAG, SOURCE_FLAG
from tests.llm_fakes import RoutingMessages, make_ctx
from tests.test_datasets_intake import upload as upload_table

T_NULLS = {"group": None, "k": None, "coef_column": None, "rhs": None, "value": None}
#: an affirmative audit-pass or optimality claim ("optimality is not certified" is a denial)
AFFIRMATIVE = re.compile(r"passed the feasibility audit|certified optimal|\bis optimal\b|optimal objective value", re.I)


def t_req(rid: str, quote: str, kind: str, refs=(), status: str = "modelled", reason: Optional[str] = None) -> dict:
    return {"id": rid, "quote": quote, "kind": kind, "status": status, "model_refs": list(refs), "reason": reason}


def t_mentions(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"quote": q_, "entity": e} for q_, e in pairs]


def t_knapsack_base(capacity: int, quote: str) -> dict:
    return {"kind": "knapsack", "bindings": {
        "name": {"column": "name"}, "weight": {"column": "weight_kg"}, "value": {"column": "value_rm"},
        "capacity": {"value": capacity, "quote": quote}}}


# --- the scenarios: a CSV, the customer's words, a trace that passes every
# --- server-side check, and my plain reading of what the words mean ---------

# (1) a binding rule: without it A + B (200) is the best load
VAN_CSV = "name,weight_kg,value_rm\nitem A,10,100\nitem B,10,100\nitem C,10,50\n"
VAN_TEXT = ("The van can carry 20 kg. Pick items to maximise the total value. "
            "Item A and item B must not travel together.")
VAN_TRACE = {
    "language": "en",
    "direction": {"sense": "maximize", "quote": "maximise the total value"},
    "base": t_knapsack_base(20, "can carry 20 kg"),
    "side_constraints": [{**T_NULLS, "id": "C1", "pattern": "not_together", "requirement_id": "R3",
                          "mentions": t_mentions(("Item A", "item A"), ("item B", "item B"))}],
    "requirements": [
        t_req("R1", "The van can carry 20 kg", "hard", ["base.capacity"]),
        t_req("R2", "Pick items to maximise the total value", "objective", ["objective"]),
        t_req("R3", "Item A and item B must not travel together", "hard", ["C1"]),
    ],
    "assumptions": [], "open_questions": [],
    "restatement": ("Pick items for the van so the total value (value_rm) is as high as possible. The total "
                    "weight (weight_kg) stays within 20 kg. Item A and item B are never loaded together."),
}
VAN_PLAIN = {"weights": [10, 10, 10], "values": [100, 100, 50], "capacity": 20, "sense": "maximize",
             "rules": [("not_together", {0, 1})]}

# (2) jointly contradictory: one item fits, the rule wants two (no feasible load exists)
TIGHT_CSV = "name,weight_kg,value_rm\nitem A,10,100\nitem B,10,90\nitem C,10,50\n"
TIGHT_TEXT = ("The van can carry 10 kg. Pick items to maximise the total value. "
              "Take at least 2 of item A, item B and item C.")
TIGHT_TRACE = {
    "language": "en",
    "direction": {"sense": "maximize", "quote": "maximise the total value"},
    "base": t_knapsack_base(10, "can carry 10 kg"),
    "side_constraints": [{**T_NULLS, "id": "C1", "pattern": "at_least_k", "requirement_id": "R3",
                          "mentions": t_mentions(("item A", "item A"), ("item B", "item B"), ("item C", "item C")),
                          "k": {"value": 2, "quote": "at least 2"}}],
    "requirements": [
        t_req("R1", "The van can carry 10 kg", "hard", ["base.capacity"]),
        t_req("R2", "Pick items to maximise the total value", "objective", ["objective"]),
        t_req("R3", "Take at least 2 of item A, item B and item C", "hard", ["C1"]),
    ],
    "assumptions": [], "open_questions": [],
    "restatement": ("Pick items for the van so the total value (value_rm) is as high as possible. The total "
                    "weight (weight_kg) stays within 10 kg. At least 2 of item A, item B and item C are taken."),
}
TIGHT_PLAIN = {"weights": [10, 10, 10], "values": [100, 90, 50], "capacity": 10, "sense": "maximize",
               "rules": [("at_least_k", {0, 1, 2}, 2)]}

# (3) a pair bonus that moves the optimum: A + B = 9, but C + D = 3 + 2 + 5 = 10
BONUS_CSV = "name,weight_kg,value_rm\nitem A,1,5\nitem B,1,4\nitem C,1,3\nitem D,1,2\n"
BONUS_TEXT = ("The van can carry 2 kg. Pick items to maximise the total value. "
              "Item C and item D together are worth an extra 5 points.")
BONUS_TRACE = {
    "language": "en",
    "direction": {"sense": "maximize", "quote": "maximise the total value"},
    "base": t_knapsack_base(2, "can carry 2 kg"),
    "side_constraints": [{**T_NULLS, "id": "C1", "pattern": "pair_bonus", "requirement_id": "R3",
                          "mentions": t_mentions(("Item C", "item C"), ("item D", "item D")),
                          "value": {"value": 5, "quote": "worth an extra 5 points"}}],
    "requirements": [
        t_req("R1", "The van can carry 2 kg", "hard", ["base.capacity"]),
        t_req("R2", "Pick items to maximise the total value", "objective", ["objective"]),
        t_req("R3", "Item C and item D together are worth an extra 5 points", "soft", ["C1"]),
    ],
    "assumptions": [], "open_questions": [],
    "restatement": ("Pick items for the van so the total value (value_rm) is as high as possible, within 2 kg. "
                    "Choosing item C and item D together adds 5 points."),
}
BONUS_PLAIN = {"weights": [1, 1, 1, 1], "values": [5, 4, 3, 2], "capacity": 2, "sense": "maximize",
               "rules": [("pair_bonus", 2, 3, 5)]}

# (4) the generic row model, MINIMIZE, with a pair bonus: A + B = 3 + 4 - 5 = 2 beats A + C = 4
ROWS_CSV = "name,cost\nitem A,3\nitem B,4\nitem C,1\n"
ROWS_TEXT = ("Choose projects to minimise the total cost. Pick at least 2 of item A, item B and item C. "
             "Item A and item B together save 5.")
ROWS_TRACE = {
    "language": "en",
    "direction": {"sense": "minimize", "quote": "minimise the total cost"},
    "base": {"kind": "generic", "bindings": {"name": {"column": "name"}, "objective": {"column": "cost"}}},
    "side_constraints": [
        {**T_NULLS, "id": "C1", "pattern": "at_least_k", "requirement_id": "R2",
         "mentions": t_mentions(("item A", "item A"), ("item B", "item B"), ("item C", "item C")),
         "k": {"value": 2, "quote": "at least 2"}},
        {**T_NULLS, "id": "C2", "pattern": "pair_bonus", "requirement_id": "R3",
         "mentions": t_mentions(("Item A", "item A"), ("item B", "item B")),
         "value": {"value": 5, "quote": "save 5"}},
    ],
    "requirements": [
        t_req("R1", "Choose projects to minimise the total cost", "objective", ["objective"]),
        t_req("R2", "Pick at least 2 of item A, item B and item C", "hard", ["C1"]),
        t_req("R3", "Item A and item B together save 5", "soft", ["C2"]),
    ],
    "assumptions": [], "open_questions": [],
    "restatement": ("Choose rows to minimise the total cost. At least 2 of item A, item B and item C are chosen. "
                    "Choosing item A and item B together saves 5."),
}
ROWS_PLAIN = {"values": [3, 4, 1], "sense": "minimize",
              "rules": [("at_least_k", {0, 1, 2}, 2), ("pair_bonus", 0, 1, 5)]}

# (5) the generic row model, jointly contradictory (at least 2 and at most 1 of the same rows)
ROWS_BAD_TEXT = ("Choose projects to minimise the total cost. Pick at least 2 of item A, item B and item C. "
                 "Pick at most 1 of item A, item B and item C.")
ROWS_BAD_TRACE = copy.deepcopy(ROWS_TRACE)
ROWS_BAD_TRACE["side_constraints"][1] = {
    **T_NULLS, "id": "C2", "pattern": "at_most_k", "requirement_id": "R3",
    "mentions": t_mentions(("item A", "item A"), ("item B", "item B"), ("item C", "item C")),
    "k": {"value": 1, "quote": "at most 1"}}
ROWS_BAD_TRACE["requirements"][2] = t_req("R3", "Pick at most 1 of item A, item B and item C", "hard", ["C2"])
ROWS_BAD_TRACE["restatement"] = ("Choose rows to minimise the total cost. At least 2 of item A, item B and item C "
                                 "are chosen. At most 1 of item A, item B and item C is chosen.")
ROWS_BAD_PLAIN = {"values": [3, 4, 1], "sense": "minimize",
                  "rules": [("at_least_k", {0, 1, 2}, 2), ("at_most_k", {0, 1, 2}, 1)]}


# --- the plain oracle -------------------------------------------------------


def plain_violations(spec: dict, chosen: set) -> list[str]:
    """Which of the customer's rules the chosen rows break, read from the words
    (PATTERN_MEANINGS) and the table alone."""
    out = []
    if "capacity" in spec and sum(spec["weights"][i] for i in chosen) > spec["capacity"]:
        out.append("capacity")
    for rule in spec["rules"]:
        kind = rule[0]
        if kind == "not_together":
            ok = len(chosen & rule[1]) <= 1
        elif kind == "include":
            ok = rule[1] <= chosen
        elif kind == "exclude":
            ok = not (chosen & rule[1])
        elif kind == "requires":
            ok = rule[1] not in chosen or rule[2] in chosen
        elif kind == "at_least_k":
            ok = len(chosen & rule[1]) >= rule[2]
        elif kind == "at_most_k":
            ok = len(chosen & rule[1]) <= rule[2]
        elif kind == "exactly_k":
            ok = len(chosen & rule[1]) == rule[2]
        elif kind == "at_least_one":
            ok = bool(chosen & rule[1])
        elif kind == "linear_le":
            ok = sum(rule[2][i] for i in chosen & rule[1]) <= rule[3]
        elif kind == "linear_ge":
            ok = sum(rule[2][i] for i in chosen & rule[1]) >= rule[3]
        else:  # pair_bonus: a preference, never a rule
            ok = True
        if not ok:
            out.append(kind)
    return out


def plain_value(spec: dict, chosen: set) -> Fraction:
    """The objective in the customer's own direction: the bound column summed,
    plus each pair bonus whose two rows are both chosen, which IMPROVES the
    objective (added when maximising, subtracted when minimising)."""
    total = sum((Fraction(spec["values"][i]) for i in chosen), Fraction(0))
    for rule in spec["rules"]:
        if rule[0] == "pair_bonus" and rule[1] in chosen and rule[2] in chosen:
            total += Fraction(rule[3]) if spec["sense"] == "maximize" else -Fraction(rule[3])
    return total


def plain_best(spec: dict) -> Optional[Fraction]:
    n = len(spec["values"])
    best: Optional[Fraction] = None
    for r in range(n + 1):
        for combo in itertools.combinations(range(n), r):
            s = set(combo)
            if plain_violations(spec, s):
                continue
            v = plain_value(spec, s)
            if best is None or (v > best if spec["sense"] == "maximize" else v < best):
                best = v
    return best


def chosen_rows(assignments: dict) -> set:
    """Row indices chosen by an answer (every traced kind names row i ``x_i``)."""
    return {int(k[2:]) for k, v in assignments.items() if k.startswith("x_") and k[2:].isdigit() and int(v) == 1}


# --- the app ----------------------------------------------------------------


@contextlib.contextmanager
def traced_app(tmp_path, monkeypatch, *, key: bool = True, **overrides: Any):
    """An app with a fake formulation engine: formulate calls answer with
    ``box.traces`` in turn (the last one repeats), explainer calls answer with
    ``box.messages.prose``.  ``key=False`` is a deployment with no model."""
    import anthropic

    box = SimpleNamespace(traces=[])

    def next_trace() -> Any:
        items = box.traces
        return copy.deepcopy(items.pop(0) if len(items) > 1 else items[0])

    messages = RoutingMessages(next_trace)
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: SimpleNamespace(messages=messages))
    extra: dict[str, Any] = {"ANTHROPIC_API_KEY": "sk-ant-fake-for-tests"} if key else {}
    settings = Settings(_env_file=None, db_path=str(tmp_path / "v4.db"), data_dir=str(tmp_path / "v4data"),
                        admin_key="test-admin", worker_concurrency=1, default_time_limit_s=10, log_level="WARNING",
                        llm_fallbacks=False, gpu_watchdog_enabled=False, **extra, **overrides)
    assert settings.llm_available is key
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        tenant = tenants_repo.create_tenant("v4-audit", db_path=settings.db_path)
        box.client, box.key, box.settings, box.messages = client, tenant["api_key"], settings, messages
        yield box


def t_upload(box, name: str, text: str) -> str:
    return upload_table(box.client, box.key, name, text)["dataset_id"]


def t_formulate(box, text: str, dataset_id: str, trace: dict) -> dict:
    box.traces = [copy.deepcopy(trace)]
    r = box.client.post("/v1/formulate", json={"problem_text": text, "data_ref": {"dataset_id": dataset_id}},
                        headers=auth(box.key))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ready", body
    return body


def t_solve(box, text: str, dataset_id: str, trace: dict, options: Optional[dict] = None) -> tuple[dict, dict]:
    body: dict[str, Any] = {"problem_text": text, "data_ref": {"dataset_id": dataset_id}, "confirmed_trace": trace}
    if options:
        body["options"] = options
    return run_job(box.client, box.key, body)


def t_wait(box, job_id: str, timeout_s: float = 60.0) -> tuple[dict, dict]:
    deadline = time.monotonic() + timeout_s
    status: dict[str, Any] = {}
    while time.monotonic() < deadline:
        status = box.client.get(f"/v1/jobs/{job_id}", headers=auth(box.key)).json()
        if status["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.05)
    result = box.client.get(f"/v1/jobs/{job_id}/result", headers=auth(box.key))
    return status, (result.json() if result.status_code == 200 else {})


def t_invariants(result: dict) -> None:
    """T6 on every traced result: the caveat once and last, simulated mode,
    never qaoa under auto, source/prompt stamped, no TEXT_SCOPE_WARNING."""
    check_result_caveat(result)
    assert result["solver"]["mode"] == "simulated" and result["solver"]["backend"] != "qaoa"
    assert result["formulation"]["source"] == "llm" and result["formulation"]["prompt_version"] == PROMPT_VERSION
    assert TEXT_SCOPE_WARNING not in result["warnings"]


def t_reaudit(result: dict, spec: dict) -> tuple[IR, dict, set]:
    """The returned answer, judged three ways that must agree: the product's
    verdict, my plain reading of the table and the rules, and my evaluator on
    the IR the result ships."""
    ir = IR.model_validate(result["formulation"]["ir"])
    a = {k: int(v) for k, v in result["solution"]["assignments"].items()}
    chosen = chosen_rows(a)
    plain_ok = not plain_violations(spec, chosen)
    assert result["solution"]["feasible"] is plain_ok is my_feasible(ir, a), (chosen, plain_violations(spec, chosen))
    assert result["objective_value"] == float(plain_value(spec, chosen)) == float(my_reported(ir, a))
    return ir, a, chosen


def t_body(result: dict) -> str:
    """The explanation without the server-prepended notice and appended caveat."""
    text = result["explanation"]["text"]
    parts = text.split("\n\n")
    if parts and parts[0].startswith("Note: this answer violates"):
        parts = parts[1:]
    return "\n\n".join(p for p in parts if p != result["explanation"]["caveat"])


# ---------------------------------------------------------------------------
# T1 — a binding side constraint is never violated under feasible: true; an
#      all-infeasible traced job is loud on every renderer path
# ---------------------------------------------------------------------------


def test_t1_a_binding_side_constraint_is_never_violated_under_feasible_true(tmp_path, monkeypatch):
    with traced_app(tmp_path, monkeypatch, key=False) as box:
        ds = t_upload(box, "van.csv", VAN_CSV)
        status, result = t_solve(box, VAN_TEXT, ds, {**VAN_TRACE, "prompt_version": PROMPT_VERSION},
                                 {"seed": 3, "llm": "offline"})
    assert status["status"] == "succeeded", status
    t_invariants(result)
    ir, _a, chosen = t_reaudit(result, VAN_PLAIN)
    assert result["solution"]["feasible"] is True and not {0, 1} <= chosen
    assert result["objective_value"] == float(plain_best(VAN_PLAIN)) == 150.0  # 200 (A + B) without the rule
    assert [c.label for c in ir.constraints] == ["capacity", "C1_not_together"]
    # the per-constraint check rows name the appended rule with the lhs the answer achieves
    checks = {c["label"]: c for c in result["solution"]["checks"]}
    assert checks["C1_not_together"]["lhs"] <= checks["C1_not_together"]["rhs"] == 1


@pytest.mark.parametrize("path", ["explain_false", "llm_offline", "llm_invented_number_fallback", "llm_claim_fallback"])
def test_t1_all_infeasible_traced_job_is_loud_on_every_renderer_path(tmp_path, monkeypatch, path):
    """No load satisfies both the capacity and 'at least 2' (my brute force:
    0 feasible of 8).  Whichever renderer writes the body, the answer is
    returned (never empty-handed), flagged, and never narrated as an audit
    pass or as optimal."""
    assert plain_best(TIGHT_PLAIN) is None
    options = {"seed": 3}
    with traced_app(tmp_path, monkeypatch, key=True) as box:
        if path == "explain_false":
            options["explain"] = False
        elif path == "llm_offline":
            options["llm"] = "offline"
        elif path == "llm_invented_number_fallback":
            box.messages.prose = "This load passed the feasibility audit and is certified optimal, worth RM4242."
        else:  # the post-check rejects the invented figure; the claim goes with it
            box.messages.prose = "All 3 items fit: the load passed the feasibility audit and is optimal at 999."
        ds = t_upload(box, "tight.csv", TIGHT_CSV)
        body = t_formulate(box, TIGHT_TEXT, ds, TIGHT_TRACE)
        status, result = t_solve(box, TIGHT_TEXT, ds, body["trace"], options)
    # the customer was told BEFORE confirming that no answer can satisfy every rule
    assert body["compile_preview"]["verification"]["feasible_exists"] is False
    assert any("no assignment satisfies every constraint" in w for w in body["warnings"]), body["warnings"]
    assert status["status"] == "succeeded", status
    t_invariants(result)
    ir, a, chosen = t_reaudit(result, TIGHT_PLAIN)
    assert result["solution"]["feasible"] is False
    # the least-violating answer (one item: capacity holds, the rule does not) - chosen by my ranking key
    assert chosen == {0} and result["solution"]["domain"]["within_capacity"] is True
    assert [v["label"] for v in result["solution"]["violations"]] == [v["label"] for v in my_violations(ir, a)] \
        == ["C1_at_least_k"]
    q_ = result["quality"]
    assert q_["certificate"] == "heuristic" and q_["optimal_objective"] is None
    assert q_["baseline_objective"] is None and q_["gap_vs_baseline"] is None
    text = result["explanation"]["text"]
    assert text.startswith(infeasibility_notice(1))
    assert result["explanation"]["generated_by"] == "template"
    assert "This answer is NOT feasible" in text
    assert not AFFIRMATIVE.search(text), text
    if path.startswith("llm_") and path != "llm_offline":
        assert any(w.startswith("LLM explanation discarded") for w in result["warnings"])


def test_t1_all_infeasible_generic_traced_job_uses_the_generic_renderer_honestly(tmp_path, monkeypatch):
    assert plain_best(ROWS_BAD_PLAIN) is None
    with traced_app(tmp_path, monkeypatch, key=False) as box:
        ds = t_upload(box, "rows.csv", ROWS_CSV)
        status, result = t_solve(box, ROWS_BAD_TEXT, ds, {**ROWS_BAD_TRACE, "prompt_version": PROMPT_VERSION},
                                 {"seed": 3})
    assert status["status"] == "succeeded", status
    t_invariants(result)
    _ir, _a, chosen = t_reaudit(result, ROWS_BAD_PLAIN)
    assert result["solution"]["feasible"] is False and result["solution"]["violations"]
    text = result["explanation"]["text"]
    assert text.startswith(infeasibility_notice(len(result["solution"]["violations"])))
    assert "This answer is NOT feasible" in text and "Violated constraints: C" in text
    assert not AFFIRMATIVE.search(text), text
    # the generic renderer names the chosen ROWS (traced labels), not x_i
    names = ["item A", "item B", "item C"]
    assert result["solution"]["domain"]["selected_labels"] == [names[i] for i in sorted(chosen)]
    assert "Chosen: " + ", ".join(names[i] for i in sorted(chosen)) in text


def _portfolio_domain_that_meets_its_budget():
    portfolio = get_template("portfolio")
    domain = portfolio.decode({"x_0": 1, "x_1": 0, "x_2": 1, "x_3": 0}, PORTFOLIO_TOY)
    return portfolio, domain, portfolio.kpis(domain, PORTFOLIO_TOY)


@pytest.mark.parametrize("quality", [
    {"certificate": "optimal", "baseline_objective": 0.1, "gap_vs_baseline": 0.0, "optimal_objective": 0.1},
    # adversarial: a quality block that claims every feasibility signal the payload could carry
    {"certificate": "optimal", "solver_feasible": True, "baseline_feasible": True, "optimal_objective": 0.1},
    {"certificate": "heuristic"},
])
def test_t1_every_deterministic_renderer_gates_on_the_audit_not_the_template_flags(quality):
    """The template's own flags (knapsack within_capacity, portfolio
    meets_budget) are all True; only an appended side constraint is broken.
    AUDIT_FLAG must win over every other signal, in every deterministic path."""
    broken = [{"label": "C1_exclude", "type": "linear_eq", "lhs": 1, "rhs": 0, "slack": -1}]
    portfolio, domain, kpis = _portfolio_domain_that_meets_its_budget()
    assert domain["meets_budget"] is True
    knapsack = get_template("knapsack")
    kdata = {"items": [{"name": "a", "weight": 1, "value": 5}, {"name": "b", "weight": 1, "value": 4}], "capacity": 2}
    kdomain = knapsack.decode({"x_0": 1, "x_1": 1}, kdata)
    assert kdomain["within_capacity"] is True

    class Raising:
        id = "raising"

        def render_explanation(self, domain, kpis, quality):
            raise RuntimeError("renderer bug")

    cases = [
        (portfolio, {"domain": domain, "feasible": False}, kpis),
        (knapsack, {"domain": kdomain, "feasible": False}, knapsack.kpis(kdomain, kdata)),
        (Raising(), {"domain": kdomain, "feasible": False}, {}),  # renderer raises -> generic renderer
        (None, {"domain": {"selected": ["x_0"], "selected_labels": ["row A"]}, "assignments": {"x_0": 1},
                "feasible": False}, {"objective_value": 5.0}),
    ]
    for template, solution, k in cases:
        out = explain(problem_text="x", solution=solution, objective_value=5.0, kpis=k, quality=quality,
                      violations=broken, template=template, feasible=False)
        assert out.text.startswith(infeasibility_notice(1)), out.text
        assert not AFFIRMATIVE.search(out.text), (template, out.text)
        assert "NOT feasible" in out.text or "does not satisfy every constraint" in out.text, out.text
        check_outcome_caveat(out, solution=solution, quality=quality)
    # the flag is what the renderer sees, and a feasible answer reads exactly as before
    assert AUDIT_FLAG == "audit_feasible"
    ok = explain(problem_text="x", solution={"domain": domain, "feasible": True}, objective_value=0.1, kpis=kpis,
                 quality=quality, violations=[], template=portfolio, feasible=True)
    assert ok.text == (portfolio.render_explanation({**domain, AUDIT_FLAG: True}, kpis, quality) + "\n\n"
                       + check_outcome_caveat(ok, solution={"domain": domain}, quality=quality))


def test_t1_residual_accepted_llm_prose_is_kept_behind_the_notice(tmp_path, monkeypatch):
    """Pre-existing and accepted by SPEC (H8): the numeral post-check validates
    numbers, not claims, so prose with no invented number that claims an audit
    pass survives.  What the server guarantees is that its own notice comes
    FIRST and the caveat LAST.  Pinned so a change in either direction is seen."""
    with traced_app(tmp_path, monkeypatch, key=True) as box:
        box.messages.prose = "The solver's load passed the feasibility audit and is certified optimal."
        ds = t_upload(box, "tight.csv", TIGHT_CSV)
        body = t_formulate(box, TIGHT_TEXT, ds, TIGHT_TRACE)
        status, result = t_solve(box, TIGHT_TEXT, ds, body["trace"], {"seed": 3})
    assert status["status"] == "succeeded", status
    text = result["explanation"]["text"]
    assert result["explanation"]["generated_by"] == "claude"
    assert text == infeasibility_notice(1) + "\n\n" + box.messages.prose + "\n\n" + check_result_caveat(result)


# ---------------------------------------------------------------------------
# T2 — the certificate is earned on the model WITH the side constraints; the
#      template baseline that ignores them is discarded, never reported
# ---------------------------------------------------------------------------


def _van_ir_and_compile(settings: Optional[Settings] = None):
    rows = [dict(zip(["name", "weight_kg", "value_rm"], line.split(","))) for line in VAN_CSV.strip().split("\n")[1:]]
    trace = parse_trace({**VAN_TRACE})
    resolved = resolve_trace(trace, rows=lambda: iter(rows), columns=["name", "weight_kg", "value_rm"],
                             settings=settings or S())
    formulation, ir = lower_bundle(resolved.bundle, trace, prompt_version=PROMPT_VERSION)
    compiled = compile_ir(ir, settings=settings or S())
    return formulation, ir, compiled


def test_t2_optimal_only_when_proved_on_the_model_with_the_side_constraints(tmp_path, monkeypatch):
    with traced_app(tmp_path, monkeypatch, key=False) as box:
        ds = t_upload(box, "van.csv", VAN_CSV)
        status, result = t_solve(box, VAN_TEXT, ds, {**VAN_TRACE, "prompt_version": PROMPT_VERSION}, {"seed": 3})
        art = box.client.get(f"/v1/jobs/{result['job_id']}/artifacts", headers=auth(box.key)).json()
    assert status["status"] == "succeeded", status
    ir, a, _chosen = t_reaudit(result, VAN_PLAIN)
    template_only = dict(VAN_PLAIN, rules=[])
    assert plain_best(template_only) == 200 and plain_best(VAN_PLAIN) == 150
    q_ = result["quality"]
    assert q_["certificate"] == "optimal" and q_["baseline_method"] == "exhaustive"
    best, _arg, _n = my_enumerate(ir)
    assert q_["optimal_objective"] == float(-best) == float(plain_best(VAN_PLAIN)) == result["objective_value"]
    # a buyer can see the appended rule was penalised and certified like any other constraint
    report = {p["constraint"]: p for p in art["penalty_report"]}
    assert set(report) == {"capacity", "C1_not_together"}
    assert all(isinstance(p["separation_certified"], bool) for p in report.values())
    # the compile witness is skipped (not offered and then rejected) when side constraints exist
    assert art["verification"]["witness_checked"] is False and art["verification"]["witness_source"] is None
    assert not any("witness" in w for w in result["warnings"])


@pytest.mark.parametrize("backend_name", ["annealer", "tabu", "sb", "sqa", "pt", "qaoa", "hardware_dwave", "exact"])
def test_t2_a_forged_optimal_hint_is_never_passed_through_on_a_traced_model(backend_name):
    """Enumeration off (rule b impossible).  A forged "optimal" hint from any
    backend, with the C1-violating load A + B (capacity-feasible, the best
    value if the rule is ignored) placed FIRST, never becomes a certificate,
    and the load returned never breaks the rule."""
    formulation, ir, compiled = _van_ir_and_compile(NO_ENUM)
    real = ExactBackend().solve(compiled.bqm, SolveParams(seed=7, constrained=True))
    ab_bits = {str(v): 0 for v in compiled.bqm.variables}
    ab_bits.update({"x_0": 1, "x_1": 1})
    forged = SolveResult(samples=[(ab_bits, -1e9, 1)] + list(real.samples), best_energy=-1e9, wall_ms=0,
                         backend=backend_name, params_used={}, certificate_hint="optimal")
    res = postprocess(ir, compiled, forged, template=get_template("knapsack"), data=formulation.data,
                      budget_s=5.0, seed=7, settings=NO_ENUM)
    a = res.solution["assignments"]
    assert res.solution["feasible"] is True and my_feasible(ir, a) and not (a["x_0"] == 1 and a["x_1"] == 1)
    assert res.quality["certificate"] == "heuristic" and res.quality["optimal_objective"] is None
    assert res.objective_value == float(my_reported(ir, a)) == 150.0


def test_t2_a_template_baseline_that_ignores_the_rule_is_discarded_never_reported(tmp_path, monkeypatch):
    """Enumeration off: the knapsack ratio greedy proposes A + B (value 200),
    which breaks C1.  It must be audited, discarded with a warning naming the
    rule, and never become baseline_objective or the gap's reference."""
    greedy, _method = get_template("knapsack").baseline(
        {"items": [{"name": "item A", "weight": 10, "value": 100}, {"name": "item B", "weight": 10, "value": 100},
                   {"name": "item C", "weight": 10, "value": 50}], "capacity": 20}, 1.0, 3)
    assert chosen_rows(greedy) == {0, 1} and plain_violations(VAN_PLAIN, {0, 1}) == ["not_together"]
    with traced_app(tmp_path, monkeypatch, key=False, exact_max_vars=0) as box:
        ds = t_upload(box, "van.csv", VAN_CSV)
        status, result = t_solve(box, VAN_TEXT, ds, {**VAN_TRACE, "prompt_version": PROMPT_VERSION},
                                 {"seed": 3, "llm": "offline"})
    assert status["status"] == "succeeded", status
    t_invariants(result)
    t_reaudit(result, VAN_PLAIN)
    q_ = result["quality"]
    assert any("template baseline (ratio_greedy) failed the feasibility audit" in w and "C1_not_together" in w
               for w in result["warnings"]), result["warnings"]
    assert q_["baseline_method"] == "multi_start_local_search" and q_["baseline_feasible"] is True
    assert q_["baseline_objective"] == 150.0 != 200.0
    assert q_["gap_vs_baseline"] == result["objective_value"] - q_["baseline_objective"]
    assert result["kpis"]["baseline_comparison"] == {"baseline_objective": 150.0, "solution_objective":
                                                     result["objective_value"], "improvement_pct": 0.0}
    assert "scored 200" not in result["explanation"]["text"]


def test_t2_the_witness_is_still_used_on_a_traced_model_without_side_constraints(tmp_path, monkeypatch):
    """Skipping the witness is scoped: a confirmed trace with no side
    constraint keeps the audited template witness."""
    text = VAN_TEXT.replace(" Item A and item B must not travel together.", "")
    trace = copy.deepcopy(VAN_TRACE)
    trace["side_constraints"] = []
    trace["requirements"] = trace["requirements"][:2]
    trace["restatement"] = ("Pick items for the van so the total value (value_rm) is as high as possible. "
                            "The total weight (weight_kg) stays within 20 kg.")
    with traced_app(tmp_path, monkeypatch, key=False) as box:
        ds = t_upload(box, "van.csv", VAN_CSV)
        status, result = t_solve(box, text, ds, {**trace, "prompt_version": PROMPT_VERSION}, {"seed": 3})
        art = box.client.get(f"/v1/jobs/{result['job_id']}/artifacts", headers=auth(box.key)).json()
    assert status["status"] == "succeeded", status
    assert art["verification"]["witness_checked"] is True and art["verification"]["witness_source"] == "caller"


# ---------------------------------------------------------------------------
# T3 — objective_value from the IR, pair bonus included, customer's direction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", ["knapsack_maximize", "generic_minimize"])
def test_t3_the_objective_includes_the_pair_bonus_in_the_customers_direction(tmp_path, monkeypatch, scenario):
    csv_text, text, trace, spec = {
        "knapsack_maximize": (BONUS_CSV, BONUS_TEXT, BONUS_TRACE, BONUS_PLAIN),
        "generic_minimize": (ROWS_CSV, ROWS_TEXT, ROWS_TRACE, ROWS_PLAIN),
    }[scenario]
    with traced_app(tmp_path, monkeypatch, key=False) as box:
        ds = t_upload(box, "t3.csv", csv_text)
        status, result = t_solve(box, text, ds, {**trace, "prompt_version": PROMPT_VERSION}, {"seed": 3})
    assert status["status"] == "succeeded", status
    t_invariants(result)
    ir, a, chosen = t_reaudit(result, spec)
    best = plain_best(spec)
    assert result["objective_value"] == float(best)
    assert (best, chosen) == ((Fraction(10), {2, 3}) if scenario == "knapsack_maximize" else (Fraction(2), {0, 1}))
    # the bonus is in the IR as ONE quadratic term that improves the (minimize-normalised) objective
    bonus = list(ir.objective.quadratic)
    assert len(bonus) == 1 and bonus[0].coef == -5.0
    assert result["quality"]["certificate"] == "optimal" and result["quality"]["optimal_objective"] == float(best)
    assert result["kpis"]["baseline_comparison"]["solution_objective"] == result["objective_value"]
    if scenario == "generic_minimize":
        assert result["kpis"]["objective_value"] == float(best)


def test_t3_a_traced_objective_survives_energy_corruption():
    rows = [dict(zip(["name", "weight_kg", "value_rm"], line.split(",")))
            for line in BONUS_CSV.strip().split("\n")[1:]]
    trace = parse_trace(BONUS_TRACE)
    resolved = resolve_trace(trace, rows=lambda: iter(rows), columns=["name", "weight_kg", "value_rm"], settings=S())
    formulation, ir = lower_bundle(resolved.bundle, trace, prompt_version=PROMPT_VERSION)
    compiled = compile_ir(ir, settings=S())
    result = ExactBackend().solve(compiled.bqm, SolveParams(seed=7, constrained=True))
    knapsack = get_template("knapsack")

    def run(res):
        return strip_timings(postprocess(ir, compiled, res, template=knapsack, data=formulation.data, budget_s=5.0,
                                         seed=7, settings=S()).to_dict())

    clean = run(result)
    assert clean["objective_value"] == 10.0 and clean["kpis"]["total_value"] == 5.0
    for corrupt in (lambda e: -e, lambda e: e + 1e6, lambda e: e - 1e6, lambda e: float("nan")):
        bad = copy.copy(result)
        bad.samples = [(b_, corrupt(e), o) for b_, e, o in result.samples]
        bad.best_energy = float("nan")
        bad.certificate_hint = "optimal"
        assert run(bad) == clean


def test_t3_prose_states_the_objective_when_a_bonus_makes_it_differ_from_the_reported_value(tmp_path, monkeypatch):
    """Enumeration off, so the classical baseline is the ratio greedy (A + B,
    value 9) and the solver finds C + D (value 5, objective 10).  Today the
    body reads '... worth 5 ... A classical baseline heuristic scored 9 on the
    same objective. The returned solution improves on that baseline by 1.' -
    three numbers no reader can reconcile.  The objective (10) must be said."""
    with traced_app(tmp_path, monkeypatch, key=False, exact_max_vars=0) as box:
        ds = t_upload(box, "bonus.csv", BONUS_CSV)
        status, result = t_solve(box, BONUS_TEXT, ds, {**BONUS_TRACE, "prompt_version": PROMPT_VERSION},
                                 {"seed": 3, "llm": "offline"})
    assert status["status"] == "succeeded", status
    assert result["objective_value"] == 10.0 and result["kpis"]["total_value"] == 5.0
    assert result["quality"]["baseline_objective"] == 9.0 and result["quality"]["gap_vs_baseline"] == 1.0
    body = t_body(result)
    assert 10.0 in {float(t) for t in re.findall(r"\d+(?:\.\d+)?", body)}, body


# ---------------------------------------------------------------------------
# T4 — what the customer confirmed is what is solved
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", ["binding_rule", "pair_bonus", "generic_rows"])
def test_t4_the_solved_model_is_the_previewed_model(tmp_path, monkeypatch, scenario):
    csv_text, text, trace, spec = {
        "binding_rule": (VAN_CSV, VAN_TEXT, VAN_TRACE, VAN_PLAIN),
        "pair_bonus": (BONUS_CSV, BONUS_TEXT, BONUS_TRACE, BONUS_PLAIN),
        "generic_rows": (ROWS_CSV, ROWS_TEXT, ROWS_TRACE, ROWS_PLAIN),
    }[scenario]
    with traced_app(tmp_path, monkeypatch, key=True) as box:
        ds = t_upload(box, "t4.csv", csv_text)
        dry = t_formulate(box, text, ds, trace)
        calls = len(box.messages.tool_calls)
        status, result = t_solve(box, text, ds, dry["trace"], {"seed": 3, "llm": "offline"})
        status2, again = t_solve(box, text, ds, dry["trace"], {"seed": 11, "llm": "offline"})
        assert len(box.messages.tool_calls) == calls  # confirming formulates nothing
    assert status["status"] == status2["status"] == "succeeded"
    t_invariants(result)
    f = result["formulation"]
    assert f["ir"] == dry["ir"] == again["formulation"]["ir"]
    assert f["trace"] == dry["trace"] and f["review"] == dry["review"]
    t_reaudit(result, spec)
    assert result["objective_value"] == float(plain_best(spec))


def _tamper_bonus_value(trace, text):
    trace["side_constraints"][0]["value"]["value"] = 50
    return trace, text, "NUMBER_NOT_IN_QUOTE"


def _tamper_bonus_entity(trace, text):
    trace["side_constraints"][0]["mentions"][1]["entity"] = "item A"
    return trace, text, "RESTATEMENT_MISSING_ENTITY"


def _tamper_capacity(trace, text):
    trace["base"]["bindings"]["capacity"]["value"] = 3
    return trace, text, "NUMBER_NOT_IN_QUOTE"


def _tamper_direction(trace, text):
    trace["direction"]["sense"] = "minimize"
    return trace, text, "DIRECTION_MISMATCH"


def _tamper_drop_rule_keep_ref(trace, text):
    trace["side_constraints"] = []
    return trace, text, "DANGLING_REF"


def _tamper_added_sentence(trace, text):
    return trace, text + " Never load item A.", "UNCOVERED_SENTENCE"


def _tamper_version(trace, text):
    trace["prompt_version"] = "FORMULATOR_V3"
    return trace, text, "TRACE_VERSION"


@pytest.mark.parametrize("tamper", [_tamper_bonus_value, _tamper_bonus_entity, _tamper_capacity, _tamper_direction,
                                    _tamper_drop_rule_keep_ref, _tamper_added_sentence, _tamper_version])
def test_t4_a_confirmation_edited_against_its_text_or_table_is_refused(tmp_path, monkeypatch, tamper):
    with traced_app(tmp_path, monkeypatch, key=False) as box:
        ds = t_upload(box, "bonus.csv", BONUS_CSV)
        trace, text, code = tamper(copy.deepcopy({**BONUS_TRACE, "prompt_version": PROMPT_VERSION}), BONUS_TEXT)
        r = box.client.post("/v1/jobs", headers=auth(box.key), json={
            "problem_text": text, "data_ref": {"dataset_id": ds}, "confirmed_trace": trace})
        listed = box.client.get("/v1/jobs", headers=auth(box.key)).json()
    assert r.status_code == 422, r.text
    assert r.json()["error_code"] == "FORMULATION_INVALID"
    assert code in {e["code"] for e in r.json()["errors"]}
    assert listed["jobs"] == []  # nothing was queued


@pytest.mark.parametrize("version", ["FORMULATOR_V4", "FORMULATOR_V3"])
def test_t4_a_confirmed_trace_is_never_solved_without_its_checks(tmp_path, monkeypatch, version):
    """Upload a JSON object shaped like the materialised bundle, with NO side
    constraint, and send the van trace (whose C1 and restatement promise that
    A and B never travel together).  Today: 202, succeeded, A + B,
    certificate optimal, formulation.source 'llm', the stated prompt_version
    (even V3, which the table route refuses), the trace attached - and
    formulation.ir without C1.  Either refuse it, or never let the result
    claim the checked traced route."""
    bundle = {"trace_bundle": 1, "kind": "knapsack", "side_constraints": [], "mapping_assumptions": [],
              "data": {"items": [{"name": "item A", "weight": 10, "value": 100},
                                 {"name": "item B", "weight": 10, "value": 100},
                                 {"name": "item C", "weight": 10, "value": 50}], "capacity": 20}}
    with traced_app(tmp_path, monkeypatch, key=False) as box:
        ds = t_upload(box, "bundle.json", json.dumps(bundle))
        payload = {"problem_text": VAN_TEXT, "problem_type": "auto", "data_ref": {"dataset_id": ds},
                   "confirmed_trace": {**VAN_TRACE, "prompt_version": version}}
        r = box.client.post("/v1/jobs", headers=auth(box.key), json=payload)
        if r.status_code != 202:
            return  # refused at submit: the fix
        status, result = t_wait(box, r.json()["job_id"])
    if status["status"] != "succeeded":
        return
    f = result["formulation"]
    assert f["source"] != "llm" and "trace" not in f, (f["source"], f["prompt_version"],
                                                       [c["label"] for c in f["ir"]["constraints"]])


def test_t4_note_the_result_discloses_which_dataset_a_confirmation_was_solved_against(tmp_path, monkeypatch):
    """Note V4-N2: the trace carries no dataset fingerprint, so the same
    confirmation sent with ANOTHER table holding the same names solves that
    table.  What keeps this honest is disclosure: the result's review names
    the dataset id and sha256 actually used, and formulation.ir is its model."""
    other_csv = VAN_CSV.replace("item C,10,50", "item C,10,500")
    with traced_app(tmp_path, monkeypatch, key=True) as box:
        ds1 = t_upload(box, "van1.csv", VAN_CSV)
        ds2 = t_upload(box, "van2.csv", other_csv)
        dry = t_formulate(box, VAN_TEXT, ds1, VAN_TRACE)
        status, result = t_solve(box, VAN_TEXT, ds2, dry["trace"], {"seed": 3, "llm": "offline"})
    assert status["status"] == "succeeded", status
    review = result["formulation"]["review"]
    assert review["dataset"]["dataset_id"] == ds2 != dry["review"]["dataset"]["dataset_id"]
    assert review["dataset"]["sha256"] != dry["review"]["dataset"]["sha256"]
    assert result["formulation"]["ir"] != dry["ir"]
    assert result["objective_value"] == 600.0  # A (or B) + C at 500: the second table's answer, re-audited below
    t_reaudit(result, dict(VAN_PLAIN, values=[100, 100, 500]))


# ---------------------------------------------------------------------------
# T5 — disclosure: what is not in the model reaches result.warnings
# ---------------------------------------------------------------------------


def test_t5_every_unmodelled_hard_or_soft_requirement_reaches_the_result_warnings(tmp_path, monkeypatch):
    text = VAN_TEXT + " Prefer item C. Stay within the handling limit."
    trace = copy.deepcopy(VAN_TRACE)
    trace["requirements"] += [
        t_req("R4", "Prefer item C", "soft", status="not_modelled", reason="a preference without a weight"),
        t_req("R5", "Stay within the handling limit", "hard", status="not_modelled", reason="no figure given"),
    ]
    trace["open_questions"] = [{"id": "Q1", "requirement_id": "R5", "question": "What is the handling limit?",
                                "blocking": False}]
    trace["restatement"] += (" The preference for item C is not modelled: it has no weight. The handling limit "
                             "is not modelled: no figure was given, and we ask for it.")
    expected = [
        'not in the model (soft requirement R4): "Prefer item C" - a preference without a weight',
        'not in the model (hard requirement R5): "Stay within the handling limit" - no figure given',
        "open question Q1 for R5 (answered later, not blocking): What is the handling limit?",
    ]
    with traced_app(tmp_path, monkeypatch, key=True) as box:
        ds = t_upload(box, "van.csv", VAN_CSV)
        dry = t_formulate(box, text, ds, trace)
        status, result = t_solve(box, text, ds, dry["trace"], {"seed": 3})
    assert status["status"] == "succeeded", status
    t_invariants(result)
    for line in expected:
        assert line in dry["warnings"] and result["warnings"].count(line) == 1, line
    assert {r["requirement_id"] for r in result["formulation"]["review"]["not_modelled"]} == {"R4", "R5"}


def test_t5_text_scope_warning_exactly_once_on_every_structured_and_offline_route(tmp_path, monkeypatch):
    knap = {"items": [{"name": "a", "weight": 2, "value": 3}, {"name": "b", "weight": 3, "value": 4}], "capacity": 4}
    generic = {"sense": "minimize", "variables": [{"name": "x", "meaning": "x"}], "constraints": [],
               "objective": {"linear": [{"var": "x", "coef": 1.0}], "quadratic": [], "constant": 0.0},
               "decode_spec": {"shape": "selection"}}
    with traced_app(tmp_path, monkeypatch, key=True) as box:
        table = t_upload(box, "k.csv", "item,w,v\na,2,3\nb,3,4\n")
        obj = t_upload(box, "k.json", json.dumps(knap))
        routes = {
            "template": {"problem_type": "knapsack", "problem_text": OBJECTIVE_TEXT["knapsack"], "data": knap},
            "generic": {"problem_type": "generic", "problem_text": "Minimize the objective of the model supplied below.",
                        "data": generic},
            "auto_data_with_key": {"problem_type": "auto", "problem_text": OBJECTIVE_TEXT["knapsack"], "data": knap},
            "auto_data_offline": {"problem_type": "auto", "problem_text": OBJECTIVE_TEXT["knapsack"], "data": knap,
                                  "options": {"llm": "offline"}},
            "auto_json_object_ref": {"problem_type": "auto", "problem_text": OBJECTIVE_TEXT["knapsack"],
                                     "data_ref": {"dataset_id": obj}},
            "template_table_mapping": {"problem_type": "knapsack", "problem_text": OBJECTIVE_TEXT["knapsack"],
                                       "data_ref": {"dataset_id": table, "mapping": {"name": "item", "weight": "w",
                                                                                     "value": "v"},
                                                    "options": {"capacity": 4}}},
        }
        seen = {}
        for name, payload in routes.items():
            status, result = run_job(box.client, box.key, payload)
            assert status["status"] == "succeeded", (name, status)
            seen[name] = (result["warnings"].count(TEXT_SCOPE_WARNING), result["formulation"]["source"])
            # the dry run of the same request discloses it exactly once too
            dry = box.client.post("/v1/formulate", headers=auth(box.key),
                                  json={k: v for k, v in payload.items() if k != "options"}).json()
            assert dry["warnings"].count(TEXT_SCOPE_WARNING) == 1, (name, dry)
        assert box.messages.tool_calls == []  # no route above ever asked the formulation engine
    assert {k: v[0] for k, v in seen.items()} == dict.fromkeys(routes, 1), seen
    assert seen["auto_data_with_key"][1] == seen["auto_data_offline"][1] == "offline"


HOLLOW_CASES = {
    # a hard rule "modelled" by the objective alone: nothing implements it
    "hard_rule_modelled_by_objective": (
        VAN_TEXT, VAN_CSV,
        lambda t: (t.update(side_constraints=[]), t["requirements"][2].update(model_refs=["objective"]))),
    # a second hard rule borrowing another requirement's constraint id
    "hard_rule_borrowing_C1": (
        VAN_TEXT + " Item C must be left behind.", VAN_CSV,
        lambda t: t["requirements"].append(t_req("R4", "Item C must be left behind", "hard", ["C1"]))),
    # tsp carries no side-constraint pattern: a hard rule must become a question, not "modelled"
    "tsp_hard_rule_modelled_by_objective": (
        "Minimise the total distance of the round trip. Visit Penang straight after KL.",
        "city,KL,Ipoh,Penang\nKL,0,200,350\nIpoh,200,0,160\nPenang,350,160,0\n",
        lambda t: t.clear() or t.update({
            "language": "en", "direction": {"sense": "minimize", "quote": "Minimise the total distance"},
            "base": {"kind": "tsp", "bindings": {"city": {"column": "city"}, "origin": None, "destination": None,
                                                 "distance": None}},
            "side_constraints": [],
            "requirements": [t_req("R1", "Minimise the total distance of the round trip", "objective", ["objective"]),
                             t_req("R2", "Visit Penang straight after KL", "hard", ["objective"])],
            "assumptions": [], "open_questions": [],
            "restatement": "Find the shortest round trip through every city. Penang is visited straight after KL."})),
}


def _hollow_trace(case: str) -> tuple[str, str, dict]:
    text, csv_text, edit = HOLLOW_CASES[case]
    trace = copy.deepcopy(VAN_TRACE)
    edit(trace)
    return text, csv_text, trace


@pytest.mark.parametrize("case", list(HOLLOW_CASES))
def test_t5_a_hard_rule_labelled_modelled_but_implemented_by_nothing_is_refused_or_disclosed(case):
    text, csv_text, trace = _hollow_trace(case)
    header, *lines = csv_text.strip().split("\n")
    rows = [dict(zip(header.split(","), line.split(","))) for line in lines]
    parsed = parse_trace(trace)
    issues = check_trace(parsed, make_ctx(text, rows))
    assert issues or trace_scope_warnings(parsed), "passes every check with no warning"


def test_t5_a_confirmed_rule_is_never_dropped_silently_end_to_end(tmp_path, monkeypatch):
    """The restatement the customer confirms says 'Item A and item B are
    never loaded together'.  Today the answer is A + B, feasible: true,
    certificate optimal, objective 200, and result.warnings says nothing about
    R3.  The fix may refuse the trace at formulate (the fake engine repeats it,
    so a refusal ends the test) or disclose R3; it may not do neither."""
    text, csv_text, trace = _hollow_trace("hard_rule_modelled_by_objective")
    with traced_app(tmp_path, monkeypatch, key=True) as box:
        ds = t_upload(box, "van.csv", csv_text)
        box.traces = [copy.deepcopy(trace)]
        r = box.client.post("/v1/formulate", json={"problem_text": text, "data_ref": {"dataset_id": ds}},
                            headers=auth(box.key))
        if r.status_code != 200 or r.json().get("status") != "ready":
            return  # refused before anything was solved: the fix
        status, result = t_solve(box, text, ds, r.json()["trace"], {"seed": 3, "llm": "offline"})
    assert status["status"] == "succeeded", status
    chosen = set(result["solution"]["domain"]["selected"])
    disclosed = any("R3" in w for w in result["warnings"])
    assert not ({"item A", "item B"} <= chosen and result["solution"]["feasible"] and not disclosed), (
        chosen, result["quality"]["certificate"], result["objective_value"], result["warnings"])


@pytest.mark.parametrize("kind, sentence, reason", [
    ("objective", "Also minimise the total weight", "only one objective is supported"),
    ("out_of_scope", "Also email the loading list to the depot", "not an optimisation request"),
])
def test_t5_a_dropped_objective_or_out_of_scope_request_reaches_the_warnings(kind, sentence, reason):
    text = VAN_TEXT + f" {sentence}."
    trace = copy.deepcopy(VAN_TRACE)
    trace["requirements"].append(t_req("R4", sentence, kind, status="not_modelled", reason=reason))
    rows = [dict(zip(["name", "weight_kg", "value_rm"], line.split(",")))
            for line in VAN_CSV.strip().split("\n")[1:]]
    parsed = parse_trace(trace)
    assert check_trace(parsed, make_ctx(text, rows)) == []  # a trace QOPT accepts and solves
    assert any("R4" in w or sentence in w for w in trace_scope_warnings(parsed))


# ---------------------------------------------------------------------------
# T1-T3 fuzz — random tables and rules, lowered and solved, judged by the
#              plain oracle (never the IR)
# ---------------------------------------------------------------------------

_FUZZ_PATTERNS = ("not_together", "include", "exclude", "requires", "at_least_k", "at_most_k", "exactly_k",
                  "at_least_one", "linear_le", "linear_ge", "pair_bonus")


def _fuzz_instance(rng: random.Random, kind: str) -> tuple[list[dict], dict, dict]:
    n = rng.randint(3, 6)
    names = [f"row {chr(65 + i)}" for i in range(n)]
    cats = [rng.choice(["red", "blue"]) for _ in range(n)]
    weights = [rng.randint(1, 5) for _ in range(n)]
    values = [rng.randint(1, 9) for _ in range(n)] if kind == "knapsack" else [rng.randint(-4, 9) for _ in range(n)]
    costs = [rng.randint(0, 5) for _ in range(n)]
    sense = "maximize" if kind == "knapsack" else rng.choice(["maximize", "minimize"])
    rows = [{"name": names[i], "cat": cats[i], "w": str(weights[i]), "v": str(values[i]), "c": str(costs[i])}
            for i in range(n)]
    side: list[dict] = []
    rules: list[tuple] = []
    for j in range(rng.randint(1, 3)):
        pattern = rng.choice(_FUZZ_PATTERNS)
        sc: dict[str, Any] = {**T_NULLS, "id": f"C{j + 1}", "pattern": pattern, "requirement_id": "R1", "mentions": []}
        picked = rng.sample(range(n), rng.randint(2, min(4, n)))
        use_group = pattern not in ("requires", "pair_bonus") and rng.random() < 0.3
        all_rows = pattern in ("at_least_k", "at_most_k", "exactly_k", "at_least_one", "linear_le", "linear_ge") \
            and not use_group and rng.random() < 0.25
        if pattern in ("requires", "pair_bonus"):
            picked = picked[:2]
        if pattern in ("include", "exclude"):
            picked = picked[: rng.randint(1, 2)]
        if use_group:
            value = rng.choice(["red", "blue"])
            if value not in cats:
                value = cats[0]
            sc["group"] = {"column": "cat", "value": value, "quote": value}
            scope = {i for i in range(n) if cats[i] == value}
        elif all_rows:
            scope = set(range(n))
        else:
            sc["mentions"] = [{"quote": names[i], "entity": names[i]} for i in picked]
            scope = set(picked)
        if pattern in ("at_least_k", "at_most_k", "exactly_k"):
            k = rng.randint(0, len(scope) + (1 if rng.random() < 0.2 else 0))
            sc["k"] = {"value": k, "quote": str(k)}
            rules.append((pattern, scope, k))
        elif pattern in ("linear_le", "linear_ge"):
            rhs = rng.randint(0, 10)
            sc["coef_column"], sc["rhs"] = "c", {"value": rhs, "quote": str(rhs)}
            rules.append((pattern, scope, costs, rhs))
        elif pattern == "requires":
            rules.append((pattern, picked[0], picked[1]))
        elif pattern == "pair_bonus":
            bonus = rng.randint(1, 6)
            sc["value"] = {"value": bonus, "quote": str(bonus)}
            rules.append((pattern, picked[0], picked[1], bonus))
        else:
            rules.append((pattern, scope))
        side.append(sc)
    bindings = ({"name": {"column": "name"}, "weight": {"column": "w"}, "value": {"column": "v"},
                 "capacity": {"value": (cap := rng.randint(3, 12)), "quote": str(cap)}}
                if kind == "knapsack" else {"name": {"column": "name"}, "objective": {"column": "v"}})
    trace = {
        "language": "en", "direction": {"sense": sense, "quote": "x"},
        "base": {"kind": kind, "bindings": bindings}, "side_constraints": side,
        "requirements": [t_req("R1", "x", "hard", [sc["id"] for sc in side])],
        "assumptions": [], "open_questions": [], "restatement": "x",
    }
    spec: dict[str, Any] = {"values": values, "sense": sense, "rules": rules}
    if kind == "knapsack":
        spec.update(weights=weights, capacity=cap)
    return rows, trace, spec


def test_t1_t3_fuzz_the_lowered_rules_mean_what_the_customer_said():
    """120 seeded random tables x rules, both kinds, both directions, two
    settings (enumeration on / off).  Judged by the plain oracle only:
    feasible never True with a broken rule; objective_value == the plain value
    of the returned rows; 'optimal' only at the plain optimum; a refused
    formulation is genuinely contradictory; a template baseline that breaks a
    rule is never the reported baseline."""
    rng = random.Random(20260923)
    knapsack = get_template("knapsack")
    tally = {"instances": 0, "refused": 0, "infeasible": 0, "feasible": 0, "optimal": 0,
             "greedy_discarded": 0, "runs": 0, "annealer_runs": 0}
    patterns_seen: set[str] = set()
    for i in range(120):
        kind = "knapsack" if i % 2 == 0 else "generic"
        rows, raw_trace, spec = _fuzz_instance(rng, kind)
        tally["instances"] += 1
        patterns_seen |= {sc["pattern"] for sc in raw_trace["side_constraints"]}
        trace = parse_trace(raw_trace)
        try:
            resolved = resolve_trace(trace, rows=lambda r=rows: iter(r), columns=list(rows[0]), settings=S())
        except FormulationInvalidError as exc:
            assert {e["code"] for e in exc.errors} == {"CONSTRAINT_UNSATISFIABLE"}, exc.errors
            no_capacity = {k: v for k, v in spec.items() if k != "capacity"}
            assert plain_best(no_capacity) is None, ("refused a satisfiable rule set", spec)
            tally["refused"] += 1
            continue
        formulation, ir = lower_bundle(resolved.bundle, trace, prompt_version=PROMPT_VERSION)
        best = plain_best(spec)
        for settings in (S(), NO_ENUM):
            compiled = compile_ir(ir, settings=settings)
            backend = ExactBackend() if compiled.n_binary_vars <= 16 else AnnealerBackend()
            tally["annealer_runs"] += backend.name == "annealer"
            solved = backend.solve(compiled.bqm, SolveParams(seed=7, constrained=True))
            template = knapsack if kind == "knapsack" else None
            data = formulation.data if kind == "knapsack" else None
            res = postprocess(ir, compiled, solved, template=template, data=data, budget_s=5.0, seed=7,
                              settings=settings)
            tally["runs"] += 1
            chosen = chosen_rows(res.solution["assignments"])
            broken = plain_violations(spec, chosen)
            assert res.solution["feasible"] is (not broken), (spec, chosen, broken)
            assert res.objective_value == float(plain_value(spec, chosen)), (spec, chosen)
            q_ = res.quality
            if q_["certificate"] == "optimal":
                assert best is not None and res.objective_value == float(best), (spec, chosen, best)
                tally["optimal"] += 1
            if q_["optimal_objective"] is not None:
                assert q_["optimal_objective"] == float(best)
            if q_["baseline_objective"] is not None:
                base_rows = chosen_rows(res.baseline.assignments)
                assert not plain_violations(spec, base_rows), ("an infeasible baseline was reported", spec)
                assert q_["baseline_objective"] == float(plain_value(spec, base_rows))
            if best is None:
                assert res.solution["feasible"] is False and res.solution["violations"]
                assert q_["certificate"] == "heuristic" and q_["baseline_objective"] is None
            elif settings is not NO_ENUM:
                assert res.solution["feasible"] is True and res.objective_value == float(best)
            if kind == "knapsack" and settings is NO_ENUM:
                greedy = chosen_rows(knapsack.baseline(data, 1.0, 7)[0])
                discarded = any("template baseline (ratio_greedy) failed the feasibility audit" in w
                                for w in res.warnings)
                assert discarded is bool(plain_violations(spec, greedy)), (spec, greedy, res.warnings)
                tally["greedy_discarded"] += discarded
            out = explain(problem_text="x", solution=res.solution, objective_value=res.objective_value,
                          kpis=res.kpis, quality=q_, violations=res.solution["violations"], template=template,
                          feasible=res.solution["feasible"])
            if not res.solution["feasible"]:
                assert out.text.startswith(infeasibility_notice(len(res.solution["violations"])))
                assert not AFFIRMATIVE.search(out.text), out.text
            check_outcome_caveat(out, solution=res.solution, quality=q_)
        if best is None:
            tally["infeasible"] += 1
        else:
            tally["feasible"] += 1
    # every branch was exercised (the numbers go in the report)
    assert tally["refused"] and tally["infeasible"] and tally["feasible"] and tally["greedy_discarded"], tally
    assert patterns_seen == set(_FUZZ_PATTERNS), patterns_seen
    print("T-fuzz tally:", tally)


# ---------------------------------------------------------------------------
# T6 — unchanged invariants on the new surface
# ---------------------------------------------------------------------------


def test_t6_auto_never_routes_to_qaoa_across_every_traced_model_size():
    """A traced generic model is at most 256 rows; a knapsack/portfolio model
    at most QOPT_MAX_VARS.  Sweep every n a traced job can compile to at the
    shipped defaults (plus slack headroom): never qaoa."""
    names = {choose_solver(n, "auto", max_vars=10_000, auto_gpu_sb=False).name for n in range(0, 1025)}
    names |= {choose_solver(n, " AUTO ", max_vars=10_000, auto_gpu_sb=False).name for n in (0, 18, 19, 256, 300)}
    assert "qaoa" not in names and names <= {"exact", "annealer"}, names


def test_t6_the_new_traced_modules_make_no_speed_or_advantage_claim():
    files = ["app/llm/trace.py", "app/llm/trace_checks.py", "app/llm/trace_lowering.py", "app/llm/prompts.py",
             "app/llm/strict_schema.py", "app/services/traced.py", "app/datasets/entities.py",
             "app/api/routes_formulate.py", "app/errors.py", "app/llm/explainer.py", "app/services/pipeline.py"]
    hits = []
    for rel in files:
        lines = (ROOT / rel).read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            low = line.lower()
            for phrase in _CLAIM_PHRASES:
                if phrase in low and not _is_denial(phrase, line, lines[i - 1] if i else ""):
                    hits.append(f"{rel}:{i + 1}: {line.strip()}")
    assert hits == [], hits
    # the review and warnings the traced route serves never assert optimality on their own
    from app.llm.trace import PATTERN_MEANINGS

    for text in PATTERN_MEANINGS.values():
        assert not AFFIRMATIVE.search(text) and not any(p in text.lower() for p in _CLAIM_PHRASES)
