"""Postprocess consumes the exact reference (app/postprocess/__init__.py).

The reference is re-audited before use, swaps in only when strictly better
(or when the returned answer is infeasible), is voided when an audited answer
contradicts it, and drives the certificate: ``optimal`` for an exact proof,
``optimal_milp`` for a HiGHS proof, ``bounded`` for a time-limited run with a
bound, ``heuristic`` when nothing certified or bounded the answer.  Every
number is in the original sense; gaps are "positive = worse".  Without a
reference, postprocess behaves exactly as before and adds no warning.
"""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from app.compiler import compile_ir
from app.config import Settings
from app.llm.formulator import formulate_from_template
import app.postprocess as postprocess_module
from app.postprocess import SOURCE_REFERENCE, postprocess
from app.postprocess.baseline import BaselineResult
from app.postprocess.reference import NOT_RUN_BLOCK, ReferenceResult, run_reference
from app.postprocess.repair import RepairOutcome
from app.solvers import AnnealerBackend, SolveParams, SolveResult
from app.templates.registry import get_template
from scripts.reference_goldens import KNAPSACK_42_RATIO_GREEDY, knapsack24_data, tsp12_data

NEW_KEYS = {"reference", "gap_vs_exact", "gap_vs_exact_pct", "optimality_gap_bound",
            "optimality_gap_bound_pct", "solver_objective", "solver_gap_vs_exact", "solver_gap_vs_exact_pct"}


def S(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def qubo_path(kind: str, data: dict, settings: Settings, *, reads: int = 500):
    """formulate -> compile -> anneal (seed 42), as the pipeline runs them."""
    outcome = formulate_from_template(kind, data)
    ir, template, fdata = outcome.ir, get_template(kind), outcome.formulation.data
    compiled = compile_ir(ir, settings=settings, max_vars=settings.max_vars)
    sr = AnnealerBackend().solve(compiled.bqm, SolveParams(
        seed=42, num_reads=reads, time_limit_s=60.0, constrained=bool(ir.constraints)))
    return ir, template, fdata, compiled, sr


def post(path, settings: Settings, reference):
    ir, template, fdata, compiled, sr = path
    return postprocess(ir, compiled, sr, template=template, data=fdata, budget_s=5.0,
                       seed=42, settings=settings, reference=reference)


def reference_for(path, settings: Settings, budget: float = 5.0) -> ReferenceResult:
    ir, template, fdata, _, _ = path
    return run_reference(ir, template=template, data=fdata, settings=settings, budget_s=budget)


@pytest.fixture(scope="module")
def knapsack42():
    s = S()
    return qubo_path("knapsack", knapsack24_data(42), s)


# ---------------------------------------------------------------------------
# swap-in and certificates
# ---------------------------------------------------------------------------


def test_knapsack_42_returns_the_exact_optimum_and_keeps_the_qubo_path_visible(knapsack42):
    s = S()
    res = post(knapsack42, s, reference_for(knapsack42, s))
    q, sol = res.quality, res.solution
    assert res.objective_value == 1033.0 and sol["source"] == SOURCE_REFERENCE == "exact_reference"
    assert sol["feasible"] is True and sol["violations"] == [] and sol["repair_applied"] is False
    assert sol["repair_log"][-1]["action"] == "exact_reference_swap_in"
    assert q["certificate"] == "optimal" and q["optimal_objective"] == 1033.0
    assert {k: q["reference"][k] for k in ("method", "status", "objective", "bound", "reason")} == {
        "method": "knapsack_dp", "status": "proven_optimal", "objective": 1033.0, "bound": 1033.0, "reason": None}
    assert q["baseline_objective"] == float(KNAPSACK_42_RATIO_GREEDY) and q["gap_vs_baseline"] == 12.0
    assert q["gap_vs_exact"] == 0.0 and q["gap_vs_exact_pct"] == 0.0
    assert q["optimality_gap_bound"] == 0.0 and q["optimality_gap_bound_pct"] == 0.0
    own = q["solver_objective"]
    assert own is not None and own < 1033.0 and q["solver_feasible"] is True
    assert q["solver_gap_vs_exact"] == 1033.0 - own > 0  # positive = the QUBO path is worse
    assert q["solver_gap_vs_exact_pct"] == pytest.approx(100.0 * (1033.0 - own) / 1033.0)
    assert any(w.startswith("the exact classical reference (knapsack_dp) replaced the returned answer")
               for w in res.warnings)
    json.dumps(res.to_dict(), allow_nan=False)


@pytest.mark.parametrize("held_karp, certificate, exact", [(12, "optimal", True), (0, "optimal_milp", False)])
def test_tsp_certificates_follow_the_kind_of_proof(held_karp, certificate, exact):
    s = S(reference_held_karp_max_cities=held_karp)
    path = qubo_path("tsp", tsp12_data(42), s, reads=100)
    ref = reference_for(path, s)
    res = post(path, s, ref)
    q = res.quality
    assert res.objective_value == 2819.0 and q["certificate"] == certificate
    assert q["reference"]["objective"] == 2819.0 and q["gap_vs_exact"] == 0.0
    # optimal_objective stays reserved for exact-arithmetic proofs
    assert q["optimal_objective"] == (2819.0 if exact else None)
    assert q["reference"]["method"] == ("held_karp" if exact else "tsp_mtz_milp")


def test_a_time_limited_reference_gives_a_bound_and_says_a_rerun_may_differ():
    rng = np.random.default_rng(7)
    nodes = [f"n{i}" for i in range(100)]
    edges = [{"u": nodes[i], "v": nodes[j], "weight": float(rng.integers(1, 10))}
             for i in range(100) for j in range(i + 1, 100) if rng.random() < 0.5]
    s = S()
    path = qubo_path("maxcut", {"nodes": nodes, "edges": edges}, s, reads=20)
    ref = reference_for(path, s, budget=0.3)
    assert ref.status == "time_limit" and ref.bound is not None
    res = post(path, s, ref)
    q = res.quality
    assert q["certificate"] == "bounded"
    assert q["reference"]["bound"] >= res.objective_value  # maximize: the bound is an upper bound
    assert q["optimality_gap_bound"] == pytest.approx(q["reference"]["bound"] - res.objective_value)
    assert q["optimality_gap_bound"] >= 0 and q["optimal_objective"] is None
    assert any("rerun can report different figures" in w for w in res.warnings)
    json.dumps(res.to_dict(), allow_nan=False)


# ---------------------------------------------------------------------------
# without a reference nothing changes
# ---------------------------------------------------------------------------


def test_without_a_reference_postprocess_is_unchanged(knapsack42):
    s = S()
    res = post(knapsack42, s, None)
    q = res.quality
    assert res.objective_value == float(KNAPSACK_42_RATIO_GREEDY)
    assert res.solution["source"] == "classical_baseline" and q["certificate"] == "heuristic"
    assert NEW_KEYS <= set(q) and q["reference"] == NOT_RUN_BLOCK
    assert all(q[k] is None for k in NEW_KEYS - {"reference", "solver_objective"})
    assert q["solver_objective"] is not None  # the QUBO path's own answer is reported either way
    assert not any("exact" in w for w in res.warnings)


# ---------------------------------------------------------------------------
# guards: a reference an audited answer contradicts is not used
# ---------------------------------------------------------------------------


def _zeros(path) -> dict:
    return {v.name: 0 for v in path[0].variables}


def test_a_proven_optimum_beaten_by_an_audited_answer_is_voided(knapsack42):
    s = S()
    fake = ReferenceResult(method="milp", status="proven_optimal", assignments=_zeros(knapsack42),
                           objective=Fraction(0), bound=Fraction(0), snap_max_denom=s.snap_max_denom)
    res = post(knapsack42, s, fake)
    q = res.quality
    assert q["reference"]["status"] == "error" and "discarded" in q["reference"]["reason"]
    assert q["certificate"] == "heuristic" and res.solution["source"] == "classical_baseline"
    assert q["gap_vs_exact"] is None and q["reference"]["objective"] is None
    assert any(w.startswith("exact reference discarded") for w in res.warnings)


def test_an_infeasible_verdict_contradicted_by_an_audited_answer_is_voided(knapsack42):
    s = S()
    res = post(knapsack42, s, ReferenceResult(method="milp", status="infeasible",
                                              snap_max_denom=s.snap_max_denom))
    assert res.quality["reference"]["status"] == "error" and res.quality["certificate"] == "heuristic"


def test_a_bound_above_an_audited_answer_is_dropped(knapsack42):
    s = S()
    fake = ReferenceResult(method="milp", status="time_limit", assignments=_zeros(knapsack42),
                           objective=Fraction(0), bound=Fraction(-500), snap_max_denom=s.snap_max_denom)
    res = post(knapsack42, s, fake)
    q = res.quality
    assert q["reference"]["status"] == "time_limit" and q["reference"]["bound"] is None
    assert q["certificate"] == "heuristic" and q["optimality_gap_bound"] is None
    assert res.solution["source"] == "classical_baseline"  # the worse incumbent is not swapped in
    assert q["gap_vs_exact"] == -1021.0  # the returned answer is 1021 better than the incumbent


def test_a_reference_from_another_snap_rule_or_failing_the_audit_is_voided(knapsack42):
    s = S()
    good = reference_for(knapsack42, s)
    res = post(knapsack42, s, replace(good, snap_max_denom=10))
    assert res.quality["reference"]["status"] == "error" and res.objective_value == 1021.0
    everything = {v.name: 1 for v in knapsack42[0].variables}
    res = post(knapsack42, s, replace(good, assignments=everything))
    assert res.quality["reference"]["status"] == "error" and res.objective_value == 1021.0
    assert "feasibility audit" in res.quality["reference"]["reason"]


def test_a_failure_inside_the_reference_step_is_contained(knapsack42):
    s = S()
    good = reference_for(knapsack42, s)
    broken = replace(good, assignments={**good.assignments, "x_0": object()})
    res = post(knapsack42, s, broken)
    q = res.quality
    assert q["reference"]["status"] == "error" and res.objective_value == 1021.0
    assert q["certificate"] == "heuristic"
    assert any("could not be applied" in w for w in res.warnings)
    json.dumps(res.to_dict(), allow_nan=False)


# ---------------------------------------------------------------------------
# rescue: the solver and the baseline both infeasible
# ---------------------------------------------------------------------------


def test_a_feasible_reference_rescues_an_infeasible_answer(monkeypatch, knapsack42):
    s = S()
    ir, template, fdata, compiled, _ = knapsack42
    everything = {v.name: 1 for v in ir.variables}  # far over capacity
    sr = SolveResult(samples=[(everything, -1.0, 1)], best_energy=-1.0, wall_ms=0,
                     backend="annealer", params_used={}, certificate_hint="heuristic")
    monkeypatch.setattr(postprocess_module, "repair_candidate",
                        lambda ir, a, **k: RepairOutcome(assignments=dict(a), success=False))
    monkeypatch.setattr(postprocess_module, "run_baseline",
                        lambda *a, **k: BaselineResult(assignments=None, method="stub", objective=None, feasible=False))
    res = postprocess(ir, compiled, sr, template=template, data=fdata, budget_s=5.0, seed=42,
                      settings=s, reference=reference_for(knapsack42, s))
    q = res.quality
    assert res.solution["source"] == "exact_reference" and res.solution["feasible"] is True
    assert res.objective_value == 1033.0 and q["certificate"] == "optimal"
    assert q["solver_feasible"] is False and q["baseline_feasible"] is False
    assert q["solver_objective"] is None and q["solver_gap_vs_exact"] is None
    assert any("because the returned answer failed the feasibility audit" in w for w in res.warnings)
