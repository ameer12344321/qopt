"""Honest attribution: who produced the answer, in words and numbers.

Every place that shows a result answers three questions with numbers: which
method produced the returned answer; what the QUBO path's own best answer was
(or that it found no feasible answer); how both compare with the exact
reference when one exists.  Nothing may imply the QUBO path produced, matched
or confirmed an answer it did not produce.

This file pins the result fields that carry those answers
(``solution.produced_by``, ``quality.solver_gap_vs_baseline``).
"""

from __future__ import annotations

from typing import Any

import pytest

from app.attribution import NO_METHOD, produced_by
from app.compiler import compile_ir
from app.config import Settings
from app.llm.formulator import formulate_from_template
from app.postprocess import baseline as baseline_module
from app.postprocess import postprocess, run_reference
from app.solvers import SolveResult
from app.templates import get_template
from scripts.reference_goldens import KNAPSACK_42_RATIO_GREEDY, KNAPSACK_OPTIMA, knapsack24_data


def S(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


# ---------------------------------------------------------------------------
# solution.produced_by
# ---------------------------------------------------------------------------


def test_produced_by_names_the_method_for_every_source():
    kw = {"backend": "annealer", "baseline_method": "nearest_neighbour_2opt", "reference_method": "milp"}
    assert produced_by("solver", **kw) == "annealer"
    assert produced_by("repaired_solver", **kw) == "annealer + classical repair"
    assert produced_by("classical_baseline", **kw) == "nearest-neighbour + 2-opt"
    assert produced_by("exact_reference", **kw) == "exact MILP (HiGHS)"
    assert produced_by("exact_reference", reference_method="held_karp") == "Held-Karp"
    assert produced_by("exact_reference", reference_method="knapsack_dp") == "knapsack dynamic programming"
    assert produced_by("classical_baseline", baseline_method="ratio_greedy") == "ratio greedy"
    assert produced_by("solver", backend="qaoa") == "QAOA (simulated)"
    assert produced_by("solver", backend="sb") == "simulated bifurcation"
    # an unknown method is still named, never dropped
    assert produced_by("classical_baseline", baseline_method="new_method") == "new method"
    assert produced_by("solver") == "solver"


def _knapsack(settings: Settings, *, reference: bool):
    data = knapsack24_data(42)
    template = get_template("knapsack")
    ir = formulate_from_template("knapsack", data).ir
    compiled = compile_ir(ir)
    # one known feasible, poor sample: item0 alone
    assignments = {f"x_{i}": (1 if i == 0 else 0) for i in range(24)}
    bits = {q: 0 for q in compiled.variable_map.qubit_names}
    bits.update(assignments)
    result = SolveResult(samples=[(bits, 0.0, 1)], best_energy=0.0, wall_ms=1, backend="annealer",
                         params_used={}, certificate_hint="heuristic")
    ref = run_reference(ir, template=template, data=data, settings=settings, budget_s=5.0) if reference else None
    post = postprocess(ir, compiled, result, template=template, data=data, budget_s=5.0, seed=42,
                       settings=settings, reference=ref)
    return post, data


def test_a_baseline_swap_in_names_the_baseline_and_what_it_cost_the_solver():
    post, data = _knapsack(S(), reference=False)
    sol, q = post.solution, post.quality
    own = data["items"][0]["value"]
    assert sol["source"] == "classical_baseline" and sol["produced_by"] == "ratio greedy"
    assert q["baseline_objective"] == float(KNAPSACK_42_RATIO_GREEDY) and q["solver_objective"] == own
    # the QUBO path's own answer against the baseline: positive = worse, relative to the baseline
    assert q["solver_gap_vs_baseline"] == KNAPSACK_42_RATIO_GREEDY - own > 0
    assert q["solver_gap_vs_baseline_pct"] == pytest.approx(100.0 * (KNAPSACK_42_RATIO_GREEDY - own)
                                                            / KNAPSACK_42_RATIO_GREEDY)
    # every number reported before this field existed is unchanged
    assert q["gap_vs_baseline"] == 0.0 and post.objective_value == float(KNAPSACK_42_RATIO_GREEDY)


def test_a_reference_swap_in_names_the_reference_method():
    post, data = _knapsack(S(), reference=True)
    sol, q = post.solution, post.quality
    own = data["items"][0]["value"]
    assert sol["source"] == "exact_reference" and sol["produced_by"] == "knapsack dynamic programming"
    assert post.objective_value == float(KNAPSACK_OPTIMA[42])
    assert q["solver_gap_vs_exact"] == KNAPSACK_OPTIMA[42] - own
    assert q["solver_gap_vs_baseline"] == KNAPSACK_42_RATIO_GREEDY - own


def test_no_method_is_named_when_nothing_produced_an_answer(monkeypatch):
    """No solver sample and no baseline candidate: the all-zero assignment is a
    placeholder, and no method is credited with it."""
    monkeypatch.setattr(baseline_module, "generic_multistart", lambda *a, **k: None)
    template = get_template("knapsack")
    data = knapsack24_data(42)
    ir = formulate_from_template("knapsack", data).ir
    # an all-ones template baseline breaks the capacity, so it is discarded.  The class is
    # patched, never the shared registry instance: undoing an instance patch would leave an
    # instance attribute behind that shadows every later class-level patch
    monkeypatch.setattr(type(template), "baseline",
                        staticmethod(lambda data, budget_s, seed: ({f"x_{i}": 1 for i in range(24)}, "ratio_greedy")))
    empty = SolveResult(samples=[], best_energy=0.0, wall_ms=0, backend="annealer", params_used={},
                        certificate_hint="heuristic")
    post = postprocess(ir, compile_ir(ir), empty, template=template, data=data, budget_s=1.0, seed=0,
                       settings=S(exact_max_vars=0))
    assert post.solution["produced_by"] == NO_METHOD
    assert post.quality["solver_objective"] is None and post.quality["solver_gap_vs_baseline"] is None
    assert any("all-zero assignment is reported" in w for w in post.warnings)
