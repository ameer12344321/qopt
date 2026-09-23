"""Explanation prose for the exact reference, and audit finding H-16.

* Attribution first: the prose names the method that produced the answer
  shown, gives the QUBO path's own best feasible answer with its gap (or says
  it found none) and compares both with the exact reference.  A copied answer
  is never narrated as "matching" the method it was copied from (H-16), and
  no sentence credits the solver with an answer it did not produce.
* ``optimal_milp`` says it is a floating-point solver's proof; ``bounded``
  states the proven bound from the payload and never claims optimality.
* The H-15 veto ("the solver and the baseline both failed, so nothing
  feasible was returned") no longer fires when a feasible exact reference
  rescued the answer, so a rescued answer is not narrated as infeasible.
* Every printed number is a payload number (the numeral post-check).
"""

from __future__ import annotations

import re

import pytest

from app.llm.explainer import explain, numeral_post_check, render_generic
from app.templates._common import (
    AUDIT_FLAG,
    SOURCE_FLAG,
    answer_source,
    feasibility_verdict,
    quality_sentences,
)
from app.templates.registry import get_template
from scripts.reference_goldens import knapsack24_data
from tests.caveat_check import body_of, check_outcome_caveat

AFFIRMATIVE = re.compile(r"passed the feasibility audit|certified optimal|\bis optimal\b|optimal objective value")

REFERENCE = {"method": "knapsack_dp", "status": "proven_optimal", "objective": 1033.0,
             "bound": 1033.0, "time_s": 0.0012, "reason": None}
SWAPPED = {
    "certificate": "optimal", "baseline_method": "ratio_greedy", "baseline_objective": 1021.0,
    "gap_vs_baseline": 12.0, "gap_vs_baseline_pct": 1.1753183153770812, "optimal_objective": 1033.0,
    "baseline_feasible": True, "solver_feasible": True, "reference": REFERENCE,
    "gap_vs_exact": 0.0, "gap_vs_exact_pct": 0.0, "optimality_gap_bound": 0.0, "optimality_gap_bound_pct": 0.0,
    "solver_objective": 952.0, "solver_gap_vs_exact": 81.0, "solver_gap_vs_exact_pct": 7.841239109390126,
}
BASELINE_COPIED = {
    "certificate": "heuristic", "baseline_method": "ratio_greedy", "baseline_objective": 1021.0,
    "gap_vs_baseline": 0.0, "gap_vs_baseline_pct": 0.0, "optimal_objective": None,
    "baseline_feasible": True, "solver_feasible": True,
    "reference": {"method": None, "status": "skipped", "objective": None, "bound": None, "time_s": None,
                  "reason": "no exact reference was run for this result"},
    "gap_vs_exact": None, "gap_vs_exact_pct": None, "optimality_gap_bound": None,
    "optimality_gap_bound_pct": None, "solver_objective": 952.0, "solver_gap_vs_exact": None,
    "solver_gap_vs_exact_pct": None, "solver_gap_vs_baseline": 69.0,
    "solver_gap_vs_baseline_pct": 6.758080313418217,
}


def body(outcome) -> str:
    return body_of(outcome.text)


# ---------------------------------------------------------------------------
# H-16
# ---------------------------------------------------------------------------


def test_a_copied_baseline_answer_names_the_baseline_and_the_solvers_own_answer():
    sentences = quality_sentences(BASELINE_COPIED, True, source="classical_baseline",
                                  produced_by="ratio greedy", solver="annealer")
    text = " ".join(sentences)
    assert "match" not in text
    assert sentences[:2] == [
        "The answer shown, scoring 1021, was produced by the classical ratio greedy baseline, not by the annealer.",
        "The best feasible answer the annealer found was 952, 69 (6.76%) worse than the baseline's answer.",
    ]
    assert numeral_post_check(text, {"quality": BASELINE_COPIED, "solution": {"produced_by": "ratio greedy"}}) == []
    no_solver = {**BASELINE_COPIED, "solver_feasible": False, "solver_objective": None,
                 "solver_gap_vs_baseline": None, "solver_gap_vs_baseline_pct": None}
    text = " ".join(quality_sentences(no_solver, True, source="classical_baseline",
                                      produced_by="ratio greedy", solver="annealer"))
    assert "match" not in text and "The annealer found no feasible answer." in text


def test_an_answer_the_solver_found_is_credited_to_it_and_compared_with_the_baseline():
    solver_run = {**BASELINE_COPIED, "solver_objective": 1021.0, "solver_gap_vs_baseline": 0.0,
                  "solver_gap_vs_baseline_pct": 0.0}
    for source, head in (
        ("solver", "The answer shown was produced by the annealer."),
        ("repaired_solver", "The answer shown was produced by the annealer and then repaired: none of its "
                            "samples satisfied every constraint, so QOPT's classical repair step changed one "
                            "until every constraint held."),
    ):
        sentences = quality_sentences(solver_run, True, source=source, solver="annealer")
        assert sentences[0] == head
        assert "The classical baseline scored 1021, the same as the answer shown." in sentences
        assert not any("match" in x for x in sentences)
    # no source: nothing is attributed, and nothing "matches" either
    text = " ".join(quality_sentences(solver_run, True))
    assert "produced by" not in text and "match" not in text


def test_a_swapped_in_reference_names_itself_and_the_qubo_path_score():
    sentences = quality_sentences(SWAPPED, True, source="exact_reference",
                                  produced_by="knapsack dynamic programming", solver="annealer")
    text = " ".join(sentences)
    assert "match" not in text
    assert sentences[:2] == [
        "The answer shown, scoring 1033, was produced by the exact classical reference (knapsack dynamic "
        "programming), not by the annealer.",
        "The best feasible answer the annealer found was 952, 81 (7.84%) worse than the reference's answer.",
    ]
    assert "The classical baseline scored 1021; the answer shown improves on it by 12 (1.18%)." in text
    assert sentences[-1] == "The certified optimal objective value is 1033."
    assert numeral_post_check(text, {"quality": SWAPPED}) == []


def test_the_qubo_path_shortfall_is_reported_when_something_else_was_returned():
    tsp = {**SWAPPED, "baseline_objective": 2819.0, "gap_vs_baseline": 0.0, "gap_vs_baseline_pct": 0.0,
           "optimal_objective": 2819.0, "reference": {**REFERENCE, "method": "held_karp", "objective": 2819.0,
                                                      "bound": 2819.0},
           "solver_objective": 3823.0, "solver_gap_vs_exact": 1004.0, "solver_gap_vs_exact_pct": 35.6154664774743,
           "solver_gap_vs_baseline": 1004.0, "solver_gap_vs_baseline_pct": 35.6154664774743}
    sentences = quality_sentences(tsp, True, source="classical_baseline",
                                  produced_by="nearest-neighbour + 2-opt", solver="annealer")
    text = " ".join(sentences)
    assert sentences[:2] == [
        "The answer shown, scoring 2819, was produced by the classical nearest-neighbour + 2-opt baseline, "
        "not by the annealer.",
        "The best feasible answer the annealer found was 3823, 1004 (35.62%) worse than the baseline's answer.",
    ]
    # both answers against the exact reference
    assert ("The exact classical reference (Held-Karp) scored 2819: the answer shown scored the same, and the "
            "best feasible answer the annealer found is 1004 (35.62%) worse.") in text
    assert "match" not in text
    # the one digit of the method's name is a payload token only through solution.produced_by
    assert numeral_post_check(text, {"quality": tsp, "solution": {"produced_by": "nearest-neighbour + 2-opt"}}) == []
    assert numeral_post_check(text, {"quality": tsp}) == ["2"]


def test_the_classical_baseline_is_named_only_when_it_produced_the_answer():
    """Its method string may carry digits ("2opt") no payload number backs, so
    the baseline sentence says "the classical baseline"; the attribution names
    it through produced_by."""
    q = {**SWAPPED, "baseline_method": "nearest_neighbour_2opt"}
    text = " ".join(quality_sentences(q, True, source="exact_reference", solver="annealer"))
    assert "The classical baseline scored 1021" in text and "2-opt" not in text and "2opt" not in text
    # without produced_by the reference is named by its method, which carries no digits
    assert "produced by the exact classical reference (knapsack dynamic programming)" in text
    assert numeral_post_check(text, {"quality": q}) == []


# ---------------------------------------------------------------------------
# the new certificates
# ---------------------------------------------------------------------------


def test_optimal_milp_says_what_kind_of_proof_it_is():
    q = {**SWAPPED, "certificate": "optimal_milp", "optimal_objective": None}
    text = " ".join(quality_sentences(q, True, source="solver"))
    assert "passed the feasibility audit" in text and "floating-point arithmetic, not exact arithmetic" in text
    assert "certified optimal" not in text  # "certified" stays with the exact-arithmetic proofs
    unknown = " ".join(quality_sentences(q, None, source="solver"))
    assert "floating-point" in unknown and "passed the feasibility audit" not in unknown


def test_bounded_states_the_bound_and_claims_no_optimum():
    q = {**BASELINE_COPIED, "certificate": "bounded", "optimality_gap_bound": 312.5,
         "optimality_gap_bound_pct": 2.46,
         "reference": {"method": "milp", "status": "time_limit", "objective": 12700.0, "bound": 13012.5,
                       "time_s": 2.5, "reason": "HiGHS stopped at the time limit before proving optimality"}}
    text = " ".join(quality_sentences(q, True, source="solver"))
    assert "optimality is not certified" in text
    assert "no solution is better than this one by more than 312.50 (2.46%)" in text
    assert not re.search(r"certified optimal|\bis optimal\b|optimal objective value", text)
    assert numeral_post_check(text, {"quality": q}) == []


def test_new_certificates_never_claim_anything_on_an_infeasible_answer():
    for certificate in ("optimal_milp", "bounded"):
        text = " ".join(quality_sentences({**SWAPPED, "certificate": certificate}, False))
        assert not AFFIRMATIVE.search(text) and "NOT feasible" in text


# ---------------------------------------------------------------------------
# H-15 veto and the rescue
# ---------------------------------------------------------------------------


def test_the_veto_ignores_a_rescue_by_the_exact_reference():
    failed = {"solver_feasible": False, "baseline_feasible": False}
    assert feasibility_verdict({}, failed) is False  # unchanged without a reference
    rescued = {**failed, "reference": REFERENCE}
    assert feasibility_verdict({}, rescued) is None
    assert feasibility_verdict({AUDIT_FLAG: True}, rescued) is True
    assert feasibility_verdict({AUDIT_FLAG: False}, rescued) is False
    voided = {**failed, "reference": {**REFERENCE, "status": "error", "objective": None}}
    assert feasibility_verdict({}, voided) is False


@pytest.mark.parametrize("use_template", [True, False])
def test_a_rescued_answer_is_narrated_as_feasible(use_template):
    template = get_template("knapsack")
    data = knapsack24_data(42)
    picked = [0, 1, 2]
    domain = template.decode({f"x_{i}": (1 if i in picked else 0) for i in range(24)}, data)
    kpis = template.kpis(domain, data)
    quality = {**SWAPPED, "solver_feasible": False, "baseline_feasible": False, "baseline_objective": None,
               "gap_vs_baseline": None, "gap_vs_baseline_pct": None, "solver_objective": None,
               "solver_gap_vs_exact": None, "solver_gap_vs_exact_pct": None}
    solution = {"domain": domain, "assignments": {f"x_{i}": (1 if i in picked else 0) for i in range(24)},
                "source": "exact_reference", "feasible": True, "violations": []}
    out = explain(problem_text="pack the van", solution=solution, objective_value=1033.0, kpis=kpis,
                  quality=quality, violations=[], template=template if use_template else None, feasible=True)
    text = body(out)
    assert not text.startswith("Note:") and "NOT feasible" not in text
    assert "passed the feasibility audit" in text
    assert "was produced by the exact classical reference (knapsack dynamic programming), not by the solver" in text
    assert "The solver found no feasible answer." in text


def test_the_source_reaches_template_renderers_only_as_a_string():
    template = get_template("knapsack")
    data = knapsack24_data(42)
    assignments = {f"x_{i}": 0 for i in range(24)}
    domain = template.decode(assignments, data)
    kpis = template.kpis(domain, data)
    assert answer_source({SOURCE_FLAG: "exact_reference"}) == "exact_reference"
    assert answer_source({SOURCE_FLAG: 3}) is None and answer_source(None) is None
    no_source = explain(problem_text="x", solution={"domain": domain, "feasible": True}, objective_value=0.0,
                        kpis=kpis, quality=BASELINE_COPIED, violations=[], template=template, feasible=True)
    # without a source the explainer adds nothing beyond the audit flag
    assert no_source.text == template.render_explanation({**domain, AUDIT_FLAG: True}, kpis, BASELINE_COPIED) + \
        "\n\n" + check_outcome_caveat(no_source, solution={"domain": domain}, quality=BASELINE_COPIED)
    copied = explain(problem_text="x", solution={"domain": domain, "feasible": True, "source": "classical_baseline",
                                                 "produced_by": "ratio greedy"},
                     objective_value=0.0, kpis=kpis, quality=BASELINE_COPIED, violations=[], template=template,
                     feasible=True, solver={"backend": "annealer", "device": "cpu"})
    assert "match" not in copied.text
    assert "was produced by the classical ratio greedy baseline, not by the annealer." in copied.text
    assert "The best feasible answer the annealer found was 952, 69 (6.76%) worse" in copied.text


def test_render_generic_uses_the_same_source_aware_sentences():
    solution = {"assignments": {"a": 1}, "source": "classical_baseline", "feasible": True,
                "produced_by": "multi-start local search"}
    prose = render_generic(solution, 1021.0, {}, BASELINE_COPIED, [], True, solver="tabu")
    assert "match" not in prose
    assert prose.count("was produced by the classical multi-start local search baseline, not by the tabu "
                       "search solver.") == 1
    assert "The best feasible answer the tabu search solver found was 952, 69 (6.76%) worse" in prose
