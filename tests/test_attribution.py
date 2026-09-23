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


# ---------------------------------------------------------------------------
# the full pipeline with a solver that returns a known worse feasible answer
# ---------------------------------------------------------------------------

import json  # noqa: E402  (grouped with the section that needs it)

import dimod  # noqa: E402

from app.api.schemas import JobResult  # noqa: E402
from app.llm.explainer import numeral_post_check  # noqa: E402
from app.services import pipeline as pipeline_module  # noqa: E402
from app.solvers import AnnealerBackend  # noqa: E402
from app.solvers import select as select_module  # noqa: E402
from app.store import jobs as jobs_repo  # noqa: E402
from app.store import tenants as tenants_repo  # noqa: E402
from app.store.db import migrate  # noqa: E402
from scripts.reference_goldens import TEXT, TSP_OPTIMA, tsp12_data, tsp12_distances  # noqa: E402
from tests.caveat_check import body_of, check_result_caveat  # noqa: E402


class FixedSampler:
    """For the annealer's ``sampler_factory`` hook: every read returns the same
    known, feasible and poor sample, so the solver's own answer is fixed."""

    def __init__(self, ones: set[str]) -> None:
        self.ones = ones

    def __call__(self) -> "FixedSampler":
        return self

    def sample(self, bqm, num_reads=1, seed=None, **kwargs):
        row = {v: (1 if v in self.ones else 0) for v in bqm.variables}
        return dimod.SampleSet.from_samples_bqm([row] * int(num_reads), bqm)


def _run_with_fixed_sampler(tmp_path, monkeypatch, kind: str, data: dict, ones: set[str]) -> dict:
    monkeypatch.setitem(select_module.SOLVERS, "annealer", AnnealerBackend(sampler_factory=FixedSampler(ones)))
    settings = Settings(_env_file=None, db_path=str(tmp_path / f"{kind}.db"), data_dir=str(tmp_path / "data"),
                        default_time_limit_s=10, log_level="WARNING", gpu_watchdog_enabled=False)
    migrate(settings.db_path)
    tenant = tenants_repo.create_tenant(kind, db_path=settings.db_path)
    request = {"problem_type": kind, "problem_text": TEXT[kind], "data": data,
               "options": {"seed": 42, "solver": "annealer", "llm": "offline"}}
    job = jobs_repo.insert_job(tenant["id"], kind, request, seed=42, db_path=settings.db_path)
    pipeline_module.run_job(job, settings=settings, db_path=settings.db_path)
    row = jobs_repo.get_job(job["id"], db_path=settings.db_path)
    assert row["status"] == "succeeded", (row["status"], row.get("error_json"))
    result = row["result_json"]
    JobResult.model_validate(result)
    return result


def _pct(value: float) -> str:
    return f"{value:.2f}%"


def test_a_baseline_swap_in_is_explained_with_the_solvers_own_answer(tmp_path, monkeypatch):
    """TSP-12 (seed 42): the stub annealer returns the identity tour, the
    nearest-neighbour + 2-opt baseline finds the optimum (Held-Karp agrees)."""
    d = tsp12_distances(42)
    own = sum(d[i][(i + 1) % 12] for i in range(12))  # the identity tour C0 -> C1 -> ... -> C11 -> C0
    best = TSP_OPTIMA[42]
    result = _run_with_fixed_sampler(tmp_path, monkeypatch, "tsp", tsp12_data(42),
                                     {f"x_{i}_{i}" for i in range(12)})
    sol, q = result["solution"], result["quality"]
    assert result["solver"]["backend"] == "annealer" and q["solver_objective"] == own > best
    assert result["objective_value"] == best and sol["source"] == "classical_baseline"
    assert sol["produced_by"] == "nearest-neighbour + 2-opt"
    text = result["explanation"]["text"]
    body = body_of(text)
    # the producing method, the returned objective, the solver's own objective and the gap %
    assert (f"The answer shown, scoring {best}, was produced by the classical nearest-neighbour + 2-opt baseline, "
            "not by the annealer.") in body
    assert (f"The best feasible answer the annealer found was {own}, {own - best} "
            f"({_pct(100.0 * (own - best) / best)}) worse than the baseline's answer.") in body
    assert "match" not in text.lower()
    # the caveat names the producing method, and what ran
    caveat = check_result_caveat(result)
    assert "The answer shown was produced by the classical nearest-neighbour + 2-opt baseline." in caveat
    payload = {k: result[k] for k in ("solution", "objective_value", "kpis", "quality")}
    assert numeral_post_check(body, payload) == []


def test_a_reference_swap_in_is_explained_with_the_solvers_own_answer(tmp_path, monkeypatch):
    """Knapsack-24 (seed 42): the stub annealer returns item0 alone; the
    knapsack dynamic program's optimum replaces it."""
    data = knapsack24_data(42)
    own = data["items"][0]["value"]
    best = KNAPSACK_OPTIMA[42]
    result = _run_with_fixed_sampler(tmp_path, monkeypatch, "knapsack", data, {"x_0"})
    sol, q = result["solution"], result["quality"]
    assert q["solver_objective"] == own and result["objective_value"] == best
    assert sol["source"] == "exact_reference" and sol["produced_by"] == "knapsack dynamic programming"
    text = result["explanation"]["text"]
    body = body_of(text)
    assert (f"The answer shown, scoring {best}, was produced by the exact classical reference (knapsack dynamic "
            "programming), not by the annealer.") in body
    assert (f"The best feasible answer the annealer found was {own:.0f}, {best - own:.0f} "
            f"({_pct(100.0 * (best - own) / best)}) worse than the reference's answer.") in body
    assert "match" not in text.lower()
    caveat = check_result_caveat(result)
    assert "The answer shown was produced by the exact classical reference (knapsack dynamic programming)." in caveat


# ---------------------------------------------------------------------------
# the LLM path: EXPLAINER_V3 and the attribution post-check
# ---------------------------------------------------------------------------

from app.llm.explainer import attribution_post_check, explain  # noqa: E402
from app.llm.prompts import EXPLAINER_PROMPT_VERSION, EXPLAINER_SYSTEM_V3  # noqa: E402
from tests.llm_fakes import text_response  # noqa: E402

TSP_QUALITY = {
    "certificate": "optimal", "baseline_method": "nearest_neighbour_2opt", "baseline_objective": 2819.0,
    "gap_vs_baseline": 0.0, "gap_vs_baseline_pct": 0.0, "optimal_objective": 2819.0, "baseline_feasible": True,
    "solver_feasible": True,
    "reference": {"method": "held_karp", "status": "proven_optimal", "objective": 2819.0, "bound": 2819.0,
                  "time_s": 0.0122, "reason": None},
    "gap_vs_exact": 0.0, "gap_vs_exact_pct": 0.0, "optimality_gap_bound": 0.0, "optimality_gap_bound_pct": 0.0,
    "solver_objective": 3823.0, "solver_gap_vs_exact": 1004.0, "solver_gap_vs_exact_pct": 35.61546647747428,
    "solver_gap_vs_baseline": 1004.0, "solver_gap_vs_baseline_pct": 35.61546647747428,
}
TSP_SOLUTION = {"domain": {"tour": ["C0", "C11"], "total_distance": 2819.0}, "assignments": {},
                "source": "classical_baseline", "produced_by": "nearest-neighbour + 2-opt", "feasible": True,
                "violations": []}
TSP_SOLVER = {"backend": "annealer", "device": "cpu"}


class _Messages:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any):
        self.calls.append(kwargs)
        return text_response(self.text)


class FakeLlm:
    def __init__(self, text: str) -> None:
        self.messages = _Messages(text)


def _explain_tsp(prose: str):
    client = FakeLlm(prose)
    out = explain(problem_text="Minimize the total distance.", solution=TSP_SOLUTION, objective_value=2819.0,
                  kpis={"total_distance": 2819.0, "n_cities": 12}, quality=TSP_QUALITY, violations=[],
                  template=None, feasible=True, use_llm=True, solver=TSP_SOLVER,
                  settings=Settings(_env_file=None, ANTHROPIC_API_KEY="k"), client=client)
    return out, client


FULL_PROSE = ("The route shown, with a total distance of 2819, was produced by the classical nearest-neighbour + "
              "2-opt baseline, not by the annealer. The annealer's own best answer was 3823, which is 1004 "
              "(35.62%) worse. The exact classical reference also scored 2819.")


def test_llm_prose_that_says_who_produced_the_answer_is_kept():
    out, client = _explain_tsp(FULL_PROSE)
    assert out.generated_by == "claude" and not out.warnings
    assert out.text.startswith(FULL_PROSE + "\n\n")
    # what the model was given: the V3 rules and the attribution gathered in one place
    call = client.messages.calls[0]
    assert call["system"][0]["text"] == EXPLAINER_SYSTEM_V3
    sent = json.loads(call["messages"][0]["content"].split("(trailing zeros may be dropped):\n", 1)[1]
                      .rsplit("\n\nWrite the explanation now.", 1)[0])
    assert sent["solver"] == TSP_SOLVER
    assert sent["attribution"] == {
        "source": "classical_baseline", "produced_by": "nearest-neighbour + 2-opt", "solver_backend": "annealer",
        "answer_shown_objective": 2819.0, "solver_objective": 3823.0, "solver_gap_vs_answer_shown": 1004.0,
        "solver_gap_vs_answer_shown_pct": 35.61546647747428, "baseline_objective": 2819.0,
        "reference_method": "held_karp", "reference_objective": 2819.0, "gap_vs_exact": 0.0, "gap_vs_exact_pct": 0.0,
        "solver_gap_vs_exact": 1004.0, "solver_gap_vs_exact_pct": 35.61546647747428,
    }


@pytest.mark.parametrize("prose, problem", [
    ("The route visits all 12 cities for a total distance of 2819; the annealer's own tour was 3823.",
     "it does not say that the classical baseline produced the answer shown"),
    ("The classical nearest-neighbour + 2-opt baseline produced this route, 2819 long.",
     "it does not give the solver's own answer"),
    ("The annealer's tour of 3823 was replaced; the route shown matches the classical baseline at 2819.",
     'it says "match" about an answer copied from a classical method'),
], ids=["no-source", "no-solver-answer", "matches"])
def test_llm_prose_that_hides_the_source_is_rejected_for_the_template_renderer(prose, problem):
    out, _ = _explain_tsp(prose)
    assert out.generated_by == "template"
    assert any(w.startswith("LLM explanation discarded: ") and problem in w for w in out.warnings), out.warnings
    assert prose not in out.text
    # the deterministic renderer that replaced it says who produced the answer
    assert "was produced by the classical nearest-neighbour + 2-opt baseline, not by the annealer" in out.text


def test_the_attribution_post_check_judges_every_source():
    def check(text, source, produced, own=952.0, backend="annealer"):
        return attribution_post_check(text, {"attribution": {"source": source, "produced_by": produced,
                                                             "solver_backend": backend, "solver_objective": own}})
    assert check("The annealer chose items A and B.", "solver", "annealer") == []
    assert check("Tabu search chose items A and B.", "solver", "tabu search", backend="tabu") == []
    assert check("Items A and B are chosen.", "solver", "annealer") == [
        "it does not name the solver that produced the answer shown"]
    assert check("The annealer's sample, repaired, holds.", "repaired_solver", "annealer + classical repair") == []
    assert check("The exact reference (knapsack dynamic programming) found 1033; the annealer found 952.",
                 "exact_reference", "knapsack dynamic programming") == []
    assert check("Knapsack dynamic programming found 1033; the annealer found 952.",
                 "exact_reference", "knapsack dynamic programming") == []
    assert check("The classical baseline produced it; the annealer found no feasible answer.",
                 "classical_baseline", "ratio greedy", own=None) == []
    assert check("The classical baseline produced it.", "classical_baseline", "ratio greedy", own=None) == [
        "it does not say that the solver found no feasible answer"]
    # a payload that does not say where the answer came from is not judged
    assert attribution_post_check("anything", {"solution": {}}) == []


def test_the_explainer_prompt_is_v3_and_carries_the_attribution_rule():
    assert EXPLAINER_PROMPT_VERSION == "EXPLAINER_V3"
    text = EXPLAINER_SYSTEM_V3
    assert "Say who produced the answer, with numbers" in text
    assert "NOT by the solver" in text and "attribution.solver_objective" in text
    assert "say the solver found no feasible answer" in text
    assert 'never use the word "match" about an answer that came from the classical baseline' in text
    assert "attribution.gap_vs_exact" in text and "attribution.solver_gap_vs_exact" in text


# ---------------------------------------------------------------------------
# the retired phrases
# ---------------------------------------------------------------------------


def test_the_retired_attribution_phrases_occur_nowhere_in_app():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "app"
    retired = ("matches the classical baseline", "at least as good")
    scanned = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix not in (".py", ".html", ".md", ".json", ".txt", ".js", ".css"):
            continue
        low = path.read_text(encoding="utf-8").lower()
        scanned += 1
        for phrase in retired:
            assert phrase not in low, (str(path), phrase)
    assert scanned > 50  # the whole package was read, the dashboard included
