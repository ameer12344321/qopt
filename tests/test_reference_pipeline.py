"""The exact reference through the whole pipeline (app/services/pipeline.py).

Jobs run synchronously through ``run_job`` with their own Settings (the
pattern ``tests/test_honesty.py::_fresh_job`` uses), so a test can switch
Held-Karp off or shrink the reference budget.  The result read back is the
stored JSON ``GET /v1/jobs/{id}/result`` serves.

* the ten goldens report their proven optimum (Held-Karp / knapsack DP,
  certificate "optimal"); the tours again with Held-Karp off prove it through
  HiGHS (certificate "optimal_milp");
* knapsack seed 42 returns 1033 as ``exact_reference`` while
  ``solver_objective`` keeps the QUBO path's own, worse, answer;
* a tiny budget skips the reference, a hard model hits the time limit: the
  job still succeeds and nothing claims optimality;
* a reference that raises never fails a job; it is never the compile witness;
* the same seed twice gives identical result JSON apart from wall-clock fields;
* every result is strict JSON (the result endpoint renders ``allow_nan=False``).
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from app.api.schemas import JobResult
from app.config import Settings
from app.services import pipeline as pipeline_module
from app.store import jobs as jobs_repo
from app.store import tenants as tenants_repo
from app.store.db import migrate
from scripts.reference_goldens import (
    KNAPSACK_42_RATIO_GREEDY,
    KNAPSACK_OPTIMA,
    TSP_OPTIMA,
    knapsack24_data,
    tsp12_data,
)

TEXT = {
    "tsp": "Minimize the total distance of a round trip visiting every city once.",
    "knapsack": "Maximize the total value packed without exceeding the capacity.",
    "maxcut": "Maximize the total weight of the edges cut between the two groups.",
}
#: fields that measure the clock, never the answer
WALL_CLOCK = (
    ("job_id",),
    ("solver", "wall_ms"),
    ("usage", "solver_wall_ms"),
    ("solver", "params", "time_limit_s"),  # the budget left when the solver started
    ("solver", "params", "ms_per_read_estimate"),
    ("solver", "params", "timing_ns"),
    ("quality", "baseline_wall_ms"),
    ("quality", "reference", "time_s"),
)


def run(tmp_path, kind: str, data: dict, name: str, *, options=None, **overrides) -> dict:
    settings = Settings(
        _env_file=None, db_path=str(tmp_path / f"{name}.db"), data_dir=str(tmp_path / "data"),
        default_time_limit_s=10, log_level="WARNING", gpu_watchdog_enabled=False, **overrides,
    )
    migrate(settings.db_path)
    tenant = tenants_repo.create_tenant(name, db_path=settings.db_path)
    request = {"problem_type": kind, "problem_text": TEXT[kind], "data": data,
               "options": {"seed": 42, **(options or {})}}
    job = jobs_repo.insert_job(tenant["id"], kind, request, seed=42, db_path=settings.db_path)
    pipeline_module.run_job(job, settings=settings, db_path=settings.db_path)
    row = jobs_repo.get_job(job["id"], db_path=settings.db_path)
    assert row["status"] == "succeeded", (row["status"], row.get("error_json"))
    result = row["result_json"]
    json.dumps(result, allow_nan=False)  # what the result endpoint must be able to render
    JobResult.model_validate(result)  # the typed contract: certificate, source, quality block
    return result


def without_wall_clock(result: dict) -> dict:
    out = copy.deepcopy(result)
    for path in WALL_CLOCK:
        node = out
        for key in path[:-1]:
            node = node.get(key, {})
        node.pop(path[-1], None)
    return out


GOLDENS = [("tsp", s, TSP_OPTIMA[s], "held_karp") for s in sorted(TSP_OPTIMA)] + [
    ("knapsack", s, KNAPSACK_OPTIMA[s], "knapsack_dp") for s in sorted(KNAPSACK_OPTIMA)]


def golden_data(kind: str, seed: int) -> dict:
    return tsp12_data(seed) if kind == "tsp" else knapsack24_data(seed)


@pytest.mark.parametrize("kind, seed, optimum, method", GOLDENS)
def test_every_golden_job_reports_its_proven_optimum(tmp_path, kind, seed, optimum, method):
    result = run(tmp_path, kind, golden_data(kind, seed), f"{kind}{seed}", options={"num_reads": 100})
    q, ref = result["quality"], result["quality"]["reference"]
    assert (ref["method"], ref["status"]) == (method, "proven_optimal")
    assert ref["objective"] == ref["bound"] == float(optimum)
    assert ref["time_s"] < 1.0
    assert q["certificate"] == "optimal" and q["optimal_objective"] == float(optimum)
    assert result["objective_value"] == float(optimum) and result["solution"]["feasible"] is True
    assert q["gap_vs_exact"] == 0.0 and q["optimality_gap_bound"] == 0.0
    own = q["solver_objective"]
    if own is not None:  # the QUBO path's own answer, never better than the optimum
        assert q["solver_gap_vs_exact"] == pytest.approx(abs(own - optimum)) and q["solver_gap_vs_exact"] >= 0


@pytest.mark.parametrize("seed", sorted(TSP_OPTIMA))
def test_tsp_goldens_without_held_karp_are_proven_by_highs(tmp_path, seed):
    result = run(tmp_path, "tsp", tsp12_data(seed), f"mtz{seed}", options={"num_reads": 100},
                 reference_held_karp_max_cities=0)
    q, ref = result["quality"], result["quality"]["reference"]
    assert (ref["method"], ref["status"]) == ("tsp_mtz_milp", "proven_optimal")
    assert ref["objective"] == float(TSP_OPTIMA[seed]) and result["objective_value"] == float(TSP_OPTIMA[seed])
    assert q["certificate"] == "optimal_milp"
    assert q["optimal_objective"] is None  # reserved for exact-arithmetic proofs


def test_knapsack_42_returns_the_optimum_and_shows_the_qubo_path(tmp_path):
    result = run(tmp_path, "knapsack", knapsack24_data(42), "swap")  # default solver options
    q, sol = result["quality"], result["solution"]
    assert result["objective_value"] == 1033.0 and sol["source"] == "exact_reference"
    assert q["baseline_objective"] == float(KNAPSACK_42_RATIO_GREEDY)
    own = q["solver_objective"]
    assert own is not None and q["solver_gap_vs_exact"] == 1033.0 - own > 0
    assert any("the exact classical reference (knapsack_dp) replaced the returned answer" in w
               for w in result["warnings"])
    text = result["explanation"]["text"]
    # who produced it, the QUBO path's own answer and the gap, all with numbers
    assert sol["produced_by"] == "knapsack dynamic programming"
    assert ("The answer shown, scoring 1033, was produced by the exact classical reference (knapsack dynamic "
            "programming), not by the annealer.") in text
    assert (f"The best feasible answer the annealer found was {own:.0f}, {1033 - own:.0f} "
            f"({q['solver_gap_vs_exact_pct']:.2f}%) worse than the reference's answer.") in text
    assert "match" not in text


def test_a_tiny_budget_skips_the_reference_and_claims_nothing(tmp_path):
    for kind, seed in (("knapsack", 42), ("tsp", 42)):
        result = run(tmp_path, kind, golden_data(kind, seed), f"tiny{kind}", options={"num_reads": 100},
                     reference_time_limit_s=0.001)
        q = result["quality"]
        assert q["reference"]["status"] == "skipped" and q["reference"]["objective"] is None
        assert q["certificate"] == "heuristic" and q["optimal_objective"] is None
        assert q["gap_vs_exact"] is None and q["optimality_gap_bound"] is None


def test_a_hard_model_stops_at_the_limit_and_claims_no_optimum(tmp_path):
    rng = np.random.default_rng(7)
    nodes = [f"n{i}" for i in range(100)]
    edges = [{"u": nodes[i], "v": nodes[j], "weight": float(rng.integers(1, 10))}
             for i in range(100) for j in range(i + 1, 100) if rng.random() < 0.5]
    result = run(tmp_path, "maxcut", {"nodes": nodes, "edges": edges}, "hard",
                 options={"num_reads": 50}, reference_time_limit_s=0.3)
    q = result["quality"]
    assert q["reference"]["status"] in ("time_limit", "skipped")
    assert q["certificate"] in ("bounded", "heuristic") and q["optimal_objective"] is None
    if q["certificate"] == "bounded":
        assert q["reference"]["bound"] >= result["objective_value"] and q["optimality_gap_bound"] >= 0
        assert any("rerun can report different figures" in w for w in result["warnings"])


def test_a_reference_that_raises_never_fails_the_job(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(pipeline_module, "run_reference", boom)
    result = run(tmp_path, "knapsack", knapsack24_data(42), "boom", options={"num_reads": 100})
    q = result["quality"]
    assert q["reference"]["status"] == "error" and "RuntimeError" in q["reference"]["reason"]
    assert q["certificate"] == "heuristic" and result["solution"]["source"] != "exact_reference"


def test_the_reference_is_not_the_compile_witness(tmp_path, monkeypatch):
    seen: list = []
    real = pipeline_module.compile_ir

    def spy(ir, **kwargs):
        seen.append(kwargs.get("witness"))
        return real(ir, **kwargs)

    monkeypatch.setattr(pipeline_module, "compile_ir", spy)
    result = run(tmp_path, "knapsack", knapsack24_data(42), "witness", options={"num_reads": 100})
    reference_answer = {k: int(v) for k, v in result["solution"]["assignments"].items()}
    assert result["solution"]["source"] == "exact_reference"
    assert seen and seen[0] is not None and seen[0] != reference_answer  # the ratio-greedy witness, as before


@pytest.mark.parametrize("kind, overrides", [("knapsack", {}), ("tsp", {"reference_held_karp_max_cities": 0})])
def test_the_same_seed_twice_gives_the_same_result(tmp_path, kind, overrides):
    first = run(tmp_path, kind, golden_data(kind, 42), f"{kind}-a", options={"num_reads": 100}, **overrides)
    second = run(tmp_path, kind, golden_data(kind, 42), f"{kind}-b", options={"num_reads": 100}, **overrides)
    assert without_wall_clock(first) == without_wall_clock(second)
    assert first["quality"]["reference"]["status"] == "proven_optimal"
