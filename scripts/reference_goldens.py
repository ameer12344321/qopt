"""Golden instances for the exact classical reference (SPEC section 3 stage 5).

Ten instances whose optima were verified two independent ways before any QOPT
code saw them (Held-Karp = HiGHS MTZ for the tours, dynamic programming =
HiGHS for the knapsacks):

* TSP-12, seeds 42..46: ``rng = numpy.random.default_rng(seed)``,
  ``xy = rng.integers(0, 1001, size=(12, 2))``,
  ``d[i][j] = int(round(float(numpy.hypot(*(xy[i] - xy[j])))))``
  -> 2819, 3316, 3739, 1928, 3283.
* Knapsack-24, seeds 42..46: ``w = rng.integers(1, 16, 24)`` then
  ``v = rng.integers(10, 100, 24)`` (weights drawn first), capacity 100
  -> 1033, 1100, 1237, 812, 921.

    python scripts/reference_goldens.py                  # the ten jobs, seed 42, default options
    python scripts/reference_goldens.py --no-held-karp   # the tours again, proven by HiGHS instead
    python scripts/reference_goldens.py --fast-paths     # the exact methods alone, no jobs

runs each instance as a full job through the pipeline (in process, offline, a
throwaway database) and prints one row per job: the exact reference objective,
its method and time, the returned answer and where it came from, the QUBO
path's own answer and how far that is from the reference.  The tests import
the generators from here, so the instances cannot drift.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy

TSP_SEEDS = (42, 43, 44, 45, 46)
KNAPSACK_SEEDS = (42, 43, 44, 45, 46)
TSP_OPTIMA = {42: 2819, 43: 3316, 44: 3739, 45: 1928, 46: 3283}
KNAPSACK_OPTIMA = {42: 1033, 43: 1100, 44: 1237, 45: 812, 46: 921}
KNAPSACK_CAPACITY = 100
#: ratio-greedy on knapsack seed 42 (the classical baseline the reference beats)
KNAPSACK_42_RATIO_GREEDY = 1021


def tsp12_distances(seed: int) -> list[list[int]]:
    rng = numpy.random.default_rng(seed)
    xy = rng.integers(0, 1001, size=(12, 2))
    return [
        [int(round(float(numpy.hypot(*(xy[i] - xy[j]))))) for j in range(12)]
        for i in range(12)
    ]


def knapsack24_items(seed: int) -> tuple[list[int], list[int]]:
    """(weights, values) -- weights drawn first."""
    rng = numpy.random.default_rng(seed)
    w = rng.integers(1, 16, 24)
    v = rng.integers(10, 100, 24)
    return [int(x) for x in w], [int(x) for x in v]


def tsp12_data(seed: int) -> dict[str, Any]:
    """The instance as the tsp template's ``data`` object."""
    d = tsp12_distances(seed)
    return {
        "cities": [f"C{i}" for i in range(len(d))],
        "distance_matrix": [[float(x) for x in row] for row in d],
    }


def knapsack24_data(seed: int) -> dict[str, Any]:
    """The instance as the knapsack template's ``data`` object."""
    w, v = knapsack24_items(seed)
    return {
        "items": [
            {"name": f"item{i}", "weight": float(w[i]), "value": float(v[i])}
            for i in range(len(w))
        ],
        "capacity": float(KNAPSACK_CAPACITY),
    }


def _fast_path_table() -> list[tuple[str, int, str, float]]:
    """Each golden through its exact fast path on the template's own IR."""
    from app.config import get_settings
    from app.llm.formulator import formulate_from_template
    from app.postprocess.exact_dp import held_karp, knapsack_dp

    s = get_settings()
    snap = int(s.snap_max_denom)
    rows: list[tuple[str, int, str, float]] = []
    for seed in TSP_SEEDS:
        ir = formulate_from_template("tsp", tsp12_data(seed)).ir
        t0 = time.perf_counter()
        sol = held_karp(ir, snap, max_cities=12)
        rows.append((f"tsp12 seed {seed}", int(sol.objective), "held_karp", time.perf_counter() - t0))
    for seed in KNAPSACK_SEEDS:
        ir = formulate_from_template("knapsack", knapsack24_data(seed)).ir
        t0 = time.perf_counter()
        sol = knapsack_dp(ir, snap, max_cells=int(s.reference_dp_max_cells))
        # the IR is minimize-normalized: the reported value is re-negated
        rows.append((f"knapsack24 seed {seed}", int(-sol.objective), "knapsack_dp", time.perf_counter() - t0))
    return rows


TEXT = {
    "tsp": "Minimize the total distance of a round trip visiting every city once.",
    "knapsack": "Maximize the total value packed without exceeding the capacity.",
}


def run_jobs(*, held_karp: bool = True) -> list[dict[str, Any]]:
    """Every golden as a full job, seed 42 and default options, exactly as
    POST /v1/jobs would run it (synchronously, offline, throwaway database)."""
    from app.config import Settings
    from app.services import pipeline
    from app.store import jobs as jobs_repo
    from app.store import tenants as tenants_repo
    from app.store.db import migrate

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        overrides = {} if held_karp else {"reference_held_karp_max_cities": 0}
        settings = Settings(_env_file=None, db_path=str(Path(tmp) / "goldens.db"), data_dir=str(Path(tmp) / "data"),
                            log_level="WARNING", gpu_watchdog_enabled=False, **overrides)
        migrate(settings.db_path)
        tenant = tenants_repo.create_tenant("goldens", db_path=settings.db_path)
        jobs = [("tsp12", "tsp", s, tsp12_data(s), TSP_OPTIMA[s]) for s in TSP_SEEDS]
        if held_karp:
            jobs += [("knapsack24", "knapsack", s, knapsack24_data(s), KNAPSACK_OPTIMA[s]) for s in KNAPSACK_SEEDS]
        for name, kind, seed, data, optimum in jobs:
            request = {"problem_type": kind, "problem_text": TEXT[kind], "data": data, "options": {"seed": 42}}
            job = jobs_repo.insert_job(tenant["id"], kind, request, seed=42, db_path=settings.db_path)
            pipeline.run_job(job, settings=settings, db_path=settings.db_path)
            row = jobs_repo.get_job(job["id"], db_path=settings.db_path)
            result = row["result_json"] or {}
            q = result.get("quality") or {}
            ref = q.get("reference") or {}
            rows.append({
                "instance": f"{name} seed {seed}", "expected": optimum, "status": row["status"],
                "reference": ref.get("objective"), "method": ref.get("method"), "ref_status": ref.get("status"),
                "time_s": ref.get("time_s"), "returned": result.get("objective_value"),
                "source": (result.get("solution") or {}).get("source"), "certificate": q.get("certificate"),
                "qubo": q.get("solver_objective"), "qubo_gap_pct": q.get("solver_gap_vs_exact_pct"),
            })
    return rows


def _num(v: Any, fmt: str = "{:g}") -> str:
    return "-" if v is None else fmt.format(v)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--no-held-karp", action="store_true", help="prove the tours with HiGHS (MTZ) instead")
    parser.add_argument("--fast-paths", action="store_true", help="time the exact methods alone, no jobs")
    args = parser.parse_args(argv)
    if args.fast_paths:
        for name, value, method, secs in _fast_path_table():
            print(f"{name:<22} {value:>6}  {method:<12} {secs * 1000:8.1f} ms")
        return 0
    rows = run_jobs(held_karp=not args.no_held_karp)
    head = ("instance", "reference", "method", "ref time", "returned", "source", "certificate", "QUBO path", "QUBO gap %")
    print("  ".join(f"{h:<17}" if i < 1 else f"{h:>12}" for i, h in enumerate(head)))
    bad = 0
    for r in rows:
        ok = r["status"] == "succeeded" and r["reference"] == r["expected"] and r["ref_status"] == "proven_optimal"
        bad += not ok
        cells = (r["instance"], _num(r["reference"]), str(r["method"]), _num(r["time_s"] and r["time_s"] * 1000, "{:.1f} ms"),
                 _num(r["returned"]), str(r["source"]), str(r["certificate"]), _num(r["qubo"]),
                 _num(r["qubo_gap_pct"], "{:.2f}"))
        print("  ".join(f"{c:<17}" if i < 1 else f"{c:>12}" for i, c in enumerate(cells)) + ("" if ok else "   <- MISMATCH"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
