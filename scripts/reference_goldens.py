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

    python scripts/reference_goldens.py

prints each instance's exact reference optimum as the fast path computes it.
The tests import the generators from here, so the instances cannot drift.
"""

from __future__ import annotations

import sys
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


def main() -> int:
    for name, value, method, secs in _fast_path_table():
        print(f"{name:<22} {value:>6}  {method:<12} {secs * 1000:8.1f} ms")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
