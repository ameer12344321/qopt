"""Exact fast paths for the classical reference (SPEC section 3 stage 5).

Two textbook exact methods.  ``reference.py`` calls them only on a model that
IS the template's own IR, and each reads that IR's exact rationals -- the
snapped coefficients the feasibility audit uses -- never the compiled QUBO
and never the raw dataset:

* ``knapsack_dp`` -- the 0/1 knapsack dynamic program over integer-scaled
  weights, numpy-vectorised, in int64 only when the value total provably fits;
* ``held_karp`` -- the Held-Karp subset dynamic program for the tsp template's
  city-by-position tour, in exact Python integers.

Both return a full IR assignment (0/1 per binary) with the optimum they claim,
minimize-normalized.  Nothing here is reported as it stands: ``reference.py``
re-checks the assignment against every original constraint and recomputes its
objective exactly first.  A precondition that does not hold raises
``NotApplicable`` with the reason, and the caller falls back to the MILP
converter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

import numpy as np

from app.compiler import exact_constraint_forms
from app.ir.model import IR
from app.postprocess.decode import ObjectiveIndex

ZERO = Fraction(0)
#: int64 headroom for the DP's running value totals
INT64_SAFE = 2**62

KNAPSACK_DP_METHOD = "knapsack_dp"
HELD_KARP_METHOD = "held_karp"


class NotApplicable(Exception):
    """The fast path's precondition does not hold; ``str(exc)`` says which."""


@dataclass(frozen=True)
class ExactSolution:
    """What an exact fast path claims: a full IR assignment and its optimum
    (minimize-normalized, exact).  ``detail`` describes the instance in sizes
    only -- never timings -- so it is safe to repeat in a reproducible reason."""

    assignments: dict[str, int]
    objective: Fraction
    detail: str


def lcm_denominator(values: Iterable[Fraction]) -> int:
    """The smallest integer that scales every value to an integer."""
    d = 1
    for v in values:
        d = math.lcm(d, Fraction(v).denominator)
    return d


# ---------------------------------------------------------------------------
# 0/1 knapsack
# ---------------------------------------------------------------------------


def knapsack_dp(ir: IR, snap_max_denom: int, *, max_cells: int) -> ExactSolution:
    """Exact 0/1 knapsack on the IR: the most valuable choice of items under
    ONE ``<=`` capacity row.  The model is minimize-normalized, so an item's
    value is minus its linear objective coefficient.

    Weights and the capacity are scaled by the lcm of their denominators, so
    every table index is exact; ``items x (scaled capacity + 1)`` must stay
    within ``max_cells``.  Values are scaled the same way and added in int64
    only when their total provably fits."""
    if ir.integer_variables:
        raise NotApplicable("the model has bounded integer variables")
    index = ObjectiveIndex(ir, snap_max_denom)
    if index.square or any(c for nbrs in index.adj.values() for c in nbrs.values()):
        raise NotApplicable("the objective has quadratic terms")
    forms = exact_constraint_forms(ir, snap_max_denom)
    if len(forms) != 1 or forms[0].relation != "<=":
        raise NotApplicable("the model is not a single capacity row")
    names = list(index.binary_names)
    weight = dict.fromkeys(names, ZERO)
    for name, coef in forms[0].terms:  # already folded: one term per variable
        weight[name] = coef
    capacity = forms[0].rhs
    if capacity < 0 or any(w < 0 for w in weight.values()):
        raise NotApplicable("a weight or the capacity is negative")

    w_scale = lcm_denominator(list(weight.values()) + [capacity])
    cap = int(capacity * w_scale)
    w_int = [int(weight[n] * w_scale) for n in names]
    cells = len(names) * (cap + 1)
    if cells > max_cells:
        raise NotApplicable(
            f"the table would need {cells} cells, above the {max_cells}-cell limit"
        )
    value = {n: -index.linear.get(n, ZERO) for n in names}
    v_scale = lcm_denominator(value.values())
    v_int = [int(value[n] * v_scale) for n in names]
    if sum(v for v in v_int if v > 0) >= INT64_SAFE:
        raise NotApplicable("the scaled item values could overflow int64")

    # best[c] = the most value that fits in capacity c; take[i, c] records
    # whether item i is in that best choice for items 0..i
    best = np.zeros(cap + 1, dtype=np.int64)
    take = np.zeros((len(names), cap + 1), dtype=bool)
    for i, (w, v) in enumerate(zip(w_int, v_int)):
        if v <= 0 or w > cap:
            continue  # never adds value / never fits
        cand = best[: cap + 1 - w] + v
        better = cand > best[w:]
        take[i, w:] = better
        best[w:] = np.where(better, cand, best[w:])
    chosen: set[int] = set()
    c = cap
    for i in range(len(names) - 1, -1, -1):
        if take[i, c]:
            chosen.add(i)
            c -= w_int[i]
    return ExactSolution(
        assignments={n: (1 if i in chosen else 0) for i, n in enumerate(names)},
        objective=index.constant - Fraction(int(best[cap]), v_scale),
        detail=f"{len(names)} items, capacity {cap} after integer scaling",
    )


# ---------------------------------------------------------------------------
# TSP (Held-Karp)
# ---------------------------------------------------------------------------


def tsp_distances(ir: IR, snap_max_denom: int) -> tuple[list[list[Fraction]], Fraction]:
    """The tsp template's distance matrix read back from its IR, plus the
    objective constant.  The coefficient on ``(x_i_0, x_j_1)`` is the leg
    from city i (position 0) to city j (position 1): ``dist[i][j]``, direction
    kept.  Only the model's own objective is read."""
    labels = ir.decode_spec.labels or {}
    cities = labels.get("cities")
    if ir.problem_type != "tsp" or not isinstance(cities, list) or len(cities) < 3:
        raise NotApplicable("the model is not a tsp tour")
    n = len(cities)
    if ir.integer_variables:
        raise NotApplicable("the model has bounded integer variables")
    index = ObjectiveIndex(ir, snap_max_denom)
    grid = {f"x_{i}_{p}" for i in range(n) for p in range(n)}
    if set(index.binary_names) != grid:
        raise NotApplicable("the variables are not the tsp city-by-position grid")
    if any(index.linear.values()) or index.square:
        raise NotApplicable("the tour objective has linear or square terms")
    dist = [[ZERO] * n for _ in range(n)]
    for i in range(n):
        row = index.adj.get(f"x_{i}_0", {})
        for j in range(n):
            if i != j:
                dist[i][j] = row.get(f"x_{j}_1", ZERO)
    return dist, index.constant


def tour_assignment(n: int, tour: list[int]) -> dict[str, int]:
    """``x_{city}_{position}`` values for a tour given as the city at each
    position."""
    out = {f"x_{i}_{p}": 0 for i in range(n) for p in range(n)}
    for p, city in enumerate(tour):
        out[f"x_{city}_{p}"] = 1
    return out


def held_karp(ir: IR, snap_max_denom: int, *, max_cities: int) -> ExactSolution:
    """Exact shortest closed tour by the Held-Karp subset DP, O(n² 2ⁿ), on the
    integer-scaled distances.  The tour starts at city 0 at position 0; every
    rotation of a tour has the same length, so this loses no optimum."""
    dist, constant = tsp_distances(ir, snap_max_denom)
    n = len(dist)
    if n > max_cities:
        raise NotApplicable(f"{n} cities is above the Held-Karp limit of {max_cities}")
    scale = lcm_denominator(x for row in dist for x in row)
    d = [[int(x * scale) for x in row] for row in dist]
    m = n - 1  # cities 1..n-1, city k at bit k-1
    full = (1 << m) - 1
    # cost[S][k]: the shortest path from city 0 through the set S, ending at
    # city k+1; prev[S][k] the city before it (-1: straight from city 0)
    cost: list[list[int | None]] = [[None] * m for _ in range(1 << m)]
    prev = [[-1] * m for _ in range(1 << m)]
    for k in range(m):
        cost[1 << k][k] = d[0][k + 1]
    for s in range(1, 1 << m):
        row = cost[s]
        for k in range(m):
            here = row[k]
            if here is None:
                continue
            leg = d[k + 1]
            for t in range(m):
                bit = 1 << t
                if s & bit:
                    continue
                c = here + leg[t + 1]
                cur = cost[s | bit][t]
                if cur is None or c < cur:
                    cost[s | bit][t] = c
                    prev[s | bit][t] = k
    best, last = None, -1
    for k in range(m):
        c = cost[full][k] + d[k + 1][0]
        if best is None or c < best:
            best, last = c, k
    order: list[int] = []
    s, k = full, last
    while k != -1:
        order.append(k + 1)
        s, k = s ^ (1 << k), prev[s][k]
    tour = [0] + order[::-1]
    return ExactSolution(
        assignments=tour_assignment(n, tour),
        objective=constant + Fraction(int(best), scale),
        detail=f"{n} cities",
    )


__all__ = [
    "HELD_KARP_METHOD",
    "KNAPSACK_DP_METHOD",
    "ExactSolution",
    "NotApplicable",
    "held_karp",
    "knapsack_dp",
    "lcm_denominator",
    "tour_assignment",
    "tsp_distances",
]
