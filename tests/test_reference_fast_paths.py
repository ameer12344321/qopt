"""Exact fast paths of the classical reference (app/postprocess/exact_dp.py).

Every claim is checked against an oracle written here, independent of QOPT:
subset enumeration for the knapsack and permutation enumeration for the tour,
both in ``Fraction`` straight from the dataset.  The IR-space enumeration the
product already trusts (``enumerate_ir_space``) is a second witness on the
sizes it can reach, and the ten goldens are pinned at function level.
"""

from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest

from app.config import Settings
from app.ir.model import QuadraticTerm
from app.llm.formulator import formulate_from_template
from app.postprocess.baseline import enumerate_ir_space
from app.postprocess.exact_dp import (
    NotApplicable,
    held_karp,
    knapsack_dp,
    tour_assignment,
    tsp_distances,
)
from scripts.reference_goldens import (
    KNAPSACK_OPTIMA,
    TSP_OPTIMA,
    knapsack24_data,
    tsp12_data,
)

SNAP = int(Settings(_env_file=None).snap_max_denom)
CELLS = 20_000_000


def q(x: float) -> Fraction:
    """The decimal a dataset number was written as (shortest repr)."""
    return Fraction(repr(float(x)))


# ---------------------------------------------------------------------------
# oracles (independent of QOPT)
# ---------------------------------------------------------------------------


def knapsack_oracle(data: dict) -> Fraction:
    items, cap = data["items"], q(data["capacity"])
    best = Fraction(0)
    for pick in itertools.product((0, 1), repeat=len(items)):
        weight = sum((q(it["weight"]) for it, b in zip(items, pick) if b), Fraction(0))
        if weight <= cap:
            best = max(best, sum((q(it["value"]) for it, b in zip(items, pick) if b), Fraction(0)))
    return best


def tour_length(dist: list[list[float]], tour: list[int]) -> Fraction:
    n = len(tour)
    return sum((q(dist[tour[p]][tour[(p + 1) % n]]) for p in range(n)), Fraction(0))


def tsp_oracle(dist: list[list[float]]) -> Fraction:
    n = len(dist)
    return min(tour_length(dist, [0, *rest]) for rest in itertools.permutations(range(1, n)))


def decode_tour(assignments: dict[str, int], n: int) -> list[int]:
    tour = []
    for p in range(n):
        at = [i for i in range(n) if assignments[f"x_{i}_{p}"] == 1]
        assert len(at) == 1, f"position {p} holds {at}"
        tour.append(at[0])
    assert sorted(tour) == list(range(n))
    return tour


# ---------------------------------------------------------------------------
# instance generators (seeded)
# ---------------------------------------------------------------------------


def random_knapsack(rng: np.random.Generator, n: int) -> dict:
    decimals = int(rng.integers(0, 3))
    items = []
    for i in range(n):
        w = round(float(rng.uniform(0.5, 20.0)), decimals) or 1.0
        v = 0.0 if rng.random() < 0.15 else round(float(rng.uniform(0.0, 50.0)), decimals)
        items.append({"name": f"i{i}", "weight": w, "value": v})
    total = sum(it["weight"] for it in items)
    capacity = round(float(rng.uniform(0.05, 0.9)) * total, decimals) or 0.5
    return {"items": items, "capacity": capacity}


def random_tsp(rng: np.random.Generator, n: int) -> dict:
    symmetric = rng.random() < 0.5
    decimals = int(rng.integers(0, 2))
    d = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j or (symmetric and j < i):
                continue
            val = 0.0 if rng.random() < 0.08 else round(float(rng.uniform(1.0, 100.0)), decimals)
            d[i][j] = val
            if symmetric:
                d[j][i] = val
    return {"cities": [f"c{i}" for i in range(n)], "distance_matrix": d}


# ---------------------------------------------------------------------------
# knapsack DP
# ---------------------------------------------------------------------------


def test_knapsack_dp_matches_subset_enumeration_and_the_ir_enumeration():
    rng = np.random.default_rng(42)
    for case in range(60):
        data = random_knapsack(rng, int(rng.integers(1, 13)))
        ir = formulate_from_template("knapsack", data).ir
        sol = knapsack_dp(ir, SNAP, max_cells=CELLS)
        truth = knapsack_oracle(data)
        # the IR is minimize-normalized: the value is minus the objective
        assert -sol.objective == truth, (case, data)
        chosen = [it for it in data["items"] if sol.assignments[f"x_{data['items'].index(it)}"] == 1]
        assert sum((q(it["weight"]) for it in chosen), Fraction(0)) <= q(data["capacity"])
        assert sum((q(it["value"]) for it in chosen), Fraction(0)) == truth
        assert enumerate_ir_space(ir, SNAP)["objective"] == sol.objective, case


@pytest.mark.parametrize("seed", sorted(KNAPSACK_OPTIMA))
def test_knapsack_goldens(seed):
    ir = formulate_from_template("knapsack", knapsack24_data(seed)).ir
    sol = knapsack_dp(ir, SNAP, max_cells=CELLS)
    assert -sol.objective == KNAPSACK_OPTIMA[seed]
    assert sum(sol.assignments.values()) > 0


def test_knapsack_dp_refuses_what_it_cannot_do_exactly():
    data = knapsack24_data(42)
    ir = formulate_from_template("knapsack", data).ir
    with pytest.raises(NotApplicable, match="cells"):
        knapsack_dp(ir, SNAP, max_cells=24 * 101 - 1)
    knapsack_dp(ir, SNAP, max_cells=24 * 101)  # exactly at the cap is allowed

    huge = {**data, "items": [{**it, "value": 5e17} for it in data["items"]]}
    with pytest.raises(NotApplicable, match="overflow"):
        knapsack_dp(formulate_from_template("knapsack", huge).ir, SNAP, max_cells=CELLS)

    bonus = ir.model_copy(update={"objective": ir.objective.model_copy(update={
        "quadratic": [QuadraticTerm(var_a="x_0", var_b="x_1", coef=-5.0)]})})
    with pytest.raises(NotApplicable, match="quadratic"):
        knapsack_dp(bonus, SNAP, max_cells=CELLS)


# ---------------------------------------------------------------------------
# Held-Karp
# ---------------------------------------------------------------------------


def test_held_karp_matches_permutation_enumeration():
    rng = np.random.default_rng(42)
    for case in range(40):
        n = int(rng.integers(3, 8))
        data = random_tsp(rng, n)
        ir = formulate_from_template("tsp", data).ir
        sol = held_karp(ir, SNAP, max_cities=12)
        truth = tsp_oracle(data["distance_matrix"])
        assert sol.objective == truth, (case, n)
        tour = decode_tour(sol.assignments, n)
        assert tour[0] == 0 and tour_length(data["distance_matrix"], tour) == truth


def test_held_karp_matches_the_ir_enumeration_on_four_cities():
    rng = np.random.default_rng(7)
    for _ in range(5):
        ir = formulate_from_template("tsp", random_tsp(rng, 4)).ir
        assert held_karp(ir, SNAP, max_cities=12).objective == enumerate_ir_space(ir, SNAP)["objective"]


@pytest.mark.parametrize("seed", sorted(TSP_OPTIMA))
def test_tsp_goldens(seed):
    ir = formulate_from_template("tsp", tsp12_data(seed)).ir
    sol = held_karp(ir, SNAP, max_cities=12)
    assert sol.objective == TSP_OPTIMA[seed]
    assert tour_length(tsp12_data(seed)["distance_matrix"], decode_tour(sol.assignments, 12)) == TSP_OPTIMA[seed]


def test_held_karp_and_the_distance_reader_refuse_other_models():
    ir = formulate_from_template("tsp", tsp12_data(42)).ir
    with pytest.raises(NotApplicable, match="Held-Karp limit"):
        held_karp(ir, SNAP, max_cities=11)
    knap = formulate_from_template("knapsack", knapsack24_data(42)).ir
    with pytest.raises(NotApplicable, match="not a tsp"):
        tsp_distances(knap, SNAP)


def test_distances_keep_their_direction():
    d = [[0, 1, 50], [50, 0, 1], [1, 50, 0]]  # the cheap way round is 0->1->2->0
    ir = formulate_from_template("tsp", {"cities": ["a", "b", "c"], "distance_matrix": d}).ir
    dist, constant = tsp_distances(ir, SNAP)
    assert dist == [[Fraction(x) for x in row] for row in d] and constant == 0
    sol = held_karp(ir, SNAP, max_cities=12)
    assert sol.objective == 3 and decode_tour(sol.assignments, 3) == [0, 1, 2]
    assert tour_assignment(3, [0, 1, 2]) == sol.assignments
