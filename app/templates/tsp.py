"""TSP template (SPEC sections 2, 4.5, 4.6, 13): shortest closed tour.

Model (n cities => n*n binaries, n >= 3; n*n is bounded by QOPT_MAX_VARS)::

    x_{i}_{p} = 1  iff city i is visited at tour position p   (city-major order)
    one_hot  city_{i}_once      over positions p   -- every city visited exactly once
    one_hot  position_{p}_once  over cities i      -- every position holds exactly one city
    minimize sum_p sum_{i != j} d[i][j] * x_{i}_{p} * x_{j}_{(p+1) mod n}

The wrap-around leg (position n-1 -> position 0) closes the tour.  The matrix
is used exactly as given, so asymmetric matrices are honoured (``d[i][j]`` is
the cost of the leg i -> j); zero-distance legs emit no term.  Each quadratic
pair is emitted once, in canonical (lower declaration index first) order, so
the IR already is the folded polynomial the compiler expects.

``decode`` reports the tour starting from the first listed city (the depot in
most customer data).  The one-hot formulation is rotation-symmetric, so every
rotation of the same cycle is the same solution with the same distance; the
IR-level ``assignments`` keep the raw positions for auditability.

Baseline: nearest-neighbour from every start city, each improved by 2-opt
(segment reversal with full tour re-evaluation, so asymmetric matrices stay
exact), best kept.  Deterministic; ``seed`` is accepted for interface
uniformity only.
"""

from __future__ import annotations

import copy
import time
from math import isqrt
from typing import Any, Optional

from app.config import get_settings
from app.ir.model import (
    IR,
    Constraint,
    DecodeSpec,
    Objective,
    Provenance,
    QuadraticTerm,
    TspData,
    Variable,
)
from app.templates._common import (
    answer_attribution,
    bit,
    coerce_data,
    feasibility_verdict,
    fmt_number,
    is_number,
    quality_sentences,
)
from app.templates.base import ProblemTemplate

BASELINE_METHOD = "nearest_neighbour_2opt"

EXAMPLE_DATA: dict = {
    "cities": ["Kuala Lumpur", "Seremban", "Melaka", "Johor Bahru", "Kuantan"],
    "distance_matrix": [
        [0, 65, 145, 350, 260],
        [65, 0, 85, 290, 245],
        [145, 85, 0, 215, 300],
        [350, 290, 215, 0, 330],
        [260, 245, 300, 330, 0],
    ],
}

DEMO_DATA: dict = {
    "cities": [
        "Kuala Lumpur",
        "Ipoh",
        "George Town",
        "Kuantan",
        "Melaka",
        "Johor Bahru",
    ],
    "distance_matrix": [
        [0, 200, 355, 260, 145, 350],
        [200, 0, 160, 380, 340, 545],
        [355, 160, 0, 520, 495, 700],
        [260, 380, 520, 0, 300, 330],
        [145, 340, 495, 300, 0, 215],
        [350, 545, 700, 330, 215, 0],
    ],
}


def var_name(i: int, p: int) -> str:
    return f"x_{i}_{p}"


def _tour_length(dist: list[list[float]], order: list[int]) -> float:
    n = len(order)
    return sum(dist[order[k]][order[(k + 1) % n]] for k in range(n))


def _nearest_neighbour(dist: list[list[float]], start: int) -> list[int]:
    n = len(dist)
    order = [start]
    remaining = [i for i in range(n) if i != start]
    while remaining:
        last = order[-1]
        nxt = min(remaining, key=lambda j: (dist[last][j], j))
        order.append(nxt)
        remaining.remove(nxt)
    return order


def _two_opt(
    dist: list[list[float]], order: list[int], deadline: float
) -> tuple[list[int], float]:
    n = len(order)
    best = _tour_length(dist, order)
    improved = True
    while improved:
        improved = False
        for a in range(n - 1):
            for b in range(a + 1, n):
                if time.perf_counter() > deadline:
                    return order, best
                cand = order[:a] + order[a : b + 1][::-1] + order[b + 1 :]
                length = _tour_length(dist, cand)
                if length < best - 1e-12:
                    order, best, improved = cand, length, True
    return order, best


class TspTemplate(ProblemTemplate):
    id = "tsp"
    sense = "minimize"
    title = "Shortest delivery route (travelling salesman)"
    description = (
        "Find the shortest closed route that visits every listed location "
        "exactly once and returns to the start, from a distance, time or cost "
        "matrix. The one-hot encoding costs n² binary variables, so the stop "
        "count is bounded by the deployment's QOPT_MAX_VARS."
    )
    industries = ["logistics", "last-mile delivery", "field service", "waste collection"]
    data_model = TspData

    @property
    def limits(self) -> dict[str, Any]:
        # n cities cost n**2 binaries, so the ceiling is the integer square root
        return {"min_cities": 3, "max_cities": isqrt(int(get_settings().max_vars)),
                "binaries": "n² (one per city-position pair)", **super().limits}
    example_text = (
        "Our delivery van starts in Kuala Lumpur and must visit Seremban, Melaka, "
        "Johor Bahru and Kuantan exactly once each before returning to Kuala "
        "Lumpur. Road distances in km: Kuala Lumpur-Seremban 65, Kuala "
        "Lumpur-Melaka 145, Kuala Lumpur-Johor Bahru 350, Kuala Lumpur-Kuantan "
        "260, Seremban-Melaka 85, Seremban-Johor Bahru 290, Seremban-Kuantan 245, "
        "Melaka-Johor Bahru 215, Melaka-Kuantan 300, Johor Bahru-Kuantan 330. "
        "Find the shortest round trip."
    )
    example_formulation = {
        "kind": "tsp",
        "data": copy.deepcopy(EXAMPLE_DATA),
        "assumptions": [
            "distances are symmetric: the same figure applies in both directions",
            "the route is a closed loop that returns to Kuala Lumpur",
        ],
    }

    # ---- offline demo dataset (SPEC section 9) -----------------------------
    def demo_data(self) -> dict:
        return copy.deepcopy(DEMO_DATA)

    # ---- IR ------------------------------------------------------------------
    def build_ir(self, data: Any) -> IR:
        d = coerce_data(TspData, data)
        n = len(d.cities)
        dist = [[float(v) for v in row] for row in d.distance_matrix]
        names = [var_name(i, p) for i in range(n) for p in range(n)]
        variables = [
            Variable(
                name=names[i * n + p],
                meaning=f"visit {d.cities[i]} at tour position {p}",
            )
            for i in range(n)
            for p in range(n)
        ]
        quadratic: list[QuadraticTerm] = []
        for p in range(n):
            q = (p + 1) % n
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    coef = dist[i][j]
                    if coef == 0.0:
                        continue
                    a, b = i * n + p, j * n + q
                    if a > b:
                        a, b = b, a
                    quadratic.append(
                        QuadraticTerm(var_a=names[a], var_b=names[b], coef=coef)
                    )
        constraints = [
            Constraint(
                label=f"city_{i}_once",
                type="one_hot",
                group=[var_name(i, p) for p in range(n)],
            )
            for i in range(n)
        ] + [
            Constraint(
                label=f"position_{p}_once",
                type="one_hot",
                group=[var_name(i, p) for i in range(n)],
            )
            for p in range(n)
        ]
        return IR(
            problem_type="tsp",
            sense="minimize",
            variables=variables,
            objective=Objective(quadratic=quadratic),
            constraints=constraints,
            decode_spec=DecodeSpec(
                shape="permutation",
                labels={
                    "rows": "city",
                    "cols": "position",
                    "cities": list(d.cities),
                    "n_positions": n,
                    "var_name": "x_{city_index}_{position}",
                },
            ),
            assumptions=[
                "the route is a closed loop: the last stop returns to the first",
                "every location is visited exactly once",
                "the distance matrix is used exactly as given (asymmetric entries honoured)",
            ],
            provenance=Provenance(source="template"),
        )

    def size_estimate(self, data: Any) -> int:
        d = coerce_data(TspData, data)
        return len(d.cities) * len(d.cities)

    # ---- decode / KPIs -------------------------------------------------------
    def decode(self, assignments: dict[str, int], data: Any) -> dict:
        d = coerce_data(TspData, data)
        n = len(d.cities)
        dist = [[float(v) for v in row] for row in d.distance_matrix]
        per_position = [
            [i for i in range(n) if bit(assignments, var_name(i, p))] for p in range(n)
        ]
        valid = all(len(c) == 1 for c in per_position) and len(
            {c[0] for c in per_position if c}
        ) == n
        order: list[int] = []
        used: set[int] = set()
        for cities_at_p in per_position:
            for i in cities_at_p:
                if i not in used:
                    order.append(i)
                    used.add(i)
                    break
        for i in range(n):  # deterministic completion of a broken sample
            if i not in used:
                order.append(i)
                used.add(i)
        k = order.index(0)
        order = order[k:] + order[:k]
        legs = [
            {"from": d.cities[a], "to": d.cities[b], "distance": dist[a][b]}
            for a, b in zip(order, order[1:] + order[:1])
        ]
        total = sum(leg["distance"] for leg in legs)
        return {
            "tour": [d.cities[i] for i in order],
            "tour_indices": order,
            "legs": legs,
            "total_distance": total,
            "closed_tour": True,
            "start_city": d.cities[order[0]],
            "valid_permutation": valid,
        }

    def kpis(self, domain_solution: dict, data: Any) -> dict:
        d = coerce_data(TspData, data)
        dist = [[float(v) for v in row] for row in d.distance_matrix]
        order = list(domain_solution["tour_indices"])
        n = len(order)
        leg_lengths = [dist[order[k]][order[(k + 1) % n]] for k in range(n)]
        total = sum(leg_lengths)
        return {
            "total_distance": round(total, 6),
            "n_cities": len(d.cities),
            "longest_leg": round(max(leg_lengths), 6),
            "shortest_leg": round(min(leg_lengths), 6),
            "average_leg": round(total / n, 6),
            "valid_tour": bool(domain_solution.get("valid_permutation", True)),
        }

    # ---- classical baseline --------------------------------------------------
    def baseline(
        self, data: Any, budget_s: float, seed: Optional[int]
    ) -> tuple[dict, str]:
        d = coerce_data(TspData, data)
        n = len(d.cities)
        dist = [[float(v) for v in row] for row in d.distance_matrix]
        deadline = time.perf_counter() + max(float(budget_s), 0.0)
        best_order: Optional[list[int]] = None
        best_len = float("inf")
        for start in range(n):
            order = _nearest_neighbour(dist, start)
            order, length = _two_opt(dist, order, deadline)
            if length < best_len - 1e-12:
                best_order, best_len = order, length
            if time.perf_counter() > deadline:
                break
        assert best_order is not None
        assignments = {var_name(i, p): 0 for i in range(n) for p in range(n)}
        for p, i in enumerate(best_order):
            assignments[var_name(i, p)] = 1
        return assignments, BASELINE_METHOD

    # ---- explanation ---------------------------------------------------------
    def render_explanation(
        self, domain_solution: dict, kpis: dict, quality: dict
    ) -> str:
        parts: list[str] = []
        tour = list(domain_solution.get("tour", []))
        if tour:
            parts.append("Recommended route: " + " -> ".join(tour + [tour[0]]) + ".")
        total = kpis.get("total_distance")
        n_cities = kpis.get("n_cities")
        if is_number(total) and is_number(n_cities):
            parts.append(
                f"The closed tour visits {fmt_number(n_cities)} locations with a "
                f"total distance of {fmt_number(total)} in the units of the "
                "distance matrix."
            )
        longest = kpis.get("longest_leg")
        average = kpis.get("average_leg")
        if is_number(longest) and is_number(average):
            parts.append(
                f"The longest single leg is {fmt_number(longest)} and the "
                f"average leg is {fmt_number(average)}."
            )
        if kpis.get("valid_tour") is False:
            parts.append(
                "Warning: the raw assignment did not form a valid permutation, "
                "so the route shown is a deterministic completion; see the "
                "feasibility audit."
            )
        parts.extend(
            quality_sentences(
                quality,
                feasible=feasibility_verdict(domain_solution, quality),
                **answer_attribution(domain_solution),
            )
        )
        return " ".join(parts)
