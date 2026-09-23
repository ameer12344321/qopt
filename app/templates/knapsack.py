"""0/1 knapsack template (SPEC sections 2, 4.5, 4.6): what to load.

Model (n items => n binaries + capacity slack bits, n >= 1)::

    x_{i} = 1  iff item i is loaded
    maximize  sum_i value_i * x_{i}                 (sense stated as "maximize";
                                                     validate_ir negates it)
    linear_le "capacity":  sum_i weight_i * x_{i} <= capacity

Zero-value items emit no objective term (they are still variables and still
weigh on the capacity constraint).

Baseline: value/weight ratio greedy — items are taken in descending
value-per-unit-weight order whenever they still fit (exact ``Fraction``
arithmetic on the running weight so the result also passes an exact
feasibility audit).  Deterministic; ``seed`` accepted for uniformity only.
"""

from __future__ import annotations

import copy
from fractions import Fraction
from typing import Any, Optional

from app.config import get_settings

from app.ir.model import (
    IR,
    Constraint,
    DecodeSpec,
    KnapsackData,
    LinearTerm,
    Objective,
    Provenance,
    Variable,
)
from app.templates._common import (
    answer_attribution,
    bit,
    coerce_data,
    feasibility_verdict,
    fmt_number,
    is_number,
    join_names,
    quality_sentences,
)
from app.templates.base import ProblemTemplate

BASELINE_METHOD = "ratio_greedy"

EXAMPLE_DATA: dict = {
    "items": [
        {"name": "Electronic components", "weight": 25, "value": 650},
        {"name": "Frozen durian", "weight": 35, "value": 550},
        {"name": "Palm oil samples", "weight": 30, "value": 400},
        {"name": "Textiles", "weight": 40, "value": 300},
        {"name": "Rubber gloves", "weight": 20, "value": 250},
        {"name": "Herbal supplements", "weight": 15, "value": 200},
    ],
    "capacity": 100,
}

DEMO_DATA: dict = {
    "items": [
        {"name": "Electronic components", "weight": 25, "value": 650},
        {"name": "Frozen durian", "weight": 35, "value": 550},
        {"name": "Palm oil samples", "weight": 30, "value": 400},
        {"name": "Batik textiles", "weight": 40, "value": 300},
        {"name": "Rubber gloves", "weight": 20, "value": 250},
        {"name": "Herbal supplements", "weight": 15, "value": 200},
        {"name": "Edible bird nest", "weight": 10, "value": 480},
        {"name": "Pewter giftware", "weight": 22, "value": 310},
    ],
    "capacity": 100,
}


def var_name(i: int) -> str:
    return f"x_{i}"


class KnapsackTemplate(ProblemTemplate):
    id = "knapsack"
    sense = "maximize"
    title = "Load selection (0/1 knapsack)"
    description = (
        "Choose which items, shipments or projects to take so that total value "
        "is maximised without exceeding a single capacity limit (weight, "
        "volume, budget). One binary variable per item plus the capacity "
        "constraint's slack bits, bounded by the deployment's QOPT_MAX_VARS."
    )
    industries = ["logistics", "procurement", "manufacturing", "capital budgeting"]
    data_model = KnapsackData

    @property
    def limits(self) -> dict[str, Any]:
        # one binary per item; the capacity linear_le adds a handful of slack
        # bits on top, so the item count is slightly under the variable cap and
        # the true count is what compile_ir gates on
        return {"min_items": 1, "max_items": int(get_settings().max_vars),
                "binaries": "one per item, plus capacity slack bits", **super().limits}
    example_text = (
        "A courier van leaving Port Klang has 100 kg of spare capacity. Candidate "
        "shipments (weight, value): electronic components 25 kg worth RM 650, "
        "frozen durian 35 kg worth RM 550, palm oil samples 30 kg worth RM 400, "
        "textiles 40 kg worth RM 300, rubber gloves 20 kg worth RM 250, herbal "
        "supplements 15 kg worth RM 200. Which shipments should be loaded to "
        "maximise the total value carried?"
    )
    example_formulation = {
        "kind": "knapsack",
        "data": copy.deepcopy(EXAMPLE_DATA),
        "assumptions": [
            "each shipment is either loaded whole or left behind",
            "weight is the only capacity that matters",
        ],
    }

    def demo_data(self) -> dict:
        return copy.deepcopy(DEMO_DATA)

    # ---- IR ------------------------------------------------------------------
    def build_ir(self, data: Any) -> IR:
        d = coerce_data(KnapsackData, data)
        variables = [
            Variable(
                name=var_name(i),
                meaning=(
                    f"load item {it.name} (weight {it.weight:g}, value {it.value:g})"
                ),
            )
            for i, it in enumerate(d.items)
        ]
        linear = [
            LinearTerm(var=var_name(i), coef=float(it.value))
            for i, it in enumerate(d.items)
            if float(it.value) != 0.0
        ]
        capacity = Constraint(
            label="capacity",
            type="linear_le",
            terms=[
                LinearTerm(var=var_name(i), coef=float(it.weight))
                for i, it in enumerate(d.items)
            ],
            rhs=float(d.capacity),
        )
        return IR(
            problem_type="knapsack",
            sense="maximize",
            variables=variables,
            objective=Objective(linear=linear),
            constraints=[capacity],
            decode_spec=DecodeSpec(
                shape="selection",
                labels={
                    "items": [it.name for it in d.items],
                    "var_name": "x_{item_index}",
                    "capacity": float(d.capacity),
                },
            ),
            assumptions=[
                "each item is taken whole or not at all (no fractional loading)",
                "a single capacity limit applies to the total weight",
            ],
            provenance=Provenance(source="template"),
        )

    def size_estimate(self, data: Any) -> int:
        return len(coerce_data(KnapsackData, data).items)

    # ---- decode / KPIs -------------------------------------------------------
    def decode(self, assignments: dict[str, int], data: Any) -> dict:
        d = coerce_data(KnapsackData, data)
        selected = [i for i in range(len(d.items)) if bit(assignments, var_name(i))]
        total_value = sum(float(d.items[i].value) for i in selected)
        total_weight = sum(float(d.items[i].weight) for i in selected)
        exact_weight = sum(
            (Fraction(float(d.items[i].weight)) for i in selected), Fraction(0)
        )
        return {
            "selected": [d.items[i].name for i in selected],
            "selected_indices": selected,
            "total_value": total_value,
            "total_weight": total_weight,
            "capacity": float(d.capacity),
            "within_capacity": exact_weight <= Fraction(float(d.capacity)),
        }

    def kpis(self, domain_solution: dict, data: Any) -> dict:
        d = coerce_data(KnapsackData, data)
        selected = list(domain_solution["selected_indices"])
        total_value = sum(float(d.items[i].value) for i in selected)
        total_weight = sum(float(d.items[i].weight) for i in selected)
        capacity = float(d.capacity)
        exact_weight = sum(
            (Fraction(float(d.items[i].weight)) for i in selected), Fraction(0)
        )
        return {
            "total_value": round(total_value, 6),
            "total_weight": round(total_weight, 6),
            "capacity": capacity,
            "remaining_capacity": round(capacity - total_weight, 6),
            "capacity_used_pct": round(100.0 * total_weight / capacity, 2),
            "n_selected": len(selected),
            "n_items": len(d.items),
            "within_capacity": exact_weight <= Fraction(capacity),
        }

    # ---- classical baseline --------------------------------------------------
    def baseline(
        self, data: Any, budget_s: float, seed: Optional[int]
    ) -> tuple[dict, str]:
        d = coerce_data(KnapsackData, data)
        n = len(d.items)
        order = sorted(
            range(n),
            key=lambda i: (
                -(float(d.items[i].value) / float(d.items[i].weight)),
                -float(d.items[i].value),
                i,
            ),
        )
        capacity = Fraction(float(d.capacity))
        load = Fraction(0)
        chosen: set[int] = set()
        for i in order:
            w = Fraction(float(d.items[i].weight))
            if load + w <= capacity:
                chosen.add(i)
                load += w
        assignments = {var_name(i): (1 if i in chosen else 0) for i in range(n)}
        return assignments, BASELINE_METHOD

    # ---- explanation ---------------------------------------------------------
    def render_explanation(
        self, domain_solution: dict, kpis: dict, quality: dict
    ) -> str:
        parts: list[str] = []
        selected = list(domain_solution.get("selected", []))
        n_sel, n_items = kpis.get("n_selected"), kpis.get("n_items")
        if is_number(n_sel) and is_number(n_items):
            if selected:
                parts.append(
                    f"Load {fmt_number(n_sel)} of the {fmt_number(n_items)} "
                    f"candidate items: {join_names(selected)}."
                )
            else:
                parts.append(
                    f"None of the {fmt_number(n_items)} candidate items should "
                    "be loaded under the stated capacity."
                )
        value, weight, cap = (
            kpis.get("total_value"),
            kpis.get("total_weight"),
            kpis.get("capacity"),
        )
        if is_number(value) and is_number(weight) and is_number(cap):
            parts.append(
                f"The selection is worth {fmt_number(value)} and weighs "
                f"{fmt_number(weight)} against a capacity of {fmt_number(cap)}."
            )
        pct, remaining = kpis.get("capacity_used_pct"), kpis.get("remaining_capacity")
        if is_number(pct) and is_number(remaining):
            parts.append(
                f"That uses {fmt_number(pct)}% of the capacity, leaving "
                f"{fmt_number(remaining)} spare."
            )
        if kpis.get("within_capacity") is False:
            parts.append(
                "Warning: this selection exceeds the capacity; see the "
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
