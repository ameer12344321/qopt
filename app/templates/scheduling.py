"""Task-to-slot assignment template (SPEC sections 2, 4.5, 4.6).

Model (one binary per (task, allowed slot) pair, bounded by QOPT_MAX_VARS)::

    x_{t}_{s} = 1  iff task t runs in slot s          (only s in allowed_slots[t])
    one_hot  task_{t}_once  over the task's allowed slots
    minimize  W * sum_{(a,b) in conflicts} sum_{s allowed for both} x_{a}_{s} x_{b}_{s}
              + sum_t sum_s s * x_{t}_{s}

Conflict handling — the documented modelling choice.  Conflicts are *soft*
quadratic objective penalties rather than hard ``linear_le`` constraints, so an
over-constrained request (no conflict-free schedule exists) still yields the
least-conflicting schedule instead of an infeasible job; the number of realised
conflicts is reported in ``kpis["conflicts"]`` and listed in the domain
solution, and the renderer states it loudly.  A schedule with conflicts is
therefore "feasible" in the IR sense (every task has exactly one allowed slot)
but not conflict-free — callers must read the conflict KPI.

Weight — derived from the data, deterministic::

    W = n_tasks * (n_slots - 1) + 1

The second objective term prefers earlier slots (sum of assigned slot indices,
the standard "as early as possible" tie-break behind an earliest-feasible
baseline); its largest possible value is ``n_tasks * (n_slots - 1) < W``, so a
single realised conflict always costs more than any earliness gain and the
objective is lexicographic: fewest conflicts first, then earliest slots.  The
objective is integer-valued and ``objective // W`` is the conflict count.

Duplicate slots inside ``allowed_slots`` are collapsed (a duplicate name in a
``one_hot`` group is rejected by lint), conflict pairs are de-duplicated as
unordered pairs, and a task listed in conflict with itself is ignored.

Baseline (``earliest_feasible_greedy``): tasks are placed most-constrained
first (fewest allowed slots, then most conflicts) into the earliest allowed
slot that conflicts with nothing already placed (else the least-conflicting,
earliest slot); if conflicts remain, a bounded backtracking search (node and
time budget) looks for a conflict-free assignment, so one is returned whenever
it exists within the budget; a final pass moves tasks to earlier slots while it
lowers the objective.  Deterministic; ``seed`` accepted for uniformity only.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Optional

from app.config import get_settings

from app.ir.model import (
    IR,
    Constraint,
    DecodeSpec,
    LinearTerm,
    Objective,
    Provenance,
    QuadraticTerm,
    SchedulingData,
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

BASELINE_METHOD = "earliest_feasible_greedy"
_SEARCH_NODE_LIMIT = 200_000

EXAMPLE_DATA: dict = {
    "tasks": [
        {"name": "Forklift certification", "allowed_slots": [0, 1, 2]},
        {"name": "Warehouse stocktake", "allowed_slots": [0, 1]},
        {"name": "Cold room maintenance", "allowed_slots": [1, 2]},
        {"name": "Safety briefing", "allowed_slots": [0]},
    ],
    "n_slots": 3,
    "conflicts": [
        ["Warehouse stocktake", "Safety briefing"],
        ["Forklift certification", "Warehouse stocktake"],
    ],
}

DEMO_DATA: dict = {
    "tasks": [
        {"name": "Container inspection", "allowed_slots": [0, 1, 2, 3]},
        {"name": "Customs documentation", "allowed_slots": [0, 1]},
        {"name": "Crane maintenance", "allowed_slots": [1, 2, 3]},
        {"name": "Reefer plug-in", "allowed_slots": [0, 2]},
        {"name": "Yard restacking", "allowed_slots": [2, 3]},
        {"name": "Gate audit", "allowed_slots": [0, 1, 3]},
    ],
    "n_slots": 4,
    "conflicts": [
        ["Container inspection", "Crane maintenance"],
        ["Customs documentation", "Gate audit"],
        ["Reefer plug-in", "Yard restacking"],
        ["Container inspection", "Customs documentation"],
        ["Crane maintenance", "Yard restacking"],
    ],
}


def var_name(t: int, s: int) -> str:
    return f"x_{t}_{s}"


def conflict_weight(d: SchedulingData) -> int:
    """W = n_tasks * (n_slots - 1) + 1: strictly above the largest earliness sum."""
    return len(d.tasks) * (d.n_slots - 1) + 1


def _allowed(d: SchedulingData) -> list[list[int]]:
    return [sorted(set(int(s) for s in t.allowed_slots)) for t in d.tasks]


def _conflict_pairs(d: SchedulingData) -> list[tuple[int, int]]:
    idx = {t.name: i for i, t in enumerate(d.tasks)}
    pairs: set[tuple[int, int]] = set()
    for a, b in d.conflicts:
        i, j = idx[a], idx[b]
        if i != j:
            pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def _adjacency(n: int, pairs: list[tuple[int, int]]) -> list[set[int]]:
    adj: list[set[int]] = [set() for _ in range(n)]
    for a, b in pairs:
        adj[a].add(b)
        adj[b].add(a)
    return adj


def _objective(
    assign: dict[int, int], pairs: list[tuple[int, int]], weight: int
) -> int:
    conflicts = sum(
        1 for a, b in pairs if a in assign and b in assign and assign[a] == assign[b]
    )
    return weight * conflicts + sum(assign.values())


def _search_conflict_free(
    order: list[int],
    allowed: list[list[int]],
    adj: list[set[int]],
    deadline: float,
) -> Optional[dict[int, int]]:
    """Bounded iterative backtracking; None when nothing found in budget."""
    n = len(order)
    assign: dict[int, int] = {}
    cursor = [0] * n
    pos = 0
    nodes = 0
    while True:
        if pos == n:
            return assign
        t = order[pos]
        cands = allowed[t]
        placed = False
        while cursor[pos] < len(cands):
            s = cands[cursor[pos]]
            cursor[pos] += 1
            nodes += 1
            if nodes > _SEARCH_NODE_LIMIT or time.perf_counter() > deadline:
                return None
            if all(assign.get(u) != s for u in adj[t]):
                assign[t] = s
                placed = True
                break
        if placed:
            pos += 1
            if pos < n:
                cursor[pos] = 0
        else:
            if pos == 0:
                return None
            pos -= 1
            assign.pop(order[pos], None)


class SchedulingTemplate(ProblemTemplate):
    id = "scheduling"
    sense = "minimize"
    title = "Task-to-slot assignment (shifts, machines, time slots)"
    description = (
        "Assign every task to exactly one of its allowed slots so that "
        "conflicting tasks never share a slot, preferring earlier slots. Slots "
        "can be shifts, machines, rooms or time windows. One binary variable "
        "per ALLOWED (task, slot) pair — not per task × slot cell — bounded by "
        "the deployment's QOPT_MAX_VARS."
    )
    industries = ["manufacturing", "logistics", "workforce planning", "education"]
    data_model = SchedulingData

    @property
    def limits(self) -> dict[str, Any]:
        # only ALLOWED pairs become variables, so a task with 2 allowed slots
        # out of 500 costs 2 -- the product tasks x n_slots is not the size
        return {"max_task_slot_pairs": int(get_settings().max_vars),
                "binaries": "one per allowed (task, slot) pair", **super().limits}
    example_text = (
        "Assign four warehouse activities to 3 morning slots, minimising the number "
        "of clashes (slot 0, slot 1 and "
        "slot 2). Forklift certification can run in slot 0, 1 or 2; the warehouse "
        "stocktake in slot 0 or 1; cold room maintenance in slot 1 or 2; the "
        "safety briefing must be in slot 0. The stocktake cannot share a slot "
        "with the safety briefing, and forklift certification cannot share a "
        "slot with the stocktake."
    )
    example_formulation = {
        "kind": "scheduling",
        "data": copy.deepcopy(EXAMPLE_DATA),
        "assumptions": [
            "slots are numbered from 0 in time order",
            "any number of non-conflicting activities may share a slot",
        ],
    }

    def demo_data(self) -> dict:
        return copy.deepcopy(DEMO_DATA)

    # ---- IR ------------------------------------------------------------------
    def build_ir(self, data: Any) -> IR:
        d = coerce_data(SchedulingData, data)
        allowed = _allowed(d)
        pairs = _conflict_pairs(d)
        weight = conflict_weight(d)
        variables: list[Variable] = []
        for t, task in enumerate(d.tasks):
            for s in allowed[t]:
                variables.append(
                    Variable(
                        name=var_name(t, s),
                        meaning=f"assign task {task.name} to slot {s}",
                    )
                )
        linear = [
            LinearTerm(var=var_name(t, s), coef=float(s))
            for t in range(len(d.tasks))
            for s in allowed[t]
            if s != 0
        ]
        quadratic: list[QuadraticTerm] = []
        for a, b in pairs:
            shared = sorted(set(allowed[a]) & set(allowed[b]))
            for s in shared:
                quadratic.append(
                    QuadraticTerm(
                        var_a=var_name(a, s), var_b=var_name(b, s), coef=float(weight)
                    )
                )
        constraints = [
            Constraint(
                label=f"task_{t}_once",
                type="one_hot",
                group=[var_name(t, s) for s in allowed[t]],
            )
            for t in range(len(d.tasks))
        ]
        return IR(
            problem_type="scheduling",
            sense="minimize",
            variables=variables,
            objective=Objective(linear=linear, quadratic=quadratic),
            constraints=constraints,
            decode_spec=DecodeSpec(
                shape="assignment",
                labels={
                    "rows": "task",
                    "cols": "slot",
                    "tasks": [t.name for t in d.tasks],
                    "n_slots": int(d.n_slots),
                    "allowed_slots": allowed,
                    "var_name": "x_{task_index}_{slot}",
                    "conflict_weight": weight,
                },
            ),
            assumptions=[
                "every task runs in exactly one of its allowed slots",
                "conflicting tasks should not share a slot; each realised conflict "
                f"is penalised with weight {weight} (more than any earliness gain), "
                "so conflicts are minimised first",
                "among conflict-free schedules earlier slots are preferred "
                "(the objective adds each task's slot index)",
                "any number of non-conflicting tasks may share a slot",
            ],
            provenance=Provenance(source="template"),
        )

    def size_estimate(self, data: Any) -> int:
        return sum(len(a) for a in _allowed(coerce_data(SchedulingData, data)))

    # ---- decode / KPIs -------------------------------------------------------
    def decode(self, assignments: dict[str, int], data: Any) -> dict:
        d = coerce_data(SchedulingData, data)
        allowed = _allowed(d)
        pairs = _conflict_pairs(d)
        assignment: dict[str, Optional[int]] = {}
        chosen: dict[int, int] = {}
        valid = True
        for t, task in enumerate(d.tasks):
            on = [s for s in allowed[t] if bit(assignments, var_name(t, s))]
            if len(on) != 1:
                valid = False
            if on:
                chosen[t] = on[0]
                assignment[task.name] = on[0]
            else:
                assignment[task.name] = None
        by_slot: dict[int, list[str]] = {}
        for t, s in chosen.items():
            by_slot.setdefault(s, []).append(d.tasks[t].name)
        conflicts = [
            {"task_a": d.tasks[a].name, "task_b": d.tasks[b].name, "slot": chosen[a]}
            for a, b in pairs
            if a in chosen and b in chosen and chosen[a] == chosen[b]
        ]
        return {
            "assignment": assignment,
            "slots": [{"slot": s, "tasks": by_slot[s]} for s in sorted(by_slot)],
            "conflicts": conflicts,
            "n_conflicts": len(conflicts),
            "unassigned": [name for name, s in assignment.items() if s is None],
            "valid_assignment": valid,
        }

    def kpis(self, domain_solution: dict, data: Any) -> dict:
        d = coerce_data(SchedulingData, data)
        pairs = _conflict_pairs(d)
        idx = {t.name: i for i, t in enumerate(d.tasks)}
        assignment = domain_solution["assignment"]
        chosen = {idx[name]: int(s) for name, s in assignment.items() if s is not None}
        conflicts = sum(
            1 for a, b in pairs if a in chosen and b in chosen and chosen[a] == chosen[b]
        )
        used = sorted(set(chosen.values()))
        per_slot = {s: 0 for s in used}
        for s in chosen.values():
            per_slot[s] += 1
        return {
            "conflicts": conflicts,
            "n_tasks": len(d.tasks),
            "n_slots": int(d.n_slots),
            "slots_used": len(used),
            "slot_indices_used": used,
            "latest_slot_index": (max(used) if used else 0),
            "slot_index_sum": sum(chosen.values()),
            "max_tasks_in_a_slot": (max(per_slot.values()) if per_slot else 0),
            "n_unassigned": len(d.tasks) - len(chosen),
            "valid_assignment": bool(domain_solution.get("valid_assignment", True)),
        }

    # ---- classical baseline --------------------------------------------------
    def baseline(
        self, data: Any, budget_s: float, seed: Optional[int]
    ) -> tuple[dict, str]:
        d = coerce_data(SchedulingData, data)
        n = len(d.tasks)
        allowed = _allowed(d)
        pairs = _conflict_pairs(d)
        adj = _adjacency(n, pairs)
        weight = conflict_weight(d)
        deadline = time.perf_counter() + max(float(budget_s), 0.0)
        order = sorted(range(n), key=lambda t: (len(allowed[t]), -len(adj[t]), t))

        # 1. earliest-feasible greedy
        assign: dict[int, int] = {}
        for t in order:
            best_s, best_key = allowed[t][0], None
            for s in allowed[t]:
                clashes = sum(1 for u in adj[t] if assign.get(u) == s)
                key = (clashes, s)
                if best_key is None or key < best_key:
                    best_s, best_key = s, key
            assign[t] = best_s
        best = dict(assign)
        best_obj = _objective(best, pairs, weight)

        # 2. bounded backtracking when the greedy left conflicts
        if best_obj >= weight:
            found = _search_conflict_free(order, allowed, adj, deadline)
            if found is not None:
                obj = _objective(found, pairs, weight)
                if obj < best_obj:
                    best, best_obj = dict(found), obj

        # 3. improvement pass: single-task moves that lower the objective
        improved = True
        while improved and time.perf_counter() <= deadline:
            improved = False
            for t in range(n):
                cur = best[t]
                cur_clash = sum(1 for u in adj[t] if best[u] == cur)
                for s in allowed[t]:
                    if s == cur:
                        continue
                    clash = sum(1 for u in adj[t] if best[u] == s)
                    delta = weight * (clash - cur_clash) + (s - cur)
                    if delta < 0:
                        best[t] = s
                        best_obj += delta
                        improved = True
                        break
        assignments = {
            var_name(t, s): (1 if best[t] == s else 0)
            for t in range(n)
            for s in allowed[t]
        }
        return assignments, BASELINE_METHOD

    # ---- explanation ---------------------------------------------------------
    def render_explanation(
        self, domain_solution: dict, kpis: dict, quality: dict
    ) -> str:
        parts: list[str] = []
        conflicts = kpis.get("conflicts")
        if is_number(conflicts) and conflicts > 0:
            # a broken rule is the first thing the customer reads, before the
            # schedule and before any "passed the feasibility audit"
            parts.append(
                f"This schedule breaks {fmt_number(conflicts)} stated rule(s): "
                f"{fmt_number(conflicts)} pair(s) of tasks that must not share a slot "
                "are in the same slot."
            )
        slots = list(domain_solution.get("slots", []))
        if slots:
            listing = "; ".join(
                f"slot {fmt_number(entry['slot'])}: {join_names(entry['tasks'])}"
                for entry in slots
            )
            parts.append(f"Recommended schedule - {listing}.")
        n_tasks, n_slots, used = (
            kpis.get("n_tasks"),
            kpis.get("n_slots"),
            kpis.get("slots_used"),
        )
        if is_number(n_tasks) and is_number(n_slots) and is_number(used):
            parts.append(
                f"All {fmt_number(n_tasks)} tasks are placed within their allowed "
                f"slots, using {fmt_number(used)} of the {fmt_number(n_slots)} "
                "available slots."
            )
        if is_number(conflicts):
            if conflicts == 0:
                parts.append("No conflicting tasks share a slot.")
            else:
                parts.append(
                    "No schedule found within the allowed slots avoids every "
                    "conflict. Conflicts are modelled as penalties rather than hard "
                    "constraints, so the feasibility audit does not count them; see "
                    "the conflicts list."
                )
        latest, slot_sum = kpis.get("latest_slot_index"), kpis.get("slot_index_sum")
        if is_number(latest) and is_number(slot_sum):
            parts.append(
                f"The latest slot in use is slot {fmt_number(latest)} and the sum "
                f"of assigned slot indices (earlier is better) is "
                f"{fmt_number(slot_sum)}."
            )
        unassigned = list(domain_solution.get("unassigned", []))
        if unassigned:
            parts.append(
                f"Warning: {join_names(unassigned)} received no slot in the raw "
                "assignment; see the feasibility audit."
            )
        parts.extend(
            quality_sentences(
                quality,
                feasible=feasibility_verdict(domain_solution, quality),
                **answer_attribution(domain_solution),
            )
        )
        return " ".join(parts)
