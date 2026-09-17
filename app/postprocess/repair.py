"""Stage 5-3 — family repairs (SPEC section 6.2, section 3 stage 5-3).

Greedy, deterministic, exact-arithmetic repairs per constraint family:

* ``one_hot``   — keep the set bit with the best objective marginal, or set
                  the best bit when none is set;
* ``exactly_k`` — flip the cheapest bits toward ``k``;
* ``linear_le`` / ``linear_ge`` / ``linear_eq`` — move the variables with the
                  best objective-change-per-unit-of-constraint-change ratio
                  until satisfied (for ``<=`` this is "unset the worst
                  contribution/weight-ratio variables");
* permutation completion for ``decode_spec.shape == "permutation"`` (a grid
  of two one-hot families): drop clashing bits, then greedily complete the
  partial matching row by row;
* ``template.repair_hint`` may refine each step first.

A repair is successful **only after the repaired assignment re-passes the
full audit over every original constraint** — fixing one constraint can break
another, so the family repair of a single constraint is never a certificate
of feasibility.  Every action is appended to the ``repair_log``.  There is no
penalty-escalation re-solve loop: the pass count is bounded by the number of
constraints and the final audit decides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Mapping, Optional

from app.compiler.penalties import ExactConstraint
from app.ir.model import IR, Constraint
from app.postprocess.decode import ObjectiveIndex, as_bit, full_assignment
from app.postprocess.feasibility import (
    audit_exact,
    constraint_forms,
    violated_records,
    violation_dict,
)

ZERO = Fraction(0)

#: Top-K solver samples that receive a repair attempt (SPEC section 3 stage 5-3).
TOP_K = 10


@dataclass
class RepairOutcome:
    assignments: dict[str, int]
    success: bool
    log: list[dict[str, Any]] = field(default_factory=list)
    objective: Fraction = ZERO
    audit: dict[str, Any] = field(default_factory=dict)


def _entry(action: str, constraint: Optional[Constraint], message: str, **extra: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"action": action}
    if constraint is not None:
        entry["constraint"] = constraint.label
        entry["type"] = constraint.type
    entry.update(extra)
    entry["message"] = message
    return entry


# ---------------------------------------------------------------------------
# Family repairs (all mutate ``assign`` in place, appending to ``log``)
# ---------------------------------------------------------------------------


def _repair_cardinality(
    con: Constraint,
    assign: dict[str, int],
    index: ObjectiveIndex,
    log: list[dict[str, Any]],
) -> None:
    # lint rejects a bounded integer inside a cardinality group, so the filter
    # below is belt and braces rather than a behaviour
    group = [g for g in (con.group or []) if g in assign and not index.is_integer(g)]
    k = 1 if con.type == "one_hot" else int(con.k or 0)
    on = [g for g in group if assign.get(g)]
    if con.type == "one_hot" and len(on) > 1:
        # keep the set bit with the best objective marginal: evaluate the
        # objective with each of them as the lone survivor
        best: Optional[tuple[Fraction, int, str]] = None
        for g in on:
            trial = dict(assign)
            for h in on:
                trial[h] = 0
            trial[g] = 1
            key = (index.value(trial), group.index(g), g)
            if best is None or key < best:
                best = key
        keep = best[2]  # type: ignore[index]
        cleared = [h for h in on if h != keep]
        for h in cleared:
            assign[h] = 0
        log.append(
            _entry(
                "one_hot_keep_best",
                con,
                f"{con.label}: {len(on)} bits were set; kept {keep} (best objective "
                f"marginal) and cleared {cleared}",
                kept=keep,
                cleared=cleared,
            )
        )
        return
    while len(on) < k:
        candidates = [g for g in group if not assign.get(g)]
        if not candidates:
            break
        g = min(candidates, key=lambda v: (index.delta_set(assign, v, 1), group.index(v)))
        delta = index.delta_set(assign, g, 1)
        assign[g] = 1
        on.append(g)
        log.append(
            _entry(
                "set_cheapest",
                con,
                f"{con.label}: set {g} (objective change {float(delta):+g}) toward k={k}",
                variable=g,
                objective_delta=float(delta),
            )
        )
    while len(on) > k:
        g = min(on, key=lambda v: (index.delta_set(assign, v, 0), group.index(v)))
        delta = index.delta_set(assign, g, 0)
        assign[g] = 0
        on.remove(g)
        log.append(
            _entry(
                "unset_cheapest",
                con,
                f"{con.label}: unset {g} (objective change {float(delta):+g}) toward k={k}",
                variable=g,
                objective_delta=float(delta),
            )
        )


def _repair_linear(
    con: Constraint,
    form: ExactConstraint,
    assign: dict[str, Any],
    index: ObjectiveIndex,
    log: list[dict[str, Any]],
) -> None:
    # Bounded integers are held FIXED by repair: the families here are
    # binary bit moves, and re-choosing an amount is an optimization, not a
    # repair.  The full audit still decides success, so holding them fixed can
    # only make a repair fail — never make an infeasible answer look feasible.
    terms = [
        (name, coef)
        for name, coef in form.terms
        if name in assign and not index.is_integer(name)
    ]
    order = {name: i for i, (name, _) in enumerate(terms)}
    guard = 2 * len(terms) + 2
    steps = 0
    while form.violation(assign) != 0 and steps < guard:
        lhs = form.lhs(assign)
        rhs = form.rhs
        need_decrease = lhs > rhs  # for "<=" and "==" above; ">=" below means increase
        gap = abs(lhs - rhs)
        moves: list[tuple[bool, Fraction, Fraction, int, str, int, Fraction]] = []
        for name, coef in terms:
            cur = as_bit(assign.get(name, 0))
            if need_decrease:
                if coef > 0 and cur == 1:
                    change, new = -coef, 0
                elif coef < 0 and cur == 0:
                    change, new = coef, 1
                else:
                    continue
            else:
                if coef > 0 and cur == 0:
                    change, new = coef, 1
                elif coef < 0 and cur == 1:
                    change, new = -coef, 0
                else:
                    continue
            delta = index.delta_set(assign, name, new)
            overshoot = form.relation == "==" and abs(change) > gap
            moves.append((overshoot, delta / abs(change), delta, order[name], name, new, change))
        if not moves:
            break
        moves.sort(key=lambda m: (m[0], m[1], m[2], m[3]))
        _, ratio, delta, _, name, new, change = moves[0]
        assign[name] = new
        steps += 1
        verb = "set" if new == 1 else "unset"
        log.append(
            _entry(
                f"{verb}_best_ratio",
                con,
                f"{con.label}: {verb} {name} (lhs {float(lhs):g} -> {float(lhs + change):g} vs rhs "
                f"{float(rhs):g}; objective change {float(delta):+g}, ratio {float(ratio):+g})",
                variable=name,
                objective_delta=float(delta),
                lhs_change=float(change),
            )
        )


# ---------------------------------------------------------------------------
# Permutation completion (TSP-shaped decodes)
# ---------------------------------------------------------------------------


def _grid(ir: IR) -> Optional[tuple[list[list[str]], list[int], dict[str, tuple[int, int]]]]:
    """Two one-hot families covering the same variables (every variable in
    exactly two groups; the group graph is bipartite) -> (groups, row group
    indices, var -> (row group, column group)).  None if not a grid."""
    groups = [list(c.group or []) for c in ir.constraints if c.type == "one_hot"]
    if len(groups) < 2:
        return None
    membership: dict[str, list[int]] = {}
    for gi, g in enumerate(groups):
        for v in g:
            membership.setdefault(v, []).append(gi)
    if not membership or any(len(m) != 2 for m in membership.values()):
        return None
    adj: dict[int, set[int]] = {gi: set() for gi in range(len(groups))}
    for a, b in membership.values():
        adj[a].add(b)
        adj[b].add(a)
    color: dict[int, int] = {}
    for start in range(len(groups)):
        if start in color:
            continue
        color[start] = 0
        stack = [start]
        while stack:
            g = stack.pop()
            for h in adj[g]:
                if h not in color:
                    color[h] = 1 - color[g]
                    stack.append(h)
                elif color[h] == color[g]:
                    return None
    rows = [gi for gi in range(len(groups)) if color[gi] == 0]
    var_rc = {
        v: ((a, b) if color[a] == 0 else (b, a)) for v, (a, b) in membership.items()
    }
    return groups, rows, var_rc


def permutation_completion(
    ir: IR, assign: dict[str, int], index: ObjectiveIndex, log: list[dict[str, Any]]
) -> bool:
    """Greedy completion of a partial permutation: keep set bits that do not
    clash (declaration order), then give every empty row the cheapest free
    column.  Returns True when anything changed."""
    grid = _grid(ir)
    if grid is None:
        return False
    groups, rows, var_rc = grid
    row_used: set[int] = set()
    col_used: set[int] = set()
    dropped: list[str] = []
    for v in index.names:
        if v not in var_rc or not assign.get(v):
            continue
        r, c = var_rc[v]
        if r in row_used or c in col_used:
            assign[v] = 0
            dropped.append(v)
        else:
            row_used.add(r)
            col_used.add(c)
    added: list[str] = []
    for r in rows:
        if r in row_used:
            continue
        options = [v for v in groups[r] if var_rc[v][1] not in col_used]
        if not options:
            continue
        v = min(options, key=lambda x: (index.delta_set(assign, x, 1), groups[r].index(x)))
        assign[v] = 1
        row_used.add(r)
        col_used.add(var_rc[v][1])
        added.append(v)
    if dropped or added:
        log.append(
            _entry(
                "permutation_completion",
                None,
                f"permutation completion: dropped clashing bits {dropped}, greedily added {added}",
                dropped=dropped,
                added=added,
            )
        )
        return True
    return False


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def repair_candidate(
    ir: IR,
    assignments: Mapping[str, Any],
    *,
    snap_max_denom: int,
    template: Any = None,
    index: Optional[ObjectiveIndex] = None,
    max_passes: Optional[int] = None,
) -> RepairOutcome:
    """Family repairs on one assignment.  ``success`` is True **only** when the
    repaired assignment passes the full audit over every original constraint."""
    snap = int(snap_max_denom)
    index = index if index is not None else ObjectiveIndex(ir, snap)
    assign = full_assignment(ir, assignments, snap_max_denom=snap)
    log: list[dict[str, Any]] = []
    forms = constraint_forms(ir, snap)
    form_by_label: dict[str, ExactConstraint] = {}
    for f in forms:
        form_by_label.setdefault(f.label, f)
    con_by_label: dict[str, Constraint] = {}
    for c in ir.constraints:
        con_by_label.setdefault(c.label, c)
    passes = int(max_passes) if max_passes is not None else len(ir.constraints) + 2

    if ir.decode_spec.shape == "permutation":
        permutation_completion(ir, assign, index, log)

    for _pass in range(passes):
        records = violated_records(ir, assign, snap, forms)
        if not records:
            break
        progress = False
        for rec in records:
            label = rec["label"]
            form = form_by_label[label]
            con = con_by_label[label]
            if form.violation(assign) == 0:
                continue  # already fixed earlier in this pass
            before = dict(assign)
            if template is not None and hasattr(template, "repair_hint"):
                try:
                    hint = template.repair_hint(ir, dict(assign), violation_dict(rec))
                except Exception as exc:  # a hint must never sink the repair
                    hint = None
                    log.append(_entry("template_hint_error", con, f"{con.label}: repair_hint raised {exc!r}"))
                if isinstance(hint, dict) and hint:
                    changed = []
                    for k, v in hint.items():
                        # a template hint may only move binaries
                        if k in assign and not index.is_integer(k) and assign[k] != as_bit(v):
                            assign[k] = as_bit(v)
                            changed.append(k)
                    log.append(
                        _entry(
                            "template_hint",
                            con,
                            f"{con.label}: template repair hint applied to {changed}",
                            variables=changed,
                        )
                    )
            if form.violation(assign) != 0:
                if con.type in ("one_hot", "exactly_k"):
                    _repair_cardinality(con, assign, index, log)
                else:
                    _repair_linear(con, form, assign, index, log)
            if assign != before:
                progress = True
        if not progress:
            break

    final = audit_exact(ir, assign, snap, forms=forms)
    success = bool(final["feasible"])
    log.append(
        _entry(
            "full_audit",
            None,
            (
                "repaired assignment passed the full audit over all constraints"
                if success
                else "repaired assignment still violates "
                f"{final['n_violations']} constraint(s) after the full audit: "
                f"{[v['label'] for v in final['violations']]}; repair rejected"
            ),
            feasible=success,
            n_violations=final["n_violations"],
        )
    )
    return RepairOutcome(
        assignments=assign,
        success=success,
        log=log,
        objective=index.value(assign),
        audit=final,
    )


__all__ = ["TOP_K", "RepairOutcome", "permutation_completion", "repair_candidate"]
