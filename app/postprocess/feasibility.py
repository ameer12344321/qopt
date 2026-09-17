"""Stage 5-2 — the feasibility audit (SPEC section 6.2, QUBO_CORRECTNESS section 3).

Every ORIGINAL IR constraint is evaluated exactly (``Fraction`` arithmetic on
the decimal-snapped coefficients, the same ``snap_fraction`` rule the compiler
applies, so ``0.1 + 0.2 <= 0.3`` is feasible on both sides).  Penalty terms,
slack bits and energies never enter: a slack artifact can neither mask nor
fake a violation.

Ranking key for infeasible candidates (never penalized energy)::

    (violation_count, sum |violation| / max(1, |rhs|), objective)
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Mapping, Optional

from app.compiler import exact_constraint_forms
from app.compiler.penalties import ExactConstraint
from app.ir.model import IR

ZERO = Fraction(0)
ONE = Fraction(1)


def constraint_forms(ir: IR, snap_max_denom: int) -> list[ExactConstraint]:
    """Exact view of every original constraint, in constraint order."""
    return exact_constraint_forms(ir, int(snap_max_denom))


def _signed_slack(form: ExactConstraint, lhs: Fraction) -> Fraction:
    """``rhs - lhs`` for le/ge (signed), ``lhs - rhs`` for eq."""
    if form.relation == "==":
        return lhs - form.rhs
    return form.rhs - lhs


def violated_records(
    ir: IR,
    assignments: Mapping[str, Any],
    snap_max_denom: int,
    forms: Optional[list[ExactConstraint]] = None,
) -> list[dict[str, Any]]:
    """Exact records (Fractions) of the violated constraints only."""
    forms = forms if forms is not None else constraint_forms(ir, snap_max_denom)
    out: list[dict[str, Any]] = []
    for form in forms:
        violation = form.violation(assignments)
        if violation == 0:
            continue
        lhs = form.lhs(assignments)
        out.append(
            {
                "label": form.label,
                "type": form.type,
                "relation": form.relation,
                "lhs": lhs,
                "rhs": form.rhs,
                "slack": _signed_slack(form, lhs),
                "violation": violation,
                "normalized": violation / max(ONE, abs(form.rhs)),
            }
        )
    return out


def violation_dict(record: Mapping[str, Any]) -> dict[str, Any]:
    """The customer-facing violation row ``{label, type, lhs, rhs, slack}``."""
    return {
        "label": str(record["label"]),
        "type": str(record["type"]),
        "lhs": float(record["lhs"]),
        "rhs": float(record["rhs"]),
        "slack": float(record["slack"]),
    }


def constraint_checks(
    ir: IR,
    assignments: Mapping[str, Any],
    snap_max_denom: int,
    forms: Optional[list[ExactConstraint]] = None,
) -> list[dict[str, Any]]:
    """EVERY original constraint with the left-hand side the answer actually
    achieves — ``{label, type, relation, lhs, rhs, slack, satisfied}``.

    ``lhs`` is computed on the decoded VALUES, so a bounded integer enters as
    its amount: a total of ``56``, not a bit pattern.  Violated rows carry the
    same numbers ``solution.violations`` reports; satisfied rows are included
    too, because "which constraints were checked, and what did they come to"
    is the question a feasibility audit exists to answer."""
    forms = forms if forms is not None else constraint_forms(ir, snap_max_denom)
    out: list[dict[str, Any]] = []
    for form in forms:
        lhs = form.lhs(assignments)
        violation = form.violation(assignments)
        out.append(
            {
                "label": str(form.label),
                "type": str(form.type),
                "relation": str(form.relation),
                "lhs": float(lhs),
                "rhs": float(form.rhs),
                "slack": float(_signed_slack(form, lhs)),
                "satisfied": violation == 0,
            }
        )
    return out


def audit_exact(
    ir: IR,
    assignments: Mapping[str, Any],
    snap_max_denom: int,
    *,
    into: Any = None,
    forms: Optional[list[ExactConstraint]] = None,
) -> dict[str, Any]:
    """Full audit with exact internals.  Returns ``{feasible, violations,
    n_violations, magnitude, records}``; when ``into`` (a ``Candidate``) is
    given its audit fields are filled in as well."""
    records = violated_records(ir, assignments, snap_max_denom, forms)
    magnitude = sum((r["normalized"] for r in records), ZERO)
    result = {
        "feasible": not records,
        "violations": [violation_dict(r) for r in records],
        "n_violations": len(records),
        "magnitude": magnitude,
        "records": records,
    }
    if into is not None:
        into.feasible = result["feasible"]
        into.violations = list(result["violations"])
        into.n_violations = len(records)
        into.magnitude = magnitude
    return result


def audit(
    ir: IR, assignments: Mapping[str, Any], *, snap_max_denom: Optional[int] = None
) -> dict[str, Any]:
    """``{feasible: bool, violations: [{label, type, lhs, rhs, slack}]}``
    over EVERY original IR constraint, evaluated exactly.  Slack bits or any
    other extra keys in ``assignments`` are ignored."""
    if snap_max_denom is None:
        from app.config import get_settings

        snap_max_denom = get_settings().snap_max_denom
    full = audit_exact(ir, assignments, int(snap_max_denom))
    return {"feasible": full["feasible"], "violations": full["violations"]}


def ranking_key(
    ir: IR,
    assignments: Mapping[str, Any],
    objective: Fraction,
    *,
    snap_max_denom: int,
) -> tuple[int, Fraction, Fraction]:
    """``(violation_count, sum normalized violation magnitude, objective)``."""
    full = audit_exact(ir, assignments, snap_max_denom)
    return (full["n_violations"], full["magnitude"], Fraction(objective))


__all__ = [
    "audit",
    "audit_exact",
    "constraint_checks",
    "constraint_forms",
    "ranking_key",
    "violated_records",
    "violation_dict",
]
