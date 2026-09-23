"""Private helpers shared by the five concrete templates.

Nothing here is part of the public template contract (SPEC section 4.6); the
public surface is the ``ProblemTemplate`` subclasses plus ``registry.py``.

Renderer number policy (SPEC section 3 stage 6, numeral post-check): every
number printed by a ``render_explanation`` must already be present in the KPI
or quality payload, rendered at 0-4 decimal places.  ``fmt_number`` therefore
prints integers (and integral floats) plainly and every other float at exactly
2 decimals, with no thousands separators and no exponent notation, so the
printed token equals the payload value formatted with ``f"{v:.0f}"`` or
``f"{v:.2f}"``.  Renderers never print the baseline method string (it may carry
digits such as ``2opt``) and describe non-numeric facts in words.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def coerce_data(model_cls: Type[M], data: Any) -> M:
    """Accept either an already-validated data-model instance or a raw dict.

    Raw dicts go through pydantic, so the SPEC section 4.5 limits raise the
    model's ``ValidationError`` exactly as the fast path does.
    """
    if isinstance(data, model_cls):
        return data
    return model_cls.model_validate(data)


def is_number(x: Any) -> bool:
    """True for finite ints/floats (bools excluded — they are not numerals)."""
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    if isinstance(x, float):
        return math.isfinite(x)
    return False


def fmt_number(x: Any) -> str:
    """Render a payload number the way the numeral post-check will find it."""
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    xf = float(x)
    if xf.is_integer():
        return f"{xf:.0f}"
    return f"{xf:.2f}"


def bit(assignments: dict, name: str) -> int:
    """Read one binary from an (possibly partial) assignment; missing => 0."""
    try:
        return 1 if int(assignments.get(name, 0)) == 1 else 0
    except (TypeError, ValueError):
        return 0


def join_names(names: list) -> str:
    """'A' / 'A and B' / 'A, B and C' — introduces no numerals."""
    items = [str(n) for n in names]
    if not items:
        return "none"
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


#: Set by the explainer on the domain it hands a template renderer: the
#: feasibility audit's verdict on the returned answer over EVERY IR constraint.
#: The template's own flags below only cover the template's own constraints,
#: so without this an answer that breaks a side constraint appended to a
#: template model (FORMULATOR_V4) but fits the capacity would be narrated as
#: having passed the audit while the server prepends its infeasibility notice.
AUDIT_FLAG = "audit_feasible"

#: Set by the explainer next to ``AUDIT_FLAG`` when the result says where the
#: returned answer came from (``solution.source``): an answer copied from the
#: classical baseline or the exact reference is then never narrated as
#: "matching" the method it was copied from (external audit finding H-16).
SOURCE_FLAG = "answer_source"


def answer_source(domain_solution: Any) -> Optional[str]:
    """The ``SOURCE_FLAG`` the explainer set on the domain, or None."""
    if isinstance(domain_solution, dict):
        value = domain_solution.get(SOURCE_FLAG)
        if isinstance(value, str):
            return value
    return None

#: Domain-solution keys whose ``False`` value means the returned answer breaks
#: one of the template's own IR constraints (tsp row/column one_hot, knapsack
#: capacity, portfolio exactly_k, scheduling per-task one_hot), plus
#: ``AUDIT_FLAG`` for the whole model.  Scheduling's ``n_conflicts`` is
#: deliberately absent: conflicts are soft objective penalties, not
#: constraints, so a conflicted schedule is still IR-feasible.
FEASIBILITY_FLAGS = (
    "valid_permutation",
    "valid_tour",
    "within_capacity",
    "meets_budget",
    "valid_assignment",
    AUDIT_FLAG,
)


def feasibility_verdict(
    domain_solution: Any,
    quality: Optional[dict] = None,
    *,
    unconstrained: bool = False,
) -> Optional[bool]:
    """Did the RETURNED answer satisfy every constraint?  True / False / None.

    Evidence is read from the decoded solution's own feasibility flags — they
    are recomputed from the returned assignment and, for all five templates,
    cover exactly that template's IR constraints.  ``quality`` adds one
    conclusive negative: when neither the solver candidate nor the classical
    baseline was feasible (``solver_feasible`` and ``baseline_feasible`` both
    false) no feasible answer can have been returned -- unless a feasible
    exact reference was in hand (``quality.reference.objective`` set), which
    is swapped in exactly then, so the two failures say nothing about the
    answer returned.

    Any evidence of infeasibility wins over evidence of feasibility, so the
    renderer can never upgrade a broken answer to "audit passed".  ``None``
    means "cannot tell from this payload" and must be narrated neutrally.
    """
    evidence: list[bool] = []
    if isinstance(domain_solution, dict):
        for key in FEASIBILITY_FLAGS:
            value = domain_solution.get(key)
            if isinstance(value, bool):
                evidence.append(value)
    if isinstance(quality, dict):
        solver_feasible = quality.get("solver_feasible")
        baseline_feasible = quality.get("baseline_feasible")
        reference = quality.get("reference")
        rescued = isinstance(reference, dict) and is_number(reference.get("objective"))
        if (
            isinstance(solver_feasible, bool)
            and isinstance(baseline_feasible, bool)
            and not solver_feasible
            and not baseline_feasible
            and not rescued
        ):
            evidence.append(False)
    if False in evidence:
        return False
    if evidence or unconstrained:
        return True
    return None


def _bounded_sentence(quality: dict, feasible: Optional[bool]) -> str:
    """``bounded``: the exact reference ran out of time but proved a bound;
    say how far the answer can be from the best, and never that it is best."""
    head = (
        "This result passed the feasibility audit, but optimality is not certified: "
        if feasible is True
        else "Optimality is not certified for this result: "
    )
    gap = quality.get("optimality_gap_bound")
    if is_number(gap):
        text = (
            head + "the exact reference ran out of time and proved only that no "
            f"solution is better than this one by more than {fmt_number(gap)}"
        )
        pct = quality.get("optimality_gap_bound_pct")
        if is_number(pct):
            text += f" ({fmt_number(pct)}%)"
        text += "."
    else:
        text = head + "the exact reference ran out of time before proving optimality."
    if feasible is None:
        text += (
            " See the feasibility audit in the result payload for whether every "
            "constraint is satisfied."
        )
    return text


def _reference_sentence(quality: dict, source: Optional[str]) -> Optional[str]:
    """How the QUBO path's own answer compares with the exact reference --
    only when a reference objective exists; the method string is not printed
    (renderer policy above)."""
    reference = quality.get("reference")
    if not (isinstance(reference, dict) and is_number(reference.get("objective"))):
        return None
    own = quality.get("solver_objective")
    short = quality.get("solver_gap_vs_exact")
    pct = quality.get("solver_gap_vs_exact_pct")
    if source == "exact_reference":
        text = (
            "The exact classical reference found a better solution than the QUBO "
            "path, so its solution is the one returned"
        )
        if is_number(own) and is_number(short):
            text += (
                f"; the QUBO path's own best feasible answer scored {fmt_number(own)}, "
                f"{fmt_number(short)} worse"
            )
            if is_number(pct):
                text += f" ({fmt_number(pct)}%)"
        elif own is None:
            text += "; the QUBO path found no feasible answer"
        return text + "."
    if is_number(own) and is_number(short) and short > 0:
        text = (
            f"The QUBO path's own best feasible answer scored {fmt_number(own)}, "
            f"{fmt_number(short)} short of the exact classical reference"
        )
        if is_number(pct):
            text += f" ({fmt_number(pct)}%)"
        return text + "."
    return None


def quality_sentences(
    quality: Optional[dict], feasible: Optional[bool] = None, source: Optional[str] = None
) -> list[str]:
    """Deterministic prose for the ``quality`` dict of SPEC section 4.4.

    Only documented keys are read (``certificate``, ``baseline_objective``,
    ``gap_vs_baseline``, ``optimal_objective``, ``solver_feasible``, the
    exact-reference fields); every number printed comes from that dict.
    ``gap_vs_baseline`` follows the SPEC invariant "positive means the
    returned solution beat the baseline" in both senses; the exact-reference
    gaps are "positive = worse".

    ``source`` is where the returned answer came from (``solution.source``,
    ``answer_source``): an answer copied from the classical baseline or the
    exact reference is said to be that method's own answer, never to "match"
    it (external audit finding H-16).  ``optimal_milp`` is described as the
    floating-point proof it is; ``bounded`` states the proven bound and never
    claims optimality.

    ``feasible`` is the audited outcome for the RETURNED answer (see
    ``feasibility_verdict``) and gates every feasibility and optimality claim
    (external audit finding H-15): the audit-passed clause is emitted only on
    ``True``; ``False`` states plainly that the answer is not feasible and
    suppresses the optimality claim, so the prose can never contradict the
    server-side infeasibility notice that ``app/llm/explainer.py`` prepends;
    ``None`` narrates the certificate without claiming either way.
    """
    if not isinstance(quality, dict) or not quality:
        return []
    out: list[str] = []
    certificate = quality.get("certificate")
    if feasible is False:
        # Never claim an audit pass or optimality for an answer that failed the
        # audit, whatever the certificate field says.
        out.append(
            "This answer is NOT feasible: it does not satisfy every constraint "
            "of the stated model, so it did not pass the feasibility audit and "
            "optimality is not certified. It is the best candidate found, "
            "offered as a starting point rather than a usable solution - see "
            "the violations list in the result payload."
        )
    elif certificate == "optimal" and feasible is True:
        out.append(
            "This result passed the feasibility audit and is certified optimal "
            "for the stated model: no better solution exists under these "
            "constraints."
        )
    elif certificate == "optimal":
        out.append(
            "This result is reported as certified optimal for the stated model; "
            "check the feasibility audit in the result payload before acting on it."
        )
    elif certificate == "heuristic" and feasible is True:
        out.append(
            "This result is a heuristic solution: it passed the feasibility "
            "audit, but optimality is not certified."
        )
    elif certificate == "heuristic":
        out.append(
            "This result is a heuristic solution: optimality is not certified. "
            "See the feasibility audit in the result payload for whether every "
            "constraint is satisfied."
        )
    elif certificate == "optimal_milp" and feasible is True:
        out.append(
            "This result passed the feasibility audit, and a mixed-integer "
            "programming solver (HiGHS) proved that no better solution exists under "
            "these constraints. That proof was computed in floating-point arithmetic, "
            "not exact arithmetic; the answer's feasibility and objective value were "
            "re-checked exactly."
        )
    elif certificate == "optimal_milp":
        out.append(
            "A mixed-integer programming solver (HiGHS) reports this result as optimal "
            "for the stated model, a floating-point proof rather than an exact one; "
            "check the feasibility audit in the result payload before acting on it."
        )
    elif certificate == "bounded":
        out.append(_bounded_sentence(quality, feasible))
    baseline = quality.get("baseline_objective")
    if is_number(baseline):
        out.append(
            "A classical baseline heuristic scored "
            f"{fmt_number(baseline)} on the same objective."
        )
        gap = quality.get("gap_vs_baseline")
        if is_number(gap):
            if gap > 0:
                out.append(
                    "The returned solution improves on that baseline by "
                    f"{fmt_number(gap)}."
                )
            elif gap == 0 and source == "classical_baseline":
                # the baseline's answer WAS returned: say so, never "matches"
                if quality.get("solver_feasible") is False:
                    out.append(
                        "The returned solution is the classical baseline's own answer: "
                        "the solver returned no feasible answer."
                    )
                else:
                    out.append(
                        "The returned solution is the classical baseline's own answer: "
                        "the solver's best answer scored worse, so it was replaced."
                    )
            elif gap == 0 and source == "exact_reference":
                out.append("The returned solution scored the same as the classical baseline.")
            elif gap == 0:
                out.append("The returned solution matches the classical baseline.")
            else:
                out.append(
                    f"The gap versus the baseline is {fmt_number(gap)}; the "
                    "classical baseline performed better on this run."
                )
    compared = _reference_sentence(quality, source)
    if compared:
        out.append(compared)
    optimal = quality.get("optimal_objective")
    if is_number(optimal) and certificate == "optimal" and feasible is not False:
        out.append(f"The certified optimal objective value is {fmt_number(optimal)}.")
    return out
