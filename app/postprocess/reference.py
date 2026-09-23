"""The exact classical reference (SPEC section 3 stage 5).

Every job also solves the model it is about to compile with an exact
classical method -- to measure the QUBO path and to bound the answer, not to
stand in for it silently.  The input is the validated, minimize-normalized
IR, never the compiled QUBO, so the reference is a route from the model that
is independent of the compiler.

Methods, in order of preference:

a. ``exhaustive`` -- the IR-space enumeration the classical baseline already
   runs (``enumerate_ir_space``), whenever ``atom_count(ir) <= exact_max_vars``;
b. ``knapsack_dp`` -- the knapsack template's model, dynamic programming;
c. ``held_karp`` -- the tsp template's model up to
   ``reference_held_karp_max_cities`` cities;
d. ``tsp_mtz_milp`` -- the tsp template's model as an MTZ MILP (HiGHS);
e. ``milp`` -- every other model, through the general IR -> MILP converter.

(b)-(d) run only when the IR is exactly the template's own IR: rebuilding the
template's model from the job's data gives the same variables, objective and
constraints.  A side constraint or an objective bonus appended to a template
model sends it to (e).

Every reference answer is re-checked in exact arithmetic before it is used or
reported: its values must lie in their domains (0/1, on the integer grid),
satisfy every original constraint (``ir_constraint_violations``), and its
objective is recomputed from the IR (``evaluate_ir_objective``); one that
fails is discarded with a warning.  (a)-(c) are exact-arithmetic proofs.  A
HiGHS optimum counts as proven only when that exact objective reaches
HiGHS's dual bound rounded up on the objective's integer lattice -- still a
floating-point solver's proof, which the certificate says (``optimal_milp``).

The reference never fails a job: a refusal is status ``skipped``, anything
unexpected status ``error``, each with a reason.  Reasons and warnings carry
no timings, so a proven reference reports identically on every run.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Optional

from app.compiler import evaluate_ir_objective, ir_constraint_violations
from app.compiler.penalties import integer_groups_for
from app.ir.model import IR
from app.ir.validate import expanded_variable_count, normalize_sense
from app.postprocess.baseline import EXHAUSTIVE_METHOD, atom_count, enumerate_ir_space
from app.postprocess.exact_dp import (
    HELD_KARP_METHOD,
    KNAPSACK_DP_METHOD,
    NotApplicable,
    held_karp,
    knapsack_dp,
    tsp_distances,
)
from app.postprocess.milp import (
    MILP_METHOD,
    TSP_MTZ_METHOD,
    MilpModel,
    build_ir_milp,
    build_tsp_mtz,
    solve_milp,
)

STATUS_PROVEN = "proven_optimal"
STATUS_TIME_LIMIT = "time_limit"
STATUS_INFEASIBLE = "infeasible"
STATUS_SKIPPED = "skipped"
STATUS_ERROR = "error"

#: the reference may use this share of the job's time limit, and of the time left
BUDGET_SHARE = 0.25
#: below this no method is started
MIN_BUDGET_S = 0.05
#: HiGHS is not started with less than this left after building its model
MIN_SOLVE_S = 0.01

EXACT_METHODS = (EXHAUSTIVE_METHOD, KNAPSACK_DP_METHOD, HELD_KARP_METHOD)
MILP_METHODS = (TSP_MTZ_METHOD, MILP_METHOD)
#: the IR fields that ARE the model; provenance and assumptions are not
MATH_FIELDS = ("variables", "integer_variables", "objective", "constraints", "sense", "original_sense")


@dataclass
class ReferenceResult:
    """One reference run.  ``objective`` and ``bound`` are minimize-normalized
    and exact; ``bound`` is a lower bound on the optimum (equal to
    ``objective`` when proven).  ``assignments`` holds IR values -- 0/1 per
    binary, the exact amount per bounded integer -- already re-checked."""

    method: Optional[str]
    status: str
    assignments: Optional[dict[str, Any]] = None
    objective: Optional[Fraction] = None
    bound: Optional[Fraction] = None
    exact_proof: bool = False
    time_s: float = 0.0
    reason: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    snap_max_denom: Optional[int] = None

    @property
    def proven(self) -> bool:
        return self.status == STATUS_PROVEN and self.objective is not None


def reference_budget(settings: Any, *, time_limit_s: float, remaining_s: float) -> float:
    """``min(reference_time_limit_s, 25 % of the job's time limit, 25 % of the
    time still left)``: the reference can never take the solver's budget."""
    return max(
        0.0,
        min(
            float(getattr(settings, "reference_time_limit_s", 0.0)),
            BUDGET_SHARE * float(time_limit_s),
            BUDGET_SHARE * max(float(remaining_s), 0.0),
        ),
    )


def run_reference(
    ir: IR,
    *,
    template: Any = None,
    data: Any = None,
    settings: Any,
    budget_s: float,
    snap_max_denom: Optional[int] = None,
) -> ReferenceResult:
    """Solve ``ir`` exactly within ``budget_s`` (see the module docstring).
    Never raises."""
    t0 = time.perf_counter()
    snap = int(snap_max_denom if snap_max_denom is not None else settings.snap_max_denom)
    attempt: dict[str, Optional[str]] = {"method": None}
    try:
        result = _run(ir, template, data, settings, float(budget_s), t0 + float(budget_s), snap, attempt)
    except Exception as exc:  # noqa: BLE001 - the reference never fails a job
        result = ReferenceResult(
            method=attempt["method"],
            status=STATUS_ERROR,
            reason=f"the exact reference failed ({type(exc).__name__})",
        )
    result.time_s = time.perf_counter() - t0
    result.snap_max_denom = snap
    return result


def _skipped(reason: str, method: Optional[str] = None) -> ReferenceResult:
    return ReferenceResult(method=method, status=STATUS_SKIPPED, reason=reason)


def _run(
    ir: IR,
    template: Any,
    data: Any,
    settings: Any,
    budget_s: float,
    deadline: float,
    snap: int,
    attempt: dict[str, Optional[str]],
) -> ReferenceResult:
    if float(getattr(settings, "reference_time_limit_s", 0.0)) <= 0:
        return _skipped("the exact reference is disabled on this deployment (reference_time_limit_s = 0)")
    if budget_s < MIN_BUDGET_S:
        return _skipped(f"less than {MIN_BUDGET_S} s of the job's time limit was available for it")
    max_vars = getattr(settings, "max_vars", None)
    if max_vars is not None and expanded_variable_count(ir) > int(max_vars):
        return _skipped("the model is larger than this deployment's max_vars, so it will not be compiled")

    # (a) exhaustive enumeration in IR space
    if atom_count(ir) <= int(getattr(settings, "exact_max_vars", 18)):
        attempt["method"] = EXHAUSTIVE_METHOD
        enum = enumerate_ir_space(ir, snap)
        if enum["assignments"] is None:
            return ReferenceResult(
                method=EXHAUSTIVE_METHOD,
                status=STATUS_INFEASIBLE,
                exact_proof=True,
                reason="exhaustive enumeration found no assignment that satisfies every constraint",
            )
        return _exact(ir, EXHAUSTIVE_METHOD, enum["assignments"], enum["objective"], snap)

    # (b)-(d) the template's own model
    kind = _template_kind(ir, template, data, deadline)
    if kind == "knapsack" and int(getattr(settings, "reference_dp_max_cells", 0)) > 0:
        attempt["method"] = KNAPSACK_DP_METHOD
        try:
            sol = knapsack_dp(ir, snap, max_cells=int(settings.reference_dp_max_cells))
        except NotApplicable:
            pass  # e.g. a capacity too fine-grained for the table: the MILP takes it
        else:
            return _exact(ir, KNAPSACK_DP_METHOD, sol.assignments, sol.objective, snap)
    max_columns = int(getattr(settings, "reference_milp_max_columns", 0))
    if kind == "tsp":
        n = len((ir.decode_spec.labels or {}).get("cities") or [])
        cap = int(getattr(settings, "reference_held_karp_max_cities", 0))
        if 3 <= n <= cap:
            attempt["method"] = HELD_KARP_METHOD
            try:
                sol = held_karp(ir, snap, max_cities=cap)
            except NotApplicable:
                pass  # the MTZ MILP below takes it
            else:
                return _exact(ir, HELD_KARP_METHOD, sol.assignments, sol.objective, snap)
        if max_columns <= 0:
            return _skipped("the MILP reference is disabled (reference_milp_max_columns = 0)", TSP_MTZ_METHOD)
        attempt["method"] = TSP_MTZ_METHOD
        try:
            model = build_tsp_mtz(*tsp_distances(ir, snap), max_columns=max_columns)
        except NotApplicable as exc:
            return _skipped(str(exc), TSP_MTZ_METHOD)
        return _milp(ir, model, deadline, snap)

    # (e) the general converter
    if max_columns <= 0:
        return _skipped("the MILP reference is disabled (reference_milp_max_columns = 0)", MILP_METHOD)
    attempt["method"] = MILP_METHOD
    try:
        model = build_ir_milp(ir, snap, max_columns=max_columns)
    except NotApplicable as exc:
        return _skipped(str(exc), MILP_METHOD)
    return _milp(ir, model, deadline, snap)


# ---------------------------------------------------------------------------
# is this the template's own model?
# ---------------------------------------------------------------------------


def _template_kind(ir: IR, template: Any, data: Any, deadline: float) -> Optional[str]:
    """``"knapsack"`` / ``"tsp"`` when the IR is exactly the template's own
    model, else None.  A cheap shape check first, so a model with appended
    side constraints is turned away before anything is rebuilt; then the
    template's model is rebuilt from the job's data and compared field by
    field (the rebuild of a very large tour can take seconds, hence the
    deadline)."""
    kind = getattr(template, "id", None)
    if template is None or data is None or kind not in ("knapsack", "tsp") or ir.problem_type != kind:
        return None
    if ir.integer_variables:
        return None
    if kind == "knapsack":
        if len(ir.constraints) != 1 or ir.objective.quadratic:
            return None
    else:
        n = len((ir.decode_spec.labels or {}).get("cities") or [])
        if n < 3 or len(ir.constraints) != 2 * n or ir.objective.linear:
            return None
    if time.perf_counter() >= deadline:
        return None
    try:
        rebuilt = normalize_sense(template.build_ir(data))
    except Exception:  # noqa: BLE001 - no fast path, the converter still runs
        return None
    if any(getattr(ir, f) != getattr(rebuilt, f) for f in MATH_FIELDS):
        return None
    return kind


# ---------------------------------------------------------------------------
# the exact re-check
# ---------------------------------------------------------------------------


def recheck(ir: IR, assignments: dict[str, Any], snap: int) -> tuple[Optional[Fraction], Optional[str]]:
    """(exact objective, None) when ``assignments`` is a valid answer to the
    IR, else (None, why): every binary 0 or 1, every bounded integer on its
    grid inside its bounds, every original constraint satisfied."""
    for v in ir.variables:
        if assignments.get(v.name) not in (0, 1):
            return None, f"{v.name} is not 0 or 1"
    for g in integer_groups_for(ir, snap):
        value = assignments.get(g.name)
        if not isinstance(value, (int, Fraction)) or not (g.lower <= value <= g.upper) or not g.represents(value):
            return None, f"{g.name} is not on its integer grid"
    violated = ir_constraint_violations(ir, assignments, snap_max_denom=snap)
    if violated:
        labels = ", ".join(str(v["label"]) for v in violated[:5])
        return None, f"it violates {len(violated)} constraint(s) ({labels})"
    return evaluate_ir_objective(ir, assignments, snap_max_denom=snap), None


def _discarded(method: str, why: str) -> ReferenceResult:
    reason = f"the {method} answer failed the exact re-check: {why}"
    return ReferenceResult(
        method=method,
        status=STATUS_ERROR,
        reason=reason,
        warnings=[f"exact reference discarded: {reason}"],
    )


def _exact(
    ir: IR, method: str, assignments: dict[str, Any], claimed: Fraction, snap: int
) -> ReferenceResult:
    """An exact-arithmetic method's optimum, re-checked."""
    objective, why = recheck(ir, assignments, snap)
    if objective is None:
        return _discarded(method, why or "invalid answer")
    if objective != claimed:
        return _discarded(method, "its stated optimum differs from the exact objective of its answer")
    return ReferenceResult(
        method=method,
        status=STATUS_PROVEN,
        assignments=dict(assignments),
        objective=objective,
        bound=objective,
        exact_proof=True,
    )


def _milp(ir: IR, model: MilpModel, deadline: float, snap: int) -> ReferenceResult:
    """Run HiGHS on ``model`` within what is left of the budget, then
    re-check its point exactly and test its optimality claim on the
    objective's integer lattice."""
    method = model.method
    left = deadline - time.perf_counter()
    if left < MIN_SOLVE_S:
        return _skipped("building the MILP used the time available for the reference", method)
    run = solve_milp(model, time_limit_s=left)
    if run.status == "infeasible":
        return ReferenceResult(
            method=method,
            status=STATUS_INFEASIBLE,
            reason="HiGHS reported that no assignment satisfies every constraint "
            "(a floating-point verdict, not an exact proof)",
        )
    if run.status == "error":
        return ReferenceResult(method=method, status=STATUS_ERROR, reason=f"HiGHS: {run.message[:200]}")
    if run.assignments is None:  # time limit before any incumbent: SciPy returns no bound either
        return ReferenceResult(
            method=method,
            status=STATUS_TIME_LIMIT,
            reason="HiGHS found no feasible assignment before the time limit",
        )
    objective, why = recheck(ir, run.assignments, snap)
    if objective is None:
        return _discarded(method, why or "invalid answer")
    scaled = (objective - model.offset) / model.unit
    if scaled.denominator != 1:
        return _discarded(method, "its objective is off the model's integer lattice")
    lattice = run.lattice_bound
    if run.status == "optimal":
        if lattice is None or lattice != scaled.numerator:
            return ReferenceResult(
                method=method,
                status=STATUS_ERROR,
                reason="HiGHS reported an optimum that its own dual bound, rounded up on the "
                "objective's integer lattice, does not confirm",
            )
        return ReferenceResult(
            method=method,
            status=STATUS_PROVEN,
            assignments=dict(run.assignments),
            objective=objective,
            bound=objective,
        )
    # time limit with an incumbent: a bound only when HiGHS gave a finite one
    # that its own incumbent does not contradict
    result = ReferenceResult(
        method=method,
        status=STATUS_TIME_LIMIT,
        assignments=dict(run.assignments),
        objective=objective,
        reason="HiGHS stopped at the time limit before proving optimality",
    )
    if lattice is not None:
        if lattice <= scaled.numerator:
            result.bound = model.unit * lattice + model.offset
        else:
            result.warnings.append(
                "exact reference: HiGHS's bound lies above its own incumbent and was discarded"
            )
    return result


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------


def json_number(value: Any) -> Optional[float]:
    """A finite float for the result JSON, else None (the result endpoint
    renders with ``allow_nan=False``)."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


#: the block reported when no reference was handed to postprocess
NOT_RUN_BLOCK: dict[str, Any] = {
    "method": None,
    "status": STATUS_SKIPPED,
    "objective": None,
    "bound": None,
    "time_s": None,
    "reason": "no exact reference was run for this result",
}


def quality_block(ref: Optional[ReferenceResult], sign: int) -> dict[str, Any]:
    """``quality.reference`` in the ORIGINAL sense (``sign`` is -1 for a
    maximize problem): objective and bound re-negated, JSON-safe."""
    if ref is None:
        return dict(NOT_RUN_BLOCK)
    return {
        "method": ref.method,
        "status": ref.status,
        "objective": None if ref.objective is None else json_number(sign * ref.objective),
        "bound": None if ref.bound is None else json_number(sign * ref.bound),
        "time_s": json_number(round(float(ref.time_s), 4)),
        "reason": ref.reason,
    }


__all__ = [
    "EXACT_METHODS",
    "MILP_METHODS",
    "MIN_BUDGET_S",
    "NOT_RUN_BLOCK",
    "STATUS_ERROR",
    "STATUS_INFEASIBLE",
    "STATUS_PROVEN",
    "STATUS_SKIPPED",
    "STATUS_TIME_LIMIT",
    "ReferenceResult",
    "json_number",
    "quality_block",
    "recheck",
    "reference_budget",
    "run_reference",
]
