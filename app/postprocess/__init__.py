"""QOPT postprocess — the honesty layer (SPEC section 3 stage 5, section 4.4,
section 6.2; QUBO_CORRECTNESS section 3 and section 4-L3).

Order of the algorithm (each step is a module):

1. ``decode``      — samples -> ``VariableMap.inverse`` -> IR assignments;
                     objective recomputed exactly from the IR, never energy.
2. ``feasibility`` — every ORIGINAL constraint audited exactly; feasible-first
                     pick (best true objective among feasible samples).
3. ``repair``      — family repairs on the top-K samples, accepted only after
                     the full audit; no penalty-escalation loop.
4. ranking fallback — least-violating by (count, magnitude, objective).
5. ``baseline``    — IR-space enumeration when small, else template baseline +
                     local search; audited before any swap-in.
6. ``reference``   — the exact classical reference the pipeline computed from
                     the IR before compiling: re-audited, voided when an
                     audited answer contradicts it, swapped in when strictly
                     better.
7. certificate     — "optimal" only by rule (a) or (b), rule (b) covering the
                     exact references (enumeration, knapsack DP, Held-Karp);
                     "optimal_milp" for a HiGHS proof, "bounded" for a
                     time-limited reference with a bound; ``certificate_hint``
                     is never read.
8. sense           — computed minimize-normalized, re-negated at this boundary.

Entry point::

    postprocess(ir, compiled, solve_result, *, template=None, data=None,
                budget_s, seed=None, settings=None, reference=None) -> PostprocessResult
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any, Optional

from app.attribution import NO_METHOD
from app.attribution import produced_by as produced_by_label
from app.ir.model import IR
from app.postprocess.baseline import (
    EXHAUSTIVE_METHOD,
    GENERIC_METHOD,
    BaselineResult,
    enumerate_ir_space,
    local_search,
    run_baseline,
)
from app.postprocess.decode import (
    Candidate,
    ObjectiveIndex,
    decode_samples,
    full_assignment,
    generic_domain,
    objective_of,
    resolve_snap,
)
from app.postprocess.feasibility import (
    audit,
    audit_exact,
    constraint_checks,
    ranking_key,
)
from app.postprocess.reference import (
    STATUS_ERROR,
    STATUS_INFEASIBLE,
    STATUS_PROVEN,
    STATUS_TIME_LIMIT,
    ReferenceResult,
    json_number,
    quality_block,
    run_reference,
)
from app.postprocess.repair import TOP_K, RepairOutcome, repair_candidate

SOURCE_SOLVER = "solver"
SOURCE_REPAIRED = "repaired_solver"
SOURCE_BASELINE = "classical_baseline"
SOURCE_REFERENCE = "exact_reference"

#: strict-improvement threshold for a baseline swap-in (minimize-normalized)
SWAP_IN_EPS = Fraction(1, 10**12)

#: a HiGHS run stopped by the clock is not reproducible (SPEC section 1): say so
RERUN_WARNING = (
    "the exact reference stopped at its time limit before proving optimality; its "
    "incumbent and bound depend on machine speed, so a rerun can report different figures"
)


@dataclass
class PostprocessResult:
    """Stage-5 output.  ``to_dict()`` is the JSON-ready shape the result
    object embeds: ``{solution, objective_value, kpis, quality, warnings,
    timings}``.  ``candidate`` / ``baseline`` / ``candidates`` are kept for
    audits and tests and are not serialized."""

    solution: dict[str, Any]
    objective_value: float
    kpis: dict[str, Any]
    quality: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, int] = field(default_factory=dict)
    candidate: Optional[Candidate] = field(default=None, repr=False, compare=False)
    baseline: Optional[BaselineResult] = field(default=None, repr=False, compare=False)
    candidates: list[Candidate] = field(default_factory=list, repr=False, compare=False)
    reference: Optional[ReferenceResult] = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "solution": copy.deepcopy(self.solution),
            "objective_value": self.objective_value,
            "kpis": copy.deepcopy(self.kpis),
            "quality": copy.deepcopy(self.quality),
            "warnings": list(self.warnings),
            "timings": dict(self.timings),
        }


def _report_sign(ir: IR) -> int:
    """-1 when the IR was normalized from a maximize problem, else +1."""
    return -1 if (ir.original_sense == "maximize" and ir.sense == "minimize") else 1


def _float(value: Optional[Fraction], sign: int = 1) -> Optional[float]:
    return None if value is None else float(sign * value)


def _worse_by(
    value: Optional[Fraction], against: Optional[Fraction], against_reported: Optional[float]
) -> tuple[Optional[float], Optional[float]]:
    """(gap, gap_pct): how much WORSE ``value`` is than ``against``.  Both are
    minimize-normalized, so a positive gap means worse in either sense and 0
    means equal; the relative form divides by ``|against|`` in the reported
    sense when that exceeds 1e-9."""
    if value is None or against is None:
        return None, None
    gap = float(value - against)
    pct = None
    if against_reported is not None and abs(against_reported) > 1e-9:
        pct = 100.0 * gap / abs(against_reported)
    return json_number(gap), json_number(pct)


def _void_reference(ref: ReferenceResult, why: str, warnings: list[str]) -> ReferenceResult:
    warnings.append(f"exact reference discarded: {why}")
    return replace(
        ref, status=STATUS_ERROR, assignments=None, objective=None, bound=None,
        reason=f"discarded: {why}",
    )


def _check_reference(
    ir: IR,
    reference: ReferenceResult,
    snap: int,
    best_known: Optional[Fraction],
    warnings: list[str],
) -> tuple[ReferenceResult, Optional[Fraction]]:
    """Re-audit the reference with this call's snapping rule, like every
    baseline and repair, and void it when an audited answer contradicts it.
    Returns (the reference as reported, its usable objective or None).
    ``best_known`` is the best audited-feasible objective already in hand."""
    ref = replace(reference, warnings=list(reference.warnings))
    warnings.extend(ref.warnings)
    if ref.snap_max_denom is not None and int(ref.snap_max_denom) != snap:
        return _void_reference(ref, "it was computed under a different coefficient-snapping rule", warnings), None
    objective: Optional[Fraction] = None
    if ref.assignments is not None and ref.objective is not None:
        if not audit_exact(ir, ref.assignments, snap)["feasible"]:
            return _void_reference(ref, "its answer did not re-pass the feasibility audit", warnings), None
        objective = objective_of(ir, ref.assignments, snap)
        if objective != ref.objective:
            return _void_reference(ref, "its objective did not recompute to the stated value", warnings), None
    if best_known is not None:
        if ref.status == STATUS_INFEASIBLE:
            return _void_reference(
                ref, "it reported the model infeasible, but an audited feasible answer exists", warnings
            ), None
        if ref.status == STATUS_PROVEN and objective is not None and best_known < objective - SWAP_IN_EPS:
            return _void_reference(ref, "an audited answer scored better than its proven optimum", warnings), None
        if ref.bound is not None and best_known < ref.bound - SWAP_IN_EPS:
            warnings.append("exact reference: its bound lies above an audited answer and was dropped")
            ref = replace(ref, bound=None)
    return ref, objective


def _domain(
    ir: IR,
    assignments: dict[str, Any],
    template: Any,
    data: Any,
    warnings: list[str],
    snap: int,
) -> dict[str, Any]:
    if template is not None and data is not None and not ir.integer_variables:
        try:
            out = template.decode(dict(assignments), data)
            if isinstance(out, dict):
                return out
            warnings.append("template decode returned a non-dict; generic listing used")
        except Exception as exc:  # decode is documented total; never sink the job
            warnings.append(f"template decode failed ({exc!r}); generic listing used")
    return generic_domain(ir, assignments, snap_max_denom=snap)


def _kpis(
    ir: IR,
    domain: dict[str, Any],
    assignments: dict[str, int],
    objective_value: float,
    template: Any,
    data: Any,
    warnings: list[str],
) -> dict[str, Any]:
    if template is not None and data is not None:
        try:
            out = template.kpis(domain, data)
            if isinstance(out, dict):
                return dict(out)
            warnings.append("template kpis returned a non-dict; generic KPIs used")
        except Exception as exc:
            warnings.append(f"template kpis failed ({exc!r}); generic KPIs used")
    out = {
        "objective_value": objective_value,
        # binaries only: an amount that happens to equal 1 is not a selection
        "n_selected": sum(
            1 for v in ir.variables if assignments.get(v.name) == 1
        ),
        "n_variables": len(ir.variables),
    }
    if ir.integer_variables:
        out["n_integer_variables"] = len(ir.integer_variables)
        out["total_amount"] = float(
            sum(
                (Fraction(assignments.get(v.name, 0)) for v in ir.integer_variables),
                Fraction(0),
            )
        )
    return out


def postprocess(
    ir: IR,
    compiled: Any,
    solve_result: Any,
    *,
    template: Any = None,
    data: Any = None,
    budget_s: float,
    seed: Optional[int] = None,
    settings: Any = None,
    reference: Optional[ReferenceResult] = None,
) -> PostprocessResult:
    """Decode -> audit -> repair -> rank -> baseline -> reference ->
    certificate -> sense.

    ``ir`` is the validated, minimize-normalized IR the model was compiled
    from; ``compiled`` the ``CompiledModel``; ``solve_result`` the
    ``SolveResult``.  ``template``/``data`` enable the domain decode, KPIs
    and the template baseline (generic listings otherwise).  ``reference``
    is the exact classical reference the pipeline ran on the same IR
    (``run_reference``); without one, nothing below changes except that the
    reference fields report "not run".
    """
    t0 = time.perf_counter()
    if settings is None:
        from app.config import get_settings

        settings = get_settings()
    snap = resolve_snap(compiled, settings)
    index = ObjectiveIndex(ir, snap)
    warnings: list[str] = []
    backend = str(getattr(solve_result, "backend", "") or "")

    # 1 + 2 — decode every sample and audit it against the original constraints
    candidates = decode_samples(compiled, ir, solve_result, snap_max_denom=snap)
    if not candidates:
        warnings.append("the solver returned no samples; only the classical baseline is available")

    chosen: Optional[Candidate] = None
    source = SOURCE_SOLVER
    placeholder = False  # no method produced an answer: the all-zero assignment
    repair_applied = False
    repair_log: list[Any] = []

    feasible = [c for c in candidates if c.feasible]
    if feasible:
        # feasible-first: the best TRUE objective among audited-feasible
        # samples; the solver's order only breaks exact ties (energy never
        # enters, so a corrupted energy cannot move the answer)
        chosen = min(feasible, key=lambda c: (c.objective, c.index))
    elif candidates:
        # 3 — family repairs on the top-K samples, each accepted only after
        # the full audit; the best-objective successful repair is returned
        successes: list[tuple[Fraction, int, RepairOutcome]] = []
        attempts: list[dict[str, Any]] = []
        for c in candidates[:TOP_K]:
            out = repair_candidate(ir, c.assignments, snap_max_denom=snap, template=template, index=index)
            attempts.append(
                {
                    "action": "repair_attempt",
                    "sample": c.index,
                    "success": out.success,
                    "violations_before": c.n_violations,
                    "violations_after": out.audit.get("n_violations", 0),
                    "message": (
                        f"sample {c.index}: repair {'succeeded' if out.success else 'rejected'} "
                        f"({c.n_violations} -> {out.audit.get('n_violations', 0)} violation(s))"
                    ),
                }
            )
            if out.success:
                successes.append((out.objective, c.index, out))
        if successes:
            successes.sort(key=lambda s: (s[0], s[1]))
            _, idx, out = successes[0]
            original = candidates[idx]
            chosen = Candidate(
                index=idx,
                assignments=dict(out.assignments),
                slack=dict(original.slack),
                objective=out.objective,
                energy=original.energy,
                occurrences=original.occurrences,
                bits=dict(original.bits),
            )
            audit_exact(ir, chosen.assignments, snap, into=chosen)
            source = SOURCE_REPAIRED
            repair_applied = True
            repair_log = [a for a in attempts if a["sample"] == idx] + list(out.log)
            warnings.append(
                "no solver sample passed the feasibility audit; sample "
                f"{idx} was repaired and re-passed the full audit"
            )
        else:
            # 4 — ranking fallback: least-violating by (count, magnitude,
            # objective) — never by energy; the job still succeeds, loudly
            chosen = min(candidates, key=lambda c: c.ranking_key)
            repair_log = attempts
            warnings.append(
                "no solver sample passed the feasibility audit and none could be repaired; "
                f"the least-violating sample is returned with {chosen.n_violations} violation(s)"
            )

    solver_feasible = bool(chosen is not None and chosen.feasible)
    # the QUBO path's own best feasible answer, before any swap-in: reported
    # as solver_objective so the benchmark stays visible whatever is returned
    solver_objective = chosen.objective if solver_feasible else None

    # 5 — classical baseline (always), audited before any swap-in
    base = run_baseline(
        ir,
        template=template,
        data=data,
        budget_s=budget_s,
        seed=seed,
        settings=settings,
        snap_max_denom=snap,
        index=index,
    )
    warnings.extend(base.warnings)

    if chosen is not None:
        final_assign = dict(chosen.assignments)
        final_obj = chosen.objective
        final_feasible = bool(chosen.feasible)
        final_violations = list(chosen.violations)
        if base.feasible and base.assignments is not None and base.objective is not None:
            if not final_feasible or base.objective < final_obj - SWAP_IN_EPS:
                reason = (
                    "the solver answer failed the feasibility audit"
                    if not final_feasible
                    else "it is strictly better on the true objective"
                )
                final_assign = dict(base.assignments)
                final_obj = base.objective
                final_feasible = True
                final_violations = []
                source = SOURCE_BASELINE
                repair_applied = False
                repair_log = list(repair_log) + [
                    {
                        "action": "classical_baseline_swap_in",
                        "message": f"classical baseline ({base.method}) replaced the solver answer: {reason}",
                    }
                ]
                warnings.append(
                    f"the classical baseline ({base.method}) replaced the solver answer because {reason}"
                )
    elif base.assignments is not None:
        final_assign = dict(base.assignments)
        final_obj = base.objective if base.objective is not None else objective_of(ir, final_assign, snap)
        final_feasible = bool(base.feasible)
        final_violations = list(base.violations)
        source = SOURCE_BASELINE
        warnings.append(f"the classical baseline ({base.method}) is the only available answer")
    else:
        final_assign = full_assignment(ir, {}, snap_max_denom=snap)
        aud = audit_exact(ir, final_assign, snap)
        final_obj = objective_of(ir, final_assign, snap)
        final_feasible = bool(aud["feasible"])
        final_violations = list(aud["violations"])
        source = SOURCE_SOLVER
        placeholder = True
        warnings.append("no solver sample and no baseline candidate; the all-zero assignment is reported")

    # 6 — the exact classical reference: audited like the baseline, voided when
    # an audited answer contradicts it, swapped in when strictly better (or when
    # the answer so far failed the audit).  A failure here never loses the
    # answer: everything is restored and the result is reported without it.
    ref: Optional[ReferenceResult] = None
    ref_objective: Optional[Fraction] = None
    if reference is not None:
        saved = (dict(final_assign), final_obj, final_feasible, list(final_violations),
                 source, placeholder, repair_applied, list(repair_log), len(warnings))
        try:
            known = [
                v for v in (
                    final_obj if final_feasible else None,
                    solver_objective,
                    base.objective if base.feasible else None,
                ) if v is not None
            ]
            ref, ref_objective = _check_reference(
                ir, reference, snap, min(known) if known else None, warnings
            )
            if ref_objective is not None and ref.assignments is not None and (
                not final_feasible or ref_objective < final_obj - SWAP_IN_EPS
            ):
                reason = (
                    "the returned answer failed the feasibility audit"
                    if not final_feasible
                    else "it is strictly better on the true objective"
                )
                final_assign = dict(ref.assignments)
                final_obj = ref_objective
                final_feasible = True
                final_violations = []
                source = SOURCE_REFERENCE
                placeholder = False
                repair_applied = False
                repair_log = list(repair_log) + [
                    {
                        "action": "exact_reference_swap_in",
                        "message": f"the exact classical reference ({ref.method}) replaced the returned answer: {reason}",
                    }
                ]
                warnings.append(
                    f"the exact classical reference ({ref.method}) replaced the returned answer because {reason}"
                )
            if ref.status == STATUS_TIME_LIMIT:
                warnings.append(RERUN_WARNING)
        except Exception as exc:  # noqa: BLE001 - the reference never sinks a job
            (final_assign, final_obj, final_feasible, final_violations,
             source, placeholder, repair_applied, repair_log, n_warnings) = saved
            del warnings[n_warnings:]
            why = f"the exact reference could not be applied ({type(exc).__name__})"
            ref = replace(reference, status=STATUS_ERROR, assignments=None, objective=None,
                          bound=None, reason=why, warnings=[])
            ref_objective = None
            warnings.append(f"{why}; the answer is reported without it")

    if not final_feasible:
        warnings.append(
            f"the returned answer violates {len(final_violations)} constraint(s); "
            "see solution.violations"
        )

    # 7 — certificate: rule (b) exhaustive IR-space confirmation, else rule (a)
    certificate = "heuristic"
    if base.exhaustive:
        if (
            base.optimal_objective is not None
            and final_feasible
            and final_obj == base.optimal_objective
        ):
            certificate = "optimal"
    elif (
        final_feasible
        and source == SOURCE_SOLVER
        and candidates
        and candidates[0].feasible
        and final_assign == candidates[0].assignments
        and backend == "exact"
        and bool((getattr(compiled, "verification", None) or {}).get("separation_certified", False))
    ):
        certificate = "optimal"
    # ... then the exact reference: rule (b) again for an exact-arithmetic proof
    # (enumeration, knapsack DP, Held-Karp), "optimal_milp" for a HiGHS proof,
    # "bounded" for a time-limited run that left a bound.  "heuristic" means
    # nothing certified or bounded the returned answer.
    if certificate == "heuristic" and final_feasible and ref is not None:
        if ref.status == STATUS_PROVEN and ref_objective is not None and final_obj == ref_objective:
            certificate = "optimal" if ref.exact_proof else "optimal_milp"
        elif ref.status == STATUS_TIME_LIMIT and ref.bound is not None:
            certificate = "bounded"

    # 8 — sense: re-negate at the reporting boundary
    sign = _report_sign(ir)
    objective_value = float(sign * final_obj)
    baseline_objective = _float(base.objective, sign) if base.feasible else None
    gap: Optional[float] = None
    gap_pct: Optional[float] = None
    if base.feasible and base.objective is not None:
        gap = float(base.objective - final_obj)  # positive = beat the baseline, both senses
        if baseline_objective is not None and abs(baseline_objective) > 1e-9:
            gap_pct = 100.0 * gap / abs(baseline_objective)
    optimal_objective = _float(base.optimal_objective, sign)
    if (
        optimal_objective is None
        and ref is not None
        and ref.exact_proof
        and ref.status == STATUS_PROVEN
        and ref_objective is not None
    ):
        # reserved for exact-arithmetic proofs: a HiGHS optimum stays in
        # quality.reference only
        optimal_objective = _float(ref_objective, sign)
    # the exact reference, in the original sense; every gap "positive = worse"
    ref_bound = ref.bound if ref is not None else None
    ref_reported = _float(ref_objective, sign)
    final_for_gap = final_obj if final_feasible else None
    gap_vs_exact, gap_vs_exact_pct = _worse_by(final_for_gap, ref_objective, ref_reported)
    optimality_gap_bound, optimality_gap_bound_pct = _worse_by(
        final_for_gap, ref_bound, _float(ref_bound, sign)
    )
    solver_gap_vs_exact, solver_gap_vs_exact_pct = _worse_by(solver_objective, ref_objective, ref_reported)
    # the QUBO path's own answer against the classical baseline, oriented like
    # the exact gaps (positive = worse): what a baseline swap-in cost the solver
    solver_gap_vs_baseline, solver_gap_vs_baseline_pct = _worse_by(
        solver_objective, base.objective if base.feasible else None, baseline_objective
    )

    domain = _domain(ir, final_assign, template, data, warnings, snap)
    kpis = _kpis(ir, domain, final_assign, objective_value, template, data, warnings)
    kpis["baseline_comparison"] = {
        "baseline_objective": baseline_objective,
        "solution_objective": objective_value,
        "improvement_pct": gap_pct,
    }
    quality = {
        "certificate": certificate,
        "baseline_method": base.method,
        "baseline_objective": baseline_objective,
        # how long the classical baseline took to find its answer (not the solver)
        "baseline_wall_ms": int(base.wall_ms),
        "gap_vs_baseline": gap,
        "gap_vs_baseline_pct": gap_pct,
        "optimal_objective": optimal_objective,
        "baseline_feasible": bool(base.feasible),
        "solver_feasible": solver_feasible,
        "reference": quality_block(ref if reference is not None else None, sign),
        "gap_vs_exact": gap_vs_exact,
        "gap_vs_exact_pct": gap_vs_exact_pct,
        "optimality_gap_bound": optimality_gap_bound,
        "optimality_gap_bound_pct": optimality_gap_bound_pct,
        "solver_objective": json_number(_float(solver_objective, sign)),
        "solver_gap_vs_exact": solver_gap_vs_exact,
        "solver_gap_vs_exact_pct": solver_gap_vs_exact_pct,
        "solver_gap_vs_baseline": solver_gap_vs_baseline,
        "solver_gap_vs_baseline_pct": solver_gap_vs_baseline_pct,
    }
    solution = {
        "domain": domain,
        # VALUES: 0/1 per binary, the decoded amount per bounded integer
        "assignments": {
            name: (float(v) if isinstance(v, Fraction) else v)
            for name, v in final_assign.items()
        },
        "source": source,
        # the readable name of the method that produced this answer; source
        # says which path it came from, solver.backend which backend ran
        "produced_by": NO_METHOD if placeholder else produced_by_label(
            source,
            backend=backend,
            baseline_method=base.method,
            reference_method=ref.method if ref is not None else None,
        ),
        "feasible": final_feasible,
        "violations": final_violations,
        # every original constraint with the lhs the answer achieves, in the
        # customer's own units (decoded amounts, never bits)
        "checks": constraint_checks(ir, final_assign, snap),
        "repair_applied": repair_applied,
        "repair_log": repair_log,
    }
    timings = {
        "baseline_wall_ms": int(base.wall_ms),
        "postprocess_wall_ms": int((time.perf_counter() - t0) * 1000),
    }
    return PostprocessResult(
        solution=solution,
        objective_value=objective_value,
        kpis=kpis,
        quality=quality,
        warnings=warnings,
        timings=timings,
        candidate=chosen,
        baseline=base,
        candidates=candidates,
        reference=ref,
    )


__all__ = [
    "EXHAUSTIVE_METHOD",
    "GENERIC_METHOD",
    "SOURCE_BASELINE",
    "SOURCE_REFERENCE",
    "SOURCE_REPAIRED",
    "SOURCE_SOLVER",
    "TOP_K",
    "BaselineResult",
    "Candidate",
    "ObjectiveIndex",
    "PostprocessResult",
    "ReferenceResult",
    "RepairOutcome",
    "audit",
    "audit_exact",
    "constraint_checks",
    "decode_samples",
    "enumerate_ir_space",
    "local_search",
    "postprocess",
    "ranking_key",
    "repair_candidate",
    "run_baseline",
    "run_reference",
]
