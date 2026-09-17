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
6. certificate     — "optimal" only by rule (a) or (b); ``certificate_hint``
                     is never read.
7. sense           — computed minimize-normalized, re-negated at this boundary.

Entry point::

    postprocess(ir, compiled, solve_result, *, template=None, data=None,
                budget_s, seed=None, settings=None) -> PostprocessResult
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Optional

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
from app.postprocess.repair import TOP_K, RepairOutcome, repair_candidate

SOURCE_SOLVER = "solver"
SOURCE_REPAIRED = "repaired_solver"
SOURCE_BASELINE = "classical_baseline"

#: strict-improvement threshold for a baseline swap-in (minimize-normalized)
SWAP_IN_EPS = Fraction(1, 10**12)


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
) -> PostprocessResult:
    """Decode -> audit -> repair -> rank -> baseline -> certificate -> sense.

    ``ir`` is the validated, minimize-normalized IR the model was compiled
    from; ``compiled`` the ``CompiledModel``; ``solve_result`` the
    ``SolveResult``.  ``template``/``data`` enable the domain decode, KPIs
    and the template baseline (generic listings otherwise).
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
        warnings.append("no solver sample and no baseline candidate; the all-zero assignment is reported")

    if not final_feasible:
        warnings.append(
            f"the returned answer violates {len(final_violations)} constraint(s); "
            "see solution.violations"
        )

    # 6 — certificate: rule (b) exhaustive IR-space confirmation, else rule (a)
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

    # 7 — sense: re-negate at the reporting boundary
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
        "gap_vs_baseline": gap,
        "gap_vs_baseline_pct": gap_pct,
        "optimal_objective": optimal_objective,
        "baseline_feasible": bool(base.feasible),
        "solver_feasible": solver_feasible,
    }
    solution = {
        "domain": domain,
        # VALUES: 0/1 per binary, the decoded amount per bounded integer
        "assignments": {
            name: (float(v) if isinstance(v, Fraction) else v)
            for name, v in final_assign.items()
        },
        "source": source,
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
    )


__all__ = [
    "EXHAUSTIVE_METHOD",
    "GENERIC_METHOD",
    "SOURCE_BASELINE",
    "SOURCE_REPAIRED",
    "SOURCE_SOLVER",
    "TOP_K",
    "BaselineResult",
    "Candidate",
    "ObjectiveIndex",
    "PostprocessResult",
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
]
