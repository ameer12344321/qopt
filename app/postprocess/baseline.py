"""Stage 5-5 — the classical honesty baseline (SPEC section 3 stage 5-5).

* ``n <= settings.exact_max_vars`` -> exhaustive enumeration **in IR space**
  (original variables, every original constraint checked directly — no slack,
  no penalties), numpy-vectorized with exact integer arithmetic (rationals are
  scaled by their lcm denominator; Python-int object arrays take over if the
  int64 range would overflow).  The result is the true optimum, independent
  of the compile, and licenses ``certificate = "optimal"`` (rule b).
  With bounded integers, ``n`` counts the ATOMS (binaries plus every declared
  bit width) and the enumeration walks the decoded AMOUNTS — the objective and
  every constraint are evaluated on ``lower + resolution · level``, built here
  from the IR's own declarations rather than from anything the compiler
  produced, so the baseline stays an independent check on the compile.
* otherwise ``template.baseline(data, budget, seed)`` followed by steepest-
  descent bit-flip local search that accepts only feasible improvements,
  under ``min(2 s, 20 % of the time budget)``; template-free problems use a
  multi-start feasibility-preserving local search seeded by
  ``numpy.random.default_rng(seed)``.

The baseline candidate is audited with the same full audit as every solver
sample before it may replace an answer — never assumed feasible.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Optional, Sequence

import numpy as np

from app.compiler.encodings import IntegerGroup
from app.compiler.penalties import integer_groups_for
from app.ir.model import IR
from app.postprocess.decode import (
    ObjectiveIndex,
    as_amount,
    as_bit,
    full_assignment,
    objective_of,
)
from app.postprocess.feasibility import audit_exact, constraint_forms
from app.postprocess.repair import repair_candidate

ZERO = Fraction(0)
INT64_SAFE = 2**62
GENERIC_METHOD = "multi_start_local_search"
EXHAUSTIVE_METHOD = "exhaustive"


@dataclass
class BaselineResult:
    assignments: Optional[dict[str, Any]]
    method: str
    objective: Optional[Fraction]  # minimize-normalized, exact; None when no candidate
    feasible: bool
    violations: list[dict[str, Any]] = field(default_factory=list)
    optimal_objective: Optional[Fraction] = None  # set only by the exhaustive path
    exhaustive: bool = False
    feasible_exists: Optional[bool] = None  # exhaustive path only
    n_feasible: Optional[int] = None
    local_search_moves: int = 0
    wall_ms: int = 0
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Exhaustive IR-space enumeration
# ---------------------------------------------------------------------------


def _all_states(n: int) -> np.ndarray:
    count = 1 << n
    if n == 0:
        return np.zeros((1, 0), dtype=np.uint8)
    idx = np.arange(count, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n, dtype=np.int64)) & 1).astype(np.uint8)


def _dtype_for(bound: int) -> Any:
    return np.int64 if bound < INT64_SAFE else object


def _scaled(values: list[Fraction]) -> tuple[list[int], int]:
    denom = 1
    for v in values:
        denom = math.lcm(denom, v.denominator)
    return [int(v * denom) for v in values], denom


def atom_count(ir: IR) -> int:
    """Free binaries the IR is defined over: binary variables plus every
    bounded integer's declared bit width.  This is what the exhaustive
    baseline's ``2**n`` is measured against."""
    return len(ir.variables) + sum(int(v.bits) for v in ir.integer_variables)


def _value_columns(
    ir: IR, groups: Sequence[IntegerGroup], states: np.ndarray
) -> tuple[dict[str, np.ndarray], int]:
    """Per-variable value column, scaled to integers by one shared factor.

    Returns ``({name: S·value over the rows}, S)``.  A binary contributes its
    own atom column (``S·0`` or ``S·1``); a bounded integer contributes
    ``S·(lower + resolution · Σ 2^j b_j)``, built from the declaration —
    the compiler's substitution is never consulted."""
    denominators = [1]
    for g in groups:
        denominators.append(Fraction(g.lower).denominator)
        denominators.append(g.resolution.denominator)
    scale = 1
    for d in denominators:
        scale = math.lcm(scale, int(d))

    columns: dict[str, np.ndarray] = {}
    col = 0
    for v in ir.variables:
        columns[v.name] = states[:, col].astype(np.int64) * scale
        col += 1
    for g in groups:
        raw = [int(g.resolution * scale) * (1 << j) for j in range(g.bits)]
        bound = sum(abs(w) for w in raw) + abs(int(Fraction(g.lower) * scale))
        wdtype = _dtype_for(bound)
        weights = np.array(raw, dtype=wdtype)
        block = states[:, col : col + g.bits]
        level_value = block.astype(wdtype) @ weights
        columns[g.name] = level_value + int(Fraction(g.lower) * scale)
        col += g.bits
    return columns, scale


def enumerate_ir_space(ir: IR, snap_max_denom: int) -> dict[str, Any]:
    """Every ``2**atom_count(ir)`` assignment, constraints checked exactly,
    objective exact.  Returns ``{assignments, objective, feasible_exists,
    n_feasible, n_states}`` (``assignments``/``objective`` are None when
    nothing is feasible).  ``assignments`` holds VALUES: 0/1 for a binary,
    the decoded amount for a bounded integer."""
    snap = int(snap_max_denom)
    groups = integer_groups_for(ir, snap)
    names = [v.name for v in ir.variables] + [g.name for g in groups]
    n = atom_count(ir)
    states = _all_states(n)
    n_states = states.shape[0]
    index = ObjectiveIndex(ir, snap)
    columns, scale = _value_columns(ir, groups, states)

    # --- objective: (M·S²)·f, every term an exact integer -------------------
    pos = {name: i for i, name in enumerate(names)}
    lin = [index.linear.get(nm, ZERO) for nm in names]
    sqr = [index.square.get(nm, ZERO) for nm in names]
    quad: list[tuple[str, str, Fraction]] = []
    for a, nbrs in index.adj.items():
        if a not in pos:
            continue
        for b, c in nbrs.items():
            if b in pos and pos[a] < pos[b]:
                quad.append((a, b, c))
    scaled, _ = _scaled(lin + sqr + [c for _, _, c in quad] + [index.constant])
    k = len(names)
    lin_int = scaled[:k]
    sqr_int = scaled[k : 2 * k]
    quad_int = scaled[2 * k : 2 * k + len(quad)]
    const_int = scaled[-1]
    # rigorous magnitude bound so int64 is used only when it provably cannot
    # overflow (object arrays of Python ints otherwise)
    max_col = max((int(np.max(np.abs(c))) for c in columns.values()), default=0)
    magnitude = (
        abs(const_int) * scale * scale
        + sum(abs(c) for c in lin_int) * scale * max_col
        + sum(abs(c) for c in sqr_int) * max_col * max_col
        + sum(abs(c) for c in quad_int) * max_col * max_col
    )
    dtype = _dtype_for(int(magnitude))
    obj = np.full(n_states, const_int * scale * scale, dtype=dtype)
    for name, c in zip(names, lin_int):
        if c:
            obj = obj + columns[name].astype(dtype) * (c * scale)
    for name, c in zip(names, sqr_int):
        if c:
            col = columns[name].astype(dtype)
            obj = obj + col * col * c
    for (a, b, _), c in zip(quad, quad_int):
        if c:
            obj = obj + columns[a].astype(dtype) * columns[b].astype(dtype) * c

    # --- constraints: (Mc·S)·lhs vs (Mc·S)·rhs ------------------------------
    mask = np.ones(n_states, dtype=bool)
    for form in constraint_forms(ir, snap):
        terms = [(name, coef) for name, coef in form.terms if name in pos]
        coefs, _ = _scaled([coef for _, coef in terms] + [form.rhs])
        a_int, rhs_int = coefs[:-1], coefs[-1]
        cdtype = _dtype_for(sum(abs(v) for v in coefs) * scale * 2)
        lhs = np.zeros(n_states, dtype=cdtype)
        for (name, _), c in zip(terms, a_int):
            if c:
                lhs = lhs + columns[name].astype(cdtype) * c
        rhs_scaled = rhs_int * scale
        if form.relation == "==":
            ok = lhs == rhs_scaled
        elif form.relation == "<=":
            ok = lhs <= rhs_scaled
        else:
            ok = lhs >= rhs_scaled
        mask &= np.asarray(ok, dtype=bool)

    n_feasible = int(mask.sum())
    if n_feasible == 0:
        return {
            "assignments": None,
            "objective": None,
            "feasible_exists": False,
            "n_feasible": 0,
            "n_states": int(n_states),
        }
    feasible_idx = np.flatnonzero(mask)
    best = int(feasible_idx[int(np.argmin(obj[feasible_idx]))])
    assignments: dict[str, Any] = {
        v.name: int(states[best, i]) for i, v in enumerate(ir.variables)
    }
    for g in groups:
        assignments[g.name] = Fraction(int(columns[g.name][best]), scale)
    return {
        "assignments": assignments,
        # exact recompute straight from the IR term lists on the decoded
        # amounts — never from the scaled integer objective used to search
        "objective": objective_of(ir, assignments, snap),
        "feasible_exists": True,
        "n_feasible": n_feasible,
        "n_states": int(n_states),
    }


# ---------------------------------------------------------------------------
# Local search (feasible-preserving steepest descent)
# ---------------------------------------------------------------------------


def local_search(
    ir: IR,
    assignments: dict[str, int],
    *,
    deadline: float,
    snap_max_denom: int,
    index: Optional[ObjectiveIndex] = None,
) -> tuple[dict[str, int], int]:
    """Steepest-descent local search that accepts a move only when the moved
    assignment passes every original constraint.  A start that is not feasible
    is returned unchanged.

    Neighbourhood: single binary flips, swaps inside one_hot / exactly_k
    groups, and — for a bounded integer — a single-bit toggle of its
    fixed-point level (the amount moves by ``± resolution · 2^j``, always
    staying inside the declared bounds, because the bounds are structural)."""
    snap = int(snap_max_denom)
    index = index if index is not None else ObjectiveIndex(ir, snap)
    forms = constraint_forms(ir, snap)
    assign = full_assignment(ir, assignments, snap_max_denom=snap)
    int_groups = {g.name: g for g in integer_groups_for(ir, snap)}

    def feasible(a: dict[str, Any]) -> bool:
        return all(f.violation(a) == 0 for f in forms)

    if not feasible(assign):
        return assign, 0
    groups = [
        [g for g in (c.group or []) if g in assign and not index.is_integer(g)]
        for c in ir.constraints
        if c.type in ("one_hot", "exactly_k")
    ]
    moves = 0
    while time.perf_counter() < deadline:
        # (delta, kind, a, b) — kind 0 flip, 1 swap, 2 integer level toggle
        improving: list[tuple[Fraction, int, str, Any]] = []
        for v in index.binary_names:
            d = index.delta_set(assign, v, 1 - as_bit(assign[v]))
            if d < 0:
                improving.append((d, 0, v, ""))
        for g in groups:
            on = [x for x in g if as_bit(assign.get(x))]
            off = [x for x in g if not as_bit(assign.get(x))]
            for a in on:
                for b in off:
                    d = index.delta_swap(assign, a, b)
                    if d < 0:
                        improving.append((d, 1, a, b))
        for name, grp in int_groups.items():
            level = grp.level_of(assign.get(name, grp.lower))
            for j in range(grp.bits):
                candidate = grp.decode_level(level ^ (1 << j))
                d = index.delta_value(assign, name, candidate)
                if d < 0:
                    improving.append((d, 2, name, candidate))
        if not improving:
            break
        improving.sort(key=lambda m: (m[0], m[1], m[2], str(m[3])))
        applied = False
        for _d, kind, a, b in improving:
            if time.perf_counter() >= deadline:
                break
            trial = dict(assign)
            if kind == 0:
                trial[a] = 1 - as_bit(trial[a])
            elif kind == 1:
                trial[a] = 0
                trial[b] = 1
            else:
                trial[a] = b
            if feasible(trial):
                assign = trial
                moves += 1
                applied = True
                break
        if not applied:
            break
    return assign, moves


def generic_multistart(
    ir: IR,
    *,
    deadline: float,
    seed: Optional[int],
    snap_max_denom: int,
    index: Optional[ObjectiveIndex] = None,
    n_starts: int = 8,
) -> Optional[dict[str, int]]:
    """Template-free baseline: all-zeros plus seeded random starts, each
    repaired to feasibility (family repairs, fully audited) then locally
    improved; the best feasible result wins.  None when no start is feasible."""
    snap = int(snap_max_denom)
    index = index if index is not None else ObjectiveIndex(ir, snap)
    names = index.binary_names
    int_groups = integer_groups_for(ir, snap)
    rng = np.random.default_rng(0 if seed is None else int(seed) % (2**32))
    # the all-zeros / all-lower-bounds start, then seeded random ones
    zero: dict[str, Any] = dict.fromkeys(names, 0)
    for g in int_groups:
        zero[g.name] = Fraction(g.lower)
    starts: list[dict[str, Any]] = [zero]
    for _ in range(max(0, n_starts - 1)):
        bits = rng.integers(0, 2, size=len(names)) if names else []
        start: dict[str, Any] = {nm: int(b) for nm, b in zip(names, bits)}
        for g in int_groups:
            start[g.name] = g.decode_level(int(rng.integers(0, g.levels)))
        starts.append(start)
    best: Optional[tuple[Fraction, dict[str, int]]] = None
    for k, start in enumerate(starts):
        if k > 0 and time.perf_counter() >= deadline:
            break
        out = repair_candidate(ir, start, snap_max_denom=snap, index=index)
        if not out.success:
            continue
        improved, _ = local_search(ir, out.assignments, deadline=deadline, snap_max_denom=snap, index=index)
        val = index.value(improved)
        if best is None or val < best[0]:
            best = (val, improved)
    return best[1] if best is not None else None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_baseline(
    ir: IR,
    *,
    template: Any = None,
    data: Any = None,
    budget_s: float,
    seed: Optional[int],
    settings: Any,
    snap_max_denom: int,
    index: Optional[ObjectiveIndex] = None,
) -> BaselineResult:
    """Compute the classical baseline for ``ir`` and audit it."""
    t0 = time.perf_counter()
    snap = int(snap_max_denom)
    index = index if index is not None else ObjectiveIndex(ir, snap)
    warnings: list[str] = []
    # bounded integers cost their declared bit width here too: the exhaustive
    # path enumerates atoms, not IR variables
    n = atom_count(ir)
    exact_max_vars = int(getattr(settings, "exact_max_vars", 18))

    if n <= exact_max_vars:
        enum = enumerate_ir_space(ir, snap)
        assignments = enum["assignments"]
        if assignments is None:
            warnings.append(
                "exhaustive enumeration of the original model found no assignment that "
                "satisfies every constraint: the stated constraints are contradictory"
            )
        result = BaselineResult(
            assignments=assignments,
            method=EXHAUSTIVE_METHOD,
            objective=enum["objective"],
            feasible=False,
            optimal_objective=enum["objective"],
            exhaustive=True,
            feasible_exists=enum["feasible_exists"],
            n_feasible=enum["n_feasible"],
            warnings=warnings,
        )
    else:
        budget = min(2.0, 0.2 * max(float(budget_s), 0.0))
        deadline = time.perf_counter() + budget
        assignments = None
        method = GENERIC_METHOD
        if template is not None and data is not None:
            try:
                raw, method = template.baseline(data, budget, seed)
                assignments = full_assignment(ir, raw, snap_max_denom=snap)
                method = str(method)
            except Exception as exc:  # the baseline must never sink the job
                warnings.append(f"template baseline failed ({exc!r}); using the generic local search")
                assignments = None
                method = GENERIC_METHOD
        moves = 0
        if assignments is not None:
            # the template's word is never taken: the same full audit as every
            # solver sample; an infeasible template baseline is reported and
            # the generic search takes over as the comparison point
            aud = audit_exact(ir, assignments, snap)
            if aud["feasible"]:
                assignments, moves = local_search(
                    ir, assignments, deadline=deadline, snap_max_denom=snap, index=index
                )
            else:
                warnings.append(
                    f"template baseline ({method}) failed the feasibility audit "
                    f"({aud['n_violations']} violation(s): "
                    f"{[v['label'] for v in aud['violations']]}); it was discarded and the "
                    "generic local search used instead"
                )
                assignments = None
        if assignments is None:
            assignments = generic_multistart(ir, deadline=deadline, seed=seed, snap_max_denom=snap, index=index)
            method = GENERIC_METHOD
            if assignments is None:
                warnings.append("the generic classical baseline found no feasible assignment")
        result = BaselineResult(
            assignments=assignments,
            method=method,
            objective=None,
            feasible=False,
            local_search_moves=moves,
            warnings=warnings,
        )

    if result.assignments is not None:
        # the same full audit as every solver sample — never assumed feasible
        aud = audit_exact(ir, result.assignments, snap)
        result.feasible = bool(aud["feasible"])
        result.violations = list(aud["violations"])
        result.objective = objective_of(ir, result.assignments, snap)
        if result.exhaustive and not result.feasible:  # cannot happen; belt and braces
            result.optimal_objective = None
            result.warnings.append("exhaustive optimum failed the feasibility audit; not certified")
    result.wall_ms = int((time.perf_counter() - t0) * 1000)
    return result


__all__ = [
    "EXHAUSTIVE_METHOD",
    "GENERIC_METHOD",
    "BaselineResult",
    "atom_count",
    "enumerate_ir_space",
    "generic_multistart",
    "local_search",
    "run_baseline",
]
