"""Stage 5-1 — decode (SPEC section 3 stage 5, QUBO_CORRECTNESS section 3).

Every solver sample is pushed through ``VariableMap.inverse`` (total over any
bit dict: slack bits are decoded for the audit trail only, unknown keys are
ignored, missing bits are 0) into an IR-level assignment.  The objective of
every candidate is recomputed **exactly from the IR** under the compiler's
``snap_fraction`` coefficient semantics; the sample energy is carried along
purely as provenance and is never read by any decision downstream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Mapping, Optional

from app.compiler import evaluate_ir_objective, snap_fraction
from app.compiler.penalties import value_of
from app.ir.model import IR

ZERO = Fraction(0)


def as_bit(value: Any) -> int:
    """Lenient 0/1 coercion (anything that is not exactly 1 reads as 0)."""
    try:
        return 1 if int(value) == 1 else 0
    except (TypeError, ValueError):
        return 0


def as_amount(value: Any, default: Fraction = ZERO) -> Fraction:
    """Exact value of a bounded-integer amount; ``default`` when absent."""
    if value is None:
        return default
    try:
        return value_of(value)
    except (TypeError, ValueError):
        return default


def resolve_snap(compiled: Any, settings: Any = None) -> int:
    """The decimal-snapping denominator shared with the compiler (the one
    coefficient-semantics rule): the compiled model's own value when present,
    else the settings value, else the compiler default."""
    snap = getattr(compiled, "snap_max_denom", None)
    if snap is None and settings is not None:
        snap = getattr(settings, "snap_max_denom", None)
    if snap is None:
        from app.config import get_settings

        snap = get_settings().snap_max_denom
    return int(snap)


class ObjectiveIndex:
    """Folded exact view of the IR objective for fast marginals.

    ``value`` agrees with ``app.compiler.evaluate_ir_objective`` on every
    assignment (both snap each term with the same rule, and addition of
    rationals is associative), while ``delta_set`` / ``delta_value`` give the
    exact objective change of a single move in O(degree) instead of O(terms).

    ``assignments`` are VALUES: 0/1 for a binary variable, the decoded amount
    for a bounded integer.  A quadratic self-pair folds into ``linear`` for a
    binary (``x² = x``) but is kept in ``square`` for a bounded integer, where
    ``y²`` is a genuine square.
    """

    def __init__(self, ir: IR, snap_max_denom: int) -> None:
        self.binary_names: list[str] = [v.name for v in ir.variables]
        self.integer_names: list[str] = [v.name for v in ir.integer_variables]
        #: every IR variable, binary first — the local-search / repair domain
        self.names: list[str] = self.binary_names + self.integer_names
        self._integer: set[str] = set(self.integer_names)
        self.constant: Fraction = snap_fraction(ir.objective.constant, snap_max_denom)
        self.linear: dict[str, Fraction] = {}
        self.square: dict[str, Fraction] = {}
        self.adj: dict[str, dict[str, Fraction]] = {n: {} for n in self.names}
        for t in ir.objective.linear:
            c = snap_fraction(t.coef, snap_max_denom)
            self.linear[t.var] = self.linear.get(t.var, ZERO) + c
            self.adj.setdefault(t.var, {})
        for q in ir.objective.quadratic:
            c = snap_fraction(q.coef, snap_max_denom)
            if q.var_a == q.var_b:
                if q.var_a in self._integer:  # y*y is a real square
                    self.square[q.var_a] = self.square.get(q.var_a, ZERO) + c
                else:  # x*x == x on binaries
                    self.linear[q.var_a] = self.linear.get(q.var_a, ZERO) + c
                self.adj.setdefault(q.var_a, {})
                continue
            a = self.adj.setdefault(q.var_a, {})
            a[q.var_b] = a.get(q.var_b, ZERO) + c
            b = self.adj.setdefault(q.var_b, {})
            b[q.var_a] = b.get(q.var_a, ZERO) + c

    def is_integer(self, var: str) -> bool:
        return var in self._integer

    def value(self, assignments: Mapping[str, Any]) -> Fraction:
        total = self.constant
        for var, c in self.linear.items():
            v = as_amount(assignments.get(var, 0))
            if v:
                total += c * v
        for var, c in self.square.items():
            v = as_amount(assignments.get(var, 0))
            if v:
                total += c * v * v
        seen: set[tuple[str, str]] = set()
        for a, nbrs in self.adj.items():
            va = as_amount(assignments.get(a, 0))
            if not va:
                continue
            for b, c in nbrs.items():
                key = (a, b) if a < b else (b, a)
                if key in seen:
                    continue
                seen.add(key)
                vb = as_amount(assignments.get(b, 0))
                if vb:
                    total += c * va * vb
        return total

    def contribution(self, assignments: Mapping[str, Any], var: str) -> Fraction:
        """Objective change of turning a BINARY ``var`` on given the others."""
        total = self.linear.get(var, ZERO)
        for other, c in self.adj.get(var, {}).items():
            v = as_amount(assignments.get(other, 0))
            if v:
                total += c * v
        return total

    def delta_value(
        self, assignments: Mapping[str, Any], var: str, new_value: Any
    ) -> Fraction:
        """Exact objective change of moving ``var`` to ``new_value``.  Works
        for both kinds: ``Δ·(linear + Σ adj·v_other) + square·(new² − old²)``."""
        old = as_amount(assignments.get(var, 0))
        new = as_amount(new_value)
        if new == old:
            return ZERO
        delta = new - old
        total = self.linear.get(var, ZERO) * delta
        for other, c in self.adj.get(var, {}).items():
            v = as_amount(assignments.get(other, 0))
            if v:
                total += c * v * delta
        sq = self.square.get(var)
        if sq:
            total += sq * (new * new - old * old)
        return total

    def delta_set(self, assignments: Mapping[str, Any], var: str, value: int) -> Fraction:
        """Exact objective change of setting a BINARY ``var`` to ``value``
        (0 if no-op)."""
        return self.delta_value(assignments, var, 1 if value else 0)

    def delta_swap(self, assignments: Mapping[str, Any], off: str, on: str) -> Fraction:
        """Exact objective change of ``off: 1 -> 0`` then ``on: 0 -> 1``."""
        d1 = self.delta_set(assignments, off, 0)
        tmp = dict(assignments)
        tmp[off] = 0
        return d1 + self.delta_set(tmp, on, 1)


@dataclass
class Candidate:
    """One decoded solver sample."""

    index: int  # position in SolveResult.samples (solver-declared order)
    #: IR-level VALUES over every IR variable: 0/1 for a binary, the decoded
    #: amount for a bounded integer.  Never bits of a fixed-point encoding.
    assignments: dict[str, Any]
    slack: dict[str, int]  # decoded slack integers, audit trail only
    objective: Fraction  # TRUE IR objective (minimize-normalized), exact
    energy: float  # provenance only — never a decision input
    occurrences: int
    feasible: Optional[bool] = None
    violations: list[dict[str, Any]] = field(default_factory=list)
    n_violations: int = 0
    magnitude: Fraction = ZERO  # sum |violation| / max(1, |rhs|)
    bits: dict[str, int] = field(default_factory=dict, repr=False)

    @property
    def ranking_key(self) -> tuple[int, Fraction, Fraction, int]:
        """(violation_count, normalized magnitude, objective, order) — never energy."""
        return (self.n_violations, self.magnitude, self.objective, self.index)


def objective_of(ir: IR, assignments: Mapping[str, Any], snap_max_denom: int) -> Fraction:
    """The true IR objective, exact, under the shared snapping rule."""
    return evaluate_ir_objective(ir, assignments, snap_max_denom=snap_max_denom)


def full_assignment(
    ir: IR, assignments: Mapping[str, Any], *, snap_max_denom: Optional[int] = None
) -> dict[str, Any]:
    """Total VALUE dict over the IR variables in declaration order: binaries
    coerced to 0/1 (missing -> 0), bounded integers to their exact decoded
    amount (missing -> their lower bound, the encoding's all-zero point)."""
    out: dict[str, Any] = {
        v.name: as_bit(assignments.get(v.name, 0)) for v in ir.variables
    }
    if ir.integer_variables:
        snap = int(snap_max_denom) if snap_max_denom is not None else resolve_snap(None)
        for v in ir.integer_variables:
            out[v.name] = as_amount(
                assignments.get(v.name), default=snap_fraction(v.lower, snap)
            )
    return out


def decode_samples(
    compiled: Any,
    ir: IR,
    solve_result: Any,
    *,
    snap_max_denom: Optional[int] = None,
    audit_each: bool = True,
) -> list[Candidate]:
    """Decode every sample of a ``SolveResult`` (in the solver's declared
    order) into audited ``Candidate`` objects.  Energies are recorded but
    play no role: the objective is recomputed from the IR and feasibility is
    judged only against the original constraints."""
    from app.postprocess.feasibility import audit_exact

    snap = int(snap_max_denom) if snap_max_denom is not None else resolve_snap(compiled)
    vmap = compiled.variable_map
    out: list[Candidate] = []
    for idx, row in enumerate(getattr(solve_result, "samples", None) or []):
        bits = row[0]
        energy = row[1] if len(row) > 1 else math.nan
        occurrences = row[2] if len(row) > 2 else 1
        decoded = vmap.inverse(bits)
        # "values", not "assignments": bounded integers arrive as decoded
        # AMOUNTS, and every audit downstream reads them that way
        assignments = full_assignment(ir, decoded["values"], snap_max_denom=snap)
        slack = {str(k): int(v) for k, v in decoded.get("slack", {}).items()}
        try:
            energy_f = float(energy)
        except (TypeError, ValueError):
            energy_f = math.nan
        try:
            occ = int(occurrences)
        except (TypeError, ValueError):
            occ = 1
        cand = Candidate(
            index=idx,
            assignments=assignments,
            slack=slack,
            objective=objective_of(ir, assignments, snap),
            energy=energy_f,
            occurrences=occ,
            bits={str(k): as_bit(v) for k, v in dict(bits).items()},
        )
        if audit_each:
            audit_exact(ir, assignments, snap, into=cand)
        out.append(cand)
    return out


def generic_domain(
    ir: IR, assignments: Mapping[str, Any], *, snap_max_denom: Optional[int] = None
) -> dict[str, Any]:
    """Template-free domain listing shaped by ``ir.decode_spec.shape``.

    Bounded integers are listed separately under ``amounts`` — the decoded
    quantity per entity, which is the answer for that variable, not a bit
    pattern and not a membership flag."""
    full = full_assignment(ir, assignments, snap_max_denom=snap_max_denom)
    binaries = [v.name for v in ir.variables]
    amounts = {
        v.name: float(as_amount(full.get(v.name, 0))) for v in ir.integer_variables
    }
    shape = ir.decode_spec.shape
    if shape == "partition":
        out: dict[str, Any] = {
            "side_a": [n for n in binaries if as_bit(full[n]) == 0],
            "side_b": [n for n in binaries if as_bit(full[n]) == 1],
        }
    else:
        out = {"selected": [n for n in binaries if as_bit(full[n]) == 1]}
        labels = ir.decode_spec.labels or {}
        names = labels.get("names_by_var") if isinstance(labels, dict) else None
        if isinstance(names, dict):
            # a traced generic model knows which row each variable is
            out["selected_labels"] = [str(names.get(n, n)) for n in out["selected"]]
    if amounts:
        out["amounts"] = amounts
    out["assignments"] = {
        n: (float(v) if isinstance(v, Fraction) else v) for n, v in full.items()
    }
    return out


__all__ = [
    "Candidate",
    "ObjectiveIndex",
    "as_amount",
    "as_bit",
    "decode_samples",
    "full_assignment",
    "generic_domain",
    "objective_of",
    "resolve_snap",
]
