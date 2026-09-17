"""Penalty math on the INTEGER-SCALED constraint form
(QUBO_CORRECTNESS Phases 1, 3, 4 — rationalization, fixed-point substitution,
canonicalization, decimal snapping, UB/LB sign-sums, M_c, separation
certificates, the equality reachability precheck).

Every number in this module is a ``fractions.Fraction`` or a Python ``int``.
No float arithmetic happens here; floats are only *read* (losslessly — every
finite float is a dyadic rational) and compared for the snap round-trip test.

Semantics fixed here and shared with postprocess through ``snap_fraction``:
a float coefficient denotes the rational returned by ``snap_fraction`` —
``0.1`` means ``1/10`` when that rational renders back to the identical
float; failing that, the float is re-read at the decimal precision binary64
carries faithfully (``FLOAT_FAITHFUL_DIGITS``, 15 significant digits) and
``4.2700000000000005`` means ``427/100`` when that reading is a terminating
decimal on the snapping grid; otherwise the exact dyadic value of the float.
``0.1 + 0.2 <= 0.3`` is therefore feasible everywhere in the pipeline, and a
coefficient carrying float representation noise means the decimal it was
meant to be.

Bounded integers (v1.1): every IR variable is mapped to an ``AffineForm``
over the compiled ATOMS — a binary ``x`` to ``{x: 1}``, a bounded integer
``y`` to ``lower + Σ_j resolution·2^j · b_j``.  Objective and constraint terms
are substituted through those forms before anything else happens, so the rest
of the compiler sees an ordinary binary quadratic model: a quadratic function
of an affine function of binaries is still a QUBO.  Bounds are carried by the
encoding and never appear as a penalty.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from typing import Any, Mapping, Optional, Sequence

from app.compiler.encodings import (
    IntegerGroup,
    integer_bit_name,
    slack_bit_count,
    slack_weights,
)
from app.config import Settings
from app.errors import CompileError
from app.ir.model import IR, Constraint, LinearTerm

INFEASIBLE_CONSTRAINT = "INFEASIBLE_CONSTRAINT"
UNREACHABLE_EQUALITY = "UNREACHABLE_EQUALITY"
DYNAMIC_RANGE_WARN_THRESHOLD = Fraction(10**6)

#: Widest scaled lhs range the equality reachability DP will search.  The DP
#: is O(n · span) bit-shifts over a ``span``-bit Python int, so a million is
#: milliseconds; above it the check is skipped and recorded as "skipped"
#: rather than guessed (a skipped check never blocks a compile).
REACHABILITY_MAX_SPAN = 1 << 20

ZERO = Fraction(0)
ONE = Fraction(1)


# ---------------------------------------------------------------------------
# Phase 1 — exact rationalization + decimal snapping
# ---------------------------------------------------------------------------


def exact_fraction(value: Any) -> Fraction:
    """Lossless conversion of a finite float / int / Fraction to Fraction."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        return Fraction(int(value))
    if isinstance(value, int):
        return Fraction(value)
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"non-finite number {value!r} cannot be rationalized")
    return Fraction(f)


#: Decimal digits IEEE binary64 carries faithfully (C ``DBL_DIG``; IEEE
#: 754-2008 section 5.12.2): every decimal of at most this many significant
#: digits survives a decimal -> binary64 -> decimal round trip, and no longer
#: decimal does in general.  Digits beyond the 15th in a float literal are
#: therefore representation noise — ``4.2700000000000005`` is what ``4.27``
#: looks like after one float64 operation or a pandas / ``json.dumps`` round
#: trip — not information a customer could have carried through a float.
#: Derived from the platform float type, never a hardcoded decimal count.
FLOAT_FAITHFUL_DIGITS: int = sys.float_info.dig


def faithful_float(value: float) -> float:
    """``value`` re-read at binary64's faithful decimal precision: the float
    nearest the ``FLOAT_FAITHFUL_DIGITS``-significant-digit decimal that
    ``value`` rounds to.  The identity for every float that IS the nearest
    double of a decimal with at most that many digits — all clean data."""
    return float(f"{float(value):.{FLOAT_FAITHFUL_DIGITS}g}")


def _is_terminating_decimal(denominator: int) -> bool:
    """True when ``1/denominator`` has a finite decimal expansion (2^a·5^b)."""
    while denominator % 2 == 0:
        denominator //= 2
    while denominator % 5 == 0:
        denominator //= 5
    return denominator == 1


@lru_cache(maxsize=65536)
def _denoise(value: float, snap_max_denom: int) -> Optional[Fraction]:
    """Rule (2) of ``snap_fraction``: the terminating decimal on the snapping
    grid that ``value`` denotes once float representation noise is stripped,
    or ``None`` when there is none.

    The float is re-read at ``FLOAT_FAITHFUL_DIGITS`` significant digits and
    rule (1) — the exact round-trip test — is applied to that reading.  Only
    a terminating decimal with denominator <= ``snap_max_denom`` is accepted:
    a non-terminating rational such as 1/3 has no faithful-precision
    rendering that identifies it, so a match there could only be accidental
    (0.24 % of full-precision random doubles matched SOME fraction of
    denominator <= 1e6 without this guard; ~1e-8 with it).  A value whose
    faithful reading is itself — every clean decimal, and every value that
    genuinely carries more digits than the grid, e.g. ``0.1234567`` — is left
    alone here, so it still fails snapping honestly instead of being rounded
    into compliance.  The alteration is bounded by half a unit in the 15th
    significant digit (about 5e-15 relative): below what any float64 literal
    can carry, and many orders of magnitude below the optimality tolerances
    this service certifies (``verification.optimality_tolerance``, ~1e-10 on
    a 64-node model).  Cached because postprocess re-reads every coefficient
    per candidate."""
    faithful = faithful_float(value)
    if faithful == value:
        return None
    exact = Fraction(faithful)
    if exact.denominator == 1:
        rational = exact
    else:
        candidate = exact.limit_denominator(snap_max_denom)
        if candidate == exact:
            rational = exact
        elif float(candidate) == faithful:
            rational = candidate
        else:
            return None
    if rational.denominator > snap_max_denom or not _is_terminating_decimal(rational.denominator):
        return None
    return rational


def _snap(value: Any, snap_max_denom: Optional[int]) -> tuple[Fraction, bool]:
    """Phase 3 decimal snapping.  Returns ``(rational, snapped)``.

    (1) ``Fraction(value).limit_denominator(snap_max_denom)`` is accepted when
    it renders back to the *identical* float — snapping recognizes that
    ``0.1`` meant ``1/10``.  (2) Failing that, the float is re-read at the
    precision binary64 carries faithfully and (1) is applied to that reading
    (``_denoise``) — snapping recognizes that ``4.2700000000000005`` meant
    ``427/100``.  (3) Otherwise the exact dyadic value of the float, so a
    coefficient finer than the grid is never silently rounded.  An exact
    ``Fraction`` input has no float noise to strip and skips (2)."""
    exact = exact_fraction(value)
    if exact.denominator == 1 or not snap_max_denom or int(snap_max_denom) < 1:
        return exact, False
    n = int(snap_max_denom)
    candidate = exact.limit_denominator(n)
    if candidate == exact:
        return exact, False
    if float(candidate) == float(exact):
        return candidate, True
    if not isinstance(value, Fraction):
        denoised = _denoise(float(exact), n)
        if denoised is not None:
            return denoised, True
    return exact, False


def snap_fraction(value: Any, snap_max_denom: int) -> Fraction:
    """The rational a float coefficient denotes (shared with postprocess):
    ``Fraction(value).limit_denominator(snap_max_denom)`` when that snapped
    rational round-trips to the identical float; else the terminating decimal
    it round-trips to once float representation noise is stripped (see
    ``_denoise``); else ``Fraction(value)``."""
    return _snap(value, snap_max_denom)[0]


# ---------------------------------------------------------------------------
# Coefficient precision diagnostics — WHICH coefficients are off the grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnsnappableCoefficient:
    """An IR coefficient that carries more decimal precision than the snapping
    grid even after representation noise is stripped, named the way
    ``lint_ir`` names things so a customer can find it in ``formulation.ir``."""

    path: str  # "objective.quadratic[17].coef", "constraints[2].rhs", ...
    identifier: str  # "x_3" | "(x_3, x_7)" | "constant" | "rhs"
    value: float  # the literal as submitted
    decimal_places: int  # digits after the point at faithful precision

    def describe(self) -> str:
        places = (
            "1 decimal place" if self.decimal_places == 1 else f"{self.decimal_places} decimal places"
        )
        return f"{self.path} {self.identifier} = {self.value!r} ({places})"


def decimal_places_needed(value: float) -> int:
    """Digits after the decimal point of ``value`` read at faithful precision
    (0 for an integer-valued float, up to 15 for a full-precision double)."""
    digits = Decimal(f"{float(value):.{FLOAT_FAITHFUL_DIGITS}g}").normalize()
    return max(0, -int(digits.as_tuple().exponent))


def grid_decimal_places(snap_max_denom: int) -> Optional[int]:
    """Decimal places the snapping grid admits when ``snap_max_denom`` is a
    power of ten (the documented default ``10**6`` -> 6), else ``None``."""
    n = int(snap_max_denom)
    if n < 1:
        return None
    places = len(str(n)) - 1
    return places if n == 10**places else None


def describe_grid(snap_max_denom: int) -> str:
    n = int(snap_max_denom)
    places = grid_decimal_places(n)
    if places is None:
        return f"QOPT_SNAP_MAX_DENOM={n}: denominators up to {n}"
    return f"QOPT_SNAP_MAX_DENOM={n}: at most {places} decimal places"


def is_snappable(value: Any, snap_max_denom: int) -> bool:
    """True when ``value`` denotes a rational on the snapping grid."""
    return snap_fraction(value, snap_max_denom).denominator <= int(snap_max_denom)


def _collect_unsnappable(
    out: list[UnsnappableCoefficient], path: str, identifier: str, value: Any, snap_max_denom: int
) -> None:
    if value is None or is_snappable(value, snap_max_denom):
        return
    out.append(
        UnsnappableCoefficient(path, identifier, float(value), decimal_places_needed(float(value)))
    )


def unsnappable_objective_coefficients(ir: IR, snap_max_denom: int) -> list[UnsnappableCoefficient]:
    """Every objective coefficient, as written (before folding), that is not
    on the snapping grid once representation noise is stripped — the
    coefficients that make the objective's granularity unprovable."""
    out: list[UnsnappableCoefficient] = []
    for i, t in enumerate(ir.objective.linear):
        _collect_unsnappable(out, f"objective.linear[{i}].coef", t.var, t.coef, snap_max_denom)
    for i, q in enumerate(ir.objective.quadratic):
        _collect_unsnappable(
            out, f"objective.quadratic[{i}].coef", f"({q.var_a}, {q.var_b})", q.coef, snap_max_denom
        )
    _collect_unsnappable(out, "objective.constant", "constant", ir.objective.constant, snap_max_denom)
    return out


def unsnappable_constraint_coefficients(
    c: Constraint, position: int, snap_max_denom: int
) -> list[UnsnappableCoefficient]:
    """The terms and right-hand side of one constraint that are off the grid."""
    out: list[UnsnappableCoefficient] = []
    for j, t in enumerate(c.terms or []):
        _collect_unsnappable(out, f"constraints[{position}].terms[{j}].coef", t.var, t.coef, snap_max_denom)
    _collect_unsnappable(out, f"constraints[{position}].rhs", "rhs", c.rhs, snap_max_denom)
    return out


def describe_unsnappable(items: Sequence[UnsnappableCoefficient], limit: int = 8) -> str:
    """``path identifier = value (k decimal places); ...`` capped at ``limit``
    entries so a dense model cannot turn one warning into a page."""
    shown = "; ".join(item.describe() for item in items[:limit])
    rest = len(items) - limit
    return shown + (f"; and {rest} more" if rest > 0 else "")


def denoised_coefficients(ir: IR, snap_max_denom: int) -> list[tuple[str, float, Fraction]]:
    """``(path, literal, rational)`` for every coefficient rule (2) of
    ``snap_fraction`` read differently from its exact float value — the
    compile log's record of what representation noise was stripped."""
    n = int(snap_max_denom)
    out: list[tuple[str, float, Fraction]] = []

    def visit(path: str, value: Any) -> None:
        if value is None or isinstance(value, Fraction):
            return
        rational, snapped = _snap(value, n)
        if snapped and float(rational) != float(value):
            out.append((path, float(value), rational))

    for i, t in enumerate(ir.objective.linear):
        visit(f"objective.linear[{i}].coef", t.coef)
    for i, q in enumerate(ir.objective.quadratic):
        visit(f"objective.quadratic[{i}].coef", q.coef)
    visit("objective.constant", ir.objective.constant)
    for k, c in enumerate(ir.constraints):
        for j, t in enumerate(c.terms or []):
            visit(f"constraints[{k}].terms[{j}].coef", t.coef)
        visit(f"constraints[{k}].rhs", c.rhs)
        visit(f"constraints[{k}].penalty_hint", c.penalty_hint)
    for i, v in enumerate(ir.integer_variables):
        visit(f"integer_variables[{i}].lower", v.lower)
        visit(f"integer_variables[{i}].upper", v.upper)
    return out


# ---------------------------------------------------------------------------
# Phase 1b — bounded integers: atoms and affine forms
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AffineForm:
    """``constant + Σ coefficients[i]·b_i`` over ATOM indices (exact).

    A binary IR variable ``x`` at atom ``i`` is ``(0, {i: 1})``; a bounded
    integer ``y`` is ``(lower, {bit_j: resolution·2^j})``.  Products of two
    affine forms over binaries stay quadratic (``b² = b``), which is the whole
    reason a bounded integer costs no new machinery."""

    constant: Fraction
    coefficients: tuple[tuple[int, Fraction], ...]

    @staticmethod
    def atom(index: int) -> "AffineForm":
        return AffineForm(ZERO, ((int(index), ONE),))

    def scaled(self, factor: Fraction) -> "AffineForm":
        return AffineForm(
            self.constant * factor,
            tuple((i, c * factor) for i, c in self.coefficients),
        )

    def value(self, bits: Sequence[int]) -> Fraction:
        total = self.constant
        for i, c in self.coefficients:
            if bits[i]:
                total += c
        return total


def integer_groups_for(ir: IR, snap_max_denom: Optional[int]) -> list[IntegerGroup]:
    """One ``IntegerGroup`` per declared bounded integer, in IR order.
    Bounds go through ``snap_fraction`` like every other coefficient, so
    ``14.1`` means ``141/10`` here exactly as it does in a constraint."""
    return [
        IntegerGroup(
            name=v.name,
            bit_names=tuple(integer_bit_name(v.name, j) for j in range(int(v.bits))),
            lower=snap_fraction(v.lower, snap_max_denom),
            upper=snap_fraction(v.upper, snap_max_denom),
        )
        for v in ir.integer_variables
    ]


def atom_names(ir: IR, groups: Sequence[IntegerGroup]) -> list[str]:
    """Compiled atom order: binary IR variables, then every integer's bits."""
    names = [v.name for v in ir.variables]
    for g in groups:
        names.extend(g.bit_names)
    return names


def variable_forms(
    ir: IR, groups: Sequence[IntegerGroup]
) -> dict[str, AffineForm]:
    """IR variable name -> its ``AffineForm`` over atom indices."""
    forms: dict[str, AffineForm] = {}
    idx = 0
    for v in ir.variables:
        forms[v.name] = AffineForm.atom(idx)
        idx += 1
    for g in groups:
        r = g.resolution
        coefficients = []
        for j in range(g.bits):
            coefficients.append((idx, r * (1 << j)))
            idx += 1
        forms[g.name] = AffineForm(Fraction(g.lower), tuple(coefficients))
    return forms


def as_forms(index: Mapping[str, Any]) -> dict[str, AffineForm]:
    """Accept either a plain ``{name: atom index}`` map (the all-binary case,
    kept for callers and tests that predate bounded integers) or an already
    built ``{name: AffineForm}`` map."""
    out: dict[str, AffineForm] = {}
    for name, entry in index.items():
        out[name] = entry if isinstance(entry, AffineForm) else AffineForm.atom(int(entry))
    return out


def value_of(raw: Any) -> Fraction:
    """Exact value of one decoded variable: 0/1 for a binary, the decoded
    amount for a bounded integer.  ``None`` and missing read as 0."""
    if raw is None:
        return ZERO
    if isinstance(raw, Fraction):
        return raw
    if isinstance(raw, bool):
        return ONE if raw else ZERO
    if isinstance(raw, int):
        return Fraction(raw)
    return exact_fraction(raw)


@dataclass(frozen=True)
class RationalObjective:
    """Folded objective over IR variable indices (Phase 1) + Phase 4 bounds."""

    linear: dict[int, Fraction]  # index -> coef (folded, zeros dropped, sorted)
    quadratic: dict[tuple[int, int], Fraction]  # (i<j) -> coef
    constant: Fraction
    upper_bound: Fraction  # UB = Σ max(0, c)   (constant excluded)
    lower_bound: Fraction  # LB = Σ min(0, c)

    @property
    def objective_range(self) -> Fraction:
        return self.upper_bound - self.lower_bound

    def value(self, x: Sequence[int]) -> Fraction:
        total = self.constant
        for i, c in self.linear.items():
            if x[i]:
                total += c
        for (i, j), c in self.quadratic.items():
            if x[i] and x[j]:
                total += c
        return total


def _accumulate_product(
    fa: AffineForm,
    fb: AffineForm,
    coef: Fraction,
    linear: dict[int, Fraction],
    quadratic: dict[tuple[int, int], Fraction],
) -> Fraction:
    """Expand ``coef · fa · fb`` over atoms with ``b² = b`` and canonical
    ``(i < j)`` keys; returns the constant part and mutates the dicts.

    For two plain binaries this reproduces the pre-1.1 behaviour exactly:
    ``x·x`` folds into linear, ``x·y`` becomes one quadratic entry."""
    ca, cb = fa.constant, fb.constant
    constant = coef * ca * cb
    if cb != 0:
        for i, ai in fa.coefficients:
            linear[i] = linear.get(i, ZERO) + coef * ai * cb
    if ca != 0:
        for j, bj in fb.coefficients:
            linear[j] = linear.get(j, ZERO) + coef * ca * bj
    for i, ai in fa.coefficients:
        for j, bj in fb.coefficients:
            c = coef * ai * bj
            if c == 0:
                continue
            if i == j:  # b² = b
                linear[i] = linear.get(i, ZERO) + c
            else:
                key = (i, j) if i < j else (j, i)
                quadratic[key] = quadratic.get(key, ZERO) + c
    return constant


def rationalize_objective(
    ir: IR, index: Mapping[str, Any], snap_max_denom: Optional[int]
) -> RationalObjective:
    """Phase 1 on the objective: exact rationals (snapped), every variable
    substituted through its ``AffineForm``, duplicate linear terms folded,
    quadratic pairs canonicalized to ``(min, max)`` by atom index, self-pairs
    ``(a, a)`` folded into linear where the atoms coincide (``x² = x``), exact
    zeros dropped.  Then ``UB``/``LB`` sign-sums over the folded coefficients.

    ``index`` may be the plain ``{name: atom index}`` map of an all-binary
    model or a ``{name: AffineForm}`` map from ``variable_forms``."""
    forms = as_forms(index)
    linear: dict[int, Fraction] = {}
    quadratic: dict[tuple[int, int], Fraction] = {}
    constant = snap_fraction(ir.objective.constant, snap_max_denom)
    for t in ir.objective.linear:
        c = snap_fraction(t.coef, snap_max_denom)
        form = forms[t.var]
        constant += c * form.constant
        for i, a in form.coefficients:
            linear[i] = linear.get(i, ZERO) + c * a
    for q in ir.objective.quadratic:
        c = snap_fraction(q.coef, snap_max_denom)
        constant += _accumulate_product(
            forms[q.var_a], forms[q.var_b], c, linear, quadratic
        )
    linear = {i: c for i, c in sorted(linear.items()) if c != 0}
    quadratic = {k: c for k, c in sorted(quadratic.items()) if c != 0}
    coefs = list(linear.values()) + list(quadratic.values())
    ub = sum((c for c in coefs if c > 0), ZERO)
    lb = sum((c for c in coefs if c < 0), ZERO)
    return RationalObjective(linear, quadratic, constant, ub, lb)


# ---------------------------------------------------------------------------
# Exact view of the ORIGINAL constraints (feasibility ground truth)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExactConstraint:
    """One original IR constraint with exact rational coefficients and its
    original relation — no negation, no slack, no scaling.  This is the
    feasibility ground truth used by verification (V4/V6) and offered to
    postprocess so both sides agree on decimal data.

    ``lhs`` is evaluated on VALUES: 0/1 for a binary variable and the decoded
    AMOUNT for a bounded integer.  The audit therefore re-checks the
    constraint the customer stated (``x1 + x2 + x3 == 56``), never the
    bit-level model it was compiled into."""

    label: str
    type: str
    relation: str  # "==", "<=", ">="
    terms: tuple[tuple[str, Fraction], ...]
    rhs: Fraction
    #: extra constant on the lhs (never populated for original IR
    #: constraints; used by the atom-space view of an expanded constraint)
    offset: Fraction = ZERO

    def lhs(self, assignments: Mapping[str, Any]) -> Fraction:
        total = self.offset
        for name, coef in self.terms:
            v = value_of(assignments.get(name, 0))
            if v:
                total += coef * v
        return total

    def violation(self, assignments: Mapping[str, Any]) -> Fraction:
        """Non-negative deviation; 0 iff satisfied."""
        lhs = self.lhs(assignments)
        if self.relation == "==":
            return abs(lhs - self.rhs)
        if self.relation == "<=":
            return max(ZERO, lhs - self.rhs)
        return max(ZERO, self.rhs - lhs)

    def is_satisfied(self, assignments: Mapping[str, Any]) -> bool:
        return self.violation(assignments) == 0


def _fold_terms(
    terms: Sequence[LinearTerm], snap_max_denom: Optional[int]
) -> tuple[dict[str, Fraction], bool]:
    folded: dict[str, Fraction] = {}
    snapped = False
    for t in terms:
        fr, sn = _snap(t.coef, snap_max_denom)
        snapped = snapped or sn
        folded[t.var] = folded.get(t.var, ZERO) + fr
    return {name: v for name, v in folded.items() if v != 0}, snapped


def exact_constraint_forms(
    ir: IR, snap_max_denom: Optional[int]
) -> list[ExactConstraint]:
    """Every original IR constraint as an ``ExactConstraint`` (constraint order)."""
    forms: list[ExactConstraint] = []
    for c in ir.constraints:
        if c.type in ("one_hot", "exactly_k"):
            k = 1 if c.type == "one_hot" else int(c.k)
            forms.append(
                ExactConstraint(
                    c.label,
                    c.type,
                    "==",
                    tuple((name, ONE) for name in (c.group or [])),
                    Fraction(k),
                )
            )
            continue
        folded, _ = _fold_terms(c.terms or [], snap_max_denom)
        rhs = snap_fraction(c.rhs, snap_max_denom)
        relation = {"linear_eq": "==", "linear_le": "<=", "linear_ge": ">="}[c.type]
        forms.append(
            ExactConstraint(c.label, c.type, relation, tuple(folded.items()), rhs)
        )
    return forms


def atom_constraint_forms(
    ir: IR,
    variable_affine_forms: Mapping[str, AffineForm],
    compiled_atom_names: Sequence[str],
    snap_max_denom: Optional[int],
) -> list[ExactConstraint]:
    """The same constraints, substituted onto the ATOMS and keyed by atom name
    (relation unchanged, no negation, no slack).

    Feasibility over atoms is by construction identical to feasibility over
    decoded values — the substitution is an identity, not an approximation —
    so this view is only a vectorization convenience for the exhaustive
    verification pass.  V4 cross-checks the ground state through the ORIGINAL
    forms as well, which is what actually proves the substitution."""
    out: list[ExactConstraint] = []
    for original in exact_constraint_forms(ir, snap_max_denom):
        offset = ZERO
        coefs: dict[int, Fraction] = {}
        for name, coef in original.terms:
            form = variable_affine_forms[name]
            offset += coef * form.constant
            for i, a in form.coefficients:
                coefs[i] = coefs.get(i, ZERO) + coef * a
        terms = tuple(
            (compiled_atom_names[i], c) for i, c in sorted(coefs.items()) if c != 0
        )
        out.append(
            ExactConstraint(
                original.label, original.type, original.relation, terms,
                original.rhs, offset,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Phase 3 — canonicalization to integer equalities
# ---------------------------------------------------------------------------


@dataclass
class CanonicalConstraint:
    """A constraint after Phase 3: ``Σ A_i x_i (+ Σ w_j s_j) = B`` with the
    scaling decision, bounds, slack layout and (after Phase 4) its penalty."""

    label: str
    ir_type: str
    position: int
    kind: str  # "eq" | "le"
    var_indices: tuple[int, ...]  # ATOM indices after fixed-point substitution
    raw_coefficients: tuple[Fraction, ...]  # a_i (snapped rationals, ge negated)
    raw_rhs: Fraction  # b, with the substitution's constant already moved over
    lhs_offset: Fraction  # Σ coef · lower over the bounded integers in this constraint
    expanded: bool  # True when a bounded integer was substituted into it
    reachability: str  # "reachable" | "skipped" | "not_applicable"
    scale_d: int
    snapped: bool
    scaled: bool  # True: A, B are ints with scale_d; False: raw rationals, d = 1
    unscaled_reason: Optional[str]
    coefficients: tuple[Any, ...]  # A_i (int when scaled, Fraction otherwise)
    rhs: Any  # B (int when scaled, Fraction otherwise)
    min_lhs: Any
    max_lhs: Any
    status: str  # "penalized" | "vacuous"
    slack_upper: int  # U actually encoded (0 -> no slack bits)
    slack_needed: int  # U before any cap
    slack_capped: bool
    slack_weights: tuple[int, ...]
    penalty_hint: Optional[Fraction]
    M: Fraction = ZERO
    method: str = "bound"
    separation_certified: bool = False
    margin: Optional[Fraction] = None
    warnings: list[str] = field(default_factory=list)

    @property
    def penalized(self) -> bool:
        return self.status == "penalized"

    @property
    def slack_bits(self) -> int:
        return len(self.slack_weights)

    def deviation(self, x: Sequence[int], slack_value: int = 0) -> Any:
        """``Σ A_i x_i + s − B`` (scaled units); exact int or Fraction."""
        total = -self.rhs + slack_value
        for i, a in zip(self.var_indices, self.coefficients):
            if x[i]:
                total += a
        return total


def _num(v: Any) -> Any:
    """JSON-friendly rendering of an exact number (int stays int)."""
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if v is None:
        return None
    fr = Fraction(v)
    return int(fr) if fr.denominator == 1 else float(fr)


def _infeasible(c: Constraint, text: str, **numbers: Any) -> CompileError:
    details: dict[str, Any] = {
        "reason": INFEASIBLE_CONSTRAINT,
        "constraint": c.label,
        "constraint_type": c.type,
    }
    for k, v in numbers.items():
        details[k] = _num(v)
    return CompileError(text, stage="compiling", details=details)


# ---------------------------------------------------------------------------
# Equality reachability (subset-sum DP over the integer-scaled form)
# ---------------------------------------------------------------------------


def reachable_mask(coefficients: Sequence[int], min_lhs: int, max_lhs: int) -> Optional[int]:
    """Bitset of every attainable value of ``Σ A_i x_i`` over ``x ∈ {0,1}^n``,
    bit ``v − min_lhs`` set iff ``v`` is attainable.  ``None`` when the range
    is wider than ``REACHABILITY_MAX_SPAN`` and the search was skipped.

    Classic subset-sum dynamic programming, ``O(n · span)`` bit operations:
    start from the empty subset and, for each coefficient, union the current
    set with itself shifted by that coefficient.  Negative coefficients shift
    down; because the start position is ``−min_lhs`` and ``min_lhs`` is the
    sum of the negatives, no shift can run off the bottom."""
    span = int(max_lhs) - int(min_lhs)
    if span < 0 or span > REACHABILITY_MAX_SPAN:
        return None
    mask = 1 << (-int(min_lhs))
    for a in coefficients:
        a = int(a)
        if a > 0:
            mask |= mask << a
        elif a < 0:
            mask |= mask >> (-a)
    return mask


def reachable_neighbours(mask: int, position: int) -> tuple[Optional[int], Optional[int]]:
    """Nearest set bit at or below / at or above ``position`` (bit positions)."""
    below: Optional[int] = None
    above: Optional[int] = None
    if position >= 0:
        low = mask & ((1 << (position + 1)) - 1)
        if low:
            below = low.bit_length() - 1
    shifted = mask >> position if position >= 0 else mask
    if shifted:
        above = max(position, 0) + ((shifted & -shifted).bit_length() - 1)
    return below, above


def _unreachable(
    c: Constraint,
    *,
    rhs_original: Fraction,
    nearest_below: Optional[Fraction],
    nearest_above: Optional[Fraction],
    n_terms: int,
    scale_d: int,
    expanded: bool,
) -> CompileError:
    near = [x for x in (nearest_below, nearest_above) if x is not None]
    hint = (
        f" The reachable values nearest to it are {', '.join(_render(x) for x in near)}."
        if near
        else ""
    )
    why = (
        " After the fixed-point expansion of this model's bounded integers the "
        "reachable set is fixed by the encoding step sizes, so a right-hand side "
        "that is not on that lattice is unattainable no matter what the solver does."
        if expanded
        else ""
    )
    return CompileError(
        f"constraint '{c.label}' can never be satisfied: its left-hand side is a sum "
        f"over {n_terms} integer-coefficient term(s) and can only take values on the "
        f"lattice those coefficients generate; {_render(rhs_original)} is not one of "
        f"them.{hint}{why} No model was compiled and no solver was run.",
        stage="compiling",
        details={
            "reason": UNREACHABLE_EQUALITY,
            "constraint": c.label,
            "constraint_type": c.type,
            "rhs": _num(rhs_original),
            "nearest_reachable_below": _num(nearest_below),
            "nearest_reachable_above": _num(nearest_above),
            "scale_d": int(scale_d),
            "after_fixed_point_expansion": bool(expanded),
        },
    )


def _render(value: Any) -> str:
    n = _num(value)
    return str(n)


def canonicalize_constraint(
    c: Constraint, position: int, index: Mapping[str, Any], settings: Settings
) -> CanonicalConstraint:
    """Phase 3 for one constraint (raises ``CompileError`` with
    ``INFEASIBLE_CONSTRAINT`` or ``UNREACHABLE_EQUALITY``).

    ``index`` may be a plain ``{name: atom index}`` map or a
    ``{name: AffineForm}`` map (bounded integers).  Substitution happens
    first: a term ``coef · y`` over a bounded integer contributes
    ``coef · lower`` to the left-hand side's constant, which is moved onto the
    right-hand side, and ``coef · resolution · 2^j`` to each of ``y``'s bits.
    Everything after this point is the pre-existing binary pipeline."""
    snap = settings.snap_max_denom
    forms = as_forms(index)
    # the hint is a decimal typed by a person: same semantics as every coefficient
    hint = snap_fraction(c.penalty_hint, snap) if c.penalty_hint is not None else None

    # 3.1 / 3.2 — ge -> le, one_hot -> exactly_k(1) -> linear_eq
    if c.type in ("one_hot", "exactly_k"):
        k = 1 if c.type == "one_hot" else int(c.k)
        by_name: dict[str, Fraction] = {name: ONE for name in (c.group or [])}
        raw_rhs = Fraction(k)
        kind = "eq"
        snapped = False
    else:
        by_name, snapped = _fold_terms(c.terms or [], snap)
        raw_rhs, sn = _snap(c.rhs, snap)
        snapped = snapped or sn
        kind = "eq" if c.type == "linear_eq" else "le"

    # 3.2b — fixed-point substitution onto the atoms
    raw: dict[int, Fraction] = {}
    offset = ZERO
    expanded = False
    for name, coef in by_name.items():
        form = forms[name]
        if form.constant != 0 or len(form.coefficients) != 1 or form.coefficients[0][1] != ONE:
            expanded = True
        offset += coef * form.constant
        for i, a in form.coefficients:
            raw[i] = raw.get(i, ZERO) + coef * a
    raw = {i: v for i, v in raw.items() if v != 0}
    raw_rhs = raw_rhs - offset

    if c.type == "linear_ge":
        raw = {i: -v for i, v in raw.items()}
        raw_rhs = -raw_rhs
    raw = dict(sorted(raw.items()))
    var_indices = tuple(raw.keys())
    raw_coefs = tuple(raw.values())

    # 3.3 — integer scaling: smallest d making every coefficient an integer
    d = 1
    for v in raw_coefs:
        d = math.lcm(d, v.denominator)
    cap = int(settings.int_scale_cap)
    scaled_coefs = [v * d for v in raw_coefs]
    scaled_rhs = raw_rhs * d
    unscaled_reason: Optional[str] = None
    if d > cap:
        unscaled_reason = f"integer scale {d} exceeds the cap of {cap}"
    elif any(abs(a) > cap for a in scaled_coefs) or abs(scaled_rhs) > cap:
        unscaled_reason = f"a scaled coefficient exceeds the cap of {cap} (scale {d})"
    if unscaled_reason is not None:
        # Name the culprits.  A blown scale has two unrelated causes — a
        # coefficient carrying more decimals than the snapping grid (fix: round
        # the data) or plain magnitude (fix: rescale the units) — and the
        # warning must say which, per coefficient, or the customer is left
        # guessing.
        offenders = unsnappable_constraint_coefficients(c, position, snap)
        if offenders:
            unscaled_reason += (
                "; the cause is coefficient precision, not magnitude: beyond the "
                f"snapping grid ({describe_grid(snap)}) are "
                + describe_unsnappable(offenders)
            )
    scaled = unscaled_reason is None

    if scaled:
        A: tuple[Any, ...] = tuple(int(a) for a in scaled_coefs)
        # 3.4 — integrality of B
        if kind == "eq":
            if scaled_rhs.denominator != 1:
                raise _infeasible(
                    c,
                    f"constraint '{c.label}' can never be satisfied: with its "
                    f"coefficients scaled to integers (scale {d}) the left-hand "
                    f"side is always an integer, but the scaled right-hand side "
                    f"is {scaled_rhs} (non-integer).",
                    rhs=raw_rhs,
                    scale_d=d,
                    scaled_rhs=scaled_rhs,
                )
            B: Any = int(scaled_rhs)
        else:
            B = math.floor(scaled_rhs)  # exact tightening of an integer lhs
    else:
        d = 1
        A = tuple(raw_coefs)
        B = raw_rhs

    min_lhs = sum((a for a in A if a < 0), 0 if scaled else ZERO)
    max_lhs = sum((a for a in A if a > 0), 0 if scaled else ZERO)

    status = "penalized"
    slack_needed = 0
    slack_upper = 0
    slack_capped = False
    reachability = "not_applicable"
    if kind == "eq":
        if B < min_lhs or B > max_lhs:
            raise _infeasible(
                c,
                f"constraint '{c.label}' can never be satisfied: its left-hand "
                f"side ranges over [{_num((Fraction(min_lhs) / d) + offset)}, "
                f"{_num((Fraction(max_lhs) / d) + offset)}] but must equal "
                f"{_num(raw_rhs + offset)}.",
                min_lhs=(Fraction(min_lhs) / d) + offset,
                max_lhs=(Fraction(max_lhs) / d) + offset,
                rhs=raw_rhs + offset,
                scale_d=d,
            )
        # Reachability precheck.  The bounds test above only proves B is
        # inside the interval; an equality over integer coefficients can be
        # unattainable *inside* it (5b1 + 4b2 + 2b3 = 3).  When that happens
        # the penalty never vanishes, reported energy stops being comparable
        # to the objective, and the answer silently violates a hard
        # constraint — so this fails the compile instead of solving.
        if scaled and A:
            mask = reachable_mask(A, int(min_lhs), int(max_lhs))
            if mask is None:
                reachability = "skipped"
            else:
                position = int(B) - int(min_lhs)
                if (mask >> position) & 1:
                    reachability = "reachable"
                else:
                    below, above = reachable_neighbours(mask, position)
                    to_original = lambda p: (  # noqa: E731
                        None if p is None
                        else (Fraction(p + int(min_lhs)) / d) + offset
                    )
                    raise _unreachable(
                        c,
                        rhs_original=raw_rhs + offset,
                        nearest_below=to_original(below),
                        nearest_above=to_original(above),
                        n_terms=len(A),
                        scale_d=d,
                        expanded=expanded,
                    )
        if not A:  # lhs ≡ 0 == B: trivially satisfied
            status = "vacuous"
    else:
        if max_lhs <= B:
            status = "vacuous"
        elif min_lhs > B:
            # Report in the ORIGINAL orientation and units.  The substitution
            # moved `offset` (Σ coef·lower over the bounded integers) onto the
            # rhs, and a linear_ge was then negated, so the user's value of any
            # internal quantity v is `offset + sign · v`.
            sign = -1 if c.type == "linear_ge" else 1
            lo = offset + sign * (Fraction(min_lhs) / d)
            hi = offset + sign * (Fraction(max_lhs) / d)
            rhs_original = offset + sign * raw_rhs
            if sign < 0:
                lo, hi = hi, lo
            relation = "at least" if c.type == "linear_ge" else "at most"
            raise _infeasible(
                c,
                f"constraint '{c.label}' can never be satisfied: its left-hand "
                f"side ranges over [{_num(lo)}, {_num(hi)}] but must be "
                f"{relation} {_num(rhs_original)}.",
                min_lhs=lo,
                max_lhs=hi,
                rhs=rhs_original,
                scale_d=d,
            )
        else:
            slack_needed = math.floor(B - min_lhs)
            slack_upper = slack_needed
            max_bits = int(settings.slack_max_bits)
            if slack_bit_count(slack_needed) > max_bits:
                slack_upper = (1 << max_bits) - 1
                slack_capped = True

    weights = tuple(slack_weights(slack_upper)) if status == "penalized" else ()

    return CanonicalConstraint(
        label=c.label,
        ir_type=c.type,
        position=position,
        kind=kind,
        var_indices=var_indices,
        raw_coefficients=raw_coefs,
        raw_rhs=raw_rhs,
        lhs_offset=offset,
        expanded=expanded,
        reachability=reachability,
        scale_d=d,
        snapped=snapped,
        scaled=scaled,
        unscaled_reason=unscaled_reason,
        coefficients=A,
        rhs=B,
        min_lhs=min_lhs,
        max_lhs=max_lhs,
        status=status,
        slack_upper=slack_upper,
        slack_needed=slack_needed,
        slack_capped=slack_capped,
        slack_weights=weights,
        penalty_hint=hint,
    )


def canonicalize_constraints(
    ir: IR, index: Mapping[str, Any], settings: Settings
) -> list[CanonicalConstraint]:
    return [
        canonicalize_constraint(c, pos, index, settings)
        for pos, c in enumerate(ir.constraints)
    ]


# ---------------------------------------------------------------------------
# Phase 4 — penalty weights + separation certificates
# ---------------------------------------------------------------------------


def penalty_bound(objective: RationalObjective, alpha: Fraction) -> Fraction:
    """``M = α · (UB − LB + 1)``."""
    return alpha * (objective.objective_range + 1)


def assign_penalties(
    constraints: Sequence[CanonicalConstraint],
    objective: RationalObjective,
    alpha: Fraction,
) -> None:
    """Sets ``M``, ``method``, ``separation_certified``, ``margin`` and the
    per-constraint warnings in place.  Penalties are in SCALED units:
    ``M_c · (Σ A x + Σ w s − B)²`` — a violation costs at least ``M_c``."""
    if alpha < 1:
        raise ValueError(f"penalty_alpha must be >= 1 (separation proof), got {alpha}")
    rng = objective.objective_range
    m_bound = penalty_bound(objective, alpha)
    for c in constraints:
        c.warnings = []
        if not c.penalized:
            c.M = ZERO
            c.method = "vacuous"
            c.separation_certified = True
            c.margin = None
            continue
        if c.penalty_hint is not None:
            c.M = c.penalty_hint * Fraction(c.scale_d) ** 2
            c.method = "hint"
        else:
            c.M = m_bound
            c.method = "bound"
        c.margin = (c.M - rng) if c.scaled else None
        if not c.scaled:
            c.separation_certified = False
            hatch = (
                f"it was compiled with your penalty_hint {_num(c.penalty_hint)}"
                if c.penalty_hint is not None
                else "set 'penalty_hint' on this constraint to choose its weight explicitly"
            )
            c.warnings.append(
                f"constraint '{c.label}': coefficients could not be scaled to "
                f"integers ({c.unscaled_reason}); its penalty is not certified "
                f"(separation_certified=false) — {hatch}."
            )
            if c.kind == "le":
                c.warnings.append(
                    f"constraint '{c.label}': compiled on raw rational "
                    f"coefficients with an integer slack over [0, {c.slack_upper}]; "
                    f"feasible solutions whose residual is not an integer are "
                    f"penalized, so the solver may prefer other feasible points "
                    f"(the answer is still audited against the original constraint)."
                )
        elif c.slack_capped:
            c.separation_certified = False
            c.warnings.append(
                f"constraint '{c.label}': its slack range [0, {c.slack_needed}] "
                f"needs {slack_bit_count(c.slack_needed)} bits, above the cap of "
                f"{len(c.slack_weights)}; the slack was capped at "
                f"{c.slack_upper} so feasible solutions using more than "
                f"{c.slack_upper}/{c.scale_d} of the constraint's room are "
                f"penalized (separation_certified=false). Raise "
                f"QOPT_SLACK_MAX_BITS or reduce coefficient magnitudes."
            )
        else:
            c.separation_certified = c.margin > 0
            if not c.separation_certified:
                min_hint = (rng + 1) / Fraction(c.scale_d) ** 2
                c.warnings.append(
                    f"constraint '{c.label}': penalty_hint {_num(c.penalty_hint)} "
                    f"gives weight {_num(c.M)} in scaled units, which does not "
                    f"exceed the objective range {_num(rng)}; the QUBO ground "
                    f"state may be infeasible (separation_certified=false). "
                    f"Raise penalty_hint to at least {_num(min_hint)} to certify."
                )


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def dynamic_range(coefficients: Sequence[Fraction]) -> Optional[Fraction]:
    """``max|coef| / min nonzero |coef|``; None when there is no nonzero coef."""
    nonzero = [abs(c) for c in coefficients if c != 0]
    if not nonzero:
        return None
    return max(nonzero) / min(nonzero)


def dynamic_range_warning(dr: Optional[Fraction]) -> Optional[str]:
    if dr is not None and dr > DYNAMIC_RANGE_WARN_THRESHOLD:
        return f"coefficient dynamic range {float(dr):.3g} exceeds 1e6 — precision risk"
    return None


__all__ = [
    "DYNAMIC_RANGE_WARN_THRESHOLD",
    "FLOAT_FAITHFUL_DIGITS",
    "INFEASIBLE_CONSTRAINT",
    "REACHABILITY_MAX_SPAN",
    "UNREACHABLE_EQUALITY",
    "AffineForm",
    "CanonicalConstraint",
    "ExactConstraint",
    "RationalObjective",
    "UnsnappableCoefficient",
    "as_forms",
    "assign_penalties",
    "atom_constraint_forms",
    "atom_names",
    "canonicalize_constraint",
    "canonicalize_constraints",
    "decimal_places_needed",
    "denoised_coefficients",
    "describe_grid",
    "describe_unsnappable",
    "dynamic_range",
    "dynamic_range_warning",
    "exact_constraint_forms",
    "exact_fraction",
    "faithful_float",
    "grid_decimal_places",
    "integer_groups_for",
    "is_snappable",
    "penalty_bound",
    "rationalize_objective",
    "reachable_mask",
    "reachable_neighbours",
    "snap_fraction",
    "unsnappable_constraint_coefficients",
    "unsnappable_objective_coefficients",
    "value_of",
    "variable_forms",
]
