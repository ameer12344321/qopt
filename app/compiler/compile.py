"""IR -> CompiledModel (QUBO_CORRECTNESS Phases 0, 2, 5, 6, 7, 8).

The trust anchor: pure and deterministic — the same IR and settings produce
an identical ``dimod.BinaryQuadraticModel`` and a byte-identical
``penalty_report``.  Everything up to the single float cast in Phase 6 is
exact ``Fraction``/``int`` arithmetic; the verification pass (Phase 7) is
always on and fails the compile rather than emit unverified math.

Public surface (re-exported by ``app.compiler``):

* ``compile_ir(ir, *, settings=None, max_vars=None, witness=None)``
* ``CompiledModel`` (dataclass, ``to_summary_dict()``)
* ``evaluate_ir_objective(ir, assignments)`` — exact IR objective
* ``penalized_energy(ir, compiled, bits)`` — exact penalized polynomial
  ``P(b)`` computed from the IR + canonical constraint forms, independent of
  dimod and of the Phase 5 assembly (the V3 oracle)
* ``ir_constraint_violations(ir, assignments)`` — exact audit of the
  ORIGINAL constraints under the shared ``snap_fraction`` semantics
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Mapping, Optional, Sequence

import dimod
import numpy as np

from app.compiler.encodings import (
    IntegerGroup,
    SlackGroup,
    VariableMap,
    check_integer_group,
    check_slack_group,
    encode_slack,
    slack_bit_name,
)
from app.compiler.penalties import (
    ZERO,
    AffineForm,
    CanonicalConstraint,
    ExactConstraint,
    RationalObjective,
    UnsnappableCoefficient,
    assign_penalties,
    atom_constraint_forms,
    atom_names,
    canonicalize_constraints,
    denoised_coefficients,
    describe_grid,
    describe_unsnappable,
    dynamic_range,
    dynamic_range_warning,
    exact_constraint_forms,
    exact_fraction,
    grid_decimal_places,
    integer_groups_for,
    rationalize_objective,
    snap_fraction,
    unsnappable_objective_coefficients,
    value_of,
    variable_forms,
)
from app.config import Settings, get_settings
from app.errors import CompileError, ProblemTooLargeForTierError
from app.ir.model import IR
from app.ir.validate import lint_ir
from app.observability import log_event

COMPILE_VERIFY_FAILED = "COMPILE_VERIFY_FAILED"
PRECONDITION_FAILED = "PRECONDITION_FAILED"

#: unit roundoff of IEEE binary64
_U = Fraction(1, 2**53)
#: hard ceiling on the exhaustive pass regardless of settings (memory guard)
_EXHAUSTIVE_HARD_MAX = 22

_CUSTOMER_VERIFY_MESSAGE = (
    "The compiled model failed an internal verification check and was not "
    "sent to a solver. Please contact support and quote your request id."
)


# ---------------------------------------------------------------------------
# Exact polynomial (Phase 5 output)
# ---------------------------------------------------------------------------


@dataclass
class ExactPolynomial:
    """``Σ linear[i] b_i + Σ quadratic[(i,j)] b_i b_j + constant`` over qubit
    indices, canonical ``(i < j)`` keys, exact ``Fraction`` coefficients."""

    n_qubits: int
    linear: dict[int, Fraction]
    quadratic: dict[tuple[int, int], Fraction]
    constant: Fraction

    def coefficients(self) -> list[Fraction]:
        return list(self.linear.values()) + list(self.quadratic.values())

    def energy(self, bits: Sequence[int]) -> Fraction:
        total = self.constant
        for i, c in self.linear.items():
            if bits[i]:
                total += c
        for (i, j), c in self.quadratic.items():
            if bits[i] and bits[j]:
                total += c
        return total

    def energies(self, states: np.ndarray) -> list[Fraction]:
        """Exact energies of every row of a ``(K, n_qubits)`` 0/1 matrix."""
        return _exact_values(states, self.linear, self.quadratic, self.constant)


# ---------------------------------------------------------------------------
# Exact vectorized evaluation helpers (int64 when provably safe, else object)
# ---------------------------------------------------------------------------


def _lcm_denominator(values: Sequence[Fraction]) -> int:
    d = 1
    for v in values:
        d = math.lcm(d, Fraction(v).denominator)
    return d


def _int_values(
    states: np.ndarray,
    lin: Mapping[int, int],
    quad: Mapping[tuple[int, int], int],
    const: int,
) -> np.ndarray:
    """``Σ lin[i] s_i + Σ quad[(i,j)] s_i s_j + const`` per row, exactly.
    int64 when the absolute sum of coefficients proves no overflow, else
    Python-int object arithmetic."""
    n_rows, n_cols = states.shape
    abs_sum = (
        sum(abs(int(v)) for v in lin.values())
        + sum(abs(int(v)) for v in quad.values())
        + abs(int(const))
    )
    if abs_sum < (1 << 62):
        vec = np.zeros(n_cols, dtype=np.int64)
        for i, v in lin.items():
            vec[i] += int(v)
        s64 = states.astype(np.int64)
        out = s64 @ vec
        for (i, j), v in quad.items():
            out += int(v) * (s64[:, i] * s64[:, j])
        out += int(const)
        return out
    cols = states.astype(object)
    out = np.full(n_rows, int(const), dtype=object)
    for i, v in lin.items():
        out = out + int(v) * cols[:, i]
    for (i, j), v in quad.items():
        out = out + int(v) * (cols[:, i] * cols[:, j])
    return out


def _exact_values(
    states: np.ndarray,
    lin: Mapping[int, Fraction],
    quad: Mapping[tuple[int, int], Fraction],
    const: Fraction,
) -> list[Fraction]:
    denom = _lcm_denominator(list(lin.values()) + list(quad.values()) + [const])
    lin_i = {i: int(Fraction(v) * denom) for i, v in lin.items()}
    quad_i = {k: int(Fraction(v) * denom) for k, v in quad.items()}
    const_i = int(Fraction(const) * denom)
    raw = _int_values(states, lin_i, quad_i, const_i)
    return [Fraction(int(v), denom) for v in raw]


def _all_states(n_bits: int) -> np.ndarray:
    """Every 0/1 vector of length ``n_bits``; row ``r`` has bit ``j`` = ``(r >> j) & 1``."""
    if n_bits == 0:
        return np.zeros((1, 0), dtype=np.uint8)
    idx = np.arange(1 << n_bits, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n_bits, dtype=np.int64)) & 1).astype(np.uint8)


# ---------------------------------------------------------------------------
# Exact evaluators (exported)
# ---------------------------------------------------------------------------


def _snap_denom(snap_max_denom: Optional[int]) -> int:
    return int(get_settings().snap_max_denom if snap_max_denom is None else snap_max_denom)


def evaluate_ir_objective(
    ir: IR, assignments: Mapping[str, Any], *, snap_max_denom: Optional[int] = None
) -> Fraction:
    """Exact IR objective ``f(x)`` straight from the IR term lists (no folding),
    under the shared ``snap_fraction`` coefficient semantics.

    ``assignments`` maps every IR variable to its VALUE: 0/1 for a binary and
    the decoded amount for a bounded integer.  Missing variables count as 0.
    A quadratic self-pair is evaluated as ``coef · v²`` — identical to the
    pre-1.1 ``x² = x`` folding on binaries, and the only correct reading for
    a bounded integer."""
    snap = _snap_denom(snap_max_denom)
    total = snap_fraction(ir.objective.constant, snap)
    for t in ir.objective.linear:
        v = value_of(assignments.get(t.var, 0))
        if v:
            total += snap_fraction(t.coef, snap) * v
    for q in ir.objective.quadratic:
        va = value_of(assignments.get(q.var_a, 0))
        if not va:
            continue
        vb = value_of(assignments.get(q.var_b, 0))
        if vb:
            total += snap_fraction(q.coef, snap) * va * vb
    return total


def ir_constraint_violations(
    ir: IR, assignments: Mapping[str, Any], *, snap_max_denom: Optional[int] = None
) -> list[dict[str, Any]]:
    """Exact audit of every ORIGINAL IR constraint (slack ignored by
    construction).  Returns ``[{label, type, lhs, rhs, violation}]`` for the
    violated ones, ``lhs``/``rhs``/``violation`` as ``Fraction``."""
    snap = _snap_denom(snap_max_denom)
    out: list[dict[str, Any]] = []
    for form in exact_constraint_forms(ir, snap):
        v = form.violation(assignments)
        if v != 0:
            out.append(
                {
                    "label": form.label,
                    "type": form.type,
                    "lhs": form.lhs(assignments),
                    "rhs": form.rhs,
                    "violation": v,
                }
            )
    return out


def penalized_energy(ir: IR, compiled: "CompiledModel", bits: Mapping[str, Any]) -> Fraction:
    """``P(b) = f(x(b)) + Σ_c M_c · dev_c(b)²`` in exact arithmetic, from the IR
    objective and the canonical constraint forms — never from the BQM or the
    assembled polynomial.  Total over any bit dict (missing bits are 0)."""
    vmap = compiled.variable_map
    vec = vmap.bits_to_vector(bits)
    decoded = vmap.inverse(bits)["values"]
    total = evaluate_ir_objective(ir, decoded, snap_max_denom=compiled.snap_max_denom)
    for c in compiled.constraint_forms:
        if not c.penalized:
            continue
        slack = 0
        if c.slack_weights:
            group = vmap.slack_group(c.label)
            slack = sum(
                w for w, name in zip(group.integer_weights, group.bit_names) if vec[vmap.index_of(name)]
            )
        dev = c.deviation(vec, slack)
        total += c.M * dev * dev
    return total


# ---------------------------------------------------------------------------
# CompiledModel (Phase 8)
# ---------------------------------------------------------------------------


@dataclass
class CompiledModel:
    """SPEC § 3 stage 3 output + QUBO_CORRECTNESS Phase 8 extensions.

    ``bqm.energy(b) * norm_scale + offset == P(b)`` within
    ``verification["float_cast_bound"]`` for every bitstring ``b``."""

    bqm: dimod.BinaryQuadraticModel
    variable_map: VariableMap
    penalty_report: list[dict[str, Any]]
    n_binary_vars: int
    norm_scale: float
    offset: float
    warnings: list[str]
    verification: dict[str, Any]
    offset_exact: Fraction
    norm_scale_exact: Fraction
    snap_max_denom: int
    constraint_forms: list[CanonicalConstraint] = field(repr=False)
    exact_polynomial: ExactPolynomial = field(repr=False)

    @property
    def n_ir_vars(self) -> int:
        return self.variable_map.n_ir_vars

    @property
    def n_slack_bits(self) -> int:
        return self.variable_map.n_slack_bits

    @property
    def n_integer_bits(self) -> int:
        return self.variable_map.n_integer_bits

    @property
    def separation_certified(self) -> bool:
        return bool(self.verification.get("separation_certified", False))

    def unscale_energy(self, energy: Any) -> Fraction:
        """Exact ``energy · norm_scale + offset`` (the power-of-two scale keeps
        this exact); compare with ``penalized_energy`` within
        ``verification["energy_identity_tolerance"]``."""
        return Fraction(float(energy)) * self.norm_scale_exact + self.offset_exact

    def to_summary_dict(self) -> dict[str, Any]:
        """JSON-serializable summary for /v1/formulate and /artifacts."""
        poly = self.exact_polynomial
        n_lin = sum(1 for v in poly.linear.values() if v != 0)
        n_quad = sum(1 for v in poly.quadratic.values() if v != 0)
        n = self.n_binary_vars
        pairs = n * (n - 1) // 2
        coefs = poly.coefficients()
        max_abs = max((abs(c) for c in coefs), default=ZERO)
        dr = dynamic_range(coefs)
        return {
            "n_binary_vars": n,
            "n_ir_vars": self.n_ir_vars,
            "n_integer_vars": self.variable_map.n_integer_vars,
            "n_integer_bits": self.n_integer_bits,
            "n_slack_bits": self.n_slack_bits,
            "n_terms": n_lin + n_quad,
            "n_linear": n_lin,
            "n_quadratic": n_quad,
            "density": (n_quad / pairs) if pairs else 0.0,
            "max_abs_coef": float(max_abs),
            "dynamic_range": (float(dr) if dr is not None else None),
            "norm_scale": self.norm_scale,
            "offset": self.offset,
            "penalty_report": [dict(e) for e in self.penalty_report],
            "warnings": list(self.warnings),
            "verification": _jsonable(self.verification),
        }


def _render_up(bound: Fraction) -> float:
    """Float rendering of a rigorous upper bound that never sits below it."""
    f = float(bound)
    if Fraction(f) < bound:
        f = math.nextafter(f, math.inf)
    return f


def _render_down(value: Fraction) -> float:
    """Float rendering of a lower bound (a granularity) that never sits above it."""
    f = float(value)
    if Fraction(f) > value:
        f = math.nextafter(f, -math.inf)
    return f


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Fraction):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


# ---------------------------------------------------------------------------
# Failure helpers
# ---------------------------------------------------------------------------


def _verify_failed(invariant: str, **diagnostics: Any) -> CompileError:
    log_event(
        "compile_verify_failed",
        level="ERROR",
        stage="compiling",
        invariant=invariant,
        **{k: _jsonable(v) for k, v in diagnostics.items()},
    )
    return CompileError(
        _CUSTOMER_VERIFY_MESSAGE,
        stage="compiling",
        details={"reason": COMPILE_VERIFY_FAILED, "invariant": invariant},
    )


# ---------------------------------------------------------------------------
# Phase 2 — variable map
# ---------------------------------------------------------------------------


def _build_variable_map(
    names: Sequence[str],
    constraints: Sequence[CanonicalConstraint],
    integer_groups: Sequence[IntegerGroup] = (),
) -> VariableMap:
    groups: list[SlackGroup] = []
    for c in constraints:
        if c.penalized and c.slack_weights:
            groups.append(
                SlackGroup(
                    label=c.label,
                    bit_names=tuple(
                        slack_bit_name(c.label, j) for j in range(len(c.slack_weights))
                    ),
                    integer_weights=tuple(c.slack_weights),
                    scale_d=c.scale_d,
                    upper=c.slack_upper,
                )
            )
    return VariableMap(names, groups, integer_groups)


# ---------------------------------------------------------------------------
# Phase 5 — exact polynomial assembly
# ---------------------------------------------------------------------------


def _constraint_terms(c: CanonicalConstraint, vmap: VariableMap) -> list[tuple[int, Any]]:
    """``[(qubit index, coefficient)]`` of ``dev_c`` sorted by index."""
    terms: list[tuple[int, Any]] = list(zip(c.var_indices, c.coefficients))
    if c.slack_weights:
        group = vmap.slack_group(c.label)
        terms.extend(
            (vmap.index_of(name), w) for name, w in zip(group.bit_names, group.integer_weights)
        )
    terms.sort(key=lambda t: t[0])
    return terms


def _assemble(
    objective: RationalObjective,
    constraints: Sequence[CanonicalConstraint],
    vmap: VariableMap,
) -> ExactPolynomial:
    """``f + Σ M_c · dev_c²`` expanded with ``x² = x`` and ``(i < j)`` keys.
    Contributions are accumulated per distinct ``M`` in int/Fraction
    arithmetic and multiplied by ``M`` once — exact and fast."""
    linear: dict[int, Fraction] = dict(objective.linear)
    quadratic: dict[tuple[int, int], Fraction] = dict(objective.quadratic)
    constant: Fraction = objective.constant

    by_m: dict[Fraction, tuple[dict[int, Any], dict[tuple[int, int], Any], list[Any]]] = {}
    for c in constraints:
        if not c.penalized:
            continue
        lin_acc, quad_acc, const_acc = by_m.setdefault(c.M, ({}, {}, [0]))
        terms = _constraint_terms(c, vmap)
        b = c.rhs
        # dev² = Σ t_i² x_i + 2 Σ_{i<j} t_i t_j x_i x_j − 2 B Σ t_i x_i + B²
        for i, t in terms:
            lin_acc[i] = lin_acc.get(i, 0) + t * t - 2 * b * t
        for p in range(len(terms)):
            i, ti = terms[p]
            for q in range(p + 1, len(terms)):
                j, tj = terms[q]
                key = (i, j)
                quad_acc[key] = quad_acc.get(key, 0) + 2 * ti * tj
        const_acc[0] = const_acc[0] + b * b

    for m, (lin_acc, quad_acc, const_acc) in by_m.items():
        for i, v in lin_acc.items():
            linear[i] = linear.get(i, ZERO) + m * v
        for key, v in quad_acc.items():
            quadratic[key] = quadratic.get(key, ZERO) + m * v
        constant = constant + m * const_acc[0]

    linear = {i: Fraction(v) for i, v in sorted(linear.items()) if v != 0}
    quadratic = {k: Fraction(v) for k, v in sorted(quadratic.items()) if v != 0}
    return ExactPolynomial(vmap.n_qubits, linear, quadratic, Fraction(constant))


# ---------------------------------------------------------------------------
# Phase 6 — power-of-two normalization + the single float cast
# ---------------------------------------------------------------------------


def _pow2(e: int) -> Fraction:
    return Fraction(2) ** e if e >= 0 else Fraction(1, 2 ** (-e))


def _ceil_log2(m: Fraction) -> int:
    """Smallest integer ``e`` with ``2^e >= m`` (``m > 0``)."""
    if m <= 0:
        raise ValueError("ceil_log2 needs a positive argument")
    e = m.numerator.bit_length() - m.denominator.bit_length()
    while _pow2(e) < m:
        e += 1
    while _pow2(e - 1) >= m:
        e -= 1
    return e


@dataclass
class _FloatModel:
    norm_exp: int
    norm_scale: Fraction
    linear: dict[int, float]
    quadratic: dict[tuple[int, int], float]
    eps_total_norm: Fraction  # Σ |float(c) − c| in normalized units (exact)
    sum_abs_norm: Fraction  # Σ |float(c)| in normalized units (exact)
    n_terms: int

    @property
    def eval_bound_norm(self) -> Fraction:
        """Rigorous bound on float64 summation error of one energy (normalized
        units): ``2·(T+2)·u·Σ|c|``; the ``x_i ∈ {0,1}`` products are exact."""
        return 2 * (self.n_terms + 2) * _U * self.sum_abs_norm

    @property
    def tolerance_norm(self) -> Fraction:
        return self.eps_total_norm + self.eval_bound_norm


def _normalize_and_cast(poly: ExactPolynomial) -> _FloatModel:
    coefs = poly.coefficients()
    max_abs = max((abs(c) for c in coefs), default=ZERO)
    norm_exp = _ceil_log2(max_abs) if max_abs > 0 else 0
    norm_scale = _pow2(norm_exp)
    eps = ZERO
    sum_abs = ZERO
    lin_f: dict[int, float] = {}
    quad_f: dict[tuple[int, int], float] = {}
    for i, c in poly.linear.items():
        cn = c / norm_scale
        f = float(cn)
        eps += abs(Fraction(f) - cn)
        sum_abs += abs(Fraction(f))
        lin_f[i] = f
    for key, c in poly.quadratic.items():
        cn = c / norm_scale
        f = float(cn)
        eps += abs(Fraction(f) - cn)
        sum_abs += abs(Fraction(f))
        if f != 0.0:
            quad_f[key] = f
    return _FloatModel(
        norm_exp, norm_scale, lin_f, quad_f, eps, sum_abs, len(lin_f) + len(quad_f)
    )


def _build_bqm(fm: _FloatModel, vmap: VariableMap) -> dimod.BinaryQuadraticModel:
    bqm = dimod.BinaryQuadraticModel(vartype=dimod.BINARY)
    names = vmap.qubit_names
    for i, name in enumerate(names):
        bqm.add_variable(name, fm.linear.get(i, 0.0))
    for (i, j), v in fm.quadratic.items():
        bqm.add_quadratic(names[i], names[j], v)
    return bqm


# ---------------------------------------------------------------------------
# Phase 7 — verification pass
# ---------------------------------------------------------------------------


def _constraint_probes(
    c: CanonicalConstraint, vmap: VariableMap
) -> tuple[list[int], list[int]]:
    """A satisfy-attempt probe (greedy toward B, slack filled) and a
    violate-by-one probe (first variable flipped) for one constraint."""
    n = vmap.n_qubits
    x = [0] * n
    lhs: Any = 0 if c.scaled else ZERO
    b = c.rhs
    order = sorted(zip(c.var_indices, c.coefficients), key=lambda t: (t[1] > 0, t[0]))
    for i, a in order:
        if c.kind == "le":
            if lhs + a <= b:
                x[i] = 1
                lhs += a
        elif abs(lhs + a - b) <= abs(lhs - b):
            x[i] = 1
            lhs += a
    if c.slack_weights:
        residual = math.floor(b - lhs)
        residual = max(0, min(int(residual), c.slack_upper))
        group = vmap.slack_group(c.label)
        for name, bit in zip(group.bit_names, encode_slack(c.slack_upper, residual)):
            x[vmap.index_of(name)] = bit
    violate = list(x)
    if c.var_indices:
        first = c.var_indices[0]
        violate[first] = 1 - violate[first]
    return x, violate


def _probe_matrix(
    vmap: VariableMap,
    constraints: Sequence[CanonicalConstraint],
    witness_vec: Optional[Sequence[int]],
    verify_samples: int,
) -> np.ndarray:
    """Structured probes (all-zeros, all-ones, per-constraint satisfy/violate,
    witness) plus ``default_rng(0)`` random rows, deduplicated, until
    ``min(2^N, verify_samples)`` distinct rows (all structured rows kept)."""
    n = vmap.n_qubits
    target = min(1 << n, max(1, int(verify_samples)))
    if (1 << n) <= target:
        return _all_states(n)
    rows: list[list[int]] = [[0] * n, [1] * n]
    for c in constraints:
        if c.penalized:
            rows.extend(_constraint_probes(c, vmap))
    if witness_vec is not None:
        rows.append(list(witness_vec))
    seen: set[bytes] = set()
    probes: list[list[int]] = []
    for r in rows:
        key = bytes(r)
        if key not in seen:
            seen.add(key)
            probes.append(r)
    rng = np.random.default_rng(0)
    attempts = 0
    while len(probes) < target and attempts < 64:
        block = rng.integers(0, 2, size=(target, n), dtype=np.uint8)
        for r in block:
            key = r.tobytes()
            if key not in seen:
                seen.add(key)
                probes.append([int(v) for v in r])
                if len(probes) >= target:
                    break
        attempts += 1
    return np.array(probes, dtype=np.uint8)


def _ir_side_energies(
    ir: IR,
    vmap: VariableMap,
    constraints: Sequence[CanonicalConstraint],
    states: np.ndarray,
    snap: int,
) -> list[Fraction]:
    """The V3 oracle, vectorized: objective from the IR's own term lists
    (as written, no folding), penalties as ``M_c · (A·x + w·s − B)²`` with
    the deviation formed as a dot product and squared — never expanded.

    With bounded integers the objective is evaluated row by row on the
    DECODED amounts through ``VariableMap.inverse`` + ``evaluate_ir_objective``
    — the same two functions postprocess uses — so the substitution the
    compiler performed is never assumed here, it is checked against."""
    n_rows = states.shape[0]
    if vmap.integer_groups:
        total = [
            evaluate_ir_objective(
                ir,
                vmap.inverse(vmap.vector_to_bits([int(v) for v in states[r]]))["values"],
                snap_max_denom=snap,
            )
            for r in range(n_rows)
        ]
    else:
        index = {name: i for i, name in enumerate(vmap.ir_var_names)}
        lin_fr: dict[int, Fraction] = {}
        quad_fr: dict[tuple[int, int], Fraction] = {}
        for t in ir.objective.linear:
            i = index[t.var]
            lin_fr[i] = lin_fr.get(i, ZERO) + snap_fraction(t.coef, snap)
        for q in ir.objective.quadratic:
            key = (index[q.var_a], index[q.var_b])
            quad_fr[key] = quad_fr.get(key, ZERO) + snap_fraction(q.coef, snap)
        const_fr = snap_fraction(ir.objective.constant, snap)
        total = _exact_values(states, lin_fr, quad_fr, const_fr)

    for c in constraints:
        if not c.penalized:
            continue
        terms = _constraint_terms(c, vmap)
        if c.scaled:
            dev = _int_values(states, {i: int(t) for i, t in terms}, {}, -int(c.rhs))
            dev_fr = [Fraction(int(v)) for v in dev]
        else:
            lin_c = {i: Fraction(t) for i, t in terms}
            dev_fr = _exact_values(states, lin_c, {}, -Fraction(c.rhs))
        m = c.M
        for r in range(n_rows):
            d = dev_fr[r]
            if d:
                total[r] = total[r] + m * d * d
    return total


def _satisfied_mask(
    form: ExactConstraint, states: np.ndarray, index: Mapping[str, int]
) -> np.ndarray:
    """Exact feasibility of every row against one constraint.  A constraint
    substituted onto the atoms carries a constant ``offset`` on its left-hand
    side, which is moved onto the right-hand side here — an identity, not an
    approximation."""
    effective_rhs = Fraction(form.rhs) - Fraction(form.offset)
    denom = _lcm_denominator([coef for _, coef in form.terms] + [effective_rhs])
    lin = {index[name]: int(coef * denom) for name, coef in form.terms}
    rhs = int(effective_rhs * denom)
    lhs = _int_values(states, lin, {}, 0)
    if form.relation == "==":
        return lhs == rhs
    if form.relation == "<=":
        return lhs <= rhs
    return lhs >= rhs


def _exact_argmin(
    states: np.ndarray,
    lin: Mapping[int, Fraction],
    quad: Mapping[tuple[int, int], Fraction],
    const: Fraction,
) -> tuple[int, Fraction]:
    """Row index (first among exact ties) and exact minimum of the polynomial
    over the given rows.  Uses exact int64 when safe; otherwise a rigorous
    float screen followed by exact evaluation of the near-minimum rows."""
    denom = _lcm_denominator(list(lin.values()) + list(quad.values()) + [const])
    abs_sum = (
        sum(abs(int(v * denom)) for v in lin.values())
        + sum(abs(int(v * denom)) for v in quad.values())
        + abs(int(const * denom))
    )
    if abs_sum < (1 << 62) or states.shape[0] <= 64:
        values = _exact_values(states, lin, quad, const)
        best = min(range(len(values)), key=lambda r: (values[r], r))
        return best, values[best]
    # float screen with a rigorous error bound, then exact on the near-min set
    n_cols = states.shape[1]
    vec = np.zeros(n_cols, dtype=np.float64)
    cast_err = ZERO
    sum_abs_f = ZERO
    for i, v in lin.items():
        f = float(v)
        vec[i] += f
        cast_err += abs(Fraction(f) - v)
        sum_abs_f += abs(Fraction(f))
    s = states.astype(np.float64)
    vals = s @ vec
    for (i, j), v in quad.items():
        f = float(v)
        vals += f * (s[:, i] * s[:, j])
        cast_err += abs(Fraction(f) - v)
        sum_abs_f += abs(Fraction(f))
    cf = float(const)
    vals += cf
    cast_err += abs(Fraction(cf) - const)
    n_terms = len(lin) + len(quad) + 1
    bound = float(cast_err + 2 * (n_terms + 2) * _U * (sum_abs_f + abs(Fraction(cf)))) * 1.01
    near = np.flatnonzero(vals <= vals.min() + 2 * bound)
    values = _exact_values(states[near], lin, quad, const)
    k = min(range(len(values)), key=lambda r: (values[r], r))
    return int(near[k]), values[k]


#: qubit ceiling for the tight-penalty scan (2^16 states, exact integer math)
_TIGHT_BOUND_MAX_QUBITS = 16


def _tight_penalty_bounds(
    constraints: Sequence[CanonicalConstraint],
    vmap: VariableMap,
    poly: ExactPolynomial,
    states: np.ndarray,
    f_star: Fraction,
) -> dict[str, Fraction]:
    """The *tight* separation threshold of each penalized constraint, from an
    exhaustive scan (small models only)::

        P*_c = max over states violating c of (f* − E_without_c(v)) / dev_c(v)²

    ``M_c > P*_c`` is exactly the condition that no state violating ``c`` can
    reach the feasible optimum ``f*``; at ``M_c == P*_c`` the model is
    degenerate (an infeasible state ties the optimum), so the requirement is
    strict.  This is a **diagnostic**, deliberately not a replacement for the
    proven bound ``α·(UB − LB + 1)``: it is only computable by enumeration, so
    it exists for the sizes where optimality is certified anyway.  The
    compiler reports both and the ratio between them, and changes nothing.

    Exact throughout: every quantity is scaled to a common integer
    denominator and the maximum is taken by cross-multiplication."""
    out: dict[str, Fraction] = {}
    penalized = [c for c in constraints if c.penalized and c.scaled]
    if not penalized or states.shape[0] > (1 << _TIGHT_BOUND_MAX_QUBITS):
        return out
    denom = _lcm_denominator(
        poly.coefficients() + [poly.constant, Fraction(f_star)] + [c.M for c in penalized]
    )
    lin_i = {i: int(v * denom) for i, v in poly.linear.items()}
    quad_i = {k: int(v * denom) for k, v in poly.quadratic.items()}
    energies = _int_values(states, lin_i, quad_i, int(poly.constant * denom))
    f_int = int(Fraction(f_star) * denom)
    for c in penalized:
        terms = _constraint_terms(c, vmap)
        dev = _int_values(
            states, {i: int(t) for i, t in terms}, {}, -int(c.rhs)
        )
        m_int = int(c.M * denom)
        best_num: Optional[int] = None
        best_den = 1
        for r in np.flatnonzero(dev != 0):
            d = int(dev[r])
            d2 = d * d
            # E_without_c = E − M·dev²  =>  numerator = f* − E + M·dev²
            num = f_int - int(energies[r]) + m_int * d2
            if best_num is None or num * best_den > best_num * d2:
                best_num, best_den = num, d2
        if best_num is not None:
            out[c.label] = Fraction(best_num, best_den * denom)
    return out


def _witness_vector(
    witness: Mapping[str, Any],
    vmap: VariableMap,
    constraints: Sequence[CanonicalConstraint],
) -> list[int]:
    """IR values -> full qubit vector with each slack set to the clamped
    residual ``B − Σ A x`` (exact when the constraint is scaled and uncapped).

    Bounded-integer amounts are snapped to the nearest representable grid
    point by ``VariableMap.encode``; the atom block is filled first so the
    slack residual is computed against the bits actually shipped."""
    atoms = vmap.encode(witness)
    vec = vmap.bits_to_vector(atoms)
    slack_values: dict[str, int] = {}
    for c in constraints:
        if c.penalized and c.slack_weights:
            lhs = sum(a for i, a in zip(c.var_indices, c.coefficients) if vec[i])
            residual = math.floor(c.rhs - lhs)
            slack_values[c.label] = max(0, min(int(residual), c.slack_upper))
    bits = vmap.encode(witness, slack_values)
    return vmap.bits_to_vector(bits)


def _auto_witness(ir: IR, snap: int) -> Optional[dict[str, Any]]:
    """Canonical feasible assignment when one is cheaply available: the
    all-zeros / lower-bound point for unconstrained models, the
    first-k-of-each-group point for pure one_hot/exactly_k systems over
    pairwise-disjoint groups (bounded integers sit at their lower bound —
    they are unconstrained by a cardinality group by construction)."""
    base: dict[str, Any] = {v.name: 0 for v in ir.variables}
    for v in ir.integer_variables:
        base[v.name] = snap_fraction(v.lower, snap)
    if not ir.constraints:
        return base
    seen: set[str] = set()
    witness = dict(base)
    for c in ir.constraints:
        if c.type not in ("one_hot", "exactly_k"):
            return None
        group = list(c.group or [])
        if any(name in seen for name in group):
            return None
        seen.update(group)
        k = 1 if c.type == "one_hot" else int(c.k)
        for name in group[:k]:
            witness[name] = 1
    return witness


def _unresolved_float_resolution_warning(
    offenders: Sequence[UnsnappableCoefficient],
    vmap: VariableMap,
    snap: int,
    n_qubits: int,
    exhaustive_limit: int,
    tol_obj: Fraction,
) -> str:
    """The one warning for "float resolution unknown", worded by cause.

    Three causes are told apart because they call for different fixes:
    coefficient precision (the customer's data carries more decimals than the
    snapping grid — named per coefficient), bounded-integer resolution (clean
    data whose fixed-point step is not a short decimal), and the residual
    case.  The model being above the exhaustive-verification size is never
    the cause — it only means no direct check could settle the question — so
    that sentence is appended separately, and only when it is true."""
    grid = describe_grid(snap)
    places = grid_decimal_places(snap)
    consequence = (
        "so optimality is not certified from the QUBO (separation_certified=false); a "
        f"solver's ground state is guaranteed optimal only to within {_render_up(2 * tol_obj):.3g} "
        "objective units (verification.optimality_tolerance). Every answer is still audited "
        "against the original model."
    )
    size_note = (
        " The model is above the exhaustive-verification size, so no direct check could "
        "settle it either."
        if n_qubits > exhaustive_limit
        else ""
    )
    if offenders:
        k = len(offenders)
        subject = "1 objective coefficient carries" if k == 1 else f"{k} objective coefficients carry"
        fix = (
            f"Round the listed coefficients to at most {places} decimal places"
            if places is not None
            else "Round the listed coefficients onto the snapping grid"
        )
        return (
            f"float precision: {subject} more decimal precision than the snapping grid ({grid}), "
            "so the objective's granularity could not be established: "
            f"{describe_unsnappable(offenders)}. The cause is coefficient precision, not the "
            f"size of the model, {consequence} {fix}, or raise QOPT_SNAP_MAX_DENOM, to "
            f"certify.{size_note}"
        )
    if vmap.integer_groups:
        names = [g.name for g in vmap.integer_groups]
        return (
            "float precision: every objective coefficient is decimal-snappable, but the "
            f"fixed-point resolution of bounded integer(s) {names}, (upper - lower)/(2^bits - 1), "
            f"is not a decimal on the snapping grid ({grid}) once substituted, so the "
            "objective's granularity could not be established; this is not a precision "
            f"problem in your coefficients, {consequence} Choose bounds and bit widths whose "
            f"resolution is a short decimal to certify.{size_note}"
        )
    return (
        "float precision: the float resolution of the compiled model could not be "
        "established (the objective coefficients' denominators combine beyond the snapping "
        f"grid, {grid}), {consequence}{size_note}"
    )


def _verify(
    ir: IR,
    vmap: VariableMap,
    objective: RationalObjective,
    constraints: Sequence[CanonicalConstraint],
    poly: ExactPolynomial,
    fm: _FloatModel,
    bqm: dimod.BinaryQuadraticModel,
    offset: Fraction,
    settings: Settings,
    witness: Optional[Mapping[str, Any]],
    warnings: list[str],
    granularity_ok: Optional[bool],
    granularity: Fraction,
    float_margin_failures: Sequence[str],
    var_forms: Mapping[str, AffineForm],
    precision_offenders: Sequence[UnsnappableCoefficient] = (),
) -> dict[str, Any]:
    n = vmap.n_qubits
    tight_bounds: dict[str, Fraction] = {}
    resolution_ok: Optional[bool] = granularity_ok
    resolution_basis: Optional[str] = "objective_granularity" if granularity_ok is not None else None
    names = vmap.qubit_names
    snap = int(settings.snap_max_denom)
    tol_norm = fm.tolerance_norm
    tol_obj = tol_norm * fm.norm_scale
    all_certified = all(c.separation_certified for c in constraints)

    # --- V1 structure -------------------------------------------------------
    expected_bits = sum(c.slack_bits for c in constraints if c.penalized)
    expected_n = vmap.n_ir_vars + vmap.n_integer_bits + expected_bits
    if n != expected_n:
        raise _verify_failed("V1_structure", n_qubits=n, expected=expected_n)
    if len(set(names)) != n:
        raise _verify_failed("V1_structure", reason="duplicate qubit names")
    if vmap.ir_var_names != [v.name for v in ir.variables]:
        raise _verify_failed("V1_structure", reason="IR variable order not preserved")
    if [g.name for g in vmap.integer_groups] != [v.name for v in ir.integer_variables]:
        raise _verify_failed("V1_structure", reason="integer variable order not preserved")
    if len(bqm.variables) != n or set(bqm.variables) != set(names):
        raise _verify_failed("V1_structure", reason="BQM variables differ from qubit names")
    if list(bqm.variables) != names:
        raise _verify_failed("V1_structure", reason="BQM variable order differs from qubit order")

    # --- V2 slack invariants ------------------------------------------------
    for c in constraints:
        if not c.penalized:
            continue
        if not c.slack_weights:
            continue
        group = vmap.slack_group(c.label)
        problems = check_slack_group(group.integer_weights, group.upper)
        if group.integer_weights != tuple(c.slack_weights) or group.upper != c.slack_upper:
            problems.append("VariableMap slack group differs from constraint layout")
        if problems:
            raise _verify_failed("V2_slack", constraint=c.label, problems=problems)

    # --- V2b bounded-integer invariants (bounds are structural) --------------
    for ig, decl in zip(vmap.integer_groups, ir.integer_variables):
        problems = check_integer_group(ig)
        if int(decl.bits) != ig.bits:
            problems.append(f"declared {decl.bits} bits, encoded {ig.bits}")
        if snap_fraction(decl.lower, snap) != Fraction(ig.lower) or snap_fraction(
            decl.upper, snap
        ) != Fraction(ig.upper):
            problems.append("encoded bounds differ from the declared bounds")
        # the two ends of the declared range must both be reachable, or the
        # bound is not actually enforced by the encoding
        if ig.decode({nm: 0 for nm in ig.bit_names}) != Fraction(ig.lower):
            problems.append("all-zero bits do not decode to the lower bound")
        if ig.decode({nm: 1 for nm in ig.bit_names}) != Fraction(ig.upper):
            problems.append("all-one bits do not decode to the upper bound")
        if problems:
            raise _verify_failed("V2_integer", variable=ig.name, problems=problems)

    # --- witness preparation (used as a V3 probe and in V6) -----------------
    witness_vec: Optional[list[int]] = None
    witness_source = None
    if witness is not None:
        witness_vec = _witness_vector(witness, vmap, constraints)
        witness_source = "caller"
    else:
        auto = _auto_witness(ir, snap)
        if auto is not None:
            witness = auto
            witness_vec = _witness_vector(auto, vmap, constraints)
            witness_source = "canonical"

    # --- V3 energy identity -------------------------------------------------
    probes = _probe_matrix(vmap, constraints, witness_vec, settings.verify_samples)
    float_e = bqm.energies((probes, names)) if n > 0 else np.array([0.0] * probes.shape[0])
    exact_e = _ir_side_energies(ir, vmap, constraints, probes, snap)
    for r in range(probes.shape[0]):
        lhs = Fraction(float(float_e[r])) * fm.norm_scale + offset
        diff = abs(lhs - exact_e[r])
        if diff > tol_obj:
            raise _verify_failed(
                "V3_energy_identity",
                probe=[int(v) for v in probes[r]],
                float_side=float(lhs),
                exact_side=float(exact_e[r]),
                diff=float(diff),
                tolerance=float(tol_obj),
            )
    n_checks = int(probes.shape[0])

    # --- V4 exhaustive certification ---------------------------------------
    exhaustive = False
    ground_state_optimal: Optional[bool] = None
    feasible_exists: Optional[bool] = None
    limit = min(int(settings.verify_exhaustive_max), _EXHAUSTIVE_HARD_MAX)
    if n <= limit:
        exhaustive = True
        forms = exact_constraint_forms(ir, snap)
        atoms = vmap.atom_names
        index = {name: i for i, name in enumerate(atoms)}
        n_atoms = vmap.n_atoms
        # Ground truth is enumerated over the ATOMS — the free binaries the
        # model is really defined over (IR binaries plus every bounded
        # integer's bits).  Without bounded integers the atoms ARE the IR
        # variables and this is identical to the pre-1.1 pass.
        states_ir = _all_states(n_atoms)
        atom_forms = atom_constraint_forms(ir, var_forms, atoms, snap)
        feasible = np.ones(states_ir.shape[0], dtype=bool)
        for form in atom_forms:
            feasible &= _satisfied_mask(form, states_ir, index)
        feasible_exists = bool(feasible.any())
        states_q = _all_states(n)
        energies = bqm.energies((states_q, names)) if n > 0 else np.array([0.0])
        near = np.flatnonzero(energies <= energies.min() + 2 * float(tol_norm) * 1.01)
        k, e_star = _exact_argmin(
            states_q[near], poly.linear, poly.quadratic, poly.constant
        )
        b_star = [int(v) for v in states_q[near[k]]]
        # decoded VALUES of the ground state, through the same inverse
        # postprocess uses: bounded integers come back as amounts
        x_star = vmap.inverse(vmap.vector_to_bits(b_star))["values"]
        x_star_feasible = all(f.is_satisfied(x_star) for f in forms)
        if feasible_exists:
            feasible_rows = states_ir[feasible]
            _, f_star = _exact_argmin(
                feasible_rows, objective.linear, objective.quadratic, objective.constant
            )
            # the independent leg: the ORIGINAL IR objective evaluated on the
            # DECODED amounts.  Equality with f_star (computed on the
            # substituted atom polynomial) is what proves the fixed-point
            # substitution is an identity rather than an approximation.
            f_at_ground = evaluate_ir_objective(ir, x_star, snap_max_denom=snap)
            ok = x_star_feasible and f_at_ground == f_star and e_star == f_star
            diag = {
                "ground_state": b_star,
                "ground_state_feasible": x_star_feasible,
                "ground_energy": float(e_star),
                "objective_at_ground": float(f_at_ground),
                "ir_optimum": float(f_star),
            }
            if all_certified and not ok:
                raise _verify_failed("V4_exhaustive", **diag)
            ground_state_optimal = ok
            tight_bounds = _tight_penalty_bounds(constraints, vmap, poly, states_q, f_star)
            if ok and all_certified:
                # direct float-resolution certificate on the shipped artifact:
                # every float ground state (as dimod computes it) decodes to a
                # feasible assignment with the exact optimal objective
                float_min_rows = np.flatnonzero(energies == energies.min())
                ir_idx = states_q[float_min_rows][:, :n_atoms].astype(np.int64) @ (
                    np.int64(1) << np.arange(n_atoms, dtype=np.int64)
                )
                min_feasible = bool(feasible[ir_idx].all()) if n_atoms > 0 else True
                min_optimal = False
                if min_feasible:
                    vals = _exact_values(
                        states_q[float_min_rows][:, :n_atoms],
                        objective.linear,
                        objective.quadratic,
                        objective.constant,
                    )
                    min_optimal = all(v == f_star for v in vals)
                resolution_ok = min_feasible and min_optimal
                resolution_basis = "exhaustive"
            if not ok:
                bad = [c.label for c in constraints if not c.separation_certified]
                warnings.append(
                    "exhaustive check: the QUBO ground state is not the true "
                    f"optimum because the penalty of {bad} is not certified; "
                    "the solver's answer will be audited and the classical "
                    "baseline will replace it when better."
                )
            elif not all_certified:
                warnings.append(
                    "exhaustive check: despite an uncertified penalty, the QUBO "
                    "ground state is the true optimum for this instance."
                )
        else:
            warnings.append(
                "no assignment satisfies every constraint (proven by exhaustive "
                "enumeration of the model); every solution will be flagged infeasible."
            )
            if e_star == evaluate_ir_objective(ir, x_star, snap_max_denom=snap):
                # penalty vanished on an infeasible point: only possible for
                # uncertified / vacuous-with-slack layouts; never when certified
                if all_certified and any(not f.is_satisfied(x_star) for f in forms):
                    raise _verify_failed("V4_exhaustive", reason="penalty vanished on infeasible ground state", ground_state=b_star)

    # --- V6 feasible witness ----------------------------------------------
    witness_checked = False
    if witness is not None and witness_vec is not None:
        forms = exact_constraint_forms(ir, snap)
        violated = [f.label for f in forms if not f.is_satisfied(witness)]
        if violated:
            raise _verify_failed(
                "V6_witness", reason="witness violates original constraints", violated=violated, source=witness_source
            )
        e_exact = poly.energy(witness_vec)
        f_w = evaluate_ir_objective(ir, witness, snap_max_denom=snap)
        clean = True
        for c in constraints:
            if not c.penalized:
                continue
            slack = 0
            if c.slack_weights:
                group = vmap.slack_group(c.label)
                slack = sum(
                    w for w, nm in zip(group.integer_weights, group.bit_names) if witness_vec[vmap.index_of(nm)]
                )
            dev = c.deviation(witness_vec, slack)
            if c.scaled and not c.slack_capped:
                if dev != 0:
                    raise _verify_failed(
                        "V6_witness", reason="penalty does not vanish on a feasible witness", constraint=c.label, deviation=float(dev)
                    )
            elif dev != 0:
                clean = False
        if clean and e_exact != f_w:
            raise _verify_failed(
                "V6_witness", reason="exact energy differs from IR objective", energy=float(e_exact), objective=float(f_w)
            )
        bits = vmap.vector_to_bits(witness_vec)
        e_float = Fraction(float(bqm.energy(bits))) * fm.norm_scale + offset
        if abs(e_float - e_exact) > tol_obj:
            raise _verify_failed("V6_witness", reason="float energy identity", diff=float(abs(e_float - e_exact)))
        witness_checked = True

    exact_ok = all(
        c.separation_certified or c.label in float_margin_failures for c in constraints
    )
    if all_certified and resolution_ok is None:
        warnings.append(
            _unresolved_float_resolution_warning(
                precision_offenders, vmap, snap, n, limit, tol_obj
            )
        )
    if float_margin_failures or (exact_ok and resolution_ok is False):
        # one consolidated, plainly worded float-precision warning
        max_d = max((c.scale_d for c in constraints if c.penalized), default=1)
        reasons: list[str] = []
        if float_margin_failures:
            reasons.append(
                "it is not below the separation margin of constraint(s) "
                f"{list(float_margin_failures)} (raise QOPT_PENALTY_ALPHA to widen the margin)"
            )
        if exact_ok and resolution_ok is False:
            reasons.append(
                "a float ground state of the compiled model decodes to a sub-optimal point"
                if resolution_basis == "exhaustive"
                else f"it exceeds half the objective's granularity {float(granularity):.3g}"
            )
        warnings.append(
            "float precision: the compiled model's worst-case float energy tolerance is "
            f"{_render_up(tol_obj):.3g} objective units (energy scale {float(fm.norm_scale):.3g}, set "
            f"by penalty weights on integer-scaled constraints with scale up to {max_d}); "
            + "; ".join(reasons)
            + ". Optimality therefore cannot be certified from the QUBO "
            "(separation_certified=false); every answer is still audited against the original "
            "model. Rounding constraint data to fewer decimals shrinks the scale."
        )

    return {
        "energy_identity_checks": n_checks,
        "exhaustive": exhaustive,
        "witness_checked": witness_checked,
        # model-level: every constraint certified AND the float artifact
        # PROVEN able to resolve the objective AND the model not PROVEN
        # infeasible — the flag that may license "optimal".  Unknown float
        # resolution does not license it (QA-08); a model proven to have no
        # feasible assignment does not either, since T3 is conditional on a
        # feasible point existing (QA-21).  Undetermined feasibility
        # (feasible_exists None, above the exhaustive size) stays non-blocking.
        "separation_certified": bool(
            all_certified and resolution_ok is True and feasible_exists is not False
        ),
        "constraints_certified": bool(all_certified),
        "float_resolution_ok": resolution_ok,
        "float_resolution_basis": resolution_basis,
        # rigorous bounds are rendered rounded UP, the granularity rounded DOWN
        # (QA-13): the printed numbers are themselves valid bounds
        "objective_granularity": _render_down(granularity),
        "optimality_tolerance": _render_up(2 * tol_obj),
        "float_cast_bound": _render_up(fm.eps_total_norm * fm.norm_scale),
        "energy_identity_tolerance": _render_up(tol_obj),
        "granularity": [
            {
                "constraint": c.label,
                "scale_d": int(c.scale_d),
                "snapped": bool(c.snapped),
                "scaled": bool(c.scaled),
                "expanded": bool(c.expanded),
                "reachability": c.reachability,
            }
            for c in constraints
        ],
        "integer_variables": _integer_report(vmap),
        "tight_penalty": _tight_penalty_report(constraints, tight_bounds),
        "ground_state_optimal": ground_state_optimal,
        "feasible_exists": feasible_exists,
        "witness_source": witness_source,
    }


# ---------------------------------------------------------------------------
# compile_ir — the entry point
# ---------------------------------------------------------------------------


#: the one line the penalty report carries for every bounded integer, so a
#: reader of the report cannot conclude a bound was left unenforced
BOUNDS_ARE_STRUCTURAL_NOTE = (
    "bounds enforced structurally by the fixed-point encoding "
    "(every bitstring decodes inside [lower, upper]); "
    "no penalty term — do not add one"
)


def _integer_report(vmap: VariableMap) -> list[dict[str, Any]]:
    """One row per bounded-integer variable: the encoding it got, the
    resolution it buys, and whether that resolution is coarse."""
    rows: list[dict[str, Any]] = []
    for g in vmap.integer_groups:
        res = g.resolution
        rows.append(
            {
                "variable": g.name,
                "lower": float(g.lower),
                "upper": float(g.upper),
                "bits": g.bits,
                "levels": g.levels,
                "resolution": float(res),
                # the grid lands on whole numbers
                "integral_grid": bool(res.denominator == 1),
                # cannot represent every unit step of the declared range
                "coarse": bool(res > 1),
                "bounds_enforced_by": "encoding",
                "penalty_terms": 0,
            }
        )
    return rows


def _integer_warnings(vmap: VariableMap) -> list[str]:
    """Resolution warnings (QUBO_CORRECTNESS 2-A-4).  A coarse grid is not an
    error — it is the customer's bit-width choice — but it changes what
    "optimal" means, so it is said out loud."""
    out: list[str] = []
    for g in vmap.integer_groups:
        res = g.resolution
        if res > 1:
            out.append(
                f"bounded integer '{g.name}': {g.bits} bit(s) give {g.levels} "
                f"reachable amount(s) across [{_num_str(g.lower)}, {_num_str(g.upper)}] "
                f"at a resolution of {_num_str(res)}. Amounts between grid points "
                f"cannot be chosen, so the discrete optimum may miss the continuous "
                f"one by up to {_num_str(res / 2)} per unit of this variable's "
                f"objective weight. Raise its 'bits' for a finer grid (each bit "
                f"doubles the number of reachable amounts and costs one compiled "
                f"binary variable)."
            )
        if res.denominator != 1 and g.span.denominator == 1:
            out.append(
                f"bounded integer '{g.name}': {g.bits} bit(s) put the reachable "
                f"amounts on a non-integer grid of step {_num_str(res)} across "
                f"[{_num_str(g.lower)}, {_num_str(g.upper)}]; whole-number amounts "
                f"other than the two bounds are generally NOT reachable. Choose "
                f"'bits' so that 2**bits - 1 divides the span "
                f"({_num_str(g.span)}) if you need integer amounts."
            )
    return out


def _num_str(value: Fraction) -> str:
    fr = Fraction(value)
    return str(fr.numerator) if fr.denominator == 1 else f"{float(fr):.6g}"


def _tight_penalty_report(
    constraints: Sequence[CanonicalConstraint], tight: Mapping[str, Fraction]
) -> list[dict[str, Any]]:
    """Per constraint: the proven bound the compiler USED, the tight
    threshold enumeration found, and the ratio between them.  Reported, never
    applied — see ``_tight_penalty_bounds``."""
    rows: list[dict[str, Any]] = []
    for c in constraints:
        if c.label not in tight:
            continue
        p_star = tight[c.label]
        ratio = (c.M / p_star) if p_star > 0 else None
        rows.append(
            {
                "constraint": c.label,
                "compiler_bound": float(c.M),
                "compiler_bound_method": c.method,
                "tight_bound": float(p_star),
                "bound_ratio": (float(ratio) if ratio is not None else None),
                # M > P* strictly: at equality an infeasible state ties the optimum
                "separates": bool(c.M > p_star),
            }
        )
    return rows


def _penalty_report(
    constraints: Sequence[CanonicalConstraint], vmap: VariableMap
) -> list[dict[str, Any]]:
    report: list[dict[str, Any]] = []
    for c in constraints:
        report.append(
            {
                "constraint": c.label,
                "type": c.ir_type,
                "M": float(c.M),
                "method": c.method,
                "scale_d": int(c.scale_d),
                "separation_certified": bool(c.separation_certified),
                "margin": (float(c.margin) if c.margin is not None else None),
                "slack_bits": int(c.slack_bits),
                "reachability": c.reachability,
                "note": None,
            }
        )
    # Bounded-integer bounds get a row of their own with M = 0, so nobody
    # reading the penalty report concludes that a declared bound was dropped.
    for g in vmap.integer_groups:
        report.append(
            {
                "constraint": f"{g.name} ∈ [{_num_str(g.lower)}, {_num_str(g.upper)}]",
                "type": "bounded_integer",
                "M": 0.0,
                "method": "encoding",
                "scale_d": 1,
                "separation_certified": True,
                "margin": None,
                "slack_bits": 0,
                "reachability": "structural",
                "note": BOUNDS_ARE_STRUCTURAL_NOTE,
            }
        )
    return report


def compile_ir(
    ir: IR,
    *,
    settings: Optional[Settings] = None,
    max_vars: Optional[int] = None,
    witness: Optional[Mapping[str, Any]] = None,
) -> CompiledModel:
    """Lower a validated, sense-normalized IR to a verified ``CompiledModel``.

    ``max_vars`` is the deployment size guard, ``QOPT_MAX_VARS`` (``None`` =
    no gate); ``witness`` an optional
    feasible IR assignment (template baseline) checked in V6 and used as a V3
    probe.  Raises ``CompileError`` (``details.reason`` in
    ``PRECONDITION_FAILED`` / ``INFEASIBLE_CONSTRAINT`` /
    ``COMPILE_VERIFY_FAILED``) or ``ProblemTooLargeForTierError``."""
    settings = settings if settings is not None else get_settings()
    warnings: list[str] = []

    # Phase 0 — preconditions (never trust the caller)
    if ir.sense != "minimize":
        raise CompileError(
            "The model must be sense-normalized to 'minimize' before compiling.",
            stage="compiling",
            details={"reason": PRECONDITION_FAILED, "sense": ir.sense},
        )
    issues = lint_ir(ir)
    if issues:
        raise CompileError(
            f"The model failed semantic validation with {len(issues)} issue(s) "
            "and cannot be compiled.",
            stage="compiling",
            errors=issues,
            details={"reason": PRECONDITION_FAILED},
        )
    alpha = exact_fraction(settings.penalty_alpha)
    if alpha < 1:
        raise CompileError(
            "penalty_alpha must be >= 1.",
            stage="compiling",
            details={"reason": PRECONDITION_FAILED, "penalty_alpha": float(alpha)},
        )
    snap = int(settings.snap_max_denom)

    # Phase 1a — bounded integers: fixed-point groups and the affine form of
    # every IR variable over the atoms.  For an all-binary model this is the
    # identity map and nothing below can tell the difference.
    groups = integer_groups_for(ir, snap)
    names = atom_names(ir, groups)
    var_forms = variable_forms(ir, groups)
    index: Mapping[str, Any] = var_forms

    # Phase 1b — exact rationalization (objective, substituted onto the atoms)
    objective = rationalize_objective(ir, index, snap)
    denoised = denoised_coefficients(ir, snap)
    if denoised:
        # Representation noise stripped by snap_fraction rule (2): logged, not
        # warned — the customer meant the decimal, and the model now shows it.
        log_event(
            "coefficients_denoised",
            stage="compiling",
            count=len(denoised),
            examples=[
                {"path": path, "literal": repr(literal), "read_as": float(rational)}
                for path, literal, rational in denoised[:5]
            ],
        )

    # Phase 3 — canonicalization to integer equalities
    # (raises INFEASIBLE_CONSTRAINT / UNREACHABLE_EQUALITY)
    constraints = canonicalize_constraints(ir, index, settings)

    # Phase 2 — variable map (integer bits, then slack groups in constraint order)
    vmap = _build_variable_map([v.name for v in ir.variables], constraints, groups)
    n = vmap.n_qubits

    # Deployment size guard (QOPT_MAX_VARS) -- a memory limit, not a plan.
    if max_vars is not None and n > int(max_vars):
        raise ProblemTooLargeForTierError(
            f"This problem needs {n} binary variables, above this deployment's limit "
            f"of {int(max_vars)}. Reduce the problem size, or ask your operator to "
            f"raise QOPT_MAX_VARS.",
            stage="compiling",
            details={
                "n_binary_vars": n,
                "max_vars": int(max_vars),
                "cap_kind": "deployment",
                "setting": "QOPT_MAX_VARS",
            },
        )

    # Phase 4 — penalty weights + certificates.  Bounded-integer bounds are
    # NOT among them: they are carried by the encoding (see
    # ``BOUNDS_ARE_STRUCTURAL_NOTE`` in the penalty report).
    assign_penalties(constraints, objective, alpha)
    for c in constraints:
        warnings.extend(c.warnings)
    warnings.extend(_integer_warnings(vmap))

    # Phase 5 — exact polynomial assembly
    poly = _assemble(objective, constraints, vmap)

    # Phase 6 — normalization, the single float cast, diagnostics
    fm = _normalize_and_cast(poly)
    dr_warning = dynamic_range_warning(dynamic_range(poly.coefficients()))
    if dr_warning:
        warnings.append(dr_warning)
    bqm = _build_bqm(fm, vmap)
    offset = poly.constant
    # rigorous per-energy tolerance of the float artifact, objective units:
    # cast error + float64 summation error
    tol_obj = fm.tolerance_norm * fm.norm_scale
    float_margin_failures: list[str] = []
    for c in constraints:
        if c.separation_certified and c.margin is not None and c.margin <= 2 * tol_obj:
            # the exact margin exists but the float image cannot be trusted to
            # keep it: decertify (one consolidated warning is issued in _verify)
            c.separation_certified = False
            float_margin_failures.append(c.label)
    # Can the float artifact still tell feasible states apart?  Feasible
    # energies are exact objective values.  For decimal data they are all
    # multiples of 1/G (G = lcm of the objective denominators), so distinct
    # values differ by at least 1/G and the float ground state is an exact
    # ground state iff 2·tol < 1/G.  For non-decimal (dyadic) data G is
    # astronomically large and proves nothing -> "unknown" (None); the
    # exhaustive pass replaces both with a direct check when N is small.
    obj_denoms = [
        v.denominator
        for v in list(objective.linear.values()) + list(objective.quadratic.values()) + [objective.constant]
    ]
    granularity = Fraction(1, math.lcm(*obj_denoms)) if obj_denoms else Fraction(1)
    decimal_objective = all(d <= snap for d in obj_denoms)
    granularity_ok: Optional[bool] = (2 * tol_obj < granularity) if decimal_objective else None
    # When the granularity is unprovable, find out WHICH coefficients (as the
    # customer wrote them) are off the grid, so the warning can name them.
    precision_offenders: list[UnsnappableCoefficient] = (
        [] if decimal_objective or snap < 1 else unsnappable_objective_coefficients(ir, snap)
    )

    # Phase 7 — verification (always on)
    verification = _verify(
        ir, vmap, objective, constraints, poly, fm, bqm, offset, settings, witness, warnings,
        granularity_ok, granularity, float_margin_failures, var_forms, precision_offenders,
    )

    # Phase 8 — output
    return CompiledModel(
        bqm=bqm,
        variable_map=vmap,
        penalty_report=_penalty_report(constraints, vmap),
        n_binary_vars=n,
        norm_scale=float(fm.norm_scale),
        offset=float(offset),
        warnings=warnings,
        verification=verification,
        offset_exact=offset,
        norm_scale_exact=fm.norm_scale,
        snap_max_denom=snap,
        constraint_forms=list(constraints),
        exact_polynomial=poly,
    )


__all__ = [
    "COMPILE_VERIFY_FAILED",
    "PRECONDITION_FAILED",
    "CompiledModel",
    "ExactPolynomial",
    "compile_ir",
    "evaluate_ir_objective",
    "ir_constraint_violations",
    "penalized_energy",
]
