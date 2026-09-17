"""Encoding library + invertible VariableMap (QUBO_CORRECTNESS Phase 2, Phase 3-5, V2).

* ``slack_weights(U)`` — the closed-form log/binary slack encoding with weights
  ``1, 2, 4, …, 2^(m−1), U − (2^m − 1)`` (``m = floor(log2 U)``).  Totality
  (every bitstring decodes into ``[0, U]``) and surjectivity (every value in
  ``[0, U]`` has a preimage) are proven by exhaustion in
  ``tests/test_encodings.py`` and re-asserted per instance by
  ``check_slack_group`` (the V2 invariant logic lives here).
* ``encode_slack`` / ``decode_slack`` — constructive inverse pair.
* ``IntegerGroup`` — the fixed-point expansion of ONE bounded integer
  variable, ``y = lower + resolution · Σ_j 2^j b_j`` over ``bits`` binary
  variables named ``__int_<name>_<bit>``.  Bounds hold **structurally**: the
  decoded value of every bitstring lies in ``[lower, upper]`` and both ends
  are attained, so a bound never becomes a penalty term.
* ``VariableMap`` — the ordered bijection IR variable ``i`` <-> qubit ``i``,
  then every integer variable's bits, then appended slack groups
  (``__slack_<label>_<bit>``); ``inverse`` is the single decode inverse used
  by postprocess; ``encode`` is its right inverse; ``to_dict`` /
  ``from_dict`` make it JSON-serializable.

Exact arithmetic only — Python ints and ``Fraction``.  Floats appear solely
in the JSON rendering of an integer group, next to the exact
numerator/denominator pair that ``from_dict`` reads back.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Iterable, Mapping, Optional, Sequence

SLACK_PREFIX = "__slack_"
INT_PREFIX = "__int_"


# ---------------------------------------------------------------------------
# Slack encoding (closed form)
# ---------------------------------------------------------------------------


def slack_weights(upper: int) -> list[int]:
    """Integer weights encoding every value of ``[0, upper]`` with zero invalid
    codewords.  ``upper = 0`` -> no bits.  For ``upper >= 1``:
    ``m = floor(log2 upper)``, weights ``1, 2, …, 2^(m−1)`` plus a coarse bit
    ``upper − (2^m − 1)`` (which lies in ``[1, 2^m]``)."""
    upper = int(upper)
    if upper < 0:
        raise ValueError(f"slack upper bound must be >= 0, got {upper}")
    if upper == 0:
        return []
    m = upper.bit_length() - 1  # floor(log2 upper)
    weights = [1 << i for i in range(m)]
    weights.append(upper - ((1 << m) - 1))
    return weights


def slack_bit_count(upper: int) -> int:
    """Number of slack bits ``slack_weights(upper)`` uses (``upper.bit_length()``)."""
    upper = int(upper)
    if upper < 0:
        raise ValueError(f"slack upper bound must be >= 0, got {upper}")
    return upper.bit_length()


def decode_slack(weights: Sequence[int], bits: Sequence[int]) -> int:
    """Σ w_j b_j — total over every bit vector of the right length."""
    if len(weights) != len(bits):
        raise ValueError(
            f"expected {len(weights)} slack bits, got {len(bits)}"
        )
    return sum(int(w) for w, b in zip(weights, bits) if _as_bit(b, "slack"))


def encode_slack(upper: int, value: int) -> list[int]:
    """Constructive preimage of ``value`` under ``slack_weights(upper)``.

    Proof it is total on ``[0, upper]``: with ``c = upper − 2^m + 1 <= 2^m``,
    if ``value >= c`` take the coarse bit; the remainder ``value − c`` is at
    most ``2^m − 1`` and is written in binary on the power bits.  Otherwise
    ``value < c <= 2^m`` is itself at most ``2^m − 1``.
    """
    upper = int(upper)
    value = int(value)
    if not 0 <= value <= upper:
        raise ValueError(f"slack value {value} outside [0, {upper}]")
    weights = slack_weights(upper)
    if not weights:
        return []
    m = len(weights) - 1
    coarse = weights[-1]
    bits = [0] * len(weights)
    remainder = value
    if remainder >= coarse:
        bits[-1] = 1
        remainder -= coarse
    assert 0 <= remainder <= (1 << m) - 1
    for j in range(m):
        bits[j] = (remainder >> j) & 1
    assert decode_slack(weights, bits) == value
    return bits


def check_slack_group(weights: Sequence[int], upper: int) -> list[str]:
    """V2 — the per-instance hypotheses of the totality/surjectivity lemma.
    Returns a list of violated invariants (empty when the group is sound)."""
    problems: list[str] = []
    weights = [int(w) for w in weights]
    upper = int(upper)
    expected = slack_weights(upper)
    if weights != expected:
        problems.append(
            f"weights {weights} differ from closed form {expected} for U={upper}"
        )
    if len(weights) != slack_bit_count(upper):
        problems.append(
            f"{len(weights)} bits but U={upper} needs {slack_bit_count(upper)}"
        )
    if any(w < 1 for w in weights):
        problems.append(f"non-positive weight in {weights}")
    if sum(weights) != upper:
        problems.append(f"weights sum to {sum(weights)}, expected U={upper}")
    return problems


# ---------------------------------------------------------------------------
# Bounded integer encoding (fixed point)
# ---------------------------------------------------------------------------


def integer_bit_name(name: str, bit: int) -> str:
    """``__int_<name>_<bit>``.  IR names match ``^[A-Za-z]…`` so a leading
    underscore can never collide with a user variable, and the prefix differs
    from ``__slack_`` so the two generated families cannot collide either."""
    return f"{INT_PREFIX}{name}_{int(bit)}"


def integer_resolution(lower: Any, upper: Any, bits: int) -> Fraction:
    """``(upper − lower) / (2^bits − 1)`` — the spacing of the reachable grid.

    ``2^bits`` points span ``[lower, upper]`` inclusive, so a value is
    representable iff it equals ``lower + t · resolution`` for an integer
    ``t ∈ [0, 2^bits − 1]``."""
    bits = int(bits)
    if bits < 1:
        raise ValueError(f"a bounded integer needs at least 1 bit, got {bits}")
    return (Fraction(upper) - Fraction(lower)) / ((1 << bits) - 1)


@dataclass(frozen=True)
class IntegerGroup:
    """One bounded-integer variable's fixed-point expansion.

    ``value(b) = lower + resolution · Σ_j 2^j b_j`` with
    ``resolution = (upper − lower) / (2^bits − 1)``.

    *Totality and surjectivity onto the grid are structural*: ``Σ_j 2^j b_j``
    ranges over exactly ``[0, 2^bits − 1]`` — no invalid codeword, no gap — so
    every decoded value lies in ``[lower, upper]`` and both bounds are
    attained.  **A declared bound therefore never becomes a penalty term.**"""

    name: str
    bit_names: tuple[str, ...]
    lower: Fraction
    upper: Fraction

    def __post_init__(self) -> None:
        problems = check_integer_group(self)
        if problems:
            raise ValueError(
                f"integer group {self.name!r} is malformed: " + "; ".join(problems)
            )

    # --- shape -------------------------------------------------------------

    @property
    def bits(self) -> int:
        return len(self.bit_names)

    @property
    def levels(self) -> int:
        """Number of representable values, ``2^bits``."""
        return 1 << self.bits

    @property
    def resolution(self) -> Fraction:
        return integer_resolution(self.lower, self.upper, self.bits)

    @property
    def span(self) -> Fraction:
        return Fraction(self.upper) - Fraction(self.lower)

    @property
    def weights(self) -> tuple[Fraction, ...]:
        """Coefficient of each bit in the affine form (``resolution · 2^j``)."""
        r = self.resolution
        return tuple(r * (1 << j) for j in range(self.bits))

    # --- decode / encode ---------------------------------------------------

    def level(self, sample: Mapping[str, Any]) -> int:
        """``Σ_j 2^j b_j`` — the integer index of the decoded grid point."""
        total = 0
        for j, n in enumerate(self.bit_names):
            if _as_bit(sample.get(n, 0), n):
                total += 1 << j
        return total

    def decode(self, sample: Mapping[str, Any]) -> Fraction:
        """The decoded AMOUNT (exact).  Total over any bit dict."""
        return Fraction(self.lower) + self.resolution * self.level(sample)

    def decode_level(self, level: int) -> Fraction:
        return Fraction(self.lower) + self.resolution * int(level)

    def level_of(self, value: Any) -> int:
        """Nearest representable level of ``value``, clamped into range.
        Exact for on-grid values (used to encode witnesses and baselines)."""
        r = self.resolution
        if r == 0:
            return 0
        t = (Fraction(value) - Fraction(self.lower)) / r
        # round-half-up on an exact rational, then clamp into [0, 2^bits − 1]
        n = (2 * t.numerator + t.denominator) // (2 * t.denominator)
        return max(0, min((1 << self.bits) - 1, int(n)))

    def encode(self, value: Any) -> dict[str, int]:
        """Bit dict for the nearest representable value (right inverse of
        ``decode`` on the grid)."""
        t = self.level_of(value)
        return {n: (t >> j) & 1 for j, n in enumerate(self.bit_names)}

    def represents(self, value: Any) -> bool:
        """True when ``value`` sits exactly on the reachable grid."""
        return self.decode(self.encode(value)) == Fraction(value)

    # --- serialization -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        lo, hi, r = Fraction(self.lower), Fraction(self.upper), self.resolution
        return {
            "name": self.name,
            "bit_names": list(self.bit_names),
            "bits": self.bits,
            "lower": float(lo),
            "upper": float(hi),
            "resolution": float(r),
            "levels": self.levels,
            # exact rationals, so the JSON round trip is lossless
            "lower_exact": [lo.numerator, lo.denominator],
            "upper_exact": [hi.numerator, hi.denominator],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "IntegerGroup":
        def _exact(key: str, fallback: str) -> Fraction:
            pair = data.get(key)
            if pair is not None:
                return Fraction(int(pair[0]), int(pair[1]))
            return Fraction(data[fallback])

        return cls(
            name=str(data["name"]),
            bit_names=tuple(str(n) for n in data["bit_names"]),
            lower=_exact("lower_exact", "lower"),
            upper=_exact("upper_exact", "upper"),
        )


def check_integer_group(group: "IntegerGroup") -> list[str]:
    """The per-instance hypotheses of the bounds-are-structural lemma.
    Returns a list of violated invariants (empty when the group is sound)."""
    problems: list[str] = []
    bits = len(group.bit_names)
    if bits < 1:
        return ["a bounded integer needs at least 1 bit"]
    if len(set(group.bit_names)) != bits:
        problems.append(f"duplicate bit name in {list(group.bit_names)}")
    expected = [integer_bit_name(group.name, j) for j in range(bits)]
    if list(group.bit_names) != expected:
        problems.append(f"bit names {list(group.bit_names)} differ from {expected}")
    if Fraction(group.upper) < Fraction(group.lower):
        problems.append(
            f"upper bound {group.upper} is below lower bound {group.lower}"
        )
    return problems


# ---------------------------------------------------------------------------
# VariableMap
# ---------------------------------------------------------------------------


def _as_bit(value: Any, name: str) -> int:
    """Coerce a sample value to 0/1 (bool, int, float, numpy scalars accepted);
    anything else is a programming error, never silently decoded."""
    try:
        iv = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"qubit {name!r} has non-binary value {value!r}") from exc
    if iv not in (0, 1) or iv != value:
        raise ValueError(f"qubit {name!r} has non-binary value {value!r}")
    return iv


def slack_bit_name(label: str, bit: int) -> str:
    """``__slack_<label>_<bit>``.  IR names match ``^[A-Za-z]…`` so a leading
    underscore can never collide with a user variable; ``str(int)`` contains no
    underscore so ``(label, bit)`` -> name is injective."""
    return f"{SLACK_PREFIX}{label}_{int(bit)}"


@dataclass(frozen=True)
class SlackGroup:
    """One inequality's slack: ``s = Σ integer_weights[j] · bit_j`` in scaled
    units (``s / scale_d`` in original units), ``s ∈ [0, upper]``."""

    label: str
    bit_names: tuple[str, ...]
    integer_weights: tuple[int, ...]
    scale_d: int
    upper: int

    def __post_init__(self) -> None:
        if len(self.bit_names) != len(self.integer_weights):
            raise ValueError("bit_names and integer_weights length mismatch")
        problems = check_slack_group(self.integer_weights, self.upper)
        if problems:
            raise ValueError(
                f"slack group {self.label!r} violates V2: " + "; ".join(problems)
            )

    def decode(self, sample: Mapping[str, Any]) -> int:
        bits = [_as_bit(sample.get(n, 0), n) for n in self.bit_names]
        return decode_slack(self.integer_weights, bits)

    def encode(self, value: int) -> dict[str, int]:
        bits = encode_slack(self.upper, value)
        return dict(zip(self.bit_names, bits))

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "bit_names": list(self.bit_names),
            "integer_weights": list(self.integer_weights),
            "scale_d": int(self.scale_d),
            "upper": int(self.upper),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SlackGroup":
        return cls(
            label=str(data["label"]),
            bit_names=tuple(str(n) for n in data["bit_names"]),
            integer_weights=tuple(int(w) for w in data["integer_weights"]),
            scale_d=int(data["scale_d"]),
            upper=int(data["upper"]),
        )


class VariableMap:
    """Ordered bijection over qubits, in three blocks:

    1. binary IR variables, in declaration order (qubit ``i`` <-> variable ``i``);
    2. every bounded-integer variable's bits, in declaration order;
    3. every slack group's bits, in constraint order.

    Blocks 1 and 2 together are the **atoms** — the free binaries the model is
    actually defined over.  ``inverse(sample)`` is total: any bit dict over
    the qubit names decodes (missing bits default to 0, unknown keys are
    ignored).  ``encode`` is the right inverse
    (``inverse(encode(v, s)) == (v, s)`` for on-grid values)."""

    def __init__(
        self,
        ir_var_names: Sequence[str],
        slack_groups: Sequence[SlackGroup] = (),
        integer_groups: Sequence[IntegerGroup] = (),
    ) -> None:
        self.ir_var_names: list[str] = [str(n) for n in ir_var_names]
        self.integer_groups: list[IntegerGroup] = list(integer_groups)
        self.slack_groups: list[SlackGroup] = list(slack_groups)
        self.qubit_names: list[str] = list(self.ir_var_names)
        for ig in self.integer_groups:
            self.qubit_names.extend(ig.bit_names)
        self._n_atoms = len(self.qubit_names)
        for g in self.slack_groups:
            self.qubit_names.extend(g.bit_names)
        self._index: dict[str, int] = {}
        for i, name in enumerate(self.qubit_names):
            if name in self._index:
                raise ValueError(f"duplicate qubit name {name!r}")
            self._index[name] = i
        self._group_by_label: dict[str, SlackGroup] = {}
        for g in self.slack_groups:
            if g.label in self._group_by_label:
                raise ValueError(f"duplicate slack group label {g.label!r}")
            self._group_by_label[g.label] = g
        self._integer_by_name: dict[str, IntegerGroup] = {}
        for ig in self.integer_groups:
            if ig.name in self._integer_by_name:
                raise ValueError(f"duplicate integer group name {ig.name!r}")
            if ig.name in self.ir_var_names:
                raise ValueError(f"integer group {ig.name!r} shadows a binary variable")
            self._integer_by_name[ig.name] = ig

    # --- shape -------------------------------------------------------------

    @property
    def n_ir_vars(self) -> int:
        """Binary IR variables (block 1)."""
        return len(self.ir_var_names)

    @property
    def n_integer_vars(self) -> int:
        return len(self.integer_groups)

    @property
    def n_integer_bits(self) -> int:
        return sum(len(g.bit_names) for g in self.integer_groups)

    @property
    def n_atoms(self) -> int:
        """Free binaries the model is defined over (blocks 1 + 2)."""
        return self._n_atoms

    @property
    def n_slack_bits(self) -> int:
        return sum(len(g.bit_names) for g in self.slack_groups)

    @property
    def n_qubits(self) -> int:
        return len(self.qubit_names)

    @property
    def atom_names(self) -> list[str]:
        return self.qubit_names[: self._n_atoms]

    @property
    def value_names(self) -> list[str]:
        """Every IR variable name (binary then bounded integer), in order."""
        return self.ir_var_names + [g.name for g in self.integer_groups]

    def index_of(self, name: str) -> int:
        return self._index[name]

    def slack_group(self, label: str) -> SlackGroup:
        return self._group_by_label[label]

    def integer_group(self, name: str) -> IntegerGroup:
        return self._integer_by_name[name]

    def slack_bit_names(self) -> list[str]:
        return self.qubit_names[self._n_atoms :]

    # --- inverse / encode ---------------------------------------------------

    def inverse(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        """Bit dict -> ``{"assignments": {binary_var: 0|1},
        "amounts": {integer_var: Fraction}, "values": both merged,
        "slack": {label: int}}``.

        ``values`` is what the feasibility audit and the objective are
        evaluated on: **decoded amounts, never bits.**"""
        assignments = {
            name: _as_bit(sample.get(name, 0), name) for name in self.ir_var_names
        }
        amounts = {g.name: g.decode(sample) for g in self.integer_groups}
        values: dict[str, Any] = dict(assignments)
        values.update(amounts)
        slack = {g.label: g.decode(sample) for g in self.slack_groups}
        return {
            "assignments": assignments,
            "amounts": amounts,
            "values": values,
            "slack": slack,
        }

    def encode(
        self,
        assignments: Mapping[str, Any],
        slack_values: Optional[Mapping[str, int]] = None,
    ) -> dict[str, int]:
        """IR values (binary 0/1 and integer AMOUNTS, keyed by variable name)
        plus optional slack integers per label -> bit dict over every qubit.
        Missing binaries and slack labels default to 0; a missing integer
        variable defaults to its lower bound.  Integer amounts are snapped to
        the nearest representable grid point."""
        bits: dict[str, int] = {
            name: _as_bit(assignments.get(name, 0), name) for name in self.ir_var_names
        }
        for ig in self.integer_groups:
            raw = assignments.get(ig.name, ig.lower)
            bits.update(ig.encode(ig.lower if raw is None else raw))
        slack_values = slack_values or {}
        for label in slack_values:
            if label not in self._group_by_label:
                raise KeyError(f"unknown slack label {label!r}")
        for g in self.slack_groups:
            bits.update(g.encode(int(slack_values.get(g.label, 0))))
        return bits

    def bits_to_vector(self, sample: Mapping[str, Any]) -> list[int]:
        """Bit dict -> list in qubit order (missing -> 0)."""
        return [_as_bit(sample.get(n, 0), n) for n in self.qubit_names]

    def vector_to_bits(self, vector: Iterable[Any]) -> dict[str, int]:
        vec = list(vector)
        if len(vec) != self.n_qubits:
            raise ValueError(f"expected {self.n_qubits} bits, got {len(vec)}")
        return {n: _as_bit(v, n) for n, v in zip(self.qubit_names, vec)}

    # --- serialization -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "ir_var_names": list(self.ir_var_names),
            "integer_groups": [g.to_dict() for g in self.integer_groups],
            "slack_groups": [g.to_dict() for g in self.slack_groups],
            "qubit_names": list(self.qubit_names),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VariableMap":
        vmap = cls(
            [str(n) for n in data["ir_var_names"]],
            [SlackGroup.from_dict(g) for g in data.get("slack_groups", [])],
            [IntegerGroup.from_dict(g) for g in data.get("integer_groups", [])],
        )
        stored = data.get("qubit_names")
        if stored is not None and list(stored) != vmap.qubit_names:
            raise ValueError("qubit_names in payload do not match the reconstructed map")
        return vmap

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VariableMap):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __repr__(self) -> str:
        return (
            f"VariableMap(n_ir_vars={self.n_ir_vars}, "
            f"n_integer_bits={self.n_integer_bits}, "
            f"n_slack_bits={self.n_slack_bits}, groups={len(self.slack_groups)})"
        )


__all__ = [
    "INT_PREFIX",
    "SLACK_PREFIX",
    "IntegerGroup",
    "SlackGroup",
    "VariableMap",
    "check_integer_group",
    "check_slack_group",
    "decode_slack",
    "encode_slack",
    "integer_bit_name",
    "integer_resolution",
    "slack_bit_count",
    "slack_bit_name",
    "slack_weights",
]
