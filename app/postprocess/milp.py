"""IR -> mixed-integer linear program for the exact classical reference,
solved by HiGHS through ``scipy.optimize.milp`` (SPEC section 3 stage 5).

The MILP is built from the IR itself -- minimize-normalized, the original
variables and constraints -- never from the compiled QUBO, so on small models
it is also an independent check on the compiler.

Columns (every one with explicit bounds; SciPy's default is ``[0, inf)``):

* ``x`` -- one per binary, integer in ``[0, 1]``;
* ``k`` -- one per bounded integer, integer in ``[0, 2**bits - 1]``, the
  amount being ``lower + step*k`` with ``step`` the IR's own resolution, so
  the MILP ranges over exactly the grid the encoding and the audit use
  (fixed at 0 when ``lower == upper``);
* ``b`` -- the bits of an integer that appears in an integer x integer
  product or a square, tied to it by ``k = sum_j 2**j b_j``;
* ``z`` -- one per binary x binary product, continuous in ``[0, 1]`` with all
  three McCormick rows ``z <= x_i``, ``z <= x_j``, ``z >= x_i + x_j - 1``
  whatever the coefficient's sign, so ``z = x_i x_j`` at every integer point;
* ``w`` -- one per binary (or bit) x integer product, continuous in
  ``[0, K]`` with ``w <= K x``, ``w <= k``, ``w >= k - K(1 - x)``: exactly
  ``x k`` at every integer point.

An integer x integer product ``k_a k_b`` is ``sum_j 2**j (b_aj k_b)`` over the
bits of the factor with fewer bits; a square uses its own bits.

Exactness.  The objective and every row are scaled to integers.  When a
scaled row or the objective could reach ``2**53`` in magnitude, the model is
not solved at all (``NotApplicable``): a proof HiGHS found on a rounded model
would prove nothing about this one.  On the integer objective lattice,
HiGHS's dual bound rounded up is a bound on the optimum; ``reference.py``
accepts HiGHS's "optimal" only when the exact objective of the returned
point reaches that rounded bound, and re-checks every point exactly.

HiGHS runs with ``mip_rel_gap = 0``, a time limit and presolve on -- the
option names and the result fields (``status``, ``mip_dual_bound``,
``mip_gap``, ``mip_node_count``) as SciPy 1.15.3 defines them.  It is a
floating-point solver: its optimality proof is a floating-point proof.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Optional

import numpy as np

from app.compiler import exact_constraint_forms
from app.compiler.penalties import integer_groups_for
from app.ir.model import IR
from app.postprocess.decode import ObjectiveIndex
from app.postprocess.exact_dp import NotApplicable, lcm_denominator, tour_assignment

ZERO = Fraction(0)
ONE = Fraction(1)
#: every integer below this is exact in a double
EXACT_DOUBLE = 2**53
#: how far from an integer HiGHS may leave an integer column (its own
#: mip_feasibility_tolerance is 1e-6)
INTEGRALITY_TOL = 1e-5

MILP_METHOD = "milp"
TSP_MTZ_METHOD = "tsp_mtz_milp"


class MilpDecodeError(Exception):
    """HiGHS returned a point that is not integral where it must be."""


@dataclass
class MilpModel:
    """A built MILP.  ``objective(x) = unit * (c @ x) + offset`` exactly at
    every integer point, with ``c`` integral; ``decode`` turns a HiGHS point
    into IR values (0/1 per binary, the exact amount per bounded integer)."""

    method: str
    c: np.ndarray
    integrality: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    a_rows: np.ndarray
    a_cols: np.ndarray
    a_vals: np.ndarray
    row_lb: np.ndarray
    row_ub: np.ndarray
    unit: Fraction
    offset: Fraction
    decode: Callable[[np.ndarray], dict[str, Any]]
    detail: str

    @property
    def n_cols(self) -> int:
        return int(self.c.shape[0])

    @property
    def n_rows(self) -> int:
        return int(self.row_lb.shape[0])


@dataclass
class MilpRun:
    """What HiGHS reported, before any exact check.

    ``status`` is ``optimal``, ``time_limit``, ``infeasible`` or ``error``;
    ``assignments`` the decoded point (None when HiGHS returned none);
    ``lattice_bound`` HiGHS's dual bound on ``c @ x`` rounded up to the
    integer lattice (None when HiGHS gave no finite bound)."""

    status: str
    assignments: Optional[dict[str, Any]]
    lattice_bound: Optional[int]
    message: str
    node_count: Optional[int] = None


class _Builder:
    """Columns, rows and an objective in exact rationals, assembled into
    integer-scaled float arrays once complete."""

    def __init__(self, max_columns: int) -> None:
        self.max_columns = int(max_columns)
        self.lo: list[int] = []
        self.hi: list[int] = []
        self.integer: list[int] = []
        self.obj: dict[int, Fraction] = {}
        self.rows: list[tuple[dict[int, Fraction], Optional[Fraction], Optional[Fraction]]] = []

    def col(self, lo: int, hi: int, integer: bool) -> int:
        if len(self.lo) >= self.max_columns:
            raise NotApplicable(
                f"the MILP would need more than {self.max_columns} columns"
            )
        self.lo.append(int(lo))
        self.hi.append(int(hi))
        self.integer.append(1 if integer else 0)
        return len(self.lo) - 1

    def add_obj(self, col: int, coef: Fraction) -> None:
        if coef:
            self.obj[col] = self.obj.get(col, ZERO) + coef

    def row(
        self, coefs: dict[int, Fraction], lo: Optional[Fraction], hi: Optional[Fraction]
    ) -> None:
        self.rows.append(({c: Fraction(a) for c, a in coefs.items() if a}, lo, hi))

    def finish(
        self,
        method: str,
        offset: Fraction,
        decode: Callable[[np.ndarray], dict[str, Any]],
        detail: str,
    ) -> MilpModel:
        n = len(self.lo)
        hi = self.hi
        # the objective on its integer lattice: c_int / scale, reduced by the gcd
        nz = {col: c for col, c in self.obj.items() if c}
        scale = lcm_denominator(nz.values())
        ints = {col: int(c * scale) for col, c in nz.items()}
        g = 0
        for v in ints.values():
            g = math.gcd(g, v)
        g = g or 1
        c = np.zeros(n, dtype=np.float64)
        magnitude = 0
        for col, v in ints.items():
            c[col] = float(v // g)
            magnitude += abs(v // g) * max(abs(self.lo[col]), abs(hi[col]))
        if magnitude >= EXACT_DOUBLE:
            raise NotApplicable("the objective cannot be held exactly in double precision")
        # every row scaled to integer coefficients, exact in a double
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        row_lb: list[float] = []
        row_ub: list[float] = []
        for r, (coefs, lo, up) in enumerate(self.rows):
            bounds = [b for b in (lo, up) if b is not None]
            s = lcm_denominator(list(coefs.values()) + bounds)
            size = sum(abs(int(a * s)) * max(abs(self.lo[j]), abs(hi[j])) for j, a in coefs.items())
            size += max((abs(int(b * s)) for b in bounds), default=0)
            if size >= EXACT_DOUBLE:
                raise NotApplicable("a constraint row cannot be held exactly in double precision")
            for j, a in coefs.items():
                rows.append(r)
                cols.append(j)
                vals.append(float(int(a * s)))
            row_lb.append(-np.inf if lo is None else float(int(lo * s)))
            row_ub.append(np.inf if up is None else float(int(up * s)))
        return MilpModel(
            method=method,
            c=c,
            integrality=np.array(self.integer, dtype=np.uint8),
            lb=np.array(self.lo, dtype=np.float64),
            ub=np.array(hi, dtype=np.float64),
            a_rows=np.array(rows, dtype=np.int64),
            a_cols=np.array(cols, dtype=np.int64),
            a_vals=np.array(vals, dtype=np.float64),
            row_lb=np.array(row_lb, dtype=np.float64),
            row_ub=np.array(row_ub, dtype=np.float64),
            unit=Fraction(g, scale),
            offset=offset,
            decode=decode,
            detail=f"{n} columns, {len(self.rows)} rows",
        )


def _integral(value: float, name: str, lo: int, hi: int) -> int:
    r = int(round(float(value)))
    if abs(float(value) - r) > INTEGRALITY_TOL or not (lo <= r <= hi):
        raise MilpDecodeError(f"HiGHS returned {value!r} for {name}, not an integer in [{lo}, {hi}]")
    return r


# ---------------------------------------------------------------------------
# the general converter
# ---------------------------------------------------------------------------


def build_ir_milp(ir: IR, snap_max_denom: int, *, max_columns: int) -> MilpModel:
    """The IR as a MILP (see the module docstring).  Raises ``NotApplicable``
    when it would exceed ``max_columns`` or cannot be held exactly."""
    snap = int(snap_max_denom)
    index = ObjectiveIndex(ir, snap)
    groups = {g.name: g for g in integer_groups_for(ir, snap)}
    b = _Builder(max_columns)
    xcol = {name: b.col(0, 1, True) for name in index.binary_names}
    kcol: dict[str, int] = {}
    kmax: dict[str, int] = {}
    low: dict[str, Fraction] = {}
    step: dict[str, Fraction] = {}
    for name in index.integer_names:
        g = groups[name]
        step[name] = Fraction(g.resolution)
        low[name] = Fraction(g.lower)
        kmax[name] = g.levels - 1 if step[name] else 0
        kcol[name] = b.col(0, kmax[name], True)

    def amount(name: str) -> tuple[Fraction, dict[int, Fraction]]:
        """A variable's value as ``constant + sum coef * column``."""
        if name in xcol:
            return ZERO, {xcol[name]: ONE}
        return low[name], ({kcol[name]: step[name]} if step[name] else {})

    zcol: dict[tuple[int, int], int] = {}
    wcol: dict[tuple[int, str], int] = {}
    bits: dict[str, list[int]] = {}

    def z_of(ca: int, cb: int) -> int:
        key = (min(ca, cb), max(ca, cb))
        if key not in zcol:
            z = b.col(0, 1, False)
            b.row({z: ONE, ca: -ONE}, None, ZERO)
            b.row({z: ONE, cb: -ONE}, None, ZERO)
            b.row({z: ONE, ca: -ONE, cb: -ONE}, -ONE, None)
            zcol[key] = z
        return zcol[key]

    def w_of(bin_col: int, name: str) -> int:
        """``w = (binary or bit column) * k_name``, McCormick with k's bound K."""
        key = (bin_col, name)
        if key not in wcol:
            big = kmax[name]
            w = b.col(0, big, False)
            k = kcol[name]
            b.row({w: ONE, bin_col: Fraction(-big)}, None, ZERO)
            b.row({w: ONE, k: -ONE}, None, ZERO)
            b.row({w: ONE, k: -ONE, bin_col: Fraction(-big)}, Fraction(-big), None)
            wcol[key] = w
        return wcol[key]

    def bits_of(name: str) -> list[int]:
        if name not in bits:
            cols = [b.col(0, 1, True) for _ in range(groups[name].bits)]
            link = {kcol[name]: ONE}
            for j, col in enumerate(cols):
                link[col] = Fraction(-(1 << j))
            b.row(link, ZERO, ZERO)
            bits[name] = cols
        return bits[name]

    offset = index.constant
    for name, c in index.linear.items():
        if c:
            const, lin = amount(name)
            offset += c * const
            for col, a in lin.items():
                b.add_obj(col, c * a)
    for name, c in index.square.items():  # bounded-integer squares
        if not c:
            continue
        lo, r = low[name], step[name]
        offset += c * lo * lo
        if r:
            b.add_obj(kcol[name], 2 * c * lo * r)
            for j, bit in enumerate(bits_of(name)):  # k^2 = sum_j 2^j b_j k
                b.add_obj(w_of(bit, name), c * r * r * (1 << j))
    seen: set[tuple[str, str]] = set()
    for first, nbrs in index.adj.items():
        for second, c in nbrs.items():
            pair = (first, second) if first < second else (second, first)
            if not c or pair in seen:
                continue
            seen.add(pair)
            p, q = pair
            if p in xcol and q in xcol:
                b.add_obj(z_of(xcol[p], xcol[q]), c)
            elif p in xcol or q in xcol:
                x, y = (p, q) if p in xcol else (q, p)
                b.add_obj(xcol[x], c * low[y])
                if step[y]:
                    b.add_obj(w_of(xcol[x], y), c * step[y])
            else:
                offset += c * low[p] * low[q]
                if step[q]:
                    b.add_obj(kcol[q], c * low[p] * step[q])
                if step[p]:
                    b.add_obj(kcol[p], c * low[q] * step[p])
                if step[p] and step[q]:
                    small, other = (p, q) if (groups[p].bits, p) <= (groups[q].bits, q) else (q, p)
                    for j, bit in enumerate(bits_of(small)):
                        b.add_obj(w_of(bit, other), c * step[p] * step[q] * (1 << j))

    for form in exact_constraint_forms(ir, snap):
        coefs: dict[int, Fraction] = {}
        rhs = form.rhs - form.offset
        for name, a in form.terms:
            const, lin = amount(name)
            rhs -= a * const
            for col, v in lin.items():
                coefs[col] = coefs.get(col, ZERO) + a * v
        if form.relation == "==":
            b.row(coefs, rhs, rhs)
        elif form.relation == "<=":
            b.row(coefs, None, rhs)
        else:
            b.row(coefs, rhs, None)

    def decode(x: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, col in xcol.items():
            out[name] = _integral(x[col], name, 0, 1)
        for name, col in kcol.items():
            out[name] = low[name] + step[name] * _integral(x[col], name, 0, kmax[name])
        return out

    return b.finish(MILP_METHOD, offset, decode, "")


# ---------------------------------------------------------------------------
# TSP: Miller-Tucker-Zemlin on the distance matrix
# ---------------------------------------------------------------------------


def build_tsp_mtz(
    dist: list[list[Fraction]], constant: Fraction, *, max_columns: int
) -> MilpModel:
    """The tour as an arc MILP: ``y_ij`` binary for every ordered pair, one
    arc out of and into every city, and the MTZ order rows
    ``u_i - u_j + (n-1) y_ij <= n-2`` (``u_i`` continuous in ``[1, n-1]``,
    city 0 the depot) that forbid subtours.  Directions are kept, so an
    asymmetric matrix is solved as given.  ``decode`` returns the tour as the
    tsp template's city-by-position values."""
    n = len(dist)
    b = _Builder(max_columns)
    y = {(i, j): b.col(0, 1, True) for i in range(n) for j in range(n) if i != j}
    u = {i: b.col(1, n - 1, False) for i in range(1, n)}
    for (i, j), col in y.items():
        b.add_obj(col, dist[i][j])
    for i in range(n):
        b.row({y[i, j]: ONE for j in range(n) if j != i}, ONE, ONE)
    for j in range(n):
        b.row({y[i, j]: ONE for i in range(n) if i != j}, ONE, ONE)
    for i in range(1, n):
        for j in range(1, n):
            if i != j:
                b.row({u[i]: ONE, u[j]: -ONE, y[i, j]: Fraction(n - 1)}, None, Fraction(n - 2))

    def decode(x: np.ndarray) -> dict[str, Any]:
        succ: dict[int, int] = {}
        for (i, j), col in y.items():
            if _integral(x[col], f"arc {i}->{j}", 0, 1):
                if i in succ:
                    raise MilpDecodeError(f"city {i} has two outgoing arcs")
                succ[i] = j
        tour = [0]
        while len(tour) < n:
            nxt = succ.get(tour[-1])
            if nxt is None or nxt in tour:
                raise MilpDecodeError("the arcs HiGHS returned do not form one tour")
            tour.append(nxt)
        if succ.get(tour[-1]) != 0:
            raise MilpDecodeError("the arcs HiGHS returned do not close the tour")
        return tour_assignment(n, tour)

    return b.finish(TSP_MTZ_METHOD, constant, decode, f"{n} cities")


# ---------------------------------------------------------------------------
# solving
# ---------------------------------------------------------------------------


def _milp(*args: Any, **kwargs: Any) -> Any:
    """``scipy.optimize.milp`` (HiGHS), imported on first use.  One seam so a
    test can stand in for HiGHS."""
    from scipy.optimize import milp

    return milp(*args, **kwargs)


def lattice_ceiling(bound: Any) -> Optional[int]:
    """HiGHS's dual bound on the integer objective ``c @ x`` rounded up to the
    lattice -- the smallest integer the optimum can take -- allowing the bound
    a small floating-point excess.  None for a missing or non-finite bound."""
    if bound is None:
        return None
    try:
        value = float(bound)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return int(math.ceil(value - max(1e-6, 1e-9 * abs(value))))


def solve_milp(model: MilpModel, *, time_limit_s: float) -> MilpRun:
    """Run HiGHS on ``model`` and map its outcome.  SciPy's status 2 also
    covers a model HiGHS could not load, so "infeasible" is reported only on
    HiGHS's own infeasibility messages; with every column bounded, "unbounded
    or infeasible" can only mean infeasible."""
    from scipy.optimize import Bounds, LinearConstraint
    from scipy.sparse import csc_array

    constraints = None
    if model.n_rows:
        matrix = csc_array(
            (model.a_vals, (model.a_rows, model.a_cols)), shape=(model.n_rows, model.n_cols)
        )
        constraints = LinearConstraint(matrix, model.row_lb, model.row_ub)
    # a fresh dict per call: milp() pops keys out of the one it is handed
    options = {"mip_rel_gap": 0.0, "time_limit": float(time_limit_s), "presolve": True}
    res = _milp(
        model.c,
        integrality=model.integrality,
        bounds=Bounds(model.lb, model.ub),
        constraints=constraints,
        options=options,
    )
    status = int(getattr(res, "status", 4))
    message = str(getattr(res, "message", "") or "")
    nodes = getattr(res, "mip_node_count", None)
    nodes = int(nodes) if isinstance(nodes, (int, np.integer)) else None
    if status == 0:
        kind = "optimal"
    elif status == 1:
        kind = "time_limit"
    elif (status == 2 and message.startswith("The problem is infeasible")) or (
        status == 4 and "unbounded or infeasible" in message
    ):
        return MilpRun("infeasible", None, None, message, nodes)
    else:
        return MilpRun("error", None, None, message, nodes)
    x = getattr(res, "x", None)
    if x is None:
        if kind == "optimal":
            return MilpRun("error", None, None, "HiGHS reported an optimum but returned no point", nodes)
        return MilpRun(kind, None, None, message, nodes)
    try:
        assignments = model.decode(np.asarray(x, dtype=np.float64))
    except MilpDecodeError as exc:
        return MilpRun("error", None, None, str(exc), nodes)
    return MilpRun(kind, assignments, lattice_ceiling(getattr(res, "mip_dual_bound", None)), message, nodes)


__all__ = [
    "MILP_METHOD",
    "TSP_MTZ_METHOD",
    "MilpDecodeError",
    "MilpModel",
    "MilpRun",
    "build_ir_milp",
    "build_tsp_mtz",
    "lattice_ceiling",
    "solve_milp",
]
