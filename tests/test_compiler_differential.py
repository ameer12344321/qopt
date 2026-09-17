"""Differential suite for ``app/compiler`` (QUBO_CORRECTNESS § 5, qubo-adversary).

Small random IRs are lowered TWICE by unrelated implementations:

* QOPT ``compile_ir`` (the artifact under test), and
* my own ``qiskit_optimization.QuadraticProgram`` built straight from the IR
  (my own integer scaling of the constraints, my own sense mapping) fed to
  ``QuadraticProgramToQubo`` — an implementation that shares no code, no
  penalty convention and no slack encoding with QOPT.

Both QUBOs are enumerated exhaustively (float energies), their argmins are
DECODED to IR assignments, and the decoded assignments / objectives are
compared with each other and with a brute-force IR-space optimum (my own
exact evaluator under the declared decimal-snap semantics — re-implemented
here, never imported from ``app/``).  Coefficients are never compared: the
two penalty conventions legitimately differ.

qiskit's automatic penalty is *its* claim; when its own argmin decodes
infeasible the instance is counted (printed) and does not indict QOPT.
"""

from __future__ import annotations

import itertools
import random
import time
from fractions import Fraction
from typing import Any, Optional

import numpy as np
import pytest
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo

from app.compiler import compile_ir
from app.config import Settings
from app.errors import CompileError
from app.ir.model import IR, Constraint, LinearTerm, Objective, QuadraticTerm, Variable
from app.ir.validate import validate_ir

SNAP_DENOM = 10**6
ZERO = Fraction(0)
MAX_QISKIT_VARS = 18


def S(**kw: Any) -> Settings:
    return Settings(_env_file=None, **kw)


# ---------------------------------------------------------------------------
# Oracle (independent)
# ---------------------------------------------------------------------------


def _terminating(denominator: int) -> bool:
    while denominator % 2 == 0:
        denominator //= 2
    while denominator % 5 == 0:
        denominator //= 5
    return denominator == 1


def snap(x: Any, denom: int = SNAP_DENOM) -> Fraction:
    """Declared semantics, re-implemented: exact float round-trip first; else
    the same test on the float re-read at 15 significant digits (binary64's
    faithful precision), accepted only for a terminating decimal on the grid;
    else the exact dyadic."""
    exact = Fraction(x) if isinstance(x, int) else Fraction(float(x))
    if exact.denominator == 1 or denom < 1:
        return exact
    cand = exact.limit_denominator(denom)
    if cand == exact or float(cand) == float(exact):
        return cand
    faithful = float(f"{float(x):.15g}")
    if faithful != float(x):
        ex2 = Fraction(faithful)
        c2 = ex2 if ex2.denominator == 1 else ex2.limit_denominator(denom)
        if (c2 == ex2 or float(c2) == faithful) and c2.denominator <= denom and _terminating(c2.denominator):
            return c2
    return exact


def ir_objective(ir: IR, x: dict[str, int]) -> Fraction:
    total = snap(ir.objective.constant)
    for t in ir.objective.linear:
        if x.get(t.var, 0):
            total += snap(t.coef)
    for q in ir.objective.quadratic:
        if x.get(q.var_a, 0) and x.get(q.var_b, 0):
            total += snap(q.coef)
    return total


def constraint_ok(c: Constraint, x: dict[str, int]) -> bool:
    if c.type in ("one_hot", "exactly_k"):
        return sum(x.get(g, 0) for g in c.group) == (1 if c.type == "one_hot" else int(c.k))
    lhs = sum((snap(t.coef) for t in c.terms if x.get(t.var, 0)), ZERO)
    rhs = snap(c.rhs)
    return lhs == rhs if c.type == "linear_eq" else (lhs <= rhs if c.type == "linear_le" else lhs >= rhs)


def ir_feasible(ir: IR, x: dict[str, int]) -> bool:
    return all(constraint_ok(c, x) for c in ir.constraints)


def brute_force(ir: IR) -> tuple[Optional[Fraction], set[tuple[int, ...]]]:
    names = [v.name for v in ir.variables]
    best, arg = None, set()
    for bits in itertools.product((0, 1), repeat=len(names)):
        x = dict(zip(names, bits))
        if not ir_feasible(ir, x):
            continue
        f = ir_objective(ir, x)
        if best is None or f < best:
            best, arg = f, {bits}
        elif f == best:
            arg.add(bits)
    return best, arg


def all_states(n: int) -> np.ndarray:
    idx = np.arange(1 << n, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n, dtype=np.int64)) & 1).astype(np.uint8)


# ---------------------------------------------------------------------------
# My QuadraticProgram from the IR (independent lowering)
# ---------------------------------------------------------------------------


def integer_constraint(c: Constraint) -> tuple[dict[str, int], str, int]:
    """Fold, snap and integer-scale one IR constraint MY way: (coefs, sense, rhs)."""
    if c.type in ("one_hot", "exactly_k"):
        return {g: 1 for g in c.group}, "==", (1 if c.type == "one_hot" else int(c.k))
    coefs: dict[str, Fraction] = {}
    for t in c.terms:
        coefs[t.var] = coefs.get(t.var, ZERO) + snap(t.coef)
    coefs = {k: v for k, v in coefs.items() if v != 0}
    rhs = snap(c.rhs)
    d = 1
    for v in coefs.values():
        d = d * v.denominator // np.gcd(d, v.denominator)
    A = {k: int(v * d) for k, v in coefs.items()}
    B = rhs * d
    if c.type == "linear_eq":
        assert B.denominator == 1, "generator only emits satisfiable equalities"
        return A, "==", int(B)
    if c.type == "linear_le":
        return A, "<=", int(np.floor(B))
    return A, ">=", int(np.ceil(B))


def my_quadratic_program(ir: IR, *, original_sense: bool) -> tuple[QuadraticProgram, int]:
    """QP over the IR's binaries.  With ``original_sense`` a maximize problem is
    handed to qiskit AS a maximize (objective un-negated) so qiskit's own
    sense handling is exercised; the sign is ``+1`` for minimize, ``-1`` for
    maximize (multiply the returned objective by it to get QOPT's minimize value)."""
    qp = QuadraticProgram("adversary")
    names = [v.name for v in ir.variables]
    for n in names:
        qp.binary_var(n)
    lin: dict[str, float] = {}
    quad: dict[tuple[str, str], float] = {}
    for t in ir.objective.linear:
        lin[t.var] = lin.get(t.var, 0.0) + float(snap(t.coef))
    for q in ir.objective.quadratic:
        if q.var_a == q.var_b:
            lin[q.var_a] = lin.get(q.var_a, 0.0) + float(snap(q.coef))
        else:
            key = (q.var_a, q.var_b) if names.index(q.var_a) < names.index(q.var_b) else (q.var_b, q.var_a)
            quad[key] = quad.get(key, 0.0) + float(snap(q.coef))
    const = float(snap(ir.objective.constant))
    sign = 1
    if original_sense and ir.original_sense == "maximize":
        sign = -1
        lin = {k: -v for k, v in lin.items()}
        quad = {k: -v for k, v in quad.items()}
        const = -const
        qp.maximize(constant=const, linear=lin, quadratic=quad)
    else:
        qp.minimize(constant=const, linear=lin, quadratic=quad)
    for c in ir.constraints:
        A, sense, B = integer_constraint(c)
        qp.linear_constraint(linear={k: float(v) for k, v in A.items()}, sense=sense, rhs=float(B), name=c.label)
    return qp, sign


def qiskit_argmin(qubo: QuadraticProgram, names: list[str]) -> tuple[set[tuple[int, ...]], float]:
    """Exhaustive argmin of qiskit's QUBO; returns decoded IR assignments + min energy."""
    qvars = [v.name for v in qubo.variables]
    assert all(str(v.vartype).endswith("BINARY") for v in qubo.variables)
    N = len(qvars)
    assert N <= MAX_QISKIT_VARS
    states = all_states(N).astype(np.float64)
    lin = qubo.objective.linear.to_dict()
    quad = qubo.objective.quadratic.to_dict()
    e = np.full(states.shape[0], float(qubo.objective.constant))
    for i, v in lin.items():
        e += float(v) * states[:, i]
    for (i, j), v in quad.items():
        e += float(v) * states[:, i] * states[:, j]  # x_i x_i = x_i on binaries
    rows = np.flatnonzero(e == e.min())
    pos = [qvars.index(n) for n in names]
    return {tuple(int(states[r][p]) for p in pos) for r in rows}, float(e.min())


def qopt_argmin(cm) -> set[tuple[int, ...]]:
    names = cm.variable_map.qubit_names
    n = cm.variable_map.n_ir_vars
    states = all_states(len(names))
    e = cm.bqm.energies((states, names))
    rows = np.flatnonzero(e == e.min())
    return {tuple(int(v) for v in states[r][:n]) for r in rows}


# ---------------------------------------------------------------------------
# Generator (decimal data, small slack so qiskit's binary expansion stays small)
# ---------------------------------------------------------------------------


def coef(rng: random.Random, kind: str) -> float:
    if kind == "int":
        return float(rng.randint(-6, 6))
    if kind == "dec1":
        return float(Fraction(rng.randint(-40, 40), 10))
    if kind == "dec2":
        return float(Fraction(rng.randint(-300, 300), 100))
    return float(Fraction(rng.randint(-16, 16), 4))


def random_ir(seed: int) -> IR:
    rng = random.Random(seed)
    n = rng.randint(2, 6)
    names = [f"x{i}" for i in range(n)]
    kinds = ["int", "dec1", "dec2", "dyadic"]
    lin = [(rng.choice(names), coef(rng, rng.choice(kinds))) for _ in range(rng.randint(1, n + 2))]
    quad = [(rng.choice(names), rng.choice(names), coef(rng, rng.choice(kinds))) for _ in range(rng.randint(0, n))]
    cons: list[Constraint] = []
    for ci in range(rng.randint(0, 2)):
        t = rng.choice(["one_hot", "exactly_k", "linear_eq", "linear_le", "linear_ge", "linear_le"])
        if t in ("one_hot", "exactly_k"):
            g = rng.sample(names, rng.randint(1, n))
            cons.append(Constraint(label=f"c{ci}", type=t, group=g, k=(rng.randint(0, len(g)) if t == "exactly_k" else None)))
            continue
        ck = rng.choice(["int", "dec1", "int"])
        m = rng.randint(1, min(n, 4))
        terms = [(nm, coef(rng, ck)) for nm in rng.sample(names, m)]
        if rng.random() < 0.2:
            terms.append((terms[0][0], coef(rng, ck)))
        folded: dict[str, Fraction] = {}
        for nm, cf in terms:
            folded[nm] = folded.get(nm, ZERO) + snap(cf)
        lo = sum((v for v in folded.values() if v < 0), ZERO)
        hi = sum((v for v in folded.values() if v > 0), ZERO)
        if t == "linear_eq":
            subset = {nm: rng.randint(0, 1) for nm in folded}
            rhs = float(sum((v for nm, v in folded.items() if subset[nm]), ZERO))
        else:
            rhs = float(lo + Fraction(rng.randint(0, 10), 10) * (hi - lo))
            if rng.random() < 0.3:
                rhs = float(Fraction(rhs) + Fraction(1, 4))
        cons.append(Constraint(label=f"c{ci}", type=t, terms=[LinearTerm(var=a, coef=b) for a, b in terms], rhs=rhs))
    return validate_ir(IR(
        problem_type="generic", sense=rng.choice(["minimize", "minimize", "maximize"]),
        variables=[Variable(name=nm, meaning=nm) for nm in names],
        objective=Objective(linear=[LinearTerm(var=a, coef=b) for a, b in lin],
                            quadratic=[QuadraticTerm(var_a=a, var_b=b, coef=c) for a, b, c in quad],
                            constant=coef(rng, "dec1")),
        constraints=cons,
    ))


SEEDS = list(range(7000, 7150))


class Tally:
    compared = 0
    qopt_errors = 0
    qiskit_skipped = 0
    qiskit_infeasible_argmin = 0
    infeasible_models = 0
    uncertified = 0


TALLY = Tally()


@pytest.mark.parametrize("seed", SEEDS)
def test_differential_vs_qiskit_quadratic_program_to_qubo(seed: int) -> None:
    ir = random_ir(seed)
    names = [v.name for v in ir.variables]
    optimum, arg = brute_force(ir)
    ir_json = ir.model_dump_json()

    # --- QOPT -------------------------------------------------------------
    try:
        cm = compile_ir(ir, settings=S())
    except CompileError as exc:
        assert exc.details["reason"] == "INFEASIBLE_CONSTRAINT", f"seed={seed}: {exc}\n{ir_json}"
        bad = next(c for c in ir.constraints if c.label == exc.details["constraint"])
        assert not any(constraint_ok(bad, dict(zip(names, bits))) for bits in itertools.product((0, 1), repeat=len(names))), (
            f"seed={seed}: QOPT rejected a satisfiable constraint\n{ir_json}")
        TALLY.qopt_errors += 1
        return
    if optimum is None:
        assert cm.verification["feasible_exists"] is False, f"seed={seed}\n{ir_json}"
        TALLY.infeasible_models += 1
        return
    qopt_arg = qopt_argmin(cm)
    if cm.verification["separation_certified"]:
        assert qopt_arg <= arg, (
            f"seed={seed}: QOPT float ground states {qopt_arg} are not all IR-optimal {arg} (opt {float(optimum)})\n{ir_json}")
    else:
        TALLY.uncertified += 1
        for bits in qopt_arg:  # uncertified: we still record what happened
            x = dict(zip(names, bits))
            print(f"seed={seed}: uncertified QOPT ground state feasible={ir_feasible(ir, x)} obj={float(ir_objective(ir, x))} opt={float(optimum)}")

    # --- qiskit -----------------------------------------------------------
    qp, sign = my_quadratic_program(ir, original_sense=True)
    try:
        qubo = QuadraticProgramToQubo(penalty=None).convert(qp)
    except Exception as exc:  # qiskit's own limitation (e.g. slack expansion), not QOPT's
        TALLY.qiskit_skipped += 1
        pytest.skip(f"qiskit could not convert: {exc}")
    if qubo.get_num_vars() > MAX_QISKIT_VARS:
        TALLY.qiskit_skipped += 1
        pytest.skip("qiskit QUBO too wide to enumerate")
    q_arg, q_min = qiskit_argmin(qubo, names)
    q_feasible = {bits for bits in q_arg if ir_feasible(ir, dict(zip(names, bits)))}
    if not q_feasible:
        TALLY.qiskit_infeasible_argmin += 1
        print(f"seed={seed}: qiskit auto-penalty ground state infeasible (its problem, not QOPT's)")
        return
    # qiskit's feasible ground states must be IR-optimal under my oracle ...
    for bits in q_feasible:
        x = dict(zip(names, bits))
        assert ir_objective(ir, x) == optimum, f"seed={seed}: qiskit optimum {float(ir_objective(ir, x))} != brute force {float(optimum)}\n{ir_json}"
        # qiskit's own objective value at its argmin equals the IR objective (sense-adjusted)
        qx = np.zeros(qubo.get_num_vars())
        for i, v in enumerate(qubo.variables):
            if v.name in x:
                qx[i] = x[v.name]
        # (slack bits are left at 0: for `==` penalties only the original vars matter,
        #  so only compare when the instance has no inequality)
        if not any(c.type in ("linear_le", "linear_ge") for c in ir.constraints):
            # (the converted QUBO is always a minimization of sign·g = f)
            assert abs(qubo.objective.evaluate(qx) - float(optimum)) <= 1e-9 * max(1.0, abs(float(optimum))), (
                f"seed={seed}: qiskit objective {qubo.objective.evaluate(qx)} vs {float(optimum)}\n{ir_json}")
    # ... and agree with QOPT's decoded argmin set whenever QOPT is certified
    if cm.verification["separation_certified"]:
        assert q_feasible <= arg and qopt_arg <= arg
        x_q = dict(zip(names, next(iter(qopt_arg))))
        x_k = dict(zip(names, next(iter(q_feasible))))
        assert ir_objective(ir, x_q) == ir_objective(ir, x_k) == optimum, f"seed={seed}\n{ir_json}"
        assert cm.verification["ground_state_optimal"] is True
    TALLY.compared += 1


def test_differential_tally() -> None:
    """Runs last: the differential batch must have actually compared a
    meaningful number of instances (and prints the tally for the report)."""
    print("\ndifferential tally:", vars(Tally) if False else {
        k: getattr(TALLY, k) for k in ("compared", "qopt_errors", "qiskit_skipped", "qiskit_infeasible_argmin",
                                       "infeasible_models", "uncertified")})
    assert TALLY.compared >= 80


def test_differential_hand_knapsack_and_assignment() -> None:
    """Two textbook instances where the qiskit and QOPT argmins must coincide."""
    t0 = time.perf_counter()
    items = [("a", 2.5, 30.0), ("b", 3.5, 40.0), ("c", 4.0, 45.0), ("d", 5.5, 60.0)]
    ks = validate_ir(IR(problem_type="knapsack", sense="maximize",
                        variables=[Variable(name=n, meaning=n) for n, _, _ in items],
                        objective=Objective(linear=[LinearTerm(var=n, coef=v) for n, _, v in items]),
                        constraints=[Constraint(label="cap", type="linear_le",
                                                terms=[LinearTerm(var=n, coef=w) for n, w, _ in items], rhs=10.0)]))
    opt, arg = brute_force(ks)
    assert opt == -115 and arg == {(1, 1, 1, 0)}  # a+b+c weighs exactly 10.0, value 115
    cm = compile_ir(ks, settings=S())
    assert qopt_argmin(cm) == arg
    qp, sign = my_quadratic_program(ks, original_sense=True)
    q_arg, _ = qiskit_argmin(QuadraticProgramToQubo().convert(qp), [v.name for v in ks.variables])
    assert q_arg == arg, q_arg
    # 3x3 assignment (rows and columns one_hot) with decimal costs
    names = [f"a{i}{j}" for i in range(3) for j in range(3)]
    cost = [[0.5, 1.2, 3.0], [2.2, 0.4, 1.1], [1.9, 2.8, 0.3]]
    asg = validate_ir(IR(problem_type="generic",
                         variables=[Variable(name=n, meaning=n) for n in names],
                         objective=Objective(linear=[LinearTerm(var=f"a{i}{j}", coef=cost[i][j]) for i in range(3) for j in range(3)]),
                         constraints=[Constraint(label=f"r{i}", type="one_hot", group=[f"a{i}{j}" for j in range(3)]) for i in range(3)]
                         + [Constraint(label=f"c{j}", type="one_hot", group=[f"a{i}{j}" for i in range(3)]) for j in range(3)]))
    opt, arg = brute_force(asg)
    assert opt == Fraction(12, 10) and arg == {(1, 0, 0, 0, 1, 0, 0, 0, 1)}
    cm = compile_ir(asg, settings=S())
    assert qopt_argmin(cm) == arg
    qp, _ = my_quadratic_program(asg, original_sense=False)
    q_arg, _ = qiskit_argmin(QuadraticProgramToQubo().convert(qp), names)
    assert q_arg == arg
    assert time.perf_counter() - t0 < 20
