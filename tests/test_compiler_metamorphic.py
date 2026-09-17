"""Metamorphic suite for ``app/compiler`` (QUBO_CORRECTNESS § 5, qubo-adversary).

Each relation is checked on hand-built instances AND on seeded random IRs.
Nothing from ``app/compiler`` is used as an oracle: the exact evaluator, the
declared decimal-snap semantics and the brute-force optimum are re-implemented
below (same rule as ``test_compiler_fuzz.py``: a float denotes
``Fraction(x).limit_denominator(10**6)`` when that renders back to the same
float, else the terminating decimal that test finds on the float re-read at
15 significant digits, else the exact dyadic ``Fraction(x)``).

Relations:
  R1  objective + const           -> BQM identical, only ``offset`` moves (by exactly const)
  R2  objective × λ (λ > 0)       -> feasible-layout energies scale by λ, argmin set preserved
  R3  variable permutation        -> label-isomorphic BQM, identical report/offset
  R4  maximize <-> minimize       -> maximize(g) compiles to the same artifact as minimize(-g);
                                     ground state maximizes g; double negation is the identity
  R5  adding a vacuous constraint -> BQM, offset, qubit count unchanged; report gains a
                                     ``vacuous`` entry with M = 0
  R6  duplicating a constraint    -> penalty part doubles on every bitstring, argmin preserved
  R7  ``x + x <= 3`` ≡ ``2x <= 3`` (and eq / ge / decimal variants) bit-for-bit
"""

from __future__ import annotations

import itertools
import json
import math
import random
from fractions import Fraction
from typing import Any, Optional

import numpy as np
import pytest

from app.compiler import compile_ir
from app.config import Settings
from app.errors import CompileError
from app.ir.model import IR, Constraint, LinearTerm, Objective, QuadraticTerm, Variable
from app.ir.validate import validate_ir

SNAP_DENOM = 10**6
ZERO = Fraction(0)


def S(**kw: Any) -> Settings:
    return Settings(_env_file=None, **kw)


# ---------------------------------------------------------------------------
# Oracle (independent re-implementation)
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


def coef_dicts(cm) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    lin = {str(v): float(b) for v, b in cm.bqm.linear.items()}
    quad = {tuple(sorted((str(u), str(v)))): float(b) for (u, v), b in cm.bqm.quadratic.items()}
    return lin, quad


def exact_energy(cm, bits: dict[str, int]) -> Fraction:
    """The BQM's float coefficients read back exactly, un-scaled: E·ns + offset."""
    lin, quad = coef_dicts(cm)
    total = ZERO
    for v, b in lin.items():
        if bits.get(v, 0):
            total += Fraction(b)
    for (u, v), b in quad.items():
        if bits.get(u, 0) and bits.get(v, 0):
            total += Fraction(b)
    return total * cm.norm_scale_exact + cm.offset_exact


def same_artifact(a, b, *, ignore_types: bool = False) -> None:
    assert coef_dicts(a) == coef_dicts(b), "BQM coefficients differ"
    assert a.bqm == b.bqm
    assert a.offset_exact == b.offset_exact and a.norm_scale == b.norm_scale
    assert a.variable_map.qubit_names == b.variable_map.qubit_names
    ra, rb = a.penalty_report, b.penalty_report
    if ignore_types:
        ra = [dict(e, type=None) for e in ra]
        rb = [dict(e, type=None) for e in rb]
    assert json.dumps(ra) == json.dumps(rb)


def float_argmin_assignments(cm) -> set[tuple[int, ...]]:
    names = cm.variable_map.qubit_names
    n = cm.variable_map.n_ir_vars
    states = all_states(len(names))
    e = cm.bqm.energies((states, names))
    rows = np.flatnonzero(e == e.min())
    return {tuple(int(v) for v in states[r][:n]) for r in rows}


def residual_slack(cm, x: dict[str, int]) -> Optional[dict[str, int]]:
    """Exact residual slack per group for an IR-feasible x (None if a
    residual is not an in-range integer, i.e. an uncertified layout)."""
    out = {}
    for g in cm.variable_map.slack_groups:
        c = next(c for c in cm.constraint_forms if c.label == g.label)
        lhs = sum(a for i, a in zip(c.var_indices, c.coefficients) if x[cm.variable_map.ir_var_names[i]])
        res = c.rhs - lhs
        if isinstance(res, Fraction) and res.denominator != 1:
            return None
        res = int(res)
        if not 0 <= res <= g.upper:
            return None
        out[g.label] = res
    return out


# ---------------------------------------------------------------------------
# Builders + a compact seeded generator (snappable data only)
# ---------------------------------------------------------------------------


def mk(names, *, lin=(), quad=(), const=0.0, cons=(), sense="minimize") -> IR:
    return validate_ir(IR(
        problem_type="generic", sense=sense,
        variables=[Variable(name=n, meaning=n) for n in names],
        objective=Objective(linear=[LinearTerm(var=v, coef=c) for v, c in lin],
                            quadratic=[QuadraticTerm(var_a=a, var_b=b, coef=c) for a, b, c in quad],
                            constant=const),
        constraints=list(cons),
    ))


def lin_c(label, type_, terms, rhs, hint=None):
    return Constraint(label=label, type=type_, terms=[LinearTerm(var=v, coef=c) for v, c in terms], rhs=rhs, penalty_hint=hint)


def coef(rng: random.Random) -> float:
    return rng.choice([float(rng.randint(-5, 5)), float(Fraction(rng.randint(-30, 30), 10)),
                       float(Fraction(rng.randint(-20, 20), 4)), float(Fraction(rng.randint(-99, 99), 100))])


def random_ir(seed: int, *, group_only: bool = False, max_qubits: int = 12) -> IR:
    rng = random.Random(seed)
    n = rng.randint(2, 6)
    names = [f"v{i}" for i in range(n)]
    lin = [(rng.choice(names), coef(rng)) for _ in range(rng.randint(1, n + 1))]
    quad = [(rng.choice(names), rng.choice(names), coef(rng)) for _ in range(rng.randint(0, n))]
    cons = []
    budget = max_qubits - n
    for ci in range(rng.randint(0, 2)):
        t = rng.choice(["one_hot", "exactly_k"] if group_only else ["one_hot", "exactly_k", "linear_eq", "linear_le", "linear_ge"])
        if t in ("one_hot", "exactly_k"):
            g = rng.sample(names, rng.randint(1, n))
            cons.append(Constraint(label=f"c{ci}", type=t, group=g, k=(rng.randint(0, len(g)) if t == "exactly_k" else None)))
            continue
        terms = [(nm, float(rng.randint(1, 4))) for nm in rng.sample(names, rng.randint(1, n))]
        hi = sum(c for _, c in terms)
        if t == "linear_eq":
            rhs = float(rng.choice([c for _, c in terms]))  # always satisfiable
        elif t == "linear_le":
            rhs = float(rng.randint(1, int(hi)))
        else:
            rhs = float(rng.randint(0, int(hi)))
        bits = max(0, int(rhs)).bit_length() if t == "linear_le" else int(hi - rhs).bit_length()
        if bits > budget:
            continue
        budget -= bits
        cons.append(lin_c(f"c{ci}", t, terms, rhs))
    return mk(names, lin=lin, quad=quad, const=coef(rng), cons=cons,
              sense=rng.choice(["minimize", "minimize", "maximize"]))


SEEDS = list(range(500, 560))


def compiled_pairs(seeds, transform, **gen_kw):
    """Yield (ir, ir', cm, cm') for every seed whose base IR compiles."""
    for seed in seeds:
        ir = random_ir(seed, **gen_kw)
        try:
            cm = compile_ir(ir, settings=S())
        except CompileError:
            continue
        ir2 = transform(ir, seed)
        cm2 = compile_ir(ir2, settings=S())
        yield seed, ir, ir2, cm, cm2


# ---------------------------------------------------------------------------
# R1 — objective + const moves only offset
# ---------------------------------------------------------------------------


def with_const(ir: IR, delta: float) -> IR:
    obj = ir.objective.model_copy(update={"constant": ir.objective.constant + delta})
    return ir.model_copy(update={"objective": obj})


@pytest.mark.parametrize("delta", [7.0, -3.25, 0.1, 1e6, -123456.789])
def test_R1_objective_plus_constant_moves_only_offset(delta: float) -> None:
    count = 0
    for seed, ir, ir2, cm, cm2 in compiled_pairs(SEEDS, lambda ir, _: with_const(ir, delta)):
        assert coef_dicts(cm) == coef_dicts(cm2) and cm.bqm == cm2.bqm, f"seed={seed}: BQM changed"
        assert cm.norm_scale == cm2.norm_scale and cm.variable_map.qubit_names == cm2.variable_map.qubit_names
        assert json.dumps(cm.penalty_report) == json.dumps(cm2.penalty_report), f"seed={seed}"
        # exact: the new constant under the declared semantics (float addition then snap)
        expected = snap(ir2.objective.constant) - snap(ir.objective.constant)
        assert cm2.offset_exact - cm.offset_exact == expected, f"seed={seed}: offset moved by {cm2.offset_exact - cm.offset_exact} not {expected}"
        assert float_argmin_assignments(cm) == float_argmin_assignments(cm2), f"seed={seed}"
        count += 1
    assert count >= 40


# ---------------------------------------------------------------------------
# R2 — objective × λ
# ---------------------------------------------------------------------------


def scaled_objective(ir: IR, lam: Fraction) -> IR:
    obj = Objective(
        linear=[LinearTerm(var=t.var, coef=float(snap(t.coef) * lam)) for t in ir.objective.linear],
        quadratic=[QuadraticTerm(var_a=q.var_a, var_b=q.var_b, coef=float(snap(q.coef) * lam)) for q in ir.objective.quadratic],
        constant=float(snap(ir.objective.constant) * lam),
    )
    return ir.model_copy(update={"objective": obj})


@pytest.mark.parametrize("lam", [Fraction(2), Fraction(1, 2), Fraction(3), Fraction(1, 4), Fraction(10)])
def test_R2_objective_times_lambda_scales_gaps_preserves_argmin(lam: Fraction) -> None:
    count = 0
    for seed, ir, ir2, cm, cm2 in compiled_pairs(SEEDS, lambda ir, _: scaled_objective(ir, lam)):
        if not (cm.verification["separation_certified"] and cm2.verification["separation_certified"]):
            continue
        opt, arg = brute_force(ir)
        opt2, arg2 = brute_force(ir2)
        if opt is None:
            continue
        assert opt2 == opt * lam and arg2 == arg, f"seed={seed}: my oracle disagrees on the scaled optimum"
        assert float_argmin_assignments(cm) == arg and float_argmin_assignments(cm2) == arg, f"seed={seed}: argmin not preserved"
        # penalties: M' = α(λ·rng + 1) for bound-method constraints
        for e, e2 in zip(cm.penalty_report, cm2.penalty_report):
            if e["method"] == "bound":
                expected = (Fraction(e["M"]) - 1) * lam + 1  # from the float rendering of M
                assert abs(Fraction(e2["M"]) - expected) <= Fraction(1, 10**9) * abs(expected), f"seed={seed}: {e} -> {e2}"
        # feasible layouts: exact-coefficient energies scale by exactly λ (within the two cast bounds)
        # QA-13 fixed: float_cast_bound is now rendered rounded UP, so the strict
        # exact comparison holds even on the all-terms-active bitstring
        fcb1 = Fraction(cm.verification["float_cast_bound"])
        tol = fcb1 * lam + Fraction(cm2.verification["float_cast_bound"])
        names = [v.name for v in ir.variables]
        checked = 0
        for bits in itertools.product((0, 1), repeat=len(names)):
            x = dict(zip(names, bits))
            if not ir_feasible(ir, x):
                continue
            slack = residual_slack(cm, x)
            slack2 = residual_slack(cm2, x)
            assert slack is not None and slack2 is not None
            b1 = cm.variable_map.encode(x, slack)
            b2 = cm2.variable_map.encode(x, slack2)
            e1, e2 = exact_energy(cm, b1), exact_energy(cm2, b2)
            assert abs(e1 - ir_objective(ir, x)) <= fcb1 and abs(e2 - lam * e1) <= tol, (
                f"seed={seed}: energy {e2} != λ·{e1} on {x}")
            checked += 1
        assert checked >= 1
        count += 1
    assert count >= 25


# ---------------------------------------------------------------------------
# R3 — variable permutation gives an isomorphic BQM
# ---------------------------------------------------------------------------


def permuted(ir: IR, seed: int) -> IR:
    rng = random.Random(seed * 7 + 1)
    variables = list(ir.variables)
    rng.shuffle(variables)
    lin = list(ir.objective.linear)
    rng.shuffle(lin)
    quad = [QuadraticTerm(var_a=q.var_b, var_b=q.var_a, coef=q.coef) if rng.random() < 0.5 else q for q in ir.objective.quadratic]
    rng.shuffle(quad)
    cons = []
    for c in ir.constraints:
        if c.terms is not None:
            terms = list(c.terms)
            rng.shuffle(terms)
            cons.append(c.model_copy(update={"terms": terms}))
        else:
            group = list(c.group)
            rng.shuffle(group)
            cons.append(c.model_copy(update={"group": group}))
    return ir.model_copy(update={"variables": variables,
                                 "objective": Objective(linear=lin, quadratic=quad, constant=ir.objective.constant),
                                 "constraints": cons})


def test_R3_variable_permutation_isomorphic_bqm() -> None:
    count = 0
    for seed, ir, ir2, cm, cm2 in compiled_pairs(SEEDS, permuted):
        assert cm2.variable_map.ir_var_names == [v.name for v in ir2.variables]
        assert cm2.variable_map.qubit_names[:len(ir2.variables)] == [v.name for v in ir2.variables]
        assert set(cm.variable_map.qubit_names) == set(cm2.variable_map.qubit_names)
        assert coef_dicts(cm) == coef_dicts(cm2), f"seed={seed}: label-isomorphism broken"
        assert cm.offset_exact == cm2.offset_exact and cm.norm_scale == cm2.norm_scale
        assert json.dumps(cm.penalty_report) == json.dumps(cm2.penalty_report), f"seed={seed}"
        assert cm.verification["float_cast_bound"] == cm2.verification["float_cast_bound"]
        assert cm.verification["separation_certified"] == cm2.verification["separation_certified"]
        count += 1
    assert count >= 40
    # hand case: reversing a knapsack's items must not change any coefficient
    names = [f"i{k}" for k in range(5)]
    ir = mk(names, lin=[(n, -float(k + 1)) for k, n in enumerate(names)],
            cons=[lin_c("cap", "linear_le", [(n, float(Fraction(k + 1, 2))) for k, n in enumerate(names)], 4.5)])
    ir_rev = ir.model_copy(update={"variables": list(reversed(ir.variables))})
    same_artifact_cm, rev_cm = compile_ir(ir, settings=S()), compile_ir(ir_rev, settings=S())
    assert coef_dicts(same_artifact_cm) == coef_dicts(rev_cm)
    assert rev_cm.variable_map.qubit_names[:5] == list(reversed(names))


# ---------------------------------------------------------------------------
# R4 — maximize <-> minimize round trip
# ---------------------------------------------------------------------------


def negated_objective(ir: IR) -> Objective:
    return Objective(linear=[LinearTerm(var=t.var, coef=-t.coef) for t in ir.objective.linear],
                     quadratic=[QuadraticTerm(var_a=q.var_a, var_b=q.var_b, coef=-q.coef) for q in ir.objective.quadratic],
                     constant=-ir.objective.constant)


def test_R4_maximize_minimize_round_trip() -> None:
    count = 0
    for seed in SEEDS:
        base = random_ir(seed)  # already normalized to minimize
        g = negated_objective(base)  # a maximize problem with objective g = -f
        ir_max = validate_ir(IR(problem_type="generic", sense="maximize",
                                variables=base.variables, objective=g, constraints=base.constraints))
        assert ir_max.sense == "minimize" and ir_max.original_sense == "maximize"
        # normalization is exact float negation: the objectives coincide as floats
        assert [t.coef for t in ir_max.objective.linear] == [t.coef for t in base.objective.linear]
        assert ir_max.objective.constant == base.objective.constant
        try:
            cm_min = compile_ir(base, settings=S())
        except CompileError:
            with pytest.raises(CompileError):
                compile_ir(ir_max, settings=S())
            continue
        cm_max = compile_ir(ir_max, settings=S())
        same_artifact(cm_min, cm_max)
        # the ground state maximizes g: -f(x*) = max g
        if cm_min.verification["separation_certified"]:
            opt, arg = brute_force(base)
            if opt is not None:
                gmax = max(-ir_objective(base, dict(zip([v.name for v in base.variables], bits))) for bits in arg)
                assert gmax == -opt
                assert float_argmin_assignments(cm_max) == arg, f"seed={seed}"
        # double negation is the identity on floats
        twice = validate_ir(IR(problem_type="generic", sense="maximize", variables=base.variables,
                               objective=negated_objective(ir_max), constraints=base.constraints))
        assert [t.coef for t in twice.objective.linear] == [t.coef for t in base.objective.linear]
        assert twice.objective.constant == base.objective.constant
        same_artifact(cm_min, compile_ir(twice, settings=S()))
        count += 1
    assert count >= 40
    # compiling a maximize IR directly is a precondition failure (never silently flipped)
    raw = IR(problem_type="generic", sense="maximize", variables=[Variable(name="a", meaning="a")],
             objective=Objective(linear=[LinearTerm(var="a", coef=1.0)]))
    with pytest.raises(CompileError) as ei:
        compile_ir(raw, settings=S())
    assert ei.value.details["reason"] == "PRECONDITION_FAILED"


# ---------------------------------------------------------------------------
# R5 — adding a vacuous constraint is a no-op on the BQM
# ---------------------------------------------------------------------------


def with_vacuous(ir: IR, seed: int) -> IR:
    rng = random.Random(seed)
    names = [v.name for v in ir.variables]
    kind = rng.choice(["le_big", "ge_small", "le_zero_coef", "eq_zero"])
    if kind == "le_big":
        c = lin_c("vac", "linear_le", [(n, float(rng.randint(1, 5))) for n in names], 1e6)
    elif kind == "ge_small":
        c = lin_c("vac", "linear_ge", [(n, float(rng.randint(1, 5))) for n in names], -0.5)
    elif kind == "le_zero_coef":
        c = lin_c("vac", "linear_le", [(names[0], 2.5), (names[0], -2.5)], 0.0)  # folds to 0 <= 0
    else:
        c = lin_c("vac", "linear_eq", [(names[0], 1.0), (names[0], -1.0)], 0.0)  # folds to 0 == 0
    return ir.model_copy(update={"constraints": list(ir.constraints) + [c]})


def test_R5_vacuous_constraint_is_a_noop() -> None:
    count = 0
    for seed, ir, ir2, cm, cm2 in compiled_pairs(SEEDS, with_vacuous):
        assert coef_dicts(cm) == coef_dicts(cm2) and cm.bqm == cm2.bqm, f"seed={seed}"
        assert cm.offset_exact == cm2.offset_exact and cm.norm_scale == cm2.norm_scale
        assert cm.n_binary_vars == cm2.n_binary_vars and cm.variable_map.qubit_names == cm2.variable_map.qubit_names
        assert json.dumps(cm.penalty_report) == json.dumps(cm2.penalty_report[:-1]), f"seed={seed}"
        extra = cm2.penalty_report[-1]
        assert extra == {"constraint": "vac", "type": ir2.constraints[-1].type, "M": 0.0, "method": "vacuous",
                         "scale_d": extra["scale_d"], "separation_certified": True, "margin": None, "slack_bits": 0,
                         "reachability": extra["reachability"], "note": None}
        assert cm.verification["separation_certified"] == cm2.verification["separation_certified"]
        assert cm.verification["float_cast_bound"] == cm2.verification["float_cast_bound"]
        assert [w for w in cm.warnings] == [w for w in cm2.warnings]
        count += 1
    assert count >= 40


# ---------------------------------------------------------------------------
# R6 — duplicating a constraint doubles its penalty, preserves the argmin
# ---------------------------------------------------------------------------


def duplicated(ir: IR, which: int) -> IR:
    c = ir.constraints[which]
    return ir.model_copy(update={"constraints": list(ir.constraints) + [c.model_copy(update={"label": c.label + "_dup"})]})


def test_R6_duplicate_constraint_doubles_penalty_preserves_argmin() -> None:
    count = 0
    for seed in SEEDS:
        ir = random_ir(seed, group_only=True)
        if not ir.constraints:
            continue
        try:
            cm = compile_ir(ir, settings=S())
        except CompileError:
            continue
        which = seed % len(ir.constraints)
        ir2 = duplicated(ir, which)
        cm2 = compile_ir(ir2, settings=S())
        assert cm.variable_map.qubit_names == cm2.variable_map.qubit_names  # group constraints: no slack
        e1, e2 = cm.penalty_report[which], cm2.penalty_report[-1]
        assert e2 == dict(e1, constraint=e1["constraint"] + "_dup"), f"seed={seed}: {e1} vs {e2}"
        names = cm.variable_map.qubit_names
        tol = 2 * Fraction(cm.verification["float_cast_bound"]) + Fraction(cm2.verification["float_cast_bound"])
        c = ir.constraints[which]
        M = Fraction(e1["M"])
        for bits in itertools.product((0, 1), repeat=len(names)):
            x = dict(zip(names, bits))
            f = ir_objective(ir, x)
            dev = sum(x[g] for g in c.group) - (1 if c.type == "one_hot" else int(c.k))
            pen1 = exact_energy(cm, x) - f
            pen2 = exact_energy(cm2, x) - f
            assert abs(pen2 - pen1 - M * dev * dev) <= tol, f"seed={seed}: duplicate did not add exactly M·dev² on {x}"
            assert abs(pen2 - 2 * pen1) <= tol or any(cc is not c and not constraint_ok(cc, x) for cc in ir.constraints), (
                f"seed={seed}: penalty not doubled on {x}")
        if cm.verification["separation_certified"]:
            assert float_argmin_assignments(cm) == float_argmin_assignments(cm2), f"seed={seed}: argmin changed"
            opt, arg = brute_force(ir)
            if opt is None:  # unsatisfiable group system: certificate is conditional, nothing to preserve
                assert cm.verification["feasible_exists"] is False
            else:
                assert float_argmin_assignments(cm2) == arg
        count += 1
    assert count >= 25
    # linear_le duplicate: a second slack group appears; both groups carry the same layout
    ir = mk(["a", "b", "c"], lin=[("a", -1.0), ("b", -2.0), ("c", -3.0)],
            cons=[lin_c("cap", "linear_le", [("a", 2.0), ("b", 3.0), ("c", 4.0)], 5.0)])
    cm = compile_ir(ir, settings=S())
    cm2 = compile_ir(duplicated(ir, 0), settings=S())
    g1, g2 = cm2.variable_map.slack_groups
    assert g1.integer_weights == g2.integer_weights == cm.variable_map.slack_groups[0].integer_weights
    assert cm2.n_binary_vars == cm.n_binary_vars + len(g1.bit_names)
    assert float_argmin_assignments(cm) == float_argmin_assignments(cm2) == brute_force(ir)[1]
    # every bitstring with equal slack in both groups: penalty exactly doubles
    tol = 2 * Fraction(cm.verification["float_cast_bound"]) + Fraction(cm2.verification["float_cast_bound"])
    for bits in itertools.product((0, 1), repeat=cm.n_binary_vars):
        b1 = dict(zip(cm.variable_map.qubit_names, bits))
        x = {n: b1[n] for n in ["a", "b", "c"]}
        s = cm.variable_map.inverse(b1)["slack"]["cap"]
        b2 = cm2.variable_map.encode(x, {"cap": s, "cap_dup": s})
        f = ir_objective(ir, x)
        assert abs((exact_energy(cm2, b2) - f) - 2 * (exact_energy(cm, b1) - f)) <= tol


# ---------------------------------------------------------------------------
# R7 — x + x <= 3 compiles identically to 2x <= 3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("type_, split, merged, rhs", [
    ("linear_le", [("x", 1.0), ("x", 1.0)], [("x", 2.0)], 3.0),
    ("linear_le", [("x", 1.0), ("y", 1.0), ("x", 1.0)], [("x", 2.0), ("y", 1.0)], 3.0),
    ("linear_eq", [("x", 1.0), ("x", 1.0)], [("x", 2.0)], 2.0),
    ("linear_ge", [("x", 1.0), ("x", 1.0), ("y", 3.0)], [("x", 2.0), ("y", 3.0)], 1.0),
    ("linear_le", [("x", 0.1), ("x", 0.1), ("y", 0.3)], [("x", 0.2), ("y", 0.3)], 0.35),
    ("linear_le", [("x", 1.5), ("x", -1.5), ("y", 1.0)], [("y", 1.0)], 0.0),   # folds to zero -> dropped term
    ("linear_le", [("x", 2.0), ("x", 1.0), ("y", 1.0)], [("x", 3.0), ("y", 1.0)], 3.0),
])
def test_R7_duplicate_terms_fold_identically(type_, split, merged, rhs) -> None:
    names = ["x", "y", "z"]
    lin = [("x", -1.0), ("y", -1.0), ("z", 0.5)]
    a = compile_ir(mk(names, lin=lin, cons=[lin_c("c", type_, split, rhs)]), settings=S())
    b = compile_ir(mk(names, lin=lin, cons=[lin_c("c", type_, merged, rhs)]), settings=S())
    same_artifact(a, b)
    assert json.dumps(a.verification, sort_keys=True, default=str) == json.dumps(b.verification, sort_keys=True, default=str)
    assert a.warnings == b.warnings
    # and the objective folds the same way: x + x  ==  2x, (x,y) + (y,x) == 2(x,y), (x,x) == x
    o1 = compile_ir(mk(names, lin=[("x", 1.0), ("x", 1.0), ("y", -0.5)], quad=[("x", "y", 1.0), ("y", "x", 1.0), ("z", "z", 2.0)],
                       cons=[lin_c("c", type_, merged, rhs)]), settings=S())
    o2 = compile_ir(mk(names, lin=[("x", 2.0), ("y", -0.5), ("z", 2.0)], quad=[("x", "y", 2.0)],
                       cons=[lin_c("c", type_, merged, rhs)]), settings=S())
    same_artifact(o1, o2)
