"""Golden compiler tests (SPEC § 11, QUBO_CORRECTNESS § 5): five tiny
instances built inline (no dependency on app/templates) -> compile ->
``dimod.ExactSolver`` ground state decodes to the independently computed
optimum; ``energy · norm_scale + offset == true objective``; ``norm_scale``
is a power of two; every instance compiles in under a second.  Plus the
portfolio covariance stressor (SPEC § 13): badly scaled budget prices snap
and certify, and past the cap are flagged, not silent."""

from __future__ import annotations

import itertools
import json
import math
import random
import time
from fractions import Fraction

import dimod
import pytest

from app.compiler import (
    CompiledModel,
    compile_ir,
    evaluate_ir_objective,
    ir_constraint_violations,
    penalized_energy,
    snap_fraction,
)
from app.config import Settings
from app.ir.model import IR, Constraint, DecodeSpec, LinearTerm, Objective, QuadraticTerm, Variable
from app.ir.validate import validate_ir


def S(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def compile_timed(ir: IR, **kw) -> CompiledModel:
    t0 = time.perf_counter()
    cm = compile_ir(ir, settings=S(), **kw)
    assert time.perf_counter() - t0 < 1.0, "golden instance must compile in under one second"
    return cm


def ground_state(cm: CompiledModel):
    sample = dimod.ExactSolver().sample(cm.bqm).first
    return sample.sample, sample.energy


def check_common(ir: IR, cm: CompiledModel, true_optimum: Fraction):
    assert math.log2(cm.norm_scale).is_integer()
    assert cm.verification["separation_certified"] is True
    assert all(set(e) == {"constraint", "type", "M", "method", "scale_d", "separation_certified",
                          "margin", "slack_bits", "reachability", "note"}
               for e in cm.penalty_report)
    assert [e["constraint"] for e in cm.penalty_report] == [c.label for c in ir.constraints]
    assert cm.verification["constraints_certified"] is True
    assert cm.verification["float_resolution_ok"] is True
    assert cm.verification["float_resolution_basis"] == "exhaustive"
    bits, energy = ground_state(cm)
    decoded = cm.variable_map.inverse(bits)
    x = decoded["assignments"]
    assert ir_constraint_violations(ir, x) == [], "ground state must be feasible"
    assert evaluate_ir_objective(ir, x) == true_optimum
    tolerance = Fraction(cm.verification["energy_identity_tolerance"])
    assert abs(cm.unscale_energy(energy) - true_optimum) <= tolerance
    if cm.verification["float_cast_bound"] == 0.0:  # dyadic data: identity is exact in float too
        assert energy * cm.norm_scale + cm.offset == float(true_optimum)
    assert penalized_energy(ir, cm, bits) == true_optimum  # penalties vanish exactly
    # determinism
    again = compile_ir(ir, settings=S())
    assert again.bqm == cm.bqm
    assert json.dumps(again.penalty_report, sort_keys=True) == json.dumps(cm.penalty_report, sort_keys=True)
    json.dumps(cm.to_summary_dict())
    return x


# ---------------------------------------------------------------------------
# TSP(4) — x_{i}_{p}: city i at position p; row + column one_hots
# ---------------------------------------------------------------------------

TSP_D = [
    [0, 10, 15, 20],
    [10, 0, 35, 25],
    [15, 35, 0, 30],
    [20, 25, 30, 0],
]


def tsp_ir(n: int = 4) -> IR:
    names = [f"x_{i}_{p}" for i in range(n) for p in range(n)]
    quadratic = []
    for p in range(n):
        q = (p + 1) % n
        for i in range(n):
            for j in range(n):
                if i != j and TSP_D[i][j]:
                    quadratic.append(QuadraticTerm(var_a=f"x_{i}_{p}", var_b=f"x_{j}_{q}", coef=float(TSP_D[i][j])))
    constraints = [
        Constraint(label=f"city_{i}_once", type="one_hot", group=[f"x_{i}_{p}" for p in range(n)]) for i in range(n)
    ] + [
        Constraint(label=f"pos_{p}_once", type="one_hot", group=[f"x_{i}_{p}" for i in range(n)]) for p in range(n)
    ]
    return validate_ir(IR(
        problem_type="tsp",
        variables=[Variable(name=nm, meaning=nm) for nm in names],
        objective=Objective(quadratic=quadratic),
        constraints=constraints,
        decode_spec=DecodeSpec(shape="permutation"),
    ))


def tsp_optimum(n: int = 4) -> int:
    best = None
    for perm in itertools.permutations(range(n)):
        length = sum(TSP_D[perm[p]][perm[(p + 1) % n]] for p in range(n))
        best = length if best is None else min(best, length)
    return best


def test_golden_tsp4():
    ir = tsp_ir()
    identity = {f"x_{i}_{p}": int(i == p) for i in range(4) for p in range(4)}
    cm = compile_timed(ir, witness=identity)
    assert cm.n_binary_vars == 16  # exactly the verify_exhaustive_max boundary
    assert cm.verification["exhaustive"] is True and cm.verification["ground_state_optimal"] is True
    assert cm.verification["witness_checked"] is True and cm.verification["witness_source"] == "caller"
    assert cm.verification["energy_identity_checks"] == 128
    assert cm.verification["float_cast_bound"] == 0.0  # integer data casts exactly
    x = check_common(ir, cm, Fraction(tsp_optimum()))
    # decode to a permutation independently and re-measure the tour
    tour = [next(i for i in range(4) if x[f"x_{i}_{p}"]) for p in range(4)]
    assert sorted(tour) == [0, 1, 2, 3]
    assert sum(TSP_D[tour[p]][tour[(p + 1) % 4]] for p in range(4)) == 80 == tsp_optimum()


# ---------------------------------------------------------------------------
# Knapsack(4) — decimal weights (snap path), maximize -> normalized
# ---------------------------------------------------------------------------

KS_ITEMS = [("gold", 2.5, 30.0), ("silver", 3.5, 40.0), ("bronze", 4.0, 45.0), ("iron", 5.5, 60.0)]
KS_CAP = 10.0


def knapsack_ir() -> IR:
    return validate_ir(IR(
        problem_type="knapsack",
        sense="maximize",
        variables=[Variable(name=f"take_{n}", meaning=n) for n, _, _ in KS_ITEMS],
        objective=Objective(linear=[LinearTerm(var=f"take_{n}", coef=v) for n, _, v in KS_ITEMS]),
        constraints=[Constraint(label="capacity", type="linear_le",
                                terms=[LinearTerm(var=f"take_{n}", coef=w) for n, w, _ in KS_ITEMS], rhs=KS_CAP)],
        decode_spec=DecodeSpec(shape="selection"),
    ))


def knapsack_optimum() -> tuple[Fraction, set]:
    best, best_set = None, None
    for r in range(len(KS_ITEMS) + 1):
        for combo in itertools.combinations(KS_ITEMS, r):
            if sum(Fraction(w) for _, w, _ in combo) <= Fraction(KS_CAP):
                value = sum(Fraction(v) for _, _, v in combo)
                if best is None or value > best:
                    best, best_set = value, {n for n, _, _ in combo}
    return best, best_set


def test_golden_knapsack4():
    ir = knapsack_ir()
    cm = compile_timed(ir)
    entry = cm.penalty_report[0]
    assert entry["scale_d"] == 2 and entry["separation_certified"] and entry["slack_bits"] == 5  # U = 20
    assert cm.n_binary_vars == 9 and cm.verification["exhaustive"] is True
    best_value, best_set = knapsack_optimum()
    x = check_common(ir, cm, -best_value)  # minimize-normalized objective
    assert {n for n, _, _ in KS_ITEMS if x[f"take_{n}"]} == best_set
    assert best_value == 115 and best_set == {"gold", "silver", "bronze"}  # weight 10.0 exactly


# ---------------------------------------------------------------------------
# MaxCut(K4) — unconstrained quadratic, weighted edges, maximize
# ---------------------------------------------------------------------------

MC_EDGES = [(0, 1, 1.0), (0, 2, 2.0), (0, 3, 3.0), (1, 2, 4.0), (1, 3, 5.0), (2, 3, 6.0)]


def maxcut_ir() -> IR:
    linear = {}
    quadratic = []
    for u, v, w in MC_EDGES:
        linear[u] = linear.get(u, 0.0) + w
        linear[v] = linear.get(v, 0.0) + w
        quadratic.append(QuadraticTerm(var_a=f"side_{u}", var_b=f"side_{v}", coef=-2.0 * w))
    return validate_ir(IR(
        problem_type="maxcut",
        sense="maximize",
        variables=[Variable(name=f"side_{i}", meaning=f"node {i}") for i in range(4)],
        objective=Objective(linear=[LinearTerm(var=f"side_{i}", coef=c) for i, c in sorted(linear.items())],
                            quadratic=quadratic),
        decode_spec=DecodeSpec(shape="partition"),
    ))


def maxcut_optimum() -> float:
    return max(sum(w for u, v, w in MC_EDGES if ((s >> u) & 1) != ((s >> v) & 1)) for s in range(16))


def test_golden_maxcut_k4():
    ir = maxcut_ir()
    cm = compile_timed(ir)
    assert cm.penalty_report == [] and cm.n_binary_vars == 4
    assert cm.verification["witness_checked"] is True and cm.verification["witness_source"] == "canonical"
    x = check_common(ir, cm, Fraction(-maxcut_optimum()))
    cut = sum(w for u, v, w in MC_EDGES if x[f"side_{u}"] != x[f"side_{v}"])
    assert cut == maxcut_optimum() == 14.0


# ---------------------------------------------------------------------------
# Portfolio(4, k=2) — quadratic risk incl. diagonal self-pairs + exactly_k
# ---------------------------------------------------------------------------

PF_RETURNS = [0.12, 0.10, 0.07, 0.03]
PF_COV = [
    [0.040, 0.006, 0.002, 0.001],
    [0.006, 0.030, 0.004, 0.002],
    [0.002, 0.004, 0.020, 0.003],
    [0.001, 0.002, 0.003, 0.010],
]
PF_LAMBDA = 0.5
PF_K = 2


def portfolio_ir(cov=PF_COV, extra_constraints=()) -> IR:
    names = [f"hold_{i}" for i in range(4)]
    quadratic = [
        QuadraticTerm(var_a=names[i], var_b=names[j], coef=PF_LAMBDA * cov[i][j])
        for i in range(4) for j in range(4)
    ]  # includes (i,i) self-pairs and both (i,j)/(j,i) orders on purpose
    return validate_ir(IR(
        problem_type="portfolio",
        sense="minimize",
        variables=[Variable(name=n, meaning=n) for n in names],
        objective=Objective(linear=[LinearTerm(var=names[i], coef=-PF_RETURNS[i]) for i in range(4)],
                            quadratic=quadratic),
        constraints=[Constraint(label="budget_k", type="exactly_k", group=names, k=PF_K)] + list(extra_constraints),
        decode_spec=DecodeSpec(shape="selection"),
    ))


def portfolio_objective(sel, cov=PF_COV) -> Fraction:
    """Independent oracle under the pipeline's coefficient semantics: every
    IR float denotes ``snap_fraction(float)`` (the IR holds the float product
    ``PF_LAMBDA * cov[i][j]``, so the oracle snaps that same float)."""
    total = Fraction(0)
    for i in sel:
        total -= snap_fraction(PF_RETURNS[i], 10**6)
    for i in sel:
        for j in sel:
            total += snap_fraction(PF_LAMBDA * cov[i][j], 10**6)
    return total


def portfolio_optimum(cov=PF_COV):
    return min((portfolio_objective(sel, cov), sel) for sel in itertools.combinations(range(4), PF_K))


def test_golden_portfolio4_k2():
    ir = portfolio_ir()
    cm = compile_timed(ir)
    assert cm.n_binary_vars == 4
    best_value, best_sel = portfolio_optimum()
    x = check_common(ir, cm, best_value)
    assert {i for i in range(4) if x[f"hold_{i}"]} == set(best_sel)
    assert cm.penalty_report[0]["type"] == "exactly_k" and cm.penalty_report[0]["scale_d"] == 1
    # self-pairs folded into linear, (i,j)/(j,i) canonicalized: 4 linear + 6 quadratic exact terms
    assert len(cm.exact_polynomial.quadratic) == 6


def test_portfolio_covariance_stressor_dynamic_range_warns_but_certifies():
    cov = [
        [1e3, 5e-6, 2e-6, 1e-6],
        [5e-6, 2e2, 4e-6, 2e-6],
        [2e-6, 4e-6, 5e1, 3e-6],
        [1e-6, 2e-6, 3e-6, 1e-2],
    ]
    ir = portfolio_ir(cov)
    cm = compile_timed(ir)
    best_value, best_sel = portfolio_optimum(cov)
    x = check_common(ir, cm, best_value)
    assert {i for i in range(4) if x[f"hold_{i}"]} == set(best_sel)
    # the 1e3 entry inflates M (UB − LB), so the 1e-6 entries ride on top of
    # ~2M in every quadratic coefficient: the float cast must still resolve
    # the gap between the best and second-best feasible selections
    values = sorted(portfolio_objective(sel, cov) for sel in itertools.combinations(range(4), PF_K))
    gap = float(values[1] - values[0])
    assert 0 < cm.verification["float_cast_bound"] < gap / 2
    assert cm.verification["exhaustive"] and cm.verification["ground_state_optimal"] is True
    # with the cardinality penalty on every pair the final QUBO's dynamic range
    # is bounded (~4), so no dynamic-range warning is honest here; the raw
    # covariance range shows up in the summary's max_abs_coef instead
    assert not any("dynamic range" in w for w in cm.warnings)
    assert cm.to_summary_dict()["max_abs_coef"] > 1e3


def _budget(prices, budget):
    return Constraint(label="budget", type="linear_le",
                      terms=[LinearTerm(var=f"hold_{i}", coef=p) for i, p in enumerate(prices)], rhs=budget)


def _assert_t1_random(ir: IR, cm: CompiledModel, seed: int, n: int = 64):
    rng = random.Random(seed)
    tolerance = Fraction(cm.verification["energy_identity_tolerance"])
    for _ in range(n):
        b = {q: rng.randint(0, 1) for q in cm.variable_map.qubit_names}
        assert abs(cm.unscale_energy(cm.bqm.energy(b)) - penalized_energy(ir, cm, b)) <= tolerance


def _budget_optimum(prices, budget):
    feasible = [sel for sel in itertools.combinations(range(4), PF_K)
                if sum(snap_fraction(prices[i], 10**6) for i in sel) <= snap_fraction(budget, 10**6)]
    return min((portfolio_objective(sel), sel) for sel in feasible)


def test_portfolio_badly_scaled_budget_snaps_and_certifies():
    prices = [12.34, 9.87, 0.13, 4.51]  # 2-decimal prices -> d = 100
    ir = portfolio_ir(extra_constraints=[_budget(prices, 20.0)])
    cm = compile_timed(ir)
    entry = next(e for e in cm.penalty_report if e["constraint"] == "budget")
    assert entry["scale_d"] == 100 and entry["separation_certified"] is True
    assert entry["slack_bits"] == 11  # U = 2000 -> 11 bits
    assert cm.verification["separation_certified"] is True and cm.verification["float_resolution_ok"] is True
    assert cm.verification["exhaustive"] is True  # N = 15
    gran = next(g for g in cm.verification["granularity"] if g["constraint"] == "budget")
    assert gran == {"constraint": "budget", "scale_d": 100, "snapped": True, "scaled": True,
                    "expanded": False, "reachability": "not_applicable"}
    best_value, best_sel = _budget_optimum(prices, 20.0)
    x = check_common(ir, cm, best_value)
    assert {i for i in range(4) if x[f"hold_{i}"]} == set(best_sel)
    witness = {f"hold_{i}": int(i in best_sel) for i in range(4)}
    cm_w = compile_ir(ir, settings=S(), witness=witness)
    assert cm_w.verification["witness_checked"] is True and cm_w.bqm == cm.bqm
    _assert_t1_random(ir, cm, seed=1)


def test_portfolio_fine_decimal_budget_snaps_but_float_cannot_carry_it():
    """d = 1e6 makes M·B² ≈ 5e14: the exact math is right (T1 holds), but the
    float artifact's rigorous energy tolerance (~0.6 objective units) is not
    below the separation margin (1) nor the objective granularity — the
    compiler must flag that instead of licensing 'optimal'."""
    prices = [12.34, 9.87, 0.000123, 4.51]  # denominators 100, 100, 1e6, 100 -> d = 1e6
    ir = portfolio_ir(extra_constraints=[_budget(prices, 20.0)])
    cm = compile_timed(ir)
    entry = next(e for e in cm.penalty_report if e["constraint"] == "budget")
    assert entry["scale_d"] == 10**6 and entry["slack_bits"] == 25 and entry["method"] == "bound"
    assert entry["separation_certified"] is False  # margin 1 <= 2 · float tolerance
    assert cm.verification["constraints_certified"] is False
    assert cm.verification["separation_certified"] is False  # never licenses "optimal"
    assert cm.verification["energy_identity_tolerance"] > 0.25
    assert cm.verification["optimality_tolerance"] == 2 * cm.verification["energy_identity_tolerance"]
    float_warnings = [w for w in cm.warnings if w.startswith("float precision")]
    assert len(float_warnings) == 1 and "'budget'" in float_warnings[0]
    assert "QOPT_PENALTY_ALPHA" in float_warnings[0] and "still audited" in float_warnings[0]
    assert cm.verification["exhaustive"] is False  # N = 29
    gran = next(g for g in cm.verification["granularity"] if g["constraint"] == "budget")
    assert gran == {"constraint": "budget", "scale_d": 10**6, "snapped": True, "scaled": True,
                    "expanded": False, "reachability": "not_applicable"}
    # the exact artifact is still faithful (T1) and the true optimum sits at zero penalty
    best_value, best_sel = _budget_optimum(prices, 20.0)
    witness = {f"hold_{i}": int(i in best_sel) for i in range(4)}
    cm_w = compile_ir(ir, settings=S(), witness=witness)
    assert cm_w.verification["witness_checked"] is True and cm_w.bqm == cm.bqm
    residual = snap_fraction(20.0, 10**6) - sum(snap_fraction(prices[i], 10**6) for i in best_sel)
    bits = cm.variable_map.encode(witness, {"budget": int(residual * 10**6)})
    assert penalized_energy(ir, cm, bits) == best_value
    _assert_t1_random(ir, cm, seed=3)


def test_portfolio_budget_past_the_cap_is_flagged_not_silent():
    prices = [1234.56, 987.65, 0.000123, 45.1]  # 1234.56 · 1e6 > int_scale_cap
    ir = portfolio_ir(extra_constraints=[_budget(prices, 2000.0)])
    cm = compile_timed(ir)
    entry = next(e for e in cm.penalty_report if e["constraint"] == "budget")
    assert entry["separation_certified"] is False and entry["scale_d"] == 1
    assert cm.verification["separation_certified"] is False
    assert any("budget" in w and "penalty_hint" in w for w in cm.warnings)
    # the exactly_k constraint is still certified on its own
    assert next(e for e in cm.penalty_report if e["constraint"] == "budget_k")["separation_certified"] is True
    # and the artifact is still faithful (T1) everywhere
    _assert_t1_random(ir, cm, seed=2)


# ---------------------------------------------------------------------------
# Scheduling(3) — one_hot per task over allowed slots + conflict linear_le
# ---------------------------------------------------------------------------

SC_TASKS = {"A": [0, 1], "B": [0, 1, 2], "C": [1, 2]}
SC_CONFLICTS = [("A", "B"), ("B", "C")]
SC_COST = {"A": 1.0, "B": 2.0, "C": 3.0}  # cost of task t in slot s = SC_COST[t] * (s + 1)


def scheduling_ir() -> IR:
    names = [f"{t}_s{s}" for t, slots in SC_TASKS.items() for s in slots]
    linear = [LinearTerm(var=f"{t}_s{s}", coef=SC_COST[t] * (s + 1)) for t, slots in SC_TASKS.items() for s in slots]
    constraints = [Constraint(label=f"{t}_once", type="one_hot", group=[f"{t}_s{s}" for s in slots])
                   for t, slots in SC_TASKS.items()]
    for a, b in SC_CONFLICTS:
        for s in set(SC_TASKS[a]) & set(SC_TASKS[b]):
            constraints.append(Constraint(label=f"conflict_{a}{b}_s{s}", type="linear_le",
                                          terms=[LinearTerm(var=f"{a}_s{s}", coef=1.0), LinearTerm(var=f"{b}_s{s}", coef=1.0)],
                                          rhs=1.0))
    return validate_ir(IR(
        problem_type="scheduling",
        variables=[Variable(name=n, meaning=n) for n in names],
        objective=Objective(linear=linear),
        constraints=constraints,
        decode_spec=DecodeSpec(shape="assignment"),
    ))


def scheduling_optimum():
    best = None
    for choice in itertools.product(*[SC_TASKS[t] for t in SC_TASKS]):
        slots = dict(zip(SC_TASKS, choice))
        if any(slots[a] == slots[b] for a, b in SC_CONFLICTS):
            continue
        cost = sum(SC_COST[t] * (s + 1) for t, s in slots.items())
        if best is None or cost < best[0]:
            best = (cost, slots)
    return best


def test_golden_scheduling3():
    ir = scheduling_ir()
    cm = compile_timed(ir)
    assert cm.n_ir_vars == 7 and cm.n_slack_bits == 4  # four conflict slots, U = 1 each
    assert cm.verification["exhaustive"] is True
    best_cost, best_slots = scheduling_optimum()
    x = check_common(ir, cm, Fraction(best_cost))
    slots = {t: next(s for s in SC_TASKS[t] if x[f"{t}_s{s}"]) for t in SC_TASKS}
    assert slots == best_slots
    for a, b in SC_CONFLICTS:
        assert slots[a] != slots[b]
    conflict_entries = [e for e in cm.penalty_report if e["constraint"].startswith("conflict")]
    assert all(e["slack_bits"] == 1 and e["separation_certified"] for e in conflict_entries)
