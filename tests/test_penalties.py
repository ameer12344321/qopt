"""Penalty math (QUBO_CORRECTNESS Phases 1, 3, 4, 6): bound math on
adversarial signs, the decimal snap path, hint override and certificate
flips, vacuous / infeasible / floor-tightening branches, non-integer
equality rhs, unscaled fallbacks, dynamic-range warning, determinism."""

from __future__ import annotations

import json
import math
import random
from fractions import Fraction

import dimod
import numpy as np
import pytest

from app.compiler import (
    CompiledModel,
    compile_ir,
    evaluate_ir_objective,
    ir_constraint_violations,
    penalized_energy,
    snap_fraction,
)
from app.compiler.penalties import (
    UNREACHABLE_EQUALITY,
    INFEASIBLE_CONSTRAINT,
    dynamic_range,
    dynamic_range_warning,
    exact_constraint_forms,
    rationalize_objective,
)
from app.config import Settings
from app.errors import CompileError, ProblemTooLargeForTierError
from app.ir.model import IR, Constraint, LinearTerm, Objective, QuadraticTerm, Variable
from app.ir.validate import validate_ir


def S(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def make_ir(
    names,
    linear=(),
    quadratic=(),
    constant=0.0,
    constraints=(),
    sense="minimize",
) -> IR:
    ir = IR(
        problem_type="generic",
        sense=sense,
        variables=[Variable(name=n, meaning=n) for n in names],
        objective=Objective(
            linear=[LinearTerm(var=v, coef=c) for v, c in linear],
            quadratic=[QuadraticTerm(var_a=a, var_b=b, coef=c) for a, b, c in quadratic],
            constant=constant,
        ),
        constraints=list(constraints),
    )
    return validate_ir(ir)


def le(label, terms, rhs, hint=None):
    return Constraint(
        label=label,
        type="linear_le",
        terms=[LinearTerm(var=v, coef=c) for v, c in terms],
        rhs=rhs,
        penalty_hint=hint,
    )


def ge(label, terms, rhs, hint=None):
    return Constraint(
        label=label,
        type="linear_ge",
        terms=[LinearTerm(var=v, coef=c) for v, c in terms],
        rhs=rhs,
        penalty_hint=hint,
    )


def eq(label, terms, rhs, hint=None):
    return Constraint(
        label=label,
        type="linear_eq",
        terms=[LinearTerm(var=v, coef=c) for v, c in terms],
        rhs=rhs,
        penalty_hint=hint,
    )


def all_bit_dicts(cm: CompiledModel):
    names = cm.variable_map.qubit_names
    for r in range(1 << len(names)):
        yield {n: (r >> i) & 1 for i, n in enumerate(names)}


def true_energy(cm: CompiledModel, bits) -> float:
    return float(cm.unscale_energy(cm.bqm.energy(bits)))


def tol(cm: CompiledModel) -> float:
    return cm.verification["energy_identity_tolerance"] + 1e-9


def report_entry(cm: CompiledModel, label: str) -> dict:
    return next(e for e in cm.penalty_report if e["constraint"] == label)


# ---------------------------------------------------------------------------
# Phase 1 — rationalization + UB/LB on adversarial signs
# ---------------------------------------------------------------------------


def test_rationalize_objective_folds_and_bounds_on_adversarial_signs():
    ir = make_ir(
        ["a", "b", "c"],
        linear=[("a", 3.0), ("a", -5.0), ("b", 0.1), ("b", 0.2), ("c", 2.0), ("c", -2.0)],
        quadratic=[("a", "b", -4.0), ("b", "a", 1.5), ("c", "c", -7.0), ("a", "c", 2.0), ("c", "a", -2.0)],
        constant=100.0,
    )
    index = {"a": 0, "b": 1, "c": 2}
    ro = rationalize_objective(ir, index, 10**6)
    # a: 3 − 5 = −2 ; b: 0.1 + 0.2 = 3/10 (snapped) ; c: linear 0 dropped, then self-pair −7 folded in
    assert ro.linear == {0: Fraction(-2), 1: Fraction(3, 10), 2: Fraction(-7)}
    # (a,b)+(b,a) = −2.5 ; (a,c)+(c,a) = 0 dropped
    assert ro.quadratic == {(0, 1): Fraction(-5, 2)}
    assert ro.constant == Fraction(100)
    assert ro.upper_bound == Fraction(3, 10)
    assert ro.lower_bound == Fraction(-2) + Fraction(-7) + Fraction(-5, 2)
    assert ro.objective_range == ro.upper_bound - ro.lower_bound


@pytest.mark.parametrize("seed", range(12))
def test_any_single_violation_costs_more_than_the_whole_objective_range(seed: int):
    """T3 by brute force on adversarial random signs: every infeasible qubit
    state has strictly higher energy than every feasible one."""
    rng = random.Random(seed)
    names = ["p", "q", "r", "s"]
    linear = [(n, rng.choice([-1, 1]) * rng.randint(1, 50) / rng.choice([1, 2, 4, 10])) for n in names]
    quadratic = [
        ("p", "q", rng.choice([-1, 1]) * rng.randint(1, 60)),
        ("r", "s", rng.choice([-1, 1]) * rng.randint(1, 60)),
        ("p", "s", rng.choice([-1, 1]) * rng.randint(1, 60)),
    ]
    kind = rng.choice(["le", "eq", "ge"])
    terms = [(n, rng.randint(1, 5)) for n in names]
    if kind == "le":
        cons = le("cap", terms, 6)
    elif kind == "ge":
        cons = ge("cap", terms, 6)
    else:
        cons = eq("cap", terms, 6)
    try:
        ir = make_ir(names, linear, quadratic, constraints=[cons])
        cm = compile_ir(ir, settings=S())
    except CompileError as exc:  # an unsatisfiable random equality is legitimate
        # INFEASIBLE_CONSTRAINT: rhs outside the lhs range.
        # UNREACHABLE_EQUALITY: rhs inside the range but off the lattice the
        # integer coefficients generate (e.g. 5p + 5q + 2r + 3s = 6).
        assert exc.details["reason"] in (INFEASIBLE_CONSTRAINT, UNREACHABLE_EQUALITY)
        return
    entry = report_entry(cm, "cap")
    ro = rationalize_objective(ir, {n: i for i, n in enumerate(names)}, 10**6)
    assert entry["separation_certified"] is True
    if entry["method"] == "vacuous":
        assert entry["M"] == 0.0 and cm.variable_map.slack_groups == []
        return
    assert Fraction(entry["M"]) > ro.objective_range
    feas_energy, infeas_energy, feas_objective = [], [], []
    for bits in all_bit_dicts(cm):
        x = cm.variable_map.inverse(bits)["assignments"]
        e = penalized_energy(ir, cm, bits)
        assert abs(true_energy(cm, bits) - float(e)) <= tol(cm)
        if ir_constraint_violations(ir, x):
            infeas_energy.append(e)
        else:
            feas_energy.append(e)
            feas_objective.append(evaluate_ir_objective(ir, x))
    assert cm.verification["feasible_exists"] is bool(feas_objective)
    if feas_objective:
        # some slack choice zeroes the penalty of every feasible point, so the
        # feasible minimum energy is the true optimum ...
        assert min(feas_energy) == min(feas_objective)
        # ... and every infeasible qubit state (any slack) lies strictly above
        # every feasible objective value: T3's separation
        if infeas_energy:
            assert min(infeas_energy) > max(feas_objective)


# ---------------------------------------------------------------------------
# Phase 3 — snap path, tightening, vacuous, infeasible
# ---------------------------------------------------------------------------


def test_snap_fraction_rule():
    assert snap_fraction(0.1, 10**6) == Fraction(1, 10)
    assert snap_fraction(0.2, 10**6) == Fraction(1, 5)
    assert snap_fraction(0.3, 10**6) == Fraction(3, 10)
    assert snap_fraction(0.75, 10**6) == Fraction(3, 4)
    assert snap_fraction(3.0, 10**6) == Fraction(3)
    assert snap_fraction(1 / 3, 10**6) == Fraction(1, 3)  # the double nearest 1/3 renders 1/3
    ugly = 0.7234981723498172
    assert snap_fraction(ugly, 10**6) == Fraction(ugly)  # no rational <= 1e6 round-trips
    assert snap_fraction(0.1, 0) == Fraction(0.1)  # snapping disabled -> exact dyadic
    assert snap_fraction(0.1, 10**6) + snap_fraction(0.2, 10**6) <= snap_fraction(0.3, 10**6)


def test_decimal_capacity_snaps_and_certifies():
    ir = make_ir(
        ["a", "b", "c"],
        linear=[("a", -6.0), ("b", -10.0), ("c", -12.0)],
        constraints=[le("capacity", [("a", 0.1), ("b", 0.2), ("c", 0.3)], 0.3)],
    )
    cm = compile_ir(ir, settings=S())
    entry = report_entry(cm, "capacity")
    assert entry["scale_d"] == 10 and entry["separation_certified"] is True
    assert entry["method"] == "bound" and entry["slack_bits"] == 2  # U = 3 -> [1, 2]
    assert cm.verification["granularity"] == [
        {"constraint": "capacity", "scale_d": 10, "snapped": True, "scaled": True,
         "expanded": False, "reachability": "not_applicable"}
    ]
    assert cm.verification["separation_certified"] is True
    assert cm.verification["exhaustive"] is True and cm.verification["ground_state_optimal"] is True
    best = dimod.ExactSolver().sample(cm.bqm).first
    x = cm.variable_map.inverse(best.sample)["assignments"]
    assert x == {"a": 1, "b": 1, "c": 0}  # 0.1 + 0.2 <= 0.3 is feasible and optimal
    assert ir_constraint_violations(ir, x) == []
    assert evaluate_ir_objective(ir, x) == Fraction(-16)
    assert abs(true_energy(cm, best.sample) + 16.0) <= tol(cm)
    assert cm.verification["float_resolution_ok"] is True


def test_floor_tightening_of_le_rhs_is_exact():
    ir_half = make_ir(["x", "y"], [("x", -1.0), ("y", -1.0)], constraints=[le("c", [("x", 1), ("y", 1)], 1.5)])
    ir_one = make_ir(["x", "y"], [("x", -1.0), ("y", -1.0)], constraints=[le("c", [("x", 1), ("y", 1)], 1.0)])
    cm_half = compile_ir(ir_half, settings=S())
    cm_one = compile_ir(ir_one, settings=S())
    assert report_entry(cm_half, "c")["slack_bits"] == 1  # U = 1 after floor
    assert cm_half.bqm == cm_one.bqm
    assert cm_half.offset == cm_one.offset and cm_half.norm_scale == cm_one.norm_scale
    ground = cm_half.variable_map.inverse(dimod.ExactSolver().sample(cm_half.bqm).first.sample)
    assert sum(ground["assignments"].values()) == 1


def test_linear_ge_is_the_negated_linear_le():
    ir_ge = make_ir(["x", "y"], [("x", 1.0), ("y", 2.0)], constraints=[ge("c", [("x", 1), ("y", 1)], 1)])
    ir_le = make_ir(["x", "y"], [("x", 1.0), ("y", 2.0)], constraints=[le("c", [("x", -1), ("y", -1)], -1)])
    cm_ge = compile_ir(ir_ge, settings=S())
    cm_le = compile_ir(ir_le, settings=S())
    assert cm_ge.bqm == cm_le.bqm and cm_ge.offset == cm_le.offset
    assert report_entry(cm_ge, "c")["type"] == "linear_ge"
    ground = cm_ge.variable_map.inverse(dimod.ExactSolver().sample(cm_ge.bqm).first.sample)
    assert ground["assignments"] == {"x": 1, "y": 0}


def test_vacuous_le_emits_no_penalty_and_is_a_bqm_no_op():
    base = make_ir(["x", "y"], [("x", -1.0), ("y", -3.0)], quadratic=[("x", "y", 2.0)])
    with_vac = make_ir(
        ["x", "y"], [("x", -1.0), ("y", -3.0)], quadratic=[("x", "y", 2.0)],
        constraints=[le("loose", [("x", 1), ("y", 1)], 5.0, hint=99.0)],
    )
    cm0 = compile_ir(base, settings=S())
    cm1 = compile_ir(with_vac, settings=S())
    entry = report_entry(cm1, "loose")
    assert entry == {
        "constraint": "loose", "type": "linear_le", "M": 0.0, "method": "vacuous",
        "scale_d": 1, "separation_certified": True, "margin": None, "slack_bits": 0,
        "reachability": "not_applicable", "note": None,
    }
    assert cm1.bqm == cm0.bqm and cm1.offset == cm0.offset
    assert cm1.n_binary_vars == 2 and cm1.variable_map.slack_groups == []


def test_u_zero_le_becomes_a_pure_equality_with_no_slack():
    ir = make_ir(["x", "y"], [("x", -1.0), ("y", -1.0)], constraints=[le("zero", [("x", 1), ("y", 1)], 0.0)])
    cm = compile_ir(ir, settings=S())
    entry = report_entry(cm, "zero")
    assert entry["method"] == "bound" and entry["slack_bits"] == 0 and entry["separation_certified"]
    ground = cm.variable_map.inverse(dimod.ExactSolver().sample(cm.bqm).first.sample)
    assert ground["assignments"] == {"x": 0, "y": 0}


@pytest.mark.parametrize(
    "constraint, keys",
    [
        (le("impossible", [("x", 1), ("y", 1)], -1.0), {"min_lhs", "max_lhs", "rhs"}),
        (ge("impossible", [("x", 1), ("y", 1)], 3.0), {"min_lhs", "max_lhs", "rhs"}),
        (eq("impossible", [("x", 1), ("y", 1)], 3.0), {"min_lhs", "max_lhs", "rhs"}),
        (eq("impossible", [("x", 1), ("y", 1)], 1.5), {"rhs", "scaled_rhs"}),
        (eq("impossible", [("x", 0.5), ("y", 0.5)], 0.75), {"rhs", "scaled_rhs"}),
    ],
)
def test_infeasible_constraints_raise_with_numbers(constraint, keys):
    ir = make_ir(["x", "y"], [("x", 1.0), ("y", 1.0)], constraints=[constraint])
    with pytest.raises(CompileError) as info:
        compile_ir(ir, settings=S())
    exc = info.value
    assert exc.error_code == "COMPILE_ERROR" and exc.stage == "compiling"
    assert exc.details["reason"] == INFEASIBLE_CONSTRAINT
    assert exc.details["constraint"] == "impossible"
    assert keys <= set(exc.details)
    assert "impossible" in exc.detail
    body = exc.problem_dict("req-1")
    json.dumps(body)  # JSON-serializable numbers only


def test_eq_with_fractional_rhs_that_scales_to_an_integer_is_fine():
    ir = make_ir(["x", "y"], [("x", 1.0), ("y", 1.0)], constraints=[eq("half", [("x", 0.5), ("y", 0.5)], 0.5)])
    cm = compile_ir(ir, settings=S())
    assert report_entry(cm, "half")["scale_d"] == 2
    ground = cm.variable_map.inverse(dimod.ExactSolver().sample(cm.bqm).first.sample)
    assert sum(ground["assignments"].values()) == 1


def test_duplicate_terms_fold_identically():
    a = make_ir(["x", "y"], [("x", -1.0), ("y", -1.0)], constraints=[le("c", [("x", 1), ("x", 1), ("y", 1)], 3)])
    b = make_ir(["x", "y"], [("x", -1.0), ("y", -1.0)], constraints=[le("c", [("x", 2), ("y", 1)], 3)])
    ca, cb = compile_ir(a, settings=S()), compile_ir(b, settings=S())
    assert ca.bqm == cb.bqm and ca.penalty_report == cb.penalty_report


def test_one_hot_equals_exactly_k_one_equals_unit_equality():
    names = ["a", "b", "c"]
    lin = [("a", 1.0), ("b", 2.0), ("c", 3.0)]
    oh = make_ir(names, lin, constraints=[Constraint(label="g", type="one_hot", group=names)])
    ek = make_ir(names, lin, constraints=[Constraint(label="g", type="exactly_k", group=names, k=1)])
    ueq = make_ir(names, lin, constraints=[eq("g", [(n, 1) for n in names], 1)])
    cms = [compile_ir(i, settings=S()) for i in (oh, ek, ueq)]
    assert cms[0].bqm == cms[1].bqm == cms[2].bqm
    assert cms[0].offset == cms[1].offset == cms[2].offset
    assert [e["type"] for e in (cms[0].penalty_report[0], cms[1].penalty_report[0])] == ["one_hot", "exactly_k"]


# ---------------------------------------------------------------------------
# Phase 4 — M, hints, certificates
# ---------------------------------------------------------------------------


def test_bound_method_M_and_margin_and_alpha():
    ir = make_ir(["x", "y"], [("x", 4.0), ("y", -6.0)], quadratic=[("x", "y", 2.5)],
                 constraints=[eq("e", [("x", 1), ("y", 1)], 1)])
    cm1 = compile_ir(ir, settings=S(penalty_alpha=1.0))
    cm2 = compile_ir(ir, settings=S(penalty_alpha=2.0))
    rng = Fraction(4) + Fraction(5, 2) - Fraction(-6)  # UB − LB = 12.5
    e1, e2 = report_entry(cm1, "e"), report_entry(cm2, "e")
    assert Fraction(e1["M"]) == rng + 1 and e1["margin"] == 1.0
    assert Fraction(e2["M"]) == 2 * (rng + 1) and Fraction(e2["margin"]) == 2 * (rng + 1) - rng
    assert e1["method"] == e2["method"] == "bound"


def test_hint_override_in_scaled_units_and_too_small_hint_flips_certificate():
    names = ["a", "b", "c"]
    lin = [("a", -6.0), ("b", -10.0), ("c", -12.0)]  # range = 28
    big = make_ir(names, lin, constraints=[le("cap", [("a", 0.1), ("b", 0.2), ("c", 0.3)], 0.3, hint=1.0)])
    cm_big = compile_ir(big, settings=S())
    e = report_entry(cm_big, "cap")
    assert e["method"] == "hint" and e["M"] == 100.0 and e["scale_d"] == 10  # hint · d²
    assert e["separation_certified"] is True and e["margin"] == 72.0
    assert cm_big.warnings == []

    small = make_ir(names, lin, constraints=[le("cap", [("a", 0.1), ("b", 0.2), ("c", 0.3)], 0.3, hint=0.2)])
    cm_small = compile_ir(small, settings=S())
    e = report_entry(cm_small, "cap")
    assert e["method"] == "hint" and e["M"] == 20.0
    assert e["separation_certified"] is False and e["margin"] == -8.0
    assert cm_small.verification["separation_certified"] is False
    assert any("penalty_hint" in w and "at least 0.29" in w for w in cm_small.warnings)
    # never an error, and T1 still holds on every state
    for bits in all_bit_dicts(cm_small):
        assert abs(true_energy(cm_small, bits) - float(penalized_energy(small, cm_small, bits))) <= 1e-9
    # the exhaustive pass notices the ground state is no longer optimal (or says it still is), honestly
    assert cm_small.verification["exhaustive"] is True
    assert cm_small.verification["ground_state_optimal"] in (True, False)
    if cm_small.verification["ground_state_optimal"] is False:
        assert any("not the true optimum" in w for w in cm_small.warnings)


def test_hint_at_exactly_the_boundary_is_not_certified():
    # range = 28 -> hint·d² must exceed 28; hint = 0.28 gives exactly 28 -> not certified
    names = ["a", "b", "c"]
    lin = [("a", -6.0), ("b", -10.0), ("c", -12.0)]
    ir = make_ir(names, lin, constraints=[le("cap", [("a", 0.1), ("b", 0.2), ("c", 0.3)], 0.3, hint=0.28)])
    cm = compile_ir(ir, settings=S())
    assert report_entry(cm, "cap")["separation_certified"] is False
    ir2 = make_ir(names, lin, constraints=[le("cap", [("a", 0.1), ("b", 0.2), ("c", 0.3)], 0.3, hint=0.29)])
    assert report_entry(compile_ir(ir2, settings=S()), "cap")["separation_certified"] is True


# ---------------------------------------------------------------------------
# Unscaled fallbacks — flagged, never silent, still faithful (T1)
# ---------------------------------------------------------------------------


def _assert_t1_on_random_states(ir: IR, cm: CompiledModel, seed: int = 0, n: int = 64):
    rng = random.Random(seed)
    names = cm.variable_map.qubit_names
    tolerance = Fraction(cm.verification["energy_identity_tolerance"])
    for _ in range(n):
        bits = {q: rng.randint(0, 1) for q in names}
        assert abs(cm.unscale_energy(cm.bqm.energy(bits)) - penalized_energy(ir, cm, bits)) <= tolerance


def test_non_snappable_coefficient_compiles_unscaled_and_flagged():
    ugly = 0.7234981723498172
    ir = make_ir(["x", "y"], [("x", -1.0), ("y", -2.0)], constraints=[le("odd", [("x", ugly), ("y", 1.0)], 1.5)])
    cm = compile_ir(ir, settings=S())
    e = report_entry(cm, "odd")
    assert e["scale_d"] == 1 and e["separation_certified"] is False and e["margin"] is None
    assert cm.verification["granularity"][0] == {
        "constraint": "odd", "scale_d": 1, "snapped": False, "scaled": False,
        "expanded": False, "reachability": "not_applicable",
    }
    assert any("could not be scaled to integers" in w and "penalty_hint" in w for w in cm.warnings)
    _assert_t1_on_random_states(ir, cm)
    # with a hint the warning says the hint is in effect
    ir_h = make_ir(["x", "y"], [("x", -1.0), ("y", -2.0)], constraints=[le("odd", [("x", ugly), ("y", 1.0)], 1.5, hint=7.0)])
    cm_h = compile_ir(ir_h, settings=S())
    assert report_entry(cm_h, "odd")["M"] == 7.0 and report_entry(cm_h, "odd")["method"] == "hint"
    assert any("compiled with your penalty_hint 7" in w for w in cm_h.warnings)


def test_int_scale_cap_trips_the_unscaled_path():
    ir = make_ir(["x", "y"], [("x", -1.0), ("y", -2.0)], constraints=[le("huge", [("x", 3e9), ("y", 1.0)], 2e9)])
    cm = compile_ir(ir, settings=S())
    e = report_entry(cm, "huge")
    assert e["separation_certified"] is False and e["scale_d"] == 1 and e["method"] == "bound"
    assert e["slack_bits"] == 31  # U = 2e9 on the raw (integer) coefficients
    assert cm.verification["granularity"][0]["scaled"] is False
    assert any("exceeds the cap" in w for w in cm.warnings)
    _assert_t1_on_random_states(ir, cm)


def test_slack_width_cap_keeps_integer_scaling_but_caps_and_flags():
    names = [f"x{i}" for i in range(4)]
    ir = make_ir(names, [(n, -1.0) for n in names], constraints=[le("room", [(n, 10) for n in names], 25)])
    cm = compile_ir(ir, settings=S(slack_max_bits=3))
    e = report_entry(cm, "room")
    assert e["slack_bits"] == 3 and e["scale_d"] == 1 and e["separation_certified"] is False
    assert cm.variable_map.slack_group("room").upper == 7  # capped from U = 25
    assert cm.verification["granularity"][0]["scaled"] is True  # integer scaling kept
    assert any("QOPT_SLACK_MAX_BITS" in w for w in cm.warnings)
    _assert_t1_on_random_states(ir, cm)
    full = compile_ir(ir, settings=S())
    assert report_entry(full, "room")["slack_bits"] == 5 and report_entry(full, "room")["separation_certified"]
    # a residual above the cap is penalized (flagged), one within it is not
    ground_full = full.variable_map.inverse(dimod.ExactSolver().sample(full.bqm).first.sample)["assignments"]
    assert sum(ground_full.values()) == 2  # 20 <= 25, the true optimum
    vac = make_ir(names, [(n, -1.0) for n in names], constraints=[le("room", [(n, 10) for n in names], 100)])
    assert report_entry(compile_ir(vac, settings=S()), "room")["method"] == "vacuous"


# ---------------------------------------------------------------------------
# Phase 6 diagnostics, preconditions, the size guard, determinism
# ---------------------------------------------------------------------------


def test_dynamic_range_warning_fires_above_1e6():
    assert dynamic_range([]) is None and dynamic_range_warning(None) is None
    assert dynamic_range([Fraction(1), Fraction(-4), Fraction(0)]) == 4
    ir = make_ir(["x", "y"], [("x", 1.0), ("y", 2e7)])
    cm = compile_ir(ir, settings=S())
    assert any("dynamic range" in w and "exceeds 1e6" in w for w in cm.warnings)
    assert compile_ir(make_ir(["x", "y"], [("x", 1.0), ("y", 2e5)]), settings=S()).warnings == []


def test_preconditions_are_enforced_inside_the_compiler():
    raw = IR(
        problem_type="generic", sense="maximize",
        variables=[Variable(name="x", meaning="x")],
        objective=Objective(linear=[LinearTerm(var="x", coef=1.0)]),
    )
    with pytest.raises(CompileError) as info:
        compile_ir(raw, settings=S())
    assert info.value.details["reason"] == "PRECONDITION_FAILED"
    dangling = IR(
        problem_type="generic",
        variables=[Variable(name="x", meaning="x")],
        objective=Objective(linear=[LinearTerm(var="ghost", coef=1.0)]),
    )
    with pytest.raises(CompileError) as info:
        compile_ir(dangling, settings=S())
    assert info.value.details["reason"] == "PRECONDITION_FAILED"
    assert info.value.errors and info.value.errors[0]["code"] == "DANGLING_VAR_REF"


def test_size_guard_counts_slack_bits_and_names_the_cap():
    names = ["a", "b", "c"]
    ir = make_ir(names, [(n, -1.0) for n in names], constraints=[le("cap", [(n, 3) for n in names], 7)])
    cm = compile_ir(ir, settings=S())
    assert cm.n_binary_vars == 3 + 3  # U = 7 -> 3 slack bits
    with pytest.raises(ProblemTooLargeForTierError) as info:
        compile_ir(ir, settings=S(), max_vars=5)
    assert info.value.details == {
        "n_binary_vars": 6, "max_vars": 5, "cap_kind": "deployment", "setting": "QOPT_MAX_VARS",
    }
    # the message names the real limit and the setting behind it, never a plan
    assert "limit of 5" in info.value.detail and "QOPT_MAX_VARS" in info.value.detail
    assert "plan" not in info.value.detail and "upgrade" not in info.value.detail.lower()
    assert compile_ir(ir, settings=S(), max_vars=6).n_binary_vars == 6


def test_compile_is_deterministic_and_byte_identical():
    names = ["a", "b", "c", "d"]
    ir = make_ir(
        names, [(n, (-1.0) ** i * (i + 0.1)) for i, n in enumerate(names)],
        quadratic=[("a", "b", 0.3), ("c", "d", -0.7)],
        constraints=[le("cap", [(n, 0.1 * (i + 1)) for i, n in enumerate(names)], 0.5),
                     Constraint(label="pick", type="exactly_k", group=names, k=2)],
    )
    a, b = compile_ir(ir, settings=S()), compile_ir(ir, settings=S())
    assert json.dumps(a.penalty_report, sort_keys=True) == json.dumps(b.penalty_report, sort_keys=True)
    assert json.dumps(a.to_summary_dict(), sort_keys=True) == json.dumps(b.to_summary_dict(), sort_keys=True)
    assert a.bqm == b.bqm and a.variable_map == b.variable_map
    assert list(a.bqm.variables) == a.variable_map.qubit_names


def test_exact_constraint_forms_keep_original_relations():
    ir = make_ir(["x", "y"], [("x", 1.0)], constraints=[ge("g", [("x", 0.1), ("y", 0.2)], 0.3),
                                                          Constraint(label="h", type="one_hot", group=["x", "y"])])
    forms = exact_constraint_forms(ir, 10**6)
    assert [f.relation for f in forms] == [">=", "=="]
    assert forms[0].terms == (("x", Fraction(1, 10)), ("y", Fraction(1, 5)))
    assert forms[0].rhs == Fraction(3, 10)
    assert forms[0].is_satisfied({"x": 1, "y": 1}) and not forms[0].is_satisfied({"x": 1, "y": 0})
    viol = ir_constraint_violations(ir, {"x": 1, "y": 1})
    assert [v["label"] for v in viol] == ["h"] and viol[0]["violation"] == 1


def test_float_cast_bound_is_zero_on_integer_data_and_norm_scale_is_a_power_of_two():
    ir = make_ir(["x", "y"], [("x", 3.0), ("y", -5.0)], quadratic=[("x", "y", 7.0)],
                 constraints=[le("c", [("x", 2), ("y", 3)], 4)])
    cm = compile_ir(ir, settings=S())
    assert cm.verification["float_cast_bound"] == 0.0
    assert math.log2(cm.norm_scale).is_integer()
    max_norm = max(abs(v) for v in list(cm.bqm.linear.values()) + list(cm.bqm.quadratic.values()))
    assert 0.5 < max_norm <= 1.0
    summary = cm.to_summary_dict()
    assert set(summary) >= {"n_binary_vars", "n_terms", "density", "max_abs_coef", "dynamic_range",
                            "norm_scale", "offset", "penalty_report", "warnings", "verification"}
    json.dumps(summary)


# ---------------------------------------------------------------------------
# Adversary findings pinned: QA-08 (unknown float resolution never licenses
# the certificate) and QA-13 (rendered bounds are themselves valid bounds)
# ---------------------------------------------------------------------------


def test_qa08_unknown_float_resolution_does_not_license_the_certificate():
    # Two off-grid full-precision coefficients one ulp apart.  (The original
    # attack used 1.0 and 1.0 + 2^-51; under snap_fraction rule (2) that pair
    # reads as the same decimal 1 — float representation noise — which is the
    # intended behaviour, so the attack needs coefficients the noise rule
    # cannot legitimately merge.)
    base = 1.2345678901234567
    names = [f"x{i}" for i in range(17)]
    lin = [(names[0], base), (names[1], math.nextafter(base, math.inf))] + [(names[i], 2.0) for i in range(2, 17)]
    ir = make_ir(names, lin, constraints=[Constraint(label="oh", type="one_hot", group=names)])
    cm = compile_ir(ir, settings=S())
    v = cm.verification
    assert v["exhaustive"] is False and v["constraints_certified"] is True
    assert v["float_resolution_ok"] is None and v["float_resolution_basis"] is None
    assert v["separation_certified"] is False  # unknown never licenses "optimal"
    assert all(e["separation_certified"] for e in cm.penalty_report)  # exact T3 still holds
    assert any("could not be established" in w and "optimality_tolerance" in w for w in cm.warnings)
    # the same shape at N = 16 is decided by the exhaustive direct check
    names16 = names[:16]
    lin16 = [(names16[0], base), (names16[1], math.nextafter(base, math.inf))] + [(names16[i], 2.0) for i in range(2, 16)]
    cm16 = compile_ir(make_ir(names16, lin16, constraints=[Constraint(label="oh", type="one_hot", group=names16)]), settings=S())
    assert cm16.verification["float_resolution_ok"] is False and cm16.verification["separation_certified"] is False
    # a decimal objective at N = 17 is still certified through the granularity bound
    lin_dec = [(n, 1.0 + 0.25 * i) for i, n in enumerate(names)]
    cm_dec = compile_ir(make_ir(names, lin_dec, constraints=[Constraint(label="oh", type="one_hot", group=names)]), settings=S())
    assert cm_dec.verification["float_resolution_ok"] is True
    assert cm_dec.verification["float_resolution_basis"] == "objective_granularity"
    assert cm_dec.verification["separation_certified"] is True


@pytest.mark.parametrize("seed", range(6))
def test_qa13_rendered_bounds_never_sit_below_the_exact_bounds(seed: int):
    rng = random.Random(seed)
    names = [f"v{i}" for i in range(5)]
    lin = [(n, rng.randint(-99, 99) / 100) for n in names]
    quad = [(names[i], names[j], rng.randint(-99, 99) / 100) for i in range(5) for j in range(i + 1, 5)]
    ir = make_ir(names, lin, quad, constraints=[le("cap", [(n, rng.randint(1, 9) / 10) for n in names], 1.3)])
    cm = compile_ir(ir, settings=S())
    poly, norm = cm.exact_polynomial, cm.norm_scale_exact
    qn = cm.variable_map.qubit_names
    exact_eps = Fraction(0)
    for i, c in poly.linear.items():
        exact_eps += abs(Fraction(float(cm.bqm.linear[qn[i]])) - c / norm)
    for (i, j), c in poly.quadratic.items():
        exact_eps += abs(Fraction(float(cm.bqm.quadratic[(qn[i], qn[j])])) - c / norm)
    exact_bound = exact_eps * norm
    rendered = Fraction(cm.verification["float_cast_bound"])
    assert rendered >= exact_bound
    assert rendered <= exact_bound * (1 + Fraction(1, 2**50)) or rendered == Fraction(math.nextafter(float(exact_bound), math.inf))
    assert Fraction(cm.verification["optimality_tolerance"]) >= 2 * Fraction(cm.verification["energy_identity_tolerance"]) * (1 - Fraction(1, 2**52))
    assert Fraction(cm.verification["energy_identity_tolerance"]) >= rendered
    assert Fraction(cm.verification["objective_granularity"]) <= Fraction(1, math.lcm(*[snap_fraction(c, 10**6).denominator for _, c in lin + [(None, q[2]) for q in quad]]))


def test_qa21_provably_infeasible_model_is_never_certified():
    """A model brute force proves has no feasible assignment must not ship a
    model-level certificate: T3 is conditional on a feasible point existing.
    Per-constraint certificates and the warning are unchanged."""
    names = [f"x{i}" for i in range(5)]
    ir = make_ir(
        names,
        [(n, float(i + 1)) for i, n in enumerate(names)],
        constraints=[
            Constraint(label="all_five", type="exactly_k", group=names, k=5),
            Constraint(label="pick_one", type="one_hot", group=names[:2]),
        ],
    )
    cm = compile_ir(ir, settings=S())
    v = cm.verification
    assert v["exhaustive"] is True and v["feasible_exists"] is False
    assert v["ground_state_optimal"] is None
    assert v["constraints_certified"] is True  # exact T3 per constraint still holds
    assert all(e["separation_certified"] for e in cm.penalty_report)
    assert v["separation_certified"] is False  # never licenses "optimal" (QA-21)
    assert any("no assignment satisfies every constraint" in w for w in cm.warnings)
    # the same shape with a satisfiable cardinality is certified as before
    ok = make_ir(
        names,
        [(n, float(i + 1)) for i, n in enumerate(names)],
        constraints=[
            Constraint(label="all_five", type="exactly_k", group=names, k=2),
            Constraint(label="pick_one", type="one_hot", group=names[:2]),
        ],
    )
    cm_ok = compile_ir(ok, settings=S())
    assert cm_ok.verification["feasible_exists"] is True
    assert cm_ok.verification["separation_certified"] is True


def test_qa21_undetermined_feasibility_stays_non_blocking():
    """feasible_exists None (above the exhaustive size) must NOT block the
    certificate — only a proven-infeasible model does."""
    names = [f"y{i}" for i in range(17)]
    ir = make_ir(
        names,
        [(n, 1.0 + 0.25 * i) for i, n in enumerate(names)],
        constraints=[Constraint(label="oh", type="one_hot", group=names)],
    )
    cm = compile_ir(ir, settings=S())
    v = cm.verification
    assert v["exhaustive"] is False and v["feasible_exists"] is None
    assert v["float_resolution_ok"] is True and v["constraints_certified"] is True
    assert v["separation_certified"] is True
