"""Dispatch, gate and guards of the exact reference (app/postprocess/reference.py).

Method order (enumeration -> template fast paths -> MILP), the rule that the
fast paths run only on the template's own model, the budget and every
refusal, containment of anything unexpected, and the exact re-check that
discards a wrong answer.
"""

from __future__ import annotations

import json
from fractions import Fraction

import numpy as np
import pytest

from app.config import Settings
from app.ir.model import Constraint, IntegerVariable, LinearTerm, QuadraticTerm
from app.llm.formulator import formulate_from_template
from app.postprocess import reference as reference_module
from app.postprocess.baseline import enumerate_ir_space
from app.postprocess.exact_dp import ExactSolution
from app.postprocess.reference import (
    STATUS_ERROR,
    STATUS_PROVEN,
    STATUS_SKIPPED,
    STATUS_TIME_LIMIT,
    quality_block,
    recheck,
    reference_budget,
    run_reference,
)
from app.templates.registry import get_template
from scripts.reference_goldens import KNAPSACK_OPTIMA, TSP_OPTIMA, knapsack24_data, tsp12_data


def S(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


SNAP = int(S().snap_max_denom)


def job(kind: str, data: dict):
    """(ir, template, data) exactly as the pipeline holds them after formulate."""
    outcome = formulate_from_template(kind, data)
    return outcome.ir, get_template(kind), outcome.formulation.data


def ref(ir, template=None, data=None, budget=10.0, **overrides):
    return run_reference(ir, template=template, data=data, settings=S(**overrides), budget_s=budget)


def maxcut_data(n: int, seed: int, density: float = 0.3) -> dict:
    rng = np.random.default_rng(seed)
    nodes = [f"n{i}" for i in range(n)]
    edges = [{"u": nodes[i], "v": nodes[j], "weight": float(rng.integers(1, 10))}
             for i in range(n) for j in range(i + 1, n) if rng.random() < density]
    return {"nodes": nodes, "edges": edges}


# ---------------------------------------------------------------------------
# method order
# ---------------------------------------------------------------------------


def test_small_models_use_the_enumeration():
    data = {"items": [{"name": f"i{i}", "weight": float(i + 1), "value": float(10 - i)} for i in range(8)],
            "capacity": 12.0}
    r = ref(*job("knapsack", data))
    assert (r.method, r.status, r.exact_proof) == ("exhaustive", STATUS_PROVEN, True)
    assert r.objective == r.bound == enumerate_ir_space(job("knapsack", data)[0], SNAP)["objective"]


@pytest.mark.parametrize("seed", sorted(KNAPSACK_OPTIMA))
def test_knapsack_goldens_take_the_dp(seed):
    r = ref(*job("knapsack", knapsack24_data(seed)))
    assert (r.method, r.status, r.exact_proof) == ("knapsack_dp", STATUS_PROVEN, True)
    assert -r.objective == -r.bound == KNAPSACK_OPTIMA[seed]


@pytest.mark.parametrize("seed", sorted(TSP_OPTIMA))
def test_tsp_goldens_take_held_karp_then_mtz_when_it_is_off(seed):
    ir, tmpl, data = job("tsp", tsp12_data(seed))
    r = ref(ir, tmpl, data)
    assert (r.method, r.status, r.exact_proof) == ("held_karp", STATUS_PROVEN, True)
    assert r.objective == TSP_OPTIMA[seed]
    m = ref(ir, tmpl, data, reference_held_karp_max_cities=0)
    assert (m.method, m.status, m.exact_proof) == ("tsp_mtz_milp", STATUS_PROVEN, False)
    assert m.objective == m.bound == TSP_OPTIMA[seed]


def test_other_templates_and_oversized_tables_take_the_converter():
    ir, tmpl, data = job("maxcut", maxcut_data(22, 1))
    r = ref(ir, tmpl, data)
    assert (r.method, r.status, r.exact_proof) == ("milp", STATUS_PROVEN, False)
    ir, tmpl, data = job("knapsack", knapsack24_data(42))
    r = ref(ir, tmpl, data, reference_dp_max_cells=10)  # the table would need 2424 cells
    assert (r.method, r.status) == ("milp", STATUS_PROVEN) and -r.objective == KNAPSACK_OPTIMA[42]


# ---------------------------------------------------------------------------
# the fast paths only ever see the template's own model
# ---------------------------------------------------------------------------


def knapsack20(seed: int) -> dict:
    """20 items: above the enumeration limit, small enough to enumerate as an oracle."""
    data = knapsack24_data(seed)
    return {"items": data["items"][:20], "capacity": 80.0}


def test_a_side_constraint_sends_the_model_to_the_converter():
    ir, tmpl, data = job("knapsack", knapsack20(42))
    dp = ref(ir, tmpl, data)
    chosen = [n for n, v in dp.assignments.items() if v]
    # forbid the DP's own first two items together, as a traced side constraint would
    side = Constraint(label="C1_not_together", type="linear_le",
                      terms=[LinearTerm(var=chosen[0], coef=1.0), LinearTerm(var=chosen[1], coef=1.0)], rhs=1.0)
    extra = ir.model_copy(update={"constraints": list(ir.constraints) + [side]})
    r = ref(extra, tmpl, data)
    assert (r.method, r.status) == ("milp", STATUS_PROVEN)
    assert r.assignments[chosen[0]] + r.assignments[chosen[1]] <= 1
    assert r.objective == enumerate_ir_space(extra, SNAP)["objective"] >= dp.objective


def test_a_pair_bonus_sends_the_model_to_the_converter():
    ir, tmpl, data = job("knapsack", knapsack20(43))
    bonus = QuadraticTerm(var_a="x_0", var_b="x_1", coef=-500.0)  # maximize +500 when both are loaded
    extra = ir.model_copy(update={"objective": ir.objective.model_copy(
        update={"quadratic": [bonus]})})
    r = ref(extra, tmpl, data)
    assert (r.method, r.status) == ("milp", STATUS_PROVEN)
    assert r.objective == enumerate_ir_space(extra, SNAP)["objective"]


def test_no_data_or_a_changed_objective_means_no_fast_path():
    ir, tmpl, data = job("tsp", tsp12_data(44))
    # which method is chosen is the point here, not how far HiGHS gets
    assert ref(ir, tmpl, None, budget=0.2).method == "milp"
    assert ref(ir, None, data, budget=0.2).method == "milp"
    changed = ir.model_copy(update={"objective": ir.objective.model_copy(update={"constant": 5.0})})
    assert ref(changed, tmpl, data, budget=0.2).method == "milp"


# ---------------------------------------------------------------------------
# budget and refusals
# ---------------------------------------------------------------------------


def test_budget_is_the_smallest_of_the_three_limits():
    s = S()
    assert reference_budget(s, time_limit_s=60, remaining_s=59) == 10.0
    assert reference_budget(s, time_limit_s=10, remaining_s=9.9) == 2.475
    assert reference_budget(s, time_limit_s=100, remaining_s=12) == 3.0
    assert reference_budget(S(reference_time_limit_s=0), time_limit_s=60, remaining_s=60) == 0.0
    assert reference_budget(s, time_limit_s=60, remaining_s=-1) == 0.0


def test_refusals_are_skipped_with_a_reason():
    ir, tmpl, data = job("knapsack", knapsack24_data(42))
    off = ref(ir, tmpl, data, reference_time_limit_s=0)
    assert off.status == STATUS_SKIPPED and "disabled" in off.reason
    tiny = ref(ir, tmpl, data, budget=0.01)
    assert tiny.status == STATUS_SKIPPED and "0.05 s" in tiny.reason and tiny.objective is None
    big = ref(ir, tmpl, data, max_vars=20)
    assert big.status == STATUS_SKIPPED and "max_vars" in big.reason
    ir, tmpl, data = job("maxcut", maxcut_data(22, 2))
    nomilp = ref(ir, tmpl, data, reference_milp_max_columns=0)
    assert nomilp.status == STATUS_SKIPPED and "disabled" in nomilp.reason
    cap = ref(ir, tmpl, data, reference_milp_max_columns=30)
    assert cap.status == STATUS_SKIPPED and "columns" in cap.reason


def test_a_hard_model_stops_at_the_time_limit_with_a_checked_incumbent():
    ir, tmpl, data = job("maxcut", maxcut_data(100, 7, density=0.5))
    r = ref(ir, tmpl, data, budget=0.3)
    assert (r.method, r.status) == ("milp", STATUS_TIME_LIMIT)
    assert r.assignments is not None and recheck(ir, r.assignments, SNAP)[0] == r.objective
    assert r.bound is None or r.bound <= r.objective
    assert r.time_s < 3.0


# ---------------------------------------------------------------------------
# containment and the exact re-check
# ---------------------------------------------------------------------------


def test_anything_unexpected_becomes_an_error_never_an_exception(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(reference_module, "knapsack_dp", boom)
    r = ref(*job("knapsack", knapsack24_data(42)))
    assert (r.method, r.status) == ("knapsack_dp", STATUS_ERROR)
    assert "RuntimeError" in r.reason and r.objective is None and r.assignments is None


def test_a_wrong_fast_path_answer_is_discarded_with_a_warning(monkeypatch):
    ir, tmpl, data = job("knapsack", knapsack24_data(42))
    everything = {v.name: 1 for v in ir.variables}  # far over capacity
    monkeypatch.setattr(reference_module, "knapsack_dp",
                        lambda *a, **k: ExactSolution(everything, Fraction(-2000), "fake"))
    r = ref(ir, tmpl, data)
    assert r.status == STATUS_ERROR and r.objective is None
    assert "capacity" in r.reason and r.warnings and r.warnings[0].startswith("exact reference discarded")
    good = ref(ir, tmpl, data, reference_dp_max_cells=0)  # the converter is unaffected
    assert -good.objective == KNAPSACK_OPTIMA[42]
    monkeypatch.setattr(reference_module, "knapsack_dp",
                        lambda *a, **k: ExactSolution(good.assignments, Fraction(-5000), "fake"))
    r = ref(ir, tmpl, data)
    assert r.status == STATUS_ERROR and "differs" in r.reason


def test_recheck_rejects_values_outside_their_domain():
    from app.ir.model import DecodeSpec, IR, Objective, Variable
    from app.ir.validate import validate_ir

    ir = validate_ir(IR(
        problem_type="generic", sense="minimize",
        variables=[Variable(name="x", meaning="choice")],
        integer_variables=[IntegerVariable(name="y", meaning="amount", lower=0.0, upper=3.0, bits=2)],
        objective=Objective(linear=[LinearTerm(var="x", coef=1.0), LinearTerm(var="y", coef=1.0)]),
        constraints=[Constraint(label="c", type="linear_ge", terms=[LinearTerm(var="y", coef=1.0)], rhs=1.0)],
        decode_spec=DecodeSpec(shape="generic"),
    ))
    assert recheck(ir, {"x": 0, "y": Fraction(1)}, SNAP) == (Fraction(1), None)
    assert "0 or 1" in recheck(ir, {"x": 2, "y": Fraction(1)}, SNAP)[1]
    assert "grid" in recheck(ir, {"x": 0, "y": Fraction(3, 2)}, SNAP)[1]
    assert "grid" in recheck(ir, {"x": 0, "y": Fraction(4)}, SNAP)[1]
    assert "violates 1" in recheck(ir, {"x": 0, "y": Fraction(0)}, SNAP)[1]


def test_the_quality_block_is_in_the_original_sense_and_strict_json():
    r = ref(*job("knapsack", knapsack24_data(42)))
    block = quality_block(r, -1)  # knapsack is a maximize problem
    assert block["objective"] == block["bound"] == 1033.0
    assert (block["method"], block["status"], block["reason"]) == ("knapsack_dp", STATUS_PROVEN, None)
    json.dumps(block, allow_nan=False)
    empty = quality_block(None, 1)
    assert empty["status"] == STATUS_SKIPPED and empty["objective"] is None and empty["time_s"] is None
    json.dumps(empty, allow_nan=False)
