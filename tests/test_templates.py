"""Template contract tests (SPEC section 11, ``test_templates`` row; section 4.6).

Per template: ``build_ir`` passes ``validate_ir`` with the expected
variable/constraint counts; ``decode`` round-trips a hand-built feasible
assignment; KPI math matches hand-computed numbers; the baseline satisfies
every IR constraint under an exact evaluator written here (no
``app.postprocess`` import — it may not exist yet); ``example_formulation``
validates as ``Formulation``; the section 4.5 limits raise pydantic errors;
``size_estimate == len(ir.variables)``; two builds are byte-identical; the
bundled demo dataset builds a valid IR; renderers print only payload numbers.
"""

from __future__ import annotations

import copy
import re
from fractions import Fraction
from math import isqrt
from typing import Any
from unittest import mock

import pytest
from pydantic import ValidationError

from app.errors import FormulationInvalidError, QoptError, ValidationApiError
from app.ir.model import IR, TEMPLATE_DATA_MODELS, Formulation
from app.ir.validate import lint_ir, validate_ir
from app.templates import (
    REGISTRY,
    TEMPLATE_IDS,
    KnapsackTemplate,
    MaxCutTemplate,
    PortfolioTemplate,
    ProblemTemplate,
    SchedulingTemplate,
    TspTemplate,
    get_demo_data,
    get_template,
)
from app.templates.scheduling import conflict_weight

BUDGET_S = 1.0
SEED = 7
EXPECTED_IDS = ["knapsack", "maxcut", "portfolio", "scheduling", "tsp"]

# ---------------------------------------------------------------------------
# Toy instances with hand-computed optima
# ---------------------------------------------------------------------------

TSP_TOY = {
    "cities": ["Alpha", "Bravo", "Charlie", "Delta"],
    "distance_matrix": [
        [0, 10, 15, 20],
        [10, 0, 35, 25],
        [15, 35, 0, 30],
        [20, 25, 30, 0],
    ],
}
TSP_OPTIMUM = 80.0  # Alpha -> Bravo -> Delta -> Charlie -> Alpha

KNAPSACK_TOY = {
    "items": [
        {"name": "Anchor", "weight": 2, "value": 3},
        {"name": "Bolt", "weight": 3, "value": 4},
        {"name": "Cable", "weight": 4, "value": 5},
        {"name": "Drum", "weight": 5, "value": 6},
    ],
    "capacity": 5,
}
KNAPSACK_OPTIMUM = 7.0  # Anchor + Bolt

_K4 = ["Ash", "Birch", "Cedar", "Dahlia"]
MAXCUT_TOY = {
    "nodes": _K4,
    "edges": [
        {"u": _K4[i], "v": _K4[j]} for i in range(4) for j in range(i + 1, 4)
    ],  # weight defaults to 1.0
}
MAXCUT_OPTIMUM = 4.0  # any 2-2 split of K4

PORTFOLIO_TOY = {
    "assets": [
        {"name": "Alpha Fund", "expected_return": 0.10},
        {"name": "Beta Fund", "expected_return": 0.05},
        {"name": "Gamma Fund", "expected_return": 0.12},
    ],
    "covariance": [
        [0.04, 0.01, 0.02],
        [0.01, 0.01, 0.0],
        [0.02, 0.0, 0.09],
    ],
    "budget_k": 2,
    "risk_aversion": 0.5,
}
PORTFOLIO_OPTIMUM = 0.135  # {Alpha, Gamma}: 0.22 - 0.5 * 0.17

SCHEDULING_TOY = {
    "tasks": [
        {"name": "Weld", "allowed_slots": [0, 1, 2]},
        {"name": "Paint", "allowed_slots": [0, 1]},
        {"name": "Inspect", "allowed_slots": [1, 2]},
    ],
    "n_slots": 3,
    "conflicts": [["Weld", "Paint"], ["Paint", "Inspect"]],
}
SCHEDULING_OPTIMUM = 2  # Paint@0, Weld@1, Inspect@1: no conflicts, slot sum 2

TOY = {
    "tsp": TSP_TOY,
    "knapsack": KNAPSACK_TOY,
    "maxcut": MAXCUT_TOY,
    "portfolio": PORTFOLIO_TOY,
    "scheduling": SCHEDULING_TOY,
}

# ---------------------------------------------------------------------------
# Tiny exact IR evaluator (independent of app.postprocess)
# ---------------------------------------------------------------------------


def _val(assignments: dict, name: str) -> int:
    return int(assignments.get(name, 0))


def objective_value(ir: IR, assignments: dict) -> Fraction:
    total = Fraction(ir.objective.constant)
    for t in ir.objective.linear:
        total += Fraction(t.coef) * _val(assignments, t.var)
    for q in ir.objective.quadratic:
        total += (
            Fraction(q.coef) * _val(assignments, q.var_a) * _val(assignments, q.var_b)
        )
    return total


def violated_constraints(ir: IR, assignments: dict) -> list[str]:
    bad: list[str] = []
    for c in ir.constraints:
        if c.type in ("linear_eq", "linear_le", "linear_ge"):
            lhs = sum(
                (Fraction(t.coef) * _val(assignments, t.var) for t in c.terms or []),
                Fraction(0),
            )
            rhs = Fraction(c.rhs)
            ok = {
                "linear_eq": lhs == rhs,
                "linear_le": lhs <= rhs,
                "linear_ge": lhs >= rhs,
            }[c.type]
        else:
            count = sum(_val(assignments, v) for v in c.group or [])
            ok = count == (1 if c.type == "one_hot" else c.k)
        if not ok:
            bad.append(c.label)
    return bad


def assert_feasible_complete(ir: IR, assignments: dict) -> None:
    names = {v.name for v in ir.variables}
    assert set(assignments) == names, "assignment must cover exactly the IR variables"
    assert all(isinstance(v, int) and v in (0, 1) for v in assignments.values())
    assert violated_constraints(ir, assignments) == []


# ---------------------------------------------------------------------------
# Numeral post-check replica (SPEC section 3 stage 6)
# ---------------------------------------------------------------------------

NUM_TOKEN = re.compile(r"-?\d+(?:\.\d+)?")


def _collect_numbers(value: Any, out: set[str]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        out.add(str(value))
        for p in range(5):
            out.add(f"{value:.{p}f}")
    elif isinstance(value, dict):
        for v in value.values():
            _collect_numbers(v, out)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _collect_numbers(v, out)


def payload_numbers(*payloads: Any) -> set[str]:
    out: set[str] = set()
    for p in payloads:
        _collect_numbers(p, out)
    return out


def assert_only_payload_numbers(text: str, *payloads: Any) -> None:
    allowed = payload_numbers(*payloads)
    missing = [tok for tok in NUM_TOKEN.findall(text) if tok not in allowed]
    assert not missing, f"renderer printed numbers absent from the payload: {missing}\n{text}"


QUALITY_HEURISTIC = {
    "certificate": "heuristic",
    "baseline_method": "nearest_neighbour_2opt",  # digits here must never be printed
    "baseline_objective": 95.0,
    "gap_vs_baseline": 15.0,
}
QUALITY_OPTIMAL = {
    "certificate": "optimal",
    "baseline_method": "exhaustive",
    "baseline_objective": 80.0,
    "gap_vs_baseline": 0.0,
    "optimal_objective": 80.0,
}
QUALITY_TRAILING = {
    "certificate": "heuristic",
    "baseline_method": "ratio_greedy",
    "baseline_objective": 7.0,
    "gap_vs_baseline": -1.5,
}


def _numeric_leaves(value: Any) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        return [x for v in value.values() for x in _numeric_leaves(v)]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in _numeric_leaves(v)]
    return []


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_lists_exactly_the_five_templates():
    assert sorted(REGISTRY) == EXPECTED_IDS
    assert sorted(TEMPLATE_IDS) == EXPECTED_IDS
    assert isinstance(REGISTRY["tsp"], TspTemplate)
    assert isinstance(REGISTRY["knapsack"], KnapsackTemplate)
    assert isinstance(REGISTRY["maxcut"], MaxCutTemplate)
    assert isinstance(REGISTRY["portfolio"], PortfolioTemplate)
    assert isinstance(REGISTRY["scheduling"], SchedulingTemplate)


@pytest.mark.parametrize("template_id", EXPECTED_IDS)
def test_registry_metadata_contract(template_id):
    template = get_template(template_id)
    assert isinstance(template, ProblemTemplate)
    assert template is REGISTRY[template_id]
    assert template.id == template_id
    assert template.data_model is TEMPLATE_DATA_MODELS[template_id]
    assert template.title and template.description and template.example_text
    assert template.industries and all(isinstance(i, str) for i in template.industries)
    assert isinstance(template.example_formulation, dict)
    assert isinstance(template.limits, dict)


@pytest.mark.parametrize("template_id", EXPECTED_IDS)
def test_limits_are_derived_from_max_vars_not_hand_picked(template_id):
    """Every advertised ceiling must BE the deployment's real limit, expressed
    in this template's units.  A stored number here drifts from QOPT_MAX_VARS
    the moment an operator changes it -- which is how a box configured for
    10 000 variables came to advertise, and enforce, 64 nodes."""
    from app.config import Settings, get_settings

    template = get_template(template_id)
    cap = int(get_settings().max_vars)
    limits = template.limits
    assert limits["sized_by"] == "QOPT_MAX_VARS"
    assert limits["max_vars"] == cap
    # the per-template ceiling tracks max_vars: tsp costs n**2, the rest cost n
    ceiling = next(v for k, v in limits.items()
                   if k.startswith("max_") and k not in ("max_vars",))
    assert ceiling == (isqrt(cap) if template_id == "tsp" else cap), limits
    # and it MOVES when the setting moves
    smaller = Settings(_env_file=None, max_vars=144)
    with mock.patch("app.templates.base.get_settings", lambda: smaller), \
         mock.patch(f"app.templates.{template_id}.get_settings", lambda: smaller):
        moved = template.limits
    assert moved["max_vars"] == 144
    ceiling2 = next(v for k, v in moved.items()
                    if k.startswith("max_") and k not in ("max_vars",))
    assert ceiling2 == (12 if template_id == "tsp" else 144), moved


def test_get_template_unknown_id_raises_typed_422():
    with pytest.raises(ValidationApiError) as exc_info:
        get_template("routing")
    err = exc_info.value
    assert isinstance(err, QoptError)
    assert err.http_status == 422
    assert err.error_code == "VALIDATION_ERROR"
    body = err.problem_dict("req-1")
    assert "routing" in body["detail"]
    assert body["supported"] == list(TEMPLATE_IDS)
    with pytest.raises(ValidationApiError):
        get_demo_data("routing")


@pytest.mark.parametrize("template_id", EXPECTED_IDS)
def test_demo_data_is_a_fresh_copy_each_time(template_id):
    first = get_demo_data(template_id)
    assert first == get_template(template_id).demo_data()
    key = next(iter(first))
    first[key] = "mutated"
    assert get_demo_data(template_id)[key] != "mutated"


# ---------------------------------------------------------------------------
# Cross-template contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("template_id", EXPECTED_IDS)
def test_example_formulation_validates_and_builds(template_id):
    template = get_template(template_id)
    parsed = Formulation.model_validate(template.example_formulation).root
    assert parsed.kind == template_id
    ir = template.build_ir(parsed.data)
    assert lint_ir(ir) == []
    validate_ir(ir)
    assert template.size_estimate(template.example_formulation["data"]) == len(
        ir.variables
    )


@pytest.mark.parametrize("template_id", EXPECTED_IDS)
def test_example_text_states_every_number_in_the_example_data(template_id):
    template = get_template(template_id)
    text = template.example_text
    for x in _numeric_leaves(template.example_formulation["data"]):
        if x == 0:
            continue
        token = str(int(x)) if x.is_integer() else repr(x)
        pattern = rf"(?<![\w.]){re.escape(token)}(?!\w|\.\d)"
        assert re.search(pattern, text), f"{token} missing from example_text"


@pytest.mark.parametrize("template_id", EXPECTED_IDS)
def test_build_ir_is_deterministic(template_id):
    template = get_template(template_id)
    data = TOY[template_id]
    first = template.build_ir(copy.deepcopy(data)).model_dump_json()
    second = template.build_ir(template.data_model.model_validate(data)).model_dump_json()
    assert first == second
    demo_a = template.build_ir(get_demo_data(template_id)).model_dump_json()
    demo_b = template.build_ir(get_demo_data(template_id)).model_dump_json()
    assert demo_a == demo_b


@pytest.mark.parametrize("template_id", EXPECTED_IDS)
def test_size_estimate_equals_variable_count(template_id):
    template = get_template(template_id)
    for data in (TOY[template_id], get_demo_data(template_id)):
        ir = template.build_ir(data)
        assert template.size_estimate(data) == len(ir.variables)
        assert template.size_estimate(template.data_model.model_validate(data)) == len(
            ir.variables
        )


@pytest.mark.parametrize("template_id", EXPECTED_IDS)
def test_demo_dataset_builds_valid_ir_and_feasible_baseline(template_id):
    template = get_template(template_id)
    data = get_demo_data(template_id)
    ir = template.build_ir(data)
    assert lint_ir(ir) == []
    normalized = validate_ir(ir)
    assert normalized.sense == "minimize"
    assert ir.problem_type == template_id
    assert ir.provenance.source == "template"
    assignments, method = template.baseline(data, BUDGET_S, SEED)
    assert method == template.baseline(data, BUDGET_S, SEED)[1]
    assert_feasible_complete(ir, assignments)
    domain = template.decode(assignments, data)
    kpis = template.kpis(domain, data)
    text = template.render_explanation(domain, kpis, QUALITY_HEURISTIC)
    assert text
    assert_only_payload_numbers(text, kpis, QUALITY_HEURISTIC)


def test_demo_sizes_are_as_documented():
    sizes = {tid: get_template(tid).size_estimate(get_demo_data(tid)) for tid in EXPECTED_IDS}
    assert sizes == {
        "tsp": 36,
        "knapsack": 8,
        "maxcut": 8,
        "portfolio": 8,
        "scheduling": 16,
    }


@pytest.mark.parametrize("template_id", EXPECTED_IDS)
def test_baseline_with_zero_budget_is_still_feasible(template_id):
    template = get_template(template_id)
    data = TOY[template_id]
    ir = template.build_ir(data)
    assignments, _ = template.baseline(data, 0.0, None)
    assert_feasible_complete(ir, assignments)


@pytest.mark.parametrize("template_id", EXPECTED_IDS)
def test_decode_is_total_on_broken_samples(template_id):
    template = get_template(template_id)
    data = TOY[template_id]
    ir = template.build_ir(data)
    all_zero = {v.name: 0 for v in ir.variables}
    all_one = {v.name: 1 for v in ir.variables}
    for sample in (all_zero, all_one, {}):
        domain = template.decode(sample, data)
        kpis = template.kpis(domain, data)
        text = template.render_explanation(domain, kpis, {})
        assert isinstance(text, str) and text
        assert_only_payload_numbers(text, kpis)


@pytest.mark.parametrize(
    "template_id, sense", [
        ("tsp", "minimize"),
        ("knapsack", "maximize"),
        ("maxcut", "maximize"),
        ("portfolio", "maximize"),
        ("scheduling", "minimize"),
    ],
)
def test_sense_is_stated_honestly_and_normalized_by_validate_ir(template_id, sense):
    template = get_template(template_id)
    ir = template.build_ir(TOY[template_id])
    assert ir.sense == sense
    assert ir.original_sense is None
    normalized = validate_ir(ir)
    assert normalized.sense == "minimize"
    assert normalized.original_sense == sense
    if sense == "maximize":
        raw = [t.coef for t in ir.objective.linear] + [q.coef for q in ir.objective.quadratic]
        neg = [t.coef for t in normalized.objective.linear] + [
            q.coef for q in normalized.objective.quadratic
        ]
        assert neg == [-c for c in raw]


@pytest.mark.parametrize(
    "template_id, quality", [
        (tid, q)
        for tid in EXPECTED_IDS
        for q in (QUALITY_HEURISTIC, QUALITY_OPTIMAL, QUALITY_TRAILING, {}, None)
    ],
)
def test_renderer_prints_only_payload_numbers(template_id, quality):
    template = get_template(template_id)
    data = TOY[template_id]
    assignments, _ = template.baseline(data, BUDGET_S, SEED)
    domain = template.decode(assignments, data)
    kpis = template.kpis(domain, data)
    text = template.render_explanation(domain, kpis, quality)
    assert text == template.render_explanation(domain, kpis, quality)
    assert_only_payload_numbers(text, kpis, quality or {})
    if quality:
        assert "2opt" not in text and "nearest_neighbour" not in text
        if quality["certificate"] == "optimal":
            assert "certified optimal" in text
        else:
            assert "not certified" in text


# ---------------------------------------------------------------------------
# TSP
# ---------------------------------------------------------------------------


def test_tsp_build_ir_shape():
    ir = validate_ir(TspTemplate().build_ir(TSP_TOY))
    assert ir.decode_spec.shape == "permutation"
    assert len(ir.variables) == 16
    assert [v.name for v in ir.variables][:5] == ["x_0_0", "x_0_1", "x_0_2", "x_0_3", "x_1_0"]
    assert len(ir.constraints) == 8
    assert all(c.type == "one_hot" and len(c.group) == 4 for c in ir.constraints)
    assert [c.label for c in ir.constraints][:2] == ["city_0_once", "city_1_once"]
    assert [c.label for c in ir.constraints][-1] == "position_3_once"
    assert ir.objective.linear == []
    assert len(ir.objective.quadratic) == 4 * 4 * 3  # n positions * n(n-1) ordered city pairs
    names = [v.name for v in ir.variables]
    for q in ir.objective.quadratic:
        assert names.index(q.var_a) < names.index(q.var_b)
    assert len({(q.var_a, q.var_b) for q in ir.objective.quadratic}) == len(
        ir.objective.quadratic
    )
    assert ir.decode_spec.labels["cities"] == TSP_TOY["cities"]


def test_tsp_decode_round_trip_and_kpis():
    template = TspTemplate()
    ir = template.build_ir(TSP_TOY)
    # Bravo@0, Delta@1, Charlie@2, Alpha@3: the optimal cycle, rotated
    assignments = {v.name: 0 for v in ir.variables}
    for city, pos in ((1, 0), (3, 1), (2, 2), (0, 3)):
        assignments[f"x_{city}_{pos}"] = 1
    assert violated_constraints(ir, assignments) == []
    domain = template.decode(assignments, TSP_TOY)
    assert domain["tour"] == ["Alpha", "Bravo", "Delta", "Charlie"]  # reported from the depot
    assert domain["tour_indices"] == [0, 1, 3, 2]
    assert domain["valid_permutation"] is True
    assert domain["closed_tour"] is True
    assert domain["total_distance"] == TSP_OPTIMUM
    assert [leg["distance"] for leg in domain["legs"]] == [10.0, 25.0, 30.0, 15.0]
    kpis = template.kpis(domain, TSP_TOY)
    assert kpis == {
        "total_distance": 80.0,
        "n_cities": 4,
        "longest_leg": 30.0,
        "shortest_leg": 10.0,
        "average_leg": 20.0,
        "valid_tour": True,
    }
    assert objective_value(ir, assignments) == Fraction(80)


def test_tsp_decode_flags_and_completes_invalid_samples():
    template = TspTemplate()
    domain = template.decode({"x_2_0": 1, "x_2_1": 1}, TSP_TOY)
    assert domain["valid_permutation"] is False
    assert sorted(domain["tour_indices"]) == [0, 1, 2, 3]
    assert domain["tour"][0] == "Alpha"
    kpis = template.kpis(domain, TSP_TOY)
    assert kpis["valid_tour"] is False
    text = template.render_explanation(domain, kpis, {})
    assert "Warning" in text


def test_tsp_baseline_is_feasible_and_optimal_on_toy():
    template = TspTemplate()
    ir = template.build_ir(TSP_TOY)
    assignments, method = template.baseline(TSP_TOY, BUDGET_S, SEED)
    assert method == "nearest_neighbour_2opt"
    assert_feasible_complete(ir, assignments)
    assert objective_value(ir, assignments) == Fraction(TSP_OPTIMUM)
    assert template.decode(assignments, TSP_TOY)["total_distance"] == TSP_OPTIMUM


def test_tsp_asymmetric_matrix_is_honoured():
    data = {
        "cities": ["Alpha", "Bravo", "Charlie"],
        "distance_matrix": [[0, 1, 9], [9, 0, 1], [1, 9, 0]],
    }
    template = TspTemplate()
    ir = validate_ir(template.build_ir(data))
    forward = {"x_0_0": 1, "x_1_1": 1, "x_2_2": 1}  # A->B->C->A costs 3
    backward = {"x_0_0": 1, "x_2_1": 1, "x_1_2": 1}  # A->C->B->A costs 27
    assert objective_value(ir, forward) == 3
    assert objective_value(ir, backward) == 27
    assignments, _ = template.baseline(data, BUDGET_S, SEED)
    assert objective_value(ir, assignments) == 3


# ---------------------------------------------------------------------------
# Knapsack
# ---------------------------------------------------------------------------


def test_knapsack_build_ir_shape():
    raw = KnapsackTemplate().build_ir(KNAPSACK_TOY)
    assert raw.sense == "maximize"
    ir = validate_ir(raw)
    assert ir.decode_spec.shape == "selection"
    assert [v.name for v in ir.variables] == ["x_0", "x_1", "x_2", "x_3"]
    assert [(t.var, t.coef) for t in raw.objective.linear] == [
        ("x_0", 3.0), ("x_1", 4.0), ("x_2", 5.0), ("x_3", 6.0)
    ]
    assert raw.objective.quadratic == []
    assert len(ir.constraints) == 1
    cap = ir.constraints[0]
    assert cap.label == "capacity" and cap.type == "linear_le" and cap.rhs == 5.0
    assert [(t.var, t.coef) for t in cap.terms] == [
        ("x_0", 2.0), ("x_1", 3.0), ("x_2", 4.0), ("x_3", 5.0)
    ]
    assert ir.decode_spec.labels["items"] == ["Anchor", "Bolt", "Cable", "Drum"]


def test_knapsack_decode_round_trip_and_kpis():
    template = KnapsackTemplate()
    ir = template.build_ir(KNAPSACK_TOY)
    assignments = {"x_0": 1, "x_1": 1, "x_2": 0, "x_3": 0}
    assert violated_constraints(ir, assignments) == []
    domain = template.decode(assignments, KNAPSACK_TOY)
    assert domain["selected"] == ["Anchor", "Bolt"]
    assert domain["selected_indices"] == [0, 1]
    assert domain["total_value"] == 7.0 and domain["total_weight"] == 5.0
    assert domain["within_capacity"] is True
    kpis = template.kpis(domain, KNAPSACK_TOY)
    assert kpis == {
        "total_value": 7.0,
        "total_weight": 5.0,
        "capacity": 5.0,
        "remaining_capacity": 0.0,
        "capacity_used_pct": 100.0,
        "n_selected": 2,
        "n_items": 4,
        "within_capacity": True,
    }
    assert objective_value(ir, assignments) == Fraction(7)
    over = template.decode({"x_2": 1, "x_3": 1}, KNAPSACK_TOY)
    assert over["within_capacity"] is False
    assert violated_constraints(ir, {"x_2": 1, "x_3": 1}) == ["capacity"]


def test_knapsack_baseline_is_feasible_and_optimal_on_toy():
    template = KnapsackTemplate()
    ir = template.build_ir(KNAPSACK_TOY)
    assignments, method = template.baseline(KNAPSACK_TOY, BUDGET_S, SEED)
    assert method == "ratio_greedy"
    assert_feasible_complete(ir, assignments)
    assert objective_value(ir, assignments) == Fraction(KNAPSACK_OPTIMUM)


def test_knapsack_baseline_uses_exact_arithmetic_on_decimal_weights():
    data = {
        "items": [
            {"name": "Ash", "weight": 0.1, "value": 1},
            {"name": "Birch", "weight": 0.2, "value": 1},
            {"name": "Cedar", "weight": 0.3, "value": 1},
        ],
        "capacity": 0.3,
    }
    template = KnapsackTemplate()
    ir = template.build_ir(data)
    assignments, _ = template.baseline(data, BUDGET_S, SEED)
    assert_feasible_complete(ir, assignments)


# ---------------------------------------------------------------------------
# Max-cut
# ---------------------------------------------------------------------------


def test_maxcut_build_ir_shape():
    raw = MaxCutTemplate().build_ir(MAXCUT_TOY)
    assert raw.sense == "maximize"
    ir = validate_ir(raw)
    assert ir.decode_spec.shape == "partition"
    assert ir.constraints == []
    assert [v.name for v in ir.variables] == ["x_0", "x_1", "x_2", "x_3"]
    assert [(t.var, t.coef) for t in raw.objective.linear] == [
        ("x_0", 3.0), ("x_1", 3.0), ("x_2", 3.0), ("x_3", 3.0)
    ]
    assert len(raw.objective.quadratic) == 6
    assert all(q.coef == -2.0 for q in raw.objective.quadratic)
    assert [(q.var_a, q.var_b) for q in raw.objective.quadratic] == [
        ("x_0", "x_1"), ("x_0", "x_2"), ("x_0", "x_3"),
        ("x_1", "x_2"), ("x_1", "x_3"), ("x_2", "x_3"),
    ]


def test_maxcut_parallel_edges_merge_and_self_loops_are_ignored():
    data = {
        "nodes": ["Ash", "Birch"],
        "edges": [
            {"u": "Ash", "v": "Birch", "weight": 2.5},
            {"u": "Birch", "v": "Ash", "weight": 1.5},
            {"u": "Ash", "v": "Ash", "weight": 9},
        ],
    }
    ir = MaxCutTemplate().build_ir(data)
    assert [(t.var, t.coef) for t in ir.objective.linear] == [("x_0", 4.0), ("x_1", 4.0)]
    assert [(q.var_a, q.var_b, q.coef) for q in ir.objective.quadratic] == [
        ("x_0", "x_1", -8.0)
    ]
    assert objective_value(ir, {"x_0": 1, "x_1": 0}) == 4
    assert objective_value(ir, {"x_0": 1, "x_1": 1}) == 0


def test_maxcut_without_cuttable_edges_is_rejected_up_front():
    for edges in ([], [{"u": "Ash", "v": "Ash", "weight": 3}], [{"u": "Ash", "v": "Birch", "weight": 0}]):
        with pytest.raises(FormulationInvalidError) as exc_info:
            MaxCutTemplate().build_ir({"nodes": ["Ash", "Birch"], "edges": edges})
        assert exc_info.value.errors[0]["code"] == "EMPTY_MODEL"
        assert exc_info.value.http_status == 422


def test_maxcut_decode_round_trip_and_kpis():
    template = MaxCutTemplate()
    ir = template.build_ir(MAXCUT_TOY)
    assignments = {"x_0": 0, "x_1": 0, "x_2": 1, "x_3": 1}
    domain = template.decode(assignments, MAXCUT_TOY)
    assert domain["side_a"] == ["Ash", "Birch"] and domain["side_b"] == ["Cedar", "Dahlia"]
    assert domain["side"] == {"Ash": "A", "Birch": "A", "Cedar": "B", "Dahlia": "B"}
    assert domain["cut_weight"] == 4.0 and domain["n_cut_edges"] == 4
    assert sorted(tuple(e[:2]) for e in domain["cut_edges"]) == [
        ("Ash", "Cedar"), ("Ash", "Dahlia"), ("Birch", "Cedar"), ("Birch", "Dahlia")
    ]
    kpis = template.kpis(domain, MAXCUT_TOY)
    assert kpis == {
        "cut_weight": 4.0,
        "total_edge_weight": 6.0,
        "cut_weight_pct": 66.67,
        "n_cut_edges": 4,
        "n_edges": 6,
        "n_nodes": 4,
        "side_a_size": 2,
        "side_b_size": 2,
    }
    assert objective_value(ir, assignments) == Fraction(4)


def test_maxcut_baseline_is_feasible_and_optimal_on_toy():
    template = MaxCutTemplate()
    ir = template.build_ir(MAXCUT_TOY)
    assignments, method = template.baseline(MAXCUT_TOY, BUDGET_S, SEED)
    assert method == "greedy_local_flip"
    assert_feasible_complete(ir, assignments)
    assert objective_value(ir, assignments) == Fraction(MAXCUT_OPTIMUM)
    again, _ = template.baseline(MAXCUT_TOY, BUDGET_S, SEED)
    assert again == assignments


def test_maxcut_baseline_beats_any_single_flip_on_demo():
    template = MaxCutTemplate()
    data = get_demo_data("maxcut")
    ir = template.build_ir(data)
    assignments, _ = template.baseline(data, BUDGET_S, SEED)
    best = objective_value(ir, assignments)
    for name in assignments:
        flipped = dict(assignments)
        flipped[name] = 1 - flipped[name]
        assert objective_value(ir, flipped) <= best


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------


def test_portfolio_build_ir_shape():
    raw = PortfolioTemplate().build_ir(PORTFOLIO_TOY)
    assert raw.sense == "maximize"
    ir = validate_ir(raw)
    assert ir.decode_spec.shape == "selection"
    assert [v.name for v in ir.variables] == ["x_0", "x_1", "x_2"]
    linear = {t.var: t.coef for t in raw.objective.linear}
    assert linear["x_0"] == pytest.approx(0.10 - 0.5 * 0.04)
    assert linear["x_1"] == pytest.approx(0.05 - 0.5 * 0.01)
    assert linear["x_2"] == pytest.approx(0.12 - 0.5 * 0.09)
    quadratic = {(q.var_a, q.var_b): q.coef for q in raw.objective.quadratic}
    assert quadratic == {("x_0", "x_1"): pytest.approx(-0.01), ("x_0", "x_2"): pytest.approx(-0.02)}
    assert len(ir.constraints) == 1
    pick = ir.constraints[0]
    assert pick.label == "pick_k" and pick.type == "exactly_k" and pick.k == 2
    assert pick.group == ["x_0", "x_1", "x_2"]
    assert ir.decode_spec.labels["budget_k"] == 2


def test_portfolio_decode_round_trip_and_kpis():
    template = PortfolioTemplate()
    ir = template.build_ir(PORTFOLIO_TOY)
    assignments = {"x_0": 1, "x_1": 1, "x_2": 0}
    assert violated_constraints(ir, assignments) == []
    domain = template.decode(assignments, PORTFOLIO_TOY)
    assert domain["holdings"] == ["Alpha Fund", "Beta Fund"]
    assert domain["selected_indices"] == [0, 1]
    assert domain["meets_budget"] is True
    assert domain["expected_return"] == pytest.approx(0.15)
    assert domain["variance"] == pytest.approx(0.07)
    assert domain["risk_adjusted_score"] == pytest.approx(0.115)
    kpis = template.kpis(domain, PORTFOLIO_TOY)
    assert kpis["expected_return"] == pytest.approx(0.15)
    assert kpis["portfolio_variance"] == pytest.approx(0.07)
    assert kpis["portfolio_risk"] == pytest.approx(0.07**0.5, abs=1e-6)
    assert kpis["risk_adjusted_score"] == pytest.approx(0.115)
    assert kpis["risk_aversion"] == 0.5
    assert (kpis["n_selected"], kpis["budget_k"], kpis["n_assets"]) == (2, 2, 3)
    assert kpis["meets_budget"] is True
    assert float(objective_value(ir, assignments)) == pytest.approx(0.115)
    short = template.decode({"x_0": 1}, PORTFOLIO_TOY)
    assert short["meets_budget"] is False
    assert violated_constraints(ir, {"x_0": 1}) == ["pick_k"]


def test_portfolio_baseline_is_feasible_and_optimal_on_toy():
    template = PortfolioTemplate()
    ir = template.build_ir(PORTFOLIO_TOY)
    assignments, method = template.baseline(PORTFOLIO_TOY, BUDGET_S, SEED)
    assert method == "score_greedy_swap"
    assert_feasible_complete(ir, assignments)
    assert assignments == {"x_0": 1, "x_1": 0, "x_2": 1}
    assert float(objective_value(ir, assignments)) == pytest.approx(PORTFOLIO_OPTIMUM)


def test_portfolio_demo_baseline_holds_exactly_k_and_is_swap_optimal():
    template = PortfolioTemplate()
    data = get_demo_data("portfolio")
    ir = template.build_ir(data)
    assignments, _ = template.baseline(data, BUDGET_S, SEED)
    assert_feasible_complete(ir, assignments)
    assert sum(assignments.values()) == data["budget_k"]
    best = objective_value(ir, assignments)
    held = [v for v, x in assignments.items() if x == 1]
    free = [v for v, x in assignments.items() if x == 0]
    for out in held:
        for inn in free:
            cand = dict(assignments)
            cand[out], cand[inn] = 0, 1
            assert objective_value(ir, cand) <= best + Fraction(1, 10**9)


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------


def test_scheduling_build_ir_shape_and_conflict_weight():
    template = SchedulingTemplate()
    data = template.data_model.model_validate(SCHEDULING_TOY)
    assert conflict_weight(data) == 7  # 3 tasks * (3 - 1) + 1
    ir = validate_ir(template.build_ir(SCHEDULING_TOY))
    assert ir.decode_spec.shape == "assignment"
    assert [v.name for v in ir.variables] == [
        "x_0_0", "x_0_1", "x_0_2", "x_1_0", "x_1_1", "x_2_1", "x_2_2"
    ]
    assert [(t.var, t.coef) for t in ir.objective.linear] == [
        ("x_0_1", 1.0), ("x_0_2", 2.0), ("x_1_1", 1.0), ("x_2_1", 1.0), ("x_2_2", 2.0)
    ]
    assert [(q.var_a, q.var_b, q.coef) for q in ir.objective.quadratic] == [
        ("x_0_0", "x_1_0", 7.0), ("x_0_1", "x_1_1", 7.0), ("x_1_1", "x_2_1", 7.0)
    ]
    assert [(c.label, c.type, c.group) for c in ir.constraints] == [
        ("task_0_once", "one_hot", ["x_0_0", "x_0_1", "x_0_2"]),
        ("task_1_once", "one_hot", ["x_1_0", "x_1_1"]),
        ("task_2_once", "one_hot", ["x_2_1", "x_2_2"]),
    ]
    assert ir.decode_spec.labels["conflict_weight"] == 7
    assert ir.decode_spec.labels["allowed_slots"] == [[0, 1, 2], [0, 1], [1, 2]]


def test_scheduling_decode_round_trip_and_kpis():
    template = SchedulingTemplate()
    ir = template.build_ir(SCHEDULING_TOY)
    assignments = {v.name: 0 for v in ir.variables}
    assignments.update({"x_0_1": 1, "x_1_0": 1, "x_2_1": 1})  # Weld@1, Paint@0, Inspect@1
    assert violated_constraints(ir, assignments) == []
    domain = template.decode(assignments, SCHEDULING_TOY)
    assert domain["assignment"] == {"Weld": 1, "Paint": 0, "Inspect": 1}
    assert domain["slots"] == [
        {"slot": 0, "tasks": ["Paint"]},
        {"slot": 1, "tasks": ["Weld", "Inspect"]},
    ]
    assert domain["conflicts"] == [] and domain["n_conflicts"] == 0
    assert domain["unassigned"] == [] and domain["valid_assignment"] is True
    kpis = template.kpis(domain, SCHEDULING_TOY)
    assert kpis == {
        "conflicts": 0,
        "n_tasks": 3,
        "n_slots": 3,
        "slots_used": 2,
        "slot_indices_used": [0, 1],
        "latest_slot_index": 1,
        "slot_index_sum": 2,
        "max_tasks_in_a_slot": 2,
        "n_unassigned": 0,
        "valid_assignment": True,
    }
    assert objective_value(ir, assignments) == Fraction(SCHEDULING_OPTIMUM)
    # a conflicting schedule costs W per realised conflict plus its slot sum
    clash = {v.name: 0 for v in ir.variables}
    clash.update({"x_0_0": 1, "x_1_0": 1, "x_2_2": 1})  # Weld@0 & Paint@0 clash
    clash_domain = template.decode(clash, SCHEDULING_TOY)
    assert clash_domain["conflicts"] == [{"task_a": "Weld", "task_b": "Paint", "slot": 0}]
    assert template.kpis(clash_domain, SCHEDULING_TOY)["conflicts"] == 1
    assert objective_value(ir, clash) == Fraction(7 * 1 + 2)


def test_scheduling_baseline_is_feasible_conflict_free_and_optimal_on_toy():
    template = SchedulingTemplate()
    ir = template.build_ir(SCHEDULING_TOY)
    assignments, method = template.baseline(SCHEDULING_TOY, BUDGET_S, SEED)
    assert method == "earliest_feasible_greedy"
    assert_feasible_complete(ir, assignments)
    assert objective_value(ir, assignments) == Fraction(SCHEDULING_OPTIMUM)
    assert template.decode(assignments, SCHEDULING_TOY)["n_conflicts"] == 0


def test_scheduling_baseline_finds_conflict_free_schedule_when_greedy_fails():
    # Greedy (most-constrained first) would paint itself into a corner here
    # unless it backtracks: Alpha and Beta both prefer slot 0, Gamma must be 0.
    data = {
        "tasks": [
            {"name": "Alpha", "allowed_slots": [0, 1]},
            {"name": "Beta", "allowed_slots": [0, 1]},
            {"name": "Gamma", "allowed_slots": [0]},
            {"name": "Delta", "allowed_slots": [1]},
        ],
        "n_slots": 2,
        "conflicts": [["Alpha", "Beta"], ["Alpha", "Gamma"], ["Beta", "Delta"]],
    }
    template = SchedulingTemplate()
    ir = template.build_ir(data)
    assignments, _ = template.baseline(data, BUDGET_S, SEED)
    assert_feasible_complete(ir, assignments)
    domain = template.decode(assignments, data)
    assert domain["n_conflicts"] == 0
    assert domain["assignment"] == {"Alpha": 1, "Beta": 0, "Gamma": 0, "Delta": 1}


def test_scheduling_over_constrained_instance_still_yields_feasible_ir_assignment():
    data = {
        "tasks": [
            {"name": "Alpha", "allowed_slots": [0]},
            {"name": "Beta", "allowed_slots": [0]},
        ],
        "n_slots": 1,
        "conflicts": [["Alpha", "Beta"]],
    }
    template = SchedulingTemplate()
    ir = validate_ir(template.build_ir(data))
    assignments, _ = template.baseline(data, BUDGET_S, SEED)
    assert_feasible_complete(ir, assignments)
    domain = template.decode(assignments, data)
    kpis = template.kpis(domain, data)
    assert kpis["conflicts"] == 1
    text = template.render_explanation(domain, kpis, {})
    # the broken rule is the first thing said, before the schedule itself
    assert text.startswith("This schedule breaks 1 stated rule(s): 1 pair(s) of tasks that must "
                           "not share a slot are in the same slot. Recommended schedule - ")
    assert "No schedule found within the allowed slots avoids every conflict" in text
    assert "the feasibility audit does not count them" in text
    assert_only_payload_numbers(text, kpis)


def test_scheduling_duplicate_slots_and_self_conflicts_are_collapsed():
    data = {
        "tasks": [
            {"name": "Alpha", "allowed_slots": [1, 1, 0]},
            {"name": "Beta", "allowed_slots": [0]},
        ],
        "n_slots": 2,
        "conflicts": [["Alpha", "Alpha"], ["Alpha", "Beta"], ["Beta", "Alpha"]],
    }
    template = SchedulingTemplate()
    ir = validate_ir(template.build_ir(data))
    assert [v.name for v in ir.variables] == ["x_0_0", "x_0_1", "x_1_0"]
    assert template.size_estimate(data) == 3
    assert [(q.var_a, q.var_b) for q in ir.objective.quadratic] == [("x_0_0", "x_1_0")]


def test_scheduling_demo_baseline_is_conflict_free():
    template = SchedulingTemplate()
    data = get_demo_data("scheduling")
    ir = template.build_ir(data)
    assignments, _ = template.baseline(data, BUDGET_S, SEED)
    assert_feasible_complete(ir, assignments)
    domain = template.decode(assignments, data)
    assert domain["n_conflicts"] == 0
    assert objective_value(ir, assignments) < conflict_weight(
        template.data_model.model_validate(data)
    )


# ---------------------------------------------------------------------------
# SPEC section 4.5 limits (enforced by the shared data models)
# ---------------------------------------------------------------------------


def _tsp(n: int) -> dict:
    return {"cities": [f"C{i}" for i in range(n)], "distance_matrix": [[0] * n for _ in range(n)]}


@pytest.mark.parametrize(
    "template_id, data, match", [
        ("tsp", _tsp(2), "at least 3"),
        ("tsp", {"cities": ["A", "B", "C"], "distance_matrix": [[0, 1], [1, 0]]}, "square"),
        ("tsp", {"cities": ["A", "B", "C"], "distance_matrix": [[0, 1, 2], [1, 0, -3], [2, 3, 0]]}, ">= 0"),
        ("knapsack", {"items": [], "capacity": 5}, "at least 1"),
        ("knapsack", {"items": [{"name": "a", "weight": 0, "value": 1}], "capacity": 5}, "greater than 0"),
        ("knapsack", {"items": [{"name": "a", "weight": 1, "value": -1}], "capacity": 5}, "greater than or equal to 0"),
        ("knapsack", {"items": [{"name": "a", "weight": 1, "value": 1}], "capacity": 0}, "greater than 0"),
        ("maxcut", {"nodes": ["A"], "edges": []}, "at least 2"),
        ("maxcut", {"nodes": ["A", "B"], "edges": [{"u": "A", "v": "Z"}]}, "unknown node"),
        ("maxcut", {"nodes": ["A", "A"], "edges": []}, "duplicate"),
        ("portfolio", {"assets": [{"name": "A", "expected_return": 0.1}], "covariance": [[1]], "budget_k": 1}, "at least 2"),
        ("portfolio", {"assets": [{"name": "A", "expected_return": 0.1}, {"name": "B", "expected_return": 0.1}], "covariance": [[1, 0], [0, 1]], "budget_k": 2}, "1 <= k < n_assets"),
        ("portfolio", {"assets": [{"name": "A", "expected_return": 0.1}, {"name": "B", "expected_return": 0.1}], "covariance": [[1, 0], [0, 1]], "budget_k": 0}, "greater than or equal to 1"),
        ("portfolio", {"assets": [{"name": "A", "expected_return": 0.1}, {"name": "B", "expected_return": 0.1}], "covariance": [[1, 0]], "budget_k": 1}, "square"),
        ("portfolio", {"assets": [{"name": "A", "expected_return": 0.1}, {"name": "B", "expected_return": 0.1}], "covariance": [[1, 0], [0, 1]], "budget_k": 1, "risk_aversion": -0.1}, "greater than or equal to 0"),
        ("scheduling", {"tasks": [{"name": "a", "allowed_slots": [3]}], "n_slots": 3}, "outside"),
        ("scheduling", {"tasks": [{"name": "a", "allowed_slots": [0]}], "n_slots": 1, "conflicts": [["a", "zz"]]}, "unknown task"),
        ("scheduling", {"tasks": [{"name": "a", "allowed_slots": [0]}], "n_slots": 1, "conflicts": [["a"]]}, "pair"),
        ("scheduling", {"tasks": [{"name": "a", "allowed_slots": []}], "n_slots": 1}, "at least 1"),
    ],
)
def test_data_limits_raise_validation_errors(template_id, data, match):
    template = get_template(template_id)
    with pytest.raises(ValidationError, match=match):
        template.data_model.model_validate(data)
    with pytest.raises(ValidationError):
        template.build_ir(data)


# The five rows removed from the table above, as the positive assertions they
# became.  Each was a 422 at intake purely because its data model carried a
# hand-picked ceiling; none is near QOPT_MAX_VARS = 10 000.
@pytest.mark.parametrize(
    "template_id, data, n_vars", [
        ("tsp", _tsp(13), 169),
        ("knapsack", {"items": [{"name": f"i{i}", "weight": 1, "value": 1} for i in range(65)], "capacity": 5}, 65),
        ("maxcut", {"nodes": [f"n{i}" for i in range(65)],
                    "edges": [{"u": f"n{i}", "v": f"n{i + 1}", "weight": 1} for i in range(64)]}, 65),
        ("portfolio", {"assets": [{"name": f"a{i}", "expected_return": 0.1} for i in range(33)],
                       "covariance": [[1 if i == j else 0 for j in range(33)] for i in range(33)],
                       "budget_k": 3}, 33),
        ("scheduling", {"tasks": [{"name": f"t{i}", "allowed_slots": [0, 1]} for i in range(21)],
                        "n_slots": 20}, 42),
    ],
)
def test_datasets_over_the_old_per_template_caps_are_accepted(template_id, data, n_vars):
    template = get_template(template_id)
    template.data_model.model_validate(data)          # no pydantic ceiling
    ir = validate_ir(template.build_ir(data))         # no lint ceiling either
    assert len(ir.variables) == n_vars
    assert template.size_estimate(data) == n_vars


def test_maxcut_250_nodes_builds_and_validates():
    """The reported refusal: 250 nodes / ~19 000 edges came back
    'nodes: 250 outside 2..64'.  250 binaries is 2.5% of QOPT_MAX_VARS."""
    n = 250
    nodes = [f"n{i}" for i in range(n)]
    edges = [{"u": nodes[i], "v": nodes[j], "weight": 1.0 + (i + j) % 7}
             for i in range(n) for j in range(i + 1, n) if (i * 31 + j * 17) % 4 == 0]
    assert len(edges) > 7000, len(edges)
    data = {"nodes": nodes, "edges": edges}
    template = get_template("maxcut")
    ir = validate_ir(template.build_ir(data))
    assert len(ir.variables) == n
    assert template.size_estimate(data) == n
    assert len(ir.objective.quadratic) == len(edges)   # well past the old 20 000 lint cap at scale


def test_portfolio_risk_aversion_defaults_to_half_and_maxcut_weight_to_one():
    portfolio = get_template("portfolio").data_model.model_validate(
        {
            "assets": [{"name": "A", "expected_return": 0.1}, {"name": "B", "expected_return": 0.2}],
            "covariance": [[1, 0], [0, 1]],
            "budget_k": 1,
        }
    )
    assert portfolio.risk_aversion == 0.5
    maxcut = get_template("maxcut").data_model.model_validate(
        {"nodes": ["A", "B"], "edges": [{"u": "A", "v": "B"}]}
    )
    assert maxcut.edges[0].weight == 1.0
    ir = get_template("maxcut").build_ir(maxcut)
    assert [(t.var, t.coef) for t in ir.objective.linear] == [("x_0", 1.0), ("x_1", 1.0)]


# ---------------------------------------------------------------------------
# H-15 (external audit): the feasibility clause must track the audited outcome
#
# Before the fix ``quality_sentences`` emitted "it passed the feasibility
# audit" for every heuristic answer, so an infeasible result read "... not a
# feasible solution" (server notice, prepended by app/llm/explainer.py) and
# "it passed the feasibility audit" (template prose) in one paragraph.
# ---------------------------------------------------------------------------

FALSE_AUDIT_CLAIMS = (
    "passed the feasibility audit",
    "certified optimal",
    "no better solution exists",
)

# (template id, assignments that break that template's own IR constraints,
#  the domain flag that must expose it)
INFEASIBLE_CASES = [
    ("knapsack", {"x_0": 0, "x_1": 0, "x_2": 1, "x_3": 1}, "within_capacity"),
    ("portfolio", {"x_0": 1, "x_1": 0, "x_2": 0}, "meets_budget"),
    ("tsp", {"x_2_0": 1, "x_2_1": 1}, "valid_permutation"),
    ("scheduling", {"x_0_0": 1, "x_1_0": 1, "x_1_1": 1}, "valid_assignment"),
]


@pytest.mark.parametrize(
    "template_id, assignments, flag",
    INFEASIBLE_CASES,
    ids=[c[0] for c in INFEASIBLE_CASES],
)
@pytest.mark.parametrize("quality", [QUALITY_HEURISTIC, QUALITY_OPTIMAL], ids=["heuristic", "optimal"])
def test_h15_infeasible_answer_never_claims_an_audit_pass(
    template_id, assignments, flag, quality
):
    template = get_template(template_id)
    data = TOY[template_id]
    ir = template.build_ir(data)
    assert violated_constraints(ir, assignments), "the fixture must really be infeasible"
    domain = template.decode(assignments, data)
    assert domain[flag] is False
    kpis = template.kpis(domain, data)

    text = template.render_explanation(domain, kpis, quality)

    for claim in FALSE_AUDIT_CLAIMS:
        assert claim not in text, f"false claim {claim!r} in infeasible prose:\n{text}"
    assert "NOT feasible" in text
    assert "does not satisfy every constraint" in text
    # the certified-optimum figure must not be narrated for a broken answer
    assert "certified optimal objective value" not in text
    # ... and the numeral policy still holds
    assert_only_payload_numbers(text, kpis, quality)


@pytest.mark.parametrize(
    "template_id, assignments, flag",
    INFEASIBLE_CASES,
    ids=[c[0] for c in INFEASIBLE_CASES],
)
def test_h15_prose_does_not_contradict_the_server_infeasibility_notice(
    template_id, assignments, flag
):
    """app/llm/explainer.py prepends a deterministic notice saying the answer
    violates constraints and is not a feasible solution; the template prose is
    concatenated after it and must agree."""
    template = get_template(template_id)
    data = TOY[template_id]
    domain = template.decode(assignments, data)
    kpis = template.kpis(domain, data)
    notice = (
        "Note: this answer violates 1 constraint(s) - see violations[]. It is the "
        "least-violating candidate found, returned so you have a starting point, "
        "not a feasible solution."
    )
    paragraph = notice + "\n\n" + template.render_explanation(domain, kpis, QUALITY_HEURISTIC)
    assert "not a feasible solution" in paragraph
    assert "passed the feasibility audit" not in paragraph


@pytest.mark.parametrize("template_id", EXPECTED_IDS)
def test_h15_feasible_answer_still_reads_correctly(template_id):
    """The other half: a genuinely feasible answer keeps the audit-pass wording
    and, when certified, the optimality claim."""
    template = get_template(template_id)
    data = TOY[template_id]
    assignments, _ = template.baseline(data, BUDGET_S, SEED)
    ir = template.build_ir(data)
    assert violated_constraints(ir, assignments) == []
    domain = template.decode(assignments, data)
    kpis = template.kpis(domain, data)

    heuristic = template.render_explanation(domain, kpis, QUALITY_HEURISTIC)
    assert "it passed the feasibility audit, but optimality is not certified" in heuristic
    assert "NOT feasible" not in heuristic

    optimal = template.render_explanation(domain, kpis, QUALITY_OPTIMAL)
    assert "passed the feasibility audit and is certified optimal" in optimal
    assert "The certified optimal objective value is 80." in optimal
    assert_only_payload_numbers(optimal, kpis, QUALITY_OPTIMAL)


def test_h15_quality_feasibility_flags_alone_can_veto_the_audit_claim():
    """maxcut has no IR constraints, so its decode carries no feasibility flag;
    when the payload says neither the solver nor the baseline was feasible, the
    renderer must still refuse to claim a pass."""
    template = get_template("maxcut")
    data = MAXCUT_TOY
    assignments, _ = template.baseline(data, BUDGET_S, SEED)
    domain = template.decode(assignments, data)
    kpis = template.kpis(domain, data)
    assert not any(k in domain for k in ("within_capacity", "meets_budget", "valid_assignment"))

    good = dict(QUALITY_HEURISTIC, solver_feasible=True, baseline_feasible=False)
    assert "passed the feasibility audit" in template.render_explanation(domain, kpis, good)

    vetoed = dict(QUALITY_HEURISTIC, solver_feasible=False, baseline_feasible=False)
    text = template.render_explanation(domain, kpis, vetoed)
    assert "passed the feasibility audit" not in text
    assert "NOT feasible" in text
    assert_only_payload_numbers(text, kpis, vetoed)


def test_h15_feasibility_verdict_is_tri_state():
    from app.templates._common import feasibility_verdict

    assert feasibility_verdict({"within_capacity": True}, {}) is True
    assert feasibility_verdict({"within_capacity": False}, {}) is False
    # any negative evidence outweighs positive evidence
    assert feasibility_verdict({"within_capacity": True, "meets_budget": False}, {}) is False
    # unknown when the payload carries no evidence at all
    assert feasibility_verdict({}, {}) is None
    assert feasibility_verdict({"cut_weight": 4.0}, None) is None
    # unconstrained templates default to feasible ...
    assert feasibility_verdict({}, {}, unconstrained=True) is True
    # ... unless the quality payload proves nothing feasible was found
    both_false = {"solver_feasible": False, "baseline_feasible": False}
    assert feasibility_verdict({}, both_false, unconstrained=True) is False
    assert feasibility_verdict({"within_capacity": True}, both_false) is False
    # a single feasible source is not conclusive either way on its own
    assert feasibility_verdict({}, {"solver_feasible": False, "baseline_feasible": True}) is None


def test_h15_unknown_feasibility_is_narrated_without_a_claim():
    from app.templates._common import quality_sentences

    text = " ".join(quality_sentences(QUALITY_HEURISTIC, feasible=None))
    assert "optimality is not certified" in text
    assert "passed the feasibility audit" not in text
    assert "NOT feasible" not in text
    assert "See the feasibility audit in the result payload" in text
