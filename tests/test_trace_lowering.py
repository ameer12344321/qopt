"""Lowering a traced formulation into the IR (app/llm/trace_lowering.py).

Every side-constraint pattern, over every kind of scope (named rows, a group
column, every row), on both kinds that carry them from a table (knapsack and
the generic row model), is checked by brute force: the set of assignments
the feasibility audit accepts must be exactly the set the pattern's plain
meaning allows.
"""

from __future__ import annotations

import itertools
from typing import Any, Callable

import pytest

from app.config import Settings
from app.errors import DatasetInvalidError, FormulationInvalidError, ProblemTooLargeForTierError
from app.llm.prompts import PROMPT_VERSION
from app.llm.trace import parse_trace
from app.llm.trace_lowering import build_review, lower_bundle, resolve_trace
from app.postprocess.feasibility import audit
from app.services import intake

ROWS = [
    {"name": "A", "cat": "red", "w": "1", "v": "5", "c": "3"},
    {"name": "B", "cat": "red", "w": "1", "v": "4", "c": "2"},
    {"name": "C", "cat": "blue", "w": "1", "v": "3", "c": "4"},
    {"name": "D", "cat": "blue", "w": "1", "v": "2", "c": "1"},
    {"name": "E", "cat": "red", "w": "1", "v": "1", "c": "5"},
]
N = len(ROWS)
RED = {0, 1, 4}
BLUE = {2, 3}
COST = {0: 3, 1: 2, 2: 4, 3: 1, 4: 5}
NULLS = {"group": None, "k": None, "coef_column": None, "rhs": None, "value": None}


def mention(*names: str) -> list[dict[str, str]]:
    return [{"quote": n, "entity": n} for n in names]


def group(value: str) -> dict[str, str]:
    return {"column": "cat", "value": value, "quote": value}


def count(k: int) -> dict[str, Any]:
    return {"value": k, "quote": str(k)}


def make_trace(side: list[dict], *, kind: str = "knapsack", sense: str = "maximize") -> Any:
    bindings = (
        {"name": {"column": "name"}, "weight": {"column": "w"}, "value": {"column": "v"},
         "capacity": {"value": 5, "quote": "5"}}
        if kind == "knapsack" else {"name": {"column": "name"}, "objective": {"column": "v"}}
    )
    side = [{**NULLS, "id": f"C{i + 1}", "requirement_id": "R1", **sc} for i, sc in enumerate(side)]
    return parse_trace({
        "language": "en",
        "direction": {"sense": sense, "quote": "x"},
        "base": {"kind": kind, "bindings": bindings},
        "side_constraints": side,
        "requirements": [{"id": "R1", "quote": "x", "kind": "hard", "status": "modelled",
                          "model_refs": [sc["id"] for sc in side] or ["objective"], "reason": None}],
        "assumptions": [],
        "open_questions": [],
        "restatement": "x",
    })


def lowered(trace: Any, rows: list[dict] = ROWS, settings: Settings | None = None):
    settings = settings or Settings(_env_file=None)
    resolved = resolve_trace(trace, rows=lambda: iter(rows), columns=list(rows[0]), settings=settings)
    formulation, ir = lower_bundle(resolved.bundle, trace, prompt_version=PROMPT_VERSION)
    return resolved, formulation, ir


def feasible_sets(ir: Any, n: int = N) -> set[frozenset]:
    out = set()
    for bits in itertools.product((0, 1), repeat=n):
        assignment = {f"x_{i}": b for i, b in enumerate(bits)}
        if audit(ir, assignment, snap_max_denom=10**6)["feasible"]:
            out.add(frozenset(i for i, b in enumerate(bits) if b))
    return out


def allowed(pred: Callable[[set], bool]) -> set[frozenset]:
    return {
        frozenset(s)
        for r in range(N + 1)
        for s in itertools.combinations(range(N), r)
        if pred(set(s))
    }


CASES = [
    ("not_together, named", {"pattern": "not_together", "mentions": mention("A", "B")},
     lambda s: len(s & {0, 1}) <= 1),
    ("not_together, group", {"pattern": "not_together", "group": group("red")},
     lambda s: len(s & RED) <= 1),
    ("include, named", {"pattern": "include", "mentions": mention("A")}, lambda s: 0 in s),
    ("include, group", {"pattern": "include", "group": group("blue")}, lambda s: BLUE <= s),
    ("exclude, named", {"pattern": "exclude", "mentions": mention("C", "D")}, lambda s: not (s & {2, 3})),
    ("requires", {"pattern": "requires", "mentions": mention("A", "B")}, lambda s: 0 not in s or 1 in s),
    ("at_least_k, group", {"pattern": "at_least_k", "group": group("red"), "k": count(2)},
     lambda s: len(s & RED) >= 2),
    ("at_most_k, named", {"pattern": "at_most_k", "mentions": mention("A", "C"), "k": count(1)},
     lambda s: len(s & {0, 2}) <= 1),
    ("at_most_k, every row", {"pattern": "at_most_k", "k": count(2)}, lambda s: len(s) <= 2),
    ("at_most_k, named + group", {"pattern": "at_most_k", "mentions": mention("C"), "group": group("red"),
                                  "k": count(1)}, lambda s: len(s & (RED | {2})) <= 1),
    ("exactly_k, group", {"pattern": "exactly_k", "group": group("red"), "k": count(2)},
     lambda s: len(s & RED) == 2),
    ("at_least_one, named", {"pattern": "at_least_one", "mentions": mention("D", "E")},
     lambda s: bool(s & {3, 4})),
    ("at_least_one, every row", {"pattern": "at_least_one"}, lambda s: bool(s)),
    ("linear_le, group", {"pattern": "linear_le", "group": group("red"), "coef_column": "c",
                          "rhs": {"value": 5, "quote": "5"}}, lambda s: sum(COST[i] for i in s & RED) <= 5),
    ("linear_ge, every row", {"pattern": "linear_ge", "coef_column": "c", "rhs": {"value": 4, "quote": "4"}},
     lambda s: sum(COST[i] for i in s) >= 4),
]


@pytest.mark.parametrize("kind", ["knapsack", "generic"])
@pytest.mark.parametrize("name, side, pred", CASES, ids=[c[0] for c in CASES])
def test_every_pattern_means_what_it_says(kind, name, side, pred):
    _resolved, _formulation, ir = lowered(make_trace([side], kind=kind))
    assert feasible_sets(ir) == allowed(pred), name
    labels = [c.label for c in ir.constraints]
    assert f"C1_{side['pattern']}" in labels
    assert len(labels) == len(set(labels))


@pytest.mark.parametrize("kind, sense", [("knapsack", "maximize"), ("generic", "minimize")])
def test_pair_bonus_improves_the_objective_in_its_own_direction(kind, sense):
    side = [{"pattern": "pair_bonus", "mentions": mention("A", "B"), "value": {"value": 3, "quote": "3"}}]
    _resolved, _formulation, ir = lowered(make_trace(side, kind=kind, sense=sense))
    (term,) = [q for q in ir.objective.quadratic if {q.var_a, q.var_b} == {"x_0", "x_1"}]
    # the IR is normalised to minimize: an improvement is always a negative coefficient
    assert term.coef == -3.0
    assert ir.original_sense == sense


def test_the_template_keeps_its_own_model_and_the_rules_are_appended():
    side = [{"pattern": "not_together", "mentions": mention("A", "B")},
            {"pattern": "exactly_k", "group": group("red"), "k": count(2)}]
    resolved, formulation, ir = lowered(make_trace(side))
    assert formulation.kind == "knapsack" and len(formulation.data.items) == N
    assert [c.label for c in ir.constraints] == ["capacity", "C1_not_together", "C2_exactly_k"]
    exactly = ir.constraints[2]
    assert exactly.type == "exactly_k" and exactly.group == ["x_0", "x_1", "x_4"] and exactly.k == 2
    assert ir.provenance.source == "llm" and ir.provenance.prompt_version == PROMPT_VERSION
    assert resolved.bundle["side_constraints"][0]["rows"] == [0, 1]
    assert resolved.row_of == {"A": 0, "B": 1}


def test_a_binding_rule_changes_the_optimum():
    rows = [{"name": "A", "w": "10", "v": "100"}, {"name": "B", "w": "10", "v": "100"},
            {"name": "C", "w": "10", "v": "50"}]
    trace = parse_trace({
        "language": "en", "direction": {"sense": "maximize", "quote": "x"},
        "base": {"kind": "knapsack", "bindings": {
            "name": {"column": "name"}, "weight": {"column": "w"}, "value": {"column": "v"},
            "capacity": {"value": 20, "quote": "20"}}},
        "side_constraints": [{**NULLS, "id": "C1", "pattern": "not_together", "requirement_id": "R1",
                              "mentions": mention("A", "B")}],
        "requirements": [{"id": "R1", "quote": "x", "kind": "hard", "status": "modelled",
                          "model_refs": ["C1"], "reason": None}],
        "assumptions": [], "open_questions": [], "restatement": "x",
    })
    _resolved, _formulation, ir = lowered(trace, rows)

    def value(sel: frozenset) -> int:
        return sum(int(rows[i]["v"]) for i in sel)

    best = max(feasible_sets(ir, 3), key=value)
    assert value(best) == 150 and not {0, 1} <= best  # without the rule it would be A + B = 200


def test_a_generic_model_names_its_rows():
    _resolved, formulation, ir = lowered(make_trace([{"pattern": "include", "mentions": mention("C")}],
                                                    kind="generic", sense="maximize"))
    assert ir.problem_type == "generic" and formulation.kind == "generic"
    assert ir.decode_spec.shape == "selection"
    assert ir.decode_spec.labels["names_by_var"]["x_2"] == "C"
    assert [v.meaning for v in ir.variables][:2] == ["choose row 'A'", "choose row 'B'"]


def test_arithmetic_that_can_never_hold_is_refused_before_anything_is_solved():
    impossible = [
        [{"pattern": "at_least_k", "group": group("blue"), "k": count(3)}],
        [{"pattern": "linear_le", "mentions": mention("A"), "coef_column": "c",
          "rhs": {"value": -1, "quote": "-1"}}],
        [{"pattern": "include", "mentions": mention("A")}, {"pattern": "exclude", "mentions": mention("A")}],
        [{"pattern": "not_together", "mentions": mention("A", "B")},
         {"pattern": "include", "mentions": mention("A", "B")}],
    ]
    for side in impossible:
        with pytest.raises(FormulationInvalidError) as info:
            lowered(make_trace(side))
        assert {e["code"] for e in info.value.errors} == {"CONSTRAINT_UNSATISFIABLE"}, side


def test_a_rule_that_always_holds_is_kept_and_noted():
    resolved, _f, ir = lowered(make_trace([{"pattern": "at_most_k", "mentions": mention("A", "B"),
                                            "k": count(3)}]))
    assert resolved.bundle["side_constraints"][0]["always_satisfied"] is True
    assert any("always holds" in n for n in resolved.notes)
    assert "C1_at_most_k" in [c.label for c in ir.constraints]


def test_names_and_cells_are_re_verified_against_the_table():
    with pytest.raises(FormulationInvalidError) as info:
        lowered(make_trace([{"pattern": "include", "mentions": mention("Z")}]))
    assert info.value.errors[0]["code"] == "ENTITY_UNKNOWN"
    rows = [dict(r) for r in ROWS]
    rows[1]["c"] = ""
    with pytest.raises(DatasetInvalidError) as info2:
        lowered(make_trace([{"pattern": "linear_le", "group": group("red"), "coef_column": "c",
                             "rhs": {"value": 5, "quote": "5"}}]), rows)
    assert info2.value.details["row"] == 3  # a missing number is never read as zero


def test_size_limits_are_refused_never_sampled():
    rows = [{"name": f"r{i}", "v": "1"} for i in range(300)]
    with pytest.raises(ProblemTooLargeForTierError) as info:
        lowered(make_trace([], kind="generic"), rows)
    assert info.value.details["cap_kind"] == "generic_rows"

    resolved, _f, _ir = lowered(make_trace([]))
    with pytest.raises(ProblemTooLargeForTierError):
        intake.validate_data_object("knapsack", resolved.bundle["data"], Settings(_env_file=None, max_vars=3))


def test_a_portfolio_carries_its_own_pick_k_and_the_rules():
    rows = [{"fund": "A", "ret": "0.08"}, {"fund": "B", "ret": "0.05"}, {"fund": "C", "ret": "0.06"}]
    cov = (["", "A", "B", "C"], [{"": n, "A": "0.1", "B": "0", "C": "0"} for n in "ABC"])
    trace = parse_trace({
        "language": "en", "direction": {"sense": "maximize", "quote": "x"},
        "base": {"kind": "portfolio", "bindings": {
            "name": {"column": "fund"}, "expected_return": {"column": "ret"},
            "budget_k": {"value": 2, "quote": "2"}, "risk_aversion": {"value": 0.5, "quote": "0.5"}}},
        "side_constraints": [{**NULLS, "id": "C1", "pattern": "include", "requirement_id": "R1",
                              "mentions": mention("A")}],
        "requirements": [{"id": "R1", "quote": "x", "kind": "hard", "status": "modelled",
                          "model_refs": ["C1"], "reason": None}],
        "assumptions": [], "open_questions": [], "restatement": "x",
    })
    settings = Settings(_env_file=None)
    resolved = resolve_trace(trace, rows=lambda: iter(rows), columns=["fund", "ret"], settings=settings,
                             secondary=cov)
    _f, ir = lower_bundle(resolved.bundle, trace, prompt_version=PROMPT_VERSION)
    assert [c.label for c in ir.constraints] == ["pick_k", "C1_include"]
    assert feasible_sets(ir, 3) == {frozenset({0, 1}), frozenset({0, 2})}


def test_the_review_shows_every_mapping_rule_and_gap():
    trace = parse_trace({
        "language": "en", "direction": {"sense": "maximize", "quote": "x"},
        "base": {"kind": "knapsack", "bindings": {
            "name": {"column": "name"}, "weight": {"column": "w"}, "value": {"column": "v"},
            "capacity": {"value": 5, "quote": "5"}}},
        "side_constraints": [{**NULLS, "id": "C1", "pattern": "not_together", "requirement_id": "R1",
                              "mentions": [{"quote": "the first one", "entity": "A"},
                                           {"quote": "B", "entity": "B"}]}],
        "requirements": [
            {"id": "R1", "quote": "x", "kind": "hard", "status": "modelled", "model_refs": ["C1"], "reason": None},
            {"id": "R2", "quote": "y", "kind": "soft", "status": "not_modelled", "model_refs": [],
             "reason": "a preference with no weight"}],
        "assumptions": [], "open_questions": [], "restatement": "x",
    })
    resolved, _f, _ir = lowered(trace)
    review = build_review(trace, prompt_version=PROMPT_VERSION, status="ready", resolved=resolved,
                          dataset={"dataset_id": "ds1"})
    assert review["base"] == {"kind": "knapsack",
                              "columns": {"name": "name", "weight": "w", "value": "v"},
                              "figures": {"capacity": {"value": 5.0, "quote": "5"}}}
    first = review["entity_mappings"][0]
    assert first == {"constraint_id": "C1", "quote": "the first one", "entity": "A", "column": "name",
                     "row": 2, "variable": "x_0", "translated": True}
    assert review["entity_mappings"][1]["translated"] is False
    (rule,) = review["constraints"]
    assert rule["rows"] == ["A", "B"] and rule["n_rows"] == 2 and rule["ir_label"] == "C1_not_together"
    assert review["not_modelled"] == [{"requirement_id": "R2", "kind": "soft", "status": "not_modelled",
                                       "quote": "y", "reason": "a preference with no weight"}]
    assert review["mapping_assumptions"] == ["each row is one indivisible item"]
    assert review["dataset"] == {"dataset_id": "ds1"}
