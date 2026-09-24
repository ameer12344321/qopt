"""Lowering an assisted check: the rules become ordinary IR constraints over
the template's own variables, the compiler proves their penalty weights, and
the exact classical reference respects them."""

from __future__ import annotations

import pytest

from app.compiler import compile_ir
from app.config import Settings
from app.errors import FormulationInvalidError
from app.llm.assist import parse_assist
from app.llm.assist_checks import check_assist
from app.llm.assist_lowering import (
    assist_scope_warnings,
    build_assist_bundle,
    build_assist_review,
    lower_assist_bundle,
    resolve_assist,
)
from app.llm.assist_prompts import example_context
from app.postprocess.reference import run_reference

from tests.assist_fakes import context, example_answer, ready_answer, ready_context
from tests.test_assist_brief import GENERIC

SETTINGS = Settings(_env_file=None)


def lowered(ctx, answer):
    check = parse_assist(answer)
    assert check_assist(check, ctx) == []
    entries, notes, issues = resolve_assist(ctx, check)
    assert issues == []
    formulation, ir = lower_assist_bundle(build_assist_bundle(ctx, entries), prompt_version="ASSIST_V1")
    return check, entries, ir


def test_the_rules_become_labelled_constraints_over_the_templates_variables():
    ctx = example_context()
    _check, entries, ir = lowered(ctx, example_answer())
    by_label = {c.label: c for c in ir.constraints}
    assert list(by_label) == ["capacity", "C1_exclude", "C2_at_most_k"]
    durian = f"x_{ctx.names.index('Frozen durian')}"
    assert by_label["C1_exclude"].type == "linear_eq" and by_label["C1_exclude"].rhs == 0.0
    assert [t.var for t in by_label["C1_exclude"].terms] == [durian]
    assert by_label["C2_at_most_k"].type == "linear_le" and by_label["C2_at_most_k"].rhs == 3.0
    assert len(by_label["C2_at_most_k"].terms) == len(ctx.names)  # an empty mention list is every row
    assert ir.provenance.source == "llm" and ir.provenance.prompt_version == "ASSIST_V1"
    assert all(c.penalty_hint is None for c in ir.constraints)  # the model never sets a weight


def test_the_compiler_certifies_the_added_rules_and_the_reference_respects_them():
    ctx = example_context()
    _check, _entries, ir = lowered(ctx, example_answer())
    compiled = compile_ir(ir, settings=SETTINGS, max_vars=SETTINGS.max_vars)
    report = {p["constraint"]: p for p in compiled.to_summary_dict()["penalty_report"]}
    for label in ("C1_exclude", "C2_at_most_k"):
        assert report[label]["separation_certified"] is True, report[label]
    ref = run_reference(ir, settings=SETTINGS, budget_s=5.0)
    assert ref.proven
    chosen = [n for i, n in enumerate(ctx.names) if ref.assignments.get(f"x_{i}") == 1]
    assert "Frozen durian" not in chosen and len(chosen) <= 3
    weight = {n: w for n, w in zip(ctx.names, ctx.attribute_values["weight"])}
    assert sum(weight[n] for n in chosen) <= 100


def test_no_rule_means_the_templates_own_model():
    ctx = context("knapsack", "Choose items to load to maximise the total value.")
    answer = {
        "requirements": [{"id": "R1", "quote": "Choose items to load to maximise the total value",
                          "kind": "objective", "status": "in_model", "model_refs": ["objective"], "reason": None}],
        "side_constraints": [],
        "data_findings": [{"id": "D1", "issue": "not_in_text", "data": {"field": "capacity", "entity": None},
                           "requirement_id": None, "note": "The data limits the total weight."}],
        "questions": [], "restatement": "Choose items to maximise their value within the data's capacity 100.0.",
    }
    _check, entries, ir = lowered(ctx, answer)
    assert entries == [] and [c.label for c in ir.constraints] == ["capacity"]
    assert ir.provenance.source == "template" and ir.provenance.prompt_version is None


def test_portfolio_rules_and_the_budget_they_cannot_beat():
    text = "Maximise the risk-adjusted return. Hold the Penang Tech Growth Fund."
    ctx = context("portfolio", text)
    answer = {
        "requirements": [
            {"id": "R1", "quote": "Maximise the risk-adjusted return", "kind": "objective", "status": "in_model",
             "model_refs": ["objective"], "reason": None},
            {"id": "R2", "quote": "Hold the Penang Tech Growth Fund", "kind": "hard", "status": "added",
             "model_refs": ["C1"], "reason": None},
        ],
        "side_constraints": [{"id": "C1", "pattern": "include", "requirement_id": "R2",
                              "mentions": [{"quote": "Penang Tech Growth Fund", "entity": "Penang Tech Growth Fund"}],
                              "k": None, "coef_column": None, "rhs": None}],
        "data_findings": [
            {"id": "D1", "issue": "not_in_text", "data": {"field": "budget_k", "entity": None},
             "requirement_id": None, "note": "The data holds exactly 2 assets."},
            {"id": "D2", "issue": "not_in_text", "data": {"field": "risk_aversion", "entity": None},
             "requirement_id": None, "note": "The data weighs risk at 0.5."},
        ],
        "questions": [],
        "restatement": "Hold 2 assets to maximise return against risk; Penang Tech Growth Fund is always held.",
    }
    _check, entries, ir = lowered(ctx, answer)
    assert [c.label for c in ir.constraints] == ["pick_k", "C1_include"]
    # three required assets against budget_k = 2: refused before solving
    answer["requirements"][1]["quote"] = "Hold the Penang Tech Growth Fund"
    answer["side_constraints"][0]["mentions"] = [
        {"quote": "Penang Tech Growth Fund", "entity": "Penang Tech Growth Fund"},
    ]
    ctx3 = context("portfolio", text + " Hold Malayan Banking Fund and Klang Valley REIT.")
    answer3 = dict(answer, requirements=answer["requirements"] + [
        {"id": "R3", "quote": "Hold Malayan Banking Fund and Klang Valley REIT", "kind": "hard", "status": "added",
         "model_refs": ["C2"], "reason": None}])
    answer3["side_constraints"] = answer["side_constraints"] + [
        {"id": "C2", "pattern": "include", "requirement_id": "R3", "k": None, "coef_column": None, "rhs": None,
         "mentions": [{"quote": "Malayan Banking Fund", "entity": "Malayan Banking Fund"},
                      {"quote": "Klang Valley REIT", "entity": "Klang Valley REIT"}]}]
    answer3["restatement"] = ("Hold 2 assets; Penang Tech Growth Fund, Malayan Banking Fund and Klang Valley REIT "
                              "are always held.")
    found = check_assist(parse_assist(answer3), ctx3)
    assert any(i["code"] == "INFEASIBLE_WITH_DATA" for i in found)


def test_a_custom_models_rules_use_its_own_variables_and_never_reuse_a_label():
    data = dict(GENERIC, constraints=GENERIC["constraints"] + [
        {"label": "C1_not_together", "type": "linear_le", "terms": [{"var": "gamma", "coef": 1}], "rhs": 1}])
    text = "Maximise the value. Never fund alpha and beta together."
    ctx = context("generic", text, data)
    answer = {
        "requirements": [
            {"id": "R1", "quote": "Maximise the value", "kind": "objective", "status": "in_model",
             "model_refs": ["objective"], "reason": None},
            {"id": "R2", "quote": "Never fund alpha and beta together", "kind": "hard", "status": "added",
             "model_refs": ["C1"], "reason": None},
        ],
        "side_constraints": [{"id": "C1", "pattern": "not_together", "requirement_id": "R2", "k": None,
                              "coef_column": None, "rhs": None,
                              "mentions": [{"quote": "alpha", "entity": "alpha"}, {"quote": "beta", "entity": "beta"}]}],
        "data_findings": [
            {"id": "D1", "issue": "not_in_text", "data": {"field": "constraints", "entity": None},
             "requirement_id": None, "note": "Your model has constraints the text does not mention."}],
        "questions": [],
        "restatement": "Maximise the value; alpha and beta are never funded together.",
    }
    check, entries, ir = lowered(ctx, answer)
    added = [c for c in ir.constraints if c.label.startswith("C1_not_together")]
    assert [c.label for c in added] == ["C1_not_together", "C1_not_together_added"]
    rule = added[1]
    assert sorted(t.var for t in rule.terms) == ["alpha", "beta"] and rule.rhs == 1.0
    review = build_assist_review(ctx, check, prompt_version="ASSIST_V1", status="mismatch", entries=entries)
    assert review["added"][0]["ir_label"] == "C1_not_together_added"  # the review shows the label the IR carries
    assert review["entity_mappings"][0]["variable"] == "alpha"


def test_the_review_shows_the_datas_value_and_the_warnings_say_what_the_model_uses():
    ctx = example_context()
    check, entries, _ir = lowered(ctx, example_answer())
    review = build_assist_review(ctx, check, prompt_version="ASSIST_V1", status="mismatch", entries=entries)
    assert review["data_vs_text"][0]["value"] == 100.0  # resolved by the server, never typed by the model
    assert review["text_vs_data"][0]["data"] == [{"field": "capacity", "entity": None, "value": 100.0}]
    assert [a["id"] for a in review["added"]] == ["C1", "C2"] and review["added"][0]["rows"] == ["Frozen durian"]
    assert review["background"][0]["quote"] == "Delivery is on Monday." and review["not_added"] == []
    assert review["mismatch_count"] == 1 and "acknowledged" not in review  # R2 with D1 and Q1 is one topic
    warnings = assist_scope_warnings(check, ctx)
    assert any("the model uses the data" in w for w in warnings)
    assert not any("Delivery" in w for w in warnings)  # background stays in the review
    # the data's side in the server's words, whole numbers as written (audit AF-4)
    line = next(w for w in warnings if w.startswith("the text and the data disagree"))
    assert "the data holds capacity = 100;" in line and "100.0" not in line, line


def test_the_review_says_in_the_servers_words_what_is_optimised_and_what_carries_each_rule():
    """AF-7 and AF-1: the customer compares their own sentences with the
    server's account of the model, not with the model's labels alone."""
    ctx = ready_context()
    check, entries, _ir = lowered(ctx, ready_answer())
    review = build_assist_review(ctx, check, prompt_version="ASSIST_V1", status="ready", entries=entries)
    assert review["optimises"] == {"direction": "maximize", "what": "the total value of the items taken"}
    objective, capacity = review["in_model"]
    assert objective["carried_by"] == [{"ref": "objective", "what": "the objective: the total value of the items taken"}]
    assert capacity["carried_by"] == [{"ref": "base.capacity", "value": 100,
                                       "what": "the limit the total weight of the chosen items must stay within"}]
    for kind, direction in (("tsp", "minimize"), ("portfolio", "maximize"), ("scheduling", "minimize"),
                            ("maxcut", "maximize")):
        objective_only = {**ready_answer(), "side_constraints": [], "requirements": [
            {"id": "R1", "quote": "x", "kind": "objective", "status": "in_model", "model_refs": ["objective"],
             "reason": None}]}
        other = build_assist_review(context(kind, "x"), parse_assist(objective_only), prompt_version="ASSIST_V1",
                                    status="ready")
        assert other["optimises"]["direction"] == direction and other["optimises"]["what"], kind


def test_a_slot_rule_in_the_model_shows_the_named_tasks_slots():
    text = "Minimise the conflicts. Safety briefing must run in slot 0."
    ctx = context("scheduling", text)
    answer = {
        "requirements": [
            {"id": "R1", "quote": "Minimise the conflicts", "kind": "objective", "status": "in_model",
             "model_refs": ["objective", "base.conflicts"], "reason": None},
            {"id": "R2", "quote": "Safety briefing must run in slot 0", "kind": "hard", "status": "in_model",
             "model_refs": ["base.allowed_slots"], "reason": None}],
        "side_constraints": [], "questions": [],
        "data_findings": [{"id": "D1", "issue": "not_in_text", "data": {"field": "n_slots", "entity": None},
                           "requirement_id": None, "note": "The text gives no slot count."}],
        "restatement": "Minimise the conflicts; the Safety briefing runs in slot 0.",
    }
    check, entries, _ir = lowered(ctx, answer)
    review = build_assist_review(ctx, check, prompt_version="ASSIST_V1", status="mismatch", entries=entries)
    assert review["in_model"][1]["carried_by"][0]["value"] == {"Safety briefing": [0]}
    assert review["data_vs_text"][0]["fact"] == "n_slots, the number of slots"


def test_a_finding_line_carries_the_servers_value_or_the_fact_it_reports():
    """AF-4: a row's figure is the data's, whatever the model's note says;
    a field-wide fact (the closed route) is named in the server's words."""
    ctx = ready_context()
    answer = ready_answer()
    answer["data_findings"] = [{"id": "D1", "issue": "not_in_text", "data": {"field": "weight", "entity": "Textiles"},
                                "requirement_id": None, "note": "The Textiles weigh 25."}]
    check = parse_assist(answer)
    # a note about a row: the review shows the data's 40, and it is no mismatch, so no warning line
    review = build_assist_review(ctx, check, prompt_version="ASSIST_V1", status="ready")
    assert review["data_vs_text"][0]["value"] == 40.0 and review["data_vs_text"][0]["mismatch"] is False
    assert not [w for w in assist_scope_warnings(check, ctx) if "Textiles" in w]
    tsp = context("tsp", "Find the shortest route.")
    route = {"requirements": [{"id": "R1", "quote": "Find the shortest route", "kind": "objective",
                               "status": "in_model", "model_refs": ["objective"], "reason": None}],
             "side_constraints": [], "questions": [], "restatement": "The shortest route through every city.",
             "data_findings": [{"id": "D1", "issue": "not_in_text", "data": {"field": "cities", "entity": None},
                                "requirement_id": None, "note": "It comes back to where it starts."}]}
    line = assist_scope_warnings(parse_assist(route), tsp)[0]
    assert line.startswith("the data sets cities (a closed route, one that comes back to the city it starts "
                           "from), which the text does not state"), line


def test_a_bundle_from_another_version_is_refused():
    ctx = ready_context()
    check = parse_assist(ready_answer())
    entries, _notes, _issues = resolve_assist(ctx, check)
    bundle = build_assist_bundle(ctx, entries)
    bundle["assist_bundle"] = 99
    with pytest.raises(FormulationInvalidError) as exc:
        lower_assist_bundle(bundle, prompt_version="ASSIST_V1")
    assert exc.value.errors[0]["code"] == "ASSIST_BUNDLE"
