"""The server-side checks on an assisted check (ASSIST_V1): strict on the
labels that make the model look complete ("in the model", "added"), and the
data -> text direction cannot be skipped."""

from __future__ import annotations

from typing import Any

from app.llm.assist import assist_status, parse_assist
from app.llm.assist_checks import check_assist
from app.llm.assist_prompts import example_context

from tests.assist_fakes import (
    context,
    example_answer,
    ready_answer,
    ready_context,
)
from tests.test_assist_brief import GENERIC


def issues(answer: dict[str, Any], ctx=None) -> list[dict[str, str]]:
    return check_assist(parse_assist(answer), ctx if ctx is not None else example_context())


def codes(answer: dict[str, Any], ctx=None) -> set[str]:
    return {i["code"] for i in issues(answer, ctx)}


def test_the_example_and_a_clean_reading_pass():
    assert issues(example_answer()) == []
    assert issues(ready_answer(), ready_context()) == []


# -- "already in the model" must be true ---------------------------------------


def test_a_hard_rule_in_the_model_must_cite_what_enforces_it():
    a = ready_answer()
    a["requirements"][1]["model_refs"] = ["base.items"]  # items are data, they enforce nothing
    found = issues(a, ready_context())
    assert any(i["code"] == "HARD_IN_MODEL_NOT_ENFORCED" and "base.capacity" in i["message"] for i in found)
    a["requirements"][1]["model_refs"] = ["objective"]
    assert "HARD_IN_MODEL_NOT_ENFORCED" in codes(a, ready_context())


def test_a_penalised_field_never_enforces_a_hard_rule():
    text = "Minimise the conflicts. Warehouse stocktake and Safety briefing must never share a slot."
    ctx = context("scheduling", text)
    answer = {
        "requirements": [
            {"id": "R1", "quote": "Minimise the conflicts", "kind": "objective", "status": "in_model",
             "model_refs": ["objective"], "reason": None},
            {"id": "R2", "quote": "Warehouse stocktake and Safety briefing must never share a slot",
             "kind": "hard", "status": "in_model", "model_refs": ["base.conflicts"], "reason": None},
        ],
        "side_constraints": [], "data_findings": [], "questions": [],
        "restatement": "Put every task in a slot with as few conflicts as possible.",
    }
    assert "HARD_IN_MODEL_NOT_ENFORCED" in codes(answer, ctx)


def test_an_in_model_limit_must_state_the_datas_figure():
    ctx = context("knapsack", "Choose items to load to maximise the total value. The truck can carry 120 kg.")
    a = ready_answer()
    a["requirements"] = [a["requirements"][0], {
        "id": "R2", "quote": "The truck can carry 120 kg", "kind": "hard", "status": "in_model",
        "model_refs": ["base.capacity"], "reason": None}]
    a["side_constraints"] = []
    a["restatement"] = "Choose items to maximise their value within 120 kg."
    found = issues(a, ctx)
    mismatch = [i for i in found if i["code"] == "BASE_FIGURE_MISMATCH"]
    assert mismatch and "120" in mismatch[0]["message"] and "100" in mismatch[0]["message"]


def test_a_reference_must_name_something_in_this_model():
    a = ready_answer()
    a["requirements"][1]["model_refs"] = ["base.volume"]
    assert "REF_INVALID" in codes(a, ready_context())
    a["requirements"][1]["model_refs"] = ["C1"]  # a rule added is "added", not "in_model"
    assert "REF_INVALID" in codes(a, ready_context())


# -- a conflict points at the data, and is real ----------------------------------


def test_a_conflict_needs_its_finding():
    a = example_answer()
    a["data_findings"] = []
    found = codes(a)
    assert "CONFLICT_WITHOUT_FINDING" in found


def test_a_conflict_whose_figures_all_equal_the_data_is_refused():
    ctx = context("knapsack", "Choose items to load to maximise the total value. The truck can carry 100 kg.")
    a = {
        "requirements": [
            {"id": "R1", "quote": "Choose items to load to maximise the total value", "kind": "objective",
             "status": "in_model", "model_refs": ["objective"], "reason": None},
            {"id": "R2", "quote": "The truck can carry 100 kg", "kind": "hard", "status": "conflicts_with_data",
             "model_refs": [], "reason": "the data says so too"},
        ],
        "side_constraints": [],
        "data_findings": [{"id": "D1", "issue": "contradicts_text", "data": {"field": "capacity", "entity": None},
                           "requirement_id": "R2", "note": "same"}],
        "questions": [],
        "restatement": "Choose items to maximise value within 100 kg.",
    }
    assert "FALSE_CONFLICT" in codes(a, ctx)


def test_findings_point_at_real_fields_and_rows():
    a = example_answer()
    a["data_findings"].append({"id": "D2", "issue": "not_in_text", "data": {"field": "volume", "entity": None},
                               "requirement_id": None, "note": "no volume"})
    a["data_findings"].append({"id": "D3", "issue": "not_in_text", "data": {"field": "capacity", "entity": "Textiles"},
                               "requirement_id": None, "note": "a figure takes no row"})
    a["data_findings"].append({"id": "D4", "issue": "not_in_text", "data": {"field": "weight", "entity": "Laptop"},
                               "requirement_id": None, "note": "no such item"})
    a["data_findings"].append({"id": "D5", "issue": "contradicts_text", "data": {"field": "capacity", "entity": None},
                               "requirement_id": "R1", "note": "names the objective"})
    found = codes(a)
    assert {"DATA_FIELD_INVALID", "DATA_ENTITY_UNKNOWN", "FINDING_REQUIREMENT_INVALID"} <= found


# -- the data -> text direction cannot be skipped ------------------------------


def test_every_data_fact_is_accounted_for():
    ctx = context("knapsack", "Choose items to load to maximise the total value.")
    a = {
        "requirements": [{"id": "R1", "quote": "Choose items to load to maximise the total value",
                          "kind": "objective", "status": "in_model", "model_refs": ["objective"], "reason": None}],
        "side_constraints": [], "data_findings": [], "questions": [],
        "restatement": "Choose items to maximise their value.",
    }
    found = issues(a, ctx)
    assert any(i["code"] == "DATA_FACT_UNACCOUNTED" and "capacity" in i["message"] for i in found)
    a["data_findings"] = [{"id": "D1", "issue": "not_in_text", "data": {"field": "capacity", "entity": None},
                           "requirement_id": None, "note": "The data limits the total weight; the text gives no limit."}]
    assert issues(a, ctx) == []
    assert assist_status(parse_assist(a)) == "mismatch"  # a data fact the text does not state is shown


def test_a_custom_models_constraints_are_facts_to_account_for():
    ctx = context("generic", "Maximise the value of the funded projects.", GENERIC)
    a = {
        "requirements": [{"id": "R1", "quote": "Maximise the value of the funded projects", "kind": "objective",
                          "status": "in_model", "model_refs": ["objective"], "reason": None}],
        "side_constraints": [], "data_findings": [], "questions": [],
        "restatement": "Choose projects to maximise their value.",
    }
    assert any(i["code"] == "DATA_FACT_UNACCOUNTED" and "budget" in i["message"] for i in issues(a, ctx))
    a["data_findings"] = [{"id": "D1", "issue": "not_in_text", "data": {"field": "constraints", "entity": "budget"},
                           "requirement_id": None, "note": "Your model limits the budget; the text does not."}]
    assert issues(a, ctx) == []


# -- rules ----------------------------------------------------------------------


def test_rules_only_where_the_template_takes_them():
    text = "Find the shortest route. Start at Melaka."
    ctx = context("tsp", text)
    a = {
        "requirements": [
            {"id": "R1", "quote": "Find the shortest route", "kind": "objective", "status": "in_model",
             "model_refs": ["objective"], "reason": None},
            {"id": "R2", "quote": "Start at Melaka", "kind": "hard", "status": "added", "model_refs": ["C1"],
             "reason": None},
        ],
        "side_constraints": [{"id": "C1", "pattern": "include", "requirement_id": "R2",
                              "mentions": [{"quote": "Melaka", "entity": "Melaka"}],
                              "k": None, "coef_column": None, "rhs": None}],
        "data_findings": [], "questions": [], "restatement": "Visit every city once, starting at Melaka.",
    }
    found = issues(a, ctx)
    assert any(i["code"] == "PATTERN_NOT_SUPPORTED" and "not_added" in i["message"] for i in found)
    # the honest reading: not added, with its reason
    a["requirements"][1].update(status="not_added", model_refs=[], reason="a route model here takes no start rule")
    a["side_constraints"] = []
    a["restatement"] = "Visit every city once on the shortest route; starting at Melaka is not added."
    assert issues(a, ctx) == []
    assert assist_status(parse_assist(a)) == "mismatch"


def test_rows_must_be_named_exactly_and_attributes_must_exist():
    a = ready_answer()
    a["side_constraints"][0]["mentions"][0]["entity"] = "Durian"
    assert "ENTITY_UNKNOWN" in codes(a, ready_context())
    a = ready_answer()
    a["side_constraints"][0]["pattern"] = "linear_le"
    a["side_constraints"][0].update(coef_column="volume", rhs={"value": 100, "quote": "100 kg"})
    assert "UNKNOWN_COLUMN" in codes(a, ready_context())


def test_a_yes_no_rule_never_names_a_whole_number_quantity():
    text = "Maximise the value. Do not fund crew and alpha together."
    ctx = context("generic", text, GENERIC)
    a = {
        "requirements": [
            {"id": "R1", "quote": "Maximise the value", "kind": "objective", "status": "in_model",
             "model_refs": ["objective"], "reason": None},
            {"id": "R2", "quote": "Do not fund crew and alpha together", "kind": "hard", "status": "added",
             "model_refs": ["C1"], "reason": None},
        ],
        "side_constraints": [{"id": "C1", "pattern": "not_together", "requirement_id": "R2",
                              "mentions": [{"quote": "crew", "entity": "crew"}, {"quote": "alpha", "entity": "alpha"}],
                              "k": None, "coef_column": None, "rhs": None}],
        "data_findings": [{"id": "D1", "issue": "not_in_text", "data": {"field": "constraints", "entity": "budget"},
                           "requirement_id": None, "note": "budget"}],
        "questions": [],
        "restatement": "Maximise the value; crew and alpha are not funded together.",
    }
    assert "ENTITY_NOT_BINARY" in codes(a, ctx)


def test_impossible_rules_are_refused_before_solving():
    a = ready_answer()
    a["side_constraints"][0].update(pattern="at_least_k", mentions=[], k={"value": 7, "quote": "Do not load"})
    assert "CONSTRAINT_UNSATISFIABLE" in codes(a, ready_context())
    text = ("Choose items to load to maximise the total value. The truck can carry 100 kg. "
            "Load the Textiles, the Frozen durian and the Palm oil samples.")
    ctx = context("knapsack", text)
    a = ready_answer()
    a["requirements"][2] = {"id": "R3", "quote": "Load the Textiles, the Frozen durian and the Palm oil samples",
                            "kind": "hard", "status": "added", "model_refs": ["C1"], "reason": None}
    a["side_constraints"] = [{"id": "C1", "pattern": "include", "requirement_id": "R3", "k": None,
                              "coef_column": None, "rhs": None,
                              "mentions": [{"quote": "Textiles", "entity": "Textiles"},
                                           {"quote": "Frozen durian", "entity": "Frozen durian"},
                                           {"quote": "Palm oil samples", "entity": "Palm oil samples"}]}]
    a["restatement"] = ("Maximise value within 100 kg; Textiles, Frozen durian and Palm oil samples are "
                        "always loaded.")
    found = issues(a, ctx)
    assert any(i["code"] == "INFEASIBLE_WITH_DATA" and "105" in i["message"] for i in found)  # 40+35+30 > 100


def test_a_figure_must_be_in_its_quote_and_in_the_restatement():
    a = example_answer()
    a["side_constraints"][1]["k"]["value"] = 4
    found = codes(a)
    assert {"NUMBER_NOT_IN_QUOTE", "RESTATEMENT_MISSING_FIGURE"} <= found
    a = example_answer()
    a["restatement"] = a["restatement"].replace("Frozen durian", "The durian")
    assert "RESTATEMENT_MISSING_ENTITY" in codes(a)


# -- prose and coverage ---------------------------------------------------------


def test_prose_writes_only_numbers_from_the_text_or_the_data():
    a = example_answer()
    a["data_findings"][0]["note"] = "The data's capacity is 9999."
    found = [i for i in issues(a) if i["code"] == "NUMBER_UNSUPPORTED"]
    assert found and found[0]["path"] == "data_findings[0].note" and "<data_brief>" in found[0]["message"]
    a = example_answer()
    a["restatement"] += " Items weigh 25.0 to 40.0, capacity 100.0."  # numbers from the brief are fine
    assert issues(a) == []


def test_every_sentence_is_covered_and_quotes_are_verbatim():
    a = example_answer()
    del a["requirements"][4]  # "Delivery is on Monday."
    assert "UNCOVERED_SENTENCE" in codes(a)
    a = example_answer()
    a["requirements"][2]["quote"] = "Do not load the Frozen Durian"
    assert "QUOTE_NOT_VERBATIM" in codes(a)


def test_status_rules():
    a = example_answer()
    a["requirements"][4]["status"] = "in_model"
    a["requirements"][4]["model_refs"] = ["objective"]
    assert "STATUS_INVALID" in codes(a)  # context is not_added
    a = example_answer()
    a["questions"] = []
    a["requirements"][1]["status"] = "needs_answer"
    a["data_findings"] = []
    assert "STATUS_INVALID" in codes(a)  # needs_answer has its question
    a = example_answer()
    a["requirements"][3]["kind"] = "soft"
    assert "SOFT_AS_HARD" in codes(a)
    a = example_answer()
    a["requirements"][0]["kind"] = "context"
    a["requirements"][0]["status"] = "not_added"
    a["requirements"][0]["model_refs"] = []
    a["requirements"][0]["reason"] = "x"
    assert "OBJECTIVE_UNMODELLED" in codes(a)


def test_ids_are_unique_across_every_list():
    a = example_answer()
    a["data_findings"].append(dict(a["data_findings"][0]))
    assert "DUPLICATE_ID" in codes(a)
