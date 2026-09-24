"""The server-side checks on an assisted check (ASSIST_V1): strict on the
labels that make the model look complete ("in the model", "added"), and the
data -> text direction cannot be skipped."""

from __future__ import annotations

from typing import Any

import pytest

from app.llm.assist import assist_status, mismatches, parse_assist
from app.llm.assist_brief import fact_for
from app.llm.assist_checks import check_assist
from app.llm.assist_lowering import assist_scope_warnings, build_assist_review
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
    assert assist_status(parse_assist(a), facts=ctx.facts) == "mismatch"  # a data fact the text does not state is shown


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
    a["data_findings"] = [{"id": "D1", "issue": "not_in_text", "data": {"field": "cities", "entity": None},
                           "requirement_id": None, "note": "The route comes back to the city it starts from."}]
    a["restatement"] = "Visit every city once on the shortest route; starting at Melaka is not added."
    assert issues(a, ctx) == []
    assert assist_status(parse_assist(a), facts=ctx.facts) == "mismatch"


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


def test_a_finding_about_a_whole_column_is_accepted_and_messages_never_offer_a_refused_null():
    ctx = context("knapsack", "Pick the items with the highest total value for the van.")
    a = {
        "requirements": [{"id": "R1", "quote": "Pick the items with the highest total value for the van",
                          "kind": "objective", "status": "in_model", "model_refs": ["objective"], "reason": None}],
        "side_constraints": [],
        "data_findings": [
            {"id": "D1", "issue": "not_in_text", "data": {"field": "capacity", "entity": None},
             "requirement_id": None, "note": "The data limits the total weight; the text gives no limit."},
            {"id": "D2", "issue": "not_in_text", "data": {"field": "weight", "entity": None},
             "requirement_id": None, "note": "Every item has a weight in the data; the text never mentions weight."},
        ],
        "questions": [], "restatement": "Choose items to maximise their value within the data's capacity.",
    }
    assert issues(a, ctx) == []
    a["data_findings"][1]["data"]["entity"] = "Laptop"
    found = [i for i in issues(a, ctx) if i["code"] == "DATA_ENTITY_UNKNOWN"]
    assert found and "or use null for the field as a whole" in found[0]["message"]


# -- a cited field must be able to carry THAT rule (honesty audit AF-1) --------


def _answer(requirements: list[tuple], findings: list[tuple] = (), restatement: str = "As the data says.") -> dict:
    """Requirements as (id, quote, kind, status, refs); findings as (id, issue, field, entity)."""
    return {
        "requirements": [{"id": i, "quote": q, "kind": k, "status": s, "model_refs": list(refs),
                          "reason": None if s in ("in_model", "added") else "Background."}
                         for i, q, k, s, refs in requirements],
        "side_constraints": [],
        "data_findings": [{"id": i, "issue": issue, "data": {"field": f, "entity": e}, "requirement_id": None,
                           "note": "Not in the text."} for i, issue, f, e in findings],
        "questions": [],
        "restatement": restatement,
    }


def _not_enforced(found: list[dict[str, str]], index: int) -> list[str]:
    return [i["message"] for i in found
            if i["code"] == "HARD_IN_MODEL_NOT_ENFORCED" and i["path"] == f"requirements[{index}].model_refs"]


OBJ = "Choose items to load to maximise the total value"


def test_a_whole_model_figure_never_carries_a_rule_about_particular_rows():
    text = f"{OBJ}. The truck can carry 100 kg. Never load the Textiles and the Frozen durian together."
    a = _answer([("R1", OBJ, "objective", "in_model", ["objective"]),
                 ("R2", "The truck can carry 100 kg", "hard", "in_model", ["base.capacity"]),
                 ("R3", "Never load the Textiles and the Frozen durian together", "hard", "in_model",
                  ["base.capacity"])])
    found = issues(a, context("knapsack", text))
    msg = _not_enforced(found, 2)
    assert msg and "one figure for the whole model (100)" in msg[0] and "'Textiles'" in msg[0], found
    assert not _not_enforced(found, 1)  # the capacity sentence itself is carried
    # a sentence about no row in particular may still be carried by the limit
    text = f"{OBJ}. The truck can carry 100 kg. Never overload the truck."
    a["requirements"][2]["quote"] = "Never overload the truck"
    assert not _not_enforced(issues(a, context("knapsack", text)), 2)


def test_a_number_inside_a_row_name_is_not_a_stated_figure():
    data = {"items": [{"name": "Crate 100", "weight": 30, "value": 10}, {"name": "Crate 5", "weight": 20, "value": 9}],
            "capacity": 100}
    text = f"{OBJ}. The truck can carry 100 kg. Never load Crate 100 and Crate 5 together."
    a = _answer([("R1", OBJ, "objective", "in_model", ["objective"]),
                 ("R2", "The truck can carry 100 kg", "hard", "in_model", ["base.capacity"]),
                 ("R3", "Never load Crate 100 and Crate 5 together", "hard", "in_model", ["base.capacity"])])
    assert _not_enforced(issues(a, context("knapsack", text, data)), 2)


def test_the_templates_structure_carries_no_rule_about_some_of_its_rows():
    text = "Find the shortest round trip. Visit Seremban before Melaka."
    a = _answer([("R1", "Find the shortest round trip", "objective", "in_model", ["objective", "base.cities"]),
                 ("R2", "Visit Seremban before Melaka", "hard", "in_model", ["base.cities"])])
    msg = _not_enforced(issues(a, context("tsp", text)), 1)
    assert msg and "the template's own structure" in msg[0]
    every = "Visit Kuala Lumpur, Seremban, Melaka, Johor Bahru and Kuantan"
    text = f"Find the shortest round trip. {every}."
    a["requirements"][1]["quote"] = every
    assert issues(a, context("tsp", text)) == []  # every city: the structure itself


@pytest.mark.parametrize("sentence, carried", [
    ("Forklift certification must not run in slot 2", False),  # the data allows slots 0, 1 and 2
    ("Safety briefing must run in slot 0", True),               # the data keeps it to slot 0
    ("Warehouse stocktake must not run in slot 2", True),       # the data keeps it out of slot 2
    ("Cold room maintenance must not run in slot 0", True),
    ("Safety briefing has a fixed slot", False),                # no slot stated: nothing to compare
])
def test_allowed_slots_carry_a_slot_rule_only_where_the_data_does_it(sentence, carried):
    text = f"Minimise the conflicts. {sentence}."
    a = _answer([("R1", "Minimise the conflicts", "objective", "in_model", ["objective", "base.conflicts"]),
                 ("R2", sentence, "hard", "in_model", ["base.allowed_slots"])],
                findings=[("D1", "not_in_text", "n_slots", None), ("D2", "not_in_text", "allowed_slots", None)])
    assert bool(_not_enforced(issues(a, context("scheduling", text)), 1)) is not carried


@pytest.mark.parametrize("sentence, carried", [
    ("Never fund alpha and beta together", False),       # the budget is on alpha, beta and gamma
    ("Stay within the budget", True),                     # no variable in particular
    ("Keep alpha, beta and gamma within the budget", True),
    ("Spend at most 5 on alpha and beta", True),          # the constraint's own figure
])
def test_a_custom_constraint_carries_a_rule_on_its_rows_or_with_its_figure(sentence, carried):
    text = f"Maximise the value. {sentence}."
    a = _answer([("R1", "Maximise the value", "objective", "in_model", ["objective"]),
                 ("R2", sentence, "hard", "in_model", ["base.constraint:budget"])])
    assert bool(_not_enforced(issues(a, context("generic", text, GENERIC)), 1)) is not carried


# -- a whole-model figure is accounted for only where the text states it (AF-2) --


def _unaccounted(found: list[dict[str, str]]) -> list[str]:
    return [i["message"] for i in found if i["code"] == "DATA_FACT_UNACCOUNTED"]


def test_a_figure_the_text_does_not_state_is_shown_in_a_finding():
    capacity = ("D1", "not_in_text", "capacity", None)
    # the objective sentence citing the capacity does not tell the customer the data's 100
    text = f"{OBJ} within the capacity."
    a = _answer([("R1", f"{OBJ} within the capacity", "objective", "in_model", ["objective", "base.capacity"])])
    msg = _unaccounted(issues(a, context("knapsack", text)))
    assert msg and "states the data's figure (100)" in msg[0]
    a["data_findings"] = _answer([], [capacity])["data_findings"]
    assert issues(a, context("knapsack", text)) == []
    # "stay within the capacity" is carried by the limit, but its figure is still shown
    text = f"{OBJ}. Stay within the truck's capacity."
    a = _answer([("R1", OBJ, "objective", "in_model", ["objective"]),
                 ("R2", "Stay within the truck's capacity", "hard", "in_model", ["base.capacity"])])
    found = issues(a, context("knapsack", text))
    assert not _not_enforced(found, 1) and _unaccounted(found)
    a["data_findings"] = _answer([], [capacity])["data_findings"]
    assert issues(a, context("knapsack", text)) == []
    assert assist_status(parse_assist(a), facts=context("knapsack", text).facts) == "mismatch"  # the 100 is shown
    # the sentence that states the data's figure accounts for it: a clean reading stays ready
    assert issues(ready_answer(), ready_context()) == []
    assert assist_status(parse_assist(ready_answer()), facts=ready_context().facts) == "ready"


@pytest.mark.parametrize("sentence, says_it", [
    ("Find the shortest round trip", True),
    ("Find the shortest route that comes back to Kuala Lumpur", True),
    ("Cari laluan terpendek yang kembali ke Kuala Lumpur", True),
    ("Find the shortest route", False),
])
def test_the_closed_route_is_accounted_for_only_where_the_text_says_it_comes_back(sentence, says_it):
    ctx = context("tsp", f"{sentence}.")
    a = _answer([("R1", sentence, "objective", "in_model", ["objective", "base.cities"])])
    assert bool(_unaccounted(issues(a, ctx))) is not says_it
    if not says_it:
        a["data_findings"] = _answer([], [("D1", "not_in_text", "cities", None)])["data_findings"]
        assert issues(a, ctx) == [] and assist_status(parse_assist(a), facts=ctx.facts) == "mismatch"


# -- a fact is reported only at its own pointer (live QA, 2026-09-24) -----------


@pytest.mark.parametrize("kind, text, fld, entity", [
    ("tsp", "Find the shortest route.", "cities", "Melaka"),
    ("scheduling", "Minimise the conflicts.", "allowed_slots", "Safety briefing"),
    ("scheduling", "Minimise the conflicts.", "conflicts", "Safety briefing"),
])
def test_a_finding_about_one_row_does_not_report_a_fact_about_the_whole_field(kind, text, fld, entity):
    ctx = context(kind, text)
    def answer(row: str | None) -> dict:
        findings = [(f"D{i + 1}", "not_in_text", f, row if f == fld else e)
                    for i, (f, e, _what) in enumerate(ctx.mandatory.values())]
        return _answer([("R1", text.rstrip("."), "objective", "in_model", ["objective"])], findings)
    found = _unaccounted(issues(answer(entity), ctx))
    assert len(found) == 1 and f"data.field {fld!r} and data.entity null" in found[0], found
    assert issues(answer(None), ctx) == []  # the fact's own pointer: the field as a whole


def test_a_finding_about_the_whole_field_reports_every_fact_on_it():
    data = {**GENERIC, "constraints": GENERIC["constraints"] + [
        {"label": "pair", "type": "linear_le", "rhs": 1,
         "terms": [{"var": "alpha", "coef": 1}, {"var": "beta", "coef": 1}]}]}
    ctx = context("generic", "Maximise the value.", data)
    objective = ("R1", "Maximise the value", "objective", "in_model", ["objective"])
    assert issues(_answer([objective], [("D1", "not_in_text", "constraints", None)]), ctx) == []
    assert fact_for(ctx, "constraints", None) == "the constraint budget; the constraint pair"
    assert fact_for(ctx, "constraints", "pair") == "the constraint pair"
    # a finding about one constraint reports that one only
    found = _unaccounted(issues(_answer([objective], [("D1", "not_in_text", "constraints", "budget")]), ctx))
    assert len(found) == 1 and "the constraint pair" in found[0], found


# -- what must be acknowledged, and what is only a note --------------------------


def test_notes_about_the_rows_and_questions_about_carried_rules_are_no_mismatch():
    """Live QA, 2026-09-24: text that agrees with its data came back as a mismatch
    because the model noted the columns the template reads anyway, or asked
    to confirm a rule the text states plainly.  Those are shown as notes."""
    ctx = ready_context()
    a = ready_answer()
    a["data_findings"] = [
        {"id": "D1", "issue": "not_in_text", "data": {"field": "weight", "entity": None}, "requirement_id": None,
         "note": "Every item's weight comes from the data."},
        {"id": "D2", "issue": "not_in_text", "data": {"field": "value", "entity": "Textiles"}, "requirement_id": None,
         "note": "The Textiles' value comes from the data."}]
    a["questions"] = [{"id": "Q1", "requirement_id": "R3", "question": "Is leaving it out intended?"}]
    check = parse_assist(a)
    assert check_assist(check, ctx) == []
    assert assist_status(check, facts=ctx.facts) == "ready" and mismatches(check, facts=ctx.facts) == []
    review = build_assist_review(ctx, check, prompt_version="ASSIST_V1", status="ready")
    assert review["mismatch_count"] == 0
    assert [f["mismatch"] for f in review["data_vs_text"]] == [False, False] and review["data_vs_text"][0]["value"]
    assert review["questions"] == [{"id": "Q1", "requirement_id": "R3", "question": "Is leaving it out intended?",
                                    "mismatch": False}]
    assert assist_scope_warnings(check, ctx) == []


def test_what_counts_a_data_fact_a_contradiction_and_whatever_explains_an_open_requirement():
    text = f"{OBJ}. The Textiles weigh 60 kg. Load the Rubber gloves or the Herbal supplements."
    ctx = context("knapsack", text)
    a = _answer([("R1", OBJ, "objective", "in_model", ["objective"]),
                 ("R2", "The Textiles weigh 60 kg", "hard", "conflicts_with_data", []),
                 ("R3", "Load the Rubber gloves or the Herbal supplements", "hard", "needs_answer", [])])
    a["data_findings"] = [
        {"id": "D1", "issue": "not_in_text", "data": {"field": "capacity", "entity": None}, "requirement_id": None,
         "note": "The data limits the total weight."},  # a data fact
        {"id": "D2", "issue": "contradicts_text", "data": {"field": "weight", "entity": "Textiles"},
         "requirement_id": "R2", "note": "The data's Textiles weigh 40."},  # a contradiction
        {"id": "D3", "issue": "not_in_text", "data": {"field": "weight", "entity": "Rubber gloves"},
         "requirement_id": "R3", "note": "The Rubber gloves' weight."},  # explains an open requirement
        {"id": "D4", "issue": "not_in_text", "data": {"field": "value", "entity": None}, "requirement_id": None,
         "note": "Every item's value comes from the data."}]  # a note
    a["questions"] = [{"id": "Q1", "requirement_id": "R3", "question": "One of them, or both?"},
                      {"id": "Q2", "requirement_id": "R1", "question": "Is value what matters?"}]  # a note
    check = parse_assist(a)
    assert check_assist(check, ctx) == []
    ids = {m["id"] for m in mismatches(check, facts=ctx.facts)}
    assert ids == {"R2", "R3", "D1", "D2", "D3", "Q1"}
    review = build_assist_review(ctx, check, prompt_version="ASSIST_V1", status="mismatch")
    assert review["mismatch_count"] == 3  # R2 with D2; R3 with D3 and Q1; D1
    assert {f["id"]: f["mismatch"] for f in review["data_vs_text"]} == {"D1": True, "D2": True, "D3": True, "D4": False}
    assert {q["id"]: q["mismatch"] for q in review["questions"]} == {"Q1": True, "Q2": False}
    warnings = assist_scope_warnings(check, ctx)
    assert [w for w in warnings if w.startswith("the data sets capacity = 100")]
    assert [w for w in warnings if w.startswith("open question Q1")]
    assert not [w for w in warnings if w.startswith(("the data sets value", "open question Q2"))]


# -- rules the data can never satisfy (spec review, 2026-09-24) ------------------


def _knapsack_rules(*rules: tuple[str, dict]) -> tuple[dict, Any]:
    """The ready answer with its exclusion replaced by ``rules``: (sentence, side constraint)."""
    sentences = [s for s, _sc in rules]
    a = ready_answer()
    a["requirements"] = a["requirements"][:2] + [
        {"id": f"R{i + 3}", "quote": s, "kind": "hard", "status": "added", "model_refs": [f"C{i + 1}"], "reason": None}
        for i, s in enumerate(sentences)]
    a["side_constraints"] = [{"id": f"C{i + 1}", "requirement_id": f"R{i + 3}", "k": None, "coef_column": None,
                              "rhs": None, "mentions": [], **sc} for i, (_s, sc) in enumerate(rules)]
    a["restatement"] = "Maximise value within 100 kg. " + " ".join(s + "." for s in sentences)
    return a, context("knapsack", f"{OBJ}. The truck can carry 100 kg. " + " ".join(s + "." for s in sentences))


def _mention(*names: str) -> list[dict]:
    return [{"quote": n, "entity": n} for n in names]


def test_a_count_the_capacity_can_never_allow_is_refused():
    found = issues(*_knapsack_rules(("Load at least 6 items", {"pattern": "at_least_k",
                                                               "k": {"value": 6, "quote": "at least 6 items"}})))
    assert [i for i in found if i["code"] == "INFEASIBLE_WITH_DATA" and "weighs 165" in i["message"]], found
    # the four lightest weigh 15 + 20 + 25 + 30 = 90: that fits
    assert issues(*_knapsack_rules(("Load at least 4 items", {"pattern": "at_least_k",
                                                              "k": {"value": 4, "quote": "at least 4 items"}}))) == []


def test_a_weight_floor_above_the_capacity_is_refused():
    rule = ("The chosen items weigh at least 150 kg in total",
            {"pattern": "linear_ge", "coef_column": "weight", "rhs": {"value": 150, "quote": "at least 150 kg"}})
    found = issues(*_knapsack_rules(rule))
    assert [i for i in found if i["code"] == "INFEASIBLE_WITH_DATA" and "150" in i["message"]], found


def test_a_count_other_rules_make_impossible_is_refused():
    found = issues(*_knapsack_rules(
        ("Load the Textiles and the Frozen durian", {"pattern": "include", "mentions": _mention("Textiles", "Frozen durian")}),
        ("Load at most 1 of the Textiles and the Frozen durian",
         {"pattern": "at_most_k", "k": {"value": 1, "quote": "at most 1"}, "mentions": _mention("Textiles", "Frozen durian")})))
    assert [i for i in found if i["code"] == "INFEASIBLE_WITH_DATA" and "require 2" in i["message"]], found


@pytest.mark.parametrize("sentences, refused", [
    (["Hold at least 3 of the Malayan Banking Fund, the Klang Valley REIT and the Borneo Plantation Trust"], True),
    (["Hold at most 1 of the Malayan Banking Fund, the Klang Valley REIT and the Borneo Plantation Trust"], False),
    (["Hold at most 1 of the Malayan Banking Fund, the Klang Valley REIT and the Borneo Plantation Trust",
      "Never hold the Penang Tech Growth Fund"], True),  # 2 are held, and only 1 can come from outside the three
])
def test_a_count_over_some_assets_is_checked_against_budget_k(sentences, refused):
    three = ("Malayan Banking Fund", "Klang Valley REIT", "Borneo Plantation Trust")
    obj = "Maximise the expected return less the risk"
    text = f"{obj}. " + " ".join(s + "." for s in sentences)
    reqs = [("R1", obj, "objective", "in_model", ["objective"])] + [
        (f"R{i + 2}", s, "hard", "added", [f"C{i + 1}"]) for i, s in enumerate(sentences)]
    a = _answer(reqs, [("D1", "not_in_text", "budget_k", None), ("D2", "not_in_text", "risk_aversion", None)],
                restatement="Hold 2 assets. " + " ".join(s + "." for s in sentences))
    for i, s in enumerate(sentences):
        if s.startswith("Never"):
            sc = {"pattern": "exclude", "k": None, "mentions": _mention("Penang Tech Growth Fund")}
        else:
            k = 3 if "least" in s else 1
            sc = {"pattern": "at_least_k" if k == 3 else "at_most_k", "mentions": _mention(*three),
                  "k": {"value": k, "quote": f"at {'least' if k == 3 else 'most'} {k}"}}
        a["side_constraints"].append({"id": f"C{i + 1}", "requirement_id": f"R{i + 2}", "coef_column": None,
                                      "rhs": None, **sc})
    found = issues(a, context("portfolio", text))
    got = [i for i in found if i["code"] == "INFEASIBLE_WITH_DATA" and "budget_k = 2" in i["message"]]
    assert bool(got) is refused and (refused or found == []), found


# -- a row's own figure (AF-3) --------------------------------------------------


def test_a_row_conflict_whose_figure_equals_the_rows_own_is_refused():
    def answer(weight: int) -> tuple[dict, Any]:
        text = f"{OBJ}. The truck can carry 100 kg. The Textiles weigh {weight} kg."
        a = _answer([("R1", OBJ, "objective", "in_model", ["objective"]),
                     ("R2", "The truck can carry 100 kg", "hard", "in_model", ["base.capacity"]),
                     ("R3", f"The Textiles weigh {weight} kg", "hard", "conflicts_with_data", [])])
        a["data_findings"] = [{"id": "D1", "issue": "contradicts_text", "data": {"field": "weight", "entity": "Textiles"},
                               "requirement_id": "R3", "note": "The data disagrees."}]
        return a, context("knapsack", text)

    found = issues(*answer(40))  # the data's Textiles weigh 40
    assert [i for i in found if i["code"] == "FALSE_CONFLICT" and "'Textiles'" in i["message"]], found
    assert "FALSE_CONFLICT" not in codes(*answer(60))


# -- a custom constraint carries only its own rows and figure (spec review) -----

SIX = {**GENERIC,
       "variables": [{"name": n, "meaning": f"fund project {n}"}
                     for n in ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")],
       "integer_variables": [],
       "constraints": GENERIC["constraints"] + [
           {"label": "pick_two", "type": "exactly_k", "group": ["alpha", "beta", "gamma"], "k": 2}]}


@pytest.mark.parametrize("sentence, ref, code", [
    ("Pick exactly 2 of delta, epsilon and zeta", "pick_two", "HARD_IN_MODEL_NOT_ENFORCED"),  # other rows
    ("Pick exactly 2 of alpha, beta and gamma", "pick_two", None),
    ("Pick exactly 2 of alpha and beta", "pick_two", "HARD_IN_MODEL_NOT_ENFORCED"),  # some of its rows: another rule
    ("Keep alpha, beta and gamma at most 4 in the budget", "budget", "BASE_FIGURE_MISMATCH"),  # the data's is 5
    ("Keep alpha, beta and gamma within the budget of 5", "budget", None),
    ("Alpha, beta and gamma cost 3, 2 and 2 in the budget", "budget", None),  # its own coefficients
])
def test_a_custom_constraint_carries_only_its_own_rows_and_figure(sentence, ref, code):
    text = f"Maximise the value. {sentence}."
    a = _answer([("R1", "Maximise the value", "objective", "in_model", ["objective"]),
                 ("R2", sentence, "hard", "in_model", [f"base.constraint:{ref}"])],
                [("D1", "not_in_text", "constraints", None)])
    found = {i["code"] for i in issues(a, context("generic", text, SIX))}
    assert (code in found) if code else not found, found


def test_a_conflict_pointed_at_the_row_is_checked_against_the_rows_own_figures():
    def answer(weight: int) -> tuple[dict, Any]:
        text = f"{OBJ}. The truck can carry 100 kg. Electronic components weighs {weight} kg."
        a = _answer([("R1", OBJ, "objective", "in_model", ["objective"]),
                     ("R2", "The truck can carry 100 kg", "hard", "in_model", ["base.capacity"]),
                     ("R3", f"Electronic components weighs {weight} kg", "hard", "conflicts_with_data", [])])
        a["data_findings"] = [{"id": "D1", "issue": "contradicts_text",
                               "data": {"field": "items", "entity": "Electronic components"},
                               "requirement_id": "R3", "note": "The data disagrees."}]
        return a, context("knapsack", text)

    found = issues(*answer(25))  # the data's Electronic components weigh 25
    assert [i for i in found if i["code"] == "FALSE_CONFLICT" and "'Electronic components'" in i["message"]], found
    assert "FALSE_CONFLICT" not in codes(*answer(30))


def test_a_custom_model_has_room_for_the_rules_added(monkeypatch):
    """TOO_MANY_CONSTRAINTS: the rules added may not take a custom model past
    its constraint limit (lowered here so the model need not be huge)."""
    import app.llm.assist_checks as checks

    text = "Maximise the value. Never fund alpha and beta together."
    a = _answer([("R1", "Maximise the value", "objective", "in_model", ["objective"]),
                 ("R2", "Never fund alpha and beta together", "hard", "added", ["C1"])],
                [("D1", "not_in_text", "constraints", None)],
                restatement="Maximise the value; alpha and beta are never funded together.")
    a["side_constraints"] = [{"id": "C1", "pattern": "not_together", "requirement_id": "R2", "k": None,
                              "coef_column": None, "rhs": None, "mentions": _mention("alpha", "beta")}]
    ctx = context("generic", text, GENERIC)
    assert issues(a, ctx) == []
    monkeypatch.setattr(checks, "GENERIC_MAX_CONSTRAINTS", 1)  # the model already has its budget
    found = issues(a, ctx)
    assert [i for i in found if i["code"] == "TOO_MANY_CONSTRAINTS" and "limit of 1" in i["message"]], found


# -- a sentence that sets a figure the objective uses (live QA, 2026-09-24) ------

RISK_TEXT = ("Maximise the risk-adjusted return. Hold exactly 2 assets. Risk aversion is {}. "
             "Do not hold the Borneo Plantation Trust.")


def _risk_answer(kind: str, status: str, figure: str = "0.5") -> tuple[dict, Any]:
    a = _answer([("R1", "Maximise the risk-adjusted return", "objective", "in_model", ["objective"]),
                 ("R2", "Hold exactly 2 assets", "hard", "in_model", ["base.budget_k"]),
                 ("R3", f"Risk aversion is {figure}", kind, status, ["base.risk_aversion"]),
                 ("R4", "Do not hold the Borneo Plantation Trust", "hard", "added", ["C1"])],
                restatement=f"Hold 2 assets for the best return against risk (risk aversion {figure}); "
                            "the Borneo Plantation Trust is never held.")
    a["side_constraints"] = [{"id": "C1", "pattern": "exclude", "requirement_id": "R4", "k": None,
                              "coef_column": None, "rhs": None, "mentions": _mention("Borneo Plantation Trust")}]
    return a, context("portfolio", RISK_TEXT.format(figure))


def test_a_sentence_that_sets_the_risk_aversion_is_part_of_the_objective():
    """The template's own example text states every fact; the model still
    filed "Risk aversion is 0.5." as a hard rule after the repair round, and
    the check failed.  The repair message now says where it goes."""
    a, ctx = _risk_answer("objective", "in_model")
    assert issues(a, ctx) == [] and assist_status(parse_assist(a), facts=ctx.facts) == "ready"
    for kind, code in (("hard", "HARD_IN_MODEL_NOT_ENFORCED"), ("context", "STATUS_INVALID")):
        found = [i for i in issues(*_risk_answer(kind, "in_model")) if i["code"] == code]
        assert found and "is kind objective, status in_model, citing it" in found[0]["message"], (kind, found)
    # the figure is still compared with the data's
    assert "BASE_FIGURE_MISMATCH" in codes(*_risk_answer("objective", "in_model", "0.7"))
