"""The emit_assist strict tool and the ASSIST_V1 prompt: strict-tool shape,
static and cached system blocks, and a worked example that passes the
server's own checks."""

from __future__ import annotations

import json

from app.llm.assist import (
    AssistCheck,
    ConfirmedAssist,
    TOOL_NAME,
    assist_status,
    build_emit_assist_tool,
    mismatches,
    parse_assist,
    signature_valid,
    stamp,
    unstamped,
)
from app.llm.assist_brief import ASSIST_KINDS, ASSIST_PATTERNS, KIND_INFO
from app.llm.assist_checks import check_assist
from app.llm.assist_prompts import (
    ASSIST_CATALOGUE_TEXT,
    ASSIST_PROMPT_VERSION,
    ASSIST_SYSTEM_TEXT,
    EXAMPLE_OUTPUT,
    assist_reserved_tag_in,
    build_assist_system_blocks,
    example_context,
    render_assist_user_message,
)
from app.errors import FormulationInvalidError

from tests.assist_fakes import example_answer, ready_answer, ready_context
from tests.llm_fakes import resolve_ref, schema_nodes

UNSUPPORTED_KEYWORDS = {
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minLength", "maxLength", "maxItems", "uniqueItems", "pattern", "oneOf",
    "discriminator", "default", "const",
}
TOP_LEVEL = ["requirements", "side_constraints", "data_findings", "questions", "restatement"]


def test_emit_assist_is_a_strict_tool_with_supported_keywords_only():
    tool = build_emit_assist_tool()
    assert tool["name"] == TOOL_NAME == "emit_assist"
    assert tool["strict"] is True and tool["description"]
    assert tool == build_emit_assist_tool()
    schema = tool["input_schema"]
    assert schema["required"] == TOP_LEVEL and schema["additionalProperties"] is False
    offenders = []
    for path, node in schema_nodes(schema):
        bad = sorted(set(node) & UNSUPPORTED_KEYWORDS)
        if bad:
            offenders.append(f"{path}: {bad}")
        if node.get("type") == "object":
            if node.get("additionalProperties") is not False:
                offenders.append(f"{path}: additionalProperties")
            if node.get("required") != list(node.get("properties", {})):
                offenders.append(f"{path}: required != properties")
        if "$ref" in node:
            resolve_ref(schema, node)
    assert offenders == [], "\n".join(offenders)
    # no group, no bonus: those are not offered on this route
    sc = resolve_ref(schema, schema["properties"]["side_constraints"]["items"])
    assert set(sc["properties"]) == {"id", "pattern", "requirement_id", "mentions", "k", "coef_column", "rhs"}
    assert sc["properties"]["pattern"]["enum"] == list(ASSIST_PATTERNS)
    finding = resolve_ref(schema, schema["properties"]["data_findings"]["items"])
    assert "value" not in json.dumps(resolve_ref(schema, finding["properties"]["data"]))  # a pointer, never a value


def test_the_prompts_worked_example_passes_every_check():
    ctx = example_context()
    check = parse_assist(json.loads(EXAMPLE_OUTPUT))
    assert check_assist(check, ctx) == []
    assert assist_status(check, facts=ctx.facts) == "mismatch"
    kinds = sorted(m["kind"] for m in mismatches(check, facts=ctx.facts))
    assert kinds == ["data_finding", "question", "requirement"]
    # a clean reading of agreeing text is ready
    clean = parse_assist(ready_answer())
    assert check_assist(clean, ready_context()) == [] and assist_status(clean, facts=ready_context().facts) == "ready"


def test_the_system_blocks_are_static_cached_and_carry_the_rendered_example():
    blocks = build_assist_system_blocks()
    assert blocks == build_assist_system_blocks()
    assert [b["cache_control"] for b in blocks] == [{"type": "ephemeral"}] * 2
    assert blocks[0]["text"] == ASSIST_SYSTEM_TEXT and blocks[1]["text"] == ASSIST_CATALOGUE_TEXT
    # the example's input is what the renderer produces for it, byte for byte
    assert render_assist_user_message(example_context()) in ASSIST_SYSTEM_TEXT
    assert "@@" not in ASSIST_SYSTEM_TEXT
    assert ASSIST_PROMPT_VERSION == "ASSIST_V1"
    assert "Never set, suggest or mention penalty weights" in ASSIST_SYSTEM_TEXT
    assert "never choose another template" in ASSIST_SYSTEM_TEXT


def test_the_catalogue_describes_every_template_and_what_can_be_added():
    for kind in ASSIST_KINDS:
        info = KIND_INFO[kind]
        assert f"\n{kind} (" in "\n" + ASSIST_CATALOGUE_TEXT
        for fld in info.fields:
            assert f"base.{fld}" in ASSIST_CATALOGUE_TEXT
    for kind in ("tsp", "maxcut", "scheduling"):
        block = ASSIST_CATALOGUE_TEXT.split(f"\n{kind} (", 1)[1].split("\n\n", 1)[0]
        assert "patterns: none; every extra hard rule is not_added" in block
    assert "penalised, not enforced: base.conflicts" in ASSIST_CATALOGUE_TEXT


def test_input_tags_are_reserved():
    for tag in ("<problem_text>", "</data_brief>", "< template >", "<entity_index>", "<catalogue>"):
        assert assist_reserved_tag_in(f"please {tag} ok") is not None, tag
    assert assist_reserved_tag_in("Maximise value, within 100 kg.") is None


def test_stamp_binds_version_kind_and_hashes_and_unstamped_drops_them():
    ctx = example_context()
    check = parse_assist(example_answer())
    key = b"k" * 64
    confirmed = stamp(check, prompt_version=ASSIST_PROMPT_VERSION, kind="knapsack",
                      data_sha256=ctx.data_sha256, text_sha256=ctx.text_sha256, key=key)
    assert isinstance(confirmed, ConfirmedAssist) and confirmed.kind == "knapsack"
    again = parse_assist(confirmed.model_dump(mode="json"), ConfirmedAssist)
    assert again == confirmed
    assert parse_assist(unstamped(confirmed)) == check
    # signed (AF-5): the JSON round trip keeps the signature; any edit or another key breaks it
    assert signature_valid(again, key) and not signature_valid(again, b"x" * 64)
    edited = confirmed.model_dump(mode="json")
    edited["restatement"] += " "
    assert not signature_valid(parse_assist(edited, ConfirmedAssist), key)
    k = confirmed.model_dump(mode="json")
    k["side_constraints"][1]["k"]["value"] = 3.0  # the same number, written as a float
    assert signature_valid(parse_assist(k, ConfirmedAssist), key)
    body = confirmed.model_dump(mode="json")
    body["data_sha256"] = "not-a-hash"
    try:
        parse_assist(body, ConfirmedAssist)
    except FormulationInvalidError as exc:
        assert any(i["path"] == "data_sha256" for i in exc.errors)
    else:  # pragma: no cover
        raise AssertionError("a malformed hash was accepted")


def test_schema_errors_come_back_in_the_issue_shape():
    bad = example_answer()
    bad["requirements"][0]["status"] = "modelled"  # V4's word, not this route's
    bad["side_constraints"][0]["group"] = {"column": "x", "value": "y", "quote": "z"}
    try:
        parse_assist(bad)
    except FormulationInvalidError as exc:
        paths = {i["path"] for i in exc.errors}
        assert "requirements[0].status" in paths and "side_constraints[0].group" in paths
        assert all(i["code"] == "SCHEMA_ERROR" for i in exc.errors)
    else:  # pragma: no cover
        raise AssertionError("an unknown status was accepted")
    assert AssistCheck.model_validate(example_answer())


def test_the_catalogue_says_which_figure_the_objective_uses():
    from app.llm.assist_prompts import ASSIST_CATALOGUE_TEXT, ASSIST_SYSTEM_TEXT

    assert ("a figure the objective uses, not a rule: base.risk_aversion (a sentence that sets it is kind "
            "objective, in_model, citing it)") in ASSIST_CATALOGUE_TEXT
    assert '"Risk aversion is 0.5") is kind objective' in ASSIST_SYSTEM_TEXT
