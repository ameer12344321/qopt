"""The assisted check's model call: one forced emit_assist call with its own
timeout, one repair round, and every failure mapped and metered."""

from __future__ import annotations

import json

import anthropic
import pytest

from app.errors import FormulationInvalidError, FormulationLlmError, NoLlmAvailableError
from app.llm.assist_engine import formulate_assist
from app.llm.assist_prompts import example_context

from tests.assist_fakes import example_answer
from tests.llm_fakes import FakeClient, http_error, make_settings, refusal_response, tool_use_response


@pytest.fixture(autouse=True)
def _no_real_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("QOPT_ANTHROPIC_API_KEY", raising=False)


def answer_response(answer, **kw):
    return tool_use_response(answer, name="emit_assist", **kw)


def test_one_forced_call_with_its_own_timeout_and_nothing_else():
    settings = make_settings(llm_fallbacks=False, assist_timeout_s=123.0)
    fake = FakeClient([answer_response(example_answer())])
    result = formulate_assist(example_context(), settings=settings, client=fake)
    assert result.warnings == [] and result.usage == {"llm_input_tokens": 1200, "llm_output_tokens": 300}
    (call,) = fake.messages.calls
    assert set(call) == {"model", "max_tokens", "system", "messages", "tools", "tool_choice", "timeout"}
    assert call["timeout"] == 123.0
    assert call["tool_choice"] == {"type": "tool", "name": "emit_assist"}
    assert call["tools"][0]["name"] == "emit_assist" and call["tools"][0]["strict"] is True
    assert [b["cache_control"] for b in call["system"]] == [{"type": "ephemeral"}] * 2
    user = call["messages"][0]["content"]
    for tag in ("<problem_text>", "<template>", "<data_brief>", "<entity_index>"):
        assert tag in user


def test_one_repair_round_then_the_checked_answer():
    bad = example_answer()
    bad["requirements"][2]["quote"] = "Do not load the Frozen Durian"
    fake = FakeClient([answer_response(bad, tool_use_id="toolu_a"), answer_response(example_answer())])
    result = formulate_assist(example_context(), settings=make_settings(llm_fallbacks=False), client=fake)
    assert len(fake.messages.calls) == 2 and len(result.warnings) == 1
    assert result.usage == {"llm_input_tokens": 2400, "llm_output_tokens": 600}
    repair = fake.messages.calls[1]["messages"]
    assert [m["role"] for m in repair] == ["user", "assistant", "user"]
    block = repair[2]["content"][0]
    assert block["type"] == "tool_result" and block["is_error"] is True and block["tool_use_id"] == "toolu_a"
    body = json.loads(block["content"])
    assert body["errors"][0]["code"] == "QUOTE_NOT_VERBATIM"
    assert "call emit_assist again" in body["instruction"] and "corrected check" in body["instruction"]


def test_the_repair_rounds_log_line_names_the_tenant(monkeypatch):
    """Live QA, 2026-09-24: the line had tenant_id null in the background worker."""
    import app.llm.assist_engine as engine

    lines = []
    monkeypatch.setattr(engine, "log_event", lambda event, **kw: lines.append((event, kw)))
    bad = example_answer()
    bad["requirements"][2]["quote"] = "Do not load the Frozen Durian"
    fake = FakeClient([answer_response(bad), answer_response(example_answer())])
    formulate_assist(example_context(), settings=make_settings(llm_fallbacks=False), client=fake, tenant_id="t-1")
    assert [(e, kw["tenant_id"]) for e, kw in lines] == [("assist_repair_round", "t-1")]


def test_a_second_failure_is_refused_with_its_issues_and_its_tokens():
    bad = example_answer()
    bad["data_findings"] = []
    fake = FakeClient([answer_response(bad), answer_response(bad)])
    with pytest.raises(FormulationInvalidError) as exc:
        formulate_assist(example_context(), settings=make_settings(llm_fallbacks=False), client=fake)
    assert "CONFLICT_WITHOUT_FINDING" in {i["code"] for i in exc.value.errors}
    assert exc.value.details["repair_rounds"] == 1
    assert exc.value.usage == {"llm_input_tokens": 2400, "llm_output_tokens": 600}


def test_a_refusal_and_a_rate_limit_are_mapped_and_carry_their_tokens():
    fake = FakeClient([refusal_response("cyber")])
    with pytest.raises(FormulationLlmError) as exc:
        formulate_assist(example_context(), settings=make_settings(llm_fallbacks=False), client=fake)
    assert exc.value.details["llm_error"] == "refusal" and exc.value.usage == {"llm_input_tokens": 0, "llm_output_tokens": 0}
    limited = FakeClient(raise_exc=http_error(anthropic.RateLimitError, 429, "slow down"))
    with pytest.raises(FormulationLlmError) as exc:
        formulate_assist(example_context(), settings=make_settings(llm_fallbacks=False), client=limited)
    assert exc.value.details["llm_error"] == "rate_limited"


def test_no_key_no_call():
    with pytest.raises(NoLlmAvailableError):
        formulate_assist(example_context(), settings=make_settings(anthropic_api_key=None))
