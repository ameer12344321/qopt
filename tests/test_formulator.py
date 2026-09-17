"""SPEC section 11 row ``test_formulator.py``: the LLM formulation path with a
faked anthropic client (no network, ever).

Pins: the strict ``emit_formulation`` tool contract; the exact
``messages.create`` kwargs (no sampling params, no thinking, cache_control on
the static system blocks, forced tool_choice); the strict-tool round trip;
invalid -> ONE repair round -> valid (assistant tool_use turn + user
tool_result with is_error and the [{code, path, message}] list, including
pydantic-level errors translated to SCHEMA_ERROR); second failure ->
FORMULATION_INVALID with the list; refusal -> FORMULATION_LLM_ERROR; the
typed SDK exception chain mapping; token metering (cache tokens included);
few-shots for every registered template in the prompt; server-side fallback
kwargs tried on the beta resource and dropped on TypeError / BadRequestError.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import anthropic  # only to construct typed exceptions; never to make calls

from app.config import Settings
from app.errors import (
    FormulationInvalidError,
    FormulationLlmError,
    NoLlmAvailableError,
    QoptError,
)
from app.ir.model import Formulation
from app.llm import (
    FALLBACK_BETA,
    FALLBACK_MODE,
    PROMPT_VERSION,
    SCHEMA_ERROR,
    TOOL_NAME,
    FormulationOutcome,
    LlmClient,
    build_emit_formulation_tool,
    build_explainer_system_blocks,
    build_formulator_system_blocks,
    formulate,
    formulate_from_template,
    lower_formulation,
    parse_formulation,
)
from app.llm.prompts import EXPLAINER_PROMPT_VERSION, EXPLAINER_SYSTEM_V1, system_text
from app.templates._common import quality_sentences
from app.templates.registry import REGISTRY, TEMPLATE_IDS

ALL_KINDS = list(TEMPLATE_IDS) + ["generic"]
UNSUPPORTED_KEYWORDS = {
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minLength", "maxLength", "maxItems", "uniqueItems", "pattern", "oneOf",
    "discriminator", "default", "const",
}
SAMPLING_PARAMS = {"temperature", "top_p", "top_k", "thinking"}
API_URL = "https://api.anthropic.com/v1/messages"


# ---------------------------------------------------------------------------
# fixtures + fakes
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_real_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("QOPT_ANTHROPIC_API_KEY", raising=False)


def make_settings(**overrides) -> Settings:
    """Settings with a fake key.  ``anthropic_api_key`` has a validation alias
    (SPEC 8.5), so the init kwarg is the alias ``ANTHROPIC_API_KEY``."""
    values = {"anthropic_api_key": "sk-ant-test-not-a-real-key", "llm_fallbacks": True}
    values.update(overrides)
    key = values.pop("anthropic_api_key")
    if key is not None:
        values["ANTHROPIC_API_KEY"] = key
    return Settings(_env_file=None, **values)


def usage(inp=1200, out=300, cache_creation=None, cache_read=None):
    return SimpleNamespace(
        input_tokens=inp,
        output_tokens=out,
        cache_creation_input_tokens=cache_creation,
        cache_read_input_tokens=cache_read,
    )


def tool_use_response(tool_input, *, tool_use_id="toolu_01", stop_reason="tool_use", **usage_kw):
    block = SimpleNamespace(type="tool_use", id=tool_use_id, name=TOOL_NAME, input=tool_input)
    return SimpleNamespace(
        id="msg_01",
        model="claude-opus-5",
        role="assistant",
        stop_reason=stop_reason,
        stop_details=None,
        content=[block],
        usage=usage(**usage_kw),
    )


def refusal_response(category="cyber"):
    return SimpleNamespace(
        id="msg_refused",
        stop_reason="refusal",
        stop_details=SimpleNamespace(type="refusal", category=category, explanation=None),
        content=[],
        usage=usage(0, 0),
    )


class FakeMessages:
    """Stands in for ``client.messages`` (and ``client.beta.messages``)."""

    def __init__(self, responses=(), *, reject_fallback_kwargs=False, raise_exc=None):
        self.calls: list[dict[str, Any]] = []
        self._responses = list(responses)
        self.reject_fallback_kwargs = reject_fallback_kwargs
        self.raise_exc = raise_exc

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.raise_exc is not None:
            raise self.raise_exc
        if self.reject_fallback_kwargs and ("betas" in kwargs or "fallbacks" in kwargs):
            raise TypeError("create() got an unexpected keyword argument 'betas'")
        if not self._responses:
            raise AssertionError("fake client received more calls than canned responses")
        return self._responses.pop(0)


class FakeClient:
    """A client exposing only ``messages.create`` (no beta namespace)."""

    def __init__(self, responses=(), **kw):
        self.messages = FakeMessages(responses, **kw)


class FakeBetaClient:
    """A client with both ``messages.create`` and ``beta.messages.create``."""

    def __init__(self, beta_responses=(), plain_responses=(), **beta_kw):
        self.messages = FakeMessages(plain_responses)
        self.beta = SimpleNamespace(messages=FakeMessages(beta_responses, **beta_kw))


def wrapped(formulation: dict) -> dict:
    return {"formulation": copy.deepcopy(formulation)}


def knapsack_example() -> dict:
    return copy.deepcopy(REGISTRY["knapsack"].example_formulation)


def generic_formulation(*, dangling=False, penalty_hint=None) -> dict:
    return {
        "kind": "generic",
        "sense": "maximize",
        "variables": [
            {"name": "a", "meaning": "take project A"},
            {"name": "b", "meaning": "take project B"},
        ],
        "objective": {
            "linear": [
                {"var": "a", "coef": 3.0},
                {"var": "ghost" if dangling else "b", "coef": 2.0},
            ],
            "quadratic": [],
            "constant": 0.0,
        },
        "constraints": [
            {
                "label": "at_most_one",
                "type": "linear_le",
                "terms": [{"var": "a", "coef": 1.0}, {"var": "b", "coef": 1.0}],
                "group": None,
                "rhs": 1.0,
                "k": None,
                "penalty_hint": penalty_hint,
            }
        ],
        "decode_spec": {"shape": "selection"},
        "assumptions": ["projects are all-or-nothing"],
    }


def http_error(cls, status: int, message: str):
    body = {"error": {"type": "error", "message": message}}
    request = httpx.Request("POST", API_URL)
    response = httpx.Response(status, request=request, json=body)
    return cls(message, response=response, body=body)


def _schema_nodes(node, path="$"):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("properties", "$defs") and isinstance(value, dict):
                for name, sub in value.items():
                    yield from _schema_nodes(sub, f"{path}.{key}.{name}")
            else:
                yield from _schema_nodes(value, f"{path}.{key}")
        yield path, node
    elif isinstance(node, list):
        for i, item in enumerate(node):
            yield from _schema_nodes(item, f"{path}[{i}]")


def _resolve(schema, node):
    while "$ref" in node:
        ref = node["$ref"]
        assert ref.startswith("#/$defs/"), ref
        node = schema["$defs"][ref[len("#/$defs/"):]]
    return node


# ---------------------------------------------------------------------------
# 1. the strict tool
# ---------------------------------------------------------------------------


def test_emit_formulation_tool_is_strict_and_uses_only_supported_keywords():
    tool = build_emit_formulation_tool()
    assert tool["name"] == TOOL_NAME
    assert tool["strict"] is True
    assert tool["description"]
    schema = tool["input_schema"]
    assert tool == build_emit_formulation_tool()  # pure / deterministic

    # root is a closed object with the single required `formulation` property
    assert schema["type"] == "object"
    assert schema["required"] == ["formulation"]
    assert schema["additionalProperties"] is False
    union = schema["properties"]["formulation"]
    assert "oneOf" not in union and len(union["anyOf"]) == 6

    kinds = []
    for branch in union["anyOf"]:
        resolved = _resolve(schema, branch)
        kinds.append(resolved["properties"]["kind"]["enum"][0])
    assert sorted(kinds) == sorted(ALL_KINDS)

    offenders = []
    for path, node in _schema_nodes(schema):
        bad = sorted(set(node) & UNSUPPORTED_KEYWORDS)
        if bad:
            offenders.append(f"{path}: {bad}")
        if node.get("type") == "object":
            if node.get("additionalProperties") is not False:
                offenders.append(f"{path}: additionalProperties")
            if node.get("required") != list(node.get("properties", {})):
                offenders.append(f"{path}: required != properties")
        if "minItems" in node and node["minItems"] not in (0, 1):
            offenders.append(f"{path}: minItems={node['minItems']}")
        if "$ref" in node:
            _resolve(schema, node)  # every ref resolves
        if "anyOf" in node:
            assert "type" not in node, path  # combinator nodes carry no type
    assert offenders == [], "strict-tool contract violated:\n" + "\n".join(offenders)


def test_tool_schema_strips_what_the_raw_pydantic_schema_still_carries():
    raw = json.dumps(Formulation.model_json_schema())
    for keyword in ("oneOf", "discriminator", "pattern", "minimum", "exclusiveMinimum", "maxItems"):
        assert f'"{keyword}"' in raw, keyword  # the finding this test documents
    wire = json.dumps(build_emit_formulation_tool()["input_schema"])
    for keyword in UNSUPPORTED_KEYWORDS:
        assert f'"{keyword}"' not in wire, keyword
    # dropped constraints survive as prose hints, and $defs/$ref/title are kept
    assert "exclusiveMinimum: 0" in wire
    assert '"$defs"' in wire and '"$ref"' in wire and '"title"' in wire


# ---------------------------------------------------------------------------
# 2. prompt
# ---------------------------------------------------------------------------


def test_prompt_contains_every_registry_few_shot_and_cache_control():
    blocks = build_formulator_system_blocks()
    assert len(blocks) == 2
    for block in blocks:
        assert block["type"] == "text"
        assert block["cache_control"] == {"type": "ephemeral"}
    text = system_text(blocks)
    assert "binary" in text.lower() and "quadratic" in text.lower()
    assert "never invent" in text.lower()
    for template_id in TEMPLATE_IDS:
        template = REGISTRY[template_id]
        assert template.example_text in text, template_id
        example = json.dumps(template.example_formulation, sort_keys=True, separators=(", ", ": "))
        assert example in text, template_id
        assert f"(kind: {template_id})" in text
    # registry order is preserved
    positions = [text.index(f"(kind: {t})") for t in TEMPLATE_IDS]
    assert positions == sorted(positions)
    assert blocks == build_formulator_system_blocks()  # byte-stable (cache-friendly)


# --- external audit finding H-15: no unconditional audit-pass instruction ---

# The exact V1 sentence the external evaluation flagged: it told the model to
# describe EVERY non-optimal answer as having passed the feasibility audit,
# including answers the server had just labelled infeasible.
V1_UNCONDITIONAL = "otherwise describe it as a heuristic solution that passed the feasibility audit"


def test_explainer_prompt_has_no_unconditional_audit_pass_instruction():
    assert V1_UNCONDITIONAL not in EXPLAINER_SYSTEM_V1
    # every audit-pass mention is either a conditional permission or a ban
    for line in EXPLAINER_SYSTEM_V1.splitlines():
        if "passed the feasibility audit" not in line:
            continue
        assert any(
            marker in line
            for marker in ("is true", "unless the payload states it", "NEVER", "never")
        ), line
    assert "Never assert that an answer is feasible" in EXPLAINER_SYSTEM_V1
    assert "leave the claim out" in EXPLAINER_SYSTEM_V1


def test_explainer_prompt_keys_feasibility_on_the_payload_evidence():
    text = EXPLAINER_SYSTEM_V1
    # the permission is gated on the audited outcome the payload carries
    assert "`feasible` is true and `violations` is empty -> you may say" in text
    # the infeasible branch is spelled out, and forbids the audit-pass claim
    assert "`feasible` is false, or `violations` is not empty" in text
    assert "does NOT satisfy every constraint" in text
    assert "NEVER write that it passed the feasibility audit" in text
    assert "never call it feasible, valid, workable or optimal" in text
    # solver_feasible / baseline_feasible are named as NOT a claim about the answer
    assert "quality.solver_feasible" in text and "quality.baseline_feasible" in text
    assert "never a statement about the returned answer" in text
    # optimality stays pinned to the certificate
    assert 'only when `quality.certificate` is exactly "optimal"' in text
    # and the server-side notice must not be contradicted
    assert "do not contradict it" in text
    assert build_explainer_system_blocks()[0]["text"] == text


def test_explainer_prompt_and_template_renderer_agree_on_an_infeasible_answer():
    """The LLM path and the deterministic path must not contradict each other."""
    quality = {"certificate": "heuristic", "baseline_objective": 10.0, "gap_vs_baseline": 0.0}
    infeasible = " ".join(quality_sentences(quality, feasible=False))
    feasible = " ".join(quality_sentences(quality, feasible=True))
    assert "passed the feasibility audit" not in infeasible
    assert "NOT feasible" in infeasible
    assert "passed the feasibility audit" in feasible
    # the prompt grants the same claim under the same condition, and bans it
    # under the other one
    assert "`feasible` is true and `violations` is empty -> you may say" in EXPLAINER_SYSTEM_V1
    assert "NEVER write that it passed the feasibility audit" in EXPLAINER_SYSTEM_V1


def test_prompt_versions_record_the_change_honestly():
    # v1.1 taught the formulator prompt the `integer_variables` rules (bounded
    # quantities, bounds never restated as a constraint, the bit-width budget),
    # so the version it stamps on every formulation moved with it -- a
    # formulation produced before and after must be tellable apart.
    # V3 removed the per-template size ceilings and the instruction to shrink
    # oversized datasets to fit them.
    assert PROMPT_VERSION == "FORMULATOR_V3"
    # the explainer prompt changed earlier, and says so
    assert EXPLAINER_PROMPT_VERSION == "EXPLAINER_V2"
    # the rules the version bump is claiming are actually in the prompt
    from app.llm.prompts import FORMULATOR_SYSTEM_V1

    assert "`integer_variables`" in FORMULATOR_SYSTEM_V1
    assert "NEVER be restated as a constraint" in FORMULATOR_SYSTEM_V1


def test_formulator_prompt_never_tells_the_model_to_shrink_a_dataset():
    """The V2 prompt capped every template ("3 to 12 cities", "2 to 64 nodes",
    "tasks x n_slots <= 400") and told the model that anything larger should
    "emit the closest valid template instance and explain the reduction" -- i.e.
    drop part of the customer's data and answer a smaller question.  Problem
    size is QOPT_MAX_VARS alone now, and an over-size request is refused, not
    quietly shrunk."""
    from app.llm.prompts import FORMULATOR_SYSTEM_V1 as p

    for stale in ("3 to 12 cities", "1 to 64 items", "2 to 64 unique nodes",
                  "2 to 32 assets", "tasks x n_slots <= 400"):
        assert stale not in p, stale
    assert "explain the reduction" not in p
    assert "Use EVERY entity the customer gave you" in p
    assert "never drop, merge, sample or truncate" in p
    # the one cap the model still owns is the hand-built generic model
    assert "within 256 binary variables" in p


# ---------------------------------------------------------------------------
# 3. strict tool round trip + exact kwargs
# ---------------------------------------------------------------------------


def test_strict_tool_round_trip_and_exact_kwargs():
    fake = FakeClient([tool_use_response(wrapped(knapsack_example()), cache_creation=900, cache_read=50)])
    settings = make_settings(llm_fallbacks=False)
    outcome = formulate("Which shipments should the van load?", settings=settings, client=fake)

    assert isinstance(outcome, FormulationOutcome)
    assert outcome.source == "llm"
    assert outcome.prompt_version == PROMPT_VERSION
    assert outcome.kind == "knapsack"
    assert outcome.ir.problem_type == "knapsack"
    assert outcome.ir.provenance.source == "llm"
    assert outcome.ir.provenance.prompt_version == PROMPT_VERSION
    assert outcome.ir.sense == "minimize" and outcome.ir.original_sense == "maximize"
    assert "each shipment is either loaded whole or left behind" in outcome.assumptions
    assert outcome.assumptions == outcome.ir.assumptions
    # usage: input = input + cache_creation + cache_read
    assert outcome.usage == {"llm_input_tokens": 1200 + 900 + 50, "llm_output_tokens": 300}
    assert outcome.warnings == []

    assert len(fake.messages.calls) == 1
    kwargs = fake.messages.calls[0]
    assert set(kwargs) == {"model", "max_tokens", "system", "messages", "tools", "tool_choice"}
    assert kwargs["model"] == "claude-opus-5"
    assert kwargs["max_tokens"] == settings.llm_max_tokens_formulate == 8192
    assert kwargs["system"] == build_formulator_system_blocks()
    assert kwargs["messages"] == [{"role": "user", "content": "Which shipments should the van load?"}]
    assert kwargs["tools"] == [build_emit_formulation_tool()]
    assert kwargs["tool_choice"] == {"type": "tool", "name": TOOL_NAME}
    assert not (set(kwargs) & SAMPLING_PARAMS)
    assert "betas" not in kwargs and "fallbacks" not in kwargs


def test_bare_tool_input_is_tolerated_and_partial_data_is_sent():
    fake = FakeClient([tool_use_response(knapsack_example())])
    outcome = formulate(
        "Load the van.",
        {"capacity": 100},
        settings=make_settings(llm_fallbacks=False),
        client=fake,
    )
    assert outcome.kind == "knapsack"
    content = fake.messages.calls[0]["messages"][0]["content"]
    assert content.startswith("Load the van.")
    # the caller's dataset travels in the user turn, labelled as authoritative
    # and to be used verbatim (app/llm/formulator.py::_user_message)
    assert "dataset (authoritative" in content and "verbatim" in content
    assert '"capacity": 100' in content


def test_generic_formulation_round_trip():
    fake = FakeClient([tool_use_response(wrapped(generic_formulation()))])
    outcome = formulate("pick projects", settings=make_settings(llm_fallbacks=False), client=fake)
    assert outcome.kind == "generic"
    assert outcome.ir.problem_type == "generic"
    assert outcome.ir.original_sense == "maximize"
    assert outcome.ir.objective.linear[0].coef == -3.0  # normalized to minimize
    assert outcome.assumptions == ["projects are all-or-nothing"]


# ---------------------------------------------------------------------------
# 4. repair round
# ---------------------------------------------------------------------------

DANGLING_ISSUE = {
    "code": "DANGLING_VAR_REF",
    "path": "objective.linear[1].var",
    "message": "objective references undeclared variable 'ghost'",
}


def test_invalid_then_repair_then_valid():
    fake = FakeClient(
        [
            tool_use_response(wrapped(generic_formulation(dangling=True)), tool_use_id="toolu_bad", out=100),
            tool_use_response(wrapped(generic_formulation()), tool_use_id="toolu_ok", out=120),
        ]
    )
    outcome = formulate("pick projects", settings=make_settings(llm_fallbacks=False), client=fake)
    assert outcome.kind == "generic"
    assert outcome.usage == {"llm_input_tokens": 2400, "llm_output_tokens": 220}
    assert any("repair" in w for w in outcome.warnings)

    assert len(fake.messages.calls) == 2
    first, second = fake.messages.calls
    assert first["messages"] == [{"role": "user", "content": "pick projects"}]
    assert second["tool_choice"] == first["tool_choice"]
    assert second["tools"] == first["tools"]
    assert not (set(second) & SAMPLING_PARAMS)

    msgs = second["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    replayed = msgs[1]["content"][0]
    assert replayed["type"] == "tool_use" and replayed["id"] == "toolu_bad"
    assert replayed["name"] == TOOL_NAME
    assert replayed["input"] == wrapped(generic_formulation(dangling=True))
    result = msgs[2]["content"][0]
    assert result["type"] == "tool_result"
    assert result["tool_use_id"] == "toolu_bad"
    assert result["is_error"] is True
    body = json.loads(result["content"])
    assert body["errors"] == [DANGLING_ISSUE]


def test_pydantic_level_errors_are_translated_to_schema_error_issues():
    fake = FakeClient(
        [
            tool_use_response(wrapped(generic_formulation(penalty_hint=0)), tool_use_id="toolu_bad"),
            tool_use_response(wrapped(generic_formulation())),
        ]
    )
    outcome = formulate("pick projects", settings=make_settings(llm_fallbacks=False), client=fake)
    assert outcome.kind == "generic"
    body = json.loads(fake.messages.calls[1]["messages"][2]["content"][0]["content"])
    assert body["errors"] == [
        {
            "code": SCHEMA_ERROR,
            "path": "constraints[0].penalty_hint",
            "message": "Input should be greater than 0 (greater_than)",
        }
    ]


def test_second_failure_raises_formulation_invalid_with_the_list():
    fake = FakeClient(
        [
            tool_use_response(wrapped(generic_formulation(dangling=True)), tool_use_id="toolu_1"),
            tool_use_response(wrapped(generic_formulation(dangling=True)), tool_use_id="toolu_2"),
            tool_use_response(wrapped(generic_formulation())),  # must never be reached
        ]
    )
    with pytest.raises(FormulationInvalidError) as info:
        formulate("pick projects", settings=make_settings(llm_fallbacks=False), client=fake)
    exc = info.value
    assert exc.error_code == "FORMULATION_INVALID"
    assert exc.http_status == 422
    assert exc.stage == "formulating"
    assert exc.errors == [DANGLING_ISSUE]
    assert exc.problem_dict()["errors"] == exc.errors
    assert len(fake.messages.calls) == 2  # exactly ONE repair round
    assert exc.usage == {"llm_input_tokens": 2400, "llm_output_tokens": 600}


def test_schema_failure_twice_carries_schema_error_list():
    bad = {"formulation": {"kind": "knapsack", "data": {"items": [], "capacity": 5}, "assumptions": []}}
    fake = FakeClient([tool_use_response(bad), tool_use_response(bad)])
    with pytest.raises(FormulationInvalidError) as info:
        formulate("pack", settings=make_settings(llm_fallbacks=False), client=fake)
    codes = {e["code"] for e in info.value.errors}
    assert codes == {SCHEMA_ERROR}
    assert any(e["path"] == "data.items" for e in info.value.errors)


# ---------------------------------------------------------------------------
# 5. refusal, truncation, typed exception chain
# ---------------------------------------------------------------------------


def test_refusal_stop_reason_maps_to_llm_error():
    fake = FakeClient([refusal_response("cyber")])
    with pytest.raises(FormulationLlmError) as info:
        formulate("do the thing", settings=make_settings(llm_fallbacks=False), client=fake)
    exc = info.value
    assert exc.error_code == "FORMULATION_LLM_ERROR"
    assert exc.http_status == 503
    assert exc.stage == "formulating"
    assert "problem_type + data" in exc.detail and "retry" in exc.detail.lower()
    assert exc.details["llm_error"] == "refusal"
    assert exc.details["refusal_category"] == "cyber"
    assert exc.usage == {"llm_input_tokens": 0, "llm_output_tokens": 0}


def test_max_tokens_without_tool_use_is_llm_error():
    truncated = SimpleNamespace(
        stop_reason="max_tokens",
        stop_details=None,
        content=[SimpleNamespace(type="text", text="...")],
        usage=usage(),
    )
    fake = FakeClient([truncated])
    with pytest.raises(FormulationLlmError) as info:
        formulate("x", settings=make_settings(llm_fallbacks=False), client=fake)
    assert info.value.details["llm_error"] == "max_tokens"


def _connection_error():
    return anthropic.APIConnectionError(request=httpx.Request("POST", API_URL))


def _timeout_error():
    return anthropic.APITimeoutError(request=httpx.Request("POST", API_URL))


@pytest.mark.parametrize(
    "make_exc, kind",
    [
        (lambda: http_error(anthropic.RateLimitError, 429, "rate limited"), "rate_limited"),
        (lambda: http_error(anthropic.InternalServerError, 500, "boom"), "api_status"),
        (lambda: http_error(anthropic.OverloadedError, 529, "overloaded"), "api_status"),
        (_connection_error, "connection"),
        (_timeout_error, "connection"),
    ],
)
def test_typed_sdk_exceptions_map_to_customer_readable_llm_error(make_exc, kind):
    fake = FakeClient(raise_exc=make_exc())
    with pytest.raises(FormulationLlmError) as info:
        formulate("x", settings=make_settings(llm_fallbacks=False), client=fake)
    err = info.value
    assert err.error_code == "FORMULATION_LLM_ERROR"
    assert err.details["llm_error"] == kind
    assert "retry" in err.detail.lower() and "problem_type + data" in err.detail
    assert isinstance(err.__cause__, anthropic.APIError)
    body = err.problem_dict("req-1")
    assert "Traceback" not in json.dumps(body)


def test_non_sdk_exceptions_propagate_untouched():
    fake = FakeClient(raise_exc=RuntimeError("fake bug"))
    with pytest.raises(RuntimeError):
        formulate("x", settings=make_settings(llm_fallbacks=False), client=fake)


# ---------------------------------------------------------------------------
# 6. server-side fallbacks: tried first, dropped on rejection
# ---------------------------------------------------------------------------


def test_fallback_kwargs_tried_then_dropped_when_the_client_rejects_them():
    fake = FakeClient([tool_use_response(wrapped(knapsack_example()))], reject_fallback_kwargs=True)
    llm = LlmClient(make_settings(llm_fallbacks=True), client=fake)
    outcome = formulate("load the van", settings=llm.settings, client=llm)
    assert outcome.kind == "knapsack"
    assert len(fake.messages.calls) == 2
    attempt, plain = fake.messages.calls
    assert attempt["betas"] == [FALLBACK_BETA] == ["server-side-fallback-2026-07-01"]
    assert attempt["fallbacks"] == FALLBACK_MODE == "default"
    assert "betas" not in plain and "fallbacks" not in plain
    assert {k: v for k, v in attempt.items() if k not in ("betas", "fallbacks")} == plain
    assert llm.fallbacks_supported is False
    # memoized: the next call goes straight to the plain path
    fake.messages._responses.append(tool_use_response(wrapped(knapsack_example())))
    formulate("load the van again", settings=llm.settings, client=llm)
    assert len(fake.messages.calls) == 3
    assert "betas" not in fake.messages.calls[2]


def test_fallback_kwargs_go_to_the_beta_resource_when_present():
    fake = FakeBetaClient(beta_responses=[tool_use_response(wrapped(knapsack_example()))])
    llm = LlmClient(make_settings(llm_fallbacks=True), client=fake)
    formulate("load the van", settings=llm.settings, client=llm)
    assert fake.messages.calls == []
    (call,) = fake.beta.messages.calls
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    assert set(call) == {
        "model", "max_tokens", "system", "messages", "tools", "tool_choice", "betas", "fallbacks",
    }
    assert not (set(call) & SAMPLING_PARAMS)
    assert llm.fallbacks_supported is True


def test_fallbacks_disabled_by_settings_never_sends_them():
    fake = FakeBetaClient(plain_responses=[tool_use_response(wrapped(knapsack_example()))])
    formulate("load the van", settings=make_settings(llm_fallbacks=False), client=fake)
    assert fake.beta.messages.calls == []
    (call,) = fake.messages.calls
    assert "betas" not in call and "fallbacks" not in call


def test_bad_request_on_the_fallback_attempt_falls_back_to_the_plain_call():
    rejection = http_error(
        anthropic.BadRequestError,
        400,
        "Unexpected value(s) for the anthropic-beta header: server-side-fallback-2026-07-01",
    )
    fake = FakeBetaClient(plain_responses=[tool_use_response(wrapped(knapsack_example()))], raise_exc=rejection)
    llm = LlmClient(make_settings(llm_fallbacks=True), client=fake)
    outcome = formulate("load the van", settings=llm.settings, client=llm)
    assert outcome.kind == "knapsack"
    assert len(fake.beta.messages.calls) == 1 and len(fake.messages.calls) == 1
    assert llm.fallbacks_supported is False  # the body named the beta -> memoized


def test_rate_limit_on_the_fallback_attempt_is_not_retried_plain():
    fake = FakeBetaClient(
        plain_responses=[tool_use_response(wrapped(knapsack_example()))],
        raise_exc=http_error(anthropic.RateLimitError, 429, "slow down"),
    )
    with pytest.raises(FormulationLlmError) as info:
        formulate("load the van", settings=make_settings(llm_fallbacks=True), client=fake)
    assert info.value.details["llm_error"] == "rate_limited"
    assert fake.messages.calls == []  # no second request on a 429


# ---------------------------------------------------------------------------
# 7. availability, fast path, lowering
# ---------------------------------------------------------------------------


def test_no_key_and_no_client_raises_no_llm_available():
    with pytest.raises(NoLlmAvailableError) as info:
        formulate("route the van", settings=make_settings(anthropic_api_key=None))
    assert info.value.error_code == "NO_LLM_AVAILABLE"
    assert info.value.details["supported_types"] == list(TEMPLATE_IDS)
    assert "problem_type + data" in info.value.detail
    assert LlmClient(make_settings(anthropic_api_key=None)).is_available() is False
    assert LlmClient(make_settings()).is_available() is True


def test_empty_problem_text_is_rejected_before_any_call():
    fake = FakeClient([])
    with pytest.raises(QoptError) as info:
        formulate("   ", settings=make_settings(llm_fallbacks=False), client=fake)
    assert info.value.error_code == "VALIDATION_ERROR"
    assert fake.messages.calls == []


@pytest.mark.parametrize("template_id", list(TEMPLATE_IDS))
def test_formulate_from_template_is_the_zero_token_path(template_id):
    data = REGISTRY[template_id].example_formulation["data"]
    outcome = formulate_from_template(template_id, data)
    assert outcome.source == "template"
    assert outcome.prompt_version is None
    assert outcome.usage == {"llm_input_tokens": 0, "llm_output_tokens": 0}
    assert outcome.ir.problem_type == template_id
    assert outcome.ir.provenance.source == "template"
    assert outcome.ir.sense == "minimize"


def test_formulate_from_template_reports_schema_errors_and_unknown_types():
    with pytest.raises(FormulationInvalidError) as info:
        formulate_from_template("knapsack", {"items": [], "capacity": 1})
    assert info.value.errors and all(e["code"] == SCHEMA_ERROR for e in info.value.errors)
    with pytest.raises(QoptError) as info2:
        formulate_from_template("bin_packing", {})
    assert info2.value.error_code == "VALIDATION_ERROR"


def test_lower_formulation_sets_provenance_and_merges_assumptions():
    formulation = parse_formulation(wrapped(knapsack_example()))
    ir = lower_formulation(formulation, source="offline", prompt_version=None)
    assert ir.provenance.source == "offline" and ir.provenance.prompt_version is None
    template_ir = REGISTRY["knapsack"].build_ir(formulation.data)
    # the formulation's own assumptions come first, the template's follow, no duplicates
    assert ir.assumptions[: len(formulation.assumptions)] == list(formulation.assumptions)
    for assumption in template_ir.assumptions:
        assert assumption in ir.assumptions
    assert len(ir.assumptions) == len(set(ir.assumptions))
    assert ir.sense == "minimize" and ir.original_sense == "maximize"
