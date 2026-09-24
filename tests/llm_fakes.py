"""Shared fakes for the LLM path (no network, ever) and the prompt's own
worked example, for tests/test_formulator.py, tests/test_trace_*.py and
tests/test_traced_api.py.  Not collected by pytest (no ``test_`` prefix).

``prompt_example()`` reads the worked example straight out of
``FORMULATOR_SYSTEM_V4`` -- the customer text, the entity names and the
``emit_formulation`` input -- so a test built on it pins the prompt and the
server-side checks to each other: if either drifts, the example stops
passing.
"""

from __future__ import annotations

import copy
import json
import re
from types import SimpleNamespace
from typing import Any, Callable, Optional

import httpx

from app.config import Settings
from app.datasets.entities import build_entity_index
from app.llm.prompts import FORMULATOR_SYSTEM_V4
from app.llm.trace import TOOL_NAME
from app.llm.trace_checks import TraceContext, canonical_text

API_URL = "https://api.anthropic.com/v1/messages"


# ---------------------------------------------------------------------------
# settings + canned responses
# ---------------------------------------------------------------------------


def make_settings(**overrides: Any) -> Settings:
    """Settings with a fake key.  ``anthropic_api_key`` has a validation alias
    (SPEC 8.5), so the init kwarg is the alias ``ANTHROPIC_API_KEY``."""
    values: dict[str, Any] = {"anthropic_api_key": "sk-ant-test-not-a-real-key", "llm_fallbacks": True}
    values.update(overrides)
    key = values.pop("anthropic_api_key")
    if key is not None:
        values["ANTHROPIC_API_KEY"] = key
    return Settings(_env_file=None, **values)


def usage(inp: int = 1200, out: int = 300, cache_creation: Any = None, cache_read: Any = None) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=inp,
        output_tokens=out,
        cache_creation_input_tokens=cache_creation,
        cache_read_input_tokens=cache_read,
    )


def tool_use_response(tool_input: Any, *, tool_use_id: str = "toolu_01", stop_reason: str = "tool_use",
                      name: str = TOOL_NAME, **usage_kw: Any) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id=tool_use_id, name=name, input=tool_input)
    return SimpleNamespace(
        id="msg_01",
        model="claude-opus-5",
        role="assistant",
        stop_reason=stop_reason,
        stop_details=None,
        content=[block],
        usage=usage(**usage_kw),
    )


def text_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        id="msg_text",
        model="claude-opus-5",
        role="assistant",
        stop_reason="end_turn",
        stop_details=None,
        content=[SimpleNamespace(type="text", text=text)],
        usage=usage(11, 7),
    )


def refusal_response(category: str = "cyber") -> SimpleNamespace:
    return SimpleNamespace(
        id="msg_refused",
        stop_reason="refusal",
        stop_details=SimpleNamespace(type="refusal", category=category, explanation=None),
        content=[],
        usage=usage(0, 0),
    )


class FakeMessages:
    """Stands in for ``client.messages`` (and ``client.beta.messages``)."""

    def __init__(self, responses: Any = (), *, reject_fallback_kwargs: bool = False,
                 raise_exc: Optional[BaseException] = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._responses = list(responses)
        self.reject_fallback_kwargs = reject_fallback_kwargs
        self.raise_exc = raise_exc

    def create(self, **kwargs: Any) -> Any:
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

    def __init__(self, responses: Any = (), **kw: Any) -> None:
        self.messages = FakeMessages(responses, **kw)


class FakeBetaClient:
    """A client with both ``messages.create`` and ``beta.messages.create``."""

    def __init__(self, beta_responses: Any = (), plain_responses: Any = (), **beta_kw: Any) -> None:
        self.messages = FakeMessages(plain_responses)
        self.beta = SimpleNamespace(messages=FakeMessages(beta_responses, **beta_kw))


class RoutingMessages:
    """``messages.create`` for a whole app: a formulation call (``tools`` in
    the kwargs) gets the next canned trace, anything else (the explainer)
    gets plain text.  ``tool_calls`` counts every tool call.  ``by_tool``
    answers a call to another tool (``emit_assist``, ...) from its own
    source, named after the tool the call forces."""

    def __init__(self, traces: Callable[[], Any], prose: str = "The plan is ready.",
                 by_tool: Optional[dict[str, Callable[[], Any]]] = None) -> None:
        self._traces = traces
        self.prose = prose
        self.by_tool = dict(by_tool or {})
        self.calls: list[dict[str, Any]] = []

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if "tools" in c]

    def calls_to(self, name: str) -> list[dict[str, Any]]:
        return [c for c in self.tool_calls if c["tools"][0].get("name") == name]

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if "tools" in kwargs:
            name = str(kwargs["tools"][0].get("name"))
            source = self.by_tool.get(name)
            if source is not None:
                return tool_use_response(source(), tool_use_id=f"toolu_{len(self.calls)}", name=name)
            return tool_use_response(self._traces(), tool_use_id=f"toolu_{len(self.calls)}")
        return text_response(self.prose)


def http_error(cls: Any, status: int, message: str) -> Any:
    body = {"error": {"type": "error", "message": message}}
    request = httpx.Request("POST", API_URL)
    response = httpx.Response(status, request=request, json=body)
    return cls(message, response=response, body=body)


# ---------------------------------------------------------------------------
# schema walking
# ---------------------------------------------------------------------------


def schema_nodes(node: Any, path: str = "$"):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("properties", "$defs") and isinstance(value, dict):
                for name, sub in value.items():
                    yield from schema_nodes(sub, f"{path}.{key}.{name}")
            else:
                yield from schema_nodes(value, f"{path}.{key}")
        yield path, node
    elif isinstance(node, list):
        for i, item in enumerate(node):
            yield from schema_nodes(item, f"{path}[{i}]")


def resolve_ref(schema: dict, node: dict) -> dict:
    while "$ref" in node:
        ref = node["$ref"]
        assert ref.startswith("#/$defs/"), ref
        node = schema["$defs"][ref[len("#/$defs/"):]]
    return node


# ---------------------------------------------------------------------------
# the prompt's worked example, and contexts to check traces against
# ---------------------------------------------------------------------------

#: weights and values for the example's five items (the prompt names them but
#: gives no figures; any positive numbers will do)
EXAMPLE_FIGURES = {
    "marine spare parts": (30, 400),
    "frozen prawns": (35, 550),
    "palm kernel samples": (25, 300),
    "batik textiles": (40, 650),
    "rubber gloves": (20, 250),
}


def prompt_example() -> tuple[str, list[dict[str, str]], dict[str, Any]]:
    """``(problem_text, rows, emit_formulation input)`` read out of the V4 prompt."""
    text = re.search(r"<problem_text>(.*?)</problem_text>", FORMULATOR_SYSTEM_V4).group(1)
    names_line = re.search(r"<entity_index>item: (.*?)</entity_index>", FORMULATOR_SYSTEM_V4).group(1)
    names = [n.strip() for n in names_line.split(",")]
    raw = FORMULATOR_SYSTEM_V4.split("emit_formulation input:\n", 1)[1].split("\n\nTwo more cases", 1)[0]
    trace = json.loads(raw)
    rows = [
        {"item": n, "weight_kg": str(EXAMPLE_FIGURES[n][0]), "value_rm": str(EXAMPLE_FIGURES[n][1])}
        for n in names
    ]
    return text, rows, trace


def example_csv() -> str:
    _text, rows, _trace = prompt_example()
    return "item,weight_kg,value_rm\n" + "".join(
        f"{r['item']},{r['weight_kg']},{r['value_rm']}\n" for r in rows
    )


def example_trace() -> dict[str, Any]:
    return copy.deepcopy(prompt_example()[2])


def make_ctx(
    text: str,
    rows: list[dict[str, Any]],
    columns: Optional[list[str]] = None,
    *,
    secondary: Optional[tuple[list[str], list[dict[str, Any]]]] = None,
    track_cap: int = 10_001,
    max_rows: int = 1_000_000,
) -> TraceContext:
    """A ``TraceContext`` built the way the service builds one."""
    cols = list(columns if columns is not None else (list(rows[0]) if rows else []))
    index = build_entity_index(iter(rows), cols, track_cap=track_cap, max_rows=max_rows)
    return TraceContext(
        text=canonical_text(text),
        columns=cols,
        index=index,
        sample_rows=list(rows[:5]),
        secondary_columns=list(secondary[0]) if secondary else None,
        secondary_n_rows=len(secondary[1]) if secondary else 0,
    )


def example_ctx() -> TraceContext:
    text, rows, _trace = prompt_example()
    return make_ctx(text, rows)
