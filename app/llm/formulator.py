"""Stage 2 FORMULATE — the strict-tool LLM path, the template fast path and
the shared lowering step (SPEC section 3 stage 2, 4.2, 4.3).

* ``build_emit_formulation_tool()`` — the ``emit_formulation`` strict tool.
  Its ``input_schema`` is derived from ``Formulation.model_json_schema()``
  and then made strict-tool-safe HERE (never in ``app/ir``):

  - the root is wrapped as ``{"type": "object", "properties": {"formulation":
    <union>}, "required": ["formulation"], "additionalProperties": false}``
    because the SDK's ``ToolParam.input_schema`` typed form requires a root
    ``type: "object"`` (a bare ``oneOf`` root is not an object schema);
  - ``oneOf`` becomes ``anyOf`` (the supported combinator), the OpenAPI-only
    ``discriminator`` block is dropped, ``const`` becomes a one-value ``enum``;
  - keywords the API's structured-output grammar does not support
    (``minimum``, ``exclusiveMinimum``, ``maximum``, ``multipleOf``,
    ``minLength``, ``maxLength``, ``pattern``, ``maxItems``, ``minItems`` > 1,
    ``default``) are removed from the wire schema and folded into the node's
    ``description`` as a prose hint — the same policy the SDK's own
    ``lib/_parse/_transform.py`` applies to ``output_format`` schemas.  Every
    removed constraint is still enforced by pydantic when the response is
    validated, and a violation feeds the repair loop as ``SCHEMA_ERROR``.

* ``formulate()`` — one forced strict-tool call, pydantic parse, template
  lowering / generic ``to_ir``, ``validate_ir``; on failure exactly ONE repair
  round (assistant ``tool_use`` turn + user ``tool_result`` with
  ``is_error: true`` carrying ``[{code, path, message}]``); a second failure
  raises ``FormulationInvalidError`` with the list.

* ``formulate_from_template()`` — the zero-token fast path.
* ``lower_formulation()`` — shared by the LLM, template and offline paths.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings
from app.errors import (
    FormulationInvalidError,
    NoLlmAvailableError,
    QoptError,
    ValidationApiError,
)
from app.ir.model import IR, Formulation, Provenance
from app.ir.validate import validate_ir
from app.llm.client import (
    LlmClient,
    add_usage,
    assistant_turn_from_response,
    find_tool_use,
    zero_usage,
)
from app.llm.prompts import PROMPT_VERSION, build_formulator_system_blocks
from app.templates.registry import TEMPLATE_IDS, get_template

TOOL_NAME = "emit_formulation"
TOOL_DESCRIPTION = (
    "Emit the structured optimization formulation for the user's problem. "
    "Prefer a template kind (tsp, knapsack, maxcut, portfolio, scheduling) with "
    "the data extracted from the text; use kind 'generic' (a full binary "
    "quadratic model) only when no template fits."
)
UNION_DESCRIPTION = (
    "The formulation: either one template instance (kind tsp | knapsack | "
    "maxcut | portfolio | scheduling with that template's data) or a generic "
    "binary quadratic model (kind generic)."
)

#: Issue code for failures caught by pydantic before the semantic lint runs.
SCHEMA_ERROR = "SCHEMA_ERROR"

MAX_REPAIR_ROUNDS = 1

Source = Literal["llm", "template", "offline"]

_UNION_TAGS = tuple(TEMPLATE_IDS) + ("generic",)


# ---------------------------------------------------------------------------
# outcome
# ---------------------------------------------------------------------------


@dataclass
class FormulationOutcome:
    """What every formulation route returns to the pipeline."""

    formulation: Any  # typed Formulation.root instance (KnapsackFormulation, ...)
    ir: IR  # validated + sense-normalized
    source: Source
    prompt_version: Optional[str]
    assumptions: list[str] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=zero_usage)
    warnings: list[str] = field(default_factory=list)

    @property
    def kind(self) -> str:
        return str(getattr(self.formulation, "kind", self.ir.problem_type))


# ---------------------------------------------------------------------------
# strict tool schema
# ---------------------------------------------------------------------------

_SUPPORTED_STRING_FORMATS = {
    "date-time", "time", "date", "duration", "email", "hostname", "uri",
    "ipv4", "ipv6", "uuid",
}


def _strict_node(node: Any) -> Any:
    """Rewrite one JSON-schema node into the strict-tool vocabulary.
    Mirrors the SDK's ``transform_schema`` policy (see module docstring)."""
    if not isinstance(node, dict):
        return node
    src = dict(node)
    out: dict[str, Any] = {}

    defs = src.pop("$defs", None)
    if defs is not None:
        out["$defs"] = {name: _strict_node(sub) for name, sub in defs.items()}

    ref = src.pop("$ref", None)
    if ref is not None:
        out["$ref"] = ref
        return out

    src.pop("discriminator", None)  # OpenAPI-only; not a validation keyword
    src.pop("default", None)  # strict tools always supply every field

    type_ = src.pop("type", None)
    combinator_seen = False
    for comb in ("anyOf", "oneOf", "allOf"):
        variants = src.pop(comb, None)
        if isinstance(variants, list):
            key = "allOf" if comb == "allOf" else "anyOf"
            out.setdefault(key, []).extend(_strict_node(v) for v in variants)
            combinator_seen = True
    if not combinator_seen:
        if type_ is None:
            raise ValueError("schema node needs a 'type' or a combinator")
        out["type"] = type_

    enum = src.pop("enum", None)
    if isinstance(enum, list):
        out["enum"] = enum
    if "const" in src:
        const = src.pop("const")
        out.setdefault("enum", [const])

    for key in ("description", "title"):
        if key in src:
            out[key] = src.pop(key)

    if type_ == "object":
        props = src.pop("properties", {}) or {}
        out["properties"] = {k: _strict_node(v) for k, v in props.items()}
        src.pop("additionalProperties", None)
        src.pop("required", None)
        out["additionalProperties"] = False
        out["required"] = list(out["properties"].keys())
    elif type_ == "string":
        fmt = src.pop("format", None)
        if fmt in _SUPPORTED_STRING_FORMATS:
            out["format"] = fmt
        elif fmt:
            src["format"] = fmt
    elif type_ == "array":
        items = src.pop("items", None)
        if items is not None:
            out["items"] = _strict_node(items)
        min_items = src.pop("minItems", None)
        if min_items in (0, 1):
            out["minItems"] = min_items
        elif min_items is not None:
            src["minItems"] = min_items

    if src:  # unsupported constraints -> prose hint the model can follow
        hint = "{" + ", ".join(f"{k}: {v}" for k, v in src.items()) + "}"
        desc = out.get("description")
        out["description"] = f"{desc}\n\n{hint}" if desc else hint
    return out


def build_emit_formulation_tool() -> dict[str, Any]:
    """The ``emit_formulation`` strict tool (pure; safe to call per request)."""
    schema = Formulation.model_json_schema()
    defs = schema.pop("$defs", {}) or {}
    union = _strict_node(schema)
    union["description"] = UNION_DESCRIPTION
    input_schema: dict[str, Any] = {
        "type": "object",
        "description": "Container for the single formulation object.",
        "properties": {"formulation": union},
        "required": ["formulation"],
        "additionalProperties": False,
        "$defs": {name: _strict_node(sub) for name, sub in defs.items()},
    }
    return {
        "name": TOOL_NAME,
        "description": TOOL_DESCRIPTION,
        "strict": True,
        "input_schema": input_schema,
    }


# ---------------------------------------------------------------------------
# parsing + lowering
# ---------------------------------------------------------------------------


def _dotted(loc: tuple) -> str:
    parts: list[str] = []
    for i, seg in enumerate(loc):
        if isinstance(seg, int):
            parts.append(f"[{seg}]")
        elif i == 0 and seg in _UNION_TAGS:
            continue  # the discriminated-union member tag is not a field
        else:
            parts.append(("." if parts else "") + str(seg))
    return "".join(parts) or "(root)"


def pydantic_errors_to_issues(exc: ValidationError) -> list[dict[str, str]]:
    """``pydantic.ValidationError`` -> the ``[{code, path, message}]`` shape."""
    issues: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for err in exc.errors(include_url=False):
        path = _dotted(tuple(err.get("loc", ())))
        msg = str(err.get("msg", "invalid value"))
        typ = err.get("type")
        message = f"{msg} ({typ})" if typ else msg
        key = (path, message)
        if key in seen:
            continue
        seen.add(key)
        issues.append({"code": SCHEMA_ERROR, "path": path, "message": message})
    return issues


def parse_formulation(tool_input: dict[str, Any]) -> Any:
    """Validate a tool input (wrapped ``{"formulation": ...}`` or bare) with
    the SAME pydantic models that generated the schema.  Returns the typed
    ``.root`` instance; raises ``FormulationInvalidError`` (SCHEMA_ERROR list)."""
    payload: Any = tool_input
    if isinstance(tool_input, dict) and isinstance(tool_input.get("formulation"), dict):
        payload = tool_input["formulation"]
    try:
        return Formulation.model_validate(payload).root
    except ValidationError as exc:
        issues = pydantic_errors_to_issues(exc)
        raise FormulationInvalidError(
            f"formulation failed schema validation with {len(issues)} issue(s)",
            stage="formulating",
            errors=issues,
        ) from None


def _merge_assumptions(first: list[str], second: list[str]) -> list[str]:
    merged: list[str] = []
    for item in list(first) + list(second):
        if item not in merged:
            merged.append(item)
    return merged


def lower_formulation(
    formulation: Any, *, source: Source, prompt_version: Optional[str]
) -> IR:
    """Template kinds -> ``template.build_ir(data)``; generic -> ``to_ir``;
    then provenance + merged assumptions, then ``validate_ir``."""
    kind = getattr(formulation, "kind", None)
    own = list(getattr(formulation, "assumptions", []) or [])
    if kind in TEMPLATE_IDS:
        ir = get_template(kind).build_ir(formulation.data)
    elif kind == "generic":
        ir = formulation.to_ir(source, prompt_version)
    else:  # pragma: no cover — the union cannot produce another kind
        raise FormulationInvalidError(
            f"unknown formulation kind {kind!r}",
            stage="formulating",
            errors=[{"code": SCHEMA_ERROR, "path": "kind", "message": f"unknown kind {kind!r}"}],
        )
    ir = ir.model_copy(
        update={
            "provenance": Provenance(source=source, prompt_version=prompt_version),
            "assumptions": _merge_assumptions(own, ir.assumptions),
        }
    )
    return validate_ir(ir)


# ---------------------------------------------------------------------------
# fast path
# ---------------------------------------------------------------------------


def formulate_from_template(problem_type: str, data: Any) -> FormulationOutcome:
    """Zero-token production path: ``problem_type`` + ``data``."""
    get_template(problem_type)  # unknown ids raise the typed 422
    if isinstance(data, BaseModel):
        data = data.model_dump()
    if not isinstance(data, dict):
        raise ValidationApiError(
            "data must be a JSON object matching the template's data schema",
            stage="formulating",
            details={"template_id": problem_type},
        )
    formulation = parse_formulation(
        {"kind": problem_type, "data": data, "assumptions": []}
    )
    ir = lower_formulation(formulation, source="template", prompt_version=None)
    return FormulationOutcome(
        formulation=formulation,
        ir=ir,
        source="template",
        prompt_version=None,
        assumptions=list(ir.assumptions),
        usage=zero_usage(),
        warnings=[],
    )


# ---------------------------------------------------------------------------
# LLM path
# ---------------------------------------------------------------------------


def _user_message(problem_text: str, partial_data: Optional[dict[str, Any]]) -> str:
    text = problem_text.strip()
    if partial_data:
        text += (
            "\n\ndataset (authoritative; these are the customer's own numbers - use "
            "them verbatim and do not invent, round, rescale, reorder or drop any "
            "value, and do not add entries that are not here):\n"
            + json.dumps(partial_data, sort_keys=True, default=str)
        )
    return text


def _block_id(block: Any) -> Optional[str]:
    if block is None:
        return None
    if isinstance(block, dict):
        return block.get("id")
    return getattr(block, "id", None)


def _tool_result_turn(tool_use_id: str, issues: list[dict[str, str]]) -> dict[str, Any]:
    body = {
        "errors": issues,
        "instruction": (
            "The formulation was rejected. Fix exactly the issues listed "
            "(the path says where) and call emit_formulation again with the "
            "complete corrected formulation."
        ),
    }
    return {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "is_error": True,
                "content": json.dumps(body),
            }
        ],
    }


def _as_llm_client(client: Any, settings: Settings) -> LlmClient:
    if isinstance(client, LlmClient):
        return client
    return LlmClient(settings, client=client)


def formulate(
    problem_text: str,
    partial_data: Optional[dict[str, Any]] = None,
    *,
    settings: Optional[Settings] = None,
    client: Any = None,
) -> FormulationOutcome:
    """The LLM formulation path (SPEC 3 stage 2 route 2).

    ``client`` may be an ``LlmClient`` or a raw SDK-like object exposing
    ``messages.create`` (tests inject a fake).  Any ``QoptError`` raised
    carries the tokens consumed so far in ``.usage`` so failed jobs can still
    be metered.
    """
    settings = settings if settings is not None else get_settings()
    if not isinstance(problem_text, str) or not problem_text.strip():
        raise ValidationApiError(
            "problem_text is required for free-text formulation", stage="formulating"
        )
    llm = _as_llm_client(client, settings)
    if not llm.is_available():
        raise NoLlmAvailableError(
            "No ANTHROPIC_API_KEY is configured, so free-text formulation is "
            "unavailable; submit problem_type + data to use a template directly "
            "(zero LLM tokens), or use offline mode.",
            stage="formulating",
            details={"supported_types": list(TEMPLATE_IDS)},
        )

    tool = build_emit_formulation_tool()
    system_blocks = build_formulator_system_blocks()
    user_text = _user_message(problem_text, partial_data)
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_text}]
    total = zero_usage()
    warnings: list[str] = []

    for attempt in range(MAX_REPAIR_ROUNDS + 1):
        try:
            tool_input, usage, raw = llm.create_tool_call(
                system_blocks,
                user_text,
                tool,
                settings.llm_max_tokens_formulate,
                messages=messages,
                stage="formulating",
            )
        except QoptError as exc:
            exc.usage = dict(total)  # type: ignore[attr-defined]
            raise
        total = add_usage(total, usage)
        try:
            formulation = parse_formulation(tool_input)
            ir = lower_formulation(
                formulation, source="llm", prompt_version=PROMPT_VERSION
            )
        except FormulationInvalidError as exc:
            issues = list(exc.errors or [])
            if attempt >= MAX_REPAIR_ROUNDS:
                final = FormulationInvalidError(
                    "The formulation failed validation again after one repair "
                    f"round ({len(issues)} issue(s)); rephrase the problem or submit "
                    "problem_type + data.",
                    stage="formulating",
                    errors=issues,
                    details={"repair_rounds": MAX_REPAIR_ROUNDS},
                )
                final.usage = dict(total)  # type: ignore[attr-defined]
                raise final from None
            warnings.append(
                f"formulation failed validation ({len(issues)} issue(s)); "
                "one repair round was used"
            )
            block = find_tool_use(raw, TOOL_NAME)
            tool_use_id = str(_block_id(block) or "toolu_repair")
            messages = messages + [
                assistant_turn_from_response(raw),
                _tool_result_turn(tool_use_id, issues),
            ]
            continue
        return FormulationOutcome(
            formulation=formulation,
            ir=ir,
            source="llm",
            prompt_version=PROMPT_VERSION,
            assumptions=list(ir.assumptions),
            usage=total,
            warnings=warnings,
        )
    raise AssertionError("unreachable")  # pragma: no cover
