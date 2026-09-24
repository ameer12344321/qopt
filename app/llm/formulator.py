"""Stage 2 FORMULATE — the traced LLM path, the template fast path and the
shared lowering step (SPEC section 3 stage 2, 4.2, 4.3).

* ``formulate_traced()`` — the formulation engine (FORMULATOR_V4): one forced
  call of the strict ``emit_formulation`` tool (``app/llm/trace.py``) with
  the customer's text and a summary of their uploaded table, then the
  server-side checks (``app/llm/trace_checks.py``); on failure exactly ONE
  repair round (assistant ``tool_use`` turn + user ``tool_result`` with
  ``is_error: true`` carrying ``[{code, path, message}]``); a second
  failure raises ``FormulationInvalidError`` with the list.  It returns the
  checked trace; ``app/services/traced.py`` lowers it.

* ``formulate_from_template()`` — the zero-token fast path.
* ``parse_formulation()`` / ``lower_formulation()`` — the typed template and
  generic formulations, shared by the template, generic, offline and traced
  paths.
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
from app.llm.prompts import (
    build_formulator_system_blocks,
    render_formulator_user_message,
)
from app.llm.trace import (
    TOOL_NAME,
    TracedFormulation,
    build_emit_formulation_tool,
    parse_trace,
)
from app.llm.trace_checks import TraceContext, check_trace
from app.templates.registry import TEMPLATE_IDS, get_template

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
    #: the traced route only: the ConfirmedTrace (JSON) and its review
    trace: Optional[dict[str, Any]] = None
    review: Optional[dict[str, Any]] = None
    #: the assisted route only: the ConfirmedAssist (JSON); its review is ``review``
    assist: Optional[dict[str, Any]] = None

    @property
    def kind(self) -> str:
        return str(getattr(self.formulation, "kind", self.ir.problem_type))


@dataclass
class TracedLlmResult:
    """What the formulation engine returned, after the checks passed."""

    trace: TracedFormulation
    usage: dict[str, int] = field(default_factory=zero_usage)
    warnings: list[str] = field(default_factory=list)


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


def _block_id(block: Any) -> Optional[str]:
    if block is None:
        return None
    if isinstance(block, dict):
        return block.get("id")
    return getattr(block, "id", None)


def _tool_result_turn(tool_use_id: str, issues: list[dict[str, str]],
                      tool_name: str = TOOL_NAME, what: str = "formulation") -> dict[str, Any]:
    body = {
        "errors": issues,
        "instruction": (
            f"The {what} was rejected. Fix exactly the issues listed "
            f"(the path says where) and call {tool_name} again with the "
            f"complete corrected {what}."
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


def formulate_traced(
    ctx: TraceContext,
    *,
    settings: Optional[Settings] = None,
    client: Any = None,
) -> TracedLlmResult:
    """The formulation engine (SPEC 3 stage 2, FORMULATOR_V4).

    ``ctx`` carries the customer's text (canonical form) and the uploaded
    table's columns, entity index and sample rows.  One forced strict-tool
    call; the answer is parsed and put through ``check_trace``; a rejected
    answer gets exactly one repair round.  ``client`` may be an ``LlmClient``
    or a raw SDK-like object exposing ``messages.create`` (tests inject a
    fake).  Any ``QoptError`` raised carries the tokens consumed so far in
    ``.usage`` so a failed formulation is still metered.
    """
    settings = settings if settings is not None else get_settings()
    if not isinstance(ctx.text, str) or not ctx.text.strip():
        raise ValidationApiError(
            "problem_text is required for free-text formulation", stage="formulating"
        )
    llm = _as_llm_client(client, settings)
    if not llm.is_available():
        raise NoLlmAvailableError(
            "No ANTHROPIC_API_KEY is configured, so the formulation engine cannot read "
            "free text here. Name the template and map the table's columns yourself "
            "(problem_type + data_ref.mapping), or submit problem_type + data "
            "(zero LLM tokens).",
            stage="formulating",
            details={"supported_types": list(TEMPLATE_IDS)},
        )

    tool = build_emit_formulation_tool()
    system_blocks = build_formulator_system_blocks()
    user_text = render_formulator_user_message(ctx)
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
            trace = parse_trace(tool_input)
            issues = check_trace(trace, ctx)
        except FormulationInvalidError as exc:
            issues = list(exc.errors or [])
        if not issues:
            return TracedLlmResult(trace=trace, usage=total, warnings=warnings)
        if attempt >= MAX_REPAIR_ROUNDS:
            final = FormulationInvalidError(
                "The formulation failed the checks again after one repair round "
                f"({len(issues)} issue(s)). Rephrase the request, or name the template "
                "and map the table's columns yourself.",
                stage="formulating",
                errors=issues,
                details={"repair_rounds": MAX_REPAIR_ROUNDS},
            )
            final.usage = dict(total)  # type: ignore[attr-defined]
            raise final from None
        warnings.append(
            f"formulation failed the checks ({len(issues)} issue(s)); "
            "one repair round was used"
        )
        block = find_tool_use(raw, TOOL_NAME)
        tool_use_id = str(_block_id(block) or "toolu_repair")
        messages = messages + [
            assistant_turn_from_response(raw),
            _tool_result_turn(tool_use_id, issues),
        ]
    raise AssertionError("unreachable")  # pragma: no cover
