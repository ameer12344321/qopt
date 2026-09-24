"""The assisted check's model call (ASSIST_V1).

One forced call of the strict ``emit_assist`` tool with the customer's text
and the data brief of the template they chose, then the server-side checks
(``app/llm/assist_checks.py``); on failure exactly ONE repair round (the
assistant ``tool_use`` turn plus a user ``tool_result`` with ``is_error:
true`` carrying ``[{code, path, message}]``); a second failure raises
``FormulationInvalidError`` with the list.  The same shape as the
formulation engine (``app/llm/formulator.py``); every ``QoptError`` raised
carries the tokens used so far in ``.usage``, so a failed check is metered.

The call has its own timeout (``settings.assist_timeout_s``): the console
runs it in the background (``POST /v1/formulations``), where no proxy cuts
the request, and a check that times out fails with FORMULATION_LLM_ERROR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from app.config import Settings, get_settings
from app.errors import FormulationInvalidError, NoLlmAvailableError, QoptError
from app.llm.assist import TOOL_NAME, AssistCheck, build_emit_assist_tool, parse_assist
from app.llm.assist_brief import AssistContext
from app.llm.assist_checks import check_assist
from app.llm.assist_prompts import build_assist_system_blocks, render_assist_user_message
from app.llm.client import (
    LlmClient,
    add_usage,
    assistant_turn_from_response,
    find_tool_use,
    get_client,
    zero_usage,
)
from app.llm.formulator import MAX_REPAIR_ROUNDS, _block_id, _tool_result_turn
from app.observability import log_event


@dataclass
class AssistLlmResult:
    """What the model returned, after the checks passed."""

    check: AssistCheck
    usage: dict[str, int] = field(default_factory=zero_usage)
    warnings: list[str] = field(default_factory=list)


def _llm(client: Any, settings: Settings) -> LlmClient:
    if isinstance(client, LlmClient):
        return client
    if client is not None:
        return LlmClient(settings, client=client)
    # cached per settings object, so a fallback beta the API rejected once is
    # not retried on every check
    return get_client(settings)


def formulate_assist(
    ctx: AssistContext,
    *,
    settings: Optional[Settings] = None,
    client: Any = None,
    tenant_id: Optional[str] = None,
) -> AssistLlmResult:
    """Read ``ctx.text`` against ``ctx``'s data; return the checked answer."""
    settings = settings if settings is not None else get_settings()
    llm = _llm(client, settings)
    if not llm.is_available():
        raise NoLlmAvailableError(
            "No ANTHROPIC_API_KEY is configured, so the language model cannot check the text "
            "against the data here. Send the request without options.assist to build the model "
            "from the data alone.",
            stage="formulating",
        )
    tool = build_emit_assist_tool()
    system_blocks = build_assist_system_blocks()
    user_text = render_assist_user_message(ctx)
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
                timeout_s=settings.assist_timeout_s,
            )
        except QoptError as exc:
            exc.usage = dict(total)  # type: ignore[attr-defined]
            raise
        total = add_usage(total, usage)
        try:
            check = parse_assist(tool_input)
            issues = check_assist(check, ctx)
        except FormulationInvalidError as exc:
            issues = list(exc.errors or [])
        if not issues:
            return AssistLlmResult(check=check, usage=total, warnings=warnings)
        if attempt >= MAX_REPAIR_ROUNDS:
            final = FormulationInvalidError(
                "The language model's check failed the server's checks again after one repair "
                f"round ({len(issues)} issue(s)). Run the check again, rephrase the request, or "
                "switch the language model off to build the model from the data alone.",
                stage="formulating",
                errors=issues,
                details={"repair_rounds": MAX_REPAIR_ROUNDS},
            )
            final.usage = dict(total)  # type: ignore[attr-defined]
            raise final from None
        warnings.append(f"the check failed the server's checks ({len(issues)} issue(s)); one repair round was used")
        log_event("assist_repair_round", tenant_id=tenant_id, kind=ctx.kind, n_issues=len(issues),
                  codes=sorted({str(i.get("code")) for i in issues})[:12])
        block = find_tool_use(raw, TOOL_NAME)
        tool_use_id = str(_block_id(block) or "toolu_repair")
        messages = messages + [
            assistant_turn_from_response(raw),
            _tool_result_turn(tool_use_id, issues, tool_name=TOOL_NAME, what="check"),
        ]
    raise AssertionError("unreachable")  # pragma: no cover


__all__ = ["AssistLlmResult", "formulate_assist"]
