"""Anthropic client wrapper — the ONLY module in QOPT that imports ``anthropic``.

Everything here was checked against the installed SDK source (anthropic
0.124.0, ``site-packages/anthropic``), not recalled from memory:

* ``client.messages.create`` accepts ``model, max_tokens, system, messages,
  tools, tool_choice, ...`` — it does NOT accept ``betas`` or ``fallbacks``
  (its signature is explicit, so passing them raises ``TypeError``).
* ``client.beta.messages.create`` accepts ``betas: list[str]`` and
  ``fallbacks: Iterable[{model,...}] | Literal["default"]``; the beta name
  ``"server-side-fallback-2026-07-01"`` is in ``AnthropicBetaParam``.
* ``ToolParam`` carries ``strict: bool``; ``TextBlockParam`` carries
  ``cache_control: {"type": "ephemeral"}``; ``ToolChoiceToolParam`` is
  ``{"type": "tool", "name": ...}``.
* ``Message.stop_reason`` includes ``"refusal"``; ``Message.stop_details`` is
  ``RefusalStopDetails(category, explanation)``; ``Message.usage`` has
  ``input_tokens``, ``output_tokens``, ``cache_creation_input_tokens``,
  ``cache_read_input_tokens``.
* Exceptions: ``APIError`` > ``APIStatusError`` (``.status_code``,
  ``.request_id``, ``.body``) > ``RateLimitError`` / ``BadRequestError`` / ...;
  ``APIError`` > ``APIConnectionError`` > ``APITimeoutError`` (a sibling of
  ``APIStatusError``, not a subclass).
* ``anthropic.Anthropic(api_key=..., timeout=<seconds float>, max_retries=2)``;
  the SDK retries 408/409/429/5xx and connection errors ``max_retries`` times.

Design (SPEC section 4.3, 8.4, 8.5):

* lazy: ``anthropic`` is imported on first use, so offline mode never pays for it;
* every ``messages.create`` keyword set is assembled in ``_base_kwargs`` — no
  ``temperature`` / ``top_p`` / ``top_k`` / ``thinking`` (sampling params are
  rejected on Claude Opus 5; thinking is adaptive by default);
* server-side refusal fallbacks (``betas=[FALLBACK_BETA], fallbacks="default"``)
  are tried first on the beta resource when ``settings.llm_fallbacks`` is on;
  a ``TypeError`` (SDK surface without the params) or a ``BadRequestError``
  (API rejecting the beta) falls back to the plain call;
* ``stop_reason == "refusal"`` is guarded before any content is read;
* the typed exception chain ``RateLimitError -> APIStatusError ->
  APIConnectionError -> APIError`` maps to ``FormulationLlmError`` with a
  customer-readable message ("retry, or submit problem_type + data");
* ``response.usage`` is returned on every call as
  ``{"llm_input_tokens", "llm_output_tokens"}`` for metering.  Input tokens
  are the SDK-documented total ``input_tokens + cache_creation_input_tokens +
  cache_read_input_tokens``.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional, Union

from app.config import Settings, get_settings
from app.errors import FormulationLlmError, NoLlmAvailableError

_log = logging.getLogger("qopt.llm")

#: Beta flag + mode for server-side refusal fallbacks (SPEC 4.3).
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODE = "default"

#: The two metering keys (SPEC 8.4), exactly.
USAGE_KEYS = ("llm_input_tokens", "llm_output_tokens")

RETRY_HINT = (
    "Retry in a moment, or submit problem_type + data to use the zero-token "
    "template path."
)

_anthropic_module: Any = None


def _anthropic() -> Any:
    """Import the SDK lazily (offline mode never needs it)."""
    global _anthropic_module
    if _anthropic_module is None:
        import anthropic  # noqa: WPS433 — the only import of anthropic in QOPT

        _anthropic_module = anthropic
    return _anthropic_module


# ---------------------------------------------------------------------------
# usage helpers
# ---------------------------------------------------------------------------


def zero_usage() -> dict[str, int]:
    return {"llm_input_tokens": 0, "llm_output_tokens": 0}


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Attribute-or-key read that works for SDK models, dicts and fakes."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def usage_from_response(response: Any) -> dict[str, int]:
    """``{"llm_input_tokens", "llm_output_tokens"}`` from ``response.usage``."""
    usage = _get(response, "usage")
    inp = (
        _int(_get(usage, "input_tokens"))
        + _int(_get(usage, "cache_creation_input_tokens"))
        + _int(_get(usage, "cache_read_input_tokens"))
    )
    out = _int(_get(usage, "output_tokens"))
    return {"llm_input_tokens": inp, "llm_output_tokens": out}


def add_usage(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: _int(a.get(k)) + _int(b.get(k)) for k in USAGE_KEYS}


# ---------------------------------------------------------------------------
# response helpers (the only place that knows the SDK response shape)
# ---------------------------------------------------------------------------


def block_to_param(block: Any) -> dict[str, Any]:
    """Turn a response content block into a request content-block dict."""
    if isinstance(block, dict):
        return dict(block)
    dump = getattr(block, "model_dump", None)
    if callable(dump):
        return dump(mode="json", exclude_none=True)
    return {k: v for k, v in vars(block).items() if v is not None}


def assistant_turn_from_response(response: Any) -> dict[str, Any]:
    """The assistant turn to replay in a repair round: every block of the
    response (thinking blocks must accompany a replayed ``tool_use``), except
    ``fallback`` marker blocks, which only exist on the beta channel."""
    content = [
        block_to_param(b)
        for b in (_get(response, "content") or [])
        if _get(b, "type") != "fallback"
    ]
    return {"role": "assistant", "content": content}


def find_tool_use(response: Any, name: Optional[str] = None) -> Any:
    for block in _get(response, "content") or []:
        if _get(block, "type") == "tool_use" and (
            name is None or _get(block, "name") == name
        ):
            return block
    return None


def response_text(response: Any) -> str:
    parts = [
        str(_get(block, "text") or "")
        for block in (_get(response, "content") or [])
        if _get(block, "type") == "text"
    ]
    return "".join(parts)


# ---------------------------------------------------------------------------
# the client
# ---------------------------------------------------------------------------


class LlmClient:
    """Thin, lazily-constructed wrapper around ``anthropic.Anthropic``.

    ``client`` may be injected (tests pass a fake exposing ``messages.create``
    and optionally ``beta.messages.create``); otherwise the real SDK client
    is built on first use from ``settings``.
    """

    def __init__(self, settings: Optional[Settings] = None, client: Any = None) -> None:
        self._settings = settings if settings is not None else get_settings()
        self._client = client
        # None = unknown, True = accepted at least once, False = rejected
        self._fallbacks_supported: Optional[bool] = None

    # ---- basics ------------------------------------------------------------
    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def model(self) -> str:
        return self._settings.llm_model

    @property
    def fallbacks_supported(self) -> Optional[bool]:
        return self._fallbacks_supported

    def is_available(self) -> bool:
        """True when a call can be made: an injected client or a configured key."""
        return self._client is not None or bool(self._settings.anthropic_api_key)

    def _sdk(self) -> Any:
        if self._client is None:
            if not self._settings.anthropic_api_key:
                raise NoLlmAvailableError(
                    "No ANTHROPIC_API_KEY is configured (offline mode); submit "
                    "problem_type + data to use a template directly.",
                    stage="formulating",
                )
            anthropic = _anthropic()
            self._client = anthropic.Anthropic(
                api_key=self._settings.anthropic_api_key,
                timeout=float(self._settings.llm_timeout_s),
            )
        return self._client

    # ---- kwargs: assembled in exactly one place ----------------------------
    def _base_kwargs(
        self,
        system_blocks: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        max_tokens: int,
    ) -> dict[str, Any]:
        # Deliberately absent: temperature, top_p, top_k (400 on Opus 5) and
        # thinking (adaptive by default; omitted per SPEC 4.3).
        return {
            "model": self.model,
            "max_tokens": int(max_tokens),
            "system": list(system_blocks),
            "messages": list(messages),
        }

    # ---- public call helpers ------------------------------------------------
    def create_tool_call(
        self,
        system_blocks: list[dict[str, Any]],
        user_content: Union[str, list[dict[str, Any]]],
        tool: dict[str, Any],
        max_tokens: int,
        *,
        messages: Optional[list[dict[str, Any]]] = None,
        stage: str = "formulating",
        timeout_s: Optional[float] = None,
    ) -> tuple[dict[str, Any], dict[str, int], Any]:
        """One forced strict-tool call.  Returns ``(tool_input, usage, raw)``.

        ``messages`` (a full role/content list) overrides ``user_content`` —
        the repair round passes the assistant ``tool_use`` turn plus the
        ``tool_result`` turn that way.  ``timeout_s`` overrides the client's
        timeout for this request only (the SDK's per-request ``timeout``); it
        is sent only when given, so every other call's keywords are unchanged.
        """
        if messages is None:
            messages = [{"role": "user", "content": user_content}]
        kwargs = self._base_kwargs(system_blocks, messages, max_tokens)
        kwargs["tools"] = [tool]
        kwargs["tool_choice"] = {"type": "tool", "name": tool["name"]}
        if timeout_s is not None:
            kwargs["timeout"] = float(timeout_s)
        response = self._create(kwargs, stage)
        self._guard_refusal(response, stage)
        block = find_tool_use(response, tool["name"])
        if block is None:
            stop = _get(response, "stop_reason")
            if stop == "max_tokens":
                raise FormulationLlmError(
                    "The language model's formulation was cut off at the output "
                    "token limit. " + RETRY_HINT,
                    stage=stage,
                    details={"llm_error": "max_tokens"},
                )
            raise FormulationLlmError(
                "The language model did not return a formulation tool call. "
                + RETRY_HINT,
                stage=stage,
                details={"llm_error": "no_tool_use", "stop_reason": stop},
            )
        tool_input = _get(block, "input")
        if isinstance(tool_input, (str, bytes)):
            # Always parse tool inputs — never string-match serialized JSON.
            tool_input = json.loads(tool_input)
        if not isinstance(tool_input, dict):
            raise FormulationLlmError(
                "The language model returned a malformed tool input. " + RETRY_HINT,
                stage=stage,
                details={"llm_error": "malformed_tool_input"},
            )
        return tool_input, usage_from_response(response), response

    def create_text(
        self,
        system_blocks: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        max_tokens: int,
        *,
        stage: str = "explaining",
    ) -> tuple[str, dict[str, int]]:
        """One plain-text call (no tools).  Returns ``(text, usage)``."""
        kwargs = self._base_kwargs(system_blocks, messages, max_tokens)
        response = self._create(kwargs, stage)
        self._guard_refusal(response, stage)
        return response_text(response), usage_from_response(response)

    # ---- internals -----------------------------------------------------------
    def _guard_refusal(self, response: Any, stage: str) -> None:
        if _get(response, "stop_reason") != "refusal":
            return
        category = _get(_get(response, "stop_details"), "category")
        suffix = f" (category: {category})" if category else ""
        raise FormulationLlmError(
            "The language model declined this request"
            + suffix
            + ". Rephrase the problem and retry, or submit problem_type + data "
            "to use the zero-token template path.",
            stage=stage,
            details={"llm_error": "refusal", "refusal_category": category},
        )

    def _create(self, kwargs: dict[str, Any], stage: str) -> Any:
        client = self._sdk()
        if self._settings.llm_fallbacks and self._fallbacks_supported is not False:
            try:
                response = self._create_with_fallbacks(client, kwargs)
                self._fallbacks_supported = True
                return response
            except TypeError as exc:
                # SDK surface without betas/fallbacks (or a fake rejecting them).
                self._fallbacks_supported = False
                _log.info("llm fallbacks unavailable in this SDK (%s); plain call", exc)
            except Exception as exc:  # noqa: BLE001 — classified below
                if self._is_bad_request(exc):
                    # SPEC 4.3: any API rejection falls back to the plain call.
                    if self._mentions_fallbacks(exc):
                        self._fallbacks_supported = False
                    _log.warning(
                        "llm fallbacks rejected by the API (%s); retrying plain",
                        getattr(exc, "message", exc),
                    )
                else:
                    mapped = self._map_exception(exc, stage)
                    if mapped is exc:
                        raise
                    raise mapped from exc
        try:
            return client.messages.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 — classified below
            mapped = self._map_exception(exc, stage)
            if mapped is exc:
                raise
            raise mapped from exc

    @staticmethod
    def _create_with_fallbacks(client: Any, kwargs: dict[str, Any]) -> Any:
        """``betas`` / ``fallbacks`` live on the beta resource in the real SDK;
        a client without one (older SDK, fake) gets them on ``messages`` and
        signals unsupported with ``TypeError``."""
        beta = getattr(client, "beta", None)
        resource = getattr(beta, "messages", None) if beta is not None else None
        if resource is None or not callable(getattr(resource, "create", None)):
            resource = client.messages
        return resource.create(**kwargs, betas=[FALLBACK_BETA], fallbacks=FALLBACK_MODE)

    @staticmethod
    def _exc_class(name: str) -> Any:
        try:
            return getattr(_anthropic(), name, None)
        except ImportError:  # pragma: no cover — SDK is a hard dependency
            return None

    def _is_bad_request(self, exc: BaseException) -> bool:
        cls = self._exc_class("BadRequestError")
        return cls is not None and isinstance(exc, cls)

    @staticmethod
    def _mentions_fallbacks(exc: BaseException) -> bool:
        text = str(getattr(exc, "message", "") or "")
        body = getattr(exc, "body", None)
        if body is not None:
            text += " " + json.dumps(body, default=str)
        text = text.lower()
        return "fallback" in text or "beta" in text

    def _map_exception(self, exc: BaseException, stage: str) -> BaseException:
        """Map the SDK's typed chain to a customer-readable FormulationLlmError.
        Non-SDK exceptions are returned untouched (the caller re-raises)."""
        try:
            anthropic = _anthropic()
        except ImportError:  # pragma: no cover
            return exc
        details: dict[str, Any] = {}
        if isinstance(exc, anthropic.RateLimitError):
            detail = "The language model is rate-limited right now. " + RETRY_HINT
            details["llm_error"] = "rate_limited"
        elif isinstance(exc, anthropic.APIStatusError):
            detail = (
                "The language model service returned an error "
                f"(HTTP {getattr(exc, 'status_code', '?')}). " + RETRY_HINT
            )
            details["llm_error"] = "api_status"
        elif isinstance(exc, anthropic.APIConnectionError):
            detail = (
                "The language model service could not be reached (network error "
                "or timeout). " + RETRY_HINT
            )
            details["llm_error"] = "connection"
        elif isinstance(exc, anthropic.APIError):
            detail = "The language model request failed. " + RETRY_HINT
            details["llm_error"] = "api_error"
        else:
            return exc
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            details["llm_status_code"] = status_code
        request_id = getattr(exc, "request_id", None)
        if request_id:
            details["llm_request_id"] = request_id
        _log.warning(
            "llm call failed at stage %s: %s: %s",
            stage,
            type(exc).__name__,
            getattr(exc, "message", exc),
        )
        return FormulationLlmError(detail, stage=stage, details=details)


# ---------------------------------------------------------------------------
# module-level cache
# ---------------------------------------------------------------------------

_clients: dict[int, LlmClient] = {}


def get_client(settings: Optional[Settings] = None) -> LlmClient:
    """Lazy ``LlmClient``, cached per settings object."""
    settings = settings if settings is not None else get_settings()
    key = id(settings)
    client = _clients.get(key)
    if client is None or client.settings is not settings:
        client = LlmClient(settings)
        _clients[key] = client
    return client


def reset_clients() -> None:
    """Drop cached clients (tests, key rotation)."""
    _clients.clear()
