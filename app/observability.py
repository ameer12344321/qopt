"""Observability primitives: request-id middleware, JSON logging, counters.

* ``RequestIdMiddleware`` — pure-ASGI middleware that honors a *sanitized*
  inbound ``X-Request-Id`` header (else generates a uuid4), stores it in a
  contextvar and on the ASGI scope state, and echoes it on the response.
* ``configure_logging`` — attaches the one stdout handler that actually emits
  those lines; without it the ``qopt`` logger has no handler and inherits
  root's WARNING, so every INFO event is silently dropped.
* ``log_event`` — one JSON line per event with the SPEC section 10 fields
  ``{ts, level, event, request_id, tenant_id, job_id, stage, ms}``.
* ``Metrics`` — thread-safe in-process labeled counters plus a minimal
  Prometheus text renderer for ``GET /metrics``.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
import threading
import time
import uuid
from typing import Any, Iterable, Mapping, Optional

REQUEST_ID_HEADER = "x-request-id"

#: An inbound X-Request-Id is echoed on the response and written into every
#: log line for the request, so it is bounded and charset-restricted first:
#: an unbounded value grows every log line, and a value carrying CR/LF is a
#: response-header-splitting attempt (h11 rejects the header and the request
#: turns into a client-triggered 500).  Anything unsafe is replaced by a
#: freshly minted uuid4 (security review F-02).
REQUEST_ID_MAX_LEN = 128
_REQUEST_ID_RE = re.compile(r"\A[A-Za-z0-9._-]{1,%d}\Z" % REQUEST_ID_MAX_LEN)


def sanitize_request_id(value: Optional[str]) -> Optional[str]:
    """Bound and validate an inbound request id.

    Returns the value trimmed to ``REQUEST_ID_MAX_LEN`` characters when what
    remains is entirely ``[A-Za-z0-9._-]`` (so a merely over-long id is kept,
    truncated), and ``None`` when it holds anything else - control characters,
    CR/LF, spaces, non-ASCII - so the caller mints a fresh id instead.
    """
    if not value:
        return None
    candidate = value.strip()[:REQUEST_ID_MAX_LEN]
    return candidate if _REQUEST_ID_RE.match(candidate) else None

# --- request id context ----------------------------------------------------

request_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "qopt_request_id", default=None
)


def get_request_id() -> Optional[str]:
    return request_id_var.get()


def new_request_id() -> str:
    return str(uuid.uuid4())


class RequestIdMiddleware:
    """Pure ASGI middleware: honor inbound X-Request-Id else mint a uuid4;
    expose it via ``request_id_var`` and echo it on every response."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        inbound = None
        for name, value in scope.get("headers", []):
            if name.decode("latin-1").lower() == REQUEST_ID_HEADER:
                inbound = value.decode("latin-1")
                break
        request_id = sanitize_request_id(inbound) or new_request_id()
        token = request_id_var.set(request_id)
        # Also stash it on the ASGI scope state: Starlette's ServerErrorMiddleware
        # wraps every user middleware, so a handler running up there sees this
        # contextvar already reset.  ``request.state.request_id`` still resolves
        # (security review F-01).
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_header(message: dict) -> None:
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers", []))
                headers = [
                    (n, v)
                    for (n, v) in headers
                    if n.decode("latin-1").lower() != REQUEST_ID_HEADER
                ]
                headers.append((b"x-request-id", request_id.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_header)
        finally:
            request_id_var.reset(token)


# --- structured JSON logging ----------------------------------------------

#: The one logger every QOPT event goes through.
LOGGER_NAME = "qopt"

#: Name tag on the handler we own, so re-configuring replaces it instead of
#: stacking it (the test suite builds many apps in one process).
JSON_HANDLER_NAME = "qopt-json"

_logger = logging.getLogger(LOGGER_NAME)


def configure_logging(level: str = "INFO", stream: Any = None) -> logging.Logger:
    """Attach the single JSON-line handler to the ``qopt`` logger (SPEC section 10).

    ``log_event`` already renders the entire record as JSON, so the formatter
    is bare ``%(message)s`` — no level/logger prefix — and every emitted line
    stays parseable by a log scraper.

    Idempotent: our handler is replaced, never stacked, so creating several
    apps in one process cannot double a line.  ``propagate`` is turned off so
    records are not re-emitted through uvicorn's root handler.  The root logger
    and uvicorn's own loggers are left untouched.
    """
    logger = logging.getLogger(LOGGER_NAME)
    resolved = logging.getLevelName(str(level or "INFO").strip().upper())
    if not isinstance(resolved, int):  # unknown name -> a sane default
        resolved = logging.INFO
    for existing in [
        h for h in logger.handlers if getattr(h, "name", None) == JSON_HANDLER_NAME
    ]:
        logger.removeHandler(existing)
        existing.close()  # StreamHandler.close() never closes the stream itself
    handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
    handler.name = JSON_HANDLER_NAME
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(resolved)
    logger.propagate = False
    return logger


def log_event(
    event: str,
    *,
    level: str = "INFO",
    tenant_id: Optional[str] = None,
    job_id: Optional[str] = None,
    stage: Optional[str] = None,
    ms: Optional[float] = None,
    **extra: Any,
) -> str:
    """Emit one structured JSON log line and return it (for testability)."""
    record: dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
        + f".{int((time.time() % 1) * 1000):03d}Z",
        "level": level.upper(),
        "event": event,
        "request_id": get_request_id(),
        "tenant_id": tenant_id,
        "job_id": job_id,
        "stage": stage,
        "ms": ms,
    }
    for k, v in extra.items():
        if k not in record:
            record[k] = v
    line = json.dumps(record, default=str, separators=(",", ":"))
    _logger.log(getattr(logging, level.upper(), logging.INFO), line)
    return line


# --- in-process metrics ----------------------------------------------------


class Metrics:
    """Thread-safe labeled counters + Prometheus text exposition renderer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # name -> {frozenset(label items) -> float}
        self._counters: dict[str, dict[frozenset, float]] = {}
        self._label_order: dict[str, tuple[str, ...]] = {}
        self._help: dict[str, str] = {}
        # name -> callable returning float (for gauges like queue depth)
        self._gauges: dict[str, Any] = {}

    def inc(
        self,
        name: str,
        value: float = 1.0,
        labels: Optional[Mapping[str, str]] = None,
        help_text: str = "",
    ) -> None:
        labels = dict(labels or {})
        key = frozenset(labels.items())
        with self._lock:
            bucket = self._counters.setdefault(name, {})
            bucket[key] = bucket.get(key, 0.0) + value
            if name not in self._label_order:
                self._label_order[name] = tuple(sorted(labels.keys()))
            if help_text and name not in self._help:
                self._help[name] = help_text

    def get(self, name: str, labels: Optional[Mapping[str, str]] = None) -> float:
        key = frozenset(dict(labels or {}).items())
        with self._lock:
            return self._counters.get(name, {}).get(key, 0.0)

    def register_gauge(self, name: str, fn: Any, help_text: str = "") -> None:
        """Register a zero-arg callable sampled at render time (gauge)."""
        with self._lock:
            self._gauges[name] = fn
            if help_text:
                self._help[name] = help_text

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._label_order.clear()
            self._gauges.clear()

    @staticmethod
    def _fmt_labels(items: Iterable[tuple[str, str]]) -> str:
        pairs = sorted(items)
        if not pairs:
            return ""
        inner = ",".join(f'{k}="{str(v)}"' for k, v in pairs)
        return "{" + inner + "}"

    def render_prometheus(self) -> str:
        """Minimal Prometheus text exposition format (stdlib only)."""
        lines: list[str] = []
        with self._lock:
            for name in sorted(self._counters):
                if name in self._help:
                    lines.append(f"# HELP {name} {self._help[name]}")
                lines.append(f"# TYPE {name} counter")
                for key, val in sorted(
                    self._counters[name].items(), key=lambda kv: sorted(kv[0])
                ):
                    lines.append(f"{name}{self._fmt_labels(key)} {val:g}")
            gauges = dict(self._gauges)
        for name in sorted(gauges):
            try:
                val = float(gauges[name]())
            except Exception:
                continue
            if name in self._help:
                lines.append(f"# HELP {name} {self._help[name]}")
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name} {val:g}")
        return "\n".join(lines) + "\n"


#: process-wide metrics registry
metrics = Metrics()
