"""Request-id hygiene regressions (security review F-01, F-02).

F-01 — an unhandled 500 must carry ``X-Request-Id`` and a non-null
``request_id`` in the problem body AND in the ``unhandled_error`` log line:
that id is the only support handle a customer has.

F-02 — an inbound ``X-Request-Id`` is bounded (128 chars) and restricted to
``[A-Za-z0-9._-]``; anything else is replaced by a fresh uuid4, so an
over-long value cannot grow every log line and a CR/LF value cannot be echoed
into the response header list.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import uuid

import pytest
from fastapi.testclient import TestClient

from app.errors import PROBLEM_JSON_MEDIA_TYPE
from app.observability import (
    LOGGER_NAME,
    REQUEST_ID_MAX_LEN,
    RequestIdMiddleware,
    sanitize_request_id,
)

VALID_ID = "trace-abc_123.4"


def _is_uuid4(value: str) -> bool:
    try:
        return uuid.UUID(value).version == 4
    except (ValueError, AttributeError, TypeError):
        return False


@pytest.fixture
def qopt_log():
    """Capture the qopt JSON lines directly: the logger does not propagate to
    root (see ``configure_logging``), so ``caplog`` cannot see these records."""
    logger = logging.getLogger(LOGGER_NAME)
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(logging.Formatter("%(message)s"))
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield buf
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)


@pytest.fixture
def boom_client(app):
    """A client whose app has one route that raises."""

    async def boom() -> None:
        raise RuntimeError("kaboom: C:\\secret\\path.py SELECT * FROM tenants")

    app.add_api_route("/_boom", boom, methods=["GET"])
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# --------------------------------------------------------------------- F-01


def test_unhandled_500_carries_request_id_header_and_body(boom_client):
    r = boom_client.get("/_boom", headers={"X-Request-Id": VALID_ID})
    assert r.status_code == 500
    assert r.headers["content-type"].startswith(PROBLEM_JSON_MEDIA_TYPE)
    assert r.headers.get("x-request-id") == VALID_ID
    body = r.json()
    assert body["request_id"] == VALID_ID
    assert body["error_code"] == "INTERNAL"
    assert body["status"] == 500


def test_unhandled_500_mints_an_id_when_none_is_sent(boom_client):
    r = boom_client.get("/_boom")
    assert r.status_code == 500
    header_id = r.headers.get("x-request-id")
    assert header_id and _is_uuid4(header_id)
    assert r.json()["request_id"] == header_id


def test_unhandled_500_body_leaks_no_trace(boom_client):
    body = boom_client.get("/_boom").text
    for leak in ("Traceback", "kaboom", ".py", "SELECT"):
        assert leak not in body


def test_unhandled_500_log_line_carries_the_request_id(boom_client, qopt_log):
    boom_client.get("/_boom", headers={"X-Request-Id": VALID_ID})
    lines = [ln for ln in qopt_log.getvalue().splitlines() if "unhandled_error" in ln]
    assert lines, "no unhandled_error log line was emitted"
    record = json.loads(lines[0])
    assert record["request_id"] == VALID_ID
    assert "Traceback" in record["traceback"]  # the trace stays server-side


def test_handled_error_still_carries_its_id(client):
    r = client.get("/v1/jobs", headers={"X-Request-Id": VALID_ID})
    assert r.status_code == 401
    assert r.headers["x-request-id"] == VALID_ID
    assert r.json()["request_id"] == VALID_ID


def test_500_is_counted_in_the_http_metrics(boom_client):
    boom_client.get("/_boom")
    assert 'qopt_http_requests_total{code="500"} 1' in boom_client.get("/metrics").text


# --------------------------------------------------------------------- F-02


def test_wellformed_inbound_id_is_echoed_unchanged(client):
    r = client.get("/healthz", headers={"X-Request-Id": VALID_ID})
    assert r.headers["x-request-id"] == VALID_ID


def test_overlong_inbound_id_is_truncated(client):
    r = client.get("/healthz", headers={"X-Request-Id": "a" * 5000})
    echoed = r.headers["x-request-id"]
    assert len(echoed) == REQUEST_ID_MAX_LEN == 128
    assert echoed == "a" * REQUEST_ID_MAX_LEN


def test_inbound_id_outside_the_charset_is_replaced_by_a_uuid4(client):
    hostile = "not a valid id;<script>"
    r = client.get("/healthz", headers={"X-Request-Id": hostile})
    echoed = r.headers["x-request-id"]
    assert echoed != hostile
    assert _is_uuid4(echoed)


@pytest.mark.parametrize(
    "value",
    ["abc\r\nX-Evil: 1", "abc\nSet-Cookie: x=1", "abc\x00def", "sp ace", "caf\u00e9", "a" * 129],
)
def test_sanitize_rejects_or_bounds_unsafe_values(value):
    out = sanitize_request_id(value)
    assert out is None or (len(out) <= REQUEST_ID_MAX_LEN and out.isascii() and "\r" not in out and "\n" not in out)


@pytest.mark.parametrize("value", [VALID_ID, "abc", "A.B_C-1", "  " + VALID_ID + "  "])
def test_sanitize_keeps_safe_values(value):
    assert sanitize_request_id(value) == value.strip()


def test_crlf_value_never_reaches_the_response_headers():
    """Raw-ASGI probe: h11 would raise LocalProtocolError on an echoed CRLF."""
    sent: list[dict] = []

    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def send_capture(message):
        sent.append(message)

    async def receive():  # pragma: no cover - never awaited
        return {"type": "http.request"}

    scope = {
        "type": "http",
        "path": "/",
        "headers": [(b"x-request-id", b"abc\r\nX-Injected: evil")],
    }
    asyncio.run(RequestIdMiddleware(inner)(scope, receive, send_capture))

    headers = dict(sent[0]["headers"])
    echoed = headers[b"x-request-id"].decode("latin-1")
    assert b"\r" not in headers[b"x-request-id"] and b"\n" not in headers[b"x-request-id"]
    assert _is_uuid4(echoed)
    assert not any(name.lower() == b"x-injected" for name, _ in sent[0]["headers"])
