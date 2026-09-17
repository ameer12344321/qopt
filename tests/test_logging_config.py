"""SPEC section 10 structured logging is actually emitted (docs-writer finding).

``log_event`` renders the mandated ``{ts, level, event, request_id, tenant_id,
job_id, stage, ms}`` line, but before this fix the ``qopt`` logger had no
handler and no level, so it inherited root's WARNING and every INFO event
(``startup``, ``worker_started``, ``job_submitted``, ``retention_purge``, the
tenant events) was dropped: an operator scraping per OPERATIONS.md would wait
forever for lines that never appear.
"""

from __future__ import annotations

import io
import json
import logging

import pytest

from app.config import Settings
from app.main import create_app
from app.observability import (
    JSON_HANDLER_NAME,
    LOGGER_NAME,
    configure_logging,
    log_event,
)

#: The fields SPEC section 10 mandates on every line.
SPEC_FIELDS = ("ts", "level", "event", "request_id", "tenant_id", "job_id", "stage", "ms")


@pytest.fixture
def qopt_logger():
    """Snapshot and restore the process-wide qopt logger around each test."""
    logger = logging.getLogger(LOGGER_NAME)
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    try:
        yield logger
    finally:
        logger.handlers = handlers
        logger.setLevel(level)
        logger.propagate = propagate


def _settings(tmp_path, **over) -> Settings:
    return Settings(
        _env_file=None,
        anthropic_api_key=None,
        db_path=str(tmp_path / "qopt.db"),
        **over,
    )


def _own_handlers(logger: logging.Logger) -> list[logging.Handler]:
    return [h for h in logger.handlers if getattr(h, "name", None) == JSON_HANDLER_NAME]


def _capture(logger: logging.Logger) -> io.StringIO:
    """Redirect the configured handler into a buffer without replacing it."""
    buf = io.StringIO()
    for handler in _own_handlers(logger):
        handler.setStream(buf)
    return buf


def _lines(buf: io.StringIO) -> list[str]:
    return [ln for ln in buf.getvalue().splitlines() if ln.strip()]


def test_create_app_emits_the_spec_section_10_line(tmp_path, qopt_logger):
    create_app(_settings(tmp_path, log_level="INFO"))

    assert len(_own_handlers(qopt_logger)) == 1
    assert qopt_logger.level == logging.INFO
    assert qopt_logger.isEnabledFor(logging.INFO)
    assert qopt_logger.propagate is False  # never doubled through uvicorn's root

    buf = _capture(qopt_logger)
    log_event("unit_probe", tenant_id="t1", job_id="j1", stage="solving", ms=1.5)

    lines = _lines(buf)
    assert len(lines) == 1
    record = json.loads(lines[0])  # parseable verbatim: no handler prefix
    for field in SPEC_FIELDS:
        assert field in record, f"{field} missing from {record}"
    assert record["event"] == "unit_probe"
    assert record["level"] == "INFO"
    assert record["tenant_id"] == "t1"
    assert record["job_id"] == "j1"
    assert record["stage"] == "solving"
    assert record["ms"] == 1.5


def test_a_second_create_app_does_not_double_the_line(tmp_path, qopt_logger):
    create_app(_settings(tmp_path, log_level="INFO"))
    create_app(_settings(tmp_path, log_level="INFO"))

    assert len(_own_handlers(qopt_logger)) == 1
    buf = _capture(qopt_logger)
    log_event("unit_probe_twice")
    assert len(_lines(buf)) == 1


def test_warning_level_suppresses_info_events(tmp_path, qopt_logger):
    create_app(_settings(tmp_path, log_level="WARNING"))
    assert qopt_logger.level == logging.WARNING
    assert not qopt_logger.isEnabledFor(logging.INFO)

    buf = _capture(qopt_logger)
    log_event("info_event_dropped")
    log_event("warning_event_kept", level="WARNING")

    lines = _lines(buf)
    assert len(lines) == 1
    assert json.loads(lines[0])["event"] == "warning_event_kept"


def test_lifespan_startup_events_reach_the_log(tmp_path, qopt_logger):
    """The events OPERATIONS.md tells operators to scrape for."""
    from fastapi.testclient import TestClient

    app = create_app(_settings(tmp_path, log_level="INFO", worker_concurrency=1))
    buf = _capture(qopt_logger)
    with TestClient(app):
        pass
    events = {json.loads(ln)["event"] for ln in _lines(buf)}
    assert {"startup", "worker_started", "startup_requeue"} <= events, events


def test_root_and_uvicorn_loggers_are_untouched(tmp_path, qopt_logger):
    root_before = list(logging.getLogger().handlers)
    uvicorn_before = list(logging.getLogger("uvicorn").handlers)
    create_app(_settings(tmp_path, log_level="INFO"))
    assert logging.getLogger().handlers == root_before
    assert logging.getLogger("uvicorn").handlers == uvicorn_before


def test_unknown_level_name_falls_back_to_info(qopt_logger):
    configure_logging("NOT_A_LEVEL")
    assert qopt_logger.level == logging.INFO
