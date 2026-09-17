"""The ONE write path for billing data (SPEC section 8.4).

``record(tenant_id, job_id, metric, qty)`` appends one ``usage_events`` row
through ``app.store.usage.append_event``.  Nothing else in the code base may
write usage events.  The metric vocabulary is fixed: an unknown metric name is
a programming error and raises ``ValueError`` so a typo can never silently
create a new billing line.

Metering never sinks a job: ``record`` swallows storage errors after logging
them (a lost usage row is a billing defect, a failed customer job is worse).
"""

from __future__ import annotations

from typing import Any, Optional

from app.observability import log_event
from app.store import usage as usage_repo

LLM_INPUT_TOKENS = "llm_input_tokens"
LLM_OUTPUT_TOKENS = "llm_output_tokens"
SOLVER_WALL_MS = "solver_wall_ms"
BASELINE_WALL_MS = "baseline_wall_ms"
NUM_VARIABLES = "num_variables"
NUM_READS = "num_reads"
SHOTS = "shots"
JOB_SUCCEEDED = "job_succeeded"
JOB_FAILED = "job_failed"

#: Every metric name that may ever be written (SPEC section 8.4, verbatim).
METRICS: tuple[str, ...] = (
    LLM_INPUT_TOKENS,
    LLM_OUTPUT_TOKENS,
    SOLVER_WALL_MS,
    BASELINE_WALL_MS,
    NUM_VARIABLES,
    NUM_READS,
    SHOTS,
    JOB_SUCCEEDED,
    JOB_FAILED,
)


def record(
    tenant_id: str,
    job_id: Optional[str],
    metric: str,
    qty: Any,
    *,
    db_path: Optional[str] = None,
) -> bool:
    """Append one usage event.  Returns True when a row was written.

    ``qty`` of ``None`` is a no-op (a stage that produced no number bills
    nothing); non-numeric or non-finite quantities are dropped with a log line.
    """
    if metric not in METRICS:
        raise ValueError(f"unknown metering metric {metric!r}; allowed: {', '.join(METRICS)}")
    if qty is None or isinstance(qty, bool):
        return False
    try:
        value = float(qty)
    except (TypeError, ValueError):
        log_event("metering_bad_qty", level="WARNING", tenant_id=tenant_id, job_id=job_id, metric=metric)
        return False
    if value != value or value in (float("inf"), float("-inf")):
        log_event("metering_bad_qty", level="WARNING", tenant_id=tenant_id, job_id=job_id, metric=metric)
        return False
    try:
        usage_repo.append_event(tenant_id, job_id, metric, value, db_path=db_path)
    except Exception as exc:  # noqa: BLE001 — metering must never sink a job
        log_event(
            "metering_write_failed",
            level="ERROR",
            tenant_id=tenant_id,
            job_id=job_id,
            metric=metric,
            error=f"{type(exc).__name__}: {exc}",
        )
        return False
    return True


__all__ = [
    "METRICS",
    "LLM_INPUT_TOKENS",
    "LLM_OUTPUT_TOKENS",
    "SOLVER_WALL_MS",
    "BASELINE_WALL_MS",
    "NUM_VARIABLES",
    "NUM_READS",
    "SHOTS",
    "JOB_SUCCEEDED",
    "JOB_FAILED",
    "record",
]
