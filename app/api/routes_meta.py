"""Health & ops (no auth) plus the account routes /v1/solvers and /v1/usage
(SPEC section 5 "Catalog & account", "Health & ops")."""

from __future__ import annotations

import csv
import io
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse

from app import __version__
from app.api import schemas
from app.api.deps import rate_limit
from app.errors import PROBLEM_JSON_MEDIA_TYPE, InternalError, ValidationApiError
from app.observability import get_request_id, metrics
from app.services import metering
from app.solvers.select import SOLVERS, solver_catalog
from app.store import db as db_module
from app.store import jobs as jobs_repo
from app.store import usage as usage_repo

router = APIRouter(tags=["meta"])

USAGE_CSV_HEADER = ["date", *schemas.USAGE_METRIC_KEYS]


# ---------------------------------------------------------------------------
# health & ops
# ---------------------------------------------------------------------------


@router.get("/healthz", response_model=schemas.Health, summary="Liveness")
def healthz(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    return {"status": "ok", "mode": "llm" if settings.llm_available else "offline", "version": __version__}


@router.get(
    "/readyz",
    response_model=schemas.Ready,
    summary="Readiness (503 when the DB is unreachable)",
    responses={503: {"description": "not ready"}},
)
def readyz(request: Request) -> Any:
    settings = request.app.state.settings
    try:
        version = db_module.schema_version(settings.db_path)
        if version < 1:
            raise RuntimeError("schema not migrated")
    except Exception as exc:  # noqa: BLE001
        problem = InternalError("Database unreachable; the service is not ready.")
        body = problem.problem_dict(get_request_id())
        body["status"] = 503
        body["reason"] = f"{type(exc).__name__}"
        return JSONResponse(status_code=503, content=body, media_type=PROBLEM_JSON_MEDIA_TYPE)
    return {
        "status": "ready",
        "db": True,
        "solvers": list(SOLVERS.keys()),
        "llm_available": bool(settings.llm_available),
    }


@router.get("/healthz/gpu", summary="GPU connection status from the GPU watchdog")
def healthz_gpu(request: Request) -> Any:
    """What the watchdog saw last: status, probe latency, free device memory,
    the last error and the repairs it has made.  200 when healthy, 503 otherwise
    (so an uptime checker can alert on it); ``status: disabled`` is a 200."""
    watchdog = getattr(request.app.state, "gpu_watchdog", None)
    if watchdog is None:
        return {"status": "disabled", "healthy": None}
    snap = watchdog.snapshot()
    healthy = snap["healthy"] or snap["status"] == "starting"
    return JSONResponse(status_code=200 if healthy else 503, content=snap)


@router.get("/metrics", response_class=PlainTextResponse, summary="Prometheus text exposition")
def metrics_endpoint() -> PlainTextResponse:
    return PlainTextResponse(metrics.render_prometheus(), media_type="text/plain; version=0.0.4; charset=utf-8")


# ---------------------------------------------------------------------------
# /v1/solvers
# ---------------------------------------------------------------------------


@router.get("/v1/solvers", response_model=list[schemas.SolverInfo], summary="Solver catalog")
def list_solvers(request: Request, tenant: dict[str, Any] = Depends(rate_limit)) -> list[dict[str, Any]]:
    """Every registered backend, all of them available to every API key.  The
    only row that can be unavailable is the hardware slot, and only because no
    adapter is installed on this deployment."""
    return solver_catalog()


# ---------------------------------------------------------------------------
# /v1/usage
# ---------------------------------------------------------------------------


def _parse_day(value: Optional[str], name: str, default: date) -> date:
    if value is None or value == "":
        return default
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        raise ValidationApiError(
            f"query parameter {name!r} must be a date formatted YYYY-MM-DD",
            errors=[{"code": "SCHEMA_ERROR", "path": f"query.{name}", "message": "expected YYYY-MM-DD"}],
        ) from None


def _period(from_: Optional[str], to: Optional[str]) -> tuple[str, str]:
    today = datetime.now(timezone.utc).date()
    end = _parse_day(to, "to", today)
    start = _parse_day(from_, "from", end - timedelta(days=29))
    if start > end:
        raise ValidationApiError("'from' must not be after 'to'")
    return start.isoformat(), end.isoformat()


def jobs_submitted_by_day(tenant_id: str, date_from: str, date_to: str, db_path: str) -> dict[str, int]:
    """Count job rows created per UTC day in [date_from, date_to] by walking
    the tenant's newest-first listing (keyset pages of 100) and stopping once
    rows predate the period."""
    counts: dict[str, int] = {}
    cursor: Optional[str] = None
    while True:
        rows, cursor = jobs_repo.list_jobs(tenant_id, status=None, limit=100, cursor=cursor, db_path=db_path)
        stop = False
        for row in rows:
            day = str(row["created_at"])[:10]
            if day > date_to:
                continue
            if day < date_from:
                stop = True
                break
            counts[day] = counts.get(day, 0) + 1
        if stop or cursor is None or not rows:
            break
    return counts


_EVENT_TO_KEY = {
    metering.JOB_SUCCEEDED: "jobs_succeeded",
    metering.JOB_FAILED: "jobs_failed",
    metering.LLM_INPUT_TOKENS: "llm_input_tokens",
    metering.LLM_OUTPUT_TOKENS: "llm_output_tokens",
    metering.SOLVER_WALL_MS: "solver_wall_ms",
    metering.NUM_VARIABLES: "variables_total",
}


def _metrics_row(events: dict[str, Any], submitted: int) -> dict[str, int]:
    row = {k: 0 for k in schemas.USAGE_METRIC_KEYS}
    row["jobs_submitted"] = int(submitted)
    for metric, key in _EVENT_TO_KEY.items():
        row[key] = int(round(float(events.get(metric) or 0.0)))
    return row


def usage_report(tenant_id: str, date_from: str, date_to: str, db_path: str) -> dict[str, Any]:
    rolled = usage_repo.rollup(tenant_id, date_from, date_to, db_path=db_path)
    submitted = jobs_submitted_by_day(tenant_id, date_from, date_to, db_path)
    daily_events = {d["date"]: d["metrics"] for d in rolled["daily"]}
    days = sorted(set(daily_events) | set(submitted))
    daily = [
        {"date": day, **_metrics_row(daily_events.get(day, {}), submitted.get(day, 0))}
        for day in days
    ]
    totals = _metrics_row(rolled["totals"], sum(submitted.values()))
    return {
        "tenant_id": tenant_id,
        "period": {"from": date_from, "to": date_to},
        "metrics": totals,
        "daily": daily,
    }


def usage_csv(report: dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(USAGE_CSV_HEADER)
    for day in report["daily"]:
        writer.writerow([day["date"], *[day[k] for k in schemas.USAGE_METRIC_KEYS]])
    return buf.getvalue()


@router.get(
    "/v1/usage",
    response_model=schemas.UsageReport,
    response_model_by_alias=True,
    summary="Your metered usage (JSON or CSV)",
    responses={200: {"content": {"text/csv": {}}}},
)
def get_usage(
    request: Request,
    tenant: dict[str, Any] = Depends(rate_limit),
    from_: Optional[str] = Query(default=None, alias="from"),
    to: Optional[str] = Query(default=None),
    format: str = Query(default="json", pattern="^(json|csv)$"),
) -> Any:
    settings = request.app.state.settings
    date_from, date_to = _period(from_, to)
    report = usage_report(str(tenant["id"]), date_from, date_to, settings.db_path)
    if format == "csv":
        return Response(content=usage_csv(report), media_type="text/csv")
    return report
