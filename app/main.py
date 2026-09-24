"""FastAPI app factory (SPEC section 2 ``app/main.py``).

``create_app(settings)`` wires: the request-id middleware, the HTTP request
counter, the RFC7807 exception handlers, every router, and the lifespan
(migrate DB -> seed + print the demo tenant key on an empty DB -> re-queue
mid-run jobs -> start workers; stop workers on shutdown).

The demo key is printed to stdout exactly once and is never passed to
``log_event`` (JSON logs must not carry key material).
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.api import (
    routes_admin,
    routes_dashboard,
    routes_datasets,
    routes_formulate,
    routes_formulations,
    routes_jobs,
    routes_mcp,
    routes_meta,
    routes_templates,
)
from app.api.deps import TokenBucketLimiter
from app.config import Settings, get_settings
from app.errors import (
    PROBLEM_JSON_MEDIA_TYPE,
    ERROR_TYPE_BASE,
    InternalError,
    QoptError,
    RateLimitedError,
    ValidationApiError,
)
from app.observability import (
    RequestIdMiddleware,
    configure_logging,
    get_request_id,
    log_event,
    metrics,
)
from app.services.formulations import FormulationRunner
from app.services.gpu_watchdog import GpuWatchdog
from app.services.worker import Worker
from app.store import datasets as datasets_repo
from app.store import db as db_module
from app.store import jobs as jobs_repo
from app.store import tenants as tenants_repo

DEMO_TENANT_NAME = "demo"


_HTTP_CODES = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}


# ---------------------------------------------------------------------------
# middleware: HTTP request counter (pure ASGI)
# ---------------------------------------------------------------------------


class RequestCounterMiddleware:
    """Counts ``qopt_http_requests_total{code=...}`` on every HTTP response."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        async def send_counting(message: dict) -> None:
            if message.get("type") == "http.response.start":
                code = str(message.get("status", 0))
                metrics.inc("qopt_http_requests_total", 1, {"code": code}, "HTTP responses by status code")
            await send(message)

        await self.app(scope, receive, send_counting)


class ProblemGuardMiddleware:
    """Render unhandled exceptions INSIDE the request-id scope.

    Starlette's own ``ServerErrorMiddleware`` - where a bare
    ``@app.exception_handler(Exception)`` runs - wraps every user middleware,
    so an unhandled error would otherwise be rendered after
    ``RequestIdMiddleware`` had reset its contextvar and unwound its send
    wrapper: no ``X-Request-Id`` header, and ``request_id: null`` in both the
    problem body and the log line (security review F-01).  This middleware
    sits inside the id middleware and the counter, so a 500 carries the id,
    gets counted, and has its traceback logged against it.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def send_tracking(message: dict) -> None:
            nonlocal started
            if message.get("type") == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, send_tracking)
        except Exception as exc:  # noqa: BLE001 - the last line before the server
            if started:
                raise  # the response is already on the wire; let the server abort it
            response = internal_problem_response(exc, str(scope.get("path") or ""))
            await response(scope, receive, send)


# ---------------------------------------------------------------------------
# problem+json helpers
# ---------------------------------------------------------------------------


def internal_problem_response(exc: BaseException, path: str) -> JSONResponse:
    """Log the traceback server-side and render an opaque 500 problem body.
    The stack trace never reaches the client (SPEC section 5)."""
    import traceback

    log_event("unhandled_error", level="ERROR", path=path,
              exception=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    err = InternalError("An internal error occurred.")
    return _problem_response(err.http_status, err.problem_dict(get_request_id()))


def _problem_response(status: int, body: dict[str, Any], headers: Optional[dict[str, str]] = None) -> JSONResponse:
    return JSONResponse(status_code=status, content=body, media_type=PROBLEM_JSON_MEDIA_TYPE, headers=headers)


def _validation_issues(exc: RequestValidationError) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    for err in exc.errors():
        loc = [str(x) for x in err.get("loc", ()) if x != "body"]
        path = ".".join(loc) or "(body)"
        msg = str(err.get("msg", "invalid value"))
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        issues.append({"code": "SCHEMA_ERROR", "path": path, "message": msg})
    return issues


def _seed_demo_tenant(settings: Settings) -> Optional[str]:
    """Create the demo tenant on an EMPTY tenants table; print the key once."""
    if tenants_repo.list_tenants(db_path=settings.db_path):
        return None
    created = tenants_repo.create_tenant(DEMO_TENANT_NAME, db_path=settings.db_path)
    key = created["api_key"]
    banner = "=" * 72
    print(banner, file=sys.stdout)
    print(f" QOPT demo tenant created: name={DEMO_TENANT_NAME}", file=sys.stdout)
    print(f" X-API-Key: {key}", file=sys.stdout)
    print(" This key is shown once. Store it now (rotate via the admin API).", file=sys.stdout)
    print(banner, file=sys.stdout)
    sys.stdout.flush()
    log_event("demo_tenant_seeded", tenant_id=created["id"])
    return key


# ---------------------------------------------------------------------------
# app factory
# ---------------------------------------------------------------------------


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings if settings is not None else get_settings()
    # SPEC section 10: without this the qopt logger has no handler and inherits
    # root's WARNING, so every INFO event an operator scrapes for is dropped.
    # Idempotent, so building several apps in one process never doubles a line.
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db_module.migrate(settings.db_path)
        # Dataset blobs and materialized models live outside SQLite; the
        # directories are made here so a first upload never fails on mkdir.
        for directory in (settings.blob_dir, settings.materialized_dir):
            os.makedirs(directory, exist_ok=True)
        expired = datasets_repo.purge_expired(db_path=settings.db_path)
        if expired.get("expired_uploads_deleted"):
            log_event("startup_upload_purge", **expired)
        app.state.demo_api_key = _seed_demo_tenant(settings)
        requeued = jobs_repo.requeue_unfinished(max_attempts=2, db_path=settings.db_path)
        log_event("startup_requeue", **requeued)
        metrics.register_gauge(
            "qopt_queue_depth",
            lambda: jobs_repo.queue_depth(db_path=settings.db_path),
            "Queued jobs waiting for a worker",
        )
        worker = Worker(settings, db_path=settings.db_path)
        app.state.worker = worker
        await worker.start()
        # background dry runs (POST /v1/formulations): in memory, daemon threads
        formulations = FormulationRunner(
            workers=settings.formulation_workers, ttl_s=settings.formulation_ttl_s
        )
        formulations.start()
        app.state.formulations = formulations
        watchdog = None
        if settings.gpu_watchdog_enabled:
            watchdog = GpuWatchdog(settings, get_worker=lambda: app.state.worker)
            app.state.gpu_watchdog = watchdog
            await watchdog.start()
        log_event("startup", version=__version__, mode="llm" if settings.llm_available else "offline",
                  db_path=settings.db_path, worker_concurrency=settings.worker_concurrency)
        try:
            yield
        finally:
            if watchdog is not None:
                await watchdog.stop()
            formulations.stop()
            await worker.stop()
            log_event("shutdown")

    app = FastAPI(
        title="QOPT",
        version=__version__,
        description="LLM formulation -> verified QUBO compile -> quantum-simulator solve, "
                    "with a feasibility audit and a classical baseline on every answer.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.rate_limiter = TokenBucketLimiter()
    app.state.worker = None
    app.state.formulations = None
    app.state.gpu_watchdog = None
    app.state.demo_api_key = None

    # add_middleware prepends, so the LAST call is the outermost layer:
    #   ServerError -> RequestId -> RequestCounter -> ProblemGuard -> routes
    # The guard renders 500s while the id is still bound and while the counter
    # can still see them (security review F-01).
    app.add_middleware(ProblemGuardMiddleware)
    app.add_middleware(RequestCounterMiddleware)
    app.add_middleware(RequestIdMiddleware)  # every response carries X-Request-Id
    # CORS only matters when the page is NOT served from this origin: the
    # bundled dashboard is same-origin and needs none, so the default is an
    # empty list and no middleware at all.  Credentials stay off -- the API key
    # travels in a header, never a cookie, so there is nothing for a browser to
    # attach to a cross-site request on its own.
    origins = settings.cors_origin_list
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD"],
            allow_headers=["X-API-Key", "X-Admin-Key", "Content-Type", "X-Request-Id"],
            expose_headers=["X-Request-Id", "Retry-After"],
            max_age=600,
        )

    # --- RFC7807 handlers ----------------------------------------------------

    @app.exception_handler(QoptError)
    async def _qopt_error(request: Request, exc: QoptError) -> JSONResponse:
        headers = {"Retry-After": str(max(1, int(exc.retry_after_s)))} if isinstance(exc, RateLimitedError) else None
        level = "WARNING" if exc.http_status < 500 else "ERROR"
        tenant = getattr(request.state, "tenant", None)
        log_event("request_error", level=level, tenant_id=(tenant or {}).get("id"),
                  error_code=exc.error_code, status=exc.http_status, stage=exc.stage,
                  detail=exc.detail, path=request.url.path)
        return _problem_response(exc.http_status, exc.problem_dict(get_request_id()), headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        issues = _validation_issues(exc)
        err = ValidationApiError(
            f"Request validation failed with {len(issues)} issue(s).", errors=issues
        )
        return _problem_response(err.http_status, err.problem_dict(get_request_id()))

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _HTTP_CODES.get(exc.status_code, f"HTTP_{exc.status_code}")
        body = {
            "type": ERROR_TYPE_BASE + code,
            "title": str(exc.detail or "HTTP error"),
            "status": exc.status_code,
            "detail": str(exc.detail or "HTTP error"),
            "error_code": code,
            "stage": None,
            "request_id": get_request_id(),
        }
        return _problem_response(exc.status_code, body, dict(exc.headers or {}) or None)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        # Fallback only: ProblemGuardMiddleware normally renders this response
        # one layer down, where the request id is still bound.  Up here the
        # contextvar has been reset, so recover the id from the scope state.
        import traceback

        request_id = getattr(request.state, "request_id", None) or get_request_id()
        log_event("unhandled_error", level="ERROR", path=request.url.path,
                  exception=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        err = InternalError("An internal error occurred.")
        return _problem_response(err.http_status, err.problem_dict(request_id))

    # --- routers -------------------------------------------------------------

    app.include_router(routes_meta.router)
    app.include_router(routes_jobs.router)
    app.include_router(routes_datasets.router)
    app.include_router(routes_formulate.router)
    app.include_router(routes_formulations.router)
    app.include_router(routes_templates.router)
    app.include_router(routes_admin.router)
    if settings.mcp_enabled:
        app.include_router(routes_mcp.router)  # POST /mcp (JSON-RPC 2.0)
    app.include_router(routes_dashboard.router)  # GET /dashboard and GET / (non-/v1, no auth)
    return app


#: for ``uvicorn app.main:app``
app = create_app()

__all__ = ["app", "create_app", "DEMO_TENANT_NAME"]
