"""Admin routes (SPEC section 5 "Admin"), gated by ``X-Admin-Key``.

Plaintext API keys appear exactly once: in the create and rotate responses.
They are never logged.
"""

from __future__ import annotations

import csv
import io
from typing import Any, Optional

from fastapi import APIRouter, Depends, Query, Request, Response, status

from app.api import schemas
from app.api.deps import require_admin
from app.api.routes_meta import _period
from app.errors import ValidationApiError
from app.observability import log_event
from app.store import tenants as tenants_repo
from app.store import usage as usage_repo

router = APIRouter(prefix="/v1/admin", tags=["admin"], dependencies=[Depends(require_admin)])

EXPORT_CSV_HEADER = ["tenant_id", "date", "metric", "qty"]


def _tenant_or_422(tenant_id: str, db_path: str) -> dict[str, Any]:
    tenant = tenants_repo.get_tenant(tenant_id, db_path=db_path)
    if tenant is None:
        raise ValidationApiError(f"unknown tenant_id {tenant_id!r}", details={"tenant_id": tenant_id})
    return tenant


@router.post(
    "/tenants",
    status_code=status.HTTP_201_CREATED,
    response_model=schemas.TenantCreated,
    summary="Create a tenant (the API key is shown once)",
)
def create_tenant(payload: schemas.TenantCreate, request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    created = tenants_repo.create_tenant(payload.name, db_path=settings.db_path)
    log_event("tenant_created", tenant_id=created["id"])
    return {
        "tenant_id": created["id"],
        "api_key": created["api_key"],
        "name": created["name"],
    }


@router.get("/tenants", response_model=list[schemas.TenantInfo], summary="List tenants (no key material)")
def list_tenants(request: Request) -> list[dict[str, Any]]:
    settings = request.app.state.settings
    return tenants_repo.list_tenants(db_path=settings.db_path)


@router.patch("/tenants/{tenant_id}", response_model=schemas.TenantInfo, summary="Enable / disable a tenant")
def patch_tenant(tenant_id: str, payload: schemas.TenantPatch, request: Request) -> dict[str, Any]:
    """Write ``disabled`` onto the tenant row.

    It takes effect immediately: a disabled tenant is rejected with 403
    ``FORBIDDEN_TIER`` on every authenticated route.  This is the only
    per-tenant switch there is -- every enabled tenant gets every feature, so
    there is nothing else to patch.
    """
    settings = request.app.state.settings
    _tenant_or_422(tenant_id, settings.db_path)
    updated = tenants_repo.patch_tenant(
        tenant_id, disabled=payload.disabled, db_path=settings.db_path
    )
    log_event("tenant_patched", tenant_id=tenant_id, disabled=payload.disabled)
    return updated  # type: ignore[return-value]


@router.post(
    "/tenants/{tenant_id}/rotate-key",
    response_model=schemas.RotatedKey,
    summary="Rotate the tenant's API key (old key revoked immediately)",
)
def rotate_key(tenant_id: str, request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    _tenant_or_422(tenant_id, settings.db_path)
    new_key = tenants_repo.rotate_key(tenant_id, db_path=settings.db_path)
    if new_key is None:  # pragma: no cover - guarded above
        raise ValidationApiError(f"unknown tenant_id {tenant_id!r}")
    log_event("tenant_key_rotated", tenant_id=tenant_id)
    return {"tenant_id": tenant_id, "api_key": new_key}


def export_csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(EXPORT_CSV_HEADER)
    for r in rows:
        writer.writerow([r["tenant_id"], r["date"], r["metric"], r["qty"]])
    return buf.getvalue()


@router.get(
    "/usage",
    response_model=list[schemas.UsageExportRow],
    summary="All-tenant usage rollup (billing export; JSON or CSV)",
    responses={200: {"content": {"text/csv": {}}}},
)
def export_usage(
    request: Request,
    from_: Optional[str] = Query(default=None, alias="from"),
    to: Optional[str] = Query(default=None),
    format: str = Query(default="json", pattern="^(json|csv)$"),
) -> Any:
    settings = request.app.state.settings
    date_from, date_to = _period(from_, to)
    rows = usage_repo.rollup_all(date_from, date_to, db_path=settings.db_path)
    if format == "csv":
        return Response(content=export_csv(rows), media_type="text/csv")
    return rows


@router.post("/gpu/check", summary="Run a GPU watchdog check (and repair) now")
async def gpu_check(request: Request) -> dict[str, Any]:
    """Probe immediately instead of waiting for the next tick; always includes
    the fresh-process probe when the in-process one fails."""
    watchdog = getattr(request.app.state, "gpu_watchdog", None)
    if watchdog is None:
        return {"status": "disabled", "healthy": None}
    return await watchdog.check(force_fresh=True)
