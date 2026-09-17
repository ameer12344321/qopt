"""usage_events append + rollup queries (SPEC section 8.4).

``append_event`` is the storage half of the single metering write path
(``services/metering.py`` wraps it).  Rollups power ``GET /v1/usage`` and the
admin all-tenant billing export.

Date filters are inclusive ``YYYY-MM-DD`` strings compared against the UTC
date prefix of ``created_at``.
"""

from __future__ import annotations

from typing import Any, Optional

from app.store.db import connect, utcnow_iso


def append_event(
    tenant_id: str,
    job_id: Optional[str],
    metric: str,
    qty: float,
    db_path: Optional[str] = None,
) -> int:
    """Append one usage event; returns its row id."""
    conn = connect(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO usage_events(tenant_id, job_id, metric, qty, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (tenant_id, job_id, metric, float(qty), utcnow_iso()),
        )
        return int(cur.lastrowid)
    finally:
        conn.close()


def _date_where(
    date_from: Optional[str], date_to: Optional[str]
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if date_from:
        clauses.append("substr(created_at, 1, 10) >= ?")
        params.append(date_from)
    if date_to:
        clauses.append("substr(created_at, 1, 10) <= ?")
        params.append(date_to)
    return (" AND " + " AND ".join(clauses)) if clauses else "", params


def rollup(
    tenant_id: str,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Per-tenant rollup: {'totals': {metric: qty}, 'daily': [{'date', 'metrics': {...}}]}."""
    extra, params = _date_where(date_from, date_to)
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT substr(created_at, 1, 10) AS day, metric, SUM(qty) AS total"
            f" FROM usage_events WHERE tenant_id = ?{extra}"
            " GROUP BY day, metric ORDER BY day, metric",
            (tenant_id, *params),
        ).fetchall()
    finally:
        conn.close()

    totals: dict[str, float] = {}
    daily_map: dict[str, dict[str, float]] = {}
    for r in rows:
        totals[r["metric"]] = totals.get(r["metric"], 0.0) + r["total"]
        daily_map.setdefault(r["day"], {})[r["metric"]] = r["total"]
    daily = [
        {"date": day, "metrics": metrics}
        for day, metrics in sorted(daily_map.items())
    ]
    return {"tenant_id": tenant_id, "totals": totals, "daily": daily}


def rollup_all(
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """All-tenant rollup (admin billing export): flat rows
    [{'tenant_id', 'date', 'metric', 'qty'}] sorted by tenant/date/metric —
    directly serializable to JSON or CSV."""
    extra, params = _date_where(date_from, date_to)
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT tenant_id, substr(created_at, 1, 10) AS day, metric,"
            " SUM(qty) AS total"
            f" FROM usage_events WHERE 1=1{extra}"
            " GROUP BY tenant_id, day, metric ORDER BY tenant_id, day, metric",
            params,
        ).fetchall()
    finally:
        conn.close()
    return [
        {
            "tenant_id": r["tenant_id"],
            "date": r["day"],
            "metric": r["metric"],
            "qty": r["total"],
        }
        for r in rows
    ]
