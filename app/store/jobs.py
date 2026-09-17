"""Jobs repository (SPEC sections 8.1, 10).

* atomic ``claim_next`` — ``BEGIN IMMEDIATE`` UPDATE queued -> formulating,
  returning the claimed row (the multi-worker seam; only one claimer wins).
* ``transition`` — status/stage moves with ``stage_timings_json`` accumulation
  and started_at/finished_at stamping.
* tenant-scoped reads with opaque cursor pagination on (created_at, id).
* ``cancel_if_queued``, ``requeue_unfinished`` (attempts poison guard),
  ``purge_terminal_older_than`` for retention.

Returned job dicts have the ``*_json`` columns parsed into Python objects
(or None).  All functions accept an optional ``db_path`` overriding
``get_settings().db_path``.
"""

from __future__ import annotations

import base64
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from app.store.db import TERMINAL_STATUSES, connect, utcnow_iso

_JSON_COLUMNS = (
    "request_json",
    "ir_json",
    "artifacts_json",
    "result_json",
    "error_json",
    "stage_timings_json",
)


def _job_dict(row: Any) -> dict[str, Any]:
    d = dict(row)
    for col in _JSON_COLUMNS:
        raw = d.get(col)
        d[col] = json.loads(raw) if raw else None
    d["cancel_requested"] = bool(d.get("cancel_requested"))
    return d


# --- create ----------------------------------------------------------------


def insert_job(
    tenant_id: str,
    problem_type: Optional[str],
    request: Optional[dict[str, Any]] = None,
    seed: Optional[int] = None,
    prompt_version: Optional[str] = None,
    job_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Insert a queued job (request JSON persisted); returns the job dict."""
    jid = job_id or str(uuid.uuid4())
    now = utcnow_iso()
    conn = connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO jobs(id, tenant_id, status, stage, problem_type,
                             request_json, stage_timings_json, prompt_version,
                             seed, attempts, cancel_requested, created_at)
            VALUES (?, ?, 'queued', NULL, ?, ?, '{}', ?, ?, 0, 0, ?)
            """,
            (
                jid,
                tenant_id,
                problem_type,
                json.dumps(request) if request is not None else None,
                prompt_version,
                seed,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone()
        return _job_dict(row)
    finally:
        conn.close()


# --- claim / transitions ---------------------------------------------------


def claim_next(db_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Atomically claim the oldest queued job: BEGIN IMMEDIATE, flip
    queued -> formulating, stamp started_at, return the claimed row.
    Returns None when the queue is empty. Exactly one concurrent claimer
    can win any given job."""
    conn = connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT id FROM jobs WHERE status = 'queued'"
                " ORDER BY created_at, id LIMIT 1"
            ).fetchone()
            if row is None:
                conn.execute("COMMIT")
                return None
            job_id = row["id"]
            cur = conn.execute(
                "UPDATE jobs SET status = 'formulating', stage = 'formulating',"
                " started_at = ? WHERE id = ? AND status = 'queued'",
                (utcnow_iso(), job_id),
            )
            if cur.rowcount != 1:  # pragma: no cover - guarded by the lock
                conn.execute("ROLLBACK")
                return None
            claimed = conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            conn.execute("COMMIT")
            return _job_dict(claimed)
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


def transition(
    job_id: str,
    status: Optional[str] = None,
    stage: Optional[str] = None,
    stage_name: Optional[str] = None,
    stage_ms: Optional[float] = None,
    db_path: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Move a job's status and/or stage; when (stage_name, stage_ms) is given
    the wall-ms is accumulated into stage_timings_json. Terminal statuses
    stamp finished_at. Returns the updated job (None if unknown id)."""
    conn = connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT status, started_at, stage_timings_json FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                conn.execute("COMMIT")
                return None
            sets: list[str] = []
            params: list[Any] = []
            if status is not None:
                sets.append("status = ?")
                params.append(status)
                if status in TERMINAL_STATUSES:
                    sets.append("finished_at = ?")
                    params.append(utcnow_iso())
                elif row["started_at"] is None and status != "queued":
                    sets.append("started_at = ?")
                    params.append(utcnow_iso())
            if stage is not None:
                sets.append("stage = ?")
                params.append(stage)
            if stage_name is not None and stage_ms is not None:
                timings = json.loads(row["stage_timings_json"] or "{}")
                timings[stage_name] = timings.get(stage_name, 0.0) + float(stage_ms)
                sets.append("stage_timings_json = ?")
                params.append(json.dumps(timings))
            if sets:
                conn.execute(
                    f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?",
                    (*params, job_id),
                )
            updated = conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            conn.execute("COMMIT")
            return _job_dict(updated)
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


def _set_json(
    job_id: str, column: str, obj: Any, db_path: Optional[str] = None
) -> None:
    conn = connect(db_path)
    try:
        conn.execute(
            f"UPDATE jobs SET {column} = ? WHERE id = ?",
            (json.dumps(obj) if obj is not None else None, job_id),
        )
    finally:
        conn.close()


def set_ir(job_id: str, ir: Any, db_path: Optional[str] = None) -> None:
    _set_json(job_id, "ir_json", ir, db_path)


def set_artifacts(job_id: str, artifacts: Any, db_path: Optional[str] = None) -> None:
    _set_json(job_id, "artifacts_json", artifacts, db_path)


def set_result(job_id: str, result: Any, db_path: Optional[str] = None) -> None:
    _set_json(job_id, "result_json", result, db_path)


def set_error(job_id: str, error: Any, db_path: Optional[str] = None) -> None:
    """Persist the {error_code, detail, stage} error object."""
    _set_json(job_id, "error_json", error, db_path)


def set_prompt_version(
    job_id: str, prompt_version: Optional[str], db_path: Optional[str] = None
) -> None:
    conn = connect(db_path)
    try:
        conn.execute(
            "UPDATE jobs SET prompt_version = ? WHERE id = ?",
            (prompt_version, job_id),
        )
    finally:
        conn.close()


# --- reads (tenant-scoped by construction) ---------------------------------


def get_job(
    job_id: str,
    tenant_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Fetch one job. When tenant_id is given the read is tenant-scoped:
    another tenant's job comes back as None (-> 404, never 403)."""
    conn = connect(db_path)
    try:
        if tenant_id is None:
            row = conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM jobs WHERE id = ? AND tenant_id = ?",
                (job_id, tenant_id),
            ).fetchone()
        return _job_dict(row) if row else None
    finally:
        conn.close()


def _encode_cursor(created_at: str, job_id: str) -> str:
    raw = f"{created_at}|{job_id}".encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_cursor(cursor: str) -> Optional[tuple[str, str]]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
        created_at, _, job_id = raw.partition("|")
        if not created_at or not job_id:
            return None
        return created_at, job_id
    except Exception:
        return None


def list_jobs(
    tenant_id: str,
    status: Optional[str] = None,
    limit: int = 20,
    cursor: Optional[str] = None,
    db_path: Optional[str] = None,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Tenant-scoped listing, newest first, keyset-paginated on
    (created_at, id) behind an opaque cursor. Returns (jobs, next_cursor);
    next_cursor is None on the last page. Invalid cursors are treated as
    'start from the top'. limit is clamped to [1, 100]."""
    limit = max(1, min(int(limit), 100))
    where = ["tenant_id = ?"]
    params: list[Any] = [tenant_id]
    if status is not None:
        where.append("status = ?")
        params.append(status)
    if cursor:
        decoded = _decode_cursor(cursor)
        if decoded is not None:
            where.append("(created_at < ? OR (created_at = ? AND id < ?))")
            params.extend([decoded[0], decoded[0], decoded[1]])
    sql = (
        f"SELECT * FROM jobs WHERE {' AND '.join(where)}"
        " ORDER BY created_at DESC, id DESC LIMIT ?"
    )
    params.append(limit + 1)
    conn = connect(db_path)
    try:
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()
    has_more = len(rows) > limit
    rows = rows[:limit]
    jobs = [_job_dict(r) for r in rows]
    next_cursor = (
        _encode_cursor(rows[-1]["created_at"], rows[-1]["id"])
        if has_more and rows
        else None
    )
    return jobs, next_cursor


# --- cancellation / restart safety / retention -----------------------------


def cancel_if_queued(
    job_id: str,
    tenant_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> bool:
    """Atomically cancel a still-queued job (queued -> cancelled). For jobs
    already running, sets cancel_requested=1 (best-effort abort between
    stages) and returns False. Returns True iff the cancel happened."""
    conn = connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            scope_sql = "" if tenant_id is None else " AND tenant_id = ?"
            scope: tuple[Any, ...] = () if tenant_id is None else (tenant_id,)
            cur = conn.execute(
                "UPDATE jobs SET status = 'cancelled', finished_at = ?,"
                " cancel_requested = 1"
                f" WHERE id = ? AND status = 'queued'{scope_sql}",
                (utcnow_iso(), job_id, *scope),
            )
            cancelled = cur.rowcount == 1
            if not cancelled:
                conn.execute(
                    "UPDATE jobs SET cancel_requested = 1"
                    f" WHERE id = ? AND status NOT IN ('succeeded','failed','cancelled')"
                    f"{scope_sql}",
                    (job_id, *scope),
                )
            conn.execute("COMMIT")
            return cancelled
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


def requeue_unfinished(
    max_attempts: int = 2, db_path: Optional[str] = None
) -> dict[str, int]:
    """Startup restart-safety: re-queue every mid-run job (claimed but not
    finished) with attempts += 1. Jobs still 'queued' never ran, so they are
    left untouched and accrue no attempts — restarts alone must not poison a
    job. Any queued job whose attempts exceed max_attempts is failed with an
    INTERNAL poison-guard error. Returns {'requeued': n, 'failed': m}."""
    now = utcnow_iso()
    poison_error = json.dumps(
        {
            "error_code": "INTERNAL",
            "detail": "job restarted too many times (poison guard)",
            "stage": None,
        }
    )
    conn = connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            cur = conn.execute(
                "UPDATE jobs SET status = 'queued', stage = NULL,"
                " started_at = NULL, attempts = attempts + 1"
                " WHERE status NOT IN ('queued','succeeded','failed','cancelled')"
            )
            touched = cur.rowcount
            cur = conn.execute(
                "UPDATE jobs SET status = 'failed', finished_at = ?,"
                " error_json = ?"
                " WHERE status = 'queued' AND attempts > ?",
                (now, poison_error, max_attempts),
            )
            failed = cur.rowcount
            conn.execute("COMMIT")
            return {"requeued": touched - failed, "failed": failed}
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


def purge_terminal_older_than(
    days: int, db_path: Optional[str] = None
) -> int:
    """Delete terminal jobs finished more than `days` days ago (retention).
    usage_events are intentionally kept for billing. Returns deleted count.
    days <= 0 is a no-op."""
    if days <= 0:
        return 0
    cutoff = (
        datetime.now(timezone.utc) - timedelta(days=days)
    ).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    conn = connect(db_path)
    try:
        cur = conn.execute(
            "DELETE FROM jobs WHERE status IN ('succeeded','failed','cancelled')"
            " AND finished_at IS NOT NULL AND finished_at < ?",
            (cutoff,),
        )
        return cur.rowcount
    finally:
        conn.close()


def queue_depth(db_path: Optional[str] = None) -> int:
    """Number of queued jobs (feeds the qopt_queue_depth gauge)."""
    conn = connect(db_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM jobs WHERE status = 'queued'"
        ).fetchone()
        return int(row["n"])
    finally:
        conn.close()


def count_jobs_since(
    tenant_id: str, since_iso: str, db_path: Optional[str] = None
) -> int:
    """Jobs submitted by a tenant since a timestamp (daily quota checks)."""
    conn = connect(db_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM jobs WHERE tenant_id = ? AND created_at >= ?",
            (tenant_id, since_iso),
        ).fetchone()
        return int(row["n"])
    finally:
        conn.close()
