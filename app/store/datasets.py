"""Dataset repository: blobs on disk, metadata in SQLite (SPEC section 8.1).

A dataset row never holds the bytes -- only where they are, how many arrived
and what shape the server read out of them.  That split is what makes the
upload unbounded: ``append_chunk`` copies a request stream straight into the
blob in fixed-size buffers, so a 40 GB file costs the same resident memory as
a 40 KB one.

Tenancy is enforced *here*, not in the router: every read and write takes a
``tenant_id`` and is filtered on it, so another tenant's dataset is
indistinguishable from a missing one (security review F-03's rule for jobs,
applied to datasets).

Resumable protocol
------------------
``append_chunk`` is offset-addressed and idempotent:

* ``offset == size``  -> append, the normal case;
* ``offset < size``   -> that range already landed (a retried chunk after a
  dropped connection); the write is skipped and the current size returned;
* ``offset > size``   -> a chunk was lost; ``UploadOffsetMismatch`` carries
  the offset the client must resume from.

No single request has to survive a proxy's idle timeout, which is what makes
this work through a dev tunnel that hangs up at 60 s.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, BinaryIO, Iterable, Optional

from app.store.db import connect, utcnow_iso

COPY_BUFFER = 1024 * 1024
STATUS_UPLOADING = "uploading"
STATUS_READY = "ready"
STATUS_FAILED = "failed"

#: One lock per dataset id, so two chunks of the same upload cannot interleave
#: their seek+write.  Keyed weakly by id; a dataset's lock is dropped when the
#: upload completes.
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


class UploadOffsetMismatch(Exception):
    """A chunk arrived at an offset past the end of the blob."""

    def __init__(self, expected: int, got: int) -> None:
        super().__init__(f"expected offset {expected}, got {got}")
        self.expected = expected
        self.got = got


class UploadTooLarge(Exception):
    """The blob would exceed ``QOPT_MAX_UPLOAD_BYTES``."""

    def __init__(self, limit: int, attempted: int) -> None:
        super().__init__(f"upload would reach {attempted} bytes, limit {limit}")
        self.limit = limit
        self.attempted = attempted


def _lock_for(dataset_id: str) -> threading.Lock:
    with _LOCKS_GUARD:
        lock = _LOCKS.get(dataset_id)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[dataset_id] = lock
        return lock


def _release_lock(dataset_id: str) -> None:
    with _LOCKS_GUARD:
        _LOCKS.pop(dataset_id, None)


def _row_dict(row: Any) -> dict[str, Any]:
    if row is None:
        return {}
    out = dict(row)
    for key in ("profile_json", "error_json"):
        raw = out.get(key)
        if isinstance(raw, str) and raw:
            try:
                out[key] = json.loads(raw)
            except ValueError:
                out[key] = None
        elif not raw:
            out[key] = None
    return out


def safe_filename(name: str) -> str:
    """Keep a recognisable name for display; never let it steer a path.

    The blob's location is derived from the dataset id alone, so this value is
    cosmetic -- but it is echoed back to clients, so path separators and
    control characters come out anyway.
    """
    base = os.path.basename(str(name or "dataset")).strip()
    cleaned = "".join(ch for ch in base if ch.isprintable() and ch not in '\\/:*?"<>|')
    cleaned = cleaned.strip(". ") or "dataset"
    return cleaned[:200]


def blob_path_for(blob_dir: str, dataset_id: str) -> str:
    """``<blob_dir>/<aa>/<dataset_id>.bin`` -- sharded so one directory never
    holds a hundred thousand entries."""
    shard = dataset_id[:2] or "00"
    return os.path.join(blob_dir, shard, f"{dataset_id}.bin")


# ---------------------------------------------------------------------------
# create / read
# ---------------------------------------------------------------------------


def create(
    tenant_id: str,
    filename: str,
    content_type: Optional[str] = None,
    declared_bytes: Optional[int] = None,
    blob_dir: str = "./qopt_data/datasets",
    ttl_hours: int = 48,
    dataset_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Open an upload session; the blob file is created empty."""
    did = dataset_id or uuid.uuid4().hex
    path = blob_path_for(blob_dir, did)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb"):
        pass
    now = utcnow_iso()
    expires = (
        datetime.now(timezone.utc) + timedelta(hours=max(1, int(ttl_hours)))
    ).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    conn = connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO datasets(id, tenant_id, filename, content_type, kind, status,
                                 size_bytes, declared_bytes, blob_path, created_at, expires_at)
            VALUES (?, ?, ?, ?, NULL, ?, 0, ?, ?, ?, ?)
            """,
            (did, tenant_id, safe_filename(filename), content_type, STATUS_UPLOADING,
             declared_bytes, path, now, expires),
        )
        return _row_dict(conn.execute("SELECT * FROM datasets WHERE id = ?", (did,)).fetchone())
    finally:
        conn.close()


def get(dataset_id: str, tenant_id: str, db_path: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Tenant-scoped fetch; another tenant's dataset reads as missing."""
    conn = connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM datasets WHERE id = ? AND tenant_id = ?", (dataset_id, tenant_id)
        ).fetchone()
        return _row_dict(row) if row is not None else None
    finally:
        conn.close()


def list_datasets(
    tenant_id: str,
    status: Optional[str] = None,
    limit: int = 20,
    cursor: Optional[str] = None,
    db_path: Optional[str] = None,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Newest first, keyset-paginated on ``(created_at, id)`` like jobs."""
    limit = max(1, min(100, int(limit)))
    clauses = ["tenant_id = ?"]
    params: list[Any] = [tenant_id]
    if status:
        clauses.append("status = ?")
        params.append(status)
    decoded = _decode_cursor(cursor) if cursor else None
    if decoded is not None:
        clauses.append("(created_at < ? OR (created_at = ? AND id < ?))")
        params.extend([decoded[0], decoded[0], decoded[1]])
    conn = connect(db_path)
    try:
        rows = conn.execute(
            f"SELECT * FROM datasets WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at DESC, id DESC LIMIT ?",
            (*params, limit + 1),
        ).fetchall()
    finally:
        conn.close()
    out = [_row_dict(r) for r in rows[:limit]]
    next_cursor = None
    if len(rows) > limit and out:
        next_cursor = _encode_cursor(out[-1]["created_at"], out[-1]["id"])
    return out, next_cursor


def _encode_cursor(created_at: str, dataset_id: str) -> str:
    raw = json.dumps({"c": created_at, "i": dataset_id}, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(cursor: str) -> Optional[tuple[str, str]]:
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        obj = json.loads(base64.urlsafe_b64decode(padded.encode()).decode())
        return str(obj["c"]), str(obj["i"])
    except Exception:  # noqa: BLE001 - a malformed cursor is simply ignored
        return None


# ---------------------------------------------------------------------------
# chunked write
# ---------------------------------------------------------------------------


class BlobWriter:
    """A held-open append cursor into one dataset blob.

    Exists so an async request handler can stream a body to disk without ever
    blocking the event loop: the handler awaits ``request.stream()``, buffers
    into a bounded ``bytearray``, and hands each full buffer to ``write`` on a
    worker thread.  Peak resident bytes are one buffer, whatever the file size.

    The per-dataset lock is held for the writer's whole life, so two chunks of
    the same upload can never interleave their seek+write.  ``close`` always
    releases it.
    """

    def __init__(
        self,
        dataset_id: str,
        tenant_id: str,
        path: str,
        offset: int,
        max_upload_bytes: int = 0,
        db_path: Optional[str] = None,
    ) -> None:
        self.dataset_id = dataset_id
        self.tenant_id = tenant_id
        self.path = path
        self.max_upload_bytes = int(max_upload_bytes or 0)
        self.db_path = db_path
        self.written = 0
        self.skipping = False
        self._lock = _lock_for(dataset_id)
        self._lock.acquire()
        self._fh: Optional[BinaryIO] = None
        try:
            self.start_size = os.path.getsize(path) if os.path.exists(path) else 0
            if offset > self.start_size:
                raise UploadOffsetMismatch(expected=self.start_size, got=offset)
            if offset < self.start_size:
                # this range already landed (a retried chunk after a dropped
                # connection): accept and discard the bytes, report no growth
                self.skipping = True
                return
            self._fh = open(path, "r+b")
            self._fh.seek(offset)
        except BaseException:
            self._lock.release()
            raise

    @property
    def size(self) -> int:
        return self.start_size + self.written

    def write(self, data: bytes) -> None:
        if self.skipping or not data:
            return
        if self.max_upload_bytes and (self.size + len(data)) > self.max_upload_bytes:
            raise UploadTooLarge(self.max_upload_bytes, self.size + len(data))
        assert self._fh is not None
        self._fh.write(data)
        self.written += len(data)

    def close(self, sync: bool = True) -> int:
        """Flush, fsync, release the lock; returns the blob's size."""
        try:
            if self._fh is not None:
                self._fh.flush()
                if sync:
                    os.fsync(self._fh.fileno())
                self._fh.close()
                self._fh = None
        finally:
            try:
                self._lock.release()
            except RuntimeError:  # pragma: no cover - already released
                pass
        return self.size


def open_writer(
    row: dict[str, Any],
    offset: int,
    max_upload_bytes: int = 0,
    db_path: Optional[str] = None,
) -> BlobWriter:
    """Blocking; call it from a worker thread in an async handler."""
    if row.get("status") != STATUS_UPLOADING:
        raise ValueError(f"dataset {row.get('id')} is {row.get('status')}, not accepting more bytes")
    return BlobWriter(
        dataset_id=str(row["id"]),
        tenant_id=str(row["tenant_id"]),
        path=str(row["blob_path"]),
        offset=int(offset),
        max_upload_bytes=max_upload_bytes,
        db_path=db_path,
    )


def append_chunk(
    dataset_id: str,
    tenant_id: str,
    chunks: Iterable[bytes],
    offset: int,
    max_upload_bytes: int = 0,
    db_path: Optional[str] = None,
) -> dict[str, Any]:
    """Synchronous whole-chunk append (tests, scripts, the one-shot route).

    ``chunks`` is an iterable of byte strings, so nothing larger than one
    buffer is ever resident.  Returns the dataset row with its new size.
    """
    row = get(dataset_id, tenant_id, db_path=db_path)
    if row is None:
        return {}
    writer = open_writer(row, offset, max_upload_bytes=max_upload_bytes, db_path=db_path)
    try:
        for chunk in chunks:
            writer.write(chunk)
    finally:
        size = writer.close()
    return set_size(dataset_id, tenant_id, size, db_path)


def set_size(
    dataset_id: str, tenant_id: str, size: int, db_path: Optional[str] = None
) -> dict[str, Any]:
    """Record how many bytes the blob now holds; returns the refreshed row."""
    conn = connect(db_path)
    try:
        conn.execute(
            "UPDATE datasets SET size_bytes = ? WHERE id = ? AND tenant_id = ?",
            (int(size), dataset_id, tenant_id),
        )
    finally:
        conn.close()
    row = get(dataset_id, tenant_id, db_path=db_path)
    return row or {}


def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(COPY_BUFFER)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def mark_ready(
    dataset_id: str,
    tenant_id: str,
    profile: dict[str, Any],
    sha256: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    conn = connect(db_path)
    try:
        conn.execute(
            """
            UPDATE datasets
               SET status = ?, kind = ?, profile_json = ?, sha256 = ?,
                   completed_at = ?, error_json = NULL
             WHERE id = ? AND tenant_id = ?
            """,
            (STATUS_READY, str(profile.get("kind") or "table"),
             json.dumps(profile, default=str), sha256, utcnow_iso(), dataset_id, tenant_id),
        )
    finally:
        conn.close()
    _release_lock(dataset_id)
    return get(dataset_id, tenant_id, db_path=db_path)


def mark_failed(
    dataset_id: str, tenant_id: str, error: dict[str, Any], db_path: Optional[str] = None
) -> Optional[dict[str, Any]]:
    conn = connect(db_path)
    try:
        conn.execute(
            "UPDATE datasets SET status = ?, error_json = ?, completed_at = ? "
            "WHERE id = ? AND tenant_id = ?",
            (STATUS_FAILED, json.dumps(error, default=str), utcnow_iso(), dataset_id, tenant_id),
        )
    finally:
        conn.close()
    _release_lock(dataset_id)
    return get(dataset_id, tenant_id, db_path=db_path)


def delete(dataset_id: str, tenant_id: str, db_path: Optional[str] = None) -> bool:
    """Remove the row and the blob.  Returns False when there was nothing to
    delete for this tenant."""
    row = get(dataset_id, tenant_id, db_path=db_path)
    if row is None:
        return False
    conn = connect(db_path)
    try:
        conn.execute("DELETE FROM datasets WHERE id = ? AND tenant_id = ?", (dataset_id, tenant_id))
    finally:
        conn.close()
    _release_lock(dataset_id)
    path = str(row.get("blob_path") or "")
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:  # pragma: no cover - a locked file is not worth failing over
            pass
    return True


def purge_expired(db_path: Optional[str] = None) -> dict[str, int]:
    """Drop abandoned upload sessions whose TTL has passed.  Ready datasets
    are never touched here -- they are the customer's data."""
    now = utcnow_iso()
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, tenant_id, blob_path FROM datasets "
            "WHERE status = ? AND expires_at IS NOT NULL AND expires_at < ?",
            (STATUS_UPLOADING, now),
        ).fetchall()
        ids = [str(r["id"]) for r in rows]
        for row in rows:
            path = str(row["blob_path"] or "")
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:  # pragma: no cover
                    pass
        if ids:
            conn.execute(
                f"DELETE FROM datasets WHERE id IN ({','.join('?' * len(ids))})", ids
            )
    finally:
        conn.close()
    for did in ids:
        _release_lock(did)
    return {"expired_uploads_deleted": len(ids)}


# ---------------------------------------------------------------------------
# materialized job data
# ---------------------------------------------------------------------------


def materialized_path(materialized_dir: str, job_id: str) -> str:
    return os.path.join(materialized_dir, job_id[:2] or "00", f"{job_id}.json")


def write_materialized(materialized_dir: str, job_id: str, data: Any) -> tuple[str, int]:
    """Persist a job's built ``data`` object next to the datasets it came from.

    Written whole rather than into ``jobs.request_json`` because a mapping can
    legitimately produce a model far larger than a request body ever is -- a
    10 000-asset portfolio carries a 10^8-entry covariance matrix -- and a
    SQLite TEXT column is the wrong home for that.
    """
    path = materialized_path(materialized_dir, job_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, separators=(",", ":"), default=str)
    os.replace(tmp, path)
    return path, os.path.getsize(path)


def read_materialized(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def delete_materialized(materialized_dir: str, job_id: str) -> None:
    path = materialized_path(materialized_dir, job_id)
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:  # pragma: no cover
            pass


def disk_usage(data_dir: str) -> dict[str, Any]:
    """Free/total bytes on the volume holding ``data_dir`` -- the honest answer
    to "how big can my upload be" when there is no configured cap."""
    target = data_dir if os.path.isdir(data_dir) else os.path.dirname(os.path.abspath(data_dir)) or "."
    try:
        usage = shutil.disk_usage(target)
        return {"total_bytes": usage.total, "free_bytes": usage.free, "path": target}
    except OSError:  # pragma: no cover
        return {"total_bytes": None, "free_bytes": None, "path": target}


__all__ = [
    "STATUS_FAILED", "STATUS_READY", "STATUS_UPLOADING",
    "UploadOffsetMismatch", "UploadTooLarge",
    "BlobWriter", "append_chunk", "blob_path_for", "create", "delete", "delete_materialized",
    "disk_usage", "get", "list_datasets", "mark_failed", "mark_ready",
    "materialized_path", "open_writer", "purge_expired", "read_materialized",
    "safe_filename", "set_size",
    "sha256_of", "write_materialized",
]
