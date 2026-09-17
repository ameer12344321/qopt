"""Dataset routes: the remote-intake path (SPEC section 5 "Datasets").

How a machine that is not this one gets a dataset here:

    POST   /v1/datasets                 open an upload session -> dataset_id
    PUT    /v1/datasets/{id}/content    stream a chunk at ?offset=N  (repeat)
    POST   /v1/datasets/{id}/complete   profile the blob -> status "ready"
    POST   /v1/jobs  {"data_ref": {"dataset_id": ...}}

**There is no size limit on this path.**  The body of a PUT is streamed
straight to disk in ``STREAM_BUFFER``-sized pieces on a worker thread, so a
request never costs more than one buffer of memory and the event loop never
blocks on a write.  ``QOPT_MAX_UPLOAD_BYTES`` exists but defaults to 0 (off);
with it off, the volume's free space is the only bound, and
``GET /v1/datasets`` reports what that is.

Chunking is also what makes this survive a reverse proxy: a dev tunnel that
hangs up after 60 s cannot kill an upload made of 8 MB requests, and a chunk
that *is* lost costs one retry, not the file -- ``next_offset`` on every ack
(and on the 409) says exactly where to resume from.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

import anyio.to_thread
from fastapi import APIRouter, Depends, Query, Request, Response, status

from app.api import schemas
from app.api.deps import rate_limit
from app.datasets import tabular
from app.errors import (
    DatasetInvalidError,
    DatasetNotFoundError,
    DatasetNotReadyError,
    UploadOffsetMismatchError,
    UploadTooLargeError,
    ValidationApiError,
)
from app.observability import log_event
from app.services import intake
from app.store import datasets as datasets_repo
from app.templates.registry import TEMPLATE_IDS, get_template

router = APIRouter(prefix="/v1/datasets", tags=["datasets"])

#: bytes buffered in the event loop before a write is handed to a thread.
#: The only memory an upload of any size costs.
STREAM_BUFFER = 4 * 1024 * 1024

#: entries shown when a built model is echoed back by the mapping preview
PREVIEW_ITEMS = 5


async def _stream_body_to_disk(request: Request, writer: Any) -> int:
    """Drain the request body into ``writer``, never holding more than one
    ``STREAM_BUFFER``.

    The buffer is emptied in fixed-size slices rather than "whatever has
    accumulated": an ASGI server is free to hand over the whole body in a
    single chunk, and appending that to a bytearray and writing it whole would
    make peak memory the *file* size again -- which is the one thing this route
    exists to avoid.  Each slice is written on a worker thread so the event
    loop stays free for other tenants while the disk works.

    Returns the blob's size.  On any failure the writer is closed first, so a
    dropped connection leaves the bytes that DID land on disk and the client
    resumes from ``next_offset`` instead of starting over.
    """
    buffer = bytearray()

    async def flush(force: bool = False) -> None:
        while len(buffer) >= STREAM_BUFFER or (force and buffer):
            piece = bytes(buffer[:STREAM_BUFFER])
            del buffer[:len(piece)]
            await anyio.to_thread.run_sync(writer.write, piece)

    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            buffer.extend(chunk)
            await flush()
        await flush(force=True)
    except BaseException:
        await anyio.to_thread.run_sync(writer.close)
        raise
    return await anyio.to_thread.run_sync(writer.close)


def _links(dataset_id: str) -> dict[str, str]:
    return {
        "upload_url": f"/v1/datasets/{dataset_id}/content",
        "complete_url": f"/v1/datasets/{dataset_id}/complete",
    }


def _info(row: dict[str, Any]) -> dict[str, Any]:
    """Row -> DatasetInfo.  ``next_offset`` is present while uploading so a
    client that lost its place can always ask where to resume."""
    out = {
        "dataset_id": row["id"],
        "filename": row.get("filename"),
        "status": row.get("status"),
        "kind": row.get("kind"),
        "size_bytes": int(row.get("size_bytes") or 0),
        "sha256": row.get("sha256"),
        "content_type": row.get("content_type"),
        "created_at": row.get("created_at"),
        "completed_at": row.get("completed_at"),
        "expires_at": row.get("expires_at"),
        "profile": row.get("profile_json"),
        "error": row.get("error_json"),
        "next_offset": None,
    }
    if row.get("status") == datasets_repo.STATUS_UPLOADING:
        out["next_offset"] = int(row.get("size_bytes") or 0)
    return out


# ---------------------------------------------------------------------------
# create / stream / complete
# ---------------------------------------------------------------------------


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=schemas.DatasetCreated,
    summary="Open a dataset upload session",
)
def create_dataset(
    payload: schemas.DatasetCreate,
    request: Request,
    tenant: dict[str, Any] = Depends(rate_limit),
) -> dict[str, Any]:
    settings = request.app.state.settings
    cap = int(settings.max_upload_bytes or 0)
    if cap and payload.size_bytes is not None and payload.size_bytes > cap:
        # refuse before a byte is sent rather than after the last one
        raise UploadTooLargeError(
            f"This file is {payload.size_bytes:,} bytes and this deployment caps one upload at "
            f"{cap:,} (QOPT_MAX_UPLOAD_BYTES). Nothing was uploaded.",
            details={"declared_bytes": payload.size_bytes, "max_upload_bytes": cap},
        )
    row = datasets_repo.create(
        tenant_id=str(tenant["id"]),
        filename=payload.filename,
        content_type=payload.content_type,
        declared_bytes=payload.size_bytes,
        blob_dir=settings.blob_dir,
        ttl_hours=int(settings.upload_session_ttl_h),
        db_path=settings.db_path,
    )
    log_event("dataset_created", tenant_id=tenant["id"], dataset_id=row["id"],
              filename=row["filename"], declared_bytes=payload.size_bytes)
    links = _links(row["id"])
    return {
        "dataset_id": row["id"],
        "status": row["status"],
        "chunk_size": int(settings.upload_chunk_bytes),
        "max_upload_bytes": cap,
        "upload_url": links["upload_url"],
        "complete_url": links["complete_url"],
        "expires_at": row.get("expires_at"),
    }


@router.put(
    "/{dataset_id}/content",
    response_model=schemas.DatasetChunkAck,
    summary="Stream one chunk of the dataset at ?offset=N",
    responses={
        409: {"description": "UPLOAD_OFFSET_MISMATCH - resume from details.expected_offset"},
        413: {"description": "UPLOAD_TOO_LARGE"},
    },
)
async def put_content(
    dataset_id: str,
    request: Request,
    tenant: dict[str, Any] = Depends(rate_limit),
    offset: int = Query(default=0, ge=0, description="byte offset this chunk starts at"),
) -> dict[str, Any]:
    """Append the request body to the blob, starting at ``offset``.

    The body is never materialized: it is consumed from the ASGI stream in
    ``STREAM_BUFFER`` pieces, each handed to a worker thread so the event loop
    stays free for other tenants' requests while the disk works.
    """
    settings = request.app.state.settings
    tenant_id = str(tenant["id"])
    row = datasets_repo.get(dataset_id, tenant_id, db_path=settings.db_path)
    if row is None:
        raise DatasetNotFoundError(
            f"No dataset {dataset_id!r} for this tenant.", details={"dataset_id": dataset_id}
        )
    if row["status"] != datasets_repo.STATUS_UPLOADING:
        raise DatasetNotReadyError(
            f"Dataset {dataset_id} is {row['status']} and is not accepting more bytes. "
            "Open a new upload session to replace it.",
            details={"dataset_id": dataset_id, "dataset_status": row["status"]},
        )

    cap = int(settings.max_upload_bytes or 0)
    try:
        writer = await anyio.to_thread.run_sync(
            lambda: datasets_repo.open_writer(row, offset, max_upload_bytes=cap,
                                              db_path=settings.db_path)
        )
    except datasets_repo.UploadOffsetMismatch as exc:
        raise UploadOffsetMismatchError(
            f"Chunk starts at byte {exc.got} but only {exc.expected:,} bytes have been "
            f"received, so a chunk was lost. Resume from byte {exc.expected}.",
            details={"dataset_id": dataset_id, "expected_offset": exc.expected,
                     "got_offset": exc.got, "next_offset": exc.expected},
        ) from None

    try:
        size = await _stream_body_to_disk(request, writer)
    except datasets_repo.UploadTooLarge as exc:
        raise UploadTooLargeError(
            f"This upload reached {exc.attempted:,} bytes, past this deployment's "
            f"{exc.limit:,}-byte cap (QOPT_MAX_UPLOAD_BYTES).",
            details={"dataset_id": dataset_id, "max_upload_bytes": exc.limit},
        ) from None
    await anyio.to_thread.run_sync(
        lambda: datasets_repo.set_size(dataset_id, tenant_id, size, settings.db_path)
    )
    return {
        "dataset_id": dataset_id,
        "received_bytes": size,
        "next_offset": size,
        "complete_url": _links(dataset_id)["complete_url"],
    }


@router.post(
    "/{dataset_id}/complete",
    response_model=schemas.DatasetInfo,
    summary="Finish an upload: read the header, count the rows, mark it ready",
)
async def complete_dataset(
    dataset_id: str,
    request: Request,
    payload: Optional[schemas.DatasetComplete] = None,
    tenant: dict[str, Any] = Depends(rate_limit),
) -> dict[str, Any]:
    """Profile the blob once and record what it is.

    The profile (columns, which are numeric, row count, a preview window) is
    everything a mapping UI needs, and none of it grows with the file -- which
    is how a remote browser maps a 40 GB CSV without downloading any of it.
    """
    settings = request.app.state.settings
    tenant_id = str(tenant["id"])
    row = datasets_repo.get(dataset_id, tenant_id, db_path=settings.db_path)
    if row is None:
        raise DatasetNotFoundError(
            f"No dataset {dataset_id!r} for this tenant.", details={"dataset_id": dataset_id}
        )
    if row["status"] == datasets_repo.STATUS_READY:
        return _info(row)  # idempotent: completing twice is not an error

    blob = str(row["blob_path"])
    declared = row.get("declared_bytes")
    size = int(row.get("size_bytes") or 0)
    if size == 0:
        raise DatasetInvalidError(
            "No bytes were received for this dataset; PUT the file to "
            f"/v1/datasets/{dataset_id}/content before completing it.",
            details={"dataset_id": dataset_id},
        )
    if declared is not None and int(declared) != size:
        raise DatasetInvalidError(
            f"This upload is incomplete: {size:,} of {int(declared):,} declared bytes arrived. "
            f"Resume from byte {size} and complete again.",
            details={"dataset_id": dataset_id, "received_bytes": size,
                     "declared_bytes": int(declared), "next_offset": size},
        )

    digest: Optional[str] = None
    want = payload.sha256 if payload is not None else None
    if want:
        digest = await anyio.to_thread.run_sync(datasets_repo.sha256_of, blob)
        if digest.lower() != want.lower():
            raise DatasetInvalidError(
                "The uploaded bytes do not match the sha256 you sent, so the file is corrupt "
                "in transit. Re-upload it.",
                details={"dataset_id": dataset_id, "expected_sha256": want, "actual_sha256": digest},
            )

    try:
        profile = await anyio.to_thread.run_sync(
            lambda: tabular.profile(
                blob, str(row["filename"]),
                preview_rows=int(settings.dataset_preview_rows),
                max_json_bytes=int(settings.max_json_object_bytes),
            )
        )
    except tabular.DatasetReadError as exc:
        error = {"error_code": "DATASET_INVALID", "detail": str(exc)}
        await anyio.to_thread.run_sync(
            lambda: datasets_repo.mark_failed(dataset_id, tenant_id, error, db_path=settings.db_path)
        )
        raise DatasetInvalidError(
            f"The uploaded file could not be read: {exc}",
            details={"dataset_id": dataset_id, "filename": row.get("filename")},
        ) from None

    updated = await anyio.to_thread.run_sync(
        lambda: datasets_repo.mark_ready(dataset_id, tenant_id, profile, digest,
                                         db_path=settings.db_path)
    )
    log_event("dataset_ready", tenant_id=tenant["id"], dataset_id=dataset_id,
              size_bytes=size, n_rows=profile.get("n_rows"), format=profile.get("format"))
    return _info(updated or row)


@router.post(
    "/upload",
    status_code=status.HTTP_201_CREATED,
    response_model=schemas.DatasetInfo,
    summary="One-shot upload (create + stream + complete in a single request)",
)
async def upload_dataset(
    request: Request,
    tenant: dict[str, Any] = Depends(rate_limit),
    filename: str = Query(..., min_length=1, max_length=255),
    content_type: Optional[str] = Query(default=None, max_length=255),
) -> dict[str, Any]:
    """Convenience for curl, scripts and the MCP tool.

    Still streamed to disk, so it has no size limit of its own -- but it is
    one long request, so a proxy with an idle timeout (a dev tunnel cuts at
    60 s) will kill a big one mid-flight.  For anything that will not finish
    comfortably inside that window, use the chunked route above.
    """
    settings = request.app.state.settings
    tenant_id = str(tenant["id"])
    cap = int(settings.max_upload_bytes or 0)
    row = datasets_repo.create(
        tenant_id=tenant_id, filename=filename, content_type=content_type,
        blob_dir=settings.blob_dir, ttl_hours=int(settings.upload_session_ttl_h),
        db_path=settings.db_path,
    )
    dataset_id = row["id"]
    writer = await anyio.to_thread.run_sync(
        lambda: datasets_repo.open_writer(row, 0, max_upload_bytes=cap, db_path=settings.db_path)
    )
    try:
        size = await _stream_body_to_disk(request, writer)
    except datasets_repo.UploadTooLarge as exc:
        raise UploadTooLargeError(
            f"This upload reached {exc.attempted:,} bytes, past this deployment's "
            f"{exc.limit:,}-byte cap (QOPT_MAX_UPLOAD_BYTES).",
            details={"dataset_id": dataset_id, "max_upload_bytes": exc.limit},
        ) from None
    await anyio.to_thread.run_sync(
        lambda: datasets_repo.set_size(dataset_id, tenant_id, size, settings.db_path)
    )
    return await complete_dataset(dataset_id, request, None, tenant)


# ---------------------------------------------------------------------------
# read / list / delete
# ---------------------------------------------------------------------------


@router.get("", response_model=schemas.DatasetList, summary="List your datasets")
def list_datasets(
    request: Request,
    tenant: dict[str, Any] = Depends(rate_limit),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    cursor: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    settings = request.app.state.settings
    if status_filter is not None and status_filter not in schemas.DATASET_STATUSES:
        raise ValidationApiError(
            f"unknown status {status_filter!r}; one of: {', '.join(schemas.DATASET_STATUSES)}",
            errors=[{"code": "SCHEMA_ERROR", "path": "query.status", "message": "unknown status"}],
        )
    rows, next_cursor = datasets_repo.list_datasets(
        str(tenant["id"]), status=status_filter, limit=limit, cursor=cursor,
        db_path=settings.db_path,
    )
    return {"datasets": [_info(r) for r in rows], "next_cursor": next_cursor}


@router.get("/{dataset_id}", response_model=schemas.DatasetInfo, summary="Dataset metadata and column profile")
def get_dataset(
    dataset_id: str, request: Request, tenant: dict[str, Any] = Depends(rate_limit)
) -> dict[str, Any]:
    settings = request.app.state.settings
    row = datasets_repo.get(dataset_id, str(tenant["id"]), db_path=settings.db_path)
    if row is None:
        raise DatasetNotFoundError(
            f"No dataset {dataset_id!r} for this tenant.", details={"dataset_id": dataset_id}
        )
    return _info(row)


@router.delete("/{dataset_id}", response_model=schemas.DatasetDeleted, summary="Delete a dataset and its file")
def delete_dataset(
    dataset_id: str, request: Request, tenant: dict[str, Any] = Depends(rate_limit)
) -> dict[str, Any]:
    settings = request.app.state.settings
    ok = datasets_repo.delete(dataset_id, str(tenant["id"]), db_path=settings.db_path)
    if not ok:
        raise DatasetNotFoundError(
            f"No dataset {dataset_id!r} for this tenant.", details={"dataset_id": dataset_id}
        )
    log_event("dataset_deleted", tenant_id=tenant["id"], dataset_id=dataset_id)
    return {"dataset_id": dataset_id, "deleted": True}


# ---------------------------------------------------------------------------
# mapping dry run
# ---------------------------------------------------------------------------


@router.post(
    "/{dataset_id}/preview-mapping",
    response_model=schemas.MappingPreview,
    summary="Dry-run a column mapping: build the model, report its size, queue nothing",
)
async def preview_mapping(
    dataset_id: str,
    payload: schemas.MappingPreviewRequest,
    request: Request,
    tenant: dict[str, Any] = Depends(rate_limit),
) -> dict[str, Any]:
    """Answer "will this mapping work, and how big is it" before a job exists.

    The full file is read (that is the only honest way to answer), the model is
    built and measured, and then thrown away.  Errors are the same
    ``DATASET_INVALID`` a submit would raise, so a customer fixes the mapping
    here instead of against a failed job.
    """
    settings = request.app.state.settings
    problem_type = str(payload.problem_type)

    ref = SimpleNamespace(
        dataset_id=dataset_id,
        mapping=payload.mapping,
        options=payload.options,
        secondary_dataset_id=payload.secondary_dataset_id,
    )
    data, assumptions, _ = await anyio.to_thread.run_sync(
        lambda: intake.build_from_ref(ref, str(tenant["id"]), problem_type, settings)
    )
    data_bytes = intake.check_materialized_size(data, settings)

    n_vars: Optional[int] = None
    if problem_type in TEMPLATE_IDS:
        try:
            n_vars = int(get_template(problem_type).size_estimate(data))
        except Exception:  # noqa: BLE001 - the estimate is advisory here
            n_vars = None

    preview: dict[str, Any] = {}
    truncated = False
    for key, value in data.items():
        if isinstance(value, list) and len(value) > PREVIEW_ITEMS:
            preview[key] = value[:PREVIEW_ITEMS]
            truncated = True
        else:
            preview[key] = value
    if truncated:
        preview["_note"] = f"lists truncated to the first {PREVIEW_ITEMS} entries for display"

    return {
        "dataset_id": dataset_id,
        "problem_type": problem_type,
        "valid": True,
        "n_binary_vars": n_vars,
        "max_vars": int(settings.max_vars),
        "assumptions": assumptions,
        "data_preview": preview,
        "data_bytes": data_bytes,
        "truncated": truncated,
    }


__all__ = ["router"]
