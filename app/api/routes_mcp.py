"""MCP endpoint: ``POST /mcp``, JSON-RPC 2.0 (Streamable HTTP transport).

This is not a second API.  Every tool here is a thin wrapper over a ``/v1``
route, authenticated by the same ``X-API-Key`` header and scoped to the same
tenant by the same repository calls, so an agent can reach exactly what a
browser can reach and nothing more.  It exists because the people who submit
work to this box are not all using the dashboard: some of them are driving an
assistant, and an assistant speaks MCP.

Transport notes
---------------
* One HTTP POST per JSON-RPC message, ``application/json`` in and out.  No SSE
  stream is opened: every method here answers immediately, and a client that
  asks for one gets a plain JSON response instead, which the specification
  permits.
* Notifications (no ``id``) are answered ``202 Accepted`` with an empty body.
* Batches are supported: an array in, an array of the non-notification
  responses out.
* Tool *execution* failures come back as a normal result with
  ``isError: true`` and the problem detail as text, so the model can read the
  reason and fix its call.  Only protocol failures (bad method, malformed
  request) are JSON-RPC ``error`` objects.

For a dataset of any real size an agent should still use the REST chunked
upload: MCP carries bytes base64-encoded, which costs a third more on the
wire, and the JSON-RPC envelope has to be parsed whole.
"""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace
from typing import Any, Optional

import anyio.to_thread
from fastapi import APIRouter, Depends, Request, Response

from app import __version__
from app.api import schemas
from app.api.deps import rate_limit
from app.config import Settings
from app.errors import QoptError, ValidationApiError
from app.observability import get_request_id, log_event
from app.services import intake
from app.store import datasets as datasets_repo
from app.store import jobs as jobs_repo
from app.templates.registry import TEMPLATE_IDS, get_template

router = APIRouter(tags=["mcp"], include_in_schema=False)

SERVER_NAME = "qopt"
#: protocol revisions this endpoint implements; the newest is the default.
SUPPORTED_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
LATEST_PROTOCOL = SUPPORTED_PROTOCOLS[0]

# JSON-RPC 2.0 reserved codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


# ---------------------------------------------------------------------------
# tool catalog
# ---------------------------------------------------------------------------

_STR = {"type": "string"}
_OBJ = {"type": "object", "additionalProperties": True}
_DATA_REF = {
    "type": "object",
    "properties": {
        "dataset_id": _STR,
        "mapping": _OBJ,
        "options": _OBJ,
        "secondary_dataset_id": _STR,
    },
    "required": ["dataset_id"],
    "additionalProperties": False,
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "qopt_list_templates",
        "description": (
            "List the optimization templates this deployment can solve and the dataset "
            "shape each one expects. Call this before building a job if you are unsure "
            "which template a problem is."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "qopt_upload_dataset",
        "description": (
            "Upload a dataset to the solver machine, in one call or in chunks. Pass `content` "
            "for text (CSV/TSV/NDJSON/JSON) or `content_base64` for bytes. To send a large "
            "file, call repeatedly with rising `offset` and `final=false`, then once with "
            "`final=true`. Returns the dataset_id and, once final, the column profile. For "
            "files above a few hundred MB prefer the REST route (PUT /v1/datasets/{id}/content), "
            "which streams raw bytes instead of base64."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "filename": {**_STR, "description": "e.g. items.csv - the extension picks the reader"},
                "content": {**_STR, "description": "text payload for this chunk"},
                "content_base64": {**_STR, "description": "base64 payload for this chunk"},
                "dataset_id": {**_STR, "description": "omit on the first chunk; required after"},
                "offset": {"type": "integer", "minimum": 0, "description": "byte offset of this chunk"},
                "final": {"type": "boolean", "description": "true completes and profiles the upload"},
            },
            "required": ["filename"],
            "additionalProperties": False,
        },
    },
    {
        "name": "qopt_list_datasets",
        "description": "List datasets uploaded under this API key, newest first.",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 100}},
            "additionalProperties": False,
        },
    },
    {
        "name": "qopt_get_dataset",
        "description": (
            "Full profile of one uploaded dataset: columns, which are numeric, row count and "
            "a preview window. This is how you decide what to map each template field to."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"dataset_id": _STR},
            "required": ["dataset_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "qopt_preview_mapping",
        "description": (
            "Dry-run a column mapping against an uploaded dataset: builds the model, reports "
            "its binary-variable count and the assumptions the mapping made, and queues "
            "nothing. Use it to check a mapping before spending a job on it."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "dataset_id": _STR,
                "problem_type": {**_STR, "enum": list(TEMPLATE_IDS)},
                "mapping": _OBJ,
                "options": _OBJ,
                "secondary_dataset_id": _STR,
            },
            "required": ["dataset_id", "problem_type"],
            "additionalProperties": False,
        },
    },
    {
        "name": "qopt_formulate",
        "description": (
            "Build the model for a request without solving it. With problem_type 'auto' and "
            "data_ref pointing at an uploaded table (no mapping), the formulation engine reads "
            "the request in plain English or Malay: every sentence becomes a requirement, the "
            "columns are bound, extra rules become side constraints, and you get back a "
            "restatement to confirm, a review, any open questions and the `trace`. Show the "
            "restatement to the person who asked; once they confirm it, pass the trace to "
            "qopt_submit_job as confirmed_trace to solve exactly that. Any other request "
            "(a named template with data or data_ref) is previewed the same way; add "
            "options.assist to have the language model check the text against that data "
            "both ways and add the text's extra rules, then pass its `assist` to "
            "qopt_submit_job as confirmed_assist (with acknowledge_mismatches once the "
            "person has seen any mismatch)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "problem_text": {**_STR, "description": "what to optimize, stating a direction"},
                "problem_type": {**_STR, "enum": ["auto", *TEMPLATE_IDS, "generic"]},
                "data": _OBJ,
                "data_ref": _DATA_REF,
                "options": _OBJ,
            },
            "required": ["problem_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "qopt_submit_job",
        "description": (
            "Queue an optimization job. `problem_text` must state a direction (minimize or "
            "maximize). Supply either `data` inline or `data_ref` pointing at an uploaded "
            "dataset. An uploaded table under problem_type 'auto' also needs `confirmed_trace`: "
            "the trace qopt_formulate returned, sent back unchanged. Returns a job_id "
            "immediately; poll qopt_job_status."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "problem_text": {**_STR, "description": "what to optimize, stating a direction"},
                "problem_type": {**_STR, "enum": ["auto", *TEMPLATE_IDS, "generic"]},
                "data": _OBJ,
                "data_ref": _DATA_REF,
                "options": _OBJ,
                "confirmed_trace": {
                    **_OBJ,
                    "description": "the trace qopt_formulate returned for this table, unchanged",
                },
                "confirmed_assist": {
                    **_OBJ,
                    "description": "the check qopt_formulate returned with options.assist, unchanged",
                },
                "acknowledge_mismatches": {
                    "type": "boolean",
                    "description": "true only after the person saw the check's mismatches and chose to solve anyway",
                },
            },
            "required": ["problem_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "qopt_job_status",
        "description": "Status and per-stage timings for one job.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": _STR},
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "qopt_job_result",
        "description": (
            "The finished result: the assignment, the objective recomputed from the model, "
            "the feasibility certificate, the classical baseline and any warnings. Returns "
            "the job's current status instead if it has not finished."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": _STR},
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
]

TOOLS_BY_NAME = {t["name"]: t for t in TOOLS}


# ---------------------------------------------------------------------------
# tool implementations (blocking; run on a worker thread)
# ---------------------------------------------------------------------------


def _tool_list_templates(args: dict[str, Any], tenant: dict[str, Any], settings: Settings) -> Any:
    out = []
    for tid in TEMPLATE_IDS:
        template = get_template(tid)
        out.append({
            "id": tid,
            "sense": getattr(template, "sense", None),
            "summary": (getattr(template, "__doc__", "") or "").strip().split("\n")[0],
            "data_schema": template.data_model.model_json_schema(),
        })
    return {"templates": out, "max_vars": int(settings.max_vars)}


def _tool_upload(args: dict[str, Any], tenant: dict[str, Any], settings: Settings) -> Any:
    filename = str(args.get("filename") or "dataset.csv")
    text = args.get("content")
    b64 = args.get("content_base64")
    if text is not None and b64 is not None:
        raise ValidationApiError("send content or content_base64, not both")
    if text is None and b64 is None:
        payload = b""
    elif b64 is not None:
        try:
            payload = base64.b64decode(str(b64), validate=True)
        except Exception:  # noqa: BLE001
            raise ValidationApiError("content_base64 is not valid base64") from None
    else:
        payload = str(text).encode("utf-8")

    tenant_id = str(tenant["id"])
    dataset_id = args.get("dataset_id")
    offset = int(args.get("offset") or 0)
    if not dataset_id:
        row = datasets_repo.create(
            tenant_id=tenant_id, filename=filename, content_type=None,
            blob_dir=settings.blob_dir, ttl_hours=int(settings.upload_session_ttl_h),
            db_path=settings.db_path,
        )
        dataset_id = row["id"]
        offset = 0
    dataset_id = str(dataset_id)

    if payload:
        try:
            datasets_repo.append_chunk(
                dataset_id, tenant_id, [payload], offset,
                max_upload_bytes=int(settings.max_upload_bytes or 0), db_path=settings.db_path,
            )
        except datasets_repo.UploadOffsetMismatch as exc:
            raise ValidationApiError(
                f"chunk starts at byte {exc.got} but only {exc.expected} bytes have been "
                f"received; resume from byte {exc.expected}",
                errors=[{"code": "UPLOAD_OFFSET_MISMATCH", "path": "offset",
                         "message": f"expected {exc.expected}"}],
            ) from None
        except datasets_repo.UploadTooLarge as exc:
            raise ValidationApiError(
                f"upload would reach {exc.attempted:,} bytes, past the {exc.limit:,}-byte cap"
            ) from None

    row = datasets_repo.get(dataset_id, tenant_id, db_path=settings.db_path) or {}
    size = int(row.get("size_bytes") or 0)
    if not args.get("final"):
        return {
            "dataset_id": dataset_id, "status": row.get("status"),
            "received_bytes": size, "next_offset": size,
            "hint": "call again with this dataset_id, offset=next_offset, and final=true on the last chunk",
        }

    from app.datasets import tabular

    try:
        profile = tabular.profile(
            str(row["blob_path"]), str(row["filename"]),
            preview_rows=int(settings.dataset_preview_rows),
            max_json_bytes=int(settings.max_json_object_bytes),
        )
    except tabular.DatasetReadError as exc:
        datasets_repo.mark_failed(
            dataset_id, tenant_id, {"error_code": "DATASET_INVALID", "detail": str(exc)},
            db_path=settings.db_path,
        )
        raise ValidationApiError(f"the uploaded file could not be read: {exc}") from None
    datasets_repo.mark_ready(dataset_id, tenant_id, profile, None, db_path=settings.db_path)
    return {
        "dataset_id": dataset_id, "status": "ready", "received_bytes": size,
        "profile": profile,
    }


def _tool_list_datasets(args: dict[str, Any], tenant: dict[str, Any], settings: Settings) -> Any:
    rows, cursor = datasets_repo.list_datasets(
        str(tenant["id"]), limit=int(args.get("limit") or 20), db_path=settings.db_path
    )
    return {
        "datasets": [
            {"dataset_id": r["id"], "filename": r["filename"], "status": r["status"],
             "size_bytes": r["size_bytes"], "created_at": r["created_at"],
             "n_rows": (r.get("profile_json") or {}).get("n_rows")}
            for r in rows
        ],
        "next_cursor": cursor,
    }


def _tool_get_dataset(args: dict[str, Any], tenant: dict[str, Any], settings: Settings) -> Any:
    row = intake.require_dataset(str(args["dataset_id"]), str(tenant["id"]), settings)
    return {
        "dataset_id": row["id"], "filename": row["filename"], "status": row["status"],
        "size_bytes": row["size_bytes"], "sha256": row.get("sha256"),
        "profile": row.get("profile_json"),
    }


def _tool_preview_mapping(args: dict[str, Any], tenant: dict[str, Any], settings: Settings) -> Any:
    problem_type = str(args["problem_type"])
    ref = SimpleNamespace(
        dataset_id=str(args["dataset_id"]),
        mapping=dict(args.get("mapping") or {}),
        options=dict(args.get("options") or {}),
        secondary_dataset_id=args.get("secondary_dataset_id"),
    )
    data, assumptions, _ = intake.build_from_ref(ref, str(tenant["id"]), problem_type, settings)
    data_bytes = intake.check_materialized_size(data, settings)
    n_vars: Optional[int] = None
    if problem_type in TEMPLATE_IDS:
        try:
            n_vars = int(get_template(problem_type).size_estimate(data))
        except Exception:  # noqa: BLE001 - advisory
            n_vars = None
    return {
        "valid": True, "problem_type": problem_type, "n_binary_vars": n_vars,
        "max_vars": int(settings.max_vars), "assumptions": assumptions,
        "data_bytes": data_bytes,
    }


def _validated(model: Any, body: dict[str, Any]) -> Any:
    """A request model, with pydantic's complaints as a VALIDATION_ERROR the
    model can read (the same list the REST route would return)."""
    from pydantic import ValidationError

    from app.llm.formulator import pydantic_errors_to_issues

    try:
        return model.model_validate(body)
    except ValidationError as exc:
        raise ValidationApiError(
            "the arguments do not form a valid request", errors=pydantic_errors_to_issues(exc)
        ) from None


def _tool_formulate(args: dict[str, Any], tenant: dict[str, Any], settings: Settings, request: Request) -> Any:
    from app.api.routes_formulate import formulate_dry_run

    payload = _validated(schemas.FormulateRequest, {
        "problem_text": args.get("problem_text"),
        "problem_type": args.get("problem_type") or "auto",
        "data": args.get("data"),
        "data_ref": args.get("data_ref"),
        "options": args.get("options") or {},
    })
    return formulate_dry_run(payload, request, tenant)


def _tool_submit_job(args: dict[str, Any], tenant: dict[str, Any], settings: Settings, request: Request) -> Any:
    from app.api.routes_jobs import submit_job

    body = {
        "problem_text": args.get("problem_text"),
        "problem_type": args.get("problem_type") or "auto",
        "data": args.get("data"),
        "data_ref": args.get("data_ref"),
        "options": args.get("options") or {},
    }
    if args.get("confirmed_trace") is not None:
        body["confirmed_trace"] = args["confirmed_trace"]
    if args.get("confirmed_assist") is not None:
        body["confirmed_assist"] = args["confirmed_assist"]
    if args.get("acknowledge_mismatches") is not None:
        body["acknowledge_mismatches"] = args["acknowledge_mismatches"]
    payload = _validated(schemas.JobSubmit, body)
    return submit_job(payload, request, tenant)


def _tool_job_status(args: dict[str, Any], tenant: dict[str, Any], settings: Settings, request: Request) -> Any:
    from app.api.routes_jobs import get_job

    return get_job(str(args["job_id"]), request, tenant)


def _tool_job_result(args: dict[str, Any], tenant: dict[str, Any], settings: Settings, request: Request) -> Any:
    from app.api.routes_jobs import get_result
    from app.errors import ResultNotReadyError

    job_id = str(args["job_id"])
    try:
        return get_result(job_id, request, tenant)
    except ResultNotReadyError as exc:
        job = jobs_repo.get_job(job_id, tenant_id=str(tenant["id"]), db_path=settings.db_path) or {}
        return {
            "job_id": job_id, "status": job.get("status"), "ready": False,
            "detail": exc.detail,
        }


#: name -> (handler, needs_request)
_HANDLERS = {
    "qopt_list_templates": (_tool_list_templates, False),
    "qopt_upload_dataset": (_tool_upload, False),
    "qopt_list_datasets": (_tool_list_datasets, False),
    "qopt_get_dataset": (_tool_get_dataset, False),
    "qopt_preview_mapping": (_tool_preview_mapping, False),
    "qopt_formulate": (_tool_formulate, True),
    "qopt_submit_job": (_tool_submit_job, True),
    "qopt_job_status": (_tool_job_status, True),
    "qopt_job_result": (_tool_job_result, True),
}


# ---------------------------------------------------------------------------
# JSON-RPC plumbing
# ---------------------------------------------------------------------------


def _ok(msg_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _err(msg_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": error}


def _tool_result(payload: Any, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2, default=str)
    out: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if not is_error and not isinstance(payload, str):
        out["structuredContent"] = payload if isinstance(payload, dict) else {"result": payload}
    return out


async def _call_tool(name: str, args: dict[str, Any], tenant: dict[str, Any],
                     settings: Settings, request: Request) -> dict[str, Any]:
    entry = _HANDLERS.get(name)
    if entry is None:
        return _tool_result(f"Unknown tool {name!r}. Available: {', '.join(sorted(_HANDLERS))}.", True)
    handler, needs_request = entry
    try:
        if needs_request:
            result = await anyio.to_thread.run_sync(
                lambda: handler(args, tenant, settings, request)
            )
        else:
            result = await anyio.to_thread.run_sync(lambda: handler(args, tenant, settings))
    except QoptError as exc:
        # a tool failure the model should read and act on, not a transport fault
        body = {"error_code": exc.error_code, "detail": exc.detail}
        if getattr(exc, "details", None):
            body["details"] = exc.details
        if getattr(exc, "errors", None):
            body["errors"] = exc.errors
        return _tool_result(body, True)
    except KeyError as exc:
        return _tool_result({"error_code": "VALIDATION_ERROR",
                             "detail": f"missing required argument: {exc}"}, True)
    except Exception as exc:  # noqa: BLE001 - never leak a traceback to a client
        log_event("mcp_tool_error", level="ERROR", tool=name,
                  exception=f"{type(exc).__name__}: {exc}")
        return _tool_result({"error_code": "INTERNAL",
                             "detail": "The tool failed. The server logged the reason."}, True)
    return _tool_result(result)


async def _dispatch(message: Any, tenant: dict[str, Any], settings: Settings,
                    request: Request) -> Optional[dict[str, Any]]:
    """One JSON-RPC message in, one response out (None for a notification)."""
    if not isinstance(message, dict):
        return _err(None, INVALID_REQUEST, "a JSON-RPC message must be an object")
    msg_id = message.get("id")
    method = message.get("method")
    params = message.get("params") or {}
    if not isinstance(params, dict):
        return _err(msg_id, INVALID_PARAMS, "params must be an object")
    is_notification = "id" not in message

    if method == "initialize":
        wanted = str(params.get("protocolVersion") or LATEST_PROTOCOL)
        version = wanted if wanted in SUPPORTED_PROTOCOLS else LATEST_PROTOCOL
        return _ok(msg_id, {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": __version__},
            "instructions": (
                "QOPT runs formulation, QUBO compilation and solving on the machine hosting "
                "this endpoint. Upload a dataset with qopt_upload_dataset, inspect its columns "
                "with qopt_get_dataset, check a mapping with qopt_preview_mapping, then "
                "qopt_submit_job and poll qopt_job_status. To describe the problem in words "
                "instead of mapping columns, call qopt_formulate with problem_type 'auto' and "
                "the table's data_ref, confirm its restatement with the person who asked, and "
                "pass its trace to qopt_submit_job as confirmed_trace."
            ),
        })
    if method in ("notifications/initialized", "notifications/cancelled", "initialized"):
        return None
    if method == "ping":
        return None if is_notification else _ok(msg_id, {})
    if method == "tools/list":
        return _ok(msg_id, {"tools": TOOLS})
    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return _err(msg_id, INVALID_PARAMS, "arguments must be an object")
        result = await _call_tool(name, args, tenant, settings, request)
        return None if is_notification else _ok(msg_id, result)
    if method in ("resources/list", "prompts/list"):
        # declared unsupported in capabilities, but answer emptily rather than
        # erroring: several clients probe these regardless
        key = "resources" if method.startswith("resources") else "prompts"
        return _ok(msg_id, {key: []})
    if is_notification:
        return None
    return _err(msg_id, METHOD_NOT_FOUND, f"unknown method {method!r}")


@router.post("/mcp", summary="MCP endpoint (JSON-RPC 2.0)")
@router.post("/mcp/", include_in_schema=False)
async def mcp_endpoint(
    request: Request, tenant: dict[str, Any] = Depends(rate_limit)
) -> Response:
    settings: Settings = request.app.state.settings
    raw = await request.body()
    try:
        message = json.loads(raw.decode("utf-8") or "null")
    except (ValueError, UnicodeDecodeError):
        return _json(_err(None, PARSE_ERROR, "request body is not valid JSON"), 400)

    if isinstance(message, list):
        if not message:
            return _json(_err(None, INVALID_REQUEST, "an empty batch is not a valid request"), 400)
        responses = []
        for item in message:
            reply = await _dispatch(item, tenant, settings, request)
            if reply is not None:
                responses.append(reply)
        if not responses:
            return Response(status_code=202)
        return _json(responses, 200)

    reply = await _dispatch(message, tenant, settings, request)
    if reply is None:
        return Response(status_code=202)
    return _json(reply, 200)


@router.get("/mcp", include_in_schema=False)
async def mcp_stream_unsupported() -> Response:
    """A client opening the optional SSE channel is told plainly that this
    server has none, rather than being left waiting on a stream."""
    return _json(
        _err(None, METHOD_NOT_FOUND,
             "this MCP server answers on POST only; it opens no server-initiated stream"),
        405,
    )


def _json(body: Any, status_code: int) -> Response:
    return Response(
        content=json.dumps(body, default=str),
        status_code=status_code,
        media_type="application/json",
        headers={"X-Request-Id": get_request_id() or ""},
    )


__all__ = ["TOOLS", "router"]
