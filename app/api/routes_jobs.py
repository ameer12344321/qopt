"""Jobs routes (SPEC section 5 "Jobs")."""

from __future__ import annotations

import uuid
from typing import Any, Optional

from fastapi import APIRouter, Depends, Query, Request, status

from app.api import schemas
from app.api.deps import check_quota, rate_limit
from app.errors import (
    ConfirmationRequiredError,
    JobNotCancellableError,
    JobNotFoundError,
    ObjectiveMismatchError,
    ResultNotReadyError,
    ValidationApiError,
)
from app.ir.sense import read_sense
from app.observability import log_event
from app.services import assist as assist_service
from app.services import intake, traced
from app.services.pipeline import PIPELINE_STAGES, STATUS_STAGES
from app.store import datasets as datasets_repo
from app.store import jobs as jobs_repo
from app.templates.registry import TEMPLATE_SENSES

router = APIRouter(prefix="/v1/jobs", tags=["jobs"])

_TERMINAL = ("succeeded", "failed", "cancelled")


def _links(job_id: str) -> dict[str, str]:
    return {"self": f"/v1/jobs/{job_id}", "result": f"/v1/jobs/{job_id}/result"}


def _check_objective_at_submit(payload: schemas.JobSubmit) -> None:
    """Reject a stated direction the named template cannot satisfy, here,
    rather than one stage into a job that was always going to fail.

    Only possible for a named template, whose sense is declared statically
    (``ProblemTemplate.sense``).  ``auto`` and ``generic`` are checked in
    ``pipeline._check_objective`` once the model exists; that check remains
    the backstop for every route.
    """
    sense = TEMPLATE_SENSES.get(payload.problem_type)
    if sense is None:
        return
    reading = read_sense(payload.problem_text)
    if reading.sense is None or reading.sense == sense:
        return
    terms = reading.minimize_terms if reading.sense == "minimize" else reading.maximize_terms
    details = reading.as_details()
    details.update({"model_sense": sense, "problem_type": payload.problem_type})
    raise ObjectiveMismatchError(
        f"problem_text asks to {reading.sense} ({', '.join(terms) or 'stated direction'}), "
        f"but '{payload.problem_type}' is a {sense} problem. Nothing was queued: "
        f"reword the objective to {sense} it, or choose a problem_type whose "
        f"objective you want to {reading.sense}.",
        stage="formulating",
        details=details,
    )


def _validate_structured_data(payload: schemas.JobSubmit, settings: Any) -> None:
    """Dataset is validated at submit time so a bad payload is a 422 with the
    validator list, not a failed job.

    ``auto`` gets the same treatment: the request schema has already
    established that the dataset carries exactly one shape's required keys, so
    the template is known here and its full schema can be enforced now rather
    than one stage into a job that was always going to fail.  The pipeline
    re-validates regardless - this is a fast fail, not the only check.
    """
    if payload.data is None:
        return
    intake.validate_data_object(payload.problem_type, payload.data, settings)


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=schemas.JobSubmitted,
    summary="Submit an optimization job",
)
def submit_job(
    payload: schemas.JobSubmit,
    request: Request,
    tenant: dict[str, Any] = Depends(check_quota),
) -> dict[str, Any]:
    """Queue a job from an inline ``data`` object or an uploaded ``data_ref``.

    The ``data_ref`` branch is where a remote submission becomes a local model:
    the dataset is streamed off disk, its columns mapped, the result validated
    against the template's schema and its size checked -- all before a row is
    written, so a bad mapping is a 422 the customer can fix rather than a
    failed job they have to read the artifacts of.
    """
    settings = request.app.state.settings
    body = payload.model_dump()
    job_id = str(uuid.uuid4())
    materialized: Optional[str] = None
    prompt_version: Optional[str] = None
    tenant_id = str(tenant["id"])

    table_ref = (
        payload.data_ref is not None
        and payload.problem_type == "auto"
        and traced.is_table_ref(payload.data_ref, tenant_id, settings)
    )
    if payload.confirmed_trace is not None and not table_ref:
        # a confirmation is only ever checked against the table it was made
        # from; any other data would be solved under the trace's name unchecked
        raise ValidationApiError(
            "confirmed_trace is only accepted with a data_ref to the uploaded table it was "
            "formulated against; this dataset is a JSON object, not a table",
            details={"field": "confirmed_trace"},
        )
    if payload.confirmed_assist is not None:
        # The customer's own template and data, read against their words by the
        # language model and confirmed: re-checked here against exactly the data
        # that will be solved (no model call), then built and written to disk.
        # The pipeline takes this route only on the marker set below.
        data = payload.data
        assumptions: list[str] = []
        provenance: dict[str, Any] = {}
        data_source: dict[str, Any] = {"source": "inline"}
        if payload.data_ref is not None:
            data, assumptions, provenance = intake.build_from_ref(
                payload.data_ref, tenant_id, payload.problem_type, settings
            )
            if payload.problem_type != "generic":
                intake.validate_data_object(payload.problem_type, data, settings)
            data_source = {"source": "dataset", "dataset_id": payload.data_ref.dataset_id}
        else:
            _validate_structured_data(payload, settings)
        _check_objective_at_submit(payload)
        confirmed_assist = assist_service.confirm_assist(
            payload.problem_text, payload.problem_type, data, payload.confirmed_assist, settings,
            acknowledge_mismatches=payload.acknowledge_mismatches, data_source=data_source,
        )
        prompt_version = confirmed_assist.outcome.prompt_version
        data_bytes = intake.check_materialized_size(confirmed_assist.bundle, settings)
        materialized, written = datasets_repo.write_materialized(
            settings.materialized_dir, job_id, confirmed_assist.bundle
        )
        body.pop("data", None)
        body["data_file"] = materialized
        body["intake"] = {
            **provenance,
            "mode": "assist",
            "assumptions": assumptions,
            "data_bytes": data_bytes,
            "materialized_bytes": written,
        }
        body["assist_review"] = confirmed_assist.review
        body["assist_warnings"] = list(confirmed_assist.outcome.warnings)
        log_event(
            "job_assist_confirmed", tenant_id=tenant_id, job_id=job_id, kind=payload.problem_type,
            n_rules=len(confirmed_assist.bundle.get("side_constraints") or []),
            n_mismatches=confirmed_assist.n_mismatches,
            acknowledged=bool(payload.acknowledge_mismatches),
        )
    elif table_ref:
        # A table becomes a model only through the formulation engine, and only
        # once the customer has confirmed what the engine made of their words.
        if payload.confirmed_trace is None:
            raise ConfirmationRequiredError(
                "problem_type 'auto' cannot route an uploaded table on its own: a table "
                "becomes a model only through the formulation engine, and its restatement "
                "has to be confirmed before anything is solved. POST /v1/formulate with this "
                "problem_text and data_ref, check the restatement and review it returns, "
                "then send its trace back here as confirmed_trace. Or name the template "
                "(problem_type) and map the columns yourself (data_ref.mapping).",
                details={
                    "dataset_id": payload.data_ref.dataset_id,
                    "next": "POST /v1/formulate",
                    "llm_available": bool(settings.llm_available),
                },
            )
        confirmed = traced.confirm_for_ref(
            payload.problem_text, payload.data_ref, payload.confirmed_trace, tenant_id, settings
        )
        prompt_version = payload.confirmed_trace.prompt_version
        data_bytes = intake.check_materialized_size(confirmed.bundle, settings)
        materialized, written = datasets_repo.write_materialized(
            settings.materialized_dir, job_id, confirmed.bundle
        )
        body.pop("data", None)
        body["data_file"] = materialized
        body["intake"] = {
            **confirmed.provenance,
            "mode": "trace",
            "assumptions": confirmed.mapping_assumptions,
            "data_bytes": data_bytes,
            "materialized_bytes": written,
        }
        body["trace_review"] = confirmed.review
        log_event(
            "job_trace_confirmed", tenant_id=tenant_id, job_id=job_id,
            dataset_id=confirmed.provenance.get("dataset_id"), kind=payload.confirmed_trace.kind,
            n_side_constraints=len(confirmed.bundle.get("side_constraints") or []),
        )
    elif payload.data_ref is not None:
        data, assumptions, provenance = intake.build_from_ref(
            payload.data_ref, str(tenant["id"]), payload.problem_type, settings
        )
        intake.validate_data_object(payload.problem_type, data, settings)
        _check_objective_at_submit(payload)
        data_bytes = intake.check_materialized_size(data, settings)
        # The built model lives on disk, not in request_json: a mapping can
        # legitimately produce something far larger than any request body --
        # a 10 000-asset portfolio carries a 10^8-entry covariance matrix --
        # and a SQLite TEXT column is the wrong home for that.
        materialized, written = datasets_repo.write_materialized(
            settings.materialized_dir, job_id, data
        )
        body.pop("data", None)
        body["data_file"] = materialized
        body["intake"] = {
            **provenance,
            "assumptions": assumptions,
            "data_bytes": data_bytes,
            "materialized_bytes": written,
        }
        log_event(
            "job_data_materialized", tenant_id=tenant["id"], job_id=job_id,
            dataset_id=provenance.get("dataset_id"), data_bytes=data_bytes,
            n_assumptions=len(assumptions),
        )
    else:
        _validate_structured_data(payload, settings)
        _check_objective_at_submit(payload)

    try:
        job = jobs_repo.insert_job(
            tenant_id=str(tenant["id"]),
            problem_type=payload.problem_type,
            request=body,
            seed=payload.options.seed,
            prompt_version=prompt_version,
            job_id=job_id,
            db_path=settings.db_path,
        )
    except BaseException:
        # never leave a materialized model behind for a job that does not exist
        if materialized:
            datasets_repo.delete_materialized(settings.materialized_dir, job_id)
        raise
    worker = getattr(request.app.state, "worker", None)
    if worker is not None:
        worker.notify()
    log_event("job_submitted", tenant_id=tenant["id"], job_id=job["id"], problem_type=payload.problem_type)
    return {"job_id": job["id"], "status": job["status"], "links": _links(job["id"])}


@router.get("", response_model=schemas.JobList, summary="List your jobs")
def list_jobs(
    request: Request,
    tenant: dict[str, Any] = Depends(rate_limit),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    cursor: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    settings = request.app.state.settings
    if status_filter is not None and status_filter not in schemas.JOB_STATUSES:
        raise ValidationApiError(
            f"unknown status {status_filter!r}; one of: {', '.join(schemas.JOB_STATUSES)}",
            errors=[{"code": "SCHEMA_ERROR", "path": "query.status", "message": "unknown status"}],
        )
    rows, next_cursor = jobs_repo.list_jobs(
        str(tenant["id"]), status=status_filter, limit=limit, cursor=cursor, db_path=settings.db_path
    )
    return {
        "jobs": [
            {
                "job_id": r["id"],
                "status": r["status"],
                "problem_type": r.get("problem_type"),
                "created_at": r["created_at"],
                "finished_at": r.get("finished_at"),
            }
            for r in rows
        ],
        "next_cursor": next_cursor,
    }


def _load_job(request: Request, tenant: dict[str, Any], job_id: str) -> dict[str, Any]:
    settings = request.app.state.settings
    job = jobs_repo.get_job(job_id, tenant_id=str(tenant["id"]), db_path=settings.db_path)
    if job is None:  # foreign tenant's job looks exactly like a missing one
        raise JobNotFoundError(f"No job {job_id!r} for this tenant.", details={"job_id": job_id})
    return job


def stages_for(job: dict[str, Any]) -> list[dict[str, Any]]:
    """The seven SPEC section 3 stage rows for GET /v1/jobs/{id}."""
    status_ = str(job.get("status"))
    stage = job.get("stage")
    timings: dict[str, Any] = job.get("stage_timings_json") or {}
    names = list(STATUS_STAGES)

    def ms_of(name: str) -> Optional[float]:
        v = timings.get(name)
        return float(v) if isinstance(v, (int, float)) else None

    states: dict[str, str] = {n: "pending" for n in names}
    states["submit"] = "done"
    if status_ == "queued":
        pass
    elif status_ in PIPELINE_STAGES:
        idx = names.index(status_)
        for n in names[1:idx]:
            states[n] = "done"
        states[status_] = "running"
    elif status_ == "succeeded":
        for n in names:
            states[n] = "done"
    elif status_ == "failed":
        failed_at = stage if stage in names else PIPELINE_STAGES[0]
        idx = names.index(failed_at)
        for n in names[1:idx]:
            states[n] = "done"
        states[failed_at] = "failed"
        for n in names[idx + 1:]:
            states[n] = "skipped"
    elif status_ == "cancelled":
        if stage in names:
            idx = names.index(stage)
            for n in names[1:idx + 1]:
                states[n] = "done"
            for n in names[idx + 1:]:
                states[n] = "skipped"
        else:
            for n in names[1:]:
                states[n] = "skipped"
    return [{"name": n, "status": states[n], "ms": ms_of(n)} for n in names]


@router.get("/{job_id}", response_model=schemas.JobStatus, summary="Job status and stage timings")
def get_job(
    job_id: str, request: Request, tenant: dict[str, Any] = Depends(rate_limit)
) -> dict[str, Any]:
    job = _load_job(request, tenant, job_id)
    return {
        "job_id": job["id"],
        "status": job["status"],
        "stages": stages_for(job),
        "created_at": job["created_at"],
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "error": job.get("error_json"),
    }


@router.get(
    "/{job_id}/result",
    response_model=None,
    summary="Job result (200 when succeeded; 200 closure when failed; 409 otherwise)",
    responses={
        200: {"description": "Result (section 4.4) or failed-job closure"},
        409: {"description": "RESULT_NOT_READY"},
    },
)
def get_result(
    job_id: str, request: Request, tenant: dict[str, Any] = Depends(rate_limit)
) -> dict[str, Any]:
    job = _load_job(request, tenant, job_id)
    status_ = job["status"]
    if status_ == "succeeded":
        result = dict(job.get("result_json") or {})
        result.setdefault("job_id", job["id"])
        result.setdefault("status", "succeeded")
        return result
    if status_ == "failed":
        error = job.get("error_json") or {
            "error_code": "INTERNAL", "detail": "The job failed.", "stage": job.get("stage"),
        }
        return {"job_id": job["id"], "status": "failed", "error": error}
    raise ResultNotReadyError(
        f"Job {job_id} is {status_}; poll GET /v1/jobs/{job_id} until it reaches a terminal status.",
        stage=job.get("stage"),
        # "status" is the reserved RFC7807 integer HTTP status; the job's own
        # status travels as the "job_status" extension (api e2e finding A-1)
        details={"job_status": status_},
    )


@router.get(
    "/{job_id}/artifacts",
    response_model=schemas.JobArtifacts,
    summary="Transparency artifacts: IR, QUBO summary, penalties, variable map, top samples",
)
def get_artifacts(
    job_id: str, request: Request, tenant: dict[str, Any] = Depends(rate_limit)
) -> dict[str, Any]:
    """Open to every API key: inspecting the compiled QUBO is how a customer
    checks our arithmetic, so it is never gated."""
    job = _load_job(request, tenant, job_id)
    artifacts = job.get("artifacts_json")
    if not artifacts:
        raise ResultNotReadyError(
            f"No artifacts are available for job {job_id} yet (status {job['status']}).",
            stage=job.get("stage"),
            details={"job_status": job["status"]},
        )
    out = dict(artifacts)
    out["job_id"] = job["id"]
    out.setdefault("ir", job.get("ir_json") or {})
    out.setdefault("samples_top", [])
    return out


@router.delete("/{job_id}", response_model=schemas.JobCancelled, summary="Cancel a queued job")
def cancel_job(
    job_id: str, request: Request, tenant: dict[str, Any] = Depends(rate_limit)
) -> dict[str, Any]:
    settings = request.app.state.settings
    if jobs_repo.cancel_if_queued(job_id, tenant_id=str(tenant["id"]), db_path=settings.db_path):
        # a cancelled job will never be run, so its built model is dead weight
        datasets_repo.delete_materialized(settings.materialized_dir, job_id)
        log_event("job_cancelled", tenant_id=tenant["id"], job_id=job_id)
        return {"job_id": job_id, "status": "cancelled"}
    job = _load_job(request, tenant, job_id)
    raise JobNotCancellableError(
        f"Job {job_id} is {job['status']} and can no longer be cancelled"
        + ("; the pipeline will stop between stages if it is still running." if job["status"] not in _TERMINAL else "."),
        stage=job.get("stage"),
        details={"job_status": job["status"]},
    )
