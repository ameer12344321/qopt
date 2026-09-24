"""POST /v1/formulations and GET /v1/formulations/{id} - the dry run of
``POST /v1/formulate``, run in the background (``app/services/formulations.py``).

For a client behind a proxy that cuts requests (the dev tunnel answers 504
after 60 seconds): a dry run that calls the language model (``options.assist``,
or a table read by the formulation engine) can take longer than that.  The
POST answers 202 at once; poll the GET until ``status`` is ``done`` (``result``
is exactly the body ``POST /v1/formulate`` would have returned) or ``failed``
(``error`` is the problem+json body it would have returned)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request, Response, status

from app.api import schemas
from app.api.deps import rate_limit
from app.api.routes_formulate import run_dry_run
from app.observability import log_event
from app.services import assist as assist_service
from app.services import traced
from app.services.formulations import body_key, get_runner

router = APIRouter(prefix="/v1/formulations", tags=["formulate"])


def _links(formulation_id: str) -> dict[str, str]:
    return {"self": f"/v1/formulations/{formulation_id}"}


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=schemas.FormulationSubmitted,
    summary="Start a dry run in the background (poll GET /v1/formulations/{id})",
)
def submit_formulation(
    payload: schemas.FormulateRequest,
    request: Request,
    response: Response,
    tenant: dict[str, Any] = Depends(rate_limit),
) -> dict[str, Any]:
    settings = request.app.state.settings
    tenant_id = str(tenant["id"])
    # the refusals that need no work come back at once, not as a failed check
    if (
        payload.data_ref is not None
        and payload.problem_type == "auto"
        and traced.is_table_ref(payload.data_ref, tenant_id, settings)
    ):
        traced.refuse_before_work(payload.problem_text, payload.data_ref, settings, payload.options.llm)
    elif payload.options.assist:
        assist_service.require_llm(settings, payload.options.llm)
        assist_service.refuse_reserved_tags(payload.problem_text)

    def run() -> dict[str, Any]:
        body = run_dry_run(payload, tenant_id, settings)
        # exactly what POST /v1/formulate returns: the same model, unset fields left out
        return schemas.FormulateResponse.model_validate(body).model_dump(mode="json", exclude_unset=True)

    entry, deduplicated = get_runner(request.app).submit(
        tenant_id, body_key(payload.model_dump(mode="json")), run
    )
    response.headers["Location"] = _links(entry.id)["self"]
    log_event("formulation_check_submitted", tenant_id=tenant_id, formulation_id=entry.id,
              deduplicated=deduplicated, assist=bool(payload.options.assist))
    return {
        "formulation_id": entry.id,
        "status": entry.status,
        "links": _links(entry.id),
        "deduplicated": deduplicated,
    }


@router.get(
    "/{formulation_id}",
    response_model=schemas.FormulationCheck,
    response_model_exclude_none=True,
    summary="A background dry run: running, done (with its result) or failed (with its error)",
)
def get_formulation(
    formulation_id: str,
    request: Request,
    tenant: dict[str, Any] = Depends(rate_limit),
) -> dict[str, Any]:
    return get_runner(request.app).get(str(tenant["id"]), formulation_id).view()
