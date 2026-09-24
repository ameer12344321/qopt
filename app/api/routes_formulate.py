"""POST /v1/formulate - synchronous dry run (SPEC section 5): formulate +
validate + compile preview, no solve, metered as LLM-only (job_id NULL).

An uploaded table under ``problem_type: "auto"`` is read by the formulation
engine (FORMULATOR_V4, ``app/services/traced.py``): the response adds
``status``, the ``trace`` to confirm and the ``review`` to check it against,
and the customer sends that trace back to ``POST /v1/jobs`` as
``confirmed_trace`` to solve it.

With ``options.assist`` a named template (or a generic model) and its data
are read against the text by the language model (ASSIST_V1,
``app/services/assist.py``): the response adds ``status`` (``ready`` or
``mismatch``), the ``assist`` check to confirm and its ``review``, and the
customer sends the check back as ``confirmed_assist``.

``run_dry_run`` is the whole dry run; the REST route, the MCP tool and the
background runner (``POST /v1/formulations``) all call it."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from app.api import schemas
from app.api.deps import rate_limit
from app.compiler import compile_ir
from app.errors import ObjectiveMismatchError, QoptError
from app.ir.sense import model_sense, read_sense
from app.llm.formulator import (
    FormulationOutcome,
    formulate_from_template,
    lower_formulation,
    parse_formulation,
)
from app.llm.offline import formulate_offline
from app.observability import log_event, metrics
from app.services import assist as assist_service
from app.services import intake, metering, traced
from app.services.pipeline import TEXT_SCOPE_WARNING
from app.templates.registry import TEMPLATE_IDS

router = APIRouter(prefix="/v1/formulate", tags=["formulate"])


def route_dry_run(payload: schemas.FormulateRequest, settings: Any,
                  data: Any = None) -> FormulationOutcome:
    """Same routing as the pipeline's stage 2 (architect decision 2), followed
    by the same objective-direction check, so a dry run fails for exactly the
    reasons the real job would."""
    problem_type = payload.problem_type
    data = payload.data if data is None else data
    text = payload.problem_text
    if problem_type in TEMPLATE_IDS:
        outcome = formulate_from_template(problem_type, data)
        # the dry run has the same shape as the job path: disclose the scope (H-02)
        outcome.warnings.append(TEXT_SCOPE_WARNING)
    elif problem_type == "generic":
        body = dict(data)
        body.setdefault("kind", "generic")
        formulation = parse_formulation(body)
        ir = lower_formulation(formulation, source="template", prompt_version=None)
        outcome = FormulationOutcome(
            formulation=formulation, ir=ir, source="template", prompt_version=None,
            assumptions=list(ir.assumptions),
            warnings=[TEXT_SCOPE_WARNING],
        )
    else:
        # auto + a data object: its own keys name the template, with or without
        # a key -- the formulation engine reads tables, never re-types data
        outcome = formulate_offline(text, data)
        outcome.warnings.append(TEXT_SCOPE_WARNING)
    _check_dry_run_objective(text, outcome)
    return outcome


def _check_dry_run_objective(text: str, outcome: FormulationOutcome) -> None:
    """``pipeline._check_objective`` without the job context."""
    reading = read_sense(text)
    if reading.sense is None:
        return
    built = model_sense(outcome.ir)
    if reading.sense == built:
        return
    terms = reading.minimize_terms if reading.sense == "minimize" else reading.maximize_terms
    details = reading.as_details()
    details.update({"model_sense": built, "problem_type": outcome.kind})
    raise ObjectiveMismatchError(
        f"problem_text asks to {reading.sense} ({', '.join(terms) or 'stated direction'}), "
        f"but the model built from your data is a {built} problem ({outcome.kind}). "
        "Nothing was formulated: fix the sentence, or submit the dataset under a "
        f"problem_type whose objective you want to {reading.sense}.",
        stage="formulating",
        details=details,
    )


def _meter(tenant_id: str, usage: dict[str, Any], db_path: str) -> None:
    for metric, direction in (
        (metering.LLM_INPUT_TOKENS, "input"),
        (metering.LLM_OUTPUT_TOKENS, "output"),
    ):
        qty = int(usage.get(metric) or 0)
        if qty:
            metering.record(tenant_id, None, metric, qty, db_path=db_path)
            metrics.inc("qopt_llm_tokens_total", qty, {"direction": direction}, "LLM tokens by direction")


def _formulation_view(outcome: FormulationOutcome) -> dict[str, Any]:
    f = outcome.formulation
    kind = outcome.kind
    if kind in TEMPLATE_IDS:
        data = getattr(f, "data", None)
        return {"kind": kind, "data": data.model_dump(mode="json") if hasattr(data, "model_dump") else data}
    model = f.model_dump(mode="json") if hasattr(f, "model_dump") else dict(f)
    model.pop("kind", None)
    return {"kind": kind, "model": model}


def _usage(usage: dict[str, Any]) -> dict[str, int]:
    return {
        "llm_input_tokens": int(usage.get("llm_input_tokens") or 0),
        "llm_output_tokens": int(usage.get("llm_output_tokens") or 0),
    }


def _compile_preview(outcome: FormulationOutcome, settings: Any) -> tuple[dict[str, Any], list[str]]:
    compiled = compile_ir(outcome.ir, settings=settings, max_vars=settings.max_vars)
    summary = compiled.to_summary_dict()
    preview = {
        "n_binary_vars": int(compiled.n_binary_vars),
        "penalty_report": summary["penalty_report"],
        "verification": summary["verification"],
    }
    return preview, list(compiled.warnings)


def _traced_dry_run(payload: schemas.FormulateRequest, tenant_id: str, settings: Any) -> dict[str, Any]:
    """A table read by the formulation engine: the trace to confirm, its
    review, and -- unless a blocking question is open -- the model."""
    try:
        result = traced.formulate_for_ref(
            payload.problem_text, payload.data_ref, tenant_id, settings,
            llm_option=payload.options.llm,
        )
    except QoptError as exc:
        usage = getattr(exc, "usage", None)
        if isinstance(usage, dict):
            _meter(tenant_id, usage, settings.db_path)
        raise
    _meter(tenant_id, result.usage, settings.db_path)
    body: dict[str, Any] = {
        "status": result.status,
        "trace": result.trace.model_dump(mode="json"),
        "review": result.review,
        "assumptions": list(result.trace.assumptions),
        "warnings": list(result.warnings),
        "usage": _usage(result.usage),
    }
    outcome = result.outcome
    if outcome is not None:
        preview, compile_warnings = _compile_preview(outcome, settings)
        body.update({
            "formulation": _formulation_view(outcome),
            "ir": outcome.ir.model_dump(mode="json"),
            "assumptions": list(outcome.ir.assumptions),
            "warnings": (
                [f"dataset mapping: {a}" for a in result.mapping_assumptions]
                + list(outcome.warnings) + compile_warnings
            ),
            "compile_preview": preview,
        })
    log_event(
        "formulate_dry_run", tenant_id=tenant_id, source="llm", route="traced",
        status=result.status, kind=result.trace.kind,
        n_binary_vars=(body.get("compile_preview") or {}).get("n_binary_vars"),
    )
    return body


def _assisted_dry_run(payload: schemas.FormulateRequest, tenant_id: str, settings: Any) -> dict[str, Any]:
    """The chosen template and data, read against the text by the language
    model: the check to confirm, its review and the model with the rules
    added."""
    assist_service.require_llm(settings, payload.options.llm)
    assist_service.refuse_reserved_tags(payload.problem_text)
    data = payload.data
    assumptions_from_intake: list[str] = []
    data_source: dict[str, Any] = {"source": "inline"}
    if payload.data_ref is not None:
        data, assumptions_from_intake, _ = intake.build_from_ref(
            payload.data_ref, tenant_id, payload.problem_type, settings
        )
        intake.check_materialized_size(data, settings)
        data_source = {"source": "dataset", "dataset_id": payload.data_ref.dataset_id}
    # the same validation and direction check as a plain dry run, before any
    # model call: a request that would fail anyway costs no tokens
    route_dry_run(payload, settings, data=data)
    try:
        result = assist_service.assist_dry_run(
            payload.problem_text, payload.problem_type, data, settings, data_source=data_source,
            tenant_id=tenant_id,
        )
    except QoptError as exc:
        usage = getattr(exc, "usage", None)
        if isinstance(usage, dict):
            _meter(tenant_id, usage, settings.db_path)
        raise
    _meter(tenant_id, result.usage, settings.db_path)
    outcome = result.outcome
    preview, compile_warnings = _compile_preview(outcome, settings)
    log_event(
        "formulate_dry_run", tenant_id=tenant_id, source=outcome.source, route="assist",
        status=result.status, kind=payload.problem_type,
        n_rules=len(result.review.get("added") or []), n_mismatches=result.review.get("mismatch_count"),
        n_binary_vars=preview["n_binary_vars"],
    )
    return {
        "status": result.status,
        "assist": result.confirmed.model_dump(mode="json"),
        "review": result.review,
        "formulation": _formulation_view(outcome),
        "ir": outcome.ir.model_dump(mode="json"),
        "assumptions": list(outcome.ir.assumptions),
        "warnings": (
            [f"dataset mapping: {a}" for a in assumptions_from_intake]
            + list(outcome.warnings) + compile_warnings
        ),
        "compile_preview": preview,
        "usage": _usage(result.usage),
    }


def run_dry_run(payload: schemas.FormulateRequest, tenant_id: str, settings: Any) -> dict[str, Any]:
    """The whole dry run for one tenant: the REST route, the MCP tool and
    the background runner call exactly this."""
    if (
        payload.data_ref is not None
        and payload.problem_type == "auto"
        and traced.is_table_ref(payload.data_ref, tenant_id, settings)
    ):
        return _traced_dry_run(payload, tenant_id, settings)
    if payload.options.assist:
        return _assisted_dry_run(payload, tenant_id, settings)
    data = payload.data
    assumptions_from_intake: list[str] = []
    if payload.data_ref is not None:
        # same resolution the job path uses, so a dry run against an uploaded
        # dataset fails for exactly the reasons the real job would
        data, assumptions_from_intake, _ = intake.build_from_ref(
            payload.data_ref, tenant_id, payload.problem_type, settings
        )
        intake.check_materialized_size(data, settings)
    try:
        outcome = route_dry_run(payload, settings, data=data)
    except QoptError as exc:
        usage = getattr(exc, "usage", None)
        if isinstance(usage, dict):
            _meter(tenant_id, usage, settings.db_path)
        raise
    _meter(tenant_id, outcome.usage, settings.db_path)

    preview, compile_warnings = _compile_preview(outcome, settings)
    warnings = (
        [f"dataset mapping: {a}" for a in assumptions_from_intake]
        + list(outcome.warnings) + compile_warnings
    )
    log_event(
        "formulate_dry_run", tenant_id=tenant_id, source=outcome.source,
        kind=outcome.kind, n_binary_vars=preview["n_binary_vars"],
    )
    return {
        "formulation": _formulation_view(outcome),
        "ir": outcome.ir.model_dump(mode="json"),
        "assumptions": list(outcome.ir.assumptions),
        "warnings": warnings,
        "compile_preview": preview,
        "usage": _usage(outcome.usage),
    }


@router.post(
    "",
    response_model=schemas.FormulateResponse,
    response_model_exclude_unset=True,
    summary="Dry run: formulate + validate + compile preview (no solve)",
)
def formulate_dry_run(
    payload: schemas.FormulateRequest,
    request: Request,
    tenant: dict[str, Any] = Depends(rate_limit),
) -> dict[str, Any]:
    return run_dry_run(payload, str(tenant["id"]), request.app.state.settings)
