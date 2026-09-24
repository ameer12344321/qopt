"""The traced route: an uploaded table and the customer's own words -> a model
the customer has confirmed (FORMULATOR_V4).

Two steps, and the second never calls the model:

* ``formulate_for_ref`` (``POST /v1/formulate``) runs the formulation
  engine against the table's profile and entity index, has every answer
  checked (``check_trace``), and -- unless a blocking question is open --
  lowers it into the IR and builds the review the customer reads.  It
  returns the trace, stamped with the prompt version, for the customer to
  confirm.
* ``confirm_for_ref`` (``POST /v1/jobs`` with ``confirmed_trace``) takes that
  trace back, re-runs the same checks against the same text and the same
  table, refuses it while a blocking question is open, and lowers it again
  -- deterministically, so the job solves exactly the model the customer was
  shown.  It works with no API key: confirming is not formulating.

A table under ``problem_type: "auto"`` reaches a solver through this module
or not at all (``ConfirmationRequiredError``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from app.config import Settings
from app.datasets import mapping as mapping_mod
from app.datasets.entities import build_entity_index
from app.errors import (
    DatasetInvalidError,
    FormulationInvalidError,
    FormulationNeedsAnswerError,
    NoLlmAvailableError,
    ObjectiveMismatchError,
    QoptError,
    ValidationApiError,
)
from app.ir.sense import model_sense, read_sense
from app.llm.formulator import FormulationOutcome, formulate_traced
from app.llm.prompts import PROMPT_VERSION, reserved_tag_in
from app.llm.trace import ConfirmedTrace, confirmed
from app.llm.trace_checks import NEEDS_ANSWER, READY, TraceContext, canonical_text, check_trace, trace_status
from app.llm.trace_lowering import (
    ResolvedTrace,
    build_review,
    lower_bundle,
    resolve_trace,
    trace_scope_warnings,
)
from app.services import intake
from app.templates.registry import TEMPLATE_IDS

#: Distinct values the entity index tracks per column: enough for every row
#: of the largest selection model this deployment can solve.
MIN_TRACK_CAP = 10_001
#: Sample rows shown to the engine in ``<dataset_profile>``.
SAMPLE_ROWS = 5


@dataclass
class TracedDataset:
    row: dict[str, Any]
    ctx: TraceContext
    secondary: Optional[tuple[list[str], list[dict[str, Any]]]]
    secondary_id: Optional[str]

    def rows(self, settings: Settings) -> Any:
        return intake.iter_dataset_rows(self.row, settings)

    def info(self) -> dict[str, Any]:
        return {
            "dataset_id": self.row.get("id"),
            "filename": self.row.get("filename"),
            "sha256": self.row.get("sha256"),
            "n_rows": self.ctx.n_rows,
            "columns": list(self.ctx.columns),
            "secondary_dataset_id": self.secondary_id,
        }


@dataclass
class TracedFormulationResult:
    """What ``POST /v1/formulate`` reports for a table."""

    status: str
    trace: ConfirmedTrace
    review: dict[str, Any]
    usage: dict[str, int]
    warnings: list[str] = field(default_factory=list)
    #: the lowered model; None while a blocking question is open
    outcome: Optional[FormulationOutcome] = None
    mapping_assumptions: list[str] = field(default_factory=list)


@dataclass
class ConfirmedModel:
    """What ``POST /v1/jobs`` materialises for a confirmed trace."""

    bundle: dict[str, Any]
    review: dict[str, Any]
    provenance: dict[str, Any]
    mapping_assumptions: list[str]
    outcome: FormulationOutcome


def is_table_ref(ref: Any, tenant_id: str, settings: Settings) -> bool:
    """True when ``data_ref`` points at an uploaded table (not a JSON object)."""
    row = intake.require_dataset(str(getattr(ref, "dataset_id", "") or ""), tenant_id, settings)
    profile = row.get("profile_json") if isinstance(row.get("profile_json"), dict) else {}
    return profile.get("kind") == "table"


def open_traced_dataset(
    problem_text: str, ref: Any, tenant_id: str, settings: Settings
) -> TracedDataset:
    """Everything the checks need, gathered before any model call."""
    if getattr(ref, "mapping", None) or getattr(ref, "options", None):
        raise ValidationApiError(
            "data_ref.mapping and data_ref.options belong to a template you name yourself. "
            "With problem_type 'auto' the formulation engine binds the columns from your "
            "words: drop them, or name the template (problem_type) to keep your mapping.",
            details={"field": "data_ref"},
        )
    tag = reserved_tag_in(problem_text)
    if tag:
        raise ValidationApiError(
            f"problem_text may not contain {tag!r}: it is one of the tags the formulation "
            "engine's input is framed with",
            details={"field": "problem_text"},
        )
    row = intake.require_dataset(str(ref.dataset_id), tenant_id, settings)
    profile = row.get("profile_json") if isinstance(row.get("profile_json"), dict) else {}
    columns = [str(c) for c in (profile.get("columns") or [])]
    secondary_id = getattr(ref, "secondary_dataset_id", None) or None
    secondary = (
        intake.load_secondary(str(secondary_id), tenant_id, settings) if secondary_id else None
    )
    max_rows = max(mapping_mod.DEFAULT_MAX_ROWS, int(settings.max_vars) * 10)
    index = build_entity_index(
        intake.iter_dataset_rows(row, settings),
        columns,
        track_cap=max(MIN_TRACK_CAP, int(settings.max_vars) + 1),
        max_rows=max_rows,
    )
    if index.n_rows == 0:
        raise DatasetInvalidError(
            f"dataset {ref.dataset_id} has no data rows, so there is nothing to formulate over",
            details={"dataset_id": str(ref.dataset_id)},
        )
    ctx = TraceContext(
        text=canonical_text(problem_text),
        columns=columns,
        index=index,
        sample_rows=list(profile.get("preview") or [])[:SAMPLE_ROWS],
        secondary_columns=list(secondary[0]) if secondary else None,
        secondary_n_rows=len(secondary[1]) if secondary else 0,
    )
    return TracedDataset(row=row, ctx=ctx, secondary=secondary, secondary_id=secondary_id)


def _check_direction(text: str, outcome: FormulationOutcome) -> None:
    """Backstop: the model built must optimise the direction the text states."""
    stated = read_sense(text).sense
    built = model_sense(outcome.ir)
    if stated is not None and stated != built:
        raise ObjectiveMismatchError(
            f"problem_text asks to {stated}, but the model built from the formulation is a "
            f"{built} problem ({outcome.kind}). Nothing was formulated.",
            stage="formulating",
            details={"stated_sense": stated, "model_sense": built, "problem_type": outcome.kind},
        )


def _lower(
    trace: ConfirmedTrace, ds: TracedDataset, settings: Settings
) -> tuple[ResolvedTrace, FormulationOutcome]:
    resolved = resolve_trace(
        trace,
        rows=lambda: ds.rows(settings),
        columns=ds.ctx.columns,
        settings=settings,
        secondary=ds.secondary,
    )
    if trace.kind in TEMPLATE_IDS:
        intake.validate_data_object(trace.kind, resolved.bundle["data"], settings)
    intake.check_materialized_size(resolved.bundle, settings)
    formulation, ir = lower_bundle(resolved.bundle, trace, prompt_version=trace.prompt_version)
    outcome = FormulationOutcome(
        formulation=formulation,
        ir=ir,
        source="llm",
        prompt_version=trace.prompt_version,
        assumptions=list(ir.assumptions),
        warnings=trace_scope_warnings(trace),
        trace=trace.model_dump(mode="json"),
    )
    _check_direction(ds.ctx.text, outcome)
    return resolved, outcome


def refuse_before_work(problem_text: str, ref: Any, settings: Settings, llm_option: str) -> None:
    """The refusals that need neither the dataset nor the model, so the
    background route (``POST /v1/formulations``) can answer them at once."""
    if not settings.llm_available or llm_option == "offline":
        raise NoLlmAvailableError(
            "A table submitted with problem_type 'auto' is read by the formulation engine, "
            "and no language model is available here"
            + (" (options.llm is 'offline')" if llm_option == "offline" else
               " (no ANTHROPIC_API_KEY is configured)")
            + ". Name the template (problem_type) and map the columns yourself "
            "(data_ref.mapping) to formulate without it.",
            stage="formulating",
            details={"supported_types": list(TEMPLATE_IDS)},
        )
    if getattr(ref, "mapping", None) or getattr(ref, "options", None):
        raise ValidationApiError(
            "data_ref.mapping and data_ref.options belong to a template you name yourself. "
            "With problem_type 'auto' the formulation engine binds the columns from your "
            "words: drop them, or name the template (problem_type) to keep your mapping.",
            details={"field": "data_ref"},
        )
    tag = reserved_tag_in(problem_text)
    if tag:
        raise ValidationApiError(
            f"problem_text may not contain {tag!r}: it is one of the tags the formulation "
            "engine's input is framed with",
            details={"field": "problem_text"},
        )


def formulate_for_ref(
    problem_text: str,
    ref: Any,
    tenant_id: str,
    settings: Settings,
    *,
    llm_option: str = "auto",
    client: Any = None,
) -> TracedFormulationResult:
    """``POST /v1/formulate`` for a table.  Every ``QoptError`` raised after
    the model call carries ``.usage`` so the tokens are still billed."""
    refuse_before_work(problem_text, ref, settings, llm_option)
    ds = open_traced_dataset(problem_text, ref, tenant_id, settings)
    llm = formulate_traced(ds.ctx, settings=settings, client=client)
    try:
        trace = confirmed(llm.trace, PROMPT_VERSION)
        status = trace_status(trace)
        if status == NEEDS_ANSWER:
            review = build_review(trace, prompt_version=PROMPT_VERSION, status=status, dataset=ds.info())
            return TracedFormulationResult(
                status=status, trace=trace, review=review, usage=llm.usage,
                warnings=list(llm.warnings) + trace_scope_warnings(trace),
            )
        resolved, outcome = _lower(trace, ds, settings)
        review = build_review(
            trace, prompt_version=PROMPT_VERSION, status=READY, resolved=resolved, dataset=ds.info()
        )
        outcome.usage = dict(llm.usage)
        outcome.warnings = list(llm.warnings) + list(outcome.warnings)
        outcome.review = review
        return TracedFormulationResult(
            status=READY, trace=trace, review=review, usage=llm.usage,
            warnings=list(outcome.warnings), outcome=outcome,
            mapping_assumptions=list(resolved.mapping_assumptions),
        )
    except QoptError as exc:
        exc.usage = dict(llm.usage)  # type: ignore[attr-defined]
        raise


def confirm_for_ref(
    problem_text: str,
    ref: Any,
    trace: ConfirmedTrace,
    tenant_id: str,
    settings: Settings,
) -> ConfirmedModel:
    """``POST /v1/jobs`` with a confirmed trace: re-check, then lower.  No
    model call, so no API key is needed."""
    if trace.prompt_version != PROMPT_VERSION:
        raise FormulationInvalidError(
            f"This formulation was produced by {trace.prompt_version}, and the server now runs "
            f"{PROMPT_VERSION}, whose checks and lowering may differ. Formulate again and "
            "confirm the new restatement.",
            stage="formulating",
            errors=[{
                "code": "TRACE_VERSION",
                "path": "confirmed_trace.prompt_version",
                "message": f"expected {PROMPT_VERSION}, got {trace.prompt_version}",
            }],
        )
    ds = open_traced_dataset(problem_text, ref, tenant_id, settings)
    issues = check_trace(trace, ds.ctx)
    if issues:
        raise FormulationInvalidError(
            f"The confirmed formulation does not match the text or the dataset it is sent "
            f"with ({len(issues)} issue(s)). Send the trace exactly as POST /v1/formulate "
            "returned it, with the same problem_text and dataset, or formulate again.",
            stage="formulating",
            errors=[{**issue, "path": f"confirmed_trace.{issue['path']}"} for issue in issues],
        )
    blocking = trace.blocking_questions()
    if blocking:
        raise FormulationNeedsAnswerError(
            f"The formulation has {len(blocking)} blocking question(s) open, so it cannot be "
            "solved yet. Answer them in problem_text and formulate again.",
            stage="formulating",
            details={"blocking_questions": [q.model_dump(mode="json") for q in blocking]},
        )
    resolved, outcome = _lower(trace, ds, settings)
    review = build_review(
        trace, prompt_version=trace.prompt_version, status=READY, resolved=resolved, dataset=ds.info()
    )
    outcome.review = review
    return ConfirmedModel(
        bundle=resolved.bundle,
        review=review,
        provenance=ds.info(),
        mapping_assumptions=list(resolved.mapping_assumptions),
        outcome=outcome,
    )


__all__ = [
    "ConfirmedModel",
    "TracedDataset",
    "TracedFormulationResult",
    "confirm_for_ref",
    "formulate_for_ref",
    "is_table_ref",
    "open_traced_dataset",
]
