"""Public request/response models (SPEC section 5) - mirrors but decoupled
from the IR.  Request models are closed (``extra="forbid"``) so a typo in an
option name is a 422, never a silently ignored field.

Submit-time rules (SPEC section 5 ``POST /v1/jobs``, architect decision 3):

* BOTH ``data`` and ``problem_text`` are required.  ``data`` is the complete
  dataset to optimize, already in the format of the problem type it is
  submitted under; ``problem_text`` says what to do with it and must state a
  direction (minimize / maximize or a recognised synonym).  Neither is
  optional and neither is inferred: a model built from half a dataset, or
  optimized in a direction nobody stated, is not an answer a customer can
  act on.
* ``problem_text`` <= 20 000 chars, serialized ``data`` <= ``QOPT_MAX_DATA_BYTES``
  (8 MB by default) -- a memory guard on the request body, not a cap on how
  big a problem may be; that is ``QOPT_MAX_VARS`` alone;
* unknown ``problem_type`` / ``options.solver`` names are 422;
* ``time_limit_s`` above the plan cap is NOT rejected here - the pipeline
  clamps it and records a warning in the result.
"""

from __future__ import annotations

import json
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.config import Settings, get_settings
from app.ir.sense import ACCEPTED_PHRASING, read_sense
from app.llm.assist import ConfirmedAssist
from app.llm.trace import ConfirmedTrace
from app.solvers.select import SOLVER_CHOICES
from app.templates.registry import (
    DATASET_SIGNATURES,
    TEMPLATE_IDS,
    dataset_shape_help,
    infer_template_id,
)

MAX_PROBLEM_TEXT_CHARS = 20_000
#: Shipped default for the intake payload guard.  The value actually enforced
#: is ``settings.max_data_bytes`` (``QOPT_MAX_DATA_BYTES``); this constant is
#: the default it falls back to, and is what the docs and the dashboard pin to,
#: so the two can never drift.
MAX_DATA_BYTES = int(Settings.model_fields["max_data_bytes"].default)

ProblemType = Literal["auto", "tsp", "knapsack", "portfolio", "maxcut", "scheduling", "generic"]
SolverName = Literal["auto", "exact", "annealer", "tabu", "pt", "sb", "sqa", "qaoa", "hardware"]
LlmMode = Literal["auto", "offline"]

PROBLEM_TYPES: tuple[str, ...] = ("auto",) + tuple(TEMPLATE_IDS) + ("generic",)
JOB_STATUSES: tuple[str, ...] = (
    "queued", "formulating", "compiling", "solving", "postprocessing", "explaining",
    "succeeded", "failed", "cancelled",
)

# The Literal above must track the registries exactly (an import-time check
# so a new template or solver cannot drift past the API).
assert set(PROBLEM_TYPES) == {"auto", "generic", *TEMPLATE_IDS}, PROBLEM_TYPES
assert set(SOLVER_CHOICES) == {"auto", "exact", "annealer", "tabu", "pt", "sb", "sqa", "qaoa", "hardware"}, SOLVER_CHOICES


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _fmt_bytes(n: int) -> str:
    return f"{n / (1024 * 1024):g} MB" if n >= 1024 * 1024 else f"{n // 1024} KB"


def _data_size_ok(data: Any, cap: int) -> bool:
    try:
        raw = json.dumps(data, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return False
    return len(raw.encode("utf-8")) <= cap


def _check_data(problem_type: str, data: Any) -> None:
    """``data`` must be present, be a non-empty JSON object, fit the size cap,
    and - unless it is a ``generic`` formulation - carry the top-level keys of
    a known template shape."""
    if data is None:
        raise ValueError(
            "data is required: submit the complete dataset you want optimized, "
            f"in the documented format ({dataset_shape_help()})"
        )
    if not isinstance(data, dict) or not data:
        raise ValueError(
            "data must be a non-empty JSON object holding the complete dataset"
        )
    cap = int(get_settings().max_data_bytes)
    if not _data_size_ok(data, cap):
        raise ValueError(
            f"data must serialize to at most {_fmt_bytes(cap)} of JSON. This is a "
            "limit on the size of the request body, not on how big a problem may "
            "be; a model is bounded by QOPT_MAX_VARS alone"
        )
    if problem_type == "generic":
        return
    if problem_type in DATASET_SIGNATURES:
        missing = [k for k in DATASET_SIGNATURES[problem_type] if k not in data]
        if missing:
            raise ValueError(
                f"data is not a valid {problem_type} dataset: missing required key(s) "
                f"{', '.join(missing)}; expected {{{', '.join(DATASET_SIGNATURES[problem_type])}}}"
            )
        return
    # problem_type == "auto": the dataset itself has to name its template
    if infer_template_id(data) is None:
        raise ValueError(
            "data does not match any known dataset format, so problem_type 'auto' "
            f"cannot route it. Expected one of - {dataset_shape_help()} - or set "
            "problem_type explicitly (use 'generic' to supply your own formulation)"
        )


def _check_text(problem_text: Optional[str]) -> None:
    """``problem_text`` must be present and must state an optimization
    direction; the direction is checked against the built model in stage 2."""
    if not isinstance(problem_text, str) or not problem_text.strip():
        raise ValueError(
            "problem_text is required: say what you want optimized and in which "
            f"direction - {ACCEPTED_PHRASING}"
        )
    reading = read_sense(problem_text)
    if reading.ambiguous:
        raise ValueError(
            "problem_text states both directions with equal weight "
            f"(minimize: {', '.join(reading.minimize_terms)}; "
            f"maximize: {', '.join(reading.maximize_terms)}); "
            "state a single objective direction"
        )
    if reading.sense is None:
        raise ValueError(
            "problem_text does not say which direction to optimize; use one of "
            f"{ACCEPTED_PHRASING}"
        )


def _check_problem_inputs(problem_text: Optional[str], problem_type: str, data: Any) -> None:
    _check_data(problem_type, data)
    _check_text(problem_text)


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------


class JobOptions(_Closed):
    solver: SolverName = "auto"
    seed: Optional[int] = None
    time_limit_s: Optional[float] = Field(default=None, gt=0, description="seconds; plan-capped")
    num_reads: Optional[int] = Field(default=None, ge=1)
    # the ceiling bounds the QAOA sampler's device memory (~56 B per shot)
    shots: Optional[int] = Field(default=None, ge=1, le=1_000_000)
    qaoa_reps: int = Field(default=2, ge=1, le=20)
    # GPU solver knobs (SPEC section 7.2); every default is recorded in solver.params.
    sb_variant: Optional[Literal["discrete", "ballistic"]] = None
    sb_num_steps: Optional[int] = Field(default=None, ge=100, le=1_000_000)
    sb_dt: Optional[float] = Field(default=None, gt=0, le=2.0)
    # Simulated quantum annealing knobs: Trotter slices (even), sweeps, and the
    # fixed inverse temperature / initial transverse field in units of the
    # model's RMS local field; defaults from settings, all recorded in solver.params.
    sqa_trotter: Optional[int] = Field(default=None, ge=2, le=256, description="even number of Trotter slices")
    sqa_num_sweeps: Optional[int] = Field(default=None, ge=10, le=100_000)
    sqa_beta: Optional[float] = Field(default=None, gt=0, le=1000.0)
    sqa_gamma0: Optional[float] = Field(default=None, gt=0, le=100.0)
    # Parallel tempering knobs: replicas per temperature, temperatures, sweeps
    # (one flip per chain each) and sweeps between exchange rounds; defaults from
    # settings, all recorded in solver.params.
    pt_replicas: Optional[int] = Field(default=None, ge=1, le=4096)
    pt_temps: Optional[int] = Field(default=None, ge=2, le=256)
    pt_sweeps: Optional[int] = Field(default=None, ge=100, le=10_000_000)
    pt_swap_interval: Optional[int] = Field(default=None, ge=1, le=100_000)
    qaoa_dtype: Optional[Literal["complex64", "complex128"]] = None
    explain: bool = True
    llm: LlmMode = "auto"

    @model_validator(mode="after")
    def _sqa_trotter_is_even(self) -> "JobOptions":
        # the ring of Trotter slices is updated as a checkerboard, which needs an even count
        if self.sqa_trotter is not None and self.sqa_trotter % 2:
            raise ValueError("sqa_trotter must be an even number of Trotter slices")
        return self


TEXT_FIELD_DESCRIPTION = (
    "Required. What you want optimized, in your own words, stating a direction: "
    + ACCEPTED_PHRASING
    + ". The direction is checked against the model built from your data; a "
    "mismatch is rejected (OBJECTIVE_MISMATCH) rather than silently solved."
)

DATA_FIELD_DESCRIPTION = (
    "Required. The complete dataset to optimize, already in this problem type's "
    "format. Expected top-level keys - " + dataset_shape_help() + " - or the "
    "generic formulation object when problem_type is 'generic'. Values are used "
    "verbatim: nothing is invented, extrapolated or substituted."
)


def _fill_data_slot(values: Any) -> Any:
    """Let ``data_ref`` stand in for the required ``data`` field.

    ``data`` stays declared required-but-nullable so pydantic's own
    missing-field machinery still reports it: a caller who forgets everything
    gets "problem_text: Field required" AND "data: Field required", which is
    the contract the API has always kept (api e2e:
    test_missing_required_fields_carry_the_field_paths).  When ``data_ref`` IS
    supplied, ``data`` is filled in as ``None`` here so the field is satisfied
    and the after-validator can enforce "exactly one of the two".
    """
    if isinstance(values, dict) and values.get("data_ref") is not None and "data" not in values:
        values = dict(values)
        values["data"] = None
    return values


def _check_one_data_source(data: Any, data_ref: Any, kind: str) -> None:
    if data is not None and data_ref is not None:
        raise ValueError(
            "send either data (inline) or data_ref (an uploaded dataset), not both: "
            "with both present there is no way to tell which one you meant to " + kind
        )
    if data is None and data_ref is None:
        raise ValueError(
            "data is required: submit the complete dataset you want optimized, "
            f"in the documented format ({dataset_shape_help()}) - or upload it first "
            "and reference it with data_ref, which has no size limit"
        )


class DataRef(_Closed):
    """Point a job at an already-uploaded dataset instead of inlining it.

    This is the path a machine that is not this one uses.  The bytes arrive
    ahead of the job through ``POST /v1/datasets`` + chunked ``PUT``, which
    has no size ceiling; the job then carries only the id, the column mapping
    and whatever scalars the template needs.  The model is built here, on the
    box that will solve it.
    """

    dataset_id: str = Field(..., min_length=1, max_length=64)
    #: template column -> dataset column, e.g. {"weight": "kg", "value": "profit"}.
    #: Not needed when the dataset is a ready-made JSON ``data`` object.
    mapping: dict[str, Any] = Field(default_factory=dict)
    #: scalars the shape needs that no column carries: knapsack capacity,
    #: portfolio budget_k / risk_aversion, scheduling n_slots, tsp symmetrise.
    options: dict[str, Any] = Field(default_factory=dict)
    #: the second file some templates take -- portfolio's covariance matrix,
    #: scheduling's conflicts list.
    secondary_dataset_id: Optional[str] = Field(default=None, max_length=64)


DATA_REF_DESCRIPTION = (
    "An uploaded dataset to build `data` from, as an alternative to sending it "
    "inline. Exactly one of `data` or `data_ref` is required. Upload with "
    "POST /v1/datasets then chunked PUT .../content, which has no size limit; the "
    "columns are mapped and the model built server-side."
)


#: Ceiling on a serialized ``confirmed_trace`` (a memory guard on the body).
MAX_TRACE_BYTES = 256 * 1024

CONFIRMED_TRACE_DESCRIPTION = (
    "The formulation POST /v1/formulate returned for an uploaded table (its `trace`), sent "
    "back unchanged once you have checked its restatement and review. Only with "
    "problem_type 'auto' and a data_ref without mapping or options. It is re-checked "
    "against the same problem_text and dataset before anything is solved, and refused "
    "while it has a blocking question open."
)


def _check_confirmed_trace(
    trace: ConfirmedTrace, problem_type: str, data: Any, data_ref: Optional["DataRef"]
) -> None:
    if problem_type != "auto" or data is not None or data_ref is None:
        raise ValueError(
            "confirmed_trace is only accepted with problem_type 'auto' and a data_ref pointing "
            "at the uploaded table it was formulated against"
        )
    if data_ref.mapping or data_ref.options:
        raise ValueError(
            "a confirmed_trace carries its own column bindings: send data_ref without "
            "mapping or options"
        )
    raw = json.dumps(trace.model_dump(mode="json"), separators=(",", ":"))
    if len(raw.encode("utf-8")) > MAX_TRACE_BYTES:
        raise ValueError(f"confirmed_trace must serialize to at most {_fmt_bytes(MAX_TRACE_BYTES)}")


CONFIRMED_ASSIST_DESCRIPTION = (
    "The check POST /v1/formulate returned with options.assist (its `assist`), sent back "
    "unchanged. Only with the named template (or 'generic') and the same data or data_ref "
    "it was made against. It is re-checked against the same problem_text and data before "
    "anything is solved: a changed text or dataset, another template or another prompt "
    "version is refused. The job solves the model it describes: the data's model plus the "
    "rules it added."
)

ACKNOWLEDGE_DESCRIPTION = (
    "Set true only after the person who asked has seen the check's mismatches (its review's "
    "text_vs_data, data_vs_text, not_added and questions) and chosen to solve anyway. "
    "Without it a check with mismatches is refused (MISMATCH_NOT_ACKNOWLEDGED). The result "
    "records it."
)


def _check_confirmed_assist(
    check: Optional[ConfirmedAssist], problem_type: str, confirmed_trace: Any, acknowledge: bool
) -> None:
    if check is None:
        if acknowledge:
            raise ValueError("acknowledge_mismatches goes with a confirmed_assist, and none was sent")
        return
    if problem_type == "auto":
        raise ValueError(
            "confirmed_assist is only accepted with the template it was made for (problem_type) "
            "or 'generic', never 'auto'"
        )
    if confirmed_trace is not None:
        raise ValueError("send confirmed_trace or confirmed_assist, not both")
    raw = json.dumps(check.model_dump(mode="json"), separators=(",", ":"))
    if len(raw.encode("utf-8")) > MAX_TRACE_BYTES:
        raise ValueError(f"confirmed_assist must serialize to at most {_fmt_bytes(MAX_TRACE_BYTES)}")


class JobSubmit(_Closed):
    problem_text: str = Field(
        ..., max_length=MAX_PROBLEM_TEXT_CHARS, description=TEXT_FIELD_DESCRIPTION
    )
    problem_type: ProblemType = "auto"
    data: Optional[dict[str, Any]] = Field(..., description=DATA_FIELD_DESCRIPTION)
    data_ref: Optional[DataRef] = Field(default=None, description=DATA_REF_DESCRIPTION)
    options: JobOptions = Field(default_factory=JobOptions)
    confirmed_trace: Optional[ConfirmedTrace] = Field(
        default=None, description=CONFIRMED_TRACE_DESCRIPTION
    )
    confirmed_assist: Optional[ConfirmedAssist] = Field(
        default=None, description=CONFIRMED_ASSIST_DESCRIPTION
    )
    acknowledge_mismatches: bool = Field(default=False, description=ACKNOWLEDGE_DESCRIPTION)

    _fill = model_validator(mode="before")(staticmethod(_fill_data_slot))

    @model_validator(mode="after")
    def _require_inputs(self) -> "JobSubmit":
        _check_one_data_source(self.data, self.data_ref, "optimize")
        # data_ref's dataset is resolved and validated in the route, where the
        # tenant is known; only the direction can be checked this early.
        if self.data is not None:
            _check_problem_inputs(self.problem_text, self.problem_type, self.data)
        else:
            _check_text(self.problem_text)
        if self.confirmed_trace is not None:
            _check_confirmed_trace(self.confirmed_trace, self.problem_type, self.data, self.data_ref)
        _check_confirmed_assist(self.confirmed_assist, self.problem_type, self.confirmed_trace,
                                self.acknowledge_mismatches)
        return self


class JobLinks(BaseModel):
    self: str
    result: str


class JobSubmitted(BaseModel):
    job_id: str
    status: str
    links: JobLinks


class StageStatus(BaseModel):
    name: str
    status: Literal["pending", "running", "done", "failed", "skipped"]
    ms: Optional[float] = None


class JobError(BaseModel):
    error_code: str
    detail: str
    stage: Optional[str] = None


class JobStatus(BaseModel):
    job_id: str
    status: str
    stages: list[StageStatus]
    created_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    error: Optional[JobError] = None


class JobSummary(BaseModel):
    job_id: str
    status: str
    problem_type: Optional[str] = None
    created_at: str
    finished_at: Optional[str] = None


class JobList(BaseModel):
    jobs: list[JobSummary]
    next_cursor: Optional[str] = None


class JobCancelled(BaseModel):
    job_id: str
    status: Literal["cancelled"]


class JobFailedClosure(BaseModel):
    job_id: str
    status: Literal["failed"]
    error: JobError


Certificate = Literal["optimal", "optimal_milp", "bounded", "heuristic"]
AnswerSource = Literal["solver", "repaired_solver", "classical_baseline", "exact_reference"]
ReferenceMethod = Literal["exhaustive", "knapsack_dp", "held_karp", "tsp_mtz_milp", "milp"]
ReferenceStatus = Literal["proven_optimal", "time_limit", "infeasible", "skipped", "error"]


class ReferenceQuality(BaseModel):
    """``quality.reference`` (SPEC section 4.4): the exact classical reference
    solved from the same model.  ``objective`` and ``bound`` are in the
    problem's own sense; ``bound`` is the best objective any solution can
    reach (equal to ``objective`` when proven)."""

    model_config = ConfigDict(extra="allow")

    method: Optional[ReferenceMethod] = None
    status: ReferenceStatus
    objective: Optional[float] = None
    bound: Optional[float] = None
    time_s: Optional[float] = None
    reason: Optional[str] = None


class ResultQuality(BaseModel):
    """``quality`` (SPEC section 4.4), every number in the problem's own sense.
    ``gap_vs_baseline`` is positive when the answer beat the classical
    baseline; the exact-reference gaps and ``solver_gap_vs_baseline`` (the
    QUBO path's own answer against the baseline) are positive when WORSE.
    ``optimal`` is an exact-arithmetic proof, ``optimal_milp`` a floating-point
    solver's proof (HiGHS), ``bounded`` a proven bound without optimality,
    ``heuristic`` nothing certified or bounded the answer."""

    model_config = ConfigDict(extra="allow")

    certificate: Certificate
    baseline_method: str
    baseline_objective: Optional[float] = None
    baseline_wall_ms: Optional[int] = None
    gap_vs_baseline: Optional[float] = None
    gap_vs_baseline_pct: Optional[float] = None
    optimal_objective: Optional[float] = None
    baseline_feasible: bool
    solver_feasible: bool
    reference: ReferenceQuality
    gap_vs_exact: Optional[float] = None
    gap_vs_exact_pct: Optional[float] = None
    optimality_gap_bound: Optional[float] = None
    optimality_gap_bound_pct: Optional[float] = None
    solver_objective: Optional[float] = None
    solver_gap_vs_exact: Optional[float] = None
    solver_gap_vs_exact_pct: Optional[float] = None
    solver_gap_vs_baseline: Optional[float] = None
    solver_gap_vs_baseline_pct: Optional[float] = None


class ResultSolution(BaseModel):
    """``solution`` (SPEC section 4.4); the domain view is template-shaped.
    ``produced_by`` is the readable name of the method that produced the
    answer ("annealer", "nearest-neighbour + 2-opt", "exact MILP (HiGHS)");
    ``source`` says which of the four paths it came from."""

    model_config = ConfigDict(extra="allow")

    source: AnswerSource
    produced_by: Optional[str] = None
    feasible: bool


class JobResult(BaseModel):
    """SPEC section 4.4.  The answer's source and the quality block are
    typed; everything else is kept loose (the pipeline is the source of truth)."""

    model_config = ConfigDict(extra="allow")

    job_id: str
    status: Literal["succeeded"]
    solution: ResultSolution
    objective_value: Optional[float] = None
    kpis: dict[str, Any]
    quality: ResultQuality
    explanation: dict[str, Any]
    formulation: dict[str, Any]
    solver: dict[str, Any]
    usage: dict[str, Any]
    warnings: list[str]


class JobArtifacts(BaseModel):
    model_config = ConfigDict(extra="allow")

    job_id: str
    ir: dict[str, Any]
    qubo: dict[str, Any]
    penalty_report: list[dict[str, Any]]
    verification: dict[str, Any]
    variable_map: dict[str, Any]
    samples_top: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# formulate (dry run)
# ---------------------------------------------------------------------------


ASSIST_DESCRIPTION = (
    "Have the language model read problem_text against the data of the template you "
    "name (or your generic model): it reports where the text and the data disagree, in "
    "both directions, and adds the extra rules the text asks for (knapsack, portfolio and "
    "generic) to the model, where the compiler turns them into penalties like every other "
    "constraint. The response adds `status` ('ready' or 'mismatch'), the check to confirm "
    "(`assist`) and its `review`; send the check back to POST /v1/jobs as confirmed_assist "
    "to solve exactly that model. Needs a named problem_type or 'generic' and a language "
    "model (options.llm 'auto' on a server with a key)."
)


class FormulateOptions(_Closed):
    llm: LlmMode = "auto"
    assist: bool = Field(default=False, description=ASSIST_DESCRIPTION)


class FormulateRequest(_Closed):
    problem_text: str = Field(
        ..., max_length=MAX_PROBLEM_TEXT_CHARS, description=TEXT_FIELD_DESCRIPTION
    )
    problem_type: ProblemType = "auto"
    data: Optional[dict[str, Any]] = Field(..., description=DATA_FIELD_DESCRIPTION)
    data_ref: Optional[DataRef] = Field(default=None, description=DATA_REF_DESCRIPTION)
    options: FormulateOptions = Field(default_factory=FormulateOptions)

    _fill = model_validator(mode="before")(staticmethod(_fill_data_slot))

    @model_validator(mode="after")
    def _require_inputs(self) -> "FormulateRequest":
        _check_one_data_source(self.data, self.data_ref, "formulate against")
        if self.data is not None:
            _check_problem_inputs(self.problem_text, self.problem_type, self.data)
        else:
            _check_text(self.problem_text)
        if self.options.assist and self.problem_type == "auto":
            raise ValueError(
                "options.assist reads your text against the template you chose: name it "
                "(problem_type) or send problem_type 'generic' with your own model"
            )
        return self


class CompilePreview(BaseModel):
    n_binary_vars: int
    penalty_report: list[dict[str, Any]]
    verification: dict[str, Any]


class LlmUsage(BaseModel):
    llm_input_tokens: int
    llm_output_tokens: int


class FormulateResponse(BaseModel):
    """The dry run.  Every route returns the first six fields; a table read by
    the formulation engine (``problem_type: "auto"`` + ``data_ref``) adds
    ``status``, ``trace`` and ``review``, and while ``status`` is
    ``needs_answer`` there is no ``formulation``, ``ir`` or
    ``compile_preview`` yet.  An assisted check (``options.assist``) adds
    ``status`` (``ready`` or ``mismatch``), ``assist`` (the check to confirm)
    and ``review``.  The route excludes fields it did not set."""

    formulation: Optional[dict[str, Any]] = None
    ir: Optional[dict[str, Any]] = None
    assumptions: list[str]
    warnings: list[str]
    compile_preview: Optional[CompilePreview] = None
    usage: LlmUsage
    status: Optional[Literal["ready", "needs_answer", "mismatch"]] = None
    trace: Optional[dict[str, Any]] = None
    assist: Optional[dict[str, Any]] = None
    review: Optional[dict[str, Any]] = None


class FormulationLinks(BaseModel):
    self: str


class FormulationSubmitted(BaseModel):
    """``POST /v1/formulations``: the check was accepted (or an identical
    one, still running or just finished, was found: ``deduplicated``)."""

    formulation_id: str
    status: Literal["running", "done", "failed"]
    links: FormulationLinks
    deduplicated: bool


class FormulationCheck(BaseModel):
    """``GET /v1/formulations/{id}``.  ``result`` is exactly the body
    ``POST /v1/formulate`` returns; ``error`` is the problem+json body it
    would have returned (its ``status`` is the HTTP status)."""

    formulation_id: str
    status: Literal["running", "done", "failed"]
    created_at: str
    finished_at: Optional[str] = None
    result: Optional[dict[str, Any]] = None
    error: Optional[dict[str, Any]] = None


# ---------------------------------------------------------------------------
# catalog & account
# ---------------------------------------------------------------------------


class TemplateInfo(BaseModel):
    id: str
    title: str
    description: str
    industries: list[str]
    data_schema: dict[str, Any]
    example_text: str
    example_request: dict[str, Any]
    limits: dict[str, Any]


class SolverInfo(BaseModel):
    name: str
    description: str
    max_vars: Optional[int] = None
    is_quantum_circuit: bool
    # "classical" | "quantum_inspired" | "quantum_simulated" (| "quantum_hardware" for the slot)
    solver_class: str = "classical"
    # the device this backend uses on this deployment: "cpu" | "cuda" (null for the hardware slot)
    device: Optional[str] = "cpu"
    # Always true for every registered backend -- kept so clients written
    # against the pre-1.0 catalog keep parsing.  Only the hardware slot can be
    # false, and only because no adapter is installed on this deployment.
    available_to_you: bool


USAGE_METRIC_KEYS: tuple[str, ...] = (
    "jobs_submitted",
    "jobs_succeeded",
    "jobs_failed",
    "llm_input_tokens",
    "llm_output_tokens",
    "solver_wall_ms",
    "variables_total",
)


class UsageMetrics(BaseModel):
    jobs_submitted: int = 0
    jobs_succeeded: int = 0
    jobs_failed: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    solver_wall_ms: int = 0
    variables_total: int = 0


class UsageDay(UsageMetrics):
    date: str


class UsagePeriod(BaseModel):
    from_: str = Field(alias="from")
    to: str
    model_config = ConfigDict(populate_by_name=True)


class UsageReport(BaseModel):
    tenant_id: str
    period: UsagePeriod
    metrics: UsageMetrics
    daily: list[UsageDay]


class Health(BaseModel):
    status: str
    mode: Literal["llm", "offline"]
    version: str


class Ready(BaseModel):
    status: str
    db: bool
    solvers: list[str]
    llm_available: bool


# ---------------------------------------------------------------------------
# admin
# ---------------------------------------------------------------------------


class TenantCreate(_Closed):
    name: str = Field(min_length=1, max_length=200)


class TenantCreated(BaseModel):
    tenant_id: str
    api_key: str
    name: str


class TenantInfo(BaseModel):
    id: str
    name: str
    disabled: bool
    created_at: str


class TenantPatch(_Closed):
    disabled: Optional[bool] = None

    @model_validator(mode="after")
    def _something_to_patch(self) -> "TenantPatch":
        if self.disabled is None:
            raise ValueError("provide disabled")
        return self


class RotatedKey(BaseModel):
    tenant_id: str
    api_key: str


class UsageExportRow(BaseModel):
    tenant_id: str
    date: str
    metric: str
    qty: float


# ---------------------------------------------------------------------------
# datasets (remote intake)
# ---------------------------------------------------------------------------


DATASET_STATUSES: tuple[str, ...] = ("uploading", "ready", "failed")


class DatasetCreate(_Closed):
    filename: str = Field(..., min_length=1, max_length=255)
    content_type: Optional[str] = Field(default=None, max_length=255)
    #: total size, when the client knows it.  Advisory: it is reported back on
    #: completion so a truncated upload is visible, and it is never trusted as
    #: a substitute for the bytes actually received.
    size_bytes: Optional[int] = Field(default=None, ge=0)


class DatasetCreated(BaseModel):
    dataset_id: str
    status: str
    #: bytes the client should send per PUT.  A ceiling on ONE request, not on
    #: the file: send as many chunks as the file needs.
    chunk_size: int
    #: 0 means no configured limit -- the volume's free space is the only bound.
    max_upload_bytes: int
    upload_url: str
    complete_url: str
    expires_at: Optional[str] = None


class DatasetChunkAck(BaseModel):
    dataset_id: str
    received_bytes: int
    #: offset the next PUT must use; also what to resume from after a drop.
    next_offset: int
    complete_url: str


class DatasetComplete(_Closed):
    #: hex sha256 of the whole file; verified against the blob when given.
    sha256: Optional[str] = Field(default=None, min_length=64, max_length=64)


class DatasetInfo(BaseModel):
    dataset_id: str
    filename: str
    status: str
    kind: Optional[str] = None
    size_bytes: int
    sha256: Optional[str] = None
    content_type: Optional[str] = None
    created_at: str
    completed_at: Optional[str] = None
    expires_at: Optional[str] = None
    #: format, encoding, delimiter, columns, numeric_columns, n_rows, preview.
    #: Absent until the upload is completed.
    profile: Optional[dict[str, Any]] = None
    error: Optional[dict[str, Any]] = None
    next_offset: Optional[int] = None


class DatasetList(BaseModel):
    datasets: list[DatasetInfo]
    next_cursor: Optional[str] = None


class DatasetDeleted(BaseModel):
    dataset_id: str
    deleted: bool


class MappingPreviewRequest(_Closed):
    """Dry-run a mapping: build the model, report its size, never queue a job."""

    problem_type: str
    mapping: dict[str, Any] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)
    secondary_dataset_id: Optional[str] = Field(default=None, max_length=64)


class MappingPreview(BaseModel):
    dataset_id: str
    problem_type: str
    valid: bool
    n_binary_vars: Optional[int] = None
    max_vars: int
    assumptions: list[str] = Field(default_factory=list)
    #: the built data object, truncated for display when it is large
    data_preview: Optional[dict[str, Any]] = None
    data_bytes: Optional[int] = None
    truncated: bool = False
