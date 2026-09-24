"""The orchestrator: stages 2-7 for ONE job (SPEC section 3).

``run_job`` is synchronous and runs inside the worker's ThreadPoolExecutor.
It is the only module that knows the whole flow:

  formulating -> compiling -> solving -> postprocessing -> explaining -> succeeded

* the exact classical reference (``app/postprocess/reference.py``) solves the
  formulated IR at the start of "compiling" -- no new public stage -- on at
  most min(reference_time_limit_s, 25 % of the time limit, 25 % of the time
  left); it is kept on the context for postprocess and never fails a job;
* every stage transition stamps its wall-ms into ``stage_timings``;
* artifacts (IR, compiled summary, penalty_report, verification, variable_map,
  samples_top) are persisted as they become available;
* ``cancel_check()`` runs between stages (best-effort abort -> ``cancelled``);
* the deadline from ``options.time_limit_s`` (clamped to ``settings.max_time_limit_s``, with a
  warning) is propagated: the solver and the baseline get the REMAINING budget;
* any ``QoptError`` maps to ``{error_code, detail, stage}``; anything else is
  an opaque ``INTERNAL`` with the stack trace only in the server log;
* metering is written per stage, so a failed job still bills what it used.

Nothing here raises: ``run_job`` returns after persisting a terminal status.
"""

from __future__ import annotations

import time
import traceback
from typing import Any, Callable, Optional

from app.compiler import COMPILE_VERIFY_FAILED, compile_ir
from app.config import Settings
from app.errors import (
    CompileError,
    DatasetInvalidError,
    ObjectiveMismatchError,
    QoptError,
    ValidationApiError,
)
from app.ir.sense import ACCEPTED_PHRASING, model_sense, read_sense
from app.llm.assist import ConfirmedAssist, parse_assist
from app.llm.assist_lowering import lower_assist_bundle
from app.llm.explainer import explain
from app.llm.formulator import (
    FormulationOutcome,
    formulate_from_template,
    lower_formulation,
    parse_formulation,
)
from app.llm.offline import formulate_offline, route_problem_type
from app.llm.trace import ConfirmedTrace, parse_trace
from app.llm.trace_lowering import lower_bundle, trace_scope_warnings
from app.observability import log_event, metrics
from app.postprocess import audit, postprocess
from app.postprocess.reference import (
    STATUS_ERROR,
    ReferenceResult,
    reference_budget,
    run_reference,
)
from app.services import metering
from app.solvers import GpuLeaseCancelled, SolveParams, choose_solver
from app.store import datasets as datasets_repo
from app.store import jobs as jobs_repo
from app.store import tenants as tenants_repo
from app.templates.registry import TEMPLATE_IDS, dataset_shape_help, get_template

STAGE_FORMULATING = "formulating"
STAGE_COMPILING = "compiling"
STAGE_SOLVING = "solving"
STAGE_POSTPROCESSING = "postprocessing"
STAGE_EXPLAINING = "explaining"

#: The pipeline stages in order (status values while running).
PIPELINE_STAGES: tuple[str, ...] = (
    STAGE_FORMULATING,
    STAGE_COMPILING,
    STAGE_SOLVING,
    STAGE_POSTPROCESSING,
    STAGE_EXPLAINING,
)

#: The seven SPEC section 3 stage names shown on GET /v1/jobs/{id}.
STATUS_STAGES: tuple[str, ...] = ("submit",) + PIPELINE_STAGES + ("complete",)

SOLVER_MODE = "simulated"
SAMPLES_TOP_K = 20

#: Disclosure for the structured routes (named template, generic + data, and
#: ``auto`` + a data object, whose own keys select the template).
#: Every request now carries BOTH the dataset and the objective sentence, and
#: the sentence is not ignored - its DIRECTION is checked against the model
#: (see ``_check_objective``).  What the prose still cannot do on these routes
#: is add structure: an exclusion, a preference or an extra limit written only
#: in words is absent from the IR, and "certified optimal" refers to the model
#: in formulation.ir, not to the sentence (external evaluation H-02).
TEXT_SCOPE_WARNING = (
    "The model was built from the supplied data; problem_text was used only to confirm "
    "the optimization direction. Any additional requirement stated only in prose - an "
    "exclusion, a preference, an extra limit - is NOT in the model, and "
    "quality.certificate refers only to the model shown in formulation.ir. Encode such "
    "requirements in the dataset, or submit problem_type 'generic' with your own "
    "constraints."
)


def has_text(value: Any) -> bool:
    """True when a request actually carries free text."""
    return isinstance(value, str) and bool(value.strip())


class _Cancelled(Exception):
    """Raised between stages when the customer asked for cancellation."""


class _Ctx:
    """Mutable per-run state shared by the stage functions."""

    def __init__(self, job: dict[str, Any], settings: Settings, db_path: Optional[str]) -> None:
        self.job = job
        self.job_id: str = str(job["id"])
        self.tenant_id: str = str(job["tenant_id"])
        self.settings = settings
        self.db_path = db_path
        request = job.get("request_json") or {}
        self.request: dict[str, Any] = request if isinstance(request, dict) else {}
        # A job submitted with data_ref carries a PATH, not a dataset: the model
        # was built from the upload at submit time and written beside it
        # (routes_jobs.submit_job).  Only the path is picked up here --
        # ``__init__`` runs outside run_job's try block, so reading the file
        # here would turn a missing model into an exception that escapes
        # run_job and leaves the job to be re-queued forever.  ``load_data``
        # does the read, from inside the pipeline, where a failure becomes a
        # failed job with a reason.
        self.intake: dict[str, Any] = self.request.get("intake") or {}
        self.data_file: Optional[str] = self.request.get("data_file") or None
        options = self.request.get("options") or {}
        self.options: dict[str, Any] = options if isinstance(options, dict) else {}
        self.seed: Optional[int] = _opt_int(self.options.get("seed"), job.get("seed"))
        # Assumptions the column mapping had to make (symmetrising a distance
        # matrix, inferring nodes from an edge list) are the customer's to see:
        # they ride out on the result with every other warning, because a model
        # built on a silent guess is not an answer anyone can act on.
        self.warnings: list[str] = [
            f"dataset mapping: {a}" for a in (self.intake.get("assumptions") or [])
        ]
        self.started = time.perf_counter()
        self.deadline = self.started
        self.time_limit_s = float(settings.default_time_limit_s)
        self.stage: str = STAGE_FORMULATING
        self.stage_started = time.perf_counter()
        # polled by GPU backends while they wait for the GPU lease (set by run_job)
        self.cancel_check: Callable[[], bool] = lambda: False
        self.usage = {"llm_input_tokens": 0, "llm_output_tokens": 0}
        self.artifacts: dict[str, Any] = {}
        # stage products
        self.outcome: Optional[FormulationOutcome] = None
        # a confirmed trace's side constraints are unknown to the template
        # baseline, so it is not offered as the compile witness (see _witness)
        self.skip_witness = False
        self.template: Any = None
        self.data: Any = None
        # the exact classical reference, solved from the IR after formulate and
        # before compile; postprocess measures and bounds the answer with it.
        # It is not handed to compile_ir (not the compile witness, yet).
        self.reference: Optional[ReferenceResult] = None
        self.compiled: Any = None
        self.backend: Any = None
        self.solve_result: Any = None
        self.post: Any = None
        self.explanation: Any = None

    def load_data(self) -> Any:
        """The job's ``data``, read from the materialized model when the job
        was submitted by reference.  Called from inside the pipeline so a
        vanished file fails the job with a reason instead of escaping."""
        data = self.request.get("data")
        if data is not None or not self.data_file:
            return data
        try:
            data = datasets_repo.read_materialized(str(self.data_file))
        except (OSError, ValueError) as exc:
            raise DatasetInvalidError(
                "The dataset built for this job is no longer readable on the server "
                f"({type(exc).__name__}). Re-submit the job; if it was queued across a "
                "data directory change, re-upload the dataset first.",
                stage=STAGE_FORMULATING,
                details={"data_file": str(self.data_file)},
            ) from None
        self.request["data"] = data
        return data

    # -- helpers -------------------------------------------------------------

    def remaining(self) -> float:
        return self.deadline - time.perf_counter()

    def elapsed_stage_ms(self) -> float:
        return (time.perf_counter() - self.stage_started) * 1000.0

    def meter(self, metric: str, qty: Any) -> None:
        metering.record(self.tenant_id, self.job_id, metric, qty, db_path=self.db_path)

    def log(self, event: str, **extra: Any) -> None:
        log_event(event, tenant_id=self.tenant_id, job_id=self.job_id, stage=self.stage, **extra)


def _opt_int(*candidates: Any) -> Optional[int]:
    for c in candidates:
        if c is None or isinstance(c, bool):
            continue
        try:
            return int(c)
        except (TypeError, ValueError):
            continue
    return None


def _opt_pos_int(value: Any) -> Optional[int]:
    v = _opt_int(value)
    return v if v is not None and v > 0 else None


def _opt_pos_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def _opt_str(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _data_dict(data: Any) -> Any:
    if data is None:
        return None
    if hasattr(data, "model_dump"):
        return data.model_dump()
    return data


# ---------------------------------------------------------------------------
# stage 2 - formulate
# ---------------------------------------------------------------------------


def _disclose_text_scope(ctx: _Ctx, route: str) -> None:
    """On the structured routes the prose shapes nothing but the direction;
    say so, loudly (H-02)."""
    ctx.warnings.append(TEXT_SCOPE_WARNING)
    ctx.log("text_scope_disclosed", route=route)


def _route_formulation(ctx: _Ctx) -> FormulationOutcome:
    """SPEC section 3 stage 2 routing, in order (architect decision 2).

    Both ``data`` and ``problem_text`` are guaranteed present by the request
    schema; the checks here are defence in depth for internal callers.
    """
    settings = ctx.settings
    req = ctx.request
    problem_type = str(req.get("problem_type") or "auto")
    problem_text = req.get("problem_text")
    data = ctx.load_data()
    llm_opt = str(ctx.options.get("llm") or "auto")

    if not isinstance(data, dict) or not data:
        raise DatasetInvalidError(
            "data is required and must be a non-empty JSON object holding the complete "
            f"dataset to optimize. Expected top-level keys - {dataset_shape_help()}.",
            stage=STAGE_FORMULATING,
        )
    if not has_text(problem_text):
        raise ValidationApiError(
            "problem_text is required: state what to optimize and in which direction "
            f"({ACCEPTED_PHRASING}).",
            stage=STAGE_FORMULATING,
        )

    # (0) a table the customer confirmed through POST /v1/formulate: the model
    # was built from the upload at submit time (routes_jobs.submit_job); no LLM
    confirmed = req.get("confirmed_trace")
    if confirmed is not None:
        # only on the server's own marker: the submit route set it after
        # re-checking the trace against the table and building the model
        if ctx.intake.get("mode") != "trace":
            raise ValidationApiError(
                "a confirmed trace is solved only from the model the server built when it was "
                "confirmed; submit it again with a data_ref to the uploaded table",
                stage=STAGE_FORMULATING,
            )
        ctx.log("formulation_route", route="traced")
        return _formulate_confirmed(ctx, confirmed, data)

    # (0b) the customer's own template and data, checked against their words by
    # the language model and confirmed through POST /v1/formulate: the model
    # was built at submit time (routes_jobs.submit_job); no LLM
    confirmed_assist = req.get("confirmed_assist")
    if confirmed_assist is not None:
        # only on the server's own marker: the submit route set it after
        # re-checking the confirmation against the data and building the model
        if ctx.intake.get("mode") != "assist":
            raise ValidationApiError(
                "a confirmed check is solved only from the model the server built when it was "
                "confirmed; submit it again with the same problem_text and data",
                stage=STAGE_FORMULATING,
            )
        ctx.log("formulation_route", route="assist")
        return _formulate_assisted(ctx, confirmed_assist, data)

    # (a) fast path: named template + data -> zero LLM tokens
    if problem_type in TEMPLATE_IDS:
        _disclose_text_scope(ctx, "template")
        ctx.log("formulation_route", route="template")
        return formulate_from_template(problem_type, data)

    # (b) generic + data: the data IS a GenericFormulation payload
    if problem_type == "generic":
        payload = dict(data)
        payload.setdefault("kind", "generic")
        _disclose_text_scope(ctx, "generic")
        ctx.log("formulation_route", route="generic")
        formulation = parse_formulation(payload)
        ir = lower_formulation(formulation, source="template", prompt_version=None)
        return FormulationOutcome(
            formulation=formulation,
            ir=ir,
            source="template",
            prompt_version=None,
            assumptions=list(ir.assumptions),
        )

    # (c) problem_type 'auto' with a data object: the object's own keys select
    # the template, with or without an API key -- the formulation engine reads
    # uploaded tables (route 0), it never re-types a data object
    _disclose_text_scope(ctx, "offline")
    ctx.log(
        "formulation_route", route="offline", routed=route_problem_type(problem_text),
        llm_available=bool(settings.llm_available), llm_option=llm_opt,
    )
    return formulate_offline(problem_text, data)


def _formulate_confirmed(ctx: _Ctx, confirmed: Any, bundle: Any) -> FormulationOutcome:
    """Lower the bundle the submit route built for a confirmed trace.  The
    trace was re-checked against the text and the dataset at submit time;
    this is the same deterministic lowering, so the job solves the model the
    customer was shown."""
    trace = parse_trace(confirmed, ConfirmedTrace)
    formulation, ir = lower_bundle(bundle, trace, prompt_version=trace.prompt_version)
    ctx.skip_witness = bool(bundle.get("side_constraints"))
    return FormulationOutcome(
        formulation=formulation,
        ir=ir,
        source="llm",
        prompt_version=trace.prompt_version,
        assumptions=list(ir.assumptions),
        warnings=trace_scope_warnings(trace),
        trace=trace.model_dump(mode="json"),
        review=ctx.request.get("trace_review"),
    )


def _formulate_assisted(ctx: _Ctx, confirmed: Any, bundle: Any) -> FormulationOutcome:
    """Lower the bundle the submit route built for a confirmed check: the
    data's model plus the rules the check added, exactly as the customer was
    shown it.  The confirmation was re-checked against the text and the data
    at submit time."""
    check = parse_assist(confirmed, ConfirmedAssist)
    formulation, ir = lower_assist_bundle(bundle, prompt_version=check.prompt_version)
    added = bool(bundle.get("side_constraints"))
    ctx.skip_witness = added
    return FormulationOutcome(
        formulation=formulation,
        ir=ir,
        source="llm" if added else "template",
        prompt_version=check.prompt_version if added else None,
        assumptions=list(ir.assumptions),
        warnings=list(ctx.request.get("assist_warnings") or []),
        review=ctx.request.get("assist_review"),
        assist=check.model_dump(mode="json"),
    )


def _check_objective(ctx: _Ctx) -> None:
    """The direction stated in problem_text must be the direction the model
    optimizes (SPEC section 3 stage 2).

    The request schema has already established that the text states exactly
    one direction, so anything other than agreement here means the customer
    and the model disagree about the question - which is a 422, never a
    warning: returning "optimal" for the opposite objective is precisely the
    dishonesty this pipeline is built to rule out.
    """
    assert ctx.outcome is not None
    reading = read_sense(ctx.request.get("problem_text"))
    if reading.sense is None:  # unreachable via the API; internal callers may skip it
        return
    built = model_sense(ctx.outcome.ir)
    if reading.sense == built:
        ctx.log("objective_confirmed", sense=built)
        return
    stated_terms = reading.minimize_terms if reading.sense == "minimize" else reading.maximize_terms
    details = reading.as_details()
    details.update({"model_sense": built, "problem_type": ctx.outcome.kind})
    ctx.log("objective_mismatch", level="WARNING", stated=reading.sense, model=built)
    raise ObjectiveMismatchError(
        f"problem_text asks to {reading.sense} "
        f"({', '.join(stated_terms) or 'stated direction'}), but the model built from "
        f"your data is a {built} problem ({ctx.outcome.kind}). Nothing was solved: "
        "fix the sentence, or submit the dataset under a problem_type whose objective "
        f"you want to {reading.sense}.",
        stage=STAGE_FORMULATING,
        details=details,
    )


def _stage_formulate(ctx: _Ctx) -> None:
    outcome: Optional[FormulationOutcome] = None
    try:
        outcome = _route_formulation(ctx)
    except QoptError as exc:
        # tokens consumed before the failure are still billed (SPEC 8.4)
        usage = getattr(exc, "usage", None)
        if isinstance(usage, dict):
            _meter_llm(ctx, usage)
        raise
    ctx.outcome = outcome
    _meter_llm(ctx, outcome.usage)
    ctx.warnings.extend(outcome.warnings)

    kind = outcome.kind
    if kind in TEMPLATE_IDS:
        ctx.template = get_template(kind)
        ctx.data = getattr(outcome.formulation, "data", None)
    ir_dict = outcome.ir.model_dump(mode="json")
    jobs_repo.set_ir(ctx.job_id, ir_dict, db_path=ctx.db_path)
    jobs_repo.set_prompt_version(ctx.job_id, outcome.prompt_version, db_path=ctx.db_path)
    ctx.artifacts["ir"] = ir_dict
    ctx.log("formulated", source=outcome.source, kind=kind, n_vars=len(outcome.ir.variables))
    # last, so the IR is already persisted and a rejected job can still be
    # inspected to see which direction the model actually optimizes
    _check_objective(ctx)


def _meter_llm(ctx: _Ctx, usage: dict[str, Any]) -> None:
    inp = _opt_int(usage.get("llm_input_tokens")) or 0
    out = _opt_int(usage.get("llm_output_tokens")) or 0
    ctx.usage["llm_input_tokens"] += inp
    ctx.usage["llm_output_tokens"] += out
    if inp:
        ctx.meter(metering.LLM_INPUT_TOKENS, inp)
        metrics.inc("qopt_llm_tokens_total", inp, {"direction": "input"}, "LLM tokens by direction")
    if out:
        ctx.meter(metering.LLM_OUTPUT_TOKENS, out)
        metrics.inc("qopt_llm_tokens_total", out, {"direction": "output"}, "LLM tokens by direction")


# ---------------------------------------------------------------------------
# stage 3 - the exact classical reference, then compile
# ---------------------------------------------------------------------------


def _stage_reference(ctx: _Ctx) -> None:
    """Solve the formulated IR exactly (``run_reference``) at the start of the
    compiling stage, on at most min(reference_time_limit_s, 25 % of the job's
    time limit, 25 % of the time left), and keep it on the context.  Never
    fails the job: anything unexpected becomes a reference with status error."""
    assert ctx.outcome is not None
    budget = reference_budget(ctx.settings, time_limit_s=ctx.time_limit_s, remaining_s=ctx.remaining())
    try:
        ref = run_reference(
            ctx.outcome.ir, template=ctx.template, data=ctx.data, settings=ctx.settings, budget_s=budget
        )
    except _Cancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - run_reference never raises; belt and braces
        ref = ReferenceResult(
            method=None,
            status=STATUS_ERROR,
            reason=f"the exact reference failed ({type(exc).__name__})",
            snap_max_denom=int(ctx.settings.snap_max_denom),
        )
    ctx.reference = ref
    ctx.log("reference_done", method=ref.method, status=ref.status, ms=round(ref.time_s * 1000, 3))



def _witness(ctx: _Ctx) -> Optional[dict[str, int]]:
    """Template baseline as the compile witness (V6 feasible-witness check).

    The compiler treats an infeasible caller-supplied witness as a hard
    invariant failure by design, so a buggy template baseline would abort the
    whole job with ``COMPILE_ERROR`` - while ``run_baseline`` discards exactly
    the same bad baseline with a warning one stage later (SPEC section 3 stage
    5).  The witness therefore gets the same treatment: it is audited against
    every original constraint here and passed on only when it is feasible
    (honesty audit H3-2).
    """
    if ctx.template is None or ctx.data is None or ctx.skip_witness:
        return None
    assert ctx.outcome is not None
    name = str(getattr(ctx.template, "id", type(ctx.template).__name__))
    budget = min(1.0, 0.1 * ctx.time_limit_s)
    try:
        assignments, _method = ctx.template.baseline(ctx.data, budget, ctx.seed)
        candidate = {str(k): int(v) for k, v in dict(assignments).items()}
    except Exception as exc:  # noqa: BLE001 - a witness is optional
        ctx.warnings.append(f"template baseline unavailable as compile witness ({type(exc).__name__})")
        return None
    try:
        verdict = audit(ctx.outcome.ir, candidate, snap_max_denom=ctx.settings.snap_max_denom)
    except Exception as exc:  # noqa: BLE001 - never let the optional witness sink the job
        ctx.warnings.append(
            f"the {name} baseline could not be audited as a compile witness "
            f"({type(exc).__name__}); the model was compiled without one"
        )
        return None
    if not verdict["feasible"]:
        violations = list(verdict["violations"])
        labels = [str(v.get("label")) for v in violations[:5]]
        ctx.warnings.append(
            f"the {name} template baseline violates {len(violations)} of the original "
            f"constraint(s) ({', '.join(labels)}) and was rejected as a compile witness; "
            "the model was compiled without one"
        )
        ctx.log("witness_rejected", template=name, n_violations=len(violations))
        return None
    return candidate


def _compile(ctx: _Ctx, witness: Optional[dict[str, int]]) -> Any:
    return compile_ir(
        ctx.outcome.ir, settings=ctx.settings, max_vars=ctx.settings.max_vars, witness=witness
    )


def _stage_compile(ctx: _Ctx) -> None:
    assert ctx.outcome is not None
    witness = _witness(ctx)
    try:
        compiled = _compile(ctx, witness)
    except CompileError as exc:
        reason = str((exc.details or {}).get("reason") or "")
        if witness is None or reason != COMPILE_VERIFY_FAILED:
            raise
        # We audited this witness as feasible and verification still blamed it:
        # that is a template or compiler defect, not the customer's problem.
        # Recompile once without it rather than costing them their answer
        # (honesty audit H3-2); the invariant goes to the log.
        log_event(
            "compile_witness_retry", level="ERROR", tenant_id=ctx.tenant_id,
            job_id=ctx.job_id, stage=STAGE_COMPILING, reason=reason, detail=exc.detail,
        )
        ctx.warnings.append(
            "the compile verification rejected the template baseline witness; "
            "the model was recompiled without it"
        )
        compiled = _compile(ctx, None)
    ctx.compiled = compiled
    ctx.warnings.extend(compiled.warnings)
    summary = compiled.to_summary_dict()
    qubo = {k: v for k, v in summary.items() if k not in ("penalty_report", "verification")}
    ctx.artifacts.update(
        {
            "qubo": qubo,
            "penalty_report": summary["penalty_report"],
            "verification": summary["verification"],
            "variable_map": compiled.variable_map.to_dict(),
            "samples_top": [],
        }
    )
    jobs_repo.set_artifacts(ctx.job_id, ctx.artifacts, db_path=ctx.db_path)
    ctx.meter(metering.NUM_VARIABLES, compiled.n_binary_vars)
    ctx.log("compiled", n_binary_vars=compiled.n_binary_vars, n_penalties=len(compiled.penalty_report))


# ---------------------------------------------------------------------------
# stage 4 - solve
# ---------------------------------------------------------------------------


def _stage_solve(ctx: _Ctx) -> None:
    compiled = ctx.compiled
    n = int(compiled.n_binary_vars)
    backend = choose_solver(
        n, ctx.options.get("solver") or "auto", max_vars=ctx.settings.max_vars
    )
    ctx.backend = backend
    report = list(compiled.penalty_report or [])
    constrained = bool(report) and any(str(p.get("method")) != "vacuous" for p in report)
    params = SolveParams(
        seed=ctx.seed,
        num_reads=_opt_pos_int(ctx.options.get("num_reads")),
        shots=_opt_pos_int(ctx.options.get("shots")),
        qaoa_reps=_opt_pos_int(ctx.options.get("qaoa_reps")) or 2,
        time_limit_s=ctx.remaining(),
        constrained=constrained,
        job_id=ctx.job_id,
        sb_variant=_opt_str(ctx.options.get("sb_variant")),
        sb_num_steps=_opt_pos_int(ctx.options.get("sb_num_steps")),
        sb_dt=_opt_pos_float(ctx.options.get("sb_dt")),
        sqa_trotter=_opt_pos_int(ctx.options.get("sqa_trotter")),
        sqa_num_sweeps=_opt_pos_int(ctx.options.get("sqa_num_sweeps")),
        sqa_beta=_opt_pos_float(ctx.options.get("sqa_beta")),
        sqa_gamma0=_opt_pos_float(ctx.options.get("sqa_gamma0")),
        pt_replicas=_opt_pos_int(ctx.options.get("pt_replicas")),
        pt_temps=_opt_pos_int(ctx.options.get("pt_temps")),
        pt_sweeps=_opt_pos_int(ctx.options.get("pt_sweeps")),
        pt_swap_interval=_opt_pos_int(ctx.options.get("pt_swap_interval")),
        qaoa_dtype=_opt_str(ctx.options.get("qaoa_dtype")),
        cancel_check=ctx.cancel_check,
    )
    ctx.log(
        "solver_chosen", backend=backend.name, n_binary_vars=n, constrained=constrained,
        solver_class=getattr(backend, "solver_class", "classical"),
        device=getattr(backend, "device", "cpu"),
    )
    try:
        result = backend.solve(compiled.bqm, params)
    except GpuLeaseCancelled:
        # the customer cancelled while the job waited for the GPU: end it as
        # cancelled right here (the between-stage check would only run later)
        jobs_repo.transition(
            ctx.job_id, status="cancelled", stage=ctx.stage,
            stage_name=ctx.stage, stage_ms=ctx.elapsed_stage_ms(), db_path=ctx.db_path,
        )
        ctx.log("cancelled_in_gpu_queue", backend=backend.name)
        raise _Cancelled() from None
    ctx.solve_result = result
    ctx.warnings.extend(str(w) for w in (result.warnings or []))
    wait_ms = result.gpu_queue_wait_ms
    if wait_ms:
        # The solver's clock started when it acquired the GPU lease (SPEC 7.2);
        # the wait in the GPU queue is not charged to the job's time budget, so
        # the stages after it keep the share they would have had.
        ctx.deadline += float(wait_ms) / 1000.0
        ctx.log("gpu_queue_wait", wait_ms=int(wait_ms), backend=backend.name)

    used = dict(result.params_used or {})
    ctx.meter(metering.SOLVER_WALL_MS, result.wall_ms)
    ctx.meter(metering.NUM_READS, _opt_pos_int(used.get("num_reads")))
    ctx.meter(metering.SHOTS, _opt_pos_int(used.get("shots")))
    metrics.inc("qopt_solver_ms_total", float(result.wall_ms), {"backend": backend.name}, "Solver wall ms by backend")

    ctx.artifacts["samples_top"] = [
        {"bits": {str(k): int(v) for k, v in bits.items()}, "energy": float(energy), "occurrences": int(occ)}
        for bits, energy, occ in list(result.samples)[:SAMPLES_TOP_K]
    ]
    jobs_repo.set_artifacts(ctx.job_id, ctx.artifacts, db_path=ctx.db_path)
    ctx.log(
        "solved", backend=backend.name, wall_ms=result.wall_ms, best_energy=result.best_energy,
        device=result.device, gpu_queue_wait_ms=result.gpu_queue_wait_ms,
    )


# ---------------------------------------------------------------------------
# stage 5 - postprocess
# ---------------------------------------------------------------------------


def _stage_postprocess(ctx: _Ctx) -> None:
    assert ctx.outcome is not None
    post = postprocess(
        ctx.outcome.ir,
        ctx.compiled,
        ctx.solve_result,
        template=ctx.template,
        data=ctx.data,
        budget_s=max(ctx.remaining(), 0.0),
        seed=ctx.seed,
        settings=ctx.settings,
        reference=ctx.reference,
    )
    ctx.post = post
    ctx.warnings.extend(post.warnings)
    ctx.meter(metering.BASELINE_WALL_MS, (post.timings or {}).get("baseline_wall_ms"))
    ctx.log(
        "postprocessed",
        feasible=post.solution.get("feasible"),
        source=post.solution.get("source"),
        certificate=post.quality.get("certificate"),
    )


# ---------------------------------------------------------------------------
# stage 6 - explain
# ---------------------------------------------------------------------------


def _stage_explain(ctx: _Ctx) -> None:
    post = ctx.post
    explain_opt = ctx.options.get("explain")
    want = True if explain_opt is None else bool(explain_opt)
    use_llm = bool(
        want
        and ctx.settings.llm_available
        and str(ctx.options.get("llm") or "auto") != "offline"
    )
    trace = getattr(ctx.outcome, "trace", None) or {}
    bonus = any(
        isinstance(sc, dict) and sc.get("pattern") == "pair_bonus"
        for sc in trace.get("side_constraints") or []
    )
    outcome = explain(
        problem_text=ctx.request.get("problem_text"),
        solution=post.solution,
        objective_value=post.objective_value,
        kpis=post.kpis,
        quality=post.quality,
        violations=post.solution.get("violations") or [],
        template=ctx.template,
        feasible=bool(post.solution.get("feasible", True)),
        use_llm=use_llm,
        settings=ctx.settings,
        objective_includes_bonus=bonus,
        solver={
            "backend": ctx.solve_result.backend,
            "device": str(getattr(ctx.solve_result, "device", "cpu") or "cpu"),
        },
    )
    ctx.explanation = outcome
    ctx.warnings.extend(outcome.warnings)
    _meter_llm(ctx, outcome.usage)
    ctx.log("explained", generated_by=outcome.generated_by, use_llm=use_llm)


# ---------------------------------------------------------------------------
# stage 7 - complete
# ---------------------------------------------------------------------------


def _assemble_result(ctx: _Ctx) -> dict[str, Any]:
    assert ctx.outcome is not None
    post = ctx.post
    result = ctx.solve_result
    expl = ctx.explanation
    solver_wall_ms = int(result.wall_ms)
    warnings = _dedupe(ctx.warnings)
    formulation: dict[str, Any] = {
        "ir": ctx.artifacts.get("ir") or ctx.outcome.ir.model_dump(mode="json"),
        "assumptions": list(ctx.outcome.ir.assumptions),
        "source": ctx.outcome.source,
        "prompt_version": ctx.outcome.prompt_version,
    }
    trace = getattr(ctx.outcome, "trace", None)
    if trace is not None:
        # what the customer confirmed, and the review they confirmed it against
        formulation["trace"] = trace
        formulation["review"] = getattr(ctx.outcome, "review", None)
    assist = getattr(ctx.outcome, "assist", None)
    if assist is not None:
        # the check the customer confirmed, and its review (with the
        # acknowledgement of any mismatch)
        formulation["assist"] = assist
        formulation["review"] = getattr(ctx.outcome, "review", None)
    return {
        "job_id": ctx.job_id,
        "status": "succeeded",
        "solution": post.solution,
        "objective_value": post.objective_value,
        "kpis": post.kpis,
        "quality": post.quality,
        "explanation": {
            "text": expl.text,
            "generated_by": expl.generated_by,
            "caveat": expl.caveat,
        },
        "formulation": formulation,
        "solver": {
            "backend": result.backend,
            "solver_class": str(getattr(ctx.backend, "solver_class", "classical")),
            "device": str(getattr(result, "device", "cpu") or "cpu"),
            "gpu_name": getattr(result, "gpu_name", None),
            "gpu_queue_wait_ms": getattr(result, "gpu_queue_wait_ms", None),
            "exclusive_gpu": bool(getattr(result, "device", "cpu") == "cuda"),
            "n_binary_vars": int(ctx.compiled.n_binary_vars),
            "params": _jsonable(result.params_used or {}),
            "best_energy": float(result.best_energy),
            "wall_ms": solver_wall_ms,
            "mode": SOLVER_MODE,  # honesty invariant: "simulated" on every backend, GPU included
        },
        "usage": {
            "llm_input_tokens": int(ctx.usage["llm_input_tokens"]),
            "llm_output_tokens": int(ctx.usage["llm_output_tokens"]),
            "solver_wall_ms": solver_wall_ms,
        },
        "warnings": warnings,
    }


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        s = str(item)
        if s not in out:
            out.append(s)
    return out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):  # numpy scalars
        try:
            return value.item()
        except Exception:  # noqa: BLE001
            pass
    return str(value)


# ---------------------------------------------------------------------------
# the runner
# ---------------------------------------------------------------------------


def _resolve_deadline(ctx: _Ctx) -> None:
    requested = ctx.options.get("time_limit_s")
    limit = float(ctx.settings.default_time_limit_s)
    if requested is not None:
        try:
            limit = float(requested)
        except (TypeError, ValueError):
            limit = float(ctx.settings.default_time_limit_s)
    cap = float(ctx.settings.max_time_limit_s)
    if limit > cap:
        ctx.warnings.append(
            f"time_limit_s {limit:g} exceeds this deployment's cap of {cap:g} s; "
            f"clamped to {cap:g}"
        )
        limit = cap
    if limit <= 0:
        limit = float(ctx.settings.default_time_limit_s)
    ctx.time_limit_s = limit
    ctx.deadline = ctx.started + limit


def _advance(ctx: _Ctx, next_stage: str, cancel_check: Callable[[], bool]) -> None:
    """Close the current stage (stamp its ms), check for cancellation, open the next."""
    ms = ctx.elapsed_stage_ms()
    if cancel_check():
        jobs_repo.transition(
            ctx.job_id, status="cancelled", stage=ctx.stage,
            stage_name=ctx.stage, stage_ms=ms, db_path=ctx.db_path,
        )
        raise _Cancelled()
    jobs_repo.transition(
        ctx.job_id, status=next_stage, stage=next_stage,
        stage_name=ctx.stage, stage_ms=ms, db_path=ctx.db_path,
    )
    ctx.log("stage_done", ms=round(ms, 3))
    ctx.stage = next_stage
    ctx.stage_started = time.perf_counter()


def run_job(
    job: dict[str, Any],
    *,
    settings: Settings,
    db_path: Optional[str] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> None:
    """Run stages 2-7 for one claimed job.  Never raises."""
    cancel = cancel_check or (lambda: False)
    ctx = _Ctx(job, settings, db_path)
    ctx.cancel_check = cancel
    ctx.log("job_started", attempts=job.get("attempts"))
    try:
        _resolve_deadline(ctx)

        _stage_formulate(ctx)
        _advance(ctx, STAGE_COMPILING, cancel)
        _stage_reference(ctx)
        _stage_compile(ctx)
        _advance(ctx, STAGE_SOLVING, cancel)
        _stage_solve(ctx)
        _advance(ctx, STAGE_POSTPROCESSING, cancel)
        _stage_postprocess(ctx)
        _advance(ctx, STAGE_EXPLAINING, cancel)
        _stage_explain(ctx)

        result = _assemble_result(ctx)
        jobs_repo.set_result(ctx.job_id, result, db_path=ctx.db_path)
        # Everything a client can observe about a finished job is written
        # BEFORE the transition that makes it observably finished -- the
        # result, and the terminal usage counter.  The counter used to be
        # written after, leaving a window in which GET /v1/jobs/{id} already
        # said "succeeded" while GET /v1/usage had not counted the job yet:
        # measured at 3 in 40 completions on this box.
        ctx.meter(metering.JOB_SUCCEEDED, 1)
        jobs_repo.transition(
            ctx.job_id, status="succeeded", stage="complete",
            stage_name=STAGE_EXPLAINING, stage_ms=ctx.elapsed_stage_ms(), db_path=ctx.db_path,
        )
        metrics.inc("qopt_jobs_total", 1, {"status": "succeeded"}, "Jobs by terminal status")
        ctx.log("job_succeeded", ms=round((time.perf_counter() - ctx.started) * 1000, 3))
    except _Cancelled:
        metrics.inc("qopt_jobs_total", 1, {"status": "cancelled"}, "Jobs by terminal status")
        ctx.log("job_cancelled")
    except QoptError as exc:
        _fail(ctx, exc.error_code, exc.detail, exc.stage or ctx.stage, exc)
    except Exception as exc:  # noqa: BLE001 - crash containment
        _fail(ctx, "INTERNAL", "An internal error occurred while processing the job.", ctx.stage, exc)


def _fail(ctx: _Ctx, error_code: str, detail: str, stage: str, exc: BaseException) -> None:
    error = {"error_code": error_code, "detail": detail, "stage": stage}
    try:
        jobs_repo.set_error(ctx.job_id, error, db_path=ctx.db_path)
        # same ordering rule as the success path: the usage counter lands
        # before the status a client polls for
        ctx.meter(metering.JOB_FAILED, 1)
        jobs_repo.transition(
            ctx.job_id, status="failed", stage=ctx.stage,
            stage_name=ctx.stage, stage_ms=ctx.elapsed_stage_ms(), db_path=ctx.db_path,
        )
    except Exception as inner:  # noqa: BLE001 - the DB itself failed; log and move on
        log_event(
            "job_fail_persist_error", level="ERROR", tenant_id=ctx.tenant_id, job_id=ctx.job_id,
            stage=ctx.stage, error=f"{type(inner).__name__}: {inner}",
        )
    metrics.inc("qopt_jobs_total", 1, {"status": "failed"}, "Jobs by terminal status")
    level = "WARNING" if error_code != "INTERNAL" else "ERROR"
    extra: dict[str, Any] = {"error_code": error_code, "detail": detail}
    if error_code == "INTERNAL":
        # the stack trace lives in the server log only, never in a response
        extra["exception"] = f"{type(exc).__name__}: {exc}"
        extra["traceback"] = traceback.format_exc()
    log_event("job_failed", level=level, tenant_id=ctx.tenant_id, job_id=ctx.job_id, stage=stage, **extra)


__all__ = [
    "TEXT_SCOPE_WARNING",
    "PIPELINE_STAGES",
    "STATUS_STAGES",
    "SOLVER_MODE",
    "run_job",
]
