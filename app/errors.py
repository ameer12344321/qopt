"""QoptError hierarchy with stable error codes + RFC7807 problem+json rendering.

Every error carries:
  * ``error_code`` - a stable string from the SPEC section 5 table
  * ``http_status`` - the HTTP status it maps to
  * ``stage``      - pipeline stage where it arose (may be None)
  * ``errors``     - optional machine-readable validator list [{code, path, message}]
  * ``details``    - optional free-form extension dict

``problem_dict()`` renders the RFC7807 ``application/problem+json`` body.
"""

from __future__ import annotations

from typing import Any, Optional

ERROR_TYPE_BASE = "https://qopt.dev/errors/"

PROBLEM_JSON_MEDIA_TYPE = "application/problem+json"


class QoptError(Exception):
    """Base for all typed QOPT errors."""

    error_code: str = "INTERNAL"
    http_status: int = 500
    title: str = "Internal error"

    def __init__(
        self,
        detail: Optional[str] = None,
        *,
        stage: Optional[str] = None,
        errors: Optional[list[dict[str, Any]]] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self.detail = detail or self.title
        self.stage = stage
        self.errors = errors
        self.details = details
        super().__init__(self.detail)

    #: RFC7807 members that an extension in ``details`` may never overwrite.
    RESERVED_MEMBERS: tuple = (
        "type", "title", "status", "detail", "error_code", "stage", "request_id",
    )

    def problem_dict(self, request_id: Optional[str] = None) -> dict[str, Any]:
        """Render this error as an RFC7807 problem+json body (SPEC section 5).

        ``details`` is merged FIRST and the reserved members are written over
        it, so a caller-supplied extension can never clobber one - notably
        ``status``, which RFC7807 section 3.1 defines as the integer HTTP
        status code (api e2e finding A-1).
        """
        body: dict[str, Any] = dict(self.details or {})
        body.update(
            {
                "type": ERROR_TYPE_BASE + self.error_code,
                "title": self.title,
                "status": self.http_status,
                "detail": self.detail,
                "error_code": self.error_code,
                "stage": self.stage,
                "request_id": request_id,
            }
        )
        if self.errors is not None:
            body["errors"] = self.errors
        return body


# --- 401 / 403 -------------------------------------------------------------


class UnauthorizedError(QoptError):
    error_code = "UNAUTHORIZED"
    http_status = 401
    title = "Missing or invalid API key"


class ForbiddenTierError(QoptError):
    """403 for a capability this deployment will not serve to anyone.

    The wire code is kept as ``FORBIDDEN_TIER`` for backwards compatibility
    with clients written against the frozen error table; it no longer has
    anything to do with plans or tiers, of which there are none.  It is raised
    for exactly two reasons: the tenant row is ``disabled``, or the requested
    capability is not installed on this deployment (the hardware slot).
    """

    error_code = "FORBIDDEN_TIER"
    http_status = 403
    title = "Not available on this deployment"


# --- 404 / 409 -------------------------------------------------------------


class JobNotFoundError(QoptError):
    error_code = "JOB_NOT_FOUND"
    http_status = 404
    title = "Job not found"


class ResultNotReadyError(QoptError):
    error_code = "RESULT_NOT_READY"
    http_status = 409
    title = "Result not ready"


class JobNotCancellableError(QoptError):
    error_code = "JOB_NOT_CANCELLABLE"
    http_status = 409
    title = "Job can no longer be cancelled"


class DatasetNotFoundError(QoptError):
    """No dataset with that id for this tenant.

    Another tenant's dataset raises this too, and says nothing more: the 404
    is what keeps dataset ids from being a membership oracle.
    """

    error_code = "DATASET_NOT_FOUND"
    http_status = 404
    title = "Dataset not found"


class FormulationNotFoundError(QoptError):
    """No background dry run (``POST /v1/formulations``) with that id for this
    tenant: unknown, another tenant's, expired, or lost when the server
    restarted (they are held in memory).  Run it again."""

    error_code = "FORMULATION_NOT_FOUND"
    http_status = 404
    title = "Formulation check not found"


class DatasetNotReadyError(QoptError):
    """The upload has not been completed (or it failed), so the dataset cannot
    be read yet."""

    error_code = "DATASET_NOT_READY"
    http_status = 409
    title = "Dataset upload is not complete"


class UploadOffsetMismatchError(QoptError):
    """A chunk arrived past the end of the blob: an earlier chunk was lost.

    ``details.expected_offset`` is where the client must resume from, so a
    dropped connection costs one round trip, never the whole upload.
    """

    error_code = "UPLOAD_OFFSET_MISMATCH"
    http_status = 409
    title = "Upload chunk arrived out of order"


class UploadTooLargeError(QoptError):
    """The blob would pass ``QOPT_MAX_UPLOAD_BYTES`` (which is unset, meaning
    unlimited, by default)."""

    error_code = "UPLOAD_TOO_LARGE"
    http_status = 413
    title = "Upload exceeds the configured size limit"


# --- 422 -------------------------------------------------------------------


class ValidationApiError(QoptError):
    error_code = "VALIDATION_ERROR"
    http_status = 422
    title = "Request validation failed"


class FormulationInvalidError(QoptError):
    error_code = "FORMULATION_INVALID"
    http_status = 422
    title = "The formulation failed validation"


class NoLlmAvailableError(QoptError):
    error_code = "NO_LLM_AVAILABLE"
    http_status = 422
    title = "No LLM available for free-text formulation"


class DatasetInvalidError(QoptError):
    """``data`` is missing, is not a JSON object, or does not match the data
    schema of the problem type it was submitted under (SPEC section 5).

    Distinct from ``VALIDATION_ERROR`` so a customer (and the dashboard) can
    tell "your dataset is the wrong shape" apart from "your request body is
    malformed", and can be pointed at the exact schema to fix it against.
    """

    error_code = "DATASET_INVALID"
    http_status = 422
    title = "Dataset does not match the required format"


class ObjectiveMismatchError(QoptError):
    """``problem_text`` asks for one direction and the model built from
    ``data`` optimizes the other (SPEC section 3 stage 2).

    Never downgraded to a warning: answering the opposite question and
    labelling the result "optimal" is the exact dishonesty this service is
    built to rule out.
    """

    error_code = "OBJECTIVE_MISMATCH"
    http_status = 422
    title = "Stated objective does not match the model"


class ConfirmationRequiredError(QoptError):
    """``problem_type: "auto"`` with an uploaded table and no confirmed trace.

    A table only becomes a model through the formulation engine
    (FORMULATOR_V4), and the customer has to confirm the engine's restatement
    before anything is solved: ``POST /v1/formulate`` returns it, and the same
    trace is sent back to ``POST /v1/jobs`` as ``confirmed_trace``.  Solving
    first and confirming never is exactly what this refuses.
    """

    error_code = "CONFIRMATION_REQUIRED"
    http_status = 422
    title = "The formulation must be confirmed before it is solved"


class FormulationNeedsAnswerError(QoptError):
    """The confirmed trace still carries a blocking open question: an answer
    that would change which solutions are allowed, or which one is best, is
    missing.  ``details.blocking_questions`` lists them."""

    error_code = "FORMULATION_NEEDS_ANSWER"
    http_status = 422
    title = "The formulation is waiting for an answer"


class MismatchNotAcknowledgedError(QoptError):
    """A confirmed assisted check (``confirmed_assist``) found things where the
    customer's text and data do not match, and the request did not say the
    customer saw them (``acknowledge_mismatches``).  Solving it anyway would
    silently settle the disagreement in the data's favour; the customer
    decides that, not the server.  ``details.mismatches`` lists them."""

    error_code = "MISMATCH_NOT_ACKNOWLEDGED"
    http_status = 422
    title = "The text and the data do not match"


class ProblemTooLargeForTierError(QoptError):
    """422 when a model is bigger than a real capacity limit.

    The wire code is kept as ``PROBLEM_TOO_LARGE_FOR_TIER`` for backwards
    compatibility.  The limit is never a plan: it is ``QOPT_MAX_VARS``
    (``cap_kind: "deployment"``), a backend's own cap such as exact's 18 or
    qaoa's 24/30 (``cap_kind: "backend"``), or the GPU free-memory guard
    (``cap_kind: "gpu_memory"``).
    """

    error_code = "PROBLEM_TOO_LARGE_FOR_TIER"
    http_status = 422
    title = "Problem exceeds the size limit"


# --- 429 -------------------------------------------------------------------


class RateLimitedError(QoptError):
    error_code = "RATE_LIMITED"
    http_status = 429
    title = "Too many requests"

    def __init__(self, detail: Optional[str] = None, *, retry_after_s: int = 1, **kw: Any) -> None:
        super().__init__(detail, **kw)
        self.retry_after_s = retry_after_s


class QuotaExceededError(QoptError):
    error_code = "QUOTA_EXCEEDED"
    http_status = 429
    title = "Daily job quota exceeded"


# --- 5xx / pipeline stage failures ----------------------------------------


class FormulationLlmError(QoptError):
    error_code = "FORMULATION_LLM_ERROR"
    http_status = 503
    title = "LLM formulation temporarily unavailable"


class CompileError(QoptError):
    error_code = "COMPILE_ERROR"
    http_status = 500
    title = "Model could not be compiled to a QUBO"


class SolverError(QoptError):
    error_code = "SOLVER_ERROR"
    http_status = 500
    title = "Solver failed"


class SolverTimeoutError(QoptError):
    error_code = "SOLVER_TIMEOUT"
    http_status = 500
    title = "Solver exceeded the time budget"


class InternalError(QoptError):
    error_code = "INTERNAL"
    http_status = 500
    title = "Internal error"


#: error_code -> exception class (useful for reconstructing typed errors
#: from persisted job error_json).
ERROR_CLASSES: dict[str, type[QoptError]] = {
    cls.error_code: cls
    for cls in (
        UnauthorizedError,
        ForbiddenTierError,
        JobNotFoundError,
        ResultNotReadyError,
        JobNotCancellableError,
        DatasetNotFoundError,
        FormulationNotFoundError,
        DatasetNotReadyError,
        UploadOffsetMismatchError,
        UploadTooLargeError,
        ValidationApiError,
        FormulationInvalidError,
        NoLlmAvailableError,
        DatasetInvalidError,
        ObjectiveMismatchError,
        ConfirmationRequiredError,
        FormulationNeedsAnswerError,
        MismatchNotAcknowledgedError,
        ProblemTooLargeForTierError,
        RateLimitedError,
        QuotaExceededError,
        FormulationLlmError,
        CompileError,
        SolverError,
        SolverTimeoutError,
        InternalError,
    )
}


def problem_from_exception(
    exc: Exception, request_id: Optional[str] = None
) -> tuple[int, dict[str, Any]]:
    """Map any exception to (http_status, RFC7807 body). Non-Qopt errors
    become an opaque INTERNAL (no stack traces ever reach the client)."""
    if isinstance(exc, QoptError):
        return exc.http_status, exc.problem_dict(request_id)
    internal = InternalError("An internal error occurred.")
    return internal.http_status, internal.problem_dict(request_id)
