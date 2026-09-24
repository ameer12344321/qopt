"""The assisted route: the template and data the customer chose, read against
their own words by the language model (ASSIST_V1), then solved only as
confirmed.

Two steps, and the second never calls the model:

* ``assist_dry_run`` (``POST /v1/formulate`` with ``options.assist``) runs
  the check (``app/llm/assist_engine.py``) against the data, lowers the
  rules it added into the chosen model, and returns the check -- stamped with
  the prompt version, the template and hashes of the text and the data --
  with the review the customer reads.
* ``confirm_assist`` (``POST /v1/jobs`` with ``confirmed_assist``) takes that
  check back, refuses it if the prompt version, the template, the text or the
  data changed, re-runs every check against exactly the data that will be
  solved, refuses a check with mismatches the customer did not acknowledge
  (``acknowledge_mismatches``), and lowers it again -- deterministically, so
  the job solves exactly the model the customer was shown.  It works with no
  API key: confirming is not checking.

Nothing here decides between the text and the data.  Every disagreement is
shown; solving anyway solves the data's model plus the rules added.
"""

from __future__ import annotations

import functools
import os
import secrets
from dataclasses import dataclass, field
from typing import Any, Optional

from app.config import Settings
from app.errors import (
    FormulationInvalidError,
    InternalError,
    MismatchNotAcknowledgedError,
    NoLlmAvailableError,
    ObjectiveMismatchError,
    QoptError,
    ValidationApiError,
)
from app.ir.sense import model_sense, read_sense
from app.llm.assist import (
    MISMATCH,
    ConfirmedAssist,
    assist_status,
    mismatch_topics,
    mismatches,
    parse_assist,
    signature_valid,
    stamp,
    unstamped,
)
from app.llm.assist_brief import AssistContext, build_assist_context
from app.llm.assist_checks import check_assist
from app.llm.assist_engine import formulate_assist
from app.llm.assist_lowering import (
    assist_scope_warnings,
    build_assist_bundle,
    build_assist_review,
    lower_assist_bundle,
    resolve_assist,
)
from app.llm.assist_prompts import ASSIST_PROMPT_VERSION, assist_reserved_tag_in
from app.llm.formulator import FormulationOutcome, formulate_from_template, parse_formulation
from app.templates.registry import TEMPLATE_IDS

ASSIST_KIND_IDS: tuple[str, ...] = tuple(TEMPLATE_IDS) + ("generic",)
#: where the signing key is kept when no assist_secret is configured
ASSIST_KEY_FILE = "assist_signing.key"


@dataclass
class AssistDryRun:
    """What ``POST /v1/formulate`` reports for an assisted check."""

    status: str
    confirmed: ConfirmedAssist
    review: dict[str, Any]
    usage: dict[str, int]
    outcome: FormulationOutcome
    warnings: list[str] = field(default_factory=list)


@dataclass
class AssistConfirmed:
    """What ``POST /v1/jobs`` materialises for a confirmed check."""

    bundle: dict[str, Any]
    review: dict[str, Any]
    outcome: FormulationOutcome
    n_mismatches: int


def assist_signing_key(settings: Settings) -> bytes:
    """The key checks are signed and verified with: ``assist_secret`` when it
    is set, otherwise a random key kept in ``data_dir`` (made on first use)."""
    secret = getattr(settings, "assist_secret", None)
    if secret:
        return str(secret).encode("utf-8")
    return _key_file(os.path.abspath(os.path.join(settings.data_dir, ASSIST_KEY_FILE)))


@functools.lru_cache(maxsize=16)
def _key_file(path: str) -> bytes:
    """Read the key at ``path``, or make it: written to a private temporary
    file (mode 0600) and linked into place, so two processes starting at once
    never end up with different keys (the second one reads the first's)."""
    try:
        with open(path, "rb") as fh:
            key = fh.read().strip()
        if len(key) >= 32:
            return key
    except FileNotFoundError:
        pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    key = secrets.token_hex(32).encode("ascii")
    tmp = f"{path}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, key)
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.link(tmp, path)  # atomic, and never replaces a key another process made first
    except FileExistsError:
        with open(path, "rb") as fh:
            key = fh.read().strip()
    finally:
        os.unlink(tmp)
    if len(key) < 32:
        # a file this code never wrote (every key it makes is 64 bytes): an
        # empty key would sign nothing, so refuse rather than use it
        raise InternalError(
            f"The server cannot sign checks: its key file {ASSIST_KEY_FILE} in the data directory is "
            "empty or shorter than 32 bytes. Delete it (a new key is made) or set QOPT_ASSIST_SECRET.",
            stage="formulating",
        )
    return key


def require_llm(settings: Settings, llm_option: str) -> None:
    """The check needs the language model: refused before any work without it."""
    if settings.llm_available and llm_option != "offline":
        return
    raise NoLlmAvailableError(
        "options.assist asks the language model to check the text against the data, and no "
        "language model is available here"
        + (" (options.llm is 'offline')" if llm_option == "offline" else " (no ANTHROPIC_API_KEY is configured)")
        + ". Send the request without options.assist to build the model from the data alone.",
        stage="formulating",
    )


def refuse_reserved_tags(problem_text: str) -> None:
    tag = assist_reserved_tag_in(problem_text)
    if tag:
        raise ValidationApiError(
            f"problem_text may not contain {tag!r}: it is one of the tags the language model's "
            "input is framed with",
            details={"field": "problem_text"},
        )


def base_model(problem_type: str, data: Any) -> tuple[Any, dict[str, Any]]:
    """``(typed formulation, canonical data)`` for the model the customer
    chose: the validated template data (or custom model) as JSON, which is
    what the brief is rendered from and the hash is taken over."""
    if problem_type in TEMPLATE_IDS:
        outcome = formulate_from_template(problem_type, data)
        formulation = outcome.formulation
        return formulation, formulation.data.model_dump(mode="json")
    if problem_type == "generic":
        body = dict(data)
        body.setdefault("kind", "generic")
        formulation = parse_formulation(body)
        return formulation, formulation.model_dump(mode="json")
    raise ValidationApiError(  # pragma: no cover - the request schema refuses it first
        "options.assist reads the text against the template you chose: name it (problem_type)",
        details={"field": "problem_type"},
    )


def _check_direction(text: str, kind: str, ir: Any) -> None:
    stated = read_sense(text).sense
    built = model_sense(ir)
    if stated is not None and stated != built:
        raise ObjectiveMismatchError(
            f"problem_text asks to {stated}, but the model built from your data is a {built} "
            f"problem ({kind}). Nothing was formulated.",
            stage="formulating",
            details={"stated_sense": stated, "model_sense": built, "problem_type": kind},
        )


def _outcome(formulation: Any, ir: Any, *, added: bool, usage: dict[str, int],
             warnings: list[str], confirmed: ConfirmedAssist, review: dict[str, Any]) -> FormulationOutcome:
    return FormulationOutcome(
        formulation=formulation,
        ir=ir,
        source="llm" if added else "template",
        prompt_version=ASSIST_PROMPT_VERSION if added else None,
        assumptions=list(ir.assumptions),
        usage=dict(usage),
        warnings=list(warnings),
        trace=None,
        review=review,
    )


def assist_dry_run(
    problem_text: str,
    problem_type: str,
    data: Any,
    settings: Settings,
    *,
    data_source: Optional[dict[str, Any]] = None,
    client: Any = None,
    tenant_id: Optional[str] = None,
) -> AssistDryRun:
    """``POST /v1/formulate`` with ``options.assist``.  ``data`` is the data
    object (inline, or built from the customer's own mapping).  Every
    ``QoptError`` raised after the model call carries ``.usage``."""
    formulation, canonical = base_model(problem_type, data)
    ctx = build_assist_context(problem_type, canonical, problem_text)
    llm = formulate_assist(ctx, settings=settings, client=client, tenant_id=tenant_id)
    try:
        check = llm.check
        confirmed = stamp(check, prompt_version=ASSIST_PROMPT_VERSION, kind=problem_type,
                          data_sha256=ctx.data_sha256, text_sha256=ctx.text_sha256,
                          key=assist_signing_key(settings))
        entries, notes, issues = resolve_assist(ctx, check)
        if issues:  # pragma: no cover - the checks ran the same resolver
            raise FormulationInvalidError("the added rules do not resolve against the data",
                                          stage="formulating", errors=issues)
        bundle = build_assist_bundle(ctx, entries)
        lowered, ir = lower_assist_bundle(bundle, prompt_version=ASSIST_PROMPT_VERSION)
        _check_direction(ctx.text, problem_type, ir)
        status = assist_status(check, facts=ctx.facts)
        review = build_assist_review(ctx, check, prompt_version=ASSIST_PROMPT_VERSION, status=status,
                                     entries=entries, notes=notes, data_source=data_source)
        warnings = list(llm.warnings) + assist_scope_warnings(check, ctx)
        outcome = _outcome(lowered, ir, added=bool(entries), usage=llm.usage, warnings=warnings,
                           confirmed=confirmed, review=review)
        return AssistDryRun(status=status, confirmed=confirmed, review=review, usage=dict(llm.usage),
                            outcome=outcome, warnings=warnings)
    except QoptError as exc:
        exc.usage = dict(llm.usage)  # type: ignore[attr-defined]
        raise


def _invalid(message: str, code: str, path: str, detail: str) -> FormulationInvalidError:
    return FormulationInvalidError(
        detail, stage="formulating",
        errors=[{"code": code, "path": f"confirmed_assist.{path}", "message": message}],
    )


def confirm_assist(
    problem_text: str,
    problem_type: str,
    data: Any,
    confirmed: ConfirmedAssist,
    settings: Settings,
    *,
    acknowledge_mismatches: bool = False,
    data_source: Optional[dict[str, Any]] = None,
) -> AssistConfirmed:
    """``POST /v1/jobs`` with a confirmed check: refuse anything that changed,
    re-check against exactly the data that will be solved, then lower.  No
    model call, so no API key is needed."""
    if confirmed.prompt_version != ASSIST_PROMPT_VERSION:
        raise _invalid(
            f"expected {ASSIST_PROMPT_VERSION}, got {confirmed.prompt_version}", "ASSIST_VERSION",
            "prompt_version",
            f"This check was produced by {confirmed.prompt_version}, and the server now runs "
            f"{ASSIST_PROMPT_VERSION}, whose checks and lowering may differ. Run the check again.",
        )
    if confirmed.kind != problem_type:
        raise _invalid(
            f"the check was made for {confirmed.kind}, the job names {problem_type}", "ASSIST_KIND", "kind",
            "This check was made for another template than the one this job names. Run the check "
            "again for this template.",
        )
    formulation, canonical = base_model(problem_type, data)
    ctx: AssistContext = build_assist_context(problem_type, canonical, problem_text)
    if ctx.data_sha256 != confirmed.data_sha256:
        raise _invalid(
            "the data's hash differs from the one the check was made against", "ASSIST_DATA_CHANGED",
            "data_sha256",
            "The data changed after the check was made, so the check no longer describes it. Run the "
            "check again on this data.",
        )
    if ctx.text_sha256 != confirmed.text_sha256:
        raise _invalid(
            "problem_text's hash differs from the one the check was made against", "ASSIST_TEXT_CHANGED",
            "text_sha256",
            "problem_text changed after the check was made. Run the check again on this text.",
        )
    check = parse_assist(unstamped(confirmed))
    issues = check_assist(check, ctx)
    if issues:
        raise FormulationInvalidError(
            f"The confirmed check does not match the text or the data it is sent with ({len(issues)} "
            "issue(s)). Send it exactly as POST /v1/formulate returned it, with the same problem_text "
            "and data, or run the check again.",
            stage="formulating",
            errors=[{**issue, "path": f"confirmed_assist.{issue['path']}"} for issue in issues],
        )
    # after the checks, so an edit that breaks the check is named by what it
    # breaks; a self-consistent edit (AF-5) is refused here
    if not signature_valid(confirmed, assist_signing_key(settings)):
        raise _invalid(
            "the signature does not match this check", "ASSIST_SIGNATURE", "server_mac",
            "This check was changed after the server issued it, or another server issued it. Send it "
            "exactly as POST /v1/formulate returned it, or run the check again.",
        )
    found = mismatches(check, facts=ctx.facts)
    topics = mismatch_topics(check, facts=ctx.facts)
    if found and not acknowledge_mismatches:
        raise MismatchNotAcknowledgedError(
            f"The check found {topics} thing(s) where the text and the data do not match, and they "
            "were not acknowledged. Show them to the customer; to solve anyway, send "
            "acknowledge_mismatches: true (the model then uses the data, plus the rules added).",
            stage="formulating",
            details={"mismatches": found},
        )
    entries, notes, resolve_issues = resolve_assist(ctx, check)
    if resolve_issues:  # pragma: no cover - check_assist ran the same resolver
        raise FormulationInvalidError("the added rules do not resolve against the data",
                                      stage="formulating", errors=resolve_issues)
    bundle = build_assist_bundle(ctx, entries)
    lowered, ir = lower_assist_bundle(bundle, prompt_version=ASSIST_PROMPT_VERSION)
    _check_direction(ctx.text, problem_type, ir)
    status = assist_status(check, facts=ctx.facts)
    review = build_assist_review(ctx, check, prompt_version=confirmed.prompt_version, status=status,
                                 entries=entries, notes=notes, data_source=data_source,
                                 acknowledged=bool(found) and acknowledge_mismatches)
    warnings = assist_scope_warnings(check, ctx)
    if found:
        warnings.append(
            f"solved with {topics} mismatch(es) between the text and the data, acknowledged before "
            "solving; the model uses the data, plus the rules added from the text"
        )
    outcome = _outcome(lowered, ir, added=bool(entries), usage={}, warnings=warnings,
                       confirmed=confirmed, review=review)
    return AssistConfirmed(bundle=bundle, review=review, outcome=outcome, n_mismatches=topics)


def status_is_mismatch(status: str) -> bool:
    return status == MISMATCH


__all__ = [
    "ASSIST_KIND_IDS",
    "AssistConfirmed",
    "AssistDryRun",
    "assist_dry_run",
    "assist_signing_key",
    "base_model",
    "confirm_assist",
    "refuse_reserved_tags",
    "require_llm",
]
