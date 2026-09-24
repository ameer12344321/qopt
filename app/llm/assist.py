"""The assisted check (ASSIST_V1): the customer's words read against the data
of the template they chose.

What the language model returns through the ``emit_assist`` tool: every
sentence of the text as a requirement with a verbatim quote and a status
(already in the model, added as a rule, contradicted by the data, missing
from the data, not added, or needing an answer), the side constraints that
carry the added rules, the findings that run the other way -- a limit or
rule the data sets that the text does not state or contradicts -- the
questions, and a plain-language restatement.

Unlike FORMULATOR_V4 (``app/llm/trace.py``) nothing here chooses a template
or binds a column: the customer chose the template and supplied the data,
and both stay as they are.  A finding points at the data (``{field,
entity}``) and never carries a value; the server shows the value.

The models are the single contract for the strict tool schema, the
server-side checks (``app/llm/assist_checks.py``), the lowering
(``app/llm/assist_lowering.py``), ``POST /v1/formulate`` with
``options.assist`` (which returns a ``ConfirmedAssist``) and ``POST
/v1/jobs`` (which takes one back as ``confirmed_assist``).  Class docstrings
and field descriptions are part of the tool schema the model reads.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Collection
from typing import Annotated, Any, Literal, Optional, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.errors import FormulationInvalidError
from app.llm.assist_brief import ASSIST_KINDS, ASSIST_PATTERNS, canonical_json, reports_fact
from app.llm.strict_schema import strict_node
from app.llm.trace import Count, Figure, Mention, schema_issues

TOOL_NAME = "emit_assist"
TOOL_DESCRIPTION = (
    "Emit the one reading of the customer's request against the data of the "
    "template they chose: every sentence traced to a requirement with a verbatim "
    "quote and a status, the rules added as side constraints, every disagreement "
    "between the text and the data in both directions, any questions, and the "
    "restatement the customer reads before solving."
)

READY = "ready"
MISMATCH = "mismatch"

#: A requirement the text states and the model, as built, does not honour.
MISMATCH_STATUSES: tuple[str, ...] = ("conflicts_with_data", "missing_from_data", "needs_answer")

_Quote = Annotated[
    str,
    Field(min_length=1, max_length=2000,
          description="copied character by character from problem_text"),
]
_RequirementId = Annotated[str, Field(pattern=r"^R[1-9][0-9]{0,3}$")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AssistRequirement(_Strict):
    id: _RequirementId
    quote: _Quote
    kind: Literal["objective", "hard", "soft", "context", "out_of_scope"]
    status: Literal[
        "in_model", "added", "conflicts_with_data", "missing_from_data", "not_added", "needs_answer",
    ]
    model_refs: list[Annotated[str, Field(max_length=200)]] = Field(
        default_factory=list, max_length=50,
        description="objective, base.<field>, base.constraint:<label> or a side constraint id",
    )
    reason: Optional[str] = Field(default=None, max_length=1000)


class AssistSideConstraint(_Strict):
    id: str = Field(..., pattern=r"^C[1-9][0-9]{0,3}$")
    pattern: Literal[
        "not_together", "include", "exclude", "requires", "at_least_k", "at_most_k",
        "exactly_k", "at_least_one", "linear_le", "linear_ge",
    ]
    requirement_id: _RequirementId
    mentions: list[Mention] = Field(default_factory=list, max_length=100)
    k: Optional[Count] = None
    coef_column: Optional[str] = Field(default=None, max_length=64)
    rhs: Optional[Figure] = None

    # no group and no bonus on this route: the shared checks and the
    # resolver read these attributes, so they answer "none"
    @property
    def group(self) -> None:
        return None

    @property
    def value(self) -> None:
        return None


assert get_args(AssistSideConstraint.model_fields["pattern"].annotation) == ASSIST_PATTERNS


class DataPointer(_Strict):
    """A place in the customer's data: a field of the template (as the
    catalogue names it), and the row it is about -- the exact name from
    <entity_index>, or a constraint label for a custom model -- or null for
    the field as a whole."""

    field: str = Field(..., min_length=1, max_length=64)
    entity: Optional[str] = Field(default=None, max_length=512)


class DataFinding(_Strict):
    """Something the data sets that the text does not state (not_in_text) or
    contradicts (contradicts_text, naming the requirement)."""

    id: str = Field(..., pattern=r"^D[1-9][0-9]{0,3}$")
    issue: Literal["not_in_text", "contradicts_text"]
    data: DataPointer
    requirement_id: Optional[_RequirementId] = None
    note: str = Field(..., min_length=1, max_length=1000)


class AssistQuestion(_Strict):
    id: str = Field(..., pattern=r"^Q[1-9][0-9]{0,3}$")
    requirement_id: _RequirementId
    question: str = Field(..., min_length=1, max_length=1000)


class AssistCheck(_Strict):
    """The customer's request read against the data of the template they
    chose: every sentence traced, the rules added, and every disagreement
    between the text and the data, both ways."""

    requirements: list[AssistRequirement] = Field(..., min_length=1, max_length=300)
    side_constraints: list[AssistSideConstraint] = Field(default_factory=list, max_length=100)
    data_findings: list[DataFinding] = Field(default_factory=list, max_length=100)
    questions: list[AssistQuestion] = Field(default_factory=list, max_length=50)
    restatement: str = Field(..., min_length=1, max_length=10_000)

    def requirement(self, requirement_id: str) -> Optional[AssistRequirement]:
        for req in self.requirements:
            if req.id == requirement_id:
                return req
        return None


class ConfirmedAssist(AssistCheck):
    """A check as ``POST /v1/formulate`` returned it, stamped by the server
    with the prompt version that produced it, the template, and hashes of
    the text and the data it was made against, and signed (``server_mac``,
    an HMAC-SHA256 with the server's key over everything else).
    ``POST /v1/jobs`` takes it back as ``confirmed_assist``, re-checks it and
    verifies the signature before solving: a check edited after it was
    issued is refused even when the edit is self-consistent (audit AF-5)."""

    prompt_version: str = Field(..., min_length=1, max_length=40)
    kind: Literal["tsp", "knapsack", "maxcut", "portfolio", "scheduling", "generic"]
    data_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    text_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    server_mac: str = Field(..., pattern=r"^[0-9a-f]{64}$")


#: the server's own fields on a confirmed check (the model never writes them)
STAMP_FIELDS: tuple[str, ...] = ("prompt_version", "kind", "data_sha256", "text_sha256", "server_mac")


assert get_args(ConfirmedAssist.model_fields["kind"].annotation) == ASSIST_KINDS


# ---------------------------------------------------------------------------
# tool + parsing + status
# ---------------------------------------------------------------------------


def build_emit_assist_tool() -> dict[str, Any]:
    """The ``emit_assist`` strict tool (pure; safe to call per request)."""
    return {
        "name": TOOL_NAME,
        "description": TOOL_DESCRIPTION,
        "strict": True,
        "input_schema": strict_node(AssistCheck.model_json_schema()),
    }


def parse_assist(payload: Any, model: type[AssistCheck] = AssistCheck) -> AssistCheck:
    """Validate a tool input (or an API body) with the SAME models that
    generated the schema; raises ``FormulationInvalidError`` (SCHEMA_ERROR list)."""
    if isinstance(payload, model):
        return payload
    if isinstance(payload, BaseModel):
        payload = payload.model_dump(mode="json")
    try:
        return model.model_validate(payload)
    except ValidationError as exc:
        issues = schema_issues(exc)
        raise FormulationInvalidError(
            f"the check failed schema validation with {len(issues)} issue(s)",
            stage="formulating",
            errors=issues,
        ) from None


def assist_mac(confirmed: ConfirmedAssist, key: bytes) -> str:
    """The signature of a confirmed check: HMAC-SHA256 with ``key`` over the
    canonical JSON of every field but ``server_mac`` itself."""
    body = canonical_json(confirmed.model_dump(mode="json", exclude={"server_mac"}))
    return hmac.new(key, body.encode("utf-8"), hashlib.sha256).hexdigest()


def signature_valid(confirmed: ConfirmedAssist, key: bytes) -> bool:
    return hmac.compare_digest(assist_mac(confirmed, key), confirmed.server_mac)


def stamp(check: AssistCheck, *, prompt_version: str, kind: str, data_sha256: str,
          text_sha256: str, key: bytes) -> ConfirmedAssist:
    """What the customer confirms: the check plus what it was made against,
    signed with the server's ``key``."""
    unsigned = ConfirmedAssist.model_validate({
        **unstamped(check),
        "prompt_version": prompt_version,
        "kind": kind,
        "data_sha256": data_sha256,
        "text_sha256": text_sha256,
        "server_mac": "0" * 64,
    })
    return unsigned.model_copy(update={"server_mac": assist_mac(unsigned, key)})


def unstamped(check: AssistCheck) -> dict[str, Any]:
    """The check alone, without the server's stamp (for re-checking)."""
    body = check.model_dump(mode="json")
    for key in STAMP_FIELDS:
        body.pop(key, None)
    return body


def _open(r: AssistRequirement) -> bool:
    """A requirement the model, as built, does not carry as the text states
    it (background aside)."""
    return r.status in MISMATCH_STATUSES or (r.status == "not_added" and r.kind != "context")


def _counted(check: AssistCheck, facts: Collection[tuple[str, Optional[str]]]) -> tuple[
        list[AssistRequirement], list[DataFinding], list[AssistQuestion], set[str]]:
    """What the customer must acknowledge before solving, and its topics.

    Every open requirement; every finding that the text contradicts, that
    reports a data fact ``<template>`` lists (``facts``: the ``(field,
    entity)`` of each; ``reports_fact``) or that explains an open requirement; every
    question about one of those topics.  Anything else the model notes about
    the data -- the rows and their own numbers, which the template reads
    whatever the text says -- or asks about a rule it carries is shown, and
    changes nothing."""
    open_reqs = [r for r in check.requirements if _open(r)]
    open_ids = {r.id for r in open_reqs}
    findings = [f for f in check.data_findings
                if f.issue == "contradicts_text" or f.requirement_id in open_ids
                or any(reports_fact(fact, f.data.field, f.data.entity) for fact in facts)]
    topics = open_ids | {f.requirement_id or f.id for f in findings}
    questions = [q for q in check.questions if q.requirement_id in topics]
    return open_reqs, findings, questions, topics


def mismatch_ids(check: AssistCheck, *, facts: Collection[tuple[str, Optional[str]]]) -> set[str]:
    """The ids (R, D and Q) of everything the customer must acknowledge."""
    reqs, findings, questions, _topics = _counted(check, facts)
    return {r.id for r in reqs} | {f.id for f in findings} | {q.id for q in questions}


def mismatches(check: AssistCheck, *, facts: Collection[tuple[str, Optional[str]]]) -> list[dict[str, Any]]:
    """Everything the customer must see before solving (``_counted``).
    Empty means the text and the data agree."""
    reqs, findings, questions, _topics = _counted(check, facts)
    out: list[dict[str, Any]] = []
    for f in findings:
        out.append({"kind": "data_finding", "id": f.id, "issue": f.issue,
                    "field": f.data.field, "entity": f.data.entity, "note": f.note})
    for r in reqs:
        out.append({"kind": "requirement", "id": r.id, "status": r.status,
                    "quote": r.quote, "reason": r.reason})
    for q in questions:
        out.append({"kind": "question", "id": q.id, "requirement_id": q.requirement_id,
                    "question": q.question})
    return out


def mismatch_topics(check: AssistCheck, *, facts: Collection[tuple[str, Optional[str]]]) -> int:
    """How many separate things the customer has to look at: a requirement
    together with the findings and questions about it is one; a finding
    about nothing else is one of its own."""
    return len(_counted(check, facts)[3])


def assist_status(check: AssistCheck, *, facts: Collection[tuple[str, Optional[str]]]) -> str:
    """``mismatch`` when there is anything to acknowledge before solving, else ``ready``."""
    return MISMATCH if _counted(check, facts)[3] else READY


__all__ = [
    "AssistCheck",
    "AssistQuestion",
    "AssistRequirement",
    "AssistSideConstraint",
    "ConfirmedAssist",
    "STAMP_FIELDS",
    "assist_mac",
    "signature_valid",
    "DataFinding",
    "DataPointer",
    "MISMATCH",
    "MISMATCH_STATUSES",
    "READY",
    "TOOL_DESCRIPTION",
    "TOOL_NAME",
    "assist_status",
    "build_emit_assist_tool",
    "mismatch_ids",
    "mismatch_topics",
    "mismatches",
    "parse_assist",
    "stamp",
    "unstamped",
]
