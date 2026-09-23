"""The requirement-traced formulation (FORMULATOR_V4).

This is what the formulation engine returns through the ``emit_formulation``
tool: every sentence of the customer's text as a requirement with a verbatim
quote and a status, the base template with its fields bound to dataset
columns (or to figures quoted from the text), the side constraints that carry
every extra rule, the open questions, and a plain-language restatement the
customer confirms before anything is solved.

The models here are the single contract for three consumers:

* the strict tool schema the engine is forced to fill
  (``build_emit_formulation_tool``);
* the server-side checks (``app/llm/trace_checks.py``) and the lowering into
  the existing IR (``app/llm/trace_lowering.py``);
* ``POST /v1/formulate`` (which returns a ``ConfirmedTrace``) and
  ``POST /v1/jobs`` (which takes one back as ``confirmed_trace``).

Class docstrings and field descriptions are part of the tool schema the model
reads, so they are written for the model.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, Union, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.datasets.mapping import MAPPING_SPECS, BindingField, MappingSpec
from app.errors import FormulationInvalidError
from app.llm.strict_schema import strict_node
from app.templates.registry import TEMPLATE_IDS

TOOL_NAME = "emit_formulation"
TOOL_DESCRIPTION = (
    "Emit the one structured formulation of the customer's request: every "
    "sentence traced to a requirement with a verbatim quote, the base template "
    "bound to dataset columns, the side constraints, any open questions, and "
    "the restatement the customer confirms."
)

#: Issue code for failures caught by pydantic before the checks run (the same
#: code the template path uses).
SCHEMA_ERROR = "SCHEMA_ERROR"

#: The base kinds, in registry order, then the generic row-selection model.
TRACED_KINDS: tuple[str, ...] = tuple(TEMPLATE_IDS) + ("generic",)

#: Generic v1: choose a subset of rows.  One row is one yes/no choice, so the
#: generic IR's 256-variable cap is a 256-row cap.
GENERIC_MAX_ROWS = 256

GENERIC_SPEC = MappingSpec(
    "generic",
    (
        BindingField("name", "column", True, "name",
                     meaning="the row name; one row is one yes/no choice"),
        BindingField("objective", "column", True, "objective", numeric=True,
                     meaning="what each chosen row adds to the objective"),
    ),
    note=f"choose a subset of rows; at most {GENERIC_MAX_ROWS} rows",
)

#: Every base kind's binding spec, in ``TRACED_KINDS`` order.
BINDING_SPECS: dict[str, MappingSpec] = {
    **{tid: MAPPING_SPECS[tid] for tid in TEMPLATE_IDS},
    "generic": GENERIC_SPEC,
}

# ---------------------------------------------------------------------------
# side-constraint patterns
# ---------------------------------------------------------------------------

PATTERNS: tuple[str, ...] = (
    "not_together",
    "include",
    "exclude",
    "requires",
    "at_least_k",
    "at_most_k",
    "exactly_k",
    "at_least_one",
    "linear_le",
    "linear_ge",
    "pair_bonus",
)
#: rules about which rows are chosen together
SELECTION_PATTERNS: tuple[str, ...] = PATTERNS[:8]
#: patterns that need a count ``k``
K_PATTERNS: tuple[str, ...] = ("at_least_k", "at_most_k", "exactly_k")
#: patterns over a coefficient column and a right-hand side
LINEAR_PATTERNS: tuple[str, ...] = ("linear_le", "linear_ge")
#: patterns whose empty scope means "every row"
ALL_ROWS_PATTERNS: tuple[str, ...] = K_PATTERNS + ("at_least_one",) + LINEAR_PATTERNS
#: a preference with a weight, not a rule: it changes the objective
BONUS_PATTERNS: tuple[str, ...] = ("pair_bonus",)

#: Which patterns each base kind supports.  Only the kinds with one yes/no
#: variable per row can carry selection rules: every city of a tour and
#: every task of a schedule is always in the answer, and a max-cut node is
#: on one side or the other, so "include" or "not together" would mean
#: something else there.  A hard rule on those kinds becomes a question.
PATTERN_SUPPORT: dict[str, tuple[str, ...]] = {
    "tsp": (),
    "knapsack": PATTERNS,
    "maxcut": (),
    "portfolio": SELECTION_PATTERNS + LINEAR_PATTERNS,
    "scheduling": (),
    "generic": PATTERNS,
}
assert tuple(PATTERN_SUPPORT) == TRACED_KINDS

#: What each pattern means, in the words the ``<templates>`` catalogue uses.
#: S is the scope: the rows named in ``mentions`` plus the rows whose group
#: column holds the group value.
PATTERN_MEANINGS: dict[str, str] = {
    "not_together": "at most one row of S is chosen (no two of them together); S has at least two rows",
    "include": "every row of S is chosen",
    "exclude": "no row of S is chosen",
    "requires": "choosing mentions[0] forces mentions[1] to be chosen; exactly two mentions",
    "at_least_k": "at least k rows of S are chosen",
    "at_most_k": "at most k rows of S are chosen",
    "exactly_k": "exactly k rows of S are chosen",
    "at_least_one": "at least one row of S is chosen",
    "linear_le": "the sum of coef_column over the chosen rows of S is at most rhs",
    "linear_ge": "the sum of coef_column over the chosen rows of S is at least rhs",
    "pair_bonus": "when both mentioned rows are chosen the objective improves by value "
                  "(added when maximizing, subtracted when minimizing); exactly two mentions; "
                  "it belongs to a soft or objective requirement",
}
assert tuple(PATTERN_MEANINGS) == PATTERNS


# ---------------------------------------------------------------------------
# models (docstrings and descriptions are read by the model)
# ---------------------------------------------------------------------------

_Quote = Annotated[
    str,
    Field(min_length=1, max_length=2000,
          description="copied character by character from problem_text"),
]
_RequirementId = Annotated[str, Field(pattern=r"^R[1-9][0-9]{0,3}$")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ColumnRef(_Strict):
    """A dataset column, by its exact name."""

    column: str = Field(..., min_length=1, max_length=256)


class Figure(_Strict):
    """A number stated in problem_text, with the verbatim words that contain it."""

    value: float = Field(..., allow_inf_nan=False)
    quote: _Quote


class Count(_Strict):
    """A whole number stated in problem_text, with the verbatim words that contain it."""

    value: int = Field(..., ge=0)
    quote: _Quote


class Direction(_Strict):
    sense: Literal["minimize", "maximize"]
    quote: _Quote


class TspBindings(_Strict):
    city: Optional[ColumnRef] = None
    origin: Optional[ColumnRef] = None
    destination: Optional[ColumnRef] = None
    distance: Optional[ColumnRef] = None


class KnapsackBindings(_Strict):
    name: Optional[ColumnRef] = None
    weight: Optional[ColumnRef] = None
    value: Optional[ColumnRef] = None
    capacity: Optional[Figure] = None


class MaxcutBindings(_Strict):
    u: Optional[ColumnRef] = None
    v: Optional[ColumnRef] = None
    weight: Optional[ColumnRef] = None


class PortfolioBindings(_Strict):
    name: Optional[ColumnRef] = None
    expected_return: Optional[ColumnRef] = None
    budget_k: Optional[Count] = None
    risk_aversion: Optional[Figure] = None


class SchedulingBindings(_Strict):
    task: Optional[ColumnRef] = None
    allowed_slots: Optional[ColumnRef] = None
    n_slots: Optional[Count] = None


class GenericBindings(_Strict):
    name: Optional[ColumnRef] = None
    objective: Optional[ColumnRef] = None


class TspBase(_Strict):
    kind: Literal["tsp"]
    bindings: TspBindings


class KnapsackBase(_Strict):
    kind: Literal["knapsack"]
    bindings: KnapsackBindings


class MaxcutBase(_Strict):
    kind: Literal["maxcut"]
    bindings: MaxcutBindings


class PortfolioBase(_Strict):
    kind: Literal["portfolio"]
    bindings: PortfolioBindings


class SchedulingBase(_Strict):
    kind: Literal["scheduling"]
    bindings: SchedulingBindings


class GenericBase(_Strict):
    kind: Literal["generic"]
    bindings: GenericBindings


Base = Annotated[
    Union[TspBase, KnapsackBase, MaxcutBase, PortfolioBase, SchedulingBase, GenericBase],
    Field(discriminator="kind"),
]

_BASE_MODELS: dict[str, type[_Strict]] = {
    "tsp": TspBase,
    "knapsack": KnapsackBase,
    "maxcut": MaxcutBase,
    "portfolio": PortfolioBase,
    "scheduling": SchedulingBase,
    "generic": GenericBase,
}
assert tuple(_BASE_MODELS) == TRACED_KINDS

_KIND_TYPES = {"column": ColumnRef, "figure": Figure, "count": Count}

# The binding models are written out (strict-tool schemas read best that way)
# but must agree with the specs field for field, name and kind.
for _kind, _spec in BINDING_SPECS.items():
    _fields = _BASE_MODELS[_kind].model_fields["bindings"].annotation.model_fields
    assert tuple(_fields) == tuple(f.name for f in _spec.fields), _kind
    for _f in _spec.fields:
        assert _KIND_TYPES[_f.kind] in get_args(_fields[_f.name].annotation), (_kind, _f.name)
del _kind, _spec, _fields, _f


class Mention(_Strict):
    """One row a rule names: the phrase as written, and the exact name from <entity_index>."""

    quote: _Quote
    entity: str = Field(..., min_length=1, max_length=512)


class GroupRef(_Strict):
    """The rows whose `column` holds `value` (e.g. a category column), with the words that name them."""

    column: str = Field(..., min_length=1, max_length=256)
    value: str = Field(..., min_length=1, max_length=512)
    quote: _Quote


class SideConstraint(_Strict):
    id: str = Field(..., pattern=r"^C[1-9][0-9]{0,3}$")
    pattern: Literal[
        "not_together", "include", "exclude", "requires", "at_least_k", "at_most_k",
        "exactly_k", "at_least_one", "linear_le", "linear_ge", "pair_bonus",
    ]
    requirement_id: _RequirementId
    mentions: list[Mention] = Field(default_factory=list, max_length=100)
    group: Optional[GroupRef] = None
    k: Optional[Count] = None
    coef_column: Optional[str] = Field(default=None, max_length=256)
    rhs: Optional[Figure] = None
    value: Optional[Figure] = None


assert get_args(SideConstraint.model_fields["pattern"].annotation) == PATTERNS


class Requirement(_Strict):
    id: _RequirementId
    quote: _Quote
    kind: Literal["objective", "hard", "soft", "context", "out_of_scope"]
    status: Literal["modelled", "not_modelled", "needs_answer"]
    model_refs: list[Annotated[str, Field(max_length=64)]] = Field(
        default_factory=list, max_length=50,
        description="objective, base.<field> or a side constraint id",
    )
    reason: Optional[str] = Field(default=None, max_length=1000)


class OpenQuestion(_Strict):
    id: str = Field(..., pattern=r"^Q[1-9][0-9]{0,3}$")
    requirement_id: _RequirementId
    question: str = Field(..., min_length=1, max_length=1000)
    blocking: bool


class TracedFormulation(_Strict):
    """The customer's request, traced sentence by sentence into one formulation."""

    language: Literal["en", "ms", "mixed"]
    direction: Direction
    base: Base
    side_constraints: list[SideConstraint] = Field(default_factory=list, max_length=100)
    requirements: list[Requirement] = Field(..., min_length=1, max_length=300)
    assumptions: list[Annotated[str, Field(min_length=1, max_length=500)]] = Field(
        default_factory=list, max_length=20
    )
    open_questions: list[OpenQuestion] = Field(default_factory=list, max_length=50)
    restatement: str = Field(..., min_length=1, max_length=10_000)

    @property
    def kind(self) -> str:
        return str(self.base.kind)

    def binding_dict(self) -> dict[str, Any]:
        """The bindings as plain data: field -> None | {column} | {value, quote}."""
        return self.base.bindings.model_dump(mode="json")

    def requirement(self, requirement_id: str) -> Optional[Requirement]:
        for req in self.requirements:
            if req.id == requirement_id:
                return req
        return None

    def blocking_questions(self) -> list[OpenQuestion]:
        return [q for q in self.open_questions if q.blocking]


class ConfirmedTrace(TracedFormulation):
    """A trace as ``POST /v1/formulate`` returned it, stamped with the prompt
    version that produced it; ``POST /v1/jobs`` takes it back as
    ``confirmed_trace`` and re-checks it before solving."""

    prompt_version: str = Field(..., min_length=1, max_length=40)


# ---------------------------------------------------------------------------
# tool + parsing
# ---------------------------------------------------------------------------


def build_emit_formulation_tool() -> dict[str, Any]:
    """The ``emit_formulation`` strict tool (pure; safe to call per request)."""
    return {
        "name": TOOL_NAME,
        "description": TOOL_DESCRIPTION,
        "strict": True,
        "input_schema": strict_node(TracedFormulation.model_json_schema()),
    }


def _issue_path(loc: tuple) -> str:
    parts: list[str] = []
    previous: Any = None
    for seg in loc:
        if isinstance(seg, int):
            parts.append(f"[{seg}]")
        elif previous == "base" and seg in TRACED_KINDS:
            pass  # the discriminated-union member tag is not a field
        else:
            parts.append(("." if parts else "") + str(seg))
        previous = seg
    return "".join(parts) or "(root)"


def schema_issues(exc: ValidationError) -> list[dict[str, str]]:
    """``pydantic.ValidationError`` -> the ``[{code, path, message}]`` shape."""
    issues: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for err in exc.errors(include_url=False):
        path = _issue_path(tuple(err.get("loc", ())))
        msg = str(err.get("msg", "invalid value"))
        typ = err.get("type")
        message = f"{msg} ({typ})" if typ else msg
        if (path, message) in seen:
            continue
        seen.add((path, message))
        issues.append({"code": SCHEMA_ERROR, "path": path, "message": message})
    return issues


def parse_trace(payload: Any, model: type[TracedFormulation] = TracedFormulation) -> TracedFormulation:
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
            f"the formulation failed schema validation with {len(issues)} issue(s)",
            stage="formulating",
            errors=issues,
        ) from None


def confirmed(trace: TracedFormulation, prompt_version: str) -> ConfirmedTrace:
    """Stamp a trace with the prompt version that produced it."""
    return ConfirmedTrace.model_validate(
        {**trace.model_dump(mode="json"), "prompt_version": prompt_version}
    )


__all__ = [
    "ALL_ROWS_PATTERNS",
    "BINDING_SPECS",
    "BONUS_PATTERNS",
    "Base",
    "ColumnRef",
    "ConfirmedTrace",
    "Count",
    "Direction",
    "Figure",
    "GENERIC_MAX_ROWS",
    "GENERIC_SPEC",
    "GroupRef",
    "K_PATTERNS",
    "LINEAR_PATTERNS",
    "Mention",
    "OpenQuestion",
    "PATTERNS",
    "PATTERN_MEANINGS",
    "PATTERN_SUPPORT",
    "Requirement",
    "SCHEMA_ERROR",
    "SELECTION_PATTERNS",
    "SideConstraint",
    "TOOL_DESCRIPTION",
    "TOOL_NAME",
    "TRACED_KINDS",
    "TracedFormulation",
    "build_emit_formulation_tool",
    "confirmed",
    "parse_trace",
    "schema_issues",
]
