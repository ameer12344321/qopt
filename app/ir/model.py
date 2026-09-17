"""THE canonical IR + Formulation discriminated union (pydantic v2).

One schema, one truth (SPEC sections 4.1, 4.2, 4.5):

* ``IR`` — the canonical intermediate representation every stage consumes.
* Template ``data`` models (``TspData`` … ``SchedulingData``) — validated by
  the fast path, the offline path, and the LLM template-kind branches alike.
* ``Formulation`` — discriminated union on ``kind`` (five template kinds +
  ``generic``).  ``Formulation.model_json_schema()`` emits a strict-tool
  compatible schema (``additionalProperties: false`` and ``required``
  throughout, ``oneOf`` on ``kind``) that feeds the Claude ``emit_formulation``
  strict tool; the SAME models validate the response, so schema and validator
  can never drift.
"""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator
from typing_extensions import Annotated

NAME_PATTERN = r"^[A-Za-z][A-Za-z0-9_]{0,63}$"

CONSTRAINT_TYPES = ("linear_eq", "linear_le", "linear_ge", "one_hot", "exactly_k")

IR_VERSION = "1.1"

#: Bit width cap for one bounded-integer variable (SPEC 4.1).  Every declared
#: bit becomes a compiled binary variable, so the real limit a customer feels
#: is ``sum(bits) + len(variables) <= MAX_VARIABLES`` and, after compile, the
#: plan's ``max_vars``; this cap only stops a single absurd declaration.
MAX_INTEGER_BITS = 16


class _StrictBase(BaseModel):
    """Closed-world base: unknown fields rejected => additionalProperties:false."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Canonical IR (SPEC section 4.1)
# ---------------------------------------------------------------------------


class Variable(_StrictBase):
    name: str = Field(pattern=NAME_PATTERN)
    meaning: str


class IntegerVariable(_StrictBase):
    """A bounded quantity decided per entity, fixed-point encoded on ``bits``
    binary variables (SPEC 4.1, QUBO_CORRECTNESS 2-A)::

        y = lower + (upper - lower) / (2**bits - 1) * sum_j 2**j b_j

    ``lower``/``upper`` are inclusive and both are exactly representable, so
    the bounds are enforced **structurally by the encoding** and never as a
    penalty term.  The reachable grid has ``2**bits`` points spaced
    ``resolution = (upper - lower) / (2**bits - 1)`` apart; the compiler
    reports that number and warns when it is coarse.
    """

    name: str = Field(pattern=NAME_PATTERN)
    meaning: str
    lower: float
    upper: float
    bits: int = Field(ge=1, le=MAX_INTEGER_BITS)


class LinearTerm(_StrictBase):
    var: str
    coef: float


class QuadraticTerm(_StrictBase):
    var_a: str
    var_b: str
    coef: float


class Objective(_StrictBase):
    linear: list[LinearTerm] = Field(default_factory=list)
    quadratic: list[QuadraticTerm] = Field(default_factory=list)
    constant: float = 0.0


class Constraint(_StrictBase):
    label: str
    type: Literal["linear_eq", "linear_le", "linear_ge", "one_hot", "exactly_k"]
    terms: Optional[list[LinearTerm]] = None
    group: Optional[list[str]] = None
    rhs: Optional[float] = None
    k: Optional[int] = Field(default=None, ge=0)
    penalty_hint: Optional[float] = Field(default=None, gt=0)


class DecodeSpec(_StrictBase):
    shape: Literal["permutation", "selection", "assignment", "partition", "generic"]
    labels: Optional[dict[str, Any]] = None


class Provenance(_StrictBase):
    source: Literal["llm", "template", "offline"]
    prompt_version: Optional[str] = None


class IR(_StrictBase):
    """The canonical intermediate representation.

    ``variables`` are binary; ``integer_variables`` are bounded quantities the
    compiler expands into binaries (v1.1).  Objective terms and constraint
    terms may reference either kind by name; ``one_hot`` / ``exactly_k``
    groups may reference binaries only.
    """

    ir_version: str = IR_VERSION
    problem_type: Literal[
        "tsp", "knapsack", "portfolio", "maxcut", "scheduling", "generic"
    ]
    sense: Literal["minimize", "maximize"] = "minimize"
    original_sense: Optional[Literal["minimize", "maximize"]] = None
    variables: list[Variable]
    integer_variables: list[IntegerVariable] = Field(default_factory=list)
    objective: Objective = Field(default_factory=Objective)
    constraints: list[Constraint] = Field(default_factory=list)
    decode_spec: DecodeSpec = Field(
        default_factory=lambda: DecodeSpec(shape="generic")
    )
    assumptions: list[str] = Field(default_factory=list)
    provenance: Provenance = Field(
        default_factory=lambda: Provenance(source="template")
    )


# ---------------------------------------------------------------------------
# Template data models (SPEC section 4.5) — importable by app/templates/*
# ---------------------------------------------------------------------------

#: Template ``data`` models carry STRUCTURAL rules only -- the minimum a model
#: needs to mean anything, and the shape/consistency rules a dataset must
#: satisfy.  They carry NO upper size cap: how large a problem may be is
#: ``settings.max_vars`` (``QOPT_MAX_VARS``), checked once against the
#: template's ``size_estimate`` at intake and again against the true compiled
#: variable count in ``compile_ir``.  A second, hand-picked ceiling here would
#: only be a duplicate of that number, drifting out of sync with it.


class TspData(_StrictBase):
    """{cities: [str], distance_matrix: [[number>=0]]} square; n >= 3.

    Three cities is the smallest closed tour that is not a there-and-back, so
    the minimum is structural.  There is no maximum: the tour is a one-hot
    encoding costing n**2 binaries, so ``max_vars`` is what bounds it."""

    cities: list[str] = Field(min_length=3)
    distance_matrix: list[list[float]]

    @model_validator(mode="after")
    def _check(self) -> "TspData":
        n = len(self.cities)
        if len(self.distance_matrix) != n or any(
            len(row) != n for row in self.distance_matrix
        ):
            raise ValueError("distance_matrix must be square and match len(cities)")
        for row in self.distance_matrix:
            for d in row:
                if not (d == d) or d in (float("inf"), float("-inf")):
                    raise ValueError("distance_matrix entries must be finite")
                if d < 0:
                    raise ValueError("distances must be >= 0")
        return self


class KnapsackItem(_StrictBase):
    name: str
    weight: float = Field(gt=0)
    value: float = Field(ge=0)


class KnapsackData(_StrictBase):
    """{items: [{name, weight>0, value>=0}], capacity>0}; items >= 1."""

    items: list[KnapsackItem] = Field(min_length=1)
    capacity: float = Field(gt=0)


class MaxCutEdge(_StrictBase):
    u: str
    v: str
    weight: float = 1.0


class MaxCutData(_StrictBase):
    """{nodes: [str], edges: [{u, v, weight}]} with u,v in nodes; nodes >= 2.

    Two nodes is the smallest graph with a cut to make.  No maximum: one
    binary per node, so ``max_vars`` bounds it."""

    nodes: list[str] = Field(min_length=2)
    edges: list[MaxCutEdge]

    @model_validator(mode="after")
    def _check(self) -> "MaxCutData":
        known = set(self.nodes)
        if len(known) != len(self.nodes):
            raise ValueError("duplicate node names")
        for e in self.edges:
            if e.u not in known or e.v not in known:
                raise ValueError(f"edge ({e.u},{e.v}) references unknown node")
        return self


class PortfolioAsset(_StrictBase):
    name: str
    expected_return: float


class PortfolioData(_StrictBase):
    """{assets, covariance square, budget_k, risk_aversion>=0}; n>=2, 1<=k<n.

    Two assets is the smallest set that admits ``1 <= k < n``, so the minimum
    is structural.  No maximum: one binary per asset, bounded by ``max_vars``."""

    assets: list[PortfolioAsset] = Field(min_length=2)
    covariance: list[list[float]]
    budget_k: int = Field(ge=1)
    risk_aversion: float = Field(default=0.5, ge=0)

    @model_validator(mode="after")
    def _check(self) -> "PortfolioData":
        n = len(self.assets)
        if len(self.covariance) != n or any(len(row) != n for row in self.covariance):
            raise ValueError("covariance must be square and match len(assets)")
        if not (1 <= self.budget_k < n):
            raise ValueError("budget_k must satisfy 1 <= k < n_assets")
        return self


class SchedulingTask(_StrictBase):
    name: str
    allowed_slots: list[int] = Field(min_length=1)


class SchedulingData(_StrictBase):
    """{tasks: [{name, allowed_slots}], n_slots>0, conflicts}; tasks >= 1.

    The model costs one binary per ALLOWED (task, slot) pair, not per
    ``tasks * n_slots`` cell, so the product is not the model's size and was
    never the right thing to cap; ``max_vars`` bounds the real count."""

    tasks: list[SchedulingTask] = Field(min_length=1)
    n_slots: int = Field(gt=0)
    conflicts: list[list[str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "SchedulingData":
        names = [t.name for t in self.tasks]
        known = set(names)
        if len(known) != len(names):
            raise ValueError("duplicate task names")
        for t in self.tasks:
            for s in t.allowed_slots:
                if not (0 <= s < self.n_slots):
                    raise ValueError(
                        f"task {t.name!r} allowed_slot {s} outside [0, {self.n_slots})"
                    )
        for pair in self.conflicts:
            if len(pair) != 2:
                raise ValueError("each conflict must be a [task_a, task_b] pair")
            for name in pair:
                if name not in known:
                    raise ValueError(f"conflict references unknown task {name!r}")
        return self


#: kind -> data model, the single lookup templates and the LLM layer share.
TEMPLATE_DATA_MODELS: dict[str, type[BaseModel]] = {
    "tsp": TspData,
    "knapsack": KnapsackData,
    "maxcut": MaxCutData,
    "portfolio": PortfolioData,
    "scheduling": SchedulingData,
}


# ---------------------------------------------------------------------------
# Formulation union (SPEC section 4.2) — what the emit_formulation tool returns
# ---------------------------------------------------------------------------


class TspFormulation(_StrictBase):
    kind: Literal["tsp"]
    data: TspData
    assumptions: list[str] = Field(default_factory=list, max_length=20)


class KnapsackFormulation(_StrictBase):
    kind: Literal["knapsack"]
    data: KnapsackData
    assumptions: list[str] = Field(default_factory=list, max_length=20)


class MaxCutFormulation(_StrictBase):
    kind: Literal["maxcut"]
    data: MaxCutData
    assumptions: list[str] = Field(default_factory=list, max_length=20)


class PortfolioFormulation(_StrictBase):
    kind: Literal["portfolio"]
    data: PortfolioData
    assumptions: list[str] = Field(default_factory=list, max_length=20)


class SchedulingFormulation(_StrictBase):
    kind: Literal["scheduling"]
    data: SchedulingData
    assumptions: list[str] = Field(default_factory=list, max_length=20)


class GenericDecodeSpec(_StrictBase):
    shape: Literal["selection", "partition", "generic"]


class GenericFormulation(_StrictBase):
    """Fallback: a full quadratic model over binary and bounded-integer
    variables, embedding the IR fields."""

    kind: Literal["generic"]
    sense: Literal["minimize", "maximize"]
    variables: list[Variable] = Field(default_factory=list, max_length=256)
    integer_variables: list[IntegerVariable] = Field(
        default_factory=list, max_length=256
    )
    objective: Objective
    constraints: list[Constraint] = Field(default_factory=list, max_length=512)
    decode_spec: GenericDecodeSpec
    assumptions: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def _at_least_one_variable(self) -> "GenericFormulation":
        if not self.variables and not self.integer_variables:
            raise ValueError(
                "at least one variable is required (binary 'variables' or "
                "bounded-integer 'integer_variables')"
            )
        return self

    def to_ir(
        self,
        source: Literal["llm", "template", "offline"] = "llm",
        prompt_version: Optional[str] = None,
    ) -> IR:
        """Lower this generic formulation to a canonical (un-normalized) IR.
        Run app.ir.validate.validate_ir on the result before compiling."""
        return IR(
            ir_version=IR_VERSION,
            problem_type="generic",
            sense=self.sense,
            original_sense=None,
            variables=list(self.variables),
            integer_variables=list(self.integer_variables),
            objective=self.objective,
            constraints=list(self.constraints),
            decode_spec=DecodeSpec(shape=self.decode_spec.shape, labels=None),
            assumptions=list(self.assumptions),
            provenance=Provenance(source=source, prompt_version=prompt_version),
        )


FormulationUnion = Annotated[
    Union[
        TspFormulation,
        KnapsackFormulation,
        MaxCutFormulation,
        PortfolioFormulation,
        SchedulingFormulation,
        GenericFormulation,
    ],
    Field(discriminator="kind"),
]


def _strictify(node: Any) -> Any:
    """Post-process a JSON schema for Anthropic strict tools:
    additionalProperties:false and required=every property, on every object;
    defaults stripped (strict tools always supply every field)."""
    if isinstance(node, dict):
        node.pop("default", None)
        if "properties" in node:
            node["additionalProperties"] = False
            node["required"] = list(node["properties"].keys())
        for value in node.values():
            _strictify(value)
    elif isinstance(node, list):
        for item in node:
            _strictify(item)
    return node


class Formulation(RootModel[FormulationUnion]):
    """Root wrapper so the union has model_validate / model_json_schema.

    ``Formulation.model_validate(payload).root`` yields the typed instance.
    ``Formulation.model_json_schema()`` is the strict ``emit_formulation``
    tool input_schema (oneOf on kind, closed objects, required throughout).
    """

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:  # type: ignore[override]
        schema = super().model_json_schema(*args, **kwargs)
        # pydantic emits discriminated unions as anyOf/oneOf + discriminator;
        # normalize to oneOf per the SPEC 4.2 conceptual shape.
        if "anyOf" in schema and "oneOf" not in schema:
            schema["oneOf"] = schema.pop("anyOf")
        return _strictify(schema)
