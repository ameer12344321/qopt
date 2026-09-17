"""SPEC section 11 row ``test_ir_validate.py``: IR schema + semantic lint.

Pins, with exact lint codes and ``path`` strings:

* SPEC 4.1 semantic lint (``app/ir/validate.py``): dangling variable refs,
  NaN/inf anywhere a number lives, per-type constraint field presence,
  duplicate variables / labels / group members, the name pattern, the size
  caps (256 vars, 512 constraints, 20 000 quadratic terms) and the empty model.
* Sense normalization performed by ``validate_ir`` (maximize is negated to
  minimize, ``original_sense`` kept, idempotent).
* The 422 ``FORMULATION_INVALID`` error carrying the lint list verbatim.
* SPEC 4.2: the ``Formulation`` discriminated union and the strict-tool JSON
  schema it emits (``oneOf`` on ``kind``, every object closed and fully
  required, no defaults).
* SPEC 4.5: the template ``data`` model limits.

Everything is offline and builds IR objects inline. Nothing under ``app/`` is
touched.
"""

from __future__ import annotations

import pydantic
import pytest

import app.ir.validate as validate_module
from app.errors import FormulationInvalidError, QoptError
from app.ir.model import (
    CONSTRAINT_TYPES,
    IR,
    MAX_INTEGER_BITS,
    NAME_PATTERN,
    TEMPLATE_DATA_MODELS,
    Constraint,
    DecodeSpec,
    Formulation,
    GenericFormulation,
    IntegerVariable,
    KnapsackData,
    KnapsackFormulation,
    LinearTerm,
    MaxCutData,
    MaxCutFormulation,
    Objective,
    PortfolioData,
    PortfolioFormulation,
    Provenance,
    QuadraticTerm,
    SchedulingData,
    SchedulingFormulation,
    TspData,
    TspFormulation,
    Variable,
)
from app.ir.validate import (
    MAX_CONSTRAINTS,
    MAX_QUADRATIC_TERMS,
    MAX_VARIABLES,
    lint_ir,
    normalize_sense,
    validate_ir,
)
from app.templates.registry import get_template

NAN = float("nan")
INF = float("inf")
NEG_INF = float("-inf")

ALL_KINDS = ["tsp", "knapsack", "maxcut", "portfolio", "scheduling", "generic"]

LINT_CODES = {
    "DANGLING_VAR_REF",
    "NON_FINITE_NUMBER",
    "CONSTRAINT_FIELDS_INVALID",
    "DUPLICATE_VARIABLE",
    "DUPLICATE_GROUP_MEMBER",
    "DUPLICATE_LABEL",
    "INVALID_NAME",
    "TOO_MANY_VARIABLES",
    "TOO_MANY_CONSTRAINTS",
    "TOO_MANY_QUADRATIC_TERMS",
    "TOO_MANY_EXPANDED_VARIABLES",
    "EMPTY_MODEL",
    "INTEGER_BOUNDS_INVALID",
    "INTEGER_BITS_INVALID",
    "INTEGER_VAR_IN_GROUP",
}


# ---------------------------------------------------------------------------
# helpers (inline object builders; no fixtures)
# ---------------------------------------------------------------------------


def _var(name: str) -> Variable:
    return Variable(name=name, meaning=f"binary decision {name}")


def _lin(var: str, coef: float = 1.0) -> LinearTerm:
    return LinearTerm(var=var, coef=coef)


def _ir(**overrides) -> IR:
    """A clean minimal generic IR: variables x, y and one linear objective
    term on x. Keyword overrides replace whole fields."""
    fields = dict(
        problem_type="generic",
        variables=[_var("x"), _var("y")],
        objective=Objective(linear=[_lin("x")]),
    )
    fields.update(overrides)
    return IR(**fields)


def _con(**constraint_fields) -> IR:
    """The clean base IR plus exactly one constraint."""
    return _ir(constraints=[Constraint(**constraint_fields)])


def _only(issues: list[dict], code: str, path: str) -> dict:
    """Assert the lint list is exactly one well-formed issue with code/path."""
    assert len(issues) == 1, issues
    issue = issues[0]
    assert set(issue) == {"code", "path", "message"}, issue
    assert issue["code"] == code, issue
    assert issue["path"] == path, issue
    assert isinstance(issue["message"], str) and issue["message"], issue
    return issue


# ---------------------------------------------------------------------------
# 1. clean IR passes
# ---------------------------------------------------------------------------


def test_clean_minimal_ir_passes():
    ir = _ir()
    assert lint_ir(ir) == []
    out = validate_ir(ir)
    assert isinstance(out, IR)
    assert out.sense == "minimize"
    assert out.original_sense == "minimize"
    assert out.model_dump(exclude={"original_sense"}) == ir.model_dump(
        exclude={"original_sense"}
    )


def test_spec_4_1_example_shaped_ir_passes():
    """The SPEC 4.1 sample shape: one_hot / linear_le / exactly_k (plus
    linear_eq and linear_ge) side by side, labels, assumptions, provenance."""
    names = ["x_0_0", "x_0_1", "x_0_2", "x_a", "x_b", "x_c"]
    ir = IR(
        ir_version="1.1",
        problem_type="tsp",
        sense="minimize",
        variables=[_var(n) for n in names],
        objective=Objective(
            linear=[_lin("x_0_1", 12.5)],
            quadratic=[QuadraticTerm(var_a="x_0_1", var_b="x_0_2", coef=3.0)],
            constant=0.0,
        ),
        constraints=[
            Constraint(
                label="city_0_once", type="one_hot", group=["x_0_0", "x_0_1", "x_0_2"]
            ),
            Constraint(
                label="capacity", type="linear_le", terms=[_lin("x_a", 3.0)], rhs=15.0
            ),
            Constraint(
                label="pick_k",
                type="exactly_k",
                group=["x_a", "x_b", "x_c"],
                k=2,
                penalty_hint=7.5,
            ),
            Constraint(
                label="balance",
                type="linear_eq",
                terms=[_lin("x_b"), _lin("x_c", -1.0)],
                rhs=0.0,
            ),
            Constraint(
                label="floor", type="linear_ge", terms=[_lin("x_a"), _lin("x_b")], rhs=1.0
            ),
        ],
        decode_spec=DecodeSpec(
            shape="permutation", labels={"cities": ["KL", "Ipoh", "Penang"]}
        ),
        assumptions=["distances assumed symmetric"],
        provenance=Provenance(source="llm", prompt_version="FORMULATOR_V1"),
    )
    assert lint_ir(ir) == []
    assert validate_ir(ir).original_sense == "minimize"


def test_lint_codes_are_the_wire_strings():
    """The module constants are the exact strings the API and the LLM repair
    loop see; a renamed constant must not silently change the wire code."""
    assert {getattr(validate_module, code) for code in LINT_CODES} == LINT_CODES


# ---------------------------------------------------------------------------
# 2. DANGLING_VAR_REF with exact paths
# ---------------------------------------------------------------------------

DANGLING_CASES = [
    pytest.param(
        lambda: _ir(objective=Objective(linear=[_lin("x"), _lin("ghost", 2.0)])),
        "objective.linear[1].var",
        id="objective-linear",
    ),
    pytest.param(
        lambda: _ir(
            objective=Objective(
                quadratic=[QuadraticTerm(var_a="ghost", var_b="y", coef=1.0)]
            )
        ),
        "objective.quadratic[0].var_a",
        id="objective-quadratic-var_a",
    ),
    pytest.param(
        lambda: _ir(
            objective=Objective(
                quadratic=[QuadraticTerm(var_a="x", var_b="ghost", coef=1.0)]
            )
        ),
        "objective.quadratic[0].var_b",
        id="objective-quadratic-var_b",
    ),
    pytest.param(
        lambda: _con(
            label="c", type="linear_le", terms=[_lin("x"), _lin("ghost")], rhs=1.0
        ),
        "constraints[0].terms[1].var",
        id="constraint-term",
    ),
    pytest.param(
        lambda: _con(label="c", type="one_hot", group=["x", "ghost"]),
        "constraints[0].group[1]",
        id="one_hot-group-member",
    ),
    pytest.param(
        lambda: _con(label="c", type="exactly_k", group=["x", "y", "ghost"], k=1),
        "constraints[0].group[2]",
        id="exactly_k-group-member",
    ),
]


@pytest.mark.parametrize("build, path", DANGLING_CASES)
def test_dangling_var_ref(build, path):
    issue = _only(lint_ir(build()), "DANGLING_VAR_REF", path)
    assert "ghost" in issue["message"]


def test_lint_reports_every_issue_not_just_the_first():
    """The repair loop needs the whole list in one round."""
    ir = _ir(
        objective=Objective(
            linear=[_lin("ghost_l")],
            quadratic=[QuadraticTerm(var_a="x", var_b="ghost_q", coef=NAN)],
        ),
        constraints=[
            Constraint(label="c", type="linear_le", terms=[_lin("ghost_c")], rhs=INF),
            Constraint(label="c", type="one_hot", group=["x", "ghost_g"]),
        ],
    )
    issues = lint_ir(ir)
    assert len(issues) == 7
    assert {(i["code"], i["path"]) for i in issues} == {
        ("DANGLING_VAR_REF", "objective.linear[0].var"),
        ("DANGLING_VAR_REF", "objective.quadratic[0].var_b"),
        ("NON_FINITE_NUMBER", "objective.quadratic[0].coef"),
        ("DANGLING_VAR_REF", "constraints[0].terms[0].var"),
        ("NON_FINITE_NUMBER", "constraints[0].rhs"),
        ("DUPLICATE_LABEL", "constraints[1].label"),
        ("DANGLING_VAR_REF", "constraints[1].group[1]"),
    }


# ---------------------------------------------------------------------------
# 3. NON_FINITE_NUMBER (NaN, +inf, -inf) in every numeric slot
# ---------------------------------------------------------------------------


def _penalty_hint_ir(value: float) -> IR:
    # penalty_hint is declared gt=0, so pydantic itself refuses NaN / -inf at
    # construction (see test_penalty_hint_bounds_enforced_at_model_level);
    # model_construct skips field validation so the lint path is exercised.
    constraint = Constraint.model_construct(
        label="c",
        type="linear_le",
        terms=[_lin("x")],
        group=None,
        rhs=1.0,
        k=None,
        penalty_hint=value,
    )
    return _ir(constraints=[constraint])


NON_FINITE_CASES = [
    pytest.param(
        lambda v: _ir(objective=Objective(linear=[_lin("x", v)])),
        "objective.linear[0].coef",
        id="objective-linear-coef",
    ),
    pytest.param(
        lambda v: _ir(
            objective=Objective(quadratic=[QuadraticTerm(var_a="x", var_b="y", coef=v)])
        ),
        "objective.quadratic[0].coef",
        id="objective-quadratic-coef",
    ),
    pytest.param(
        lambda v: _ir(objective=Objective(linear=[_lin("x")], constant=v)),
        "objective.constant",
        id="objective-constant",
    ),
    pytest.param(
        lambda v: _con(label="c", type="linear_le", terms=[_lin("x", v)], rhs=1.0),
        "constraints[0].terms[0].coef",
        id="constraint-coef",
    ),
    pytest.param(
        lambda v: _con(label="c", type="linear_eq", terms=[_lin("x")], rhs=v),
        "constraints[0].rhs",
        id="constraint-rhs",
    ),
    pytest.param(
        _penalty_hint_ir, "constraints[0].penalty_hint", id="constraint-penalty_hint"
    ),
]


@pytest.mark.parametrize("value", [NAN, INF, NEG_INF], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("build, path", NON_FINITE_CASES)
def test_non_finite_number(build, path, value):
    _only(lint_ir(build(value)), "NON_FINITE_NUMBER", path)


def test_penalty_hint_bounds_enforced_at_model_level():
    """penalty_hint is gt=0: NaN, zero, negatives and -inf never reach the
    lint (pydantic rejects them); +inf passes the bound and lint catches it."""
    for bad in (NAN, 0.0, -1.0, NEG_INF):
        with pytest.raises(pydantic.ValidationError):
            Constraint(
                label="c", type="linear_le", terms=[_lin("x")], rhs=1.0, penalty_hint=bad
            )
    ok = Constraint(
        label="c", type="linear_le", terms=[_lin("x")], rhs=1.0, penalty_hint=INF
    )
    _only(lint_ir(_ir(constraints=[ok])), "NON_FINITE_NUMBER", "constraints[0].penalty_hint")


# ---------------------------------------------------------------------------
# 4. CONSTRAINT_FIELDS_INVALID per constraint type
# ---------------------------------------------------------------------------

CONSTRAINT_FIELD_CASES = [
    pytest.param(
        dict(label="c", type="linear_le", rhs=1.0),
        "constraints[0].terms",
        id="linear_le-no-terms",
    ),
    pytest.param(
        dict(label="c", type="linear_le", terms=[], rhs=1.0),
        "constraints[0].terms",
        id="linear_le-empty-terms",
    ),
    pytest.param(
        dict(label="c", type="linear_eq", terms=[_lin("x")]),
        "constraints[0].rhs",
        id="linear_eq-no-rhs",
    ),
    pytest.param(
        dict(label="c", type="linear_ge", terms=[_lin("x")], rhs=1.0, group=["x"]),
        "constraints[0]",
        id="linear_ge-with-group",
    ),
    pytest.param(
        dict(label="c", type="linear_le", terms=[_lin("x")], rhs=1.0, k=1),
        "constraints[0]",
        id="linear_le-with-k",
    ),
    pytest.param(
        dict(label="c", type="one_hot", group=["x", "y"], terms=[_lin("x")], rhs=1.0),
        "constraints[0]",
        id="one_hot-with-terms-and-rhs",
    ),
    pytest.param(
        dict(label="c", type="one_hot", group=["x", "y"], rhs=1.0),
        "constraints[0]",
        id="one_hot-with-rhs",
    ),
    pytest.param(
        dict(label="c", type="one_hot", group=["x", "y"], k=1),
        "constraints[0].k",
        id="one_hot-with-k",
    ),
    pytest.param(
        dict(label="c", type="one_hot"),
        "constraints[0].group",
        id="one_hot-no-group",
    ),
    pytest.param(
        dict(label="c", type="exactly_k", group=["x", "y"]),
        "constraints[0].k",
        id="exactly_k-no-k",
    ),
    pytest.param(
        dict(label="c", type="exactly_k", group=["x", "y"], k=3),
        "constraints[0].k",
        id="exactly_k-k-exceeds-group",
    ),
]


@pytest.mark.parametrize("fields, path", CONSTRAINT_FIELD_CASES)
def test_constraint_fields_invalid(fields, path):
    _only(lint_ir(_con(**fields)), "CONSTRAINT_FIELDS_INVALID", path)


def test_constraint_field_boundaries_accepted():
    # k == group size is the boundary, not a violation
    assert lint_ir(_con(label="c", type="exactly_k", group=["x", "y"], k=2)) == []
    # a one-member one_hot is degenerate but well-formed
    assert lint_ir(_con(label="c", type="one_hot", group=["x"])) == []
    # rhs = 0 is a value, not "missing"
    assert lint_ir(_con(label="c", type="linear_eq", terms=[_lin("x")], rhs=0.0)) == []


# ---------------------------------------------------------------------------
# 5. duplicates and the name pattern
# ---------------------------------------------------------------------------


def test_duplicate_variable():
    ir = _ir(variables=[_var("x"), _var("y"), _var("x")])
    _only(lint_ir(ir), "DUPLICATE_VARIABLE", "variables[2].name")


def test_duplicate_label():
    ir = _ir(
        constraints=[
            Constraint(label="cap", type="linear_le", terms=[_lin("x")], rhs=1.0),
            Constraint(label="cap", type="one_hot", group=["x", "y"]),
        ]
    )
    _only(lint_ir(ir), "DUPLICATE_LABEL", "constraints[1].label")


def test_duplicate_group_member():
    # one_hot over [x, x] means 2x == 1: unsatisfiable, must be rejected, never folded
    ir = _con(label="c", type="one_hot", group=["x", "x"])
    _only(lint_ir(ir), "DUPLICATE_GROUP_MEMBER", "constraints[0].group[1]")


@pytest.mark.parametrize(
    "name",
    ["_bad", "1x", "x-y", "x y", "", "x" * 65, "naïve"],
    ids=["leading-underscore", "leading-digit", "dash", "space", "empty", "65-chars", "non-ascii"],
)
def test_invalid_name_rejected_by_pydantic(name):
    with pytest.raises(pydantic.ValidationError):
        Variable(name=name, meaning="m")


@pytest.mark.parametrize("name", ["x", "X", "x_0_1", "a" * 64, "Z9"])
def test_valid_name_accepted(name):
    assert Variable(name=name, meaning="m").name == name


def test_invalid_name_flagged_by_lint_when_model_validation_bypassed():
    bad = Variable.model_construct(name="_bad", meaning="m")
    ir = IR(problem_type="generic", variables=[bad], objective=Objective(linear=[_lin("_bad")]))
    assert ir.variables[0].name == "_bad"  # pydantic did not revalidate the instance
    issue = _only(lint_ir(ir), "INVALID_NAME", "variables[0].name")
    assert NAME_PATTERN in issue["message"]
    with pytest.raises(FormulationInvalidError):
        validate_ir(ir)


# ---------------------------------------------------------------------------
# 6. size caps
# ---------------------------------------------------------------------------


def test_caps_match_spec_4_1():
    assert (MAX_VARIABLES, MAX_CONSTRAINTS, MAX_QUADRATIC_TERMS) == (256, 512, 20_000)


def test_too_many_variables():
    def build(n: int) -> IR:
        return _ir(
            variables=[_var(f"v{i}") for i in range(n)],
            objective=Objective(linear=[_lin("v0")]),
        )

    assert lint_ir(build(256)) == []
    issue = _only(lint_ir(build(257)), "TOO_MANY_VARIABLES", "variables")
    assert "257" in issue["message"] and "256" in issue["message"]


def test_too_many_constraints():
    def build(n: int) -> IR:
        return _ir(
            constraints=[
                Constraint(label=f"c{i}", type="one_hot", group=["x", "y"]) for i in range(n)
            ]
        )

    assert lint_ir(build(512)) == []
    issue = _only(lint_ir(build(513)), "TOO_MANY_CONSTRAINTS", "constraints")
    assert "513" in issue["message"] and "512" in issue["message"]


def test_too_many_quadratic_terms():
    def build(n: int) -> IR:
        return _ir(
            objective=Objective(
                quadratic=[QuadraticTerm(var_a="x", var_b="y", coef=float(i)) for i in range(n)]
            )
        )

    assert lint_ir(build(20_000)) == []
    issue = _only(lint_ir(build(20_001)), "TOO_MANY_QUADRATIC_TERMS", "objective.quadratic")
    assert "20001" in issue["message"] and "20000" in issue["message"]


# --- ...and the scope those three caps apply in ----------------------------
# They bound a model somebody HANDS us: a `generic` formulation typed into the
# dashboard or emitted by the LLM, where nothing else bounds the shape.  They
# are not a statement about how big a problem this service can solve.  Applying
# them to template-built models made 256 the silent real ceiling on every
# template regardless of QOPT_MAX_VARS, which is the defect these tests pin.


@pytest.mark.parametrize("problem_type", ["tsp", "knapsack", "maxcut", "scheduling", "portfolio"])
def test_generic_shape_caps_do_not_bind_template_built_models(problem_type):
    ir = _ir(
        problem_type=problem_type,
        variables=[_var(f"v{i}") for i in range(MAX_VARIABLES * 4)],
        objective=Objective(
            linear=[_lin("v0")],
            quadratic=[
                QuadraticTerm(var_a="v0", var_b="v1", coef=float(i))
                for i in range(MAX_QUADRATIC_TERMS + 1)
            ],
        ),
        constraints=[
            Constraint(label=f"c{i}", type="one_hot", group=["v0", "v1"])
            for i in range(MAX_CONSTRAINTS + 1)
        ],
    )
    assert lint_ir(ir) == []


def test_generic_shape_caps_still_bind_a_generic_model():
    """The same shape under problem_type 'generic' is still refused, and the
    message points at the way out rather than just naming a number."""
    ir = _ir(variables=[_var(f"v{i}") for i in range(MAX_VARIABLES + 1)],
             objective=Objective(linear=[_lin("v0")]))
    issue = _only(lint_ir(ir), "TOO_MANY_VARIABLES", "variables")
    assert str(MAX_VARIABLES + 1) in issue["message"]
    assert "generic" in issue["message"]


def test_a_250_node_maxcut_passes_the_lint_that_used_to_refuse_it():
    """250 nodes is under MAX_VARIABLES by 6 and ~19 000 quadratic terms is
    under MAX_QUADRATIC_TERMS by 1 000: the reported dataset cleared the old
    caps by a margin thin enough that 260 nodes, or 21 000 edges, would not
    have.  Both now depend on QOPT_MAX_VARS instead."""
    template = get_template("maxcut")
    n = 260
    nodes = [f"n{i}" for i in range(n)]
    edges = [{"u": nodes[i], "v": nodes[j], "weight": 1.0}
             for i in range(n) for j in range(i + 1, n) if (i + j) % 3 != 0]
    assert len(edges) > MAX_QUADRATIC_TERMS, len(edges)
    ir = template.build_ir({"nodes": nodes, "edges": edges})
    assert ir.problem_type == "maxcut" and len(ir.variables) == n
    assert lint_ir(ir) == []
    assert len(validate_ir(ir).variables) == n


# ---------------------------------------------------------------------------
# 7. EMPTY_MODEL
# ---------------------------------------------------------------------------


def test_empty_model():
    _only(lint_ir(_ir(objective=Objective())), "EMPTY_MODEL", "objective")
    # a bare constant is not an objective term
    _only(lint_ir(_ir(objective=Objective(constant=5.0))), "EMPTY_MODEL", "objective")
    # one constraint alone is a model
    assert (
        lint_ir(
            _ir(
                objective=Objective(),
                constraints=[Constraint(label="c", type="one_hot", group=["x", "y"])],
            )
        )
        == []
    )
    # one quadratic term alone is a model
    assert (
        lint_ir(
            _ir(objective=Objective(quadratic=[QuadraticTerm(var_a="x", var_b="y", coef=1.0)]))
        )
        == []
    )


# ---------------------------------------------------------------------------
# 8. sense normalization
# ---------------------------------------------------------------------------


def _max_ir() -> IR:
    return IR(
        problem_type="generic",
        sense="maximize",
        variables=[_var("x"), _var("y")],
        objective=Objective(
            linear=[_lin("x", 2.0), _lin("y", -0.5)],
            quadratic=[QuadraticTerm(var_a="x", var_b="y", coef=3.0)],
            constant=1.5,
        ),
        constraints=[
            Constraint(
                label="cap",
                type="linear_le",
                terms=[_lin("x", 4.0), _lin("y", 6.0)],
                rhs=7.0,
                penalty_hint=2.0,
            )
        ],
        decode_spec=DecodeSpec(shape="selection"),
        assumptions=["numbers from the prompt"],
        provenance=Provenance(source="llm", prompt_version="FORMULATOR_V1"),
    )


def test_maximize_is_normalized_to_minimize():
    ir = _max_ir()
    out = validate_ir(ir)
    assert out.sense == "minimize"
    assert out.original_sense == "maximize"
    assert [(t.var, t.coef) for t in out.objective.linear] == [("x", -2.0), ("y", 0.5)]
    assert [(q.var_a, q.var_b, q.coef) for q in out.objective.quadratic] == [("x", "y", -3.0)]
    assert out.objective.constant == -1.5
    # only the objective flips: constraints keep their coefficients and rhs
    assert out.constraints == ir.constraints
    assert out.constraints[0].terms[0].coef == 4.0 and out.constraints[0].rhs == 7.0
    untouched = {"sense", "original_sense", "objective"}
    assert out.model_dump(exclude=untouched) == ir.model_dump(exclude=untouched)
    # the input IR is not mutated
    assert ir.sense == "maximize" and ir.original_sense is None
    assert ir.objective.linear[0].coef == 2.0 and ir.objective.constant == 1.5


def test_minimize_returned_unchanged_except_original_sense():
    ir = _ir(constraints=[Constraint(label="c", type="one_hot", group=["x", "y"])])
    assert ir.original_sense is None
    out = validate_ir(ir)
    assert out.sense == "minimize"
    assert out.original_sense == "minimize"
    assert out.model_dump(exclude={"original_sense"}) == ir.model_dump(exclude={"original_sense"})
    # an already-stamped minimize IR comes back equal
    assert validate_ir(out) == out


def test_sense_normalization_is_idempotent():
    once = validate_ir(_max_ir())
    twice = validate_ir(once)
    assert twice == once
    assert twice.sense == "minimize" and twice.original_sense == "maximize"
    assert twice.objective.linear[0].coef == -2.0  # not re-negated
    assert normalize_sense(normalize_sense(_max_ir())) == normalize_sense(_max_ir())


# ---------------------------------------------------------------------------
# 9. FormulationInvalidError carries the lint list verbatim
# ---------------------------------------------------------------------------


def test_validate_ir_raises_formulation_invalid_with_verbatim_issue_list():
    ir = _ir(
        objective=Objective(linear=[_lin("ghost", NAN)]),
        constraints=[Constraint(label="c", type="exactly_k", group=["x", "x"])],
    )
    expected = lint_ir(ir)
    assert {i["code"] for i in expected} == {
        "DANGLING_VAR_REF",
        "NON_FINITE_NUMBER",
        "DUPLICATE_GROUP_MEMBER",
        "CONSTRAINT_FIELDS_INVALID",
    }
    with pytest.raises(FormulationInvalidError) as excinfo:
        validate_ir(ir)
    exc = excinfo.value
    assert isinstance(exc, QoptError)
    assert exc.http_status == 422
    assert exc.error_code == "FORMULATION_INVALID"
    assert exc.stage == "formulating"
    assert exc.errors == expected
    assert all(set(e) == {"code", "path", "message"} for e in exc.errors)
    assert str(len(expected)) in exc.detail

    body = exc.problem_dict(request_id="req-1")
    assert body["errors"] == expected
    assert body["status"] == 422
    assert body["error_code"] == "FORMULATION_INVALID"
    assert body["stage"] == "formulating"
    assert body["request_id"] == "req-1"
    assert body["type"].endswith("FORMULATION_INVALID")
    assert body["title"] == FormulationInvalidError.title


# ---------------------------------------------------------------------------
# 10. Formulation union + strict-tool schema (SPEC 4.2)
# ---------------------------------------------------------------------------

TSP_OK = {"cities": ["A", "B", "C"], "distance_matrix": [[0, 1, 2], [1, 0, 3], [2, 3, 0]]}
KNAPSACK_OK = {"items": [{"name": "a", "weight": 1.0, "value": 2.0}], "capacity": 5.0}
MAXCUT_OK = {"nodes": ["a", "b"], "edges": [{"u": "a", "v": "b"}]}
PORTFOLIO_OK = {
    "assets": [{"name": "a", "expected_return": 0.1}, {"name": "b", "expected_return": 0.2}],
    "covariance": [[1.0, 0.0], [0.0, 1.0]],
    "budget_k": 1,
}
SCHEDULING_OK = {
    "tasks": [{"name": "t1", "allowed_slots": [0]}, {"name": "t2", "allowed_slots": [0, 1]}],
    "n_slots": 2,
    "conflicts": [["t1", "t2"]],
}
GENERIC_OK = {
    "kind": "generic",
    "sense": "maximize",
    "variables": [{"name": "x", "meaning": "pick x"}, {"name": "y", "meaning": "pick y"}],
    "objective": {
        "linear": [{"var": "x", "coef": 1.0}],
        "quadratic": [{"var_a": "x", "var_b": "y", "coef": -2.0}],
        "constant": 0.5,
    },
    "constraints": [
        {
            "label": "one",
            "type": "one_hot",
            "terms": None,
            "group": ["x", "y"],
            "rhs": None,
            "k": None,
            "penalty_hint": None,
        }
    ],
    "decode_spec": {"shape": "selection"},
    "assumptions": ["numbers taken from the prompt"],
}
TEMPLATE_PAYLOADS = {
    "tsp": (TSP_OK, TspFormulation, TspData),
    "knapsack": (KNAPSACK_OK, KnapsackFormulation, KnapsackData),
    "maxcut": (MAXCUT_OK, MaxCutFormulation, MaxCutData),
    "portfolio": (PORTFOLIO_OK, PortfolioFormulation, PortfolioData),
    "scheduling": (SCHEDULING_OK, SchedulingFormulation, SchedulingData),
}


def test_formulation_union_dispatches_on_kind():
    parsed = Formulation.model_validate(
        {"kind": "knapsack", "data": KNAPSACK_OK, "assumptions": []}
    ).root
    assert isinstance(parsed, KnapsackFormulation)
    assert isinstance(parsed.data, KnapsackData)
    assert parsed.kind == "knapsack"
    assert parsed.assumptions == []
    for kind, (data, formulation_cls, data_cls) in TEMPLATE_PAYLOADS.items():
        root = Formulation.model_validate({"kind": kind, "data": data, "assumptions": ["a"]}).root
        assert type(root) is formulation_cls
        assert type(root.data) is data_cls
    assert isinstance(Formulation.model_validate(GENERIC_OK).root, GenericFormulation)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"kind": "nope", "data": KNAPSACK_OK, "assumptions": []}, id="unknown-kind"),
        pytest.param({"data": KNAPSACK_OK, "assumptions": []}, id="missing-kind"),
        pytest.param({"kind": "knapsack", "data": TSP_OK, "assumptions": []}, id="data-of-other-kind"),
        pytest.param(
            {"kind": "knapsack", "data": KNAPSACK_OK, "assumptions": [], "extra": 1},
            id="extra-field",
        ),
        pytest.param(
            {"kind": "knapsack", "data": KNAPSACK_OK, "assumptions": ["a"] * 21},
            id="21-assumptions",
        ),
        pytest.param({**GENERIC_OK, "variables": []}, id="generic-no-variables"),
        pytest.param(
            {**GENERIC_OK, "decode_spec": {"shape": "permutation"}},
            id="generic-decode-shape-not-allowed",
        ),
        pytest.param({**GENERIC_OK, "sense": "max"}, id="generic-bad-sense"),
    ],
)
def test_formulation_rejects(payload):
    with pytest.raises(pydantic.ValidationError):
        Formulation.model_validate(payload)


def test_generic_formulation_to_ir():
    gf = Formulation.model_validate(GENERIC_OK).root
    ir = gf.to_ir()
    assert isinstance(ir, IR)
    assert ir.problem_type == "generic"
    assert ir.provenance.source == "llm"
    assert ir.provenance.prompt_version is None
    assert ir.ir_version == "1.1"
    # to_ir does not normalize; validate_ir does
    assert ir.sense == "maximize" and ir.original_sense is None
    assert ir.variables == gf.variables
    assert ir.objective == gf.objective
    assert ir.constraints == gf.constraints
    assert ir.decode_spec == DecodeSpec(shape="selection", labels=None)
    assert ir.assumptions == gf.assumptions
    assert lint_ir(ir) == []
    normalized = validate_ir(ir)
    assert (normalized.sense, normalized.original_sense) == ("minimize", "maximize")
    assert normalized.objective.linear[0].coef == -1.0
    stamped = gf.to_ir(source="offline", prompt_version="FORMULATOR_V1")
    assert (stamped.provenance.source, stamped.provenance.prompt_version) == (
        "offline",
        "FORMULATOR_V1",
    )


def _resolve(schema: dict, node: dict) -> dict:
    """Follow local $ref pointers into $defs."""
    while "$ref" in node:
        ref = node["$ref"]
        assert ref.startswith("#/$defs/"), ref
        node = schema["$defs"][ref[len("#/$defs/") :]]
    return node


def _schema_nodes(node, path="$"):
    """Yield (path, dict) for every JSON-schema node. The name->schema maps
    ('properties', '$defs') and the OpenAPI 'discriminator' block are not
    schema nodes themselves, so their keys are never mistaken for keywords."""
    if isinstance(node, dict):
        yield path, node
        for key, value in node.items():
            if key == "discriminator":
                continue
            if key in ("properties", "$defs") and isinstance(value, dict):
                for name, sub in value.items():
                    yield from _schema_nodes(sub, f"{path}.{key}.{name}")
            else:
                yield from _schema_nodes(value, f"{path}.{key}")
    elif isinstance(node, list):
        for i, item in enumerate(node):
            yield from _schema_nodes(item, f"{path}[{i}]")


def _branches_by_kind(schema: dict) -> dict[str, dict]:
    out = {}
    for branch in schema["oneOf"]:
        resolved = _resolve(schema, branch)
        kind_schema = resolved["properties"]["kind"]
        kind = kind_schema.get("const", (kind_schema.get("enum") or [None])[0])
        out[kind] = resolved
    return out


def test_formulation_schema_is_strict_tool_contract():
    schema = Formulation.model_json_schema()
    assert schema == Formulation.model_json_schema()  # deterministic
    assert "anyOf" not in schema
    assert len(schema["oneOf"]) == 6
    assert schema.get("discriminator", {}).get("propertyName", "kind") == "kind"
    assert sorted(_branches_by_kind(schema)) == sorted(ALL_KINDS)

    offenders = []
    for path, node in _schema_nodes(schema):
        if "default" in node:
            offenders.append(f"{path}: 'default' present")
        if node.get("type") == "object" or "properties" in node:
            props = node.get("properties")
            if not isinstance(props, dict):
                offenders.append(f"{path}: object node without 'properties'")
                continue
            if node.get("additionalProperties") is not False:
                offenders.append(
                    f"{path}: additionalProperties={node.get('additionalProperties')!r}, "
                    "expected False"
                )
            required = node.get("required")
            if not isinstance(required, list) or sorted(required) != sorted(props):
                offenders.append(f"{path}: required={required!r} != properties={list(props)!r}")
    assert offenders == [], "strict-tool contract violated:\n" + "\n".join(offenders)


def test_formulation_schema_matches_spec_4_2_shape():
    schema = Formulation.model_json_schema()
    by_kind = _branches_by_kind(schema)

    for kind in ("tsp", "knapsack", "maxcut", "portfolio", "scheduling"):
        node = by_kind[kind]
        assert set(node["required"]) == {"kind", "data", "assumptions"}, kind
        data = _resolve(schema, node["properties"]["data"])
        assert data["type"] == "object" and data["additionalProperties"] is False, kind
        assumptions = node["properties"]["assumptions"]
        assert assumptions["type"] == "array", kind
        assert assumptions["items"] == {"type": "string"}, kind
        assert assumptions["maxItems"] == 20, kind

    generic = by_kind["generic"]
    assert set(generic["required"]) == {
        "kind", "sense", "variables", "integer_variables", "objective", "constraints",
        "decode_spec", "assumptions",
    }
    assert generic["properties"]["sense"]["enum"] == ["minimize", "maximize"]

    variables = generic["properties"]["variables"]
    # minItems is gone from `variables`: a model may declare only bounded
    # integers.  "at least one variable of either kind" is a model validator.
    assert (variables["type"], variables.get("minItems"), variables["maxItems"]) == ("array", None, 256)
    integer_variables = generic["properties"]["integer_variables"]
    assert (integer_variables["type"], integer_variables["maxItems"]) == ("array", 256)
    integer_variable = _resolve(schema, integer_variables["items"])
    assert set(integer_variable["required"]) == {"name", "meaning", "lower", "upper", "bits"}
    assert integer_variable["properties"]["name"]["pattern"] == NAME_PATTERN
    assert integer_variable["properties"]["bits"]["minimum"] == 1
    assert integer_variable["properties"]["bits"]["maximum"] == MAX_INTEGER_BITS
    variable = _resolve(schema, variables["items"])
    assert set(variable["required"]) == {"name", "meaning"}
    assert variable["properties"]["name"]["pattern"] == NAME_PATTERN
    assert NAME_PATTERN == r"^[A-Za-z][A-Za-z0-9_]{0,63}$"

    objective = _resolve(schema, generic["properties"]["objective"])
    assert set(objective["required"]) == {"linear", "quadratic", "constant"}
    assert objective["properties"]["constant"]["type"] == "number"
    linear = _resolve(schema, objective["properties"]["linear"]["items"])
    assert set(linear["required"]) == {"var", "coef"}
    quadratic = _resolve(schema, objective["properties"]["quadratic"]["items"])
    assert set(quadratic["required"]) == {"var_a", "var_b", "coef"}

    constraints = generic["properties"]["constraints"]
    assert constraints["type"] == "array" and constraints["maxItems"] == 512
    constraint = _resolve(schema, constraints["items"])
    assert set(constraint["required"]) == {
        "label", "type", "terms", "group", "rhs", "k", "penalty_hint",
    }
    props = constraint["properties"]
    assert props["type"]["enum"] == list(CONSTRAINT_TYPES)
    assert {"type": "null"} in props["terms"]["anyOf"]
    assert any(b.get("type") == "array" for b in props["terms"]["anyOf"])
    assert {"type": "null"} in props["group"]["anyOf"]
    assert {"items": {"type": "string"}, "type": "array"} in props["group"]["anyOf"]
    assert {"type": "null"} in props["rhs"]["anyOf"]
    assert {"type": "number"} in props["rhs"]["anyOf"]
    assert {"minimum": 0, "type": "integer"} in props["k"]["anyOf"]
    assert {"type": "null"} in props["k"]["anyOf"]
    assert {"exclusiveMinimum": 0, "type": "number"} in props["penalty_hint"]["anyOf"]
    assert {"type": "null"} in props["penalty_hint"]["anyOf"]

    decode = _resolve(schema, generic["properties"]["decode_spec"])
    assert set(decode["required"]) == {"shape"}
    assert decode["properties"]["shape"]["enum"] == ["selection", "partition", "generic"]
    assert generic["properties"]["assumptions"]["maxItems"] == 20


# ---------------------------------------------------------------------------
# 11. template data models (SPEC 4.5)
# ---------------------------------------------------------------------------


def _items(n: int) -> list[dict]:
    return [{"name": f"i{i}", "weight": 1.0, "value": 1.0} for i in range(n)]


TEMPLATE_REJECTS = [
    # tsp: 3 <= n <= 12, square, finite, >= 0
    pytest.param(
        TspData,
        {"cities": ["A", "B"], "distance_matrix": [[0, 1], [1, 0]]},
        "at least 3 items",
        id="tsp-2-cities",
    ),
    pytest.param(
        TspData,
        {"cities": ["A", "B", "C"], "distance_matrix": [[0, 1], [1, 0], [2, 3]]},
        "square",
        id="tsp-non-square",
    ),
    pytest.param(
        TspData,
        {"cities": ["A", "B", "C"], "distance_matrix": [[0, 1, 2], [1, 0, 3]]},
        "square",
        id="tsp-missing-row",
    ),
    pytest.param(
        TspData,
        {"cities": ["A", "B", "C"], "distance_matrix": [[0, -1, 2], [1, 0, 3], [2, 3, 0]]},
        ">= 0",
        id="tsp-negative-distance",
    ),
    pytest.param(
        TspData,
        {"cities": ["A", "B", "C"], "distance_matrix": [[0, NAN, 2], [1, 0, 3], [2, 3, 0]]},
        "finite",
        id="tsp-nan-distance",
    ),
    # knapsack: weight > 0, value >= 0, capacity > 0, items >= 1
    pytest.param(
        KnapsackData,
        {"items": [{"name": "a", "weight": 0, "value": 1.0}], "capacity": 5.0},
        "greater than 0",
        id="knapsack-weight-0",
    ),
    pytest.param(
        KnapsackData,
        {"items": [{"name": "a", "weight": 1.0, "value": 1.0}], "capacity": 0},
        "greater than 0",
        id="knapsack-capacity-0",
    ),
    pytest.param(KnapsackData, {"items": [], "capacity": 5.0}, "at least 1 item", id="knapsack-0-items"),
    pytest.param(
        KnapsackData,
        {"items": [{"name": "a", "weight": 1.0, "value": -1.0}], "capacity": 5.0},
        "greater than or equal to 0",
        id="knapsack-negative-value",
    ),
    # maxcut: u, v in nodes, unique nodes, nodes >= 2
    pytest.param(
        MaxCutData,
        {"nodes": ["a", "b"], "edges": [{"u": "a", "v": "zz"}]},
        "unknown node",
        id="maxcut-unknown-node",
    ),
    pytest.param(MaxCutData, {"nodes": ["a", "a"], "edges": []}, "duplicate node", id="maxcut-duplicate-nodes"),
    pytest.param(MaxCutData, {"nodes": ["a"], "edges": []}, "at least 2 items", id="maxcut-1-node"),
    # portfolio: square covariance, 1 <= k < n, n >= 2, risk_aversion >= 0
    pytest.param(
        PortfolioData, {**PORTFOLIO_OK, "budget_k": 2}, "1 <= k < n_assets", id="portfolio-budget_k-eq-n"
    ),
    pytest.param(
        PortfolioData,
        {**PORTFOLIO_OK, "covariance": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
        "square",
        id="portfolio-non-square-covariance",
    ),
    pytest.param(
        PortfolioData,
        {**PORTFOLIO_OK, "budget_k": 0},
        "greater than or equal to 1",
        id="portfolio-budget_k-0",
    ),
    pytest.param(
        PortfolioData,
        {**PORTFOLIO_OK, "risk_aversion": -0.1},
        "greater than or equal to 0",
        id="portfolio-negative-risk-aversion",
    ),
    pytest.param(
        PortfolioData,
        {"assets": PORTFOLIO_OK["assets"][:1], "covariance": [[1.0]], "budget_k": 1},
        "at least 2 items",
        id="portfolio-1-asset",
    ),
    # scheduling: slots in range, conflicts name known tasks, unique names
    pytest.param(
        SchedulingData,
        {"tasks": [{"name": "t1", "allowed_slots": [3]}], "n_slots": 3},
        "outside",
        id="scheduling-slot-out-of-range",
    ),
    pytest.param(
        SchedulingData,
        {"tasks": [{"name": "t1", "allowed_slots": [-1]}], "n_slots": 3},
        "outside",
        id="scheduling-negative-slot",
    ),
    pytest.param(
        SchedulingData,
        {**SCHEDULING_OK, "conflicts": [["t1", "nope"]]},
        "unknown task",
        id="scheduling-conflict-unknown-task",
    ),
    pytest.param(
        SchedulingData,
        {"tasks": [{"name": "t1", "allowed_slots": [0]}, {"name": "t1", "allowed_slots": [1]}], "n_slots": 2},
        "duplicate task",
        id="scheduling-duplicate-task-names",
    ),
    pytest.param(
        SchedulingData, {**SCHEDULING_OK, "n_slots": 0}, "greater than 0", id="scheduling-n_slots-0"
    ),
    pytest.param(
        SchedulingData,
        {**SCHEDULING_OK, "conflicts": [["t1", "t2", "t1"]]},
        "pair",
        id="scheduling-conflict-not-a-pair",
    ),
    pytest.param(
        SchedulingData,
        {**SCHEDULING_OK, "tasks": [{"name": "t1", "allowed_slots": []}]},
        "at least 1 item",
        id="scheduling-empty-allowed-slots",
    ),
]


@pytest.mark.parametrize("model, payload, match", TEMPLATE_REJECTS)
def test_template_data_rejects(model, payload, match):
    with pytest.raises(pydantic.ValidationError, match=match):
        model.model_validate(payload)


@pytest.mark.parametrize(
    "model, payload",
    [
        pytest.param(TspData, TSP_OK, id="tsp"),
        pytest.param(
            TspData,
            {"cities": [f"c{i}" for i in range(12)], "distance_matrix": [[0.0] * 12 for _ in range(12)]},
            id="tsp-12-cities",
        ),
        pytest.param(KnapsackData, KNAPSACK_OK, id="knapsack"),
        pytest.param(KnapsackData, {"items": _items(64), "capacity": 5.0}, id="knapsack-64-items"),
        pytest.param(MaxCutData, MAXCUT_OK, id="maxcut"),
        pytest.param(MaxCutData, {"nodes": [f"n{i}" for i in range(64)], "edges": []}, id="maxcut-64-nodes"),
        pytest.param(PortfolioData, PORTFOLIO_OK, id="portfolio"),
        pytest.param(
            PortfolioData,
            {
                "assets": [{"name": f"a{i}", "expected_return": 0.1} for i in range(32)],
                "covariance": [[0.0] * 32 for _ in range(32)],
                "budget_k": 31,
            },
            id="portfolio-32-assets-k-31",
        ),
        pytest.param(SchedulingData, SCHEDULING_OK, id="scheduling"),
        pytest.param(
            SchedulingData,
            {"tasks": [{"name": f"t{i}", "allowed_slots": [0]} for i in range(4)], "n_slots": 100},
            id="scheduling-exactly-400",
        ),
        # --- past the caps these models used to carry (SPEC 4.5) -------------
        # Every one of these was a 422 at intake while the data models carried
        # their own hand-picked ceiling.  None of them is anywhere near the
        # deployment's real limit, QOPT_MAX_VARS = 10 000 binary variables.
        pytest.param(
            TspData,
            {"cities": [f"c{i}" for i in range(13)], "distance_matrix": [[0.0] * 13 for _ in range(13)]},
            id="tsp-13-cities-was-over-the-old-12-cap",
        ),
        pytest.param(
            KnapsackData, {"items": _items(65), "capacity": 5.0},
            id="knapsack-65-items-was-over-the-old-64-cap",
        ),
        pytest.param(
            MaxCutData, {"nodes": [f"n{i}" for i in range(65)], "edges": [{"u": "n0", "v": "n1"}]},
            id="maxcut-65-nodes-was-over-the-old-64-cap",
        ),
        pytest.param(
            MaxCutData,
            {"nodes": [f"n{i}" for i in range(250)],
             "edges": [{"u": f"n{i}", "v": f"n{(i + 1) % 250}", "weight": 1.0} for i in range(250)]},
            id="maxcut-250-nodes-the-reported-refusal",
        ),
        pytest.param(
            PortfolioData,
            {
                "assets": [{"name": f"a{i}", "expected_return": 0.1} for i in range(33)],
                "covariance": [[0.0] * 33 for _ in range(33)],
                "budget_k": 1,
            },
            id="portfolio-33-assets-was-over-the-old-32-cap",
        ),
        pytest.param(
            SchedulingData,
            {"tasks": [{"name": f"t{i}", "allowed_slots": [0]} for i in range(5)], "n_slots": 81},
            id="scheduling-405-pairs-was-over-the-old-400-cap",
        ),
    ],
)
def test_template_data_accepts_valid_payload(model, payload):
    assert isinstance(model.model_validate(payload), model)


def test_template_data_optional_defaults():
    assert MaxCutData.model_validate(MAXCUT_OK).edges[0].weight == 1.0
    assert PortfolioData.model_validate(PORTFOLIO_OK).risk_aversion == 0.5
    sched = SchedulingData.model_validate({"tasks": [{"name": "t", "allowed_slots": [0]}], "n_slots": 1})
    assert sched.conflicts == []


def test_template_data_models_registry_is_closed_world():
    assert set(TEMPLATE_DATA_MODELS) == set(TEMPLATE_PAYLOADS)
    for kind, (payload, _formulation_cls, data_cls) in TEMPLATE_PAYLOADS.items():
        assert TEMPLATE_DATA_MODELS[kind] is data_cls
        # unknown fields are rejected (additionalProperties: false at runtime)
        with pytest.raises(pydantic.ValidationError):
            data_cls.model_validate({**payload, "unexpected": 1})
