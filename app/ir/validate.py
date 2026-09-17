"""Semantic lint past pydantic + sense normalization (SPEC section 4.1).

``lint_ir`` returns a machine-readable list ``[{code, path, message}]`` that
is reused verbatim by the API (422 FORMULATION_INVALID) and by the LLM repair
loop.  ``validate_ir`` raises ``FormulationInvalidError`` on any issue and
otherwise returns the sense-normalized IR (maximize is negated to minimize,
``original_sense`` preserved).
"""

from __future__ import annotations

import math
import re
from typing import Any

from app.errors import FormulationInvalidError
from app.ir.model import IR, MAX_INTEGER_BITS, NAME_PATTERN, Objective

# Size caps for the generic/LLM path (SPEC 4.1); the deployment-wide
# QOPT_MAX_VARS guard is enforced separately after compile.
#
# These bound a model somebody HANDS us -- a `generic` formulation typed into
# the dashboard's model builder or emitted by the LLM -- where nothing else
# bounds the shape and an 8192-token tool call has no business declaring more
# than a few hundred variables.  They are not, and never were, a statement
# about how big a problem this service can solve: a model built by a TEMPLATE
# from a validated dataset is bounded by ``settings.max_vars`` alone.
#
# ``lint_ir`` used to apply them to every IR regardless, which silently made
# 256 the real ceiling on every template as well: a 300-node max-cut came back
# ``TOO_MANY_VARIABLES ... cap of 256`` while the box was configured for
# 10 000.  ``_generic_size_issues`` is now the only place they are read, and it
# is called for ``problem_type == "generic"`` only -- which is exactly the
# scope this comment, SPEC 4.1 and the dashboard's own model-builder lint
# (app/dashboard/index.html, ``RULES.max_variables``) always claimed.
MAX_VARIABLES = 256
MAX_CONSTRAINTS = 512
MAX_QUADRATIC_TERMS = 20000

_NAME_RE = re.compile(NAME_PATTERN)

# stable lint codes
DANGLING_VAR_REF = "DANGLING_VAR_REF"
NON_FINITE_NUMBER = "NON_FINITE_NUMBER"
CONSTRAINT_FIELDS_INVALID = "CONSTRAINT_FIELDS_INVALID"
DUPLICATE_VARIABLE = "DUPLICATE_VARIABLE"
DUPLICATE_GROUP_MEMBER = "DUPLICATE_GROUP_MEMBER"
DUPLICATE_LABEL = "DUPLICATE_LABEL"
INVALID_NAME = "INVALID_NAME"
TOO_MANY_VARIABLES = "TOO_MANY_VARIABLES"
TOO_MANY_CONSTRAINTS = "TOO_MANY_CONSTRAINTS"
TOO_MANY_QUADRATIC_TERMS = "TOO_MANY_QUADRATIC_TERMS"
TOO_MANY_EXPANDED_VARIABLES = "TOO_MANY_EXPANDED_VARIABLES"
EMPTY_MODEL = "EMPTY_MODEL"
INTEGER_BOUNDS_INVALID = "INTEGER_BOUNDS_INVALID"
INTEGER_BITS_INVALID = "INTEGER_BITS_INVALID"
INTEGER_VAR_IN_GROUP = "INTEGER_VAR_IN_GROUP"


def expanded_variable_count(ir: IR) -> int:
    """Binary variables the model costs once bounded integers are expanded —
    ``len(variables) + sum(bits)``.  Slack bits are added on top of this by
    the compiler; the ``QOPT_MAX_VARS`` gate counts the compiled total."""
    return len(ir.variables) + sum(int(v.bits) for v in ir.integer_variables)


def _issue(code: str, path: str, message: str) -> dict[str, str]:
    return {"code": code, "path": path, "message": message}


def _generic_size_issues(ir: IR) -> list[dict[str, str]]:
    """The generic/LLM path's shape caps (see MAX_VARIABLES above).

    Empty for every template-built model: those are sized by the dataset the
    customer supplied and bounded by ``settings.max_vars``, which is checked
    against ``size_estimate`` at intake and against the true compiled variable
    count in ``compile_ir``."""
    if ir.problem_type != "generic":
        return []
    issues: list[dict[str, str]] = []
    expanded = expanded_variable_count(ir)
    if ir.integer_variables and expanded > MAX_VARIABLES:
        issues.append(
            _issue(
                TOO_MANY_EXPANDED_VARIABLES,
                "integer_variables",
                f"{len(ir.variables)} binary variable(s) plus {expanded - len(ir.variables)} "
                f"bit(s) of bounded integers expand to {expanded} binary variables, "
                f"which exceeds the cap of {MAX_VARIABLES}",
            )
        )
    if len(ir.variables) > MAX_VARIABLES:
        issues.append(
            _issue(
                TOO_MANY_VARIABLES,
                "variables",
                f"{len(ir.variables)} variables exceeds the cap of {MAX_VARIABLES} "
                "for a hand-supplied 'generic' model; submit the dataset under one "
                "of the built-in problem types to go larger",
            )
        )
    if len(ir.constraints) > MAX_CONSTRAINTS:
        issues.append(
            _issue(
                TOO_MANY_CONSTRAINTS,
                "constraints",
                f"{len(ir.constraints)} constraints exceeds the cap of {MAX_CONSTRAINTS}",
            )
        )
    if len(ir.objective.quadratic) > MAX_QUADRATIC_TERMS:
        issues.append(
            _issue(
                TOO_MANY_QUADRATIC_TERMS,
                "objective.quadratic",
                f"{len(ir.objective.quadratic)} quadratic terms exceeds the cap of "
                f"{MAX_QUADRATIC_TERMS}",
            )
        )
    return issues


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def lint_ir(ir: IR) -> list[dict[str, str]]:
    """Full semantic lint. Returns [] when the IR is clean."""
    issues: list[dict[str, str]] = []

    # --- variables: names, duplicates, cap ---------------------------------
    declared: set[str] = set()
    binary_names: set[str] = set()
    for i, v in enumerate(ir.variables):
        path = f"variables[{i}].name"
        if not _NAME_RE.match(v.name):
            issues.append(
                _issue(
                    INVALID_NAME,
                    path,
                    f"variable name {v.name!r} must match {NAME_PATTERN}",
                )
            )
        if v.name in declared:
            issues.append(
                _issue(DUPLICATE_VARIABLE, path, f"duplicate variable name {v.name!r}")
            )
        declared.add(v.name)
        binary_names.add(v.name)

    # --- bounded integer variables: names, bounds, width -------------------
    integer_names: set[str] = set()
    for i, v in enumerate(ir.integer_variables):
        path = f"integer_variables[{i}]"
        if not _NAME_RE.match(v.name):
            issues.append(
                _issue(
                    INVALID_NAME,
                    f"{path}.name",
                    f"variable name {v.name!r} must match {NAME_PATTERN}",
                )
            )
        if v.name in declared:
            issues.append(
                _issue(
                    DUPLICATE_VARIABLE,
                    f"{path}.name",
                    f"duplicate variable name {v.name!r}",
                )
            )
        declared.add(v.name)
        integer_names.add(v.name)
        for attr in ("lower", "upper"):
            if not _finite(getattr(v, attr)):
                issues.append(
                    _issue(
                        NON_FINITE_NUMBER,
                        f"{path}.{attr}",
                        f"bounded integer {v.name!r} has a non-finite {attr} bound",
                    )
                )
        if _finite(v.lower) and _finite(v.upper) and float(v.lower) > float(v.upper):
            issues.append(
                _issue(
                    INTEGER_BOUNDS_INVALID,
                    f"{path}.lower",
                    f"bounded integer {v.name!r}: lower bound {v.lower} exceeds "
                    f"upper bound {v.upper}",
                )
            )
        if not (1 <= int(v.bits) <= MAX_INTEGER_BITS):
            issues.append(
                _issue(
                    INTEGER_BITS_INVALID,
                    f"{path}.bits",
                    f"bounded integer {v.name!r}: bits={v.bits} must be between 1 "
                    f"and {MAX_INTEGER_BITS}",
                )
            )

    issues.extend(_generic_size_issues(ir))

    # --- objective: dangling refs, finiteness ------------------------------
    for i, t in enumerate(ir.objective.linear):
        if t.var not in declared:
            issues.append(
                _issue(
                    DANGLING_VAR_REF,
                    f"objective.linear[{i}].var",
                    f"objective references undeclared variable {t.var!r}",
                )
            )
        if not _finite(t.coef):
            issues.append(
                _issue(
                    NON_FINITE_NUMBER,
                    f"objective.linear[{i}].coef",
                    f"coefficient for {t.var!r} is not a finite number",
                )
            )
    for i, q in enumerate(ir.objective.quadratic):
        for attr in ("var_a", "var_b"):
            name = getattr(q, attr)
            if name not in declared:
                issues.append(
                    _issue(
                        DANGLING_VAR_REF,
                        f"objective.quadratic[{i}].{attr}",
                        f"objective references undeclared variable {name!r}",
                    )
                )
        if not _finite(q.coef):
            issues.append(
                _issue(
                    NON_FINITE_NUMBER,
                    f"objective.quadratic[{i}].coef",
                    f"coefficient for ({q.var_a!r},{q.var_b!r}) is not finite",
                )
            )
    if not _finite(ir.objective.constant):
        issues.append(
            _issue(
                NON_FINITE_NUMBER,
                "objective.constant",
                "objective constant is not a finite number",
            )
        )

    # --- constraints: labels, per-type field presence, refs, finiteness ----
    seen_labels: set[str] = set()
    for i, c in enumerate(ir.constraints):
        cpath = f"constraints[{i}]"
        if c.label in seen_labels:
            issues.append(
                _issue(
                    DUPLICATE_LABEL,
                    f"{cpath}.label",
                    f"duplicate constraint label {c.label!r}",
                )
            )
        seen_labels.add(c.label)

        if c.type in ("linear_eq", "linear_le", "linear_ge"):
            if c.group is not None or c.k is not None:
                issues.append(
                    _issue(
                        CONSTRAINT_FIELDS_INVALID,
                        cpath,
                        f"{c.type} constraint {c.label!r} must not set 'group' or 'k'",
                    )
                )
            if not c.terms:
                issues.append(
                    _issue(
                        CONSTRAINT_FIELDS_INVALID,
                        f"{cpath}.terms",
                        f"{c.type} constraint {c.label!r} requires non-empty 'terms'",
                    )
                )
            if c.rhs is None:
                issues.append(
                    _issue(
                        CONSTRAINT_FIELDS_INVALID,
                        f"{cpath}.rhs",
                        f"{c.type} constraint {c.label!r} requires 'rhs'",
                    )
                )
            elif not _finite(c.rhs):
                issues.append(
                    _issue(
                        NON_FINITE_NUMBER,
                        f"{cpath}.rhs",
                        f"constraint {c.label!r} rhs is not a finite number",
                    )
                )
            for j, t in enumerate(c.terms or []):
                if t.var not in declared:
                    issues.append(
                        _issue(
                            DANGLING_VAR_REF,
                            f"{cpath}.terms[{j}].var",
                            f"constraint {c.label!r} references undeclared "
                            f"variable {t.var!r}",
                        )
                    )
                if not _finite(t.coef):
                    issues.append(
                        _issue(
                            NON_FINITE_NUMBER,
                            f"{cpath}.terms[{j}].coef",
                            f"constraint {c.label!r} coefficient for {t.var!r} "
                            "is not finite",
                        )
                    )
        elif c.type in ("one_hot", "exactly_k"):
            if c.terms is not None or c.rhs is not None:
                issues.append(
                    _issue(
                        CONSTRAINT_FIELDS_INVALID,
                        cpath,
                        f"{c.type} constraint {c.label!r} must not set 'terms' or 'rhs'",
                    )
                )
            if c.type == "one_hot" and c.k is not None:
                issues.append(
                    _issue(
                        CONSTRAINT_FIELDS_INVALID,
                        f"{cpath}.k",
                        f"one_hot constraint {c.label!r} must not set 'k' "
                        "(one_hot means exactly one)",
                    )
                )
            if not c.group:
                issues.append(
                    _issue(
                        CONSTRAINT_FIELDS_INVALID,
                        f"{cpath}.group",
                        f"{c.type} constraint {c.label!r} requires non-empty 'group'",
                    )
                )
            # A duplicate member makes the cardinality unsatisfiable/ambiguous
            # (one_hot over [x, x] means 2x = 1) — reject, never fold.
            seen_members: set[str] = set()
            for j, name in enumerate(c.group or []):
                if name in seen_members:
                    issues.append(
                        _issue(
                            DUPLICATE_GROUP_MEMBER,
                            f"{cpath}.group[{j}]",
                            f"constraint {c.label!r} lists variable {name!r} "
                            "more than once",
                        )
                    )
                seen_members.add(name)
                if name not in declared:
                    issues.append(
                        _issue(
                            DANGLING_VAR_REF,
                            f"{cpath}.group[{j}]",
                            f"constraint {c.label!r} references undeclared "
                            f"variable {name!r}",
                        )
                    )
                elif name in integer_names:
                    # cardinality over a quantity is meaningless: "exactly one
                    # of these amounts" has no reading.  Write it as a
                    # linear_eq / linear_le over the amounts instead.
                    issues.append(
                        _issue(
                            INTEGER_VAR_IN_GROUP,
                            f"{cpath}.group[{j}]",
                            f"{c.type} constraint {c.label!r} lists bounded integer "
                            f"{name!r}; cardinality groups accept binary variables "
                            "only (use linear_eq / linear_le over the amount)",
                        )
                    )
            if c.type == "exactly_k":
                if c.k is None:
                    issues.append(
                        _issue(
                            CONSTRAINT_FIELDS_INVALID,
                            f"{cpath}.k",
                            f"exactly_k constraint {c.label!r} requires 'k'",
                        )
                    )
                elif c.group and c.k > len(c.group):
                    issues.append(
                        _issue(
                            CONSTRAINT_FIELDS_INVALID,
                            f"{cpath}.k",
                            f"exactly_k constraint {c.label!r}: k={c.k} exceeds "
                            f"group size {len(c.group)}",
                        )
                    )
        if c.penalty_hint is not None and not _finite(c.penalty_hint):
            issues.append(
                _issue(
                    NON_FINITE_NUMBER,
                    f"{cpath}.penalty_hint",
                    f"constraint {c.label!r} penalty_hint is not finite",
                )
            )

    # --- non-empty model ---------------------------------------------------
    if (
        not ir.objective.linear
        and not ir.objective.quadratic
        and not ir.constraints
    ):
        issues.append(
            _issue(
                EMPTY_MODEL,
                "objective",
                "model needs at least one objective term or one constraint",
            )
        )

    return issues


def normalize_sense(ir: IR) -> IR:
    """Normalize to minimize: maximize objectives are negated (linear,
    quadratic, constant); the original sense is preserved on the IR."""
    if ir.sense == "minimize":
        if ir.original_sense is None:
            return ir.model_copy(update={"original_sense": "minimize"})
        return ir
    negated = Objective(
        linear=[t.model_copy(update={"coef": -t.coef}) for t in ir.objective.linear],
        quadratic=[
            q.model_copy(update={"coef": -q.coef}) for q in ir.objective.quadratic
        ],
        constant=-ir.objective.constant,
    )
    return ir.model_copy(
        update={
            "sense": "minimize",
            "original_sense": "maximize",
            "objective": negated,
        }
    )


def validate_ir(ir: IR) -> IR:
    """Lint then normalize. Raises FormulationInvalidError (carrying the
    machine-readable issue list) on any lint failure."""
    issues = lint_ir(ir)
    if issues:
        raise FormulationInvalidError(
            f"formulation failed semantic validation with {len(issues)} issue(s)",
            stage="formulating",
            errors=issues,
        )
    return normalize_sense(ir)
