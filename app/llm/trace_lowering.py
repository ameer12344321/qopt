"""Lowering a checked trace into the existing IR (FORMULATOR_V4).

Two steps, split so the second can run again, cheaply and identically, when
a job solves a trace its customer confirmed:

* ``resolve_trace`` reads the dataset.  Column bindings go through the same
  ``build_data`` a hand-written column mapping uses, so the template data is
  built exactly as it would be for a named template; the generic row model
  reads its two columns itself.  Every side constraint is resolved to the
  rows it is about (by the exact names the engine gave, and by group column
  value) and checked for arithmetic that can never hold.  The result is a
  plain-JSON *bundle*: what a confirmed job is materialised as and solved
  from, so the dataset is read once at submit time, never in the pipeline.
* ``lower_bundle`` turns a bundle into the typed formulation and the
  validated IR: the template builds its own model, the side constraints are
  appended as ordinary IR constraints over the template's own variables (one
  ``x_i`` per row), and a pair bonus becomes a quadratic objective term in
  the customer's direction.  Everything downstream -- compiler, feasibility
  audit, repair, baseline -- already treats every IR constraint the same way.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from app.config import Settings
from app.datasets.entities import cell_text
from app.datasets.mapping import DEFAULT_MAX_ROWS, build_data, mapping_from_bindings
from app.datasets.tabular import to_number
from app.errors import DatasetInvalidError, FormulationInvalidError, ProblemTooLargeForTierError
from app.ir.model import (
    IR,
    Constraint,
    DecodeSpec,
    GenericDecodeSpec,
    GenericFormulation,
    LinearTerm,
    Objective,
    Provenance,
    QuadraticTerm,
    Variable,
)
from app.ir.validate import validate_ir
from app.llm.formulator import parse_formulation
from app.llm.trace import (
    BONUS_PATTERNS,
    GENERIC_MAX_ROWS,
    LINEAR_PATTERNS,
    PATTERN_MEANINGS,
    TracedFormulation,
)
from app.templates import knapsack as _knapsack
from app.templates import portfolio as _portfolio
from app.templates.registry import get_template

BUNDLE_VERSION = 1

RowSource = Callable[[], Iterable[dict[str, Any]]]

#: The variable of row ``i`` for every kind that can carry side constraints:
#: the template's own naming, so an appended constraint speaks its language.
VAR_NAMES: dict[str, Callable[[int], str]] = {
    "knapsack": _knapsack.var_name,
    "portfolio": _portfolio.var_name,
    "generic": lambda i: f"x_{i}",
}


@dataclass
class ResolvedTrace:
    #: plain JSON: the job's materialised data
    bundle: dict[str, Any]
    #: judgement calls the column mapping made (surfaced as warnings)
    mapping_assumptions: list[str] = field(default_factory=list)
    #: facts the customer should see in the review (always-true rules, ...)
    notes: list[str] = field(default_factory=list)
    #: mentioned entity -> its 0-based row
    row_of: dict[str, int] = field(default_factory=dict)
    names: list[str] = field(default_factory=list)


def _label(sc_id: str, pattern: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", f"{sc_id}_{pattern}")


def _row_names(kind: str, data: dict[str, Any]) -> list[str]:
    if kind == "knapsack":
        return [str(item["name"]) for item in data["items"]]
    if kind == "portfolio":
        return [str(asset["name"]) for asset in data["assets"]]
    if kind == "generic":
        return list(data["names"])
    return []


def _generic_rows(rows: Iterable[dict[str, Any]], bindings: dict[str, Any]) -> dict[str, Any]:
    name_c = str(bindings["name"]["column"])
    obj_c = str(bindings["objective"]["column"])
    names: list[str] = []
    values: list[float] = []
    for rownum, row in enumerate(rows, start=2):
        if len(names) >= GENERIC_MAX_ROWS:
            raise ProblemTooLargeForTierError(
                f"The generic model makes one yes/no choice per row and takes at most "
                f"{GENERIC_MAX_ROWS} rows; this table has more. Nothing is sampled or dropped: "
                "filter the table to the rows you want decided, or phrase the request so a "
                "template fits (a knapsack takes as many items as QOPT_MAX_VARS allows).",
                stage="formulating",
                details={"cap_kind": "generic_rows", "max_rows": GENERIC_MAX_ROWS},
            )
        value = to_number(row.get(obj_c))
        if value is None:
            raise DatasetInvalidError(
                f"row {rownum} has no number in column {obj_c!r}, which the objective sums. "
                "A missing number is never read as zero: fill it in, or bind another column",
                details={"column": obj_c, "row": rownum},
            )
        names.append(cell_text(row.get(name_c)))
        values.append(float(value))
    if not names:
        raise DatasetInvalidError("the dataset has no data rows, so there is nothing to choose from")
    return {"names": names, "objective": values}


def _classify(pattern: str, scope: list[int], k: Optional[int], coefs: Optional[list[float]],
              rhs: Optional[float]) -> tuple[bool, Optional[str]]:
    """``(always_satisfied, why_impossible)`` from arithmetic alone."""
    n = len(scope)
    if pattern == "not_together":
        return n < 2, None
    if pattern == "requires":
        return n < 2, None
    if pattern == "at_least_k":
        assert k is not None
        if k > n:
            return False, f"at least {k} of {n} row(s) can never be chosen"
        return k == 0, None
    if pattern == "at_most_k":
        assert k is not None
        return k >= n, None
    if pattern == "exactly_k":
        assert k is not None
        if k > n:
            return False, f"exactly {k} of {n} row(s) can never be chosen"
        return False, None
    if pattern == "at_least_one":
        if n == 0:
            return False, "at least one of no rows can never be chosen"
        return False, None
    if pattern in LINEAR_PATTERNS:
        assert coefs is not None and rhs is not None
        low = sum(min(0.0, c) for c in coefs)
        high = sum(max(0.0, c) for c in coefs)
        if pattern == "linear_le":
            if low > rhs:
                return False, f"the smallest possible total is {low:g}, already above {rhs:g}"
            return high <= rhs, None
        if high < rhs:
            return False, f"the largest possible total is {high:g}, still below {rhs:g}"
        return low >= rhs, None
    return False, None


def resolve_trace(
    trace: TracedFormulation,
    *,
    rows: RowSource,
    columns: list[str],
    settings: Settings,
    secondary: Optional[tuple[list[str], list[dict[str, Any]]]] = None,
) -> ResolvedTrace:
    """Build the bundle a confirmed job is solved from.  ``rows`` is called
    once for the data and once more only when a side constraint reads a
    group or coefficient column."""
    kind = trace.kind
    bindings = trace.binding_dict()
    if kind == "generic":
        data = _generic_rows(rows(), bindings)
        mapping_assumptions = ["each row is one yes/no choice"]
    else:
        mapping, options = mapping_from_bindings(kind, bindings)
        data, mapping_assumptions = build_data(
            kind,
            rows(),
            mapping=mapping,
            options=options,
            columns=list(columns),
            secondary=secondary,
            max_rows=max(DEFAULT_MAX_ROWS, int(settings.max_vars) * 10),
        )
    names = _row_names(kind, data)
    resolved = ResolvedTrace(
        bundle={}, mapping_assumptions=list(mapping_assumptions), names=names
    )
    side = _resolve_side_constraints(trace.side_constraints, names, rows, resolved)
    resolved.bundle = {
        "trace_bundle": BUNDLE_VERSION,
        "kind": kind,
        "data": data,
        "side_constraints": side,
        "mapping_assumptions": list(mapping_assumptions),
    }
    return resolved


def _resolve_side_constraints(
    scs: list[Any], names: list[str], rows: RowSource, resolved: ResolvedTrace
) -> list[dict[str, Any]]:
    """Resolve every side constraint to its rows (by exact name, and by group
    column value), with its coefficients and a verdict on arithmetic that
    always or never holds.  ``scs`` is any list of side constraints read by
    attribute; ``group`` and ``value`` may be absent."""
    if not scs:
        return []
    n = len(names)
    by_name: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        by_name.setdefault(name, []).append(i)

    needed = sorted(
        {sc.group.column for sc in scs if getattr(sc, "group", None) is not None}
        | {sc.coef_column for sc in scs if sc.coef_column}
    )
    column_values: dict[str, list[Any]] = {c: [] for c in needed}
    if needed:
        count = 0
        for row in rows():
            for c in needed:
                column_values[c].append(row.get(c))
            count += 1
        if count != n:
            raise DatasetInvalidError(
                f"the dataset read {count} rows for the rule columns but {n} for the model; "
                "it changed while it was being read. Re-upload it and formulate again",
            )

    issues: list[dict[str, str]] = []
    out: list[dict[str, Any]] = []
    forced_on: dict[int, str] = {}
    forced_off: dict[int, str] = {}
    for i, sc in enumerate(scs):
        p = f"side_constraints[{i}]"
        scope: list[int] = []
        for j, mention in enumerate(sc.mentions):
            hits = by_name.get(mention.entity, [])
            if len(hits) != 1:
                issues.append({
                    "code": "ENTITY_AMBIGUOUS" if hits else "ENTITY_UNKNOWN",
                    "path": f"{p}.mentions[{j}].entity",
                    "message": (f"{mention.entity!r} names {len(hits)} rows" if hits
                                else f"{mention.entity!r} is not a row name in this dataset"),
                })
                continue
            resolved.row_of[mention.entity] = hits[0]
            if hits[0] not in scope:
                scope.append(hits[0])
        group = getattr(sc, "group", None)
        if group is not None:
            target = group.value.strip()
            matched = [r for r, v in enumerate(column_values[group.column]) if cell_text(v) == target]
            if not matched:
                issues.append({
                    "code": "GROUP_VALUE_UNKNOWN", "path": f"{p}.group.value",
                    "message": f"no row holds {target!r} in column {group.column!r}",
                })
            scope.extend(r for r in matched if r not in scope)
        if not sc.mentions and group is None:
            scope = list(range(n))

        coefs: Optional[list[float]] = None
        if sc.pattern in LINEAR_PATTERNS:
            coefs = []
            for r in scope:
                value = to_number(column_values[str(sc.coef_column)][r])
                if value is None:
                    raise DatasetInvalidError(
                        f"row {r + 2} has no number in column {sc.coef_column!r}, which {sc.id} "
                        "sums. A missing number is never read as zero: fill it in, or bind "
                        "another column",
                        details={"column": sc.coef_column, "row": r + 2, "constraint": sc.id},
                    )
                coefs.append(float(value))
        k = sc.k.value if sc.k is not None else None
        rhs = sc.rhs.value if sc.rhs is not None else None
        always, impossible = _classify(sc.pattern, scope, k, coefs, rhs)
        if impossible:
            issues.append({"code": "CONSTRAINT_UNSATISFIABLE", "path": p,
                           "message": f"{sc.id} ({sc.pattern}) can never hold: {impossible}"})
        if sc.pattern == "include":
            for r in scope:
                forced_on.setdefault(r, sc.id)
        elif sc.pattern == "exclude":
            for r in scope:
                forced_off.setdefault(r, sc.id)
        if always:
            resolved.notes.append(
                f"{sc.id} ({sc.pattern}) always holds for the rows it names, so it does not "
                "change the answer"
            )
        out.append({
            "id": sc.id,
            "requirement_id": sc.requirement_id,
            "pattern": sc.pattern,
            "label": _label(sc.id, sc.pattern),
            "rows": scope,
            "coefs": coefs,
            "k": k,
            "rhs": rhs,
            "value": sc.value.value if getattr(sc, "value", None) is not None else None,
            "always_satisfied": always,
        })
    for r, on_id in forced_on.items():
        if r in forced_off:
            issues.append({
                "code": "CONSTRAINT_UNSATISFIABLE", "path": "side_constraints",
                "message": f"{names[r]!r} is required by {on_id} and excluded by {forced_off[r]}",
            })
    for entry in out:
        if entry["pattern"] == "not_together":
            required = [r for r in entry["rows"] if r in forced_on]
            if len(required) >= 2:
                issues.append({
                    "code": "CONSTRAINT_UNSATISFIABLE", "path": "side_constraints",
                    "message": (f"{entry['id']} allows at most one of "
                                f"{', '.join(repr(names[r]) for r in required)}, which other rules require"),
                })
    if issues:
        raise FormulationInvalidError(
            f"{len(issues)} side constraint issue(s) against the dataset",
            stage="formulating",
            errors=issues,
        )
    return out


# ---------------------------------------------------------------------------
# bundle -> IR
# ---------------------------------------------------------------------------


def _side_ir(
    side: list[dict[str, Any]], var: Callable[[int], str], sense: str
) -> tuple[list[Constraint], list[QuadraticTerm]]:
    constraints: list[Constraint] = []
    bonus: list[QuadraticTerm] = []

    def ones(rows: list[int]) -> list[LinearTerm]:
        return [LinearTerm(var=var(r), coef=1.0) for r in rows]

    for sc in side:
        rows = list(sc["rows"])
        label = str(sc["label"])
        pattern = sc["pattern"]
        if pattern in BONUS_PATTERNS:
            value = float(sc["value"])
            bonus.append(QuadraticTerm(
                var_a=var(rows[0]), var_b=var(rows[1]),
                coef=value if sense == "maximize" else -value,
            ))
            continue
        if not rows:
            continue  # an empty scope: already proved always-true or impossible
        if pattern == "not_together":
            constraints.append(Constraint(label=label, type="linear_le", terms=ones(rows), rhs=1.0))
        elif pattern == "include":
            constraints.append(Constraint(label=label, type="linear_eq", terms=ones(rows), rhs=float(len(rows))))
        elif pattern == "exclude":
            constraints.append(Constraint(label=label, type="linear_eq", terms=ones(rows), rhs=0.0))
        elif pattern == "requires":
            if len(rows) < 2:
                continue
            constraints.append(Constraint(
                label=label, type="linear_le", rhs=0.0,
                terms=[LinearTerm(var=var(rows[0]), coef=1.0), LinearTerm(var=var(rows[1]), coef=-1.0)],
            ))
        elif pattern == "at_least_k":
            constraints.append(Constraint(label=label, type="linear_ge", terms=ones(rows), rhs=float(sc["k"])))
        elif pattern == "at_most_k":
            constraints.append(Constraint(label=label, type="linear_le", terms=ones(rows), rhs=float(sc["k"])))
        elif pattern == "exactly_k":
            constraints.append(Constraint(label=label, type="exactly_k", group=[var(r) for r in rows], k=int(sc["k"])))
        elif pattern == "at_least_one":
            constraints.append(Constraint(label=label, type="linear_ge", terms=ones(rows), rhs=1.0))
        elif pattern in LINEAR_PATTERNS:
            terms = [
                LinearTerm(var=var(r), coef=float(c))
                for r, c in zip(rows, sc["coefs"] or [])
                if float(c) != 0.0
            ]
            if terms:
                constraints.append(Constraint(label=label, type=pattern, terms=terms, rhs=float(sc["rhs"])))
    return constraints, bonus


def _merge(first: list[str], second: list[str]) -> list[str]:
    out: list[str] = []
    for item in list(first) + list(second):
        if item not in out:
            out.append(item)
    return out


def lower_bundle(bundle: dict[str, Any], trace: TracedFormulation, *, prompt_version: str) -> tuple[Any, IR]:
    """``(typed formulation, validated IR)`` for a resolved bundle."""
    kind = str(bundle["kind"])
    if bundle.get("trace_bundle") != BUNDLE_VERSION or kind != trace.kind:
        raise FormulationInvalidError(
            "the built model does not belong to this formulation; formulate again",
            stage="formulating",
            errors=[{"code": "TRACE_BUNDLE", "path": "(root)",
                     "message": "bundle version or kind does not match the trace"}],
        )
    sense = trace.direction.sense
    side = list(bundle.get("side_constraints") or [])
    provenance = Provenance(source="llm", prompt_version=prompt_version)
    if kind == "generic":
        return _generic_ir(bundle["data"], side, trace, provenance)

    formulation = parse_formulation(
        {"kind": kind, "data": bundle["data"], "assumptions": list(trace.assumptions)}
    )
    ir = get_template(kind).build_ir(formulation.data)
    if side:
        var = VAR_NAMES[kind]
        constraints, bonus = _side_ir(side, var, sense)
        ir = ir.model_copy(update={
            "constraints": list(ir.constraints) + constraints,
            "objective": ir.objective.model_copy(
                update={"quadratic": list(ir.objective.quadratic) + bonus}
            ),
        })
    ir = ir.model_copy(update={
        "provenance": provenance,
        "assumptions": _merge(list(trace.assumptions), list(ir.assumptions)),
    })
    return formulation, validate_ir(ir)


def _generic_ir(
    data: dict[str, Any], side: list[dict[str, Any]], trace: TracedFormulation, provenance: Provenance
) -> tuple[GenericFormulation, IR]:
    names = list(data["names"])
    values = [float(v) for v in data["objective"]]
    var = VAR_NAMES["generic"]
    variables = [
        Variable(name=var(i), meaning=f"choose row {name!r}" if name else f"choose row {i + 2}")
        for i, name in enumerate(names)
    ]
    constraints, bonus = _side_ir(side, var, trace.direction.sense)
    objective = Objective(
        linear=[LinearTerm(var=var(i), coef=v) for i, v in enumerate(values) if v != 0.0],
        quadratic=bonus,
    )
    assumptions = list(trace.assumptions)
    formulation = GenericFormulation(
        kind="generic",
        sense=trace.direction.sense,
        variables=variables,
        objective=objective,
        constraints=constraints,
        decode_spec=GenericDecodeSpec(shape="selection"),
        assumptions=assumptions,
    )
    ir = IR(
        problem_type="generic",
        sense=trace.direction.sense,
        variables=variables,
        objective=objective,
        constraints=constraints,
        decode_spec=DecodeSpec(
            shape="selection",
            labels={"names_by_var": {var(i): name for i, name in enumerate(names)}},
        ),
        assumptions=assumptions,
        provenance=provenance,
    )
    return formulation, validate_ir(ir)


# ---------------------------------------------------------------------------
# what the customer is shown
# ---------------------------------------------------------------------------


def build_review(
    trace: TracedFormulation,
    *,
    prompt_version: str,
    status: str,
    resolved: Optional[ResolvedTrace] = None,
    dataset: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """The deterministic summary a customer checks before confirming: which
    column feeds which field, which row every quoted name was mapped to
    (translations and nicknames flagged), what each side constraint means
    and how many rows it covers, and every requirement that is not in the
    model, with its reason."""
    kind = trace.kind
    bindings = trace.binding_dict()
    columns = {k: v["column"] for k, v in bindings.items() if isinstance(v, dict) and "column" in v}
    figures = {
        k: {"value": v["value"], "quote": v["quote"]}
        for k, v in bindings.items() if isinstance(v, dict) and "value" in v
    }
    var = VAR_NAMES.get(kind)
    entity_mappings = []
    for sc in trace.side_constraints:
        for m in sc.mentions:
            row = resolved.row_of.get(m.entity) if resolved is not None else None
            entity_mappings.append({
                "constraint_id": sc.id,
                "quote": m.quote,
                "entity": m.entity,
                "column": columns.get("name"),
                "row": None if row is None else row + 2,
                "variable": None if (row is None or var is None) else var(row),
                "translated": m.quote.strip().casefold() != m.entity.strip().casefold(),
            })
    constraints = []
    if resolved is not None:
        names = resolved.names
        for entry in resolved.bundle.get("side_constraints") or []:
            rows = list(entry["rows"])
            constraints.append({
                "id": entry["id"],
                "requirement_id": entry["requirement_id"],
                "pattern": entry["pattern"],
                "meaning": PATTERN_MEANINGS[entry["pattern"]],
                "ir_label": entry["label"],
                "n_rows": len(rows),
                "rows": [names[r] for r in rows[:25]] if names else [],
                "always_satisfied": bool(entry["always_satisfied"]),
            })
    # what carries each requirement the model does carry, so a rule the
    # engine only claims to have modelled can be seen for what it is
    modelled = [
        {"requirement_id": r.id, "kind": r.kind, "quote": r.quote, "model_refs": list(r.model_refs)}
        for r in trace.requirements
        if r.status == "modelled"
    ]
    not_modelled = [
        {"requirement_id": r.id, "kind": r.kind, "status": r.status, "quote": r.quote, "reason": r.reason}
        for r in trace.requirements
        if r.status != "modelled"
    ]
    questions = [q.model_dump(mode="json") for q in trace.open_questions]
    return {
        "prompt_version": prompt_version,
        "status": status,
        "base": {"kind": kind, "columns": columns, "figures": figures},
        "entity_mappings": entity_mappings,
        "constraints": constraints,
        "modelled": modelled,
        "not_modelled": not_modelled,
        "questions": questions,
        "blocking_questions": [q for q in questions if q.get("blocking")],
        "notes": list(resolved.notes) if resolved is not None else [],
        "mapping_assumptions": list(resolved.mapping_assumptions) if resolved is not None else [],
        "dataset": dict(dataset or {}),
    }


def trace_scope_warnings(trace: TracedFormulation) -> list[str]:
    """One warning per requirement the model does not carry -- a rule, a
    preference, a second objective, a request QOPT does not act on; only
    background (context) is left to the review -- and per open question
    that did not block: the structured successor of the structured routes'
    TEXT_SCOPE_WARNING."""
    out: list[str] = []
    for r in trace.requirements:
        if r.status == "modelled" or r.kind == "context":
            continue
        why = (r.reason or "").strip() or (
            "waiting for an answer" if r.status == "needs_answer" else "not modelled"
        )
        out.append(f"not in the model ({r.kind} requirement {r.id}): \"{r.quote}\" - {why}")
    for q in trace.open_questions:
        if not q.blocking:
            out.append(f"open question {q.id} for {q.requirement_id} (answered later, not blocking): {q.question}")
    return out


#: Public names for the assisted route (``app/llm/assist_lowering.py``),
#: which resolves and lowers its rules with exactly this code.
side_constraint_label = _label
row_names = _row_names
classify = _classify
resolve_side_constraints = _resolve_side_constraints
side_ir = _side_ir


__all__ = [
    "BUNDLE_VERSION",
    "ResolvedTrace",
    "VAR_NAMES",
    "build_review",
    "classify",
    "lower_bundle",
    "resolve_side_constraints",
    "resolve_trace",
    "row_names",
    "side_constraint_label",
    "side_ir",
    "trace_scope_warnings",
]
