"""Lowering an assisted check into the IR, and what the customer is shown.

The rules a check adds are resolved and lowered by the formulator's own code
(``app/llm/trace_lowering.py``: ``resolve_side_constraints``, ``side_ir``):
a mention resolves to exactly one row by its exact name, arithmetic that can
never hold is refused, and each rule becomes an ordinary IR constraint over
the template's own variables, labelled ``C<n>_<pattern>``.  The compiler
turns it into a penalty with a proven weight like every other constraint;
nothing here sets a weight.

* ``resolve_assist`` -- the rules against the data: resolved entries (plain
  JSON, what a confirmed job is materialised with), notes, and issues in the
  checks' ``[{code, path, message}]`` shape so the repair round can fix them.
* ``lower_assist_bundle`` -- the materialised bundle -> the typed formulation
  and the validated IR: the template's model (or the customer's own generic
  model) plus the rules.  Deterministic, so a job solves exactly the model
  the customer was shown.
* ``build_assist_review`` / ``assist_scope_warnings`` -- the review the
  console renders and the result's warnings.
"""

from __future__ import annotations

import json
import re
from fractions import Fraction
from typing import Any, Optional

from app.errors import DatasetInvalidError, FormulationInvalidError
from app.ir.model import IR, Provenance
from app.ir.validate import validate_ir
from app.llm.assist import AssistCheck, mismatch_ids, mismatch_topics
from app.llm.assist_brief import (
    SCALAR_FIELDS,
    AssistContext,
    fact_for,
    generic_constraint,
    plain,
    resolve_pointer,
    rows_named,
    template_sense,
)
from app.llm.formulator import parse_formulation
from app.llm.trace import PATTERN_MEANINGS
from app.llm.trace_lowering import (
    VAR_NAMES,
    ResolvedTrace,
    resolve_side_constraints,
    side_ir,
)
from app.templates.registry import TEMPLATE_IDS, get_template

ASSIST_BUNDLE_VERSION = 1

Issue = dict[str, str]


# ---------------------------------------------------------------------------
# rules against the data
# ---------------------------------------------------------------------------


def _var_fn(kind: str, variable_names: list[str]) -> Any:
    if kind == "generic":
        return lambda i: variable_names[i]
    return VAR_NAMES[kind]


def resolve_assist(ctx: AssistContext, check: AssistCheck) -> tuple[list[dict[str, Any]], list[str], list[Issue]]:
    """``(entries, notes, issues)``: every rule resolved to its rows, with
    arithmetic the data can never satisfy reported as issues."""
    scs = list(check.side_constraints)
    if not scs:
        return [], [], []
    names = list(ctx.names)
    attrs = ctx.attribute_values

    def rows() -> Any:
        return ({a: attrs[a][i] for a in attrs} for i in range(len(names)))

    resolved = ResolvedTrace(bundle={}, names=names)
    issues: list[Issue] = []
    try:
        entries = resolve_side_constraints(scs, names, rows, resolved)
    except FormulationInvalidError as exc:
        return [], list(resolved.notes), list(exc.errors or [])
    except DatasetInvalidError as exc:  # pragma: no cover - template attributes are always numbers
        return [], list(resolved.notes), [{"code": "COLUMN_NOT_NUMERIC", "path": "side_constraints",
                                           "message": str(exc.detail)}]
    issues.extend(_infeasible_with_data(ctx, entries, {sc.id: sc.coef_column for sc in scs}))
    if ctx.kind == "generic":
        # final labels now, so the review shows the label the IR will carry
        entries = _unique_labels(entries, {str(c.get("label")) for c in ctx.data.get("constraints") or []})
    return entries, list(resolved.notes), issues


def _count_range(e: dict[str, Any]) -> Optional[tuple[int, int]]:
    """The fewest and the most rows of its own a count rule lets the answer
    hold, or None for a rule that counts nothing."""
    n, k, pattern = len(e["rows"]), e.get("k"), e["pattern"]
    if pattern == "at_least_one":
        return 1, n
    if pattern == "not_together":
        return 0, 1
    if k is None:
        return None
    return {"at_least_k": (int(k), n), "at_most_k": (0, int(k)), "exactly_k": (int(k), int(k))}.get(pattern)


def _num(value: Any) -> Fraction:
    """A figure of the data as the decimal the customer wrote (0.1 is 1/10)."""
    return Fraction(repr(float(value)))


def _rule(e: dict[str, Any]) -> str:
    k = e.get("k")
    return f"{e['id']} ({e['pattern']}" + (f", k = {int(k)}" if k is not None else "") + ")"


def _infeasible_with_data(ctx: AssistContext, entries: list[dict[str, Any]],
                          columns: dict[str, Optional[str]]) -> list[Issue]:
    """Rules that, with each other and the template's own limit, leave no
    answer.  Each test is a proof, so a refusal is never false; it is not
    complete, and an answer that breaks a rule is still caught by the solve's
    feasibility audit.  (A row both required and excluded, and a
    not_together over two required rows, are refused by the resolver.)"""
    issues: list[Issue] = []

    def refuse(message: str) -> None:
        issues.append({"code": "INFEASIBLE_WITH_DATA", "path": "side_constraints",
                       "message": message + "; no answer can satisfy both, so mark the rule "
                                            "conflicts_with_data with a finding"})

    n = len(ctx.names)
    forced_on = {r for e in entries if e["pattern"] == "include" for r in e["rows"]}
    forced_off = {r for e in entries if e["pattern"] == "exclude" for r in e["rows"]}
    counts = [(e, bounds) for e in entries if (bounds := _count_range(e)) is not None]
    for e, (lo, hi) in counts:
        rows = set(e["rows"])
        if len(rows & forced_on) > hi:
            refuse(f"{_rule(e)} allows at most {hi} of its rows, but other rules require "
                   f"{len(rows & forced_on)} of them")
        elif len(rows - forced_off) < lo:
            refuse(f"{_rule(e)} needs at least {lo} of its rows, but other rules leave only "
                   f"{len(rows - forced_off)} of them")
    if ctx.kind == "knapsack":
        capacity = _num(ctx.data["capacity"])
        weights = [_num(w) for w in ctx.attribute_values["weight"]]
        base = sum((weights[r] for r in forced_on), Fraction(0))
        if base > capacity:
            refuse(f"the items the rules require ({', '.join(repr(ctx.names[r]) for r in sorted(forced_on))}) "
                   f"weigh {_fmt(base)} together, more than the data's capacity {_fmt(capacity)}")
        else:
            for e, (lo, _hi) in counts:
                rows = set(e["rows"])
                more = lo - len(rows & forced_on)
                free = sorted(weights[r] for r in rows - forced_on - forced_off)
                lightest = base + sum(free[:more], Fraction(0))
                if 0 < more <= len(free) and lightest > capacity:
                    refuse(f"{_rule(e)} needs at least {lo} of its rows; the lightest such choice"
                           + (" with the items other rules require" if forced_on else "")
                           + f" weighs {_fmt(lightest)}, more than the data's capacity {_fmt(capacity)}")
            for e in entries:
                if e["pattern"] != "linear_ge" or columns.get(e["id"]) != "weight" or e.get("rhs") is None:
                    continue
                floor = _num(e["rhs"])
                if floor > capacity:
                    refuse(f"{_rule(e)} asks for a total weight of at least {_fmt(floor)} among its rows, "
                           f"more than the data's capacity {_fmt(capacity)}")
    if ctx.kind == "portfolio":
        k = int(ctx.data["budget_k"])
        if len(forced_on) > k:
            refuse(f"the rules require {len(forced_on)} assets, but the data holds exactly budget_k = {k}")
        if n - len(forced_off) < k:
            refuse(f"the rules exclude {len(forced_off)} of {n} assets, leaving fewer than budget_k = {k}")
        for e, (lo, hi) in counts:
            # exactly k assets are held: those of the rule's rows, and the rest from outside them
            rows = set(e["rows"])
            outside_can = n - len(rows) - len(forced_off - rows)
            outside_must = len(forced_on - rows)
            if max(lo, k - outside_can) > min(hi, k - outside_must):
                refuse(f"{_rule(e)} over {len(rows)} of the {n} assets cannot hold while the data holds "
                       f"exactly budget_k = {k}" + (" and the other rules require or exclude assets"
                                                    if forced_on or forced_off else ""))
    return issues


def _fmt(value: Fraction) -> str:
    return f"{float(value):g}"


# ---------------------------------------------------------------------------
# bundle -> IR
# ---------------------------------------------------------------------------


def build_assist_bundle(ctx: AssistContext, entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Plain JSON: what a confirmed job is materialised with."""
    return {
        "assist_bundle": ASSIST_BUNDLE_VERSION,
        "kind": ctx.kind,
        "data": ctx.data,
        "data_sha256": ctx.data_sha256,
        "side_constraints": list(entries),
    }


def _unique_labels(entries: list[dict[str, Any]], taken: set[str]) -> list[dict[str, Any]]:
    """A rule's label never collides with a constraint the model already
    has (a custom model may use any label); the suffix is deterministic."""
    out = []
    for e in entries:
        label = str(e["label"])
        candidate = label
        n = 2
        while candidate in taken:
            candidate = f"{label}_added" if n == 2 else f"{label}_added{n}"
            n += 1
        taken.add(candidate)
        out.append({**e, "label": candidate} if candidate != label else e)
    return out


def lower_assist_bundle(bundle: dict[str, Any], *, prompt_version: str) -> tuple[Any, IR]:
    """``(typed formulation, validated IR)``: the chosen model plus the rules."""
    kind = str(bundle.get("kind"))
    if bundle.get("assist_bundle") != ASSIST_BUNDLE_VERSION:
        raise FormulationInvalidError(
            "the built model does not belong to this check; run the check again",
            stage="formulating",
            errors=[{"code": "ASSIST_BUNDLE", "path": "(root)", "message": "bundle version does not match"}],
        )
    data = bundle["data"]
    entries = list(bundle.get("side_constraints") or [])
    added = bool(entries)
    provenance = (Provenance(source="llm", prompt_version=prompt_version) if added
                  else Provenance(source="template", prompt_version=None))
    if kind in TEMPLATE_IDS:
        formulation = parse_formulation({"kind": kind, "data": data, "assumptions": []})
        ir = get_template(kind).build_ir(formulation.data)
        var = VAR_NAMES.get(kind)
    else:
        body = dict(data)
        body.setdefault("kind", "generic")
        formulation = parse_formulation(body)
        ir = formulation.to_ir(provenance.source, provenance.prompt_version)
        var = _var_fn("generic", [v.name for v in formulation.variables])
    if entries:
        if var is None:  # pragma: no cover - the checks refuse rules on these kinds
            raise FormulationInvalidError(
                f"rules cannot be added to a {kind} model", stage="formulating",
                errors=[{"code": "PATTERN_NOT_SUPPORTED", "path": "side_constraints",
                         "message": f"{kind} takes no added rules"}],
            )
        entries = _unique_labels(entries, {c.label for c in ir.constraints})
        constraints, _bonus = side_ir(entries, var, template_sense(kind, data))
        ir = ir.model_copy(update={"constraints": list(ir.constraints) + constraints})
    ir = ir.model_copy(update={"provenance": provenance})
    return formulation, validate_ir(ir)


# ---------------------------------------------------------------------------
# what the customer is shown
# ---------------------------------------------------------------------------


def _requirement_quotes(check: AssistCheck) -> dict[str, str]:
    return {r.id: r.quote for r in check.requirements}


def build_assist_review(
    ctx: AssistContext,
    check: AssistCheck,
    *,
    prompt_version: str,
    status: str,
    entries: Optional[list[dict[str, Any]]] = None,
    notes: Optional[list[str]] = None,
    data_source: Optional[dict[str, Any]] = None,
    acknowledged: Optional[bool] = None,
) -> dict[str, Any]:
    """The deterministic summary the customer reads before solving: what the
    model already does, the rules added and the rows each covers, every
    disagreement between the text and the data (both ways, with the data's
    value as the server reads it), what is not added and why, and the
    questions.  Each finding and question says whether it is one of the
    mismatches to acknowledge (``mismatch``) or only a note."""
    quotes = _requirement_quotes(check)
    counted = mismatch_ids(check, facts=ctx.facts)
    var = _var_fn(ctx.kind, ctx.variable_names) if (ctx.kind in VAR_NAMES or ctx.kind == "generic") else None
    names = ctx.names
    added = []
    for e in entries or []:
        rows = list(e["rows"])
        added.append({
            "id": e["id"],
            "requirement_id": e["requirement_id"],
            "quote": quotes.get(e["requirement_id"]),
            "pattern": e["pattern"],
            "meaning": PATTERN_MEANINGS[e["pattern"]],
            "ir_label": e["label"],
            "n_rows": len(rows),
            "rows": [names[r] for r in rows[:25]],
            "k": e.get("k"),
            "rhs": e.get("rhs"),
            "coef_column": next((sc.coef_column for sc in check.side_constraints if sc.id == e["id"]), None),
            "always_satisfied": bool(e["always_satisfied"]),
        })
    entity_mappings = []
    for sc in check.side_constraints:
        for m in sc.mentions:
            hits = ctx.rows_by_name.get(m.entity) or []
            row = hits[0] if len(hits) == 1 else None
            entity_mappings.append({
                "constraint_id": sc.id,
                "quote": m.quote,
                "entity": m.entity,
                "variable": None if (row is None or var is None) else var(row),
                "translated": m.quote.strip().casefold() != m.entity.strip().casefold(),
            })
    by_requirement: dict[str, list[dict[str, Any]]] = {}
    data_vs_text = []
    for f in check.data_findings:
        value = resolve_pointer(ctx, f.data.field, f.data.entity)
        item = {
            "id": f.id,
            "issue": f.issue,
            "field": f.data.field,
            "entity": f.data.entity,
            "value": value,
            "fact": fact_for(ctx, f.data.field, f.data.entity),
            "requirement_id": f.requirement_id,
            "note": f.note,
            "mismatch": f.id in counted,
        }
        data_vs_text.append(item)
        if f.requirement_id:
            by_requirement.setdefault(f.requirement_id, []).append(
                {"field": f.data.field, "entity": f.data.entity, "value": value}
            )
    in_model, text_vs_data, not_added, background = [], [], [], []
    for r in check.requirements:
        if r.status == "in_model":
            in_model.append({"requirement_id": r.id, "kind": r.kind, "quote": r.quote,
                             "model_refs": list(r.model_refs),
                             "carried_by": [_carried_by(ctx, ref, r.quote) for ref in r.model_refs]})
        elif r.status in ("conflicts_with_data", "missing_from_data", "needs_answer"):
            text_vs_data.append({"requirement_id": r.id, "kind": r.kind, "status": r.status,
                                 "quote": r.quote, "reason": r.reason, "data": by_requirement.get(r.id, [])})
        elif r.status == "not_added":
            target = background if r.kind == "context" else not_added
            target.append({"requirement_id": r.id, "kind": r.kind, "quote": r.quote, "reason": r.reason})
    review: dict[str, Any] = {
        "prompt_version": prompt_version,
        "kind": ctx.kind,
        "status": status,
        # what the model optimises, in the server's words (AF-7): the customer
        # compares it with their own sentence
        "optimises": {"direction": template_sense(ctx.kind, ctx.data), "what": ctx.info.objective},
        "data": {"sha256": ctx.data_sha256, **(data_source or {})},
        "added": added,
        "entity_mappings": entity_mappings,
        "in_model": in_model,
        "text_vs_data": text_vs_data,
        "data_vs_text": data_vs_text,
        "not_added": not_added,
        "background": background,
        "questions": [{**q.model_dump(mode="json"), "mismatch": q.id in counted} for q in check.questions],
        "restatement": check.restatement,
        "notes": list(notes or []),
        "mismatch_count": mismatch_topics(check, facts=ctx.facts),
    }
    if acknowledged is not None:
        review["acknowledged"] = bool(acknowledged)
    return review


def _carried_by(ctx: AssistContext, ref: str, quote: str) -> dict[str, Any]:
    """What a model_ref is, in the server's words, with the data's value
    where there is one: what the customer checks an in_model claim against."""
    if ref == "objective":
        return {"ref": ref, "what": f"the objective: {ctx.info.objective}"}
    field_name = ref[len("base."):] if ref.startswith("base.") else ref
    if field_name.startswith("constraint:"):
        label = field_name[len("constraint:"):]
        return {"ref": ref, "what": f"your model's constraint {label}", "value": generic_constraint(ctx, label)}
    out: dict[str, Any] = {"ref": ref, "what": ctx.info.fields.get(field_name, field_name)}
    if field_name in SCALAR_FIELDS[ctx.kind]:
        out["value"] = plain(ctx.data.get(field_name))
    elif ctx.kind == "scheduling" and field_name == "allowed_slots":
        named = sorted(rows_named(ctx, quote))[:10]
        if named:
            out["value"] = {name: resolve_pointer(ctx, field_name, name) for name in named}
    return out


def _shown(field_name: str, value: Any) -> str:
    """The server's value in a warning line; '' when it would add nothing."""
    value = plain(value)
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, (int, float, str)):
        return f" = {value}"
    if isinstance(value, list):
        text = json.dumps(value, ensure_ascii=False)
        return f" = {text}" if len(text) <= 120 else ""
    if isinstance(value, dict) and set(value) != {field_name}:  # {"items": 6} says no more than the name
        parts = [f"{k} {v}" for k, v in value.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if parts and len(parts) == len(value) <= 4:
            return f" ({', '.join(parts)})"
    return ""


def _where(field_name: str, entity: Optional[str]) -> str:
    return field_name + (f" of {entity!r}" if entity else "")


def assist_scope_warnings(check: AssistCheck, ctx: AssistContext) -> list[str]:
    """One warning per mismatch the customer was shown before solving: every
    disagreement between the text and the data, every requirement not in the
    model, every question about one of them.  The assisted route's successor
    of TEXT_SCOPE_WARNING (background and the notes are left to the review)."""
    counted = mismatch_ids(check, facts=ctx.facts)
    out: list[str] = []
    for r in check.requirements:
        why = (r.reason or "").strip().rstrip(".")
        if r.status == "conflicts_with_data":
            # the data's side in the server's words (AF-4), whatever the reason says
            held = "".join(
                f"; the data holds {_where(f.data.field, f.data.entity)}"
                + (_shown(f.data.field, resolve_pointer(ctx, f.data.field, f.data.entity)) or " as the review shows")
                for f in check.data_findings if f.requirement_id == r.id and f.issue == "contradicts_text"
            )
            out.append(f"the text and the data disagree ({r.kind} requirement {r.id}): \"{r.quote}\" - "
                       f"{why or 'the data holds something else'}{held}; the model uses the data")
        elif r.status == "missing_from_data":
            out.append(f"not in the data ({r.kind} requirement {r.id}): \"{r.quote}\" - {why or 'the data has no such thing'}")
        elif r.status == "needs_answer":
            out.append(f"waiting for an answer ({r.kind} requirement {r.id}): \"{r.quote}\" - "
                       f"{why or 'the meaning is unclear'}; not in the model")
        elif r.status == "not_added" and r.kind != "context":
            out.append(f"not in the model ({r.kind} requirement {r.id}): \"{r.quote}\" - {why or 'not added'}")
    for f in check.data_findings:
        if f.issue != "not_in_text" or f.id not in counted:
            continue
        shown = _shown(f.data.field, resolve_pointer(ctx, f.data.field, f.data.entity))
        fact = fact_for(ctx, f.data.field, f.data.entity) if not shown and f.data.entity is None else None
        out.append(f"the data sets {_where(f.data.field, f.data.entity)}{shown}"
                   + (f" ({fact})" if fact else "") + f", which the text does not state: {f.note}")
    for q in check.questions:
        if q.id in counted:
            out.append(f"open question {q.id} for {q.requirement_id}: {q.question}")
    return out


__all__ = [
    "ASSIST_BUNDLE_VERSION",
    "assist_scope_warnings",
    "build_assist_bundle",
    "build_assist_review",
    "lower_assist_bundle",
    "resolve_assist",
]
