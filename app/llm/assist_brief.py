"""What the assisted check (ASSIST_V1) reads the customer's data through.

On the assisted route the customer has already chosen the template and
supplied the data (inline, or built from an uploaded dataset with their own
column mapping).  The language model reads their words against that data;
this module is everything it is shown about the data, and everything the
server checks its answer against:

* ``KIND_INFO`` -- per template: what it optimises, the fields its data
  carries (``base.<field>``), which of them the model already enforces as a
  rule, the attributes a linear rule may sum, and the patterns that can be
  added to it.  Static, so the prompt's catalogue is rendered from it and
  cached.
* ``build_assist_context`` -- for one request: the canonical data, a
  deterministic and bounded ``<data_brief>``, an entity index of the row
  names, the data facts the model must account for, the numbers prose may
  use, and the two hashes that bind a confirmation to this text and this
  data.
* ``resolve_pointer`` -- the value behind a finding's ``{field, entity}``.
  The model never types a value from the data; the server shows it.

Everything rendered here is deterministic for the same text and data, so
the check re-run at ``POST /v1/jobs`` (no model call) sees exactly what the
model saw.  A change to what is rendered is a prompt-version change
(see ``ASSIST_PROMPT_VERSION`` for when the version is bumped).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Optional

from app.datasets.entities import EntityIndex, build_entity_index, cell_text
from app.llm.trace import K_PATTERNS, LINEAR_PATTERNS, SELECTION_PATTERNS
from app.llm.trace_checks import canonical_text, numbers_in
from app.templates.registry import TEMPLATE_IDS, TEMPLATE_SENSES

#: Rows listed in ``<data_brief>``; names past the cap are still checked
#: against the full list (the entity index holds every row).
ROWS_SHOWN = 200
#: A TSP distance matrix is shown in full up to this many cities.
MATRIX_SHOWN = 20
#: Edges (max-cut) and conflict pairs (scheduling) listed.
PAIRS_SHOWN = 400
#: Constraints of a custom model listed (and therefore citable).
CONSTRAINTS_SHOWN = 100
#: Terms listed per custom constraint, and objective terms listed.
TERMS_SHOWN = 20
OBJECTIVE_TERMS_SHOWN = 200
#: Distinct names the entity index tracks: every row of the largest
#: selection model this deployment can solve.
MIN_TRACK_CAP = 10_001

#: The kinds the assisted route serves: every template, and a custom model.
ASSIST_KINDS: tuple[str, ...] = tuple(TEMPLATE_IDS) + ("generic",)

#: The rules that can be added.  ``pair_bonus`` changes the objective rather
#: than adding a rule, and template data carries no category column to
#: group rows by, so neither is offered here.
ASSIST_PATTERNS: tuple[str, ...] = SELECTION_PATTERNS + LINEAR_PATTERNS


@dataclass(frozen=True)
class KindInfo:
    kind: str
    #: what the template optimises, one line
    summary: str
    #: what one row is ("item"); the entity index column has this name
    entity: str
    #: the data field whose rows are the entities
    rows_field: str
    #: field -> what it is, in the words the catalogue uses
    fields: dict[str, str]
    #: base.<field> refs that enforce a hard rule
    enforcing: tuple[str, ...]
    #: base.<field> refs that only penalise (a soft rule), never enforce
    soft: tuple[str, ...]
    #: numeric per-row attributes a linear rule may sum (coef_column)
    attributes: tuple[str, ...]
    #: patterns that can be added to this template
    patterns: tuple[str, ...]
    #: what the template already enforces, in plain words
    enforces: str
    #: what "chosen" means for a row, for the rules
    chosen: str = ""
    #: what the objective adds up, in plain words: the server's own line on
    #: what is optimised, shown beside the customer's sentence (audit AF-7)
    objective: str = ""
    #: base.<field> refs the objective uses as a figure (portfolio's
    #: risk_aversion): a sentence that sets one is kind objective, in_model,
    #: citing it; nothing enforces it
    tunes: tuple[str, ...] = ()


KIND_INFO: dict[str, KindInfo] = {
    "tsp": KindInfo(
        kind="tsp",
        summary="a closed route through every city, as short as possible",
        entity="city",
        rows_field="cities",
        fields={
            "cities": "the cities; the route visits each exactly once and returns to its start",
            "distance_matrix": "the distance from each city to each other city (the objective sums them)",
        },
        enforcing=("base.cities",),
        soft=(),
        attributes=(),
        patterns=(),
        enforces="every city is visited exactly once, in one closed route",
        objective="the total distance of the closed route",
    ),
    "knapsack": KindInfo(
        kind="knapsack",
        summary="a subset of items with the largest total value, within one capacity",
        entity="item",
        rows_field="items",
        fields={
            "items": "the items; each is taken whole or left",
            "weight": "each item's weight",
            "value": "each item's value (the objective sums the chosen items' values)",
            "capacity": "the limit the total weight of the chosen items must stay within",
        },
        enforcing=("base.capacity",),
        soft=(),
        attributes=("weight", "value"),
        patterns=ASSIST_PATTERNS,
        enforces="the total weight of the chosen items is at most the capacity",
        chosen="an item is chosen when it is taken",
        objective="the total value of the items taken",
    ),
    "maxcut": KindInfo(
        kind="maxcut",
        summary="split the nodes into two groups, maximising the weight of the links between them",
        entity="node",
        rows_field="nodes",
        fields={
            "nodes": "the nodes; each ends up in group A or group B",
            "edges": "the links between nodes, with their weights (the objective sums the cut ones)",
        },
        enforcing=("base.nodes",),
        soft=(),
        attributes=(),
        patterns=(),
        enforces="every node is in exactly one of the two groups; group sizes are not limited",
        objective="the total weight of the links between the two groups",
    ),
    "portfolio": KindInfo(
        kind="portfolio",
        summary="choose exactly budget_k assets, balancing expected return against risk",
        entity="asset",
        rows_field="assets",
        fields={
            "assets": "the assets; each is held or not",
            "expected_return": "each asset's expected return",
            "covariance": "the covariance matrix of the assets' returns (the risk)",
            "budget_k": "how many assets are held, exactly",
            "risk_aversion": "how much risk counts against return in the objective",
        },
        enforcing=("base.budget_k",),
        soft=(),
        attributes=("expected_return",),
        patterns=ASSIST_PATTERNS,
        enforces="exactly budget_k assets are held",
        chosen="an asset is chosen when it is held",
        objective="the expected return of the assets held, minus risk_aversion times their variance (the risk)",
        tunes=("base.risk_aversion",),
    ),
    "scheduling": KindInfo(
        kind="scheduling",
        summary="put every task into one allowed slot, avoiding conflicting pairs",
        entity="task",
        rows_field="tasks",
        fields={
            "tasks": "the tasks; each goes into exactly one slot",
            "n_slots": "the number of slots, numbered from 0",
            "allowed_slots": "the slots each task may use",
            "conflicts": "pairs of tasks that should not share a slot (penalised, not forbidden)",
        },
        enforcing=("base.tasks", "base.n_slots", "base.allowed_slots"),
        soft=("base.conflicts",),
        attributes=(),
        patterns=(),
        enforces="every task is in exactly one of its allowed slots; a conflicting pair in one "
                 "slot is penalised, not forbidden",
        objective="the number of conflicting pairs that share a slot; among equal counts, earlier slots",
    ),
    "generic": KindInfo(
        kind="generic",
        summary="the customer's own model: yes/no variables, an objective and constraints",
        entity="variable",
        rows_field="variables",
        fields={
            "sense": "whether the objective is minimised or maximised",
            "variables": "the yes/no variables, with what each means",
            "integer_variables": "the bounded whole-number quantities, with their bounds",
            "objective": "the objective's terms (a coefficient per variable)",
            "constraints": "the customer's own constraints, by label (cite one as base.constraint:<label>)",
        },
        enforcing=(),  # every base.constraint:<label> enforces; added per request
        soft=(),
        attributes=(),
        patterns=SELECTION_PATTERNS,
        enforces="every constraint the customer built",
        chosen="a variable is chosen when it is 1",
        objective="the model's own objective, with the coefficients it was built with",
    ),
}
assert tuple(KIND_INFO) == ASSIST_KINDS


def fields_of(kind: str) -> tuple[str, ...]:
    return tuple(KIND_INFO[kind].fields)


#: fields whose finding names a row (``data.entity``); every other field is
#: a single figure or the whole of something and takes ``entity: null``
ENTITY_FIELDS: dict[str, tuple[str, ...]] = {
    "tsp": ("cities", "distance_matrix"),
    "knapsack": ("items", "weight", "value"),
    "maxcut": ("nodes", "edges"),
    "portfolio": ("assets", "expected_return", "covariance"),
    "scheduling": ("tasks", "allowed_slots", "conflicts"),
    "generic": ("variables", "integer_variables", "objective", "constraints"),
}
#: fields holding one number (a figure the text can agree or disagree with)
SCALAR_FIELDS: dict[str, tuple[str, ...]] = {
    "tsp": (),
    "knapsack": ("capacity",),
    "maxcut": (),
    "portfolio": ("budget_k", "risk_aversion"),
    "scheduling": ("n_slots",),
    "generic": (),
}
#: patterns whose ``k`` must be a count of rows (for the arithmetic checks)
COUNT_PATTERNS: tuple[str, ...] = K_PATTERNS


# ---------------------------------------------------------------------------
# the context
# ---------------------------------------------------------------------------


@dataclass
class AssistContext:
    """Everything the assisted check reads, built once per request."""

    kind: str
    #: the customer's text, as quotes are matched against it
    text: str
    #: the canonical data (the validated model, as JSON)
    data: dict[str, Any]
    #: ``<data_brief>``
    brief: str
    #: the entity names, in row order (the variables' order)
    names: list[str]
    #: name -> row indices (a name used twice is ambiguous)
    rows_by_name: dict[str, list[int]]
    #: the index ``<entity_index>`` renders and mentions are checked against
    index: EntityIndex
    #: per-row numeric attributes, for linear rules
    attribute_values: dict[str, list[float]]
    #: base.<...> ref -> what it is
    base_refs: dict[str, str]
    #: refs that enforce a hard rule
    enforcing: set[str]
    #: refs that only penalise
    soft: set[str]
    #: data facts the answer must account for: key -> ("field", entity|None, what)
    mandatory: dict[str, tuple[str, Optional[str], str]]
    #: numbers prose may write: the text's, the brief's and the names'
    allowed_numbers: set[Fraction]
    data_sha256: str
    text_sha256: str
    #: generic only: the integer variables' names (never a rule's row)
    integer_names: set[str] = field(default_factory=set)
    #: generic only: the variables' names in order (the IR's own names)
    variable_names: list[str] = field(default_factory=list)
    #: the rendered constraint labels a finding or ref may name (generic)
    constraint_labels: list[str] = field(default_factory=list)

    @property
    def info(self) -> KindInfo:
        return KIND_INFO[self.kind]

    @property
    def columns(self) -> list[str]:
        """The entity index's columns (``render_entity_index`` reads them)."""
        return [self.info.entity]

    @property
    def n_rows(self) -> int:
        return len(self.names)

    @property
    def facts(self) -> frozenset[tuple[str, Optional[str]]]:
        """Where each data fact is: the ``(field, entity)`` a finding that
        reports it points at, exactly as ``<template>`` lists it."""
        return frozenset((fld, entity) for fld, entity, _what in self.mandatory.values())


def canonical_json(value: Any) -> str:
    """The one serialisation hashes are taken over."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def data_sha256(kind: str, data: dict[str, Any]) -> str:
    body = {"kind": kind, "data": data}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(canonical_text(text).encode("utf-8")).hexdigest()


def plain(value: Any) -> Any:
    """Whole numbers as the customer wrote them (100, not 100.0)."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return int(value)
    if isinstance(value, list):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    return value


def _json(value: Any) -> str:
    """Data as JSON, with ``<`` escaped so no cell can close a tag."""
    return json.dumps(plain(value), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")


def _num(value: Any) -> str:
    return _json(value)


def build_assist_context(kind: str, data: dict[str, Any], text: str) -> AssistContext:
    """``data`` is the canonical data: the validated template data model's
    JSON (``data.model_dump(mode="json")``), or for ``generic`` the validated
    ``GenericFormulation``'s JSON."""
    if kind not in KIND_INFO:
        raise ValueError(f"unknown assisted kind {kind!r}")
    builder = _BUILDERS[kind]
    parts = builder(data)
    names: list[str] = parts["names"]
    rows_by_name: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        rows_by_name.setdefault(name, []).append(i)
    info = KIND_INFO[kind]
    index = build_entity_index(
        ({info.entity: name} for name in names),
        [info.entity],
        track_cap=max(MIN_TRACK_CAP, len(names) + 1),
        max_rows=len(names) + 1,
    )
    canon = canonical_text(text)
    brief = "\n".join(parts["brief"])
    allowed = set(numbers_in(canon)) | set(numbers_in(brief))
    for name in names:
        allowed |= numbers_in(name)
    base_refs = {f"base.{f}": meaning for f, meaning in info.fields.items()}
    enforcing = set(info.enforcing)
    for label in parts.get("constraint_labels", []):
        ref = f"base.constraint:{label}"
        base_refs[ref] = "the constraint " + label
        enforcing.add(ref)
    return AssistContext(
        kind=kind,
        text=canon,
        data=data,
        brief=brief,
        names=names,
        rows_by_name=rows_by_name,
        index=index,
        attribute_values=parts.get("attributes", {}),
        base_refs=base_refs,
        enforcing=enforcing,
        soft=set(info.soft),
        mandatory=parts.get("mandatory", {}),
        allowed_numbers=allowed,
        data_sha256=data_sha256(kind, data),
        text_sha256=text_sha256(text),
        integer_names=set(parts.get("integer_names", set())),
        variable_names=list(parts.get("variable_names", [])),
        constraint_labels=list(parts.get("constraint_labels", [])),
    )


# ---------------------------------------------------------------------------
# per template: names, brief lines, attributes, mandatory facts
# ---------------------------------------------------------------------------


def _rows_block(label: str, rows: list[Any], columns: str) -> list[str]:
    shown = rows[:ROWS_SHOWN]
    head = f"{label} ({len(rows)}"
    head += f", the first {len(shown)} shown" if len(shown) < len(rows) else ""
    head += f"; {columns}):"
    lines = [head]
    lines.extend(_json(r) for r in shown)
    if len(shown) < len(rows):
        lines.append(f"... {len(rows) - len(shown)} more not shown; names are checked against the full list")
    return lines


def _knapsack(data: dict[str, Any]) -> dict[str, Any]:
    items = list(data["items"])
    names = [cell_text(it["name"]) for it in items]
    lines = [f"capacity: {_num(data['capacity'])}"]
    lines += _rows_block("items", [{"name": n, "weight": it["weight"], "value": it["value"]}
                                   for n, it in zip(names, items)], "name, weight, value")
    return {
        "names": names,
        "brief": lines,
        "attributes": {
            "weight": [float(it["weight"]) for it in items],
            "value": [float(it["value"]) for it in items],
        },
        "mandatory": {"capacity": ("capacity", None, "the capacity")},
    }


def _portfolio(data: dict[str, Any]) -> dict[str, Any]:
    assets = list(data["assets"])
    names = [cell_text(a["name"]) for a in assets]
    cov = data["covariance"]
    n = len(assets)
    diag = [cov[i][i] for i in range(n)]
    lines = [
        f"budget_k: {_num(data['budget_k'])}",
        f"risk_aversion: {_num(data['risk_aversion'])}",
    ]
    lines += _rows_block("assets", [{"name": nm, "expected_return": a["expected_return"]}
                                    for nm, a in zip(names, assets)], "name, expected_return")
    lines.append(
        f"covariance: a {n} x {n} matrix; variances (its diagonal) from {_num(min(diag))} to {_num(max(diag))}"
    )
    return {
        "names": names,
        "brief": lines,
        "attributes": {"expected_return": [float(a["expected_return"]) for a in assets]},
        "mandatory": {
            "budget_k": ("budget_k", None, "budget_k, the number of assets held"),
            "risk_aversion": ("risk_aversion", None, "risk_aversion"),
        },
    }


def _tsp(data: dict[str, Any]) -> dict[str, Any]:
    names = [cell_text(c) for c in data["cities"]]
    matrix = data["distance_matrix"]
    n = len(names)
    lines = _rows_block("cities", names, "names")
    off = [matrix[i][j] for i in range(n) for j in range(n) if i != j]
    symmetric = all(matrix[i][j] == matrix[j][i] for i in range(n) for j in range(i + 1, n))
    if n <= MATRIX_SHOWN:
        lines.append(f"distance_matrix (row = from, column = to, in the cities' order; "
                     f"{'symmetric' if symmetric else 'not symmetric'}):")
        lines.extend(_json(row) for row in matrix)
    else:
        lines.append(
            f"distance_matrix: {n} x {n}, {'symmetric' if symmetric else 'not symmetric'}; distances "
            f"between different cities from {_num(min(off))} to {_num(max(off))} (not listed)"
        )
    lines.append("route: closed; it comes back to the city it starts from")
    return {
        "names": names,
        "brief": lines,
        "mandatory": {"closed_route": ("cities", None, "a closed route, one that comes back to the city it starts from")},
    }


def _maxcut(data: dict[str, Any]) -> dict[str, Any]:
    names = [cell_text(n) for n in data["nodes"]]
    edges = list(data["edges"])
    lines = _rows_block("nodes", names, "names")
    shown = edges[:PAIRS_SHOWN]
    lines.append(f"edges ({len(edges)}{', the first ' + str(len(shown)) + ' shown' if len(shown) < len(edges) else ''}"
                 "; [u, v, weight]):")
    lines.extend(_json([e["u"], e["v"], e.get("weight", 1.0)]) for e in shown)
    if len(shown) < len(edges):
        lines.append(f"... {len(edges) - len(shown)} more edges not shown")
    return {"names": names, "brief": lines, "mandatory": {}}


def _scheduling(data: dict[str, Any]) -> dict[str, Any]:
    tasks = list(data["tasks"])
    names = [cell_text(t["name"]) for t in tasks]
    n_slots = int(data["n_slots"])
    conflicts = list(data.get("conflicts") or [])
    lines = [f"n_slots: {_num(n_slots)} (slots 0 to {n_slots - 1})"]
    lines += _rows_block("tasks", [{"name": nm, "allowed_slots": t["allowed_slots"]}
                                   for nm, t in zip(names, tasks)], "name, allowed_slots")
    shown = conflicts[:PAIRS_SHOWN]
    lines.append(f"conflicts ({len(conflicts)}{', the first ' + str(len(shown)) + ' shown' if len(shown) < len(conflicts) else ''}"
                 "; pairs that should not share a slot, penalised not forbidden):")
    lines.extend(_json(pair) for pair in shown)
    if len(shown) < len(conflicts):
        lines.append(f"... {len(conflicts) - len(shown)} more conflicts not shown")
    mandatory: dict[str, tuple[str, Optional[str], str]] = {
        "n_slots": ("n_slots", None, "n_slots, the number of slots"),
    }
    full = set(range(n_slots))
    if any(set(t["allowed_slots"]) != full for t in tasks):
        mandatory["allowed_slots"] = ("allowed_slots", None, "the tasks' allowed slots, which restrict some tasks")
    if conflicts:
        mandatory["conflicts"] = ("conflicts", None, "the conflicting pairs")
    return {"names": names, "brief": lines, "mandatory": mandatory}


def _constraint_view(c: dict[str, Any]) -> dict[str, Any]:
    view: dict[str, Any] = {"label": c.get("label"), "type": c.get("type")}
    terms = c.get("terms") or []
    if terms:
        view["terms"] = [[t["var"], t["coef"]] for t in terms[:TERMS_SHOWN]]
        if len(terms) > TERMS_SHOWN:
            view["more_terms"] = len(terms) - TERMS_SHOWN
    group = c.get("group") or []
    if group:
        view["group"] = list(group[:TERMS_SHOWN])
        if len(group) > TERMS_SHOWN:
            view["more_in_group"] = len(group) - TERMS_SHOWN
    for key in ("rhs", "k"):
        if c.get(key) is not None:
            view[key] = c[key]
    return view


def _generic(data: dict[str, Any]) -> dict[str, Any]:
    variables = list(data.get("variables") or [])
    integers = list(data.get("integer_variables") or [])
    constraints = list(data.get("constraints") or [])
    objective = data.get("objective") or {}
    names = [cell_text(v["name"]) for v in variables]
    lines = [f"sense: {data.get('sense')}"]
    lines += _rows_block("variables (yes/no)", [{"name": v["name"], "meaning": v.get("meaning", "")}
                                                for v in variables], "name, meaning")
    if integers:
        lines += _rows_block("integer_variables", [
            {"name": v["name"], "meaning": v.get("meaning", ""), "lower": v["lower"], "upper": v["upper"]}
            for v in integers
        ], "name, meaning, lower, upper")
    linear = list(objective.get("linear") or [])
    quadratic = list(objective.get("quadratic") or [])
    shown = linear[:OBJECTIVE_TERMS_SHOWN]
    lines.append(f"objective: {len(linear)} linear term(s){', the first ' + str(len(shown)) + ' shown' if len(shown) < len(linear) else ''}"
                 f", {len(quadratic)} quadratic term(s), constant {_num(objective.get('constant', 0.0))}")
    if shown:
        lines.append(_json([[t["var"], t["coef"]] for t in shown]))
    shown_c = constraints[:CONSTRAINTS_SHOWN]
    lines.append(f"constraints ({len(constraints)}{', the first ' + str(len(shown_c)) + ' shown' if len(shown_c) < len(constraints) else ''}):")
    lines.extend(_json(_constraint_view(c)) for c in shown_c)
    labels = [str(c.get("label")) for c in shown_c]
    mandatory = {
        f"constraint:{label}": ("constraints", label, f"the constraint {label}") for label in labels
    }
    return {
        "names": names,
        "brief": lines,
        "mandatory": mandatory,
        "integer_names": {str(v["name"]) for v in integers},
        "variable_names": [str(v["name"]) for v in variables],
        "constraint_labels": labels,
    }


_BUILDERS = {
    "tsp": _tsp,
    "knapsack": _knapsack,
    "maxcut": _maxcut,
    "portfolio": _portfolio,
    "scheduling": _scheduling,
    "generic": _generic,
}
assert tuple(_BUILDERS) == ASSIST_KINDS


# ---------------------------------------------------------------------------
# the value behind a finding
# ---------------------------------------------------------------------------


def _column(ctx: AssistContext, attr: str) -> dict[str, Any]:
    """A per-row attribute as a whole: its range over every row."""
    values = ctx.attribute_values.get(attr) or []
    return {"rows": len(values), "min": min(values), "max": max(values)} if values else {"rows": 0}


def _row(ctx: AssistContext, entity: Optional[str]) -> Optional[int]:
    if entity is None:
        return None
    hits = ctx.rows_by_name.get(cell_text(entity))
    return hits[0] if hits and len(hits) == 1 else None


def resolve_pointer(ctx: AssistContext, field_name: str, entity: Optional[str]) -> Any:
    """The data behind ``{field, entity}`` as JSON, for the review; None when
    it does not resolve (the checks refuse such a pointer)."""
    d = ctx.data
    kind = ctx.kind
    if field_name in SCALAR_FIELDS[kind]:
        return d.get(field_name)
    i = _row(ctx, entity)
    if kind == "knapsack":
        if i is None:
            if entity is not None:
                return None
            return {"items": len(d["items"])} if field_name == "items" else _column(ctx, field_name)
        item = d["items"][i]
        return item if field_name == "items" else item.get(field_name)
    if kind == "portfolio":
        if field_name == "covariance":
            if i is None:
                n = len(d["assets"])
                return {"shape": [n, n]} if entity is None else None
            return {"variance": d["covariance"][i][i]}
        if i is None:
            if entity is not None:
                return None
            return {"assets": len(d["assets"])} if field_name == "assets" else _column(ctx, field_name)
        asset = d["assets"][i]
        return asset if field_name == "assets" else asset.get(field_name)
    if kind == "tsp":
        if field_name == "cities":
            return ctx.names[i] if i is not None else ({"cities": len(ctx.names)} if entity is None else None)
        if i is None:
            n = len(ctx.names)
            return {"shape": [n, n]} if entity is None else None
        return dict(zip(ctx.names, d["distance_matrix"][i]))
    if kind == "maxcut":
        if field_name == "nodes":
            return ctx.names[i] if i is not None else ({"nodes": len(ctx.names)} if entity is None else None)
        if i is None:
            return {"edges": len(d["edges"])} if entity is None else None
        name = ctx.names[i]
        return [[e["u"], e["v"], e.get("weight", 1.0)] for e in d["edges"] if name in (e["u"], e["v"])][:TERMS_SHOWN]
    if kind == "scheduling":
        if field_name == "conflicts":
            if i is None:
                return {"conflicts": len(d.get("conflicts") or [])} if entity is None else None
            name = ctx.names[i]
            return [p for p in d.get("conflicts") or [] if name in p][:TERMS_SHOWN]
        if i is None:
            if entity is not None or field_name not in ("tasks", "allowed_slots"):
                return None
            if field_name == "tasks":
                return {"tasks": len(d["tasks"])}
            # the whole field: the tasks it restricts, with their slots
            full = set(range(int(d["n_slots"])))
            kept = {nm: t["allowed_slots"] for nm, t in zip(ctx.names, d["tasks"]) if set(t["allowed_slots"]) != full}
            return dict(list(kept.items())[:TERMS_SHOWN]) if kept else {"tasks": len(d["tasks"])}
        task = d["tasks"][i]
        return task if field_name == "tasks" else task.get("allowed_slots")
    # generic
    if field_name == "sense":
        return d.get("sense")
    if field_name == "constraints":
        if entity is None:
            return {"constraints": len(d.get("constraints") or [])}
        for c in d.get("constraints") or []:
            if str(c.get("label")) == entity:
                return _constraint_view(c)
        return None
    if field_name == "integer_variables":
        if entity is None:
            return {"integer_variables": len(d.get("integer_variables") or [])}
        for v in d.get("integer_variables") or []:
            if str(v["name"]) == entity:
                return v
        return None
    if field_name == "objective":
        if entity is None:
            obj = d.get("objective") or {}
            return {"linear": len(obj.get("linear") or []), "quadratic": len(obj.get("quadratic") or [])}
        coefs = [t["coef"] for t in (d.get("objective") or {}).get("linear") or [] if t["var"] == entity]
        if entity not in ctx.variable_names and entity not in ctx.integer_names:
            return None
        return {"coef": coefs[0] if coefs else 0.0}
    if field_name == "variables":
        if i is None:
            return {"variables": len(ctx.names)} if entity is None else None
        return d["variables"][i]
    return None


def rows_named(ctx: AssistContext, quote: str) -> set[str]:
    """The rows ``quote`` names, as whole words in any case.  One-letter
    names are skipped: "a" is a word before it is a row."""
    folded = quote.casefold()
    found: set[str] = set()
    for name in ctx.rows_by_name:
        key = name.strip().casefold()
        if len(key) >= 2 and key in folded and re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", folded):
            found.add(name)
    return found


def generic_constraint(ctx: AssistContext, label: str) -> Optional[dict[str, Any]]:
    """A custom model's constraint by its label, as the brief shows it."""
    for c in ctx.data.get("constraints") or []:
        if str(c.get("label")) == label:
            return _constraint_view(c)
    return None


def reports_fact(fact: tuple[str, Optional[str]], field_name: str, entity: Optional[str]) -> bool:
    """Whether a finding at ``{field, entity}`` reports the data fact at
    ``fact`` (its ``(field, entity)``): a finding about the whole field
    reports every fact on it, one about a row only the fact about that row
    -- a finding about one city is not the closed route, nor one about a
    task every task's allowed slots."""
    return field_name == fact[0] and (entity is None or entity == fact[1])


#: the most facts one finding's line names in the review
FACTS_SHOWN = 10


def fact_for(ctx: AssistContext, field_name: str, entity: Optional[str]) -> Optional[str]:
    """The data facts a finding at ``{field, entity}`` reports, in the
    server's words (``ctx.mandatory``), or None."""
    found = [what for fld, fact_entity, what in ctx.mandatory.values()
             if reports_fact((fld, fact_entity), field_name, entity)]
    if not found:
        return None
    more = len(found) - FACTS_SHOWN
    return "; ".join(found[:FACTS_SHOWN]) + (f"; and {more} more" if more > 0 else "")


def pointer_resolves(ctx: AssistContext, field_name: str, entity: Optional[str]) -> bool:
    return resolve_pointer(ctx, field_name, entity) is not None


def template_sense(kind: str, data: dict[str, Any]) -> str:
    """The direction the chosen model optimises."""
    if kind == "generic":
        return str(data.get("sense") or "minimize")
    return TEMPLATE_SENSES[kind]


__all__ = [
    "ASSIST_KINDS",
    "ASSIST_PATTERNS",
    "AssistContext",
    "COUNT_PATTERNS",
    "ENTITY_FIELDS",
    "KIND_INFO",
    "KindInfo",
    "SCALAR_FIELDS",
    "build_assist_context",
    "canonical_json",
    "data_sha256",
    "fact_for",
    "reports_fact",
    "fields_of",
    "generic_constraint",
    "plain",
    "pointer_resolves",
    "resolve_pointer",
    "rows_named",
    "template_sense",
    "text_sha256",
]
