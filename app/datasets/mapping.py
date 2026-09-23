"""Column mapping: an uploaded table -> a template's ``data`` object.

This is the browser's ``renderMapping`` build step moved onto the server, and
it keeps that step's two rules exactly:

1. **Every assumption is reported.**  Symmetrising a half-given distance
   matrix, inferring nodes from an edge list, reading a covariance grid
   without labels -- each one comes back in ``assumptions`` and is surfaced to
   the customer, because a model built on a silent guess is not an answer
   anyone can act on.
2. **A mapping that cannot be right is refused, not repaired.**  ``from`` and
   ``to`` pointing at one column, a non-square matrix, a table with no pair
   structure at all: these raise ``DatasetInvalidError`` rather than inventing
   the rows they would need.

Rows are consumed from a streaming iterator, so mapping a 40 GB CSV costs the
same memory as mapping a 40 KB one -- right up to the point where the model it
produces has to exist in RAM, which is what ``QOPT_MAX_VARS`` bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Mapping, Optional

from app.datasets.tabular import to_number
from app.errors import DatasetInvalidError

MAPPABLE_TEMPLATES = ("knapsack", "tsp", "maxcut", "portfolio", "scheduling")

#: Backstop on rows read into a model.  Not the real size gate -- that is
#: ``QOPT_MAX_VARS``, enforced against the compiled binary count -- but a guard
#: so a mis-mapped 50-million-row file fails with a sentence instead of an
#: OOM kill.
DEFAULT_MAX_ROWS = 2_000_000


def _fail(message: str, **details: Any) -> "DatasetInvalidError":
    return DatasetInvalidError(message, details={k: v for k, v in details.items() if v is not None})


def _require(mapping: dict[str, Any], key: str, template_id: str) -> str:
    value = mapping.get(key)
    if value is None or str(value).strip() == "":
        raise _fail(
            f"mapping.{key} is required for the {template_id} template: name the column "
            f"that holds the {key}",
            template_id=template_id, missing=key,
        )
    return str(value)


def _cell(row: dict[str, Any], column: str, template_id: str, rownum: int) -> Any:
    if column not in row:
        raise _fail(
            f"column {column!r} is not in this dataset (row {rownum}); the columns are "
            f"{', '.join(list(row.keys())[:20])}",
            template_id=template_id, column=column,
        )
    return row[column]


def _number(row: dict[str, Any], column: str, template_id: str, rownum: int) -> float:
    value = to_number(_cell(row, column, template_id, rownum))
    if value is None:
        raise _fail(
            f"row {rownum} has a non-numeric value in column {column!r}: "
            f"{str(_cell(row, column, template_id, rownum))!r}. Clean the column or map a "
            "different one -- a missing number is never read as zero",
            template_id=template_id, column=column, row=rownum,
        )
    return value


def _text(row: dict[str, Any], column: str, template_id: str, rownum: int) -> str:
    return str(_cell(row, column, template_id, rownum)).strip()


def _guard_rows(count: int, max_rows: int, template_id: str) -> None:
    if count > max_rows:
        raise _fail(
            f"this mapping has read {count:,} rows, past the {max_rows:,}-row intake backstop. "
            "The upload itself has no size limit; what is bounded is the model that comes out "
            "of it, which has to fit in memory to be compiled (QOPT_MAX_VARS). Filter the "
            "dataset down to the decisions you actually want made",
            template_id=template_id, rows_read=count, max_rows=max_rows,
        )


def _numbered(rows: Iterable[dict[str, Any]]) -> Iterator[tuple[int, dict[str, Any]]]:
    for i, row in enumerate(rows, start=2):  # row 1 is the header
        yield i, row


# ---------------------------------------------------------------------------
# per-template builders
# ---------------------------------------------------------------------------


def _build_knapsack(rows, mapping, options, max_rows):
    name_c = _require(mapping, "name", "knapsack")
    weight_c = _require(mapping, "weight", "knapsack")
    value_c = _require(mapping, "value", "knapsack")
    capacity = to_number(options.get("capacity"))
    if capacity is None:
        raise _fail(
            "options.capacity is required for the knapsack template: state the capacity "
            "the selection has to fit inside",
            template_id="knapsack",
        )
    items = []
    for n, row in _numbered(rows):
        items.append({
            "name": _text(row, name_c, "knapsack", n),
            "weight": _number(row, weight_c, "knapsack", n),
            "value": _number(row, value_c, "knapsack", n),
        })
        _guard_rows(len(items), max_rows, "knapsack")
    if not items:
        raise _fail("the dataset has no data rows, so there is nothing to select from",
                    template_id="knapsack")
    return {"items": items, "capacity": capacity}, ["each row is one indivisible item"]


def _build_maxcut(rows, mapping, options, max_rows):
    u_c = _require(mapping, "u", "maxcut")
    v_c = _require(mapping, "v", "maxcut")
    w_c = mapping.get("weight") or None
    if u_c == v_c:
        raise _fail(
            f"the 'u' and 'v' columns are both {u_c!r}. Every edge would be a self-loop, "
            "which contributes nothing to a cut. Map two different columns",
            template_id="maxcut", column=u_c,
        )
    nodes: list[str] = []
    seen: set = set()
    edges: list[dict[str, Any]] = []
    for n, row in _numbered(rows):
        u = _text(row, u_c, "maxcut", n)
        v = _text(row, v_c, "maxcut", n)
        if not u or not v:
            continue
        for endpoint in (u, v):
            if endpoint not in seen:
                seen.add(endpoint)
                nodes.append(endpoint)
        edge: dict[str, Any] = {"u": u, "v": v}
        if w_c:
            edge["weight"] = _number(row, str(w_c), "maxcut", n)
        edges.append(edge)
        _guard_rows(len(edges), max_rows, "maxcut")
    if not edges:
        raise _fail("no edges were read from the dataset", template_id="maxcut")
    assumptions = [f"nodes inferred from the edge list ({len(nodes)} distinct)"]
    if not w_c:
        assumptions.append("no weight column was mapped: every edge weighs 1.0")
    return {"nodes": nodes, "edges": edges}, assumptions


def _build_tsp(rows, mapping, options, max_rows, columns):
    layout = str(mapping.get("layout") or "matrix").lower()
    if layout not in ("matrix", "long"):
        raise _fail("mapping.layout must be 'matrix' or 'long'", template_id="tsp", layout=layout)

    if layout == "matrix":
        if not columns:
            raise _fail("a square-matrix layout needs a header row naming the cities",
                        template_id="tsp")
        label_c, names = columns[0], columns[1:]
        cities: list[str] = []
        matrix: list[list[float]] = []
        for n, row in _numbered(rows):
            cities.append(_text(row, label_c, "tsp", n))
            matrix.append([_number(row, c, "tsp", n) for c in names])
            _guard_rows(len(cities), max_rows, "tsp")
        if len(cities) != len(names):
            raise _fail(
                f"the matrix is not square: {len(cities)} data rows against {len(names)} "
                "value columns. A square-matrix layout needs the first column to hold the "
                "city names and one value column per city",
                template_id="tsp", n_rows=len(cities), n_columns=len(names),
            )
        if not cities:
            raise _fail("the matrix has no data rows", template_id="tsp")
        return (
            {"cities": cities, "distance_matrix": matrix},
            ["distance matrix read as given: row i, column j = cost from cities[i] to cities[j]"],
        )

    from_c = _require(mapping, "from", "tsp")
    to_c = _require(mapping, "to", "tsp")
    dist_c = _require(mapping, "distance", "tsp")
    symmetrise = bool(options.get("symmetrise", True))
    if from_c == to_c:
        raise _fail(
            f"the 'from' and 'to' columns are both {from_c!r}. Every row would be a trip from "
            "a place to itself, so no route can be built. Map two different columns -- or, if "
            "this file has one row per entity rather than one row per leg, it is not a routing "
            "dataset at all",
            template_id="tsp", column=from_c,
        )
    cities = []
    seen: set = set()
    pairs: dict[tuple[str, str], float] = {}
    n_rows = 0
    for n, row in _numbered(rows):
        a = _text(row, from_c, "tsp", n)
        b = _text(row, to_c, "tsp", n)
        if not a or not b:
            continue
        n_rows += 1
        for endpoint in (a, b):
            if endpoint not in seen:
                seen.add(endpoint)
                cities.append(endpoint)
        pairs[(a, b)] = _number(row, dist_c, "tsp", n)
        _guard_rows(len(cities), max_rows, "tsp")
    if not cities:
        raise _fail("no city pairs were read from the dataset", template_id="tsp")
    # Pair evidence.  What separates an edge list from an entity table is that
    # an edge list REUSES its endpoints: every place shows up in several legs.
    # An entity table ("city, population") names something different in every
    # cell, so its distinct endpoints equal its endpoint slots.
    #
    # The test is deliberately not "more rows than places": a complete
    # undirected triangle is a legitimate 3-row, 3-city tour and that rule
    # would refuse it.  Counting slots refuses the entity table and keeps the
    # triangle.
    if len(cities) >= 2 * n_rows:
        raise _fail(
            f"this file has no long-format pair structure: {n_rows} row(s) naming "
            f"{len(cities)} distinct place(s), so no place is ever revisited and each row "
            f"looks like its own entity rather than a leg between two places. Reading it as "
            f"an edge list would demand {len(cities) * (len(cities) - 1)} ordered pairs it "
            "does not contain. Use the square-matrix layout, or a dataset with one row per "
            "ordered pair",
            template_id="tsp", n_rows=n_rows, n_cities=len(cities),
        )
    filled = 0
    missing: list[str] = []
    matrix = []
    for a in cities:
        line = []
        for b in cities:
            if a == b:
                line.append(0.0)
                continue
            if (a, b) in pairs:
                line.append(pairs[(a, b)])
            elif symmetrise and (b, a) in pairs:
                filled += 1
                line.append(pairs[(b, a)])
            else:
                missing.append(f"{a}->{b}")
                line.append(0.0)
        matrix.append(line)
    if missing:
        raise _fail(
            f"missing distances for {len(missing)} ordered pair(s), e.g. "
            f"{', '.join(missing[:5])}"
            + ("" if symmetrise else " (set options.symmetrise to copy the reverse direction)"),
            template_id="tsp", missing_pairs=len(missing), examples=missing[:5],
        )
    assumptions = ["diagonal (city to itself) set to 0"]
    if filled:
        assumptions.insert(
            0, f"distance matrix symmetrised: {filled} reverse direction(s) copied from the given direction"
        )
    return {"cities": cities, "distance_matrix": matrix}, assumptions


def _build_portfolio(rows, mapping, options, max_rows, secondary):
    name_c = _require(mapping, "name", "portfolio")
    ret_c = _require(mapping, "expected_return", "portfolio")
    budget_k = options.get("budget_k")
    risk = to_number(options.get("risk_aversion"))
    if budget_k is None:
        raise _fail("options.budget_k is required for the portfolio template: how many "
                    "assets may be held", template_id="portfolio")
    if risk is None:
        raise _fail("options.risk_aversion is required for the portfolio template",
                    template_id="portfolio")
    assets = []
    for n, row in _numbered(rows):
        assets.append({
            "name": _text(row, name_c, "portfolio", n),
            "expected_return": _number(row, ret_c, "portfolio", n),
        })
        _guard_rows(len(assets), max_rows, "portfolio")
    n_assets = len(assets)
    if not n_assets:
        raise _fail("the dataset has no data rows, so there are no assets to choose between",
                    template_id="portfolio")
    if secondary is None:
        raise _fail(
            "the portfolio template needs a second dataset holding the covariance matrix; "
            "upload it and pass its id as data_ref.covariance_dataset_id",
            template_id="portfolio", n_assets=n_assets,
        )
    cov_columns, cov_rows = secondary
    assumptions: list[str] = []
    if len(cov_columns) == n_assets + 1 and len(cov_rows) == n_assets:
        names = cov_columns[1:]
        cov = [[_number(r, c, "portfolio", i + 2) for c in names] for i, r in enumerate(cov_rows)]
        assumptions.append(
            f"covariance read as a labelled {n_assets}x{n_assets} matrix; column order assumed "
            "to match the assets file"
        )
        if any(nm.strip() != assets[i]["name"] for i, nm in enumerate(names)):
            assumptions.append(
                "WARNING: covariance column names do not all match the asset names in order"
            )
    elif len(cov_columns) == n_assets and len(cov_rows) == n_assets - 1:
        header_as_row = [to_number(c) for c in cov_columns]
        if any(v is None for v in header_as_row):
            raise _fail(
                f"the covariance file has {n_assets} columns and {len(cov_rows)} data rows, which "
                "would only be square if the header row were itself numbers -- and it is not. "
                f"Supply a labelled {n_assets}x{n_assets} matrix, or a bare numeric grid",
                template_id="portfolio",
            )
        cov = [[float(v) for v in header_as_row]] + [
            [_number(r, c, "portfolio", i + 2) for c in cov_columns] for i, r in enumerate(cov_rows)
        ]
        assumptions.append(f"covariance read as a bare {n_assets}x{n_assets} grid (no header row)")
    elif len(cov_columns) == n_assets and len(cov_rows) == n_assets:
        cov = [[_number(r, c, "portfolio", i + 2) for c in cov_columns] for i, r in enumerate(cov_rows)]
        assumptions.append(f"covariance read from {n_assets} data rows; the header row was ignored")
    else:
        raise _fail(
            f"the covariance file is {len(cov_rows)} rows x {len(cov_columns)} columns; "
            f"expected {n_assets}x{n_assets} (optionally labelled) to match the "
            f"{n_assets} assets",
            template_id="portfolio", n_assets=n_assets,
            cov_rows=len(cov_rows), cov_columns=len(cov_columns),
        )
    return (
        {"assets": assets, "covariance": cov, "budget_k": int(budget_k), "risk_aversion": risk},
        assumptions,
    )


def _build_scheduling(rows, mapping, options, max_rows, secondary):
    task_c = _require(mapping, "task", "scheduling")
    slots_c = _require(mapping, "allowed_slots", "scheduling")
    n_slots = options.get("n_slots")
    if n_slots is None:
        raise _fail("options.n_slots is required for the scheduling template: how many slots "
                    "there are to schedule into", template_id="scheduling")
    separators = ";|/ ,"
    tasks = []
    for n, row in _numbered(rows):
        raw = _text(row, slots_c, "scheduling", n)
        parts = raw
        for sep in separators[1:]:
            parts = parts.replace(sep, ";")
        slots = []
        for token in parts.split(";"):
            token = token.strip()
            if not token:
                continue
            value = to_number(token)
            if value is None or value != int(value):
                raise _fail(
                    f"row {n} lists {token!r} as an allowed slot; slots are 0-indexed whole "
                    "numbers separated by ';'",
                    template_id="scheduling", row=n, column=slots_c,
                )
            slots.append(int(value))
        tasks.append({"name": _text(row, task_c, "scheduling", n), "allowed_slots": slots})
        _guard_rows(len(tasks), max_rows, "scheduling")
    if not tasks:
        raise _fail("the dataset has no data rows, so there is nothing to schedule",
                    template_id="scheduling")
    data: dict[str, Any] = {"tasks": tasks, "n_slots": int(n_slots)}
    assumptions = ["allowed_slots parsed from a ';'-separated list; slots are 0-indexed"]
    if secondary is not None:
        cols, conflict_rows = secondary
        if len(cols) < 2:
            raise _fail(
                "the conflicts file needs two columns (task_a, task_b); it has "
                f"{len(cols)}", template_id="scheduling",
            )
        a_c, b_c = cols[0], cols[1]
        pairs = []
        for row in conflict_rows:
            a, b = str(row.get(a_c, "")).strip(), str(row.get(b_c, "")).strip()
            if a and b:
                pairs.append([a, b])
        data["conflicts"] = pairs
        assumptions.append(
            "conflicts are SOFT in this template (check kpis.conflicts on the result)"
        )
    return data, assumptions


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def build_data(
    template_id: str,
    rows: Iterable[dict[str, Any]],
    mapping: Optional[dict[str, Any]] = None,
    options: Optional[dict[str, Any]] = None,
    columns: Optional[list[str]] = None,
    secondary: Optional[tuple[list[str], list[dict[str, Any]]]] = None,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> tuple[dict[str, Any], list[str]]:
    """Build one template's ``data`` object from a streamed table.

    Returns ``(data, assumptions)``.  Raises ``DatasetInvalidError`` (422, with
    the mapping details attached) for anything that cannot be mapped.
    """
    mapping = dict(mapping or {})
    options = dict(options or {})
    if template_id == "knapsack":
        return _build_knapsack(rows, mapping, options, max_rows)
    if template_id == "maxcut":
        return _build_maxcut(rows, mapping, options, max_rows)
    if template_id == "tsp":
        return _build_tsp(rows, mapping, options, max_rows, columns or [])
    if template_id == "portfolio":
        return _build_portfolio(rows, mapping, options, max_rows, secondary)
    if template_id == "scheduling":
        return _build_scheduling(rows, mapping, options, max_rows, secondary)
    raise _fail(
        f"there is no column mapping for problem_type {template_id!r}; mappable templates are "
        f"{', '.join(MAPPABLE_TEMPLATES)}. Upload a ready-made JSON data object instead",
        template_id=template_id,
    )


# ---------------------------------------------------------------------------
# binding specs: what the formulation engine binds for each template
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BindingField:
    """One template field the formulation engine (FORMULATOR_V4) binds.

    ``kind`` is ``column`` (a dataset column, by its exact name), ``figure``
    (a number quoted from the customer's text) or ``count`` (a whole-number
    figure).  ``key`` is the ``build_data`` key it feeds: ``mapping[key]`` for
    a column, ``options[key]`` for a figure or count.
    """

    name: str
    kind: str
    required: bool
    key: str
    numeric: bool = False
    meaning: str = ""


@dataclass(frozen=True)
class MappingSpec:
    template_id: str
    fields: tuple[BindingField, ...]
    #: what the template's second file holds, when it takes one
    secondary: Optional[str] = None
    secondary_required: bool = False
    #: extra binding rule stated to the engine (tsp's two layouts)
    note: Optional[str] = None

    def field(self, name: str) -> Optional[BindingField]:
        for f in self.fields:
            if f.name == name:
                return f
        return None


#: The single source for what each template binds.  ``build_data`` reads the
#: keys, ``app/llm/trace.py`` asserts its binding models match the names, and
#: the formulator prompt's ``<templates>`` catalogue is rendered from it.
MAPPING_SPECS: dict[str, MappingSpec] = {
    "knapsack": MappingSpec(
        "knapsack",
        (
            BindingField("name", "column", True, "name",
                         meaning="the item name; one row is one item"),
            BindingField("weight", "column", True, "weight", numeric=True,
                         meaning="the item's weight, in the unit the capacity is stated in"),
            BindingField("value", "column", True, "value", numeric=True,
                         meaning="what the item is worth when it is chosen"),
            BindingField("capacity", "figure", True, "capacity",
                         meaning="the limit the total weight of the chosen items must stay within"),
        ),
    ),
    "portfolio": MappingSpec(
        "portfolio",
        (
            BindingField("name", "column", True, "name",
                         meaning="the asset name; one row is one asset"),
            BindingField("expected_return", "column", True, "expected_return", numeric=True,
                         meaning="the asset's expected return"),
            BindingField("budget_k", "count", True, "budget_k",
                         meaning="exactly how many assets to hold"),
            BindingField("risk_aversion", "figure", True, "risk_aversion",
                         meaning="how strongly risk counts: the objective is return minus "
                                 "risk_aversion times variance"),
        ),
        secondary="the covariance matrix, one row and one column per asset in the same "
                  "order (optionally labelled), uploaded as a second dataset",
        secondary_required=True,
    ),
    "tsp": MappingSpec(
        "tsp",
        (
            BindingField("city", "column", False, "city",
                         meaning="matrix layout: the first column, naming the cities; every "
                                 "other column holds the distances to one city"),
            BindingField("origin", "column", False, "from",
                         meaning="long layout: where a leg starts"),
            BindingField("destination", "column", False, "to",
                         meaning="long layout: where a leg ends"),
            BindingField("distance", "column", False, "distance", numeric=True,
                         meaning="long layout: the leg's distance or cost"),
        ),
        note="bind either city alone (matrix layout) or origin, destination and distance "
             "(long layout, one row per leg; a leg given in one direction only is used for "
             "both directions, and the customer is told so)",
    ),
    "maxcut": MappingSpec(
        "maxcut",
        (
            BindingField("u", "column", True, "u", meaning="one end of a link"),
            BindingField("v", "column", True, "v", meaning="the other end of the link"),
            BindingField("weight", "column", False, "weight", numeric=True,
                         meaning="the link's weight; null when the table has none, and then "
                                 "every link counts once"),
        ),
    ),
    "scheduling": MappingSpec(
        "scheduling",
        (
            BindingField("task", "column", True, "task", meaning="the task name; one row is one task"),
            BindingField("allowed_slots", "column", True, "allowed_slots",
                         meaning="the slots the task may take: 0-based slot numbers separated by ';'"),
            BindingField("n_slots", "count", True, "n_slots", meaning="how many slots there are"),
        ),
        secondary="the conflicts list, two columns naming a pair of tasks that should not share "
                  "a slot (a soft penalty in this template, not a hard rule), uploaded as a "
                  "second dataset",
    ),
}

assert set(MAPPING_SPECS) == set(MAPPABLE_TEMPLATES)


def mapping_from_bindings(
    template_id: str, bindings: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A formulation's bindings -> ``build_data``'s ``(mapping, options)``.

    ``bindings`` maps a field name to ``None``, ``{"column": ...}`` or
    ``{"value": ..., "quote": ...}`` (the plain-dict form of the formulation).
    """
    spec = MAPPING_SPECS[template_id]
    mapping: dict[str, Any] = {}
    options: dict[str, Any] = {}
    for f in spec.fields:
        bound = bindings.get(f.name)
        if not isinstance(bound, Mapping):
            continue
        if f.kind == "column":
            mapping[f.key] = str(bound.get("column"))
        elif f.kind == "count":
            options[f.key] = int(bound.get("value"))
        else:
            options[f.key] = bound.get("value")
    if template_id == "tsp":
        # the matrix layout reads its labels from the first column itself
        mapping.pop("city", None)
        mapping["layout"] = "long" if "from" in mapping or "to" in mapping else "matrix"
    return mapping, options


__all__ = [
    "BindingField",
    "DEFAULT_MAX_ROWS",
    "MAPPABLE_TEMPLATES",
    "MAPPING_SPECS",
    "MappingSpec",
    "build_data",
    "mapping_from_bindings",
]
