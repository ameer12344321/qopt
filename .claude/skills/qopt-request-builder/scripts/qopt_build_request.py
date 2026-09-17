#!/usr/bin/env python3
"""Build and preflight a QOPT ``POST /v1/jobs`` request from a real dataset.

Two things go in every QOPT request and neither is optional (docs/DATASET_FORMAT.md):
``data`` - the complete dataset in one of the five template shapes - and
``problem_text`` - one sentence naming the objective *and its direction*.  This
tool produces both, then proves the pair would be accepted by running the
server's own validators in-process::

    app.api.schemas.JobSubmit           the submit-time contract
    app.ir.model.TEMPLATE_DATA_MODELS   the per-template dataset schema
    app.ir.sense.read_sense             the deterministic direction reader
    app.compiler.compile_ir             the compile preview and the size cap

Nothing here re-implements those rules, so a PASS cannot drift away from what
the API actually does.  No network, no API key, no running server.

The one rule for values: **cells move, values never change.**  Every number in
the emitted request is the source cell's own literal, carried through verbatim,
and ``verify`` re-reads both files cold and proves it.  A cell that cannot be
copied without deciding what it means (``"25 kg"``, ``"1,250"``) stops the
build and is reported - never cleaned up silently.

Subcommands: inspect | objective | build | check | verify
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

# --------------------------------------------------------------------------
# the five shapes (mirrors app/templates/registry.py DATASET_SIGNATURES)
# --------------------------------------------------------------------------

#: template id -> (required top-level keys, direction it optimizes, one-liner)
SHAPES: dict[str, tuple[tuple[str, ...], str, str]] = {
    "tsp": (("cities", "distance_matrix"), "minimize", "shortest round trip, 3+ cities (n^2 vars)"),
    "knapsack": (("items", "capacity"), "maximize", "best load under a limit, 1+ items"),
    "maxcut": (("nodes", "edges"), "maximize", "two-way split, 2+ nodes"),
    "portfolio": (("assets", "covariance", "budget_k"), "maximize", "pick k of n, 2+ assets"),
    "scheduling": (("tasks", "n_slots"), "minimize", "tasks into slots, one var per allowed pair"),
}

#: Deployment-wide cap on compiled binary variables (QOPT_MAX_VARS).  There are
#: no plans: this is the same number for every customer.  --max-vars overrides it
#: for a deployment whose operator has tuned it.
#:
#: This is the ONLY size limit.  The templates used to carry their own (12
#: cities, 64 items, 64 nodes, 32 assets, 400 task-slot pairs) and this script
#: enforced them; each was a duplicate of the number below, smaller than the
#: service could actually solve, and they have been removed from the API.
DEFAULT_MAX_VARS = 10000


class BuildError(Exception):
    """A refusal: something in the source cannot be carried over honestly."""


def check_size(kind: str, n_vars: int, what: str, count: int,
               cap: int = DEFAULT_MAX_VARS) -> None:
    """Refuse exactly what the deployment would refuse: QOPT_MAX_VARS.

    ``n_vars`` is what this dataset compiles to; ``what``/``count`` describe it
    in the customer's own units so the message is actionable."""
    if n_vars > cap:
        raise BuildError(
            "%s with %d %s compiles to %d binary variables, above QOPT_MAX_VARS "
            "(%d). Reduce the dataset, or pass --max-vars if this deployment's "
            "operator has raised it." % (kind, count, what, n_vars, cap))


# --------------------------------------------------------------------------
# numbers - copy the literal, or refuse
# --------------------------------------------------------------------------

#: JSON's own number grammar.  A cell matching this is emitted byte-for-byte.
JSON_NUMBER = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")
#: A wider numeric spelling that can be canonicalized without changing the
#: value (leading +, leading zeros, a bare leading dot, a trailing dot).
LOOSE_NUMBER = re.compile(r"^[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")


class Raw:
    """A number written into JSON exactly as the source spelled it.

    ``0.0400`` stays ``0.0400`` rather than becoming ``0.04``, so the request
    is a literal copy of the customer's file - which is what ``verify`` proves
    and what makes the provenance claim mean anything.
    """

    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "Raw(%s)" % self.text


def parse_number(cell: str, where: str) -> tuple[Raw, Optional[str]]:
    """The cell as a JSON number literal, plus a note if it was respelled.

    Raises ``BuildError`` for anything needing a value decision - units,
    thousands separators, decimal commas, blanks, sentinels.
    """
    text = (cell or "").strip()
    if not text:
        raise BuildError(
            "%s: empty cell. QOPT fills no gaps - supply the value or drop the row." % where
        )
    if JSON_NUMBER.match(text):
        return Raw(text), None
    if LOOSE_NUMBER.match(text):
        canonical = _canonical(text)
        return Raw(canonical), "%s: respelled %r as %s (same value, JSON spelling)" % (
            where, text, canonical)
    hint = ""
    if "," in text:
        hint = (" A comma here is either a thousands separator or a decimal point;"
                " which one it is changes the value, so this tool will not choose.")
    elif re.search(r"[A-Za-z%]", text):
        hint = " Units belong in problem_text, never in the value."
    raise BuildError("%s: %r is not a number.%s" % (where, text, hint))


def _canonical(text: str) -> str:
    try:
        dec = Decimal(text)
    except InvalidOperation:  # pragma: no cover - guarded by LOOSE_NUMBER
        raise BuildError("cannot read %r as a number" % text)
    if "e" in text.lower():
        out = str(dec)
    elif dec == dec.to_integral_value() and "." not in text:
        out = str(int(dec))
    else:
        out = format(dec, "f")
    if out.startswith("."):
        out = "0" + out
    elif out.startswith("-."):
        out = "-0" + out[1:]
    return out


def parse_int(cell: str, where: str) -> tuple[Raw, Optional[str]]:
    """Like ``parse_number``, but the value must be a whole number."""
    raw, note = parse_number(cell, where)
    dec = Decimal(raw.text)
    if dec != dec.to_integral_value():
        raise BuildError("%s: %r must be a whole number" % (where, cell))
    return Raw(str(int(dec))), note


def parse_text(cell: str, where: str) -> str:
    """A name carried across unchanged; only emptiness is refused."""
    text = (cell or "").strip()
    if not text:
        raise BuildError("%s: name is empty; every entity needs a unique name" % where)
    return text


# --------------------------------------------------------------------------
# reading source files
# --------------------------------------------------------------------------

def _read_text(path: str) -> str:
    with open(path, "rb") as handle:
        raw = handle.read()
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise BuildError(
        "%s is not UTF-8. Re-export it as UTF-8 before building; this tool will not "
        "guess an encoding, because guessing wrong silently changes every name in the "
        "file." % path
    )


def _sniff(sample: str) -> str:
    counts = {d: sample.count(d) for d in (",", ";", "\t", "|")}
    best = max(counts, key=lambda d: counts[d])
    return best if counts[best] else ","


def _cell_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def read_table(path: str, sheet: Optional[str] = None) -> tuple[list[str], list[dict[str, str]]]:
    """A source table as (headers, rows of raw text).  CSV/TSV, JSON, XLSX."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xlsx":
        return _read_xlsx(path, sheet)
    if ext == ".json":
        return _read_json_table(path)
    text = _read_text(path)
    rows = [r for r in csv.reader(text.splitlines(), delimiter=_sniff(text[:8192]))
            if any(c.strip() for c in r)]
    if not rows:
        raise BuildError("%s: no rows" % path)
    headers = [h.strip() for h in rows[0]]
    if len(set(headers)) != len(headers):
        raise BuildError("%s: duplicate column names %s" % (path, headers))
    out: list[dict[str, str]] = []
    for line_no, row in enumerate(rows[1:], start=2):
        if len(row) != len(headers):
            raise BuildError("%s line %d: %d fields, header has %d"
                             % (path, line_no, len(row), len(headers)))
        out.append({h: c.strip() for h, c in zip(headers, row)})
    return headers, out


def _read_xlsx(path: str, sheet: Optional[str]) -> tuple[list[str], list[dict[str, str]]]:
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise BuildError("openpyxl is not installed; export the sheet to UTF-8 CSV instead")
    book = load_workbook(path, read_only=True, data_only=True)
    worksheet = book[sheet] if sheet else book[book.sheetnames[0]]
    grid = [[_cell_text(c) for c in row] for row in worksheet.iter_rows(values_only=True)]
    grid = [r for r in grid if any(c.strip() for c in r)]
    if not grid:
        raise BuildError("%s: sheet is empty" % path)
    headers = [h.strip() for h in grid[0]]
    rows = [{h: c.strip() for h, c in zip(headers, r)} for r in grid[1:]]
    return headers, rows


def _read_json_table(path: str) -> tuple[list[str], list[dict[str, str]]]:
    doc = json.loads(_read_text(path))
    if isinstance(doc, dict):
        raise BuildError(
            "%s holds an object, not a row array - it may already be a `data` payload. "
            "Run `check` on it instead of `build`." % path)
    if not isinstance(doc, list) or not doc or not all(isinstance(r, dict) for r in doc):
        raise BuildError("%s: expected an array of row objects" % path)
    headers: list[str] = []
    for row in doc:
        for key in row:
            if key not in headers:
                headers.append(key)
    return headers, [{h: _cell_text(r.get(h)) for h in headers} for r in doc]


def read_matrix(path: str, sheet: Optional[str] = None) -> tuple[list[str], list[list[str]]]:
    """A labelled square matrix as (labels, raw cells).

    First row and first column carry the same labels in the same order - the
    layout the dashboard's CSV intake reads for a distance or covariance
    matrix.  An unlabelled square block is accepted; labels come back empty.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xlsx":
        try:
            from openpyxl import load_workbook
        except ImportError:
            raise BuildError("openpyxl is not installed; export the sheet to UTF-8 CSV instead")
        book = load_workbook(path, read_only=True, data_only=True)
        worksheet = book[sheet] if sheet else book[book.sheetnames[0]]
        grid = [[_cell_text(c) for c in row] for row in worksheet.iter_rows(values_only=True)]
    else:
        text = _read_text(path)
        grid = list(csv.reader(text.splitlines(), delimiter=_sniff(text[:8192])))
    grid = [[c.strip() for c in row] for row in grid if any(c.strip() for c in row)]
    if not grid:
        raise BuildError("%s: empty" % path)
    labelled = bool(grid[0]) and not LOOSE_NUMBER.match(grid[0][-1] or "x")
    if labelled:
        labels = list(grid[0][1:])
        body = [row[1:] for row in grid[1:]]
        row_labels = [row[0] for row in grid[1:]]
        if row_labels != labels:
            raise BuildError(
                "%s: row labels and column labels differ or are out of order.\n"
                "  rows:    %s\n  columns: %s\n"
                "A matrix must be in the same order as its label list." % (path, row_labels, labels))
    else:
        labels = []
        body = grid
    size = len(body)
    for index, row in enumerate(body):
        if len(row) != size:
            raise BuildError("%s: matrix is not square - row %d has %d of %d entries"
                             % (path, index + 1, len(row), size))
    return labels, body


# --------------------------------------------------------------------------
# column mapping
# --------------------------------------------------------------------------

#: target field -> header spellings seen in the wild, English and Bahasa Melayu.
ALIASES: dict[str, tuple[str, ...]] = {
    "name": ("name", "nama", "item", "label", "id", "task", "tugas", "asset", "aset",
             "node", "nod", "city", "bandar", "description", "keterangan", "produk", "product"),
    "weight": ("weight", "berat", "kg", "mass", "jisim", "cost", "kos", "size", "saiz",
               "volume", "isipadu", "load", "muatan"),
    "value": ("value", "nilai", "profit", "untung", "revenue", "hasil", "price", "harga",
              "benefit", "manfaat", "score", "skor"),
    "u": ("u", "from", "source", "dari", "asal", "node_a", "a", "left", "task_a"),
    "v": ("v", "to", "target", "ke", "destination", "tujuan", "node_b", "b", "right", "task_b"),
    "edge_weight": ("weight", "berat", "capacity", "kapasiti", "flow", "aliran", "cost",
                    "kos", "strength", "kekuatan", "traffic", "trafik", "volume"),
    "expected_return": ("expected_return", "return", "pulangan", "jangkaan_pulangan", "er",
                        "mean_return", "yield", "hasil", "returns"),
    "allowed_slots": ("allowed_slots", "slots", "slot", "masa", "available_slots",
                      "slot_dibenarkan", "windows", "periods"),
}


def auto_map(headers: list[str], targets: list[str]) -> dict[str, Optional[str]]:
    """Best-guess header for each target field; None where nothing matched."""
    taken: set[str] = set()
    mapping: dict[str, Optional[str]] = {}
    normalized = {h: re.sub(r"[^a-z0-9]+", "_", h.lower()).strip("_") for h in headers}
    for target in targets:
        aliases = ALIASES.get(target, (target,))
        found = None
        for alias in aliases:
            for header in headers:
                if header in taken:
                    continue
                norm = normalized[header]
                if norm == alias or norm.startswith(alias + "_") or norm.endswith("_" + alias):
                    found = header
                    break
            if found:
                break
        if found is None:
            # last resort: substring - but only for aliases long enough to mean
            # something.  Without this guard "u" matches "nama" and "er" matches
            # "berat", and a confident wrong mapping is worse than none.
            for alias in (a for a in aliases if len(a) >= 4):
                for header in headers:
                    if header not in taken and alias in normalized[header]:
                        found = header
                        break
                if found:
                    break
        if found:
            taken.add(found)
        mapping[target] = found
    return mapping


def resolve_map(headers: list[str], targets: list[str], overrides: dict[str, str],
                required: list[str]) -> dict[str, Optional[str]]:
    """``auto_map`` with the caller's ``--map target=header`` pairs winning."""
    mapping = auto_map(headers, targets)
    for target, header in overrides.items():
        if target not in targets:
            raise BuildError("--map %s=... : this shape has no field %r (fields: %s)"
                             % (target, target, ", ".join(targets)))
        if header not in headers:
            raise BuildError("--map %s=%s : no such column. Columns are: %s"
                             % (target, header, ", ".join(headers)))
        mapping[target] = header
    missing = [t for t in required if not mapping.get(t)]
    if missing:
        raise BuildError(
            "could not find a column for: %s\n  columns present: %s\n"
            "  name them explicitly, e.g. --map %s=%s"
            % (", ".join(missing), ", ".join(headers), missing[0], headers[0] if headers else "COLUMN"))
    return mapping


# --------------------------------------------------------------------------
# JSON emission with literal numbers
# --------------------------------------------------------------------------

def jdump(obj: Any, indent: int = 0) -> str:
    """Serialize, writing every ``Raw`` as its own literal text."""
    pad = " " * indent
    inner = " " * (indent + 2)
    if isinstance(obj, Raw):
        return obj.text
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if obj is None or isinstance(obj, bool):
        return json.dumps(obj)
    if isinstance(obj, (int, float)):
        return json.dumps(obj)
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        parts = ['%s%s: %s' % (inner, json.dumps(str(k), ensure_ascii=False),
                               jdump(v, indent + 2)) for k, v in obj.items()]
        return "{\n" + ",\n".join(parts) + "\n" + pad + "}"
    if isinstance(obj, list):
        if not obj:
            return "[]"
        flat = all(isinstance(x, (Raw, int, float, str, bool)) or x is None for x in obj)
        if flat and len(obj) <= 24:
            return "[" + ", ".join(jdump(x, 0) for x in obj) + "]"
        parts = [inner + jdump(x, indent + 2) for x in obj]
        return "[\n" + ",\n".join(parts) + "\n" + pad + "]"
    raise BuildError("cannot serialize %r" % type(obj))


# --------------------------------------------------------------------------
# the objective sentence
# --------------------------------------------------------------------------

#: template -> (english template, malay template, default subject en, default subject ms).
#: Each carries exactly one direction word, and it is the direction the
#: template optimizes - the pair the API cross-checks (OBJECTIVE_MISMATCH).
PHRASES: dict[str, tuple[str, str, str, str]] = {
    "tsp": ("Minimise the total {subject} of a round trip that visits every stop exactly once.",
            "Minimumkan jumlah {subject} bagi perjalanan pusingan yang melawat setiap lokasi sekali sahaja.",
            "distance", "jarak"),
    "knapsack": ("Maximise the total {subject} loaded without exceeding the capacity limit.",
                 "Maksimumkan jumlah {subject} yang dimuatkan tanpa melebihi had kapasiti.",
                 "value", "nilai"),
    "maxcut": ("Maximise the total {subject} of the links cut between the two groups.",
               "Maksimumkan jumlah {subject} bagi hubungan yang terputus antara dua kumpulan.",
               "weight", "berat"),
    "portfolio": ("Maximise the risk-adjusted {subject} of the selected holdings.",
                  "Maksimumkan {subject} terlaras risiko bagi pegangan yang dipilih.",
                  "return", "pulangan"),
    "scheduling": ("Minimise the number of clashing {subject} across the available slots.",
                   "Minimumkan bilangan {subject} yang bertindih merentas slot yang ada.",
                   "assignments", "tugasan"),
}


def make_objective(problem_type: str, lang: str = "en", subject: Optional[str] = None) -> str:
    """A sentence stating this template's own direction, in en or ms."""
    if problem_type not in PHRASES:
        raise BuildError("no bundled phrasing for %r; write the sentence yourself and check it "
                         "with `objective --type %s --text \"...\"`" % (problem_type, problem_type))
    english, malay, subject_en, subject_ms = PHRASES[problem_type]
    if lang == "ms":
        return malay.format(subject=subject or subject_ms)
    return english.format(subject=subject or subject_en)


def check_objective(text: str, problem_type: Optional[str], repo: Optional[Any]) -> tuple[bool, list[str]]:
    """Read the direction with the server's own reader and judge the pair.

    Returns (ok, lines).  ``repo`` is the loaded server module bundle, or None
    when the checker is running outside the repository.
    """
    lines: list[str] = []
    if repo is None:
        lines.append("  ! server-parity check unavailable (app package not importable); "
                     "the direction below was NOT read by the server's reader")
        return False, lines
    reading = repo["read_sense"](text)
    if reading.ambiguous:
        lines.append("  FAIL  both directions stated with equal weight -> 422 VALIDATION_ERROR")
        lines.append("        minimize terms: %s" % ", ".join(reading.minimize_terms))
        lines.append("        maximize terms: %s" % ", ".join(reading.maximize_terms))
        lines.append("        State one objective; express the other side as a constraint in the data.")
        return False, lines
    if reading.sense is None:
        lines.append("  FAIL  no direction found -> 422 VALIDATION_ERROR")
        lines.append("        accepted phrasing: %s" % repo["ACCEPTED_PHRASING"])
        lines.append("        note: the nouns \"maximum\"/\"minimum\" score nothing - they read as a limit, not a goal")
        return False, lines
    terms = reading.minimize_terms if reading.sense == "minimize" else reading.maximize_terms
    lines.append("  ok    direction read: %s (from: %s)" % (reading.sense, ", ".join(terms)))
    if problem_type and problem_type in repo["TEMPLATE_SENSES"]:
        wanted = repo["TEMPLATE_SENSES"][problem_type]
        if reading.sense != wanted:
            lines.append("  FAIL  %s is a %s problem -> 422 OBJECTIVE_MISMATCH (nothing queued, nothing billed)"
                         % (problem_type, wanted))
            return False, lines
        lines.append("  ok    matches problem_type %s (%s)" % (problem_type, wanted))
    return True, lines


# --------------------------------------------------------------------------
# builders - one per shape.  Each returns (data, audit, notes).
# --------------------------------------------------------------------------

def _audit(path: str, source: str, locator: dict[str, Any], raw: str, kind: str) -> dict[str, Any]:
    """One traced value.

    ``locator`` says how to find the value in the source *without* trusting
    this run: a table cell (row + column), a matrix cell (i + j), a matrix
    label, a node list to re-derive, or a scalar the operator typed.  ``verify``
    resolves it against a cold re-read, so an audit that agrees with a wrong
    build is not possible - the audit never carries the value it is proving.
    """
    return {"path": path, "file": source, "locator": locator, "raw": raw, "kind": kind}


def build_knapsack(args: argparse.Namespace) -> tuple[dict, list[dict], list[str]]:
    headers, rows = read_table(args.input, args.sheet)
    mapping = resolve_map(headers, ["name", "weight", "value"], args.map, ["weight", "value"])
    check_size("knapsack", len(rows), "items", len(rows))
    items: list[dict] = []
    audit: list[dict] = []
    notes: list[str] = []
    name_col = mapping["name"]
    for index, row in enumerate(rows):
        line = index + 2
        name = parse_text(row[name_col], "%s row %d" % (args.input, line)) if name_col \
            else "item_%d" % (index + 1)
        weight, note_w = parse_number(row[mapping["weight"]], "%s row %d weight" % (args.input, line))
        value, note_v = parse_number(row[mapping["value"]], "%s row %d value" % (args.input, line))
        notes.extend(n for n in (note_w, note_v) if n)
        items.append({"name": name, "weight": weight, "value": value})
        if name_col:
            audit.append(_audit("items[%d].name" % index, args.input,
                                _cell(line, name_col), name, "string"))
        audit.append(_audit("items[%d].weight" % index, args.input,
                            _cell(line, mapping["weight"]), weight.text, "number"))
        audit.append(_audit("items[%d].value" % index, args.input,
                            _cell(line, mapping["value"]), value.text, "number"))
    if not name_col:
        notes.append("no name column found - items were numbered item_1..item_%d" % len(rows))
    capacity_raw = require_scalar(args.set, "capacity", "knapsack")
    capacity, note_c = parse_number(capacity_raw, "--set capacity")
    if note_c:
        notes.append(note_c)
    audit.append(_audit("capacity", "--set", {"type": "scalar"}, capacity.text, "number"))
    return {"items": items, "capacity": capacity}, audit, notes


def build_tsp(args: argparse.Namespace) -> tuple[dict, list[dict], list[str]]:
    labels, body = read_matrix(args.input, args.sheet)
    notes: list[str] = []
    label_source: Optional[tuple[str, str]] = None
    if not labels:
        if not args.input2:
            raise BuildError(
                "the matrix has no labels. Either label it (first row and first column "
                "are the city names, same order) or pass --in2 cities.csv with one name per row.")
        _, name_rows = read_table(args.input2, args.sheet2)
        first = list(name_rows[0].keys())[0]
        labels = [parse_text(r[first], "%s row %d" % (args.input2, i + 2))
                  for i, r in enumerate(name_rows)]
        label_source = (args.input2, first)
        notes.append("city names taken from %s column %r" % (args.input2, first))
        if len(labels) != len(body):
            raise BuildError("%d names but the matrix is %dx%d" % (len(labels), len(body), len(body)))
    if len(labels) < 3:
        raise BuildError("tsp needs at least 3 cities; this matrix has %d" % len(labels))
    check_size("tsp", len(labels) ** 2, "cities", len(labels))
    matrix: list[list[Raw]] = []
    audit: list[dict] = []
    for i, row in enumerate(body):
        out_row: list[Raw] = []
        for j, cell in enumerate(row):
            value, note = parse_number(cell, "%s cell [%s][%s]" % (args.input, labels[i], labels[j]))
            if note:
                notes.append(note)
            out_row.append(value)
            audit.append(_audit("distance_matrix[%d][%d]" % (i, j), args.input,
                                {"type": "matrix", "i": i, "j": j}, value.text, "number"))
        matrix.append(out_row)
    for i, city in enumerate(labels):
        if label_source is None:
            audit.append(_audit("cities[%d]" % i, args.input,
                                {"type": "matrix_label", "i": i}, city, "string"))
        else:
            audit.append(_audit("cities[%d]" % i, label_source[0],
                                _cell(i + 2, label_source[1]), city, "string"))
    return {"cities": labels, "distance_matrix": matrix}, audit, notes


def build_maxcut(args: argparse.Namespace) -> tuple[dict, list[dict], list[str]]:
    headers, rows = read_table(args.input, args.sheet)
    mapping = resolve_map(headers, ["u", "v", "edge_weight"], args.map, ["u", "v"])
    notes: list[str] = []
    audit: list[dict] = []
    edges: list[dict] = []
    order: list[str] = []
    for index, row in enumerate(rows):
        line = index + 2
        u = parse_text(row[mapping["u"]], "%s row %d %s" % (args.input, line, mapping["u"]))
        v = parse_text(row[mapping["v"]], "%s row %d %s" % (args.input, line, mapping["v"]))
        for node in (u, v):
            if node not in order:
                order.append(node)
        edge: dict[str, Any] = {"u": u, "v": v}
        audit.append(_audit("edges[%d].u" % index, args.input, _cell(line, mapping["u"]), u, "string"))
        audit.append(_audit("edges[%d].v" % index, args.input, _cell(line, mapping["v"]), v, "string"))
        if mapping.get("edge_weight"):
            weight, note = parse_number(row[mapping["edge_weight"]],
                                        "%s row %d weight" % (args.input, line))
            if note:
                notes.append(note)
            edge["weight"] = weight
            audit.append(_audit("edges[%d].weight" % index, args.input,
                                _cell(line, mapping["edge_weight"]), weight.text, "number"))
        edges.append(edge)
    if not mapping.get("edge_weight"):
        notes.append("no weight column found - every edge defaults to weight 1.0 (server default)")
    if args.input2:
        _, node_rows = read_table(args.input2, args.sheet2)
        first = list(node_rows[0].keys())[0]
        nodes = [parse_text(r[first], "%s row %d" % (args.input2, i + 2))
                 for i, r in enumerate(node_rows)]
        unknown = [n for n in order if n not in nodes]
        if unknown:
            raise BuildError("edges name nodes missing from %s: %s" % (args.input2, ", ".join(unknown)))
        notes.append("node list taken from %s (%d nodes)" % (args.input2, len(nodes)))
    else:
        nodes = order
        notes.append("node list derived from the edge table, in order of first appearance (%d nodes)"
                     % len(nodes))
    if len(nodes) < 2:
        raise BuildError("maxcut needs at least 2 nodes; this edge list has %d" % len(nodes))
    check_size("maxcut", len(nodes), "nodes", len(nodes))
    for i, node in enumerate(nodes):
        if args.input2:
            audit.append(_audit("nodes[%d]" % i, args.input2, _cell(i + 2, first), node, "string"))
        else:
            # not a single cell: verify re-derives the whole list from the edge
            # table (first appearance order) and compares it position by position
            audit.append(_audit("nodes[%d]" % i, args.input,
                                {"type": "derived_nodes", "i": i,
                                 "u": mapping["u"], "v": mapping["v"]}, node, "string"))
    return {"nodes": nodes, "edges": edges}, audit, notes


def build_portfolio(args: argparse.Namespace) -> tuple[dict, list[dict], list[str]]:
    headers, rows = read_table(args.input, args.sheet)
    mapping = resolve_map(headers, ["name", "expected_return"], args.map, ["expected_return"])
    notes: list[str] = []
    audit: list[dict] = []
    assets: list[dict] = []
    for index, row in enumerate(rows):
        line = index + 2
        name = parse_text(row[mapping["name"]], "%s row %d" % (args.input, line)) \
            if mapping.get("name") else "asset_%d" % (index + 1)
        ret, note = parse_number(row[mapping["expected_return"]],
                                 "%s row %d expected_return" % (args.input, line))
        if note:
            notes.append(note)
        assets.append({"name": name, "expected_return": ret})
        if mapping.get("name"):
            audit.append(_audit("assets[%d].name" % index, args.input,
                                _cell(line, mapping["name"]), name, "string"))
        audit.append(_audit("assets[%d].expected_return" % index, args.input,
                            _cell(line, mapping["expected_return"]), ret.text, "number"))
    if len(assets) < 2:
        raise BuildError("portfolio needs at least 2 assets; this table has %d rows" % len(assets))
    check_size("portfolio", len(assets), "assets", len(assets))
    if not args.input2:
        raise BuildError("portfolio needs the covariance matrix too: --in2 covariance.csv")
    labels, body = read_matrix(args.input2, args.sheet2)
    names = [a["name"] for a in assets]
    order = list(range(len(names)))
    if labels:
        if sorted(labels) != sorted(names):
            raise BuildError(
                "covariance labels do not match the asset names.\n  assets:     %s\n  covariance: %s"
                % (names, labels))
        if labels != names:
            order = [labels.index(n) for n in names]
            notes.append("covariance rows/columns reordered to the asset order (labels matched)")
    elif len(body) != len(names):
        raise BuildError("covariance is %dx%d but there are %d assets" % (len(body), len(body), len(names)))
    else:
        notes.append("covariance has no labels - assumed to be in the same order as the asset table")
    matrix: list[list[Raw]] = []
    for i in order:
        out_row: list[Raw] = []
        for j in order:
            value, note = parse_number(body[i][j], "%s cell [%d][%d]" % (args.input2, i + 1, j + 1))
            if note:
                notes.append(note)
            out_row.append(value)
            audit.append(_audit("covariance[%d][%d]" % (order.index(i), order.index(j)),
                                args.input2, {"type": "matrix", "i": i, "j": j},
                                value.text, "number"))
        matrix.append(out_row)
    budget_raw = require_scalar(args.set, "budget_k", "portfolio")
    budget, note_b = parse_int(budget_raw, "--set budget_k")
    if note_b:
        notes.append(note_b)
    data: dict[str, Any] = {"assets": assets, "covariance": matrix, "budget_k": budget}
    audit.append(_audit("budget_k", "--set", {"type": "scalar"}, budget.text, "number"))
    if "risk_aversion" in args.set:
        risk, note_r = parse_number(args.set["risk_aversion"], "--set risk_aversion")
        if note_r:
            notes.append(note_r)
        data["risk_aversion"] = risk
        audit.append(_audit("risk_aversion", "--set", {"type": "scalar"}, risk.text, "number"))
    else:
        notes.append("risk_aversion omitted - the server default 0.5 applies")
    return data, audit, notes


SLOT_SPLIT = re.compile(r"[;,|/\s]+")


def build_scheduling(args: argparse.Namespace) -> tuple[dict, list[dict], list[str]]:
    headers, rows = read_table(args.input, args.sheet)
    mapping = resolve_map(headers, ["name", "allowed_slots"], args.map, ["name"])
    notes: list[str] = []
    audit: list[dict] = []
    slots_raw = require_scalar(args.set, "n_slots", "scheduling")
    n_slots, note_n = parse_int(slots_raw, "--set n_slots")
    if note_n:
        notes.append(note_n)
    n = int(n_slots.text)
    tasks: list[dict] = []
    for index, row in enumerate(rows):
        line = index + 2
        name = parse_text(row[mapping["name"]], "%s row %d" % (args.input, line))
        if mapping.get("allowed_slots"):
            cell = row[mapping["allowed_slots"]].strip()
            if not cell:
                raise BuildError("%s row %d: allowed_slots is empty; every task needs at least one slot"
                                 % (args.input, line))
            pieces = [p for p in SLOT_SPLIT.split(cell) if p]
            slots: list[Raw] = []
            for piece in pieces:
                slot, note = parse_int(piece, "%s row %d allowed_slots" % (args.input, line))
                if note:
                    notes.append(note)
                if not 0 <= int(slot.text) < n:
                    raise BuildError("%s row %d: slot %s is outside [0, %d)"
                                     % (args.input, line, slot.text, n))
                slots.append(slot)
            audit.append(_audit("tasks[%d].allowed_slots" % index, args.input,
                                _cell(line, mapping["allowed_slots"]), cell, "slots"))
        else:
            slots = [Raw(str(s)) for s in range(n)]
        tasks.append({"name": name, "allowed_slots": slots})
        audit.append(_audit("tasks[%d].name" % index, args.input,
                            _cell(line, mapping["name"]), name, "string"))
    if not mapping.get("allowed_slots"):
        notes.append("no allowed_slots column - every task was given all %d slots" % n)
    # one variable per ALLOWED (task, slot) pair -- not per tasks x n_slots cell
    check_size("scheduling", sum(len(t["allowed_slots"]) for t in tasks), "tasks", len(tasks))
    data: dict[str, Any] = {"tasks": tasks, "n_slots": n_slots}
    if args.input2:
        _, conflict_rows = read_table(args.input2, args.sheet2)
        conflict_headers = list(conflict_rows[0].keys())
        cmap = resolve_map(conflict_headers, ["u", "v"], {}, ["u", "v"])
        known = {t["name"] for t in tasks}
        pairs: list[list[str]] = []
        for index, row in enumerate(conflict_rows):
            line = index + 2
            a = parse_text(row[cmap["u"]], "%s row %d" % (args.input2, line))
            b = parse_text(row[cmap["v"]], "%s row %d" % (args.input2, line))
            for task in (a, b):
                if task not in known:
                    raise BuildError("%s row %d names unknown task %r" % (args.input2, line, task))
            pairs.append([a, b])
            audit.append(_audit("conflicts[%d][0]" % index, args.input2,
                                _cell(line, cmap["u"]), a, "string"))
            audit.append(_audit("conflicts[%d][1]" % index, args.input2,
                                _cell(line, cmap["v"]), b, "string"))
        data["conflicts"] = pairs
        notes.append("%d conflict pairs read from %s" % (len(pairs), args.input2))
    audit.append(_audit("n_slots", "--set", {"type": "scalar"}, n_slots.text, "number"))
    return data, audit, notes


def require_scalar(given: dict[str, str], key: str, problem_type: str) -> str:
    if key not in given:
        raise BuildError(
            "%s needs the scalar %r, and a table cannot carry it. Add --set %s=<value>.\n"
            "This is the one thing CSV loses: the shape's scalars (capacity / budget_k / n_slots)."
            % (problem_type, key, key))
    return given[key]


def _cell(row: int, column: str) -> dict[str, Any]:
    """Locator for a table cell: 1-based file line, column name."""
    return {"type": "cell", "row": row, "column": column}


BUILDERS = {
    "tsp": build_tsp,
    "knapsack": build_knapsack,
    "maxcut": build_maxcut,
    "portfolio": build_portfolio,
    "scheduling": build_scheduling,
}


# --------------------------------------------------------------------------
# the server's own validators
# --------------------------------------------------------------------------

def load_repo() -> Optional[dict[str, Any]]:
    """Import the QOPT app package so checks run against the real rules.

    The skill lives at ``<repo>/.claude/skills/qopt-request-builder/scripts``,
    so the repository root is four levels up; ``QOPT_ROOT`` overrides that.
    Returns None when the package is not importable - the caller then says so
    rather than falling back to a private copy of the rules that could drift.
    """
    root = os.environ.get("QOPT_ROOT") or os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from app.api.schemas import JobSubmit
        from app.compiler import compile_ir
        from app.errors import QoptError
        from app.ir.model import TEMPLATE_DATA_MODELS
        from app.ir.sense import ACCEPTED_PHRASING, model_sense, read_sense
        from app.llm.formulator import formulate_from_template
        from app.llm.offline import formulate_offline
        from app.templates.registry import TEMPLATE_SENSES, infer_template_id
    except Exception:
        return None
    return {
        "root": root,
        "JobSubmit": JobSubmit,
        "compile_ir": compile_ir,
        "QoptError": QoptError,
        "TEMPLATE_DATA_MODELS": TEMPLATE_DATA_MODELS,
        "read_sense": read_sense,
        "model_sense": model_sense,
        "ACCEPTED_PHRASING": ACCEPTED_PHRASING,
        "formulate_from_template": formulate_from_template,
        "formulate_offline": formulate_offline,
        "TEMPLATE_SENSES": TEMPLATE_SENSES,
        "infer_template_id": infer_template_id,
    }


# --------------------------------------------------------------------------
# subcommands
# --------------------------------------------------------------------------

def cmd_inspect(args: argparse.Namespace) -> int:
    print("source: %s" % args.input)
    try:
        headers, rows = read_table(args.input, args.sheet)
        table_ok = True
    except BuildError as exc:
        headers, rows, table_ok = [], [], False
        print("  not readable as a row table: %s" % exc)
    if table_ok:
        print("  %d data rows, %d columns" % (len(rows), len(headers)))
        for header in headers:
            sample = [r[header] for r in rows[:3]]
            numeric = sum(1 for r in rows if LOOSE_NUMBER.match((r[header] or "").strip()))
            blank = sum(1 for r in rows if not (r[header] or "").strip())
            kind = "number" if numeric == len(rows) and rows else ("text" if numeric == 0 else "mixed")
            extra = ", %d blank" % blank if blank else ""
            print("    %-24s %-7s e.g. %s%s" % (header, kind, ", ".join(sample), extra))
    try:
        labels, body = read_matrix(args.input, args.sheet)
        print("  also reads as a %dx%d %s matrix" % (len(body), len(body),
                                                     "labelled" if labels else "unlabelled"))
        if labels:
            print("    labels: %s" % ", ".join(labels[:8]) + (" ..." if len(labels) > 8 else ""))
    except BuildError:
        labels, body = None, None
    print("")
    print("candidate shapes (docs/DATASET_FORMAT.md):")
    for shape, (keys, sense, blurb) in SHAPES.items():
        fit = _fit(shape, headers, rows, labels, body)
        print("  %-11s %-9s %-38s %s" % (shape, sense, blurb, fit))
    print("")
    print("next: pick the shape from the problem, not from the columns - the shape decides")
    print("      the model. Then run `build --type <shape> --in %s ...`" % args.input)
    return 0


def _fit(shape: str, headers: list[str], rows: list[dict], labels, body) -> str:
    if shape == "tsp":
        if body is not None:
            return "MATCHES: square %dx%d matrix%s" % (
                len(body), len(body), " with labels" if labels else ", unlabelled (--in2 for names)")
        return "no (needs a square distance matrix)"
    if shape == "portfolio" and body is not None:
        return "possible: this could be the covariance half (--in2)"
    if not headers:
        return "-"
    mapping = auto_map(headers, {"knapsack": ["name", "weight", "value"],
                                 "maxcut": ["u", "v", "edge_weight"],
                                 "portfolio": ["name", "expected_return"],
                                 "scheduling": ["name", "allowed_slots"],
                                 "tsp": ["name"]}[shape])
    found = {k: v for k, v in mapping.items() if v}
    required = {"knapsack": ["weight", "value"], "maxcut": ["u", "v"],
                "portfolio": ["expected_return"], "scheduling": ["name"], "tsp": []}[shape]
    if required and all(r in found for r in required):
        return "MATCHES: " + ", ".join("%s<-%s" % (k, v) for k, v in found.items())
    return "no (missing %s)" % ", ".join(r for r in required if r not in found)


def cmd_objective(args: argparse.Namespace) -> int:
    repo = load_repo()
    text = args.text or make_objective(args.type, args.lang, args.subject)
    print("problem_text:")
    print("  %s" % text)
    ok, lines = check_objective(text, args.type, repo)
    print("")
    for line in lines:
        print(line)
    if not ok and not args.text and repo is not None:
        raise BuildError("the bundled phrasing failed its own check - this is a bug in the skill")
    return 0 if ok else 1


def cmd_build(args: argparse.Namespace) -> int:
    repo = load_repo()
    problem_type = args.type
    if problem_type == "auto":
        raise BuildError(
            "name the shape explicitly: --type tsp|knapsack|maxcut|portfolio|scheduling.\n"
            "The shape decides the model, so it is settled from the problem, not guessed "
            "from the columns. `inspect` lists which shapes the columns could fit.")
    data, audit, notes = BUILDERS[problem_type](args)
    text = args.text or make_objective(problem_type, args.lang, args.subject)
    ok, lines = check_objective(text, problem_type, repo)
    if not ok:
        print("problem_text: %s" % text)
        for line in lines:
            print(line)
        raise BuildError("the objective sentence would be rejected; fix it before building")
    request: dict[str, Any] = {"problem_type": problem_type, "problem_text": text, "data": data}
    options: dict[str, Any] = {}
    if args.seed is not None:
        options["seed"] = args.seed
    if args.time_limit is not None:
        options["time_limit_s"] = args.time_limit
    if args.solver:
        options["solver"] = args.solver
    if options:
        request["options"] = options
    out = args.out or ("%s_request.json" % problem_type)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(jdump(request) + "\n")
    audit_path = out + ".audit.json"
    with open(audit_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"request": os.path.basename(out), "problem_type": problem_type,
                   "sources": sorted({a["file"] for a in audit if a["file"] != "--set"}),
                   "entries": audit}, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("wrote %s (%d bytes) and %s (%d traced values)"
          % (out, os.path.getsize(out), audit_path, len(audit)))
    print("")
    print("problem_text: %s" % text)
    for line in lines:
        print(line)
    if notes:
        print("")
        print("decisions made while building - state these to the user:")
        for note in notes:
            print("  - %s" % note)
    print("")
    print("now prove it: verify %s   then   check %s" % (out, out))
    return 0


def resolve_path(doc: Any, path: str) -> Any:
    """Follow ``items[0].weight`` through a parsed JSON document."""
    node = doc
    for token in re.findall(r"[^.\[\]]+", path):
        if isinstance(node, list):
            node = node[int(token)]
        else:
            node = node[token]
    return node


class _Sources:
    """Cold re-reads of the source files, cached per path."""

    def __init__(self) -> None:
        self.tables: dict[str, tuple[list[str], list[dict[str, str]]]] = {}
        self.matrices: dict[str, tuple[list[str], list[list[str]]]] = {}

    def table(self, path: str) -> tuple[list[str], list[dict[str, str]]]:
        if path not in self.tables:
            self.tables[path] = read_table(path)
        return self.tables[path]

    def matrix(self, path: str) -> tuple[list[str], list[list[str]]]:
        if path not in self.matrices:
            self.matrices[path] = read_matrix(path)
        return self.matrices[path]


def source_value(sources: _Sources, entry: dict) -> str:
    """The value the locator names, taken from a fresh read of the source.

    Never falls back to the audit's own copy: an audit that merely agreed with
    a bad build would then pass, and this function is the whole proof.
    """
    locator = entry.get("locator") or {}
    kind = locator.get("type")
    path = entry["file"]
    if kind == "scalar":
        return entry["raw"]
    if kind == "cell":
        _, rows = sources.table(path)
        index = int(locator["row"]) - 2
        if not 0 <= index < len(rows):
            raise BuildError("%s has no line %s any more" % (path, locator["row"]))
        column = locator["column"]
        if column not in rows[index]:
            raise BuildError("%s no longer has a column %r" % (path, column))
        return rows[index][column]
    if kind == "matrix":
        _, body = sources.matrix(path)
        return body[int(locator["i"])][int(locator["j"])]
    if kind == "matrix_label":
        labels, _ = sources.matrix(path)
        return labels[int(locator["i"])]
    if kind == "derived_nodes":
        _, rows = sources.table(path)
        order: list[str] = []
        for row in rows:
            for node in (row[locator["u"]].strip(), row[locator["v"]].strip()):
                if node not in order:
                    order.append(node)
        return order[int(locator["i"])]
    raise BuildError("unknown locator type %r in the audit" % kind)


def cmd_verify(args: argparse.Namespace) -> int:
    """Re-read the request and the sources cold, and prove nothing changed."""
    doc = json.loads(_read_text(args.request), parse_float=Decimal, parse_int=Decimal)
    audit_path = args.audit or (args.request + ".audit.json")
    audit = json.loads(_read_text(audit_path))
    data = doc.get("data")
    if data is None:
        raise BuildError("%s has no `data` object" % args.request)
    sources = _Sources()
    failures: list[str] = []
    respelled: list[str] = []
    counted: dict[str, int] = {}
    for entry in audit["entries"]:
        path, kind = entry["path"], entry["kind"]
        locator_type = (entry.get("locator") or {}).get("type", "?")
        counted[locator_type] = counted.get(locator_type, 0) + 1
        try:
            emitted = resolve_path(data, path)
        except (KeyError, IndexError, ValueError, TypeError):
            failures.append("%s: this path is not in the request" % path)
            continue
        try:
            expected = source_value(sources, entry)
        except (BuildError, IndexError, KeyError) as exc:
            failures.append("%s: cannot re-read the source (%s)" % (path, exc))
            continue
        if kind == "string":
            if emitted != expected.strip():
                failures.append("%s: request has %r, source has %r" % (path, emitted, expected))
        elif kind == "slots":
            pieces = [p for p in SLOT_SPLIT.split(expected) if p]
            try:
                if [Decimal(str(x)) for x in emitted] != [Decimal(p) for p in pieces]:
                    failures.append("%s: request has [%s], source cell says [%s]"
                                    % (path, ", ".join(str(x) for x in emitted), ", ".join(pieces)))
            except (InvalidOperation, TypeError):
                failures.append("%s: source cell %r is not a slot list" % (path, expected))
        else:
            source_text = expected.strip()
            try:
                if Decimal(str(emitted)) != Decimal(source_text):
                    failures.append("%s: request has %s, source has %s"
                                    % (path, emitted, source_text))
                elif str(emitted) != source_text and JSON_NUMBER.match(source_text):
                    # same value, different spelling: not a data change, but the
                    # request is no longer a literal copy - say so rather than
                    # letting a silent respelling hide behind a PASS
                    respelled.append("%s: request writes %s where the source wrote %s"
                                     % (path, emitted, source_text))
            except (InvalidOperation, TypeError):
                failures.append("%s: source cell %r is not numeric" % (path, source_text))
    print("verify %s" % args.request)
    print("  audit:   %s (%d traced values)" % (audit_path, len(audit["entries"])))
    print("  sources: %s" % (", ".join(audit["sources"]) or "none"))
    for locator_type in sorted(counted):
        label = {"cell": "table cells re-read from the file",
                 "matrix": "matrix cells re-read from the file",
                 "matrix_label": "matrix labels re-read from the file",
                 "derived_nodes": "node names re-derived from the edge table",
                 "scalar": "scalars you typed on the command line (not in any file)"}.get(
                     locator_type, locator_type)
        print("    %4d %s" % (counted[locator_type], label))
    if failures:
        print("  FAIL - %d mismatch(es):" % len(failures))
        for failure in failures[:40]:
            print("    %s" % failure)
        return 1
    print("  PASS - every traced value in the request equals its source, read fresh")
    print("  PASS - nothing was rounded, rescaled, unit-converted, imputed or invented")
    if respelled:
        print("  note - %d value(s) are numerically equal but spelled differently than the"
              " source (trailing zeros, exponent form). No data changed:" % len(respelled))
        for line in respelled[:10]:
            print("    %s" % line)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    repo = load_repo()
    payload = json.loads(_read_text(args.request))
    print("check %s" % args.request)
    if repo is None:
        print("  SKIPPED - the QOPT app package is not importable from here, so this would")
        print("            only be a copy of the rules, not the rules. Run it from the repo")
        print("            (or set QOPT_ROOT=<repo>) to get a real answer.")
        return 1
    print("  validators: %s" % os.path.join(repo["root"], "app"))
    problem_type = payload.get("problem_type", "auto")

    try:
        submit = repo["JobSubmit"].model_validate(payload)
        print("  ok    JobSubmit: accepted (problem_type=%s, problem_text %d chars, data %d keys)"
              % (submit.problem_type, len(submit.problem_text), len(submit.data)))
    except Exception as exc:
        print("  FAIL  JobSubmit -> 422 VALIDATION_ERROR")
        for line in str(exc).splitlines():
            print("        %s" % line)
        return 1

    data = payload["data"]
    resolved = problem_type
    if problem_type == "auto":
        resolved = repo["infer_template_id"](data) or "auto"
        print("  ok    dataset shape names its own template: %s" % resolved)
    if resolved in repo["TEMPLATE_DATA_MODELS"]:
        try:
            repo["TEMPLATE_DATA_MODELS"][resolved].model_validate(data)
            print("  ok    %s dataset schema: every field in range" % resolved)
        except Exception as exc:
            print("  FAIL  %s dataset schema -> 422 DATASET_INVALID" % resolved)
            for line in str(exc).splitlines()[:20]:
                print("        %s" % line)
            return 1

    ok, lines = check_objective(payload["problem_text"], resolved if resolved != "auto" else None, repo)
    for line in lines:
        print(line)
    if not ok:
        return 1

    try:
        if resolved in repo["TEMPLATE_DATA_MODELS"]:
            ir = repo["formulate_from_template"](resolved, data).ir
        elif resolved == "generic":
            from app.llm.formulator import lower_formulation, parse_formulation

            body = dict(data)
            body.setdefault("kind", "generic")
            ir = lower_formulation(parse_formulation(body), source="template", prompt_version=None)
        else:
            ir = repo["formulate_offline"](payload["problem_text"], data).ir
        print("  ok    formulated: %d IR variables, %d constraints"
              % (len(ir.variables) + len(getattr(ir, "integer_variables", [])), len(ir.constraints)))
    except Exception as exc:
        print("  FAIL  formulate -> %s" % getattr(exc, "error_code", type(exc).__name__))
        print("        %s" % str(exc).splitlines()[0])
        for issue in (getattr(exc, "errors", None) or [])[:10]:
            print("        %s at %s: %s" % (issue.get("code", "?"), issue.get("path", "?"),
                                            issue.get("message", "")))
        return 1

    built = repo["model_sense"](ir)
    stated = repo["read_sense"](payload["problem_text"]).sense
    if stated and built and stated != built:
        print("  FAIL  the model built from this data is a %s problem, the sentence asks to %s"
              " -> 422 OBJECTIVE_MISMATCH" % (built, stated))
        return 1
    print("  ok    objective direction agrees with the built model (%s)" % built)

    cap = int(args.max_vars)
    try:
        compiled = repo["compile_ir"](ir, max_vars=cap)
    except Exception as exc:
        code = getattr(exc, "error_code", type(exc).__name__)
        print("  FAIL  compile -> %s" % code)
        print("        %s" % str(exc).splitlines()[0])
        details = getattr(exc, "details", None)
        if isinstance(details, dict) and details:
            print("        details: %s" % json.dumps(details)[:400])
        return 1
    print("  ok    compiled: %d binary variables (QOPT_MAX_VARS %d), %d proved penalties"
          % (compiled.n_binary_vars, cap, len(compiled.penalty_report)))
    for warning in getattr(compiled, "warnings", [])[:6]:
        print("  note  %s" % warning)
    print("")
    print("  PASS - this request would be accepted by POST /v1/jobs.")
    print("         (Formulation, validation and compilation only - the same ground")
    print("          POST /v1/formulate covers. It does not solve.)")
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _kv(pairs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise BuildError("expected key=value, got %r" % pair)
        key, value = pair.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="qopt_build_request.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="read a file and say which shapes it could fit")
    p_inspect.add_argument("input")
    p_inspect.add_argument("--sheet")

    p_obj = sub.add_parser("objective", help="write or check the problem_text sentence")
    p_obj.add_argument("--type", required=True, choices=sorted(SHAPES))
    p_obj.add_argument("--lang", default="en", choices=["en", "ms"])
    p_obj.add_argument("--subject", help="the quantity in the customer's own words, e.g. 'freight cost'")
    p_obj.add_argument("--text", help="check this sentence instead of generating one")

    p_build = sub.add_parser("build", help="build the request JSON from a dataset")
    p_build.add_argument("--type", required=True, choices=sorted(SHAPES) + ["auto"])
    p_build.add_argument("--in", dest="input", required=True)
    p_build.add_argument("--in2", dest="input2", help="second file: cities / nodes / covariance / conflicts")
    p_build.add_argument("--sheet")
    p_build.add_argument("--sheet2")
    p_build.add_argument("--map", action="append", default=[], metavar="FIELD=COLUMN")
    p_build.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                         help="scalars a table cannot carry: capacity, budget_k, n_slots, risk_aversion")
    p_build.add_argument("--text", help="your own problem_text (checked before anything is written)")
    p_build.add_argument("--lang", default="en", choices=["en", "ms"])
    p_build.add_argument("--subject")
    p_build.add_argument("--seed", type=int)
    p_build.add_argument("--time-limit", type=float, dest="time_limit")
    p_build.add_argument("--solver", choices=["auto", "exact", "annealer", "qaoa", "hardware"])
    p_build.add_argument("-o", "--out")

    p_check = sub.add_parser("check", help="run the server's own validators on a request")
    p_check.add_argument("request")
    p_check.add_argument("--max-vars", type=int, default=DEFAULT_MAX_VARS, dest="max_vars",
                         help="the deployment's QOPT_MAX_VARS (default %d)" % DEFAULT_MAX_VARS)

    p_verify = sub.add_parser("verify", help="prove every value came from a source cell")
    p_verify.add_argument("request")
    p_verify.add_argument("--audit")

    args = parser.parse_args(argv)
    if getattr(args, "map", None) is not None and args.command == "build":
        args.map = _kv(args.map)
        args.set = _kv(args.set)
    handlers = {"inspect": cmd_inspect, "objective": cmd_objective, "build": cmd_build,
                "check": cmd_check, "verify": cmd_verify}
    return handlers[args.command](args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BuildError as error:
        print("REFUSED: %s" % error, file=sys.stderr)
        sys.exit(2)
