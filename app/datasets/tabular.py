"""Streaming readers for uploaded dataset blobs.

The contract every reader here keeps: **peak memory is bounded by one row (or
one preview window), never by the file**.  A 40 GB CSV profiles in constant
memory and materializes in constant memory; only the model that comes out the
other end has to fit in RAM, and that is bounded by ``QOPT_MAX_VARS``.

Formats
-------
``csv`` / ``tsv``  fully streamed.  The delimiter is sniffed from the first
    ``SNIFF_BYTES`` and can be overridden per dataset.
``ndjson``         fully streamed, one JSON object per line.
``json``           NOT streamable without a pull parser, so a whole-file
    ``json.load`` is used under the ``QOPT_MAX_JSON_OBJECT_BYTES`` guard.  A
    caller who needs an unbounded file must send csv/tsv/ndjson; the refusal
    says so rather than pretending otherwise.

Encoding: UTF-8 (BOM tolerated) first, then cp1252 -- between them they cover
every spreadsheet export we have seen.  The encoding actually used is recorded
in the profile, so nothing is silently mojibaked.
"""

from __future__ import annotations

import csv
import io
import json
import os
from typing import Any, Iterator, Optional

SNIFF_BYTES = 64 * 1024
ENCODINGS: tuple[str, ...] = ("utf-8-sig", "cp1252")
DELIMITERS = ",;\t|"
#: csv's own field limit is 128 KB; a single cell legitimately larger than
#: this is pathological, but the reader should fail with our message, not
#: with csv's bare _csv.Error.
FIELD_LIMIT = 4 * 1024 * 1024

TABLE_KINDS = ("csv", "tsv", "ndjson")


class DatasetReadError(Exception):
    """The blob cannot be read as the format it claims to be."""


def _raise_field_limit() -> None:
    try:
        csv.field_size_limit(FIELD_LIMIT)
    except OverflowError:  # pragma: no cover - platform dependent
        csv.field_size_limit(2 ** 31 - 1)


def detect_format(filename: str, head: bytes) -> str:
    """Pick a reader from the extension, falling back to the first bytes."""
    ext = os.path.splitext(str(filename or ""))[1].lower()
    if ext in (".csv",):
        return "csv"
    if ext in (".tsv", ".tab"):
        return "tsv"
    if ext in (".ndjson", ".jsonl"):
        return "ndjson"
    if ext in (".json",):
        return "json"
    text = head.lstrip()[:1]
    if text in (b"[", b"{"):
        # one object per line is ndjson; a single document is json
        first_line = head.split(b"\n", 1)[0].strip()
        if first_line.endswith(b"}") and b"\n" in head:
            return "ndjson"
        return "json"
    return "csv"


def decode_head(head: bytes) -> tuple[str, str]:
    """Return ``(text, encoding)`` for a leading slice, never raising.

    The slice may cut a multi-byte character in half, so decoding errors at
    the very end are ignored for sniffing purposes only; the real read uses a
    whole-file decoder and reports genuine encoding failures.
    """
    for enc in ENCODINGS:
        try:
            return head.decode(enc), enc
        except UnicodeDecodeError:
            try:
                return head.decode(enc, errors="ignore"), enc
            except Exception:  # noqa: BLE001 - pragmatic; try the next codec
                continue
    return head.decode("utf-8", errors="replace"), "utf-8"


def sniff_delimiter(text: str, default: str = ",") -> str:
    """Sniff a delimiter from sample text; ``default`` when nothing is clear.

    csv.Sniffer is tried first, then a header-consistency count.  The count is
    the tie-breaker that matters in practice: a file whose header has 7 commas
    and whose rows each have 7 commas is comma-delimited whatever else it
    contains.
    """
    sample = text[:SNIFF_BYTES]
    if not sample.strip():
        return default
    try:
        return csv.Sniffer().sniff(sample, delimiters=DELIMITERS).delimiter
    except Exception:  # noqa: BLE001 - Sniffer raises bare csv.Error a lot
        pass
    lines = [ln for ln in sample.splitlines() if ln.strip()][:20]
    if not lines:
        return default
    best, best_score = default, 0
    for cand in DELIMITERS:
        counts = [ln.count(cand) for ln in lines]
        if counts[0] == 0:
            continue
        # consistent across lines beats merely frequent
        consistent = sum(1 for c in counts if c == counts[0])
        score = consistent * 100 + counts[0]
        if score > best_score:
            best, best_score = cand, score
    return best


def _open_text(path: str, encoding: str) -> io.TextIOWrapper:
    return open(path, "r", encoding=encoding, newline="")


def _pick_encoding(path: str) -> str:
    with open(path, "rb") as fh:
        head = fh.read(SNIFF_BYTES)
    _, enc = decode_head(head)
    return enc


def _dedupe(columns: list[str]) -> list[str]:
    """Column names must be unique to key a row dict; duplicates get a suffix
    rather than silently shadowing each other."""
    seen: dict[str, int] = {}
    out: list[str] = []
    for i, raw in enumerate(columns):
        name = str(raw).strip() or f"column_{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        out.append(name)
    return out


def _looks_numeric(value: Any) -> bool:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return True
    text = str(value).strip().replace(",", "")
    if not text:
        return False
    try:
        float(text)
        return True
    except ValueError:
        return False


def to_number(value: Any) -> Optional[float]:
    """Best-effort numeric read; ``None`` when the cell is not a number.

    Mirrors the dashboard's ``toNum``: thousands separators and surrounding
    whitespace are tolerated, everything else is a miss (and a miss is
    reported by the mapping layer, never silently coerced to 0).
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("_", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# row iteration
# ---------------------------------------------------------------------------


def iter_rows(
    path: str,
    fmt: str,
    delimiter: str = ",",
    encoding: str = "utf-8-sig",
    columns: Optional[list[str]] = None,
) -> Iterator[dict[str, Any]]:
    """Yield one dict per data row.  Constant memory for csv/tsv/ndjson."""
    if fmt in ("csv", "tsv"):
        _raise_field_limit()
        with _open_text(path, encoding) as fh:
            reader = csv.reader(fh, delimiter=delimiter)
            try:
                header = next(reader)
            except StopIteration:
                return
            names = columns or _dedupe(list(header))
            width = len(names)
            for row in reader:
                if not row or (len(row) == 1 and not str(row[0]).strip()):
                    continue
                if len(row) < width:
                    row = list(row) + [""] * (width - len(row))
                yield {names[i]: row[i] for i in range(width)}
        return
    if fmt == "ndjson":
        with _open_text(path, encoding) as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError as exc:
                    raise DatasetReadError(
                        f"line {lineno} is not valid JSON: {exc}"
                    ) from None
                if not isinstance(obj, dict):
                    raise DatasetReadError(
                        f"line {lineno} is a {type(obj).__name__}, not a JSON object; "
                        "NDJSON must carry one row object per line"
                    )
                yield obj
        return
    raise DatasetReadError(f"{fmt} is not a row-oriented format")


def load_json_object(path: str, max_bytes: int) -> Any:
    """Whole-file ``json.load`` under an explicit byte guard."""
    size = os.path.getsize(path)
    if max_bytes and size > max_bytes:
        raise DatasetReadError(
            f"this file is {size:,} bytes and .json is not a streamable format, so the "
            f"whole document has to be parsed in memory (limit {max_bytes:,} bytes, "
            "QOPT_MAX_JSON_OBJECT_BYTES). Re-export it as CSV or NDJSON "
            "(one JSON object per line), which stream with no size limit at all"
        )
    enc = _pick_encoding(path)
    with _open_text(path, enc) as fh:
        try:
            return json.load(fh)
        except ValueError as exc:
            raise DatasetReadError(f"JSON parse error: {exc}") from None


# ---------------------------------------------------------------------------
# profiling
# ---------------------------------------------------------------------------


def profile(path: str, filename: str, preview_rows: int, max_json_bytes: int) -> dict[str, Any]:
    """Read the blob once and describe it.

    Returns the dict stored as ``datasets.profile_json`` and handed back by
    ``GET /v1/datasets/{id}`` -- everything a mapping UI needs (columns, which
    of them are numeric, a preview window, the row count) and nothing that
    grows with the file.
    """
    with open(path, "rb") as fh:
        head = fh.read(SNIFF_BYTES)
    fmt = detect_format(filename, head)
    text, encoding = decode_head(head)

    if fmt == "json":
        obj = load_json_object(path, max_json_bytes)
        return profile_json_document(obj, preview_rows)

    delimiter = "\t" if fmt == "tsv" else (sniff_delimiter(text) if fmt == "csv" else ",")

    columns: list[str] = []
    preview: list[dict[str, Any]] = []
    numeric_hits: dict[str, int] = {}
    non_empty: dict[str, int] = {}
    n_rows = 0

    if fmt in ("csv", "tsv"):
        _raise_field_limit()
        with _open_text(path, encoding) as fh:
            reader = csv.reader(fh, delimiter=delimiter)
            try:
                header = next(reader)
            except StopIteration:
                raise DatasetReadError("the file is empty") from None
            columns = _dedupe(list(header))
            if not columns:
                raise DatasetReadError("the header row is empty")
            width = len(columns)
            for row in reader:
                if not row or (len(row) == 1 and not str(row[0]).strip()):
                    continue
                n_rows += 1
                if len(row) < width:
                    row = list(row) + [""] * (width - len(row))
                if n_rows <= preview_rows:
                    preview.append({columns[i]: row[i] for i in range(width)})
                # numeric detection samples the head; a column is numeric when
                # every non-empty cell it showed us parsed as a number
                if n_rows <= 200:
                    for i in range(width):
                        cell = row[i]
                        if str(cell).strip() == "":
                            continue
                        non_empty[columns[i]] = non_empty.get(columns[i], 0) + 1
                        if _looks_numeric(cell):
                            numeric_hits[columns[i]] = numeric_hits.get(columns[i], 0) + 1
    else:  # ndjson
        for row in iter_rows(path, "ndjson", encoding=encoding):
            n_rows += 1
            for key in row:
                if key not in columns:
                    columns.append(str(key))
            if n_rows <= preview_rows:
                preview.append({k: scalar(v) for k, v in row.items()})
            if n_rows <= 200:
                for key, cell in row.items():
                    if cell is None or str(cell).strip() == "":
                        continue
                    non_empty[key] = non_empty.get(key, 0) + 1
                    if _looks_numeric(cell):
                        numeric_hits[key] = numeric_hits.get(key, 0) + 1
        # ndjson rows may be ragged; pad the preview so the UI sees a rectangle
        preview = [{c: r.get(c, "") for c in columns} for r in preview]

    if not columns:
        raise DatasetReadError("no columns were found")

    numeric = [c for c in columns if non_empty.get(c, 0) > 0 and numeric_hits.get(c, 0) == non_empty[c]]
    return {
        "kind": "table",
        "format": fmt,
        "encoding": encoding,
        "delimiter": delimiter,
        "columns": columns,
        "numeric_columns": numeric,
        "n_rows": n_rows,
        "n_columns": len(columns),
        "preview": preview,
        "preview_truncated": n_rows > len(preview),
    }


def scalar(value: Any) -> Any:
    """A JSON cell flattened to something a table cell can hold."""
    return value if isinstance(value, (str, int, float, bool)) or value is None else json.dumps(value)


def profile_json_document(obj: Any, preview_rows: int) -> dict[str, Any]:
    """A .json blob is either a table (array of rows) or a ready-made object."""
    if isinstance(obj, list):
        if not obj:
            raise DatasetReadError("the JSON array is empty")
        if all(isinstance(r, dict) for r in obj):
            columns: list[str] = []
            for row in obj:
                for key in row:
                    if key not in columns:
                        columns.append(str(key))
            rows = [{c: scalar(r.get(c, "")) for c in columns} for r in obj]
        elif all(isinstance(r, list) for r in obj):
            columns = _dedupe([str(c) for c in obj[0]])
            rows = [
                {columns[i]: (r[i] if i < len(r) else "") for i in range(len(columns))}
                for r in obj[1:]
            ]
        else:
            raise DatasetReadError(
                "a JSON array must hold row objects or row arrays, not a mixture"
            )
        numeric_hits: dict[str, int] = {}
        non_empty: dict[str, int] = {}
        for row in rows[:200]:
            for key, cell in row.items():
                if cell is None or str(cell).strip() == "":
                    continue
                non_empty[key] = non_empty.get(key, 0) + 1
                if _looks_numeric(cell):
                    numeric_hits[key] = numeric_hits.get(key, 0) + 1
        numeric = [c for c in columns if non_empty.get(c, 0) > 0 and numeric_hits.get(c, 0) == non_empty[c]]
        return {
            "kind": "table",
            "format": "json",
            "encoding": "utf-8",
            "delimiter": None,
            "columns": columns,
            "numeric_columns": numeric,
            "n_rows": len(rows),
            "n_columns": len(columns),
            "preview": rows[:preview_rows],
            "preview_truncated": len(rows) > preview_rows,
        }
    if isinstance(obj, dict):
        return {
            "kind": "object",
            "format": "json",
            "encoding": "utf-8",
            "delimiter": None,
            "columns": [],
            "numeric_columns": [],
            "n_rows": 0,
            "n_columns": 0,
            "top_level_keys": sorted(str(k) for k in obj.keys()),
            "preview": [],
            "preview_truncated": False,
        }
    raise DatasetReadError(f"unsupported JSON shape: a bare {type(obj).__name__}")


__all__ = [
    "DatasetReadError",
    "TABLE_KINDS",
    "detect_format",
    "iter_rows",
    "profile_json_document",
    "scalar",
    "load_json_object",
    "profile",
    "sniff_delimiter",
    "to_number",
]
