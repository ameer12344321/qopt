"""The entity index: what every column of an uploaded table holds, read once.

The formulation engine (FORMULATOR_V4) names the rows a rule is about by
their exact names ("frozen prawns", not "the prawns"), binds template fields
to columns by their exact names, and quotes figures from the customer's text.
This index is what the names and columns are checked against
(``app/llm/trace_checks.py``) and what the engine is shown as
``<entity_index>`` (``app/llm/prompts.py``).

Two properties the checks rely on:

* **Same reading as the mapping layer.**  Rows come from
  ``intake.iter_dataset_rows`` in file order -- the order ``build_data``
  turns them into items, so row *i* here is item *i* there -- and every cell
  is normalised exactly as ``mapping._text`` normalises a name
  (``str(v).strip()``), so a name that passes here is byte-identical to the
  one in the built model.
* **Bounded, and honest about the bound.**  A column with more distinct
  values than ``track_cap`` stops being tracked and is flagged ``overflow``;
  a scan stopped by the row backstop is flagged ``rows_complete=False``.
  Either way the checks then say "cannot tell" (``None``) rather than "not
  there", and the lowering step re-verifies names against the built model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from app.datasets.tabular import to_number


def cell_text(value: Any) -> str:
    """A cell as the mapping layer reads a name (blank for ``None``)."""
    return "" if value is None else str(value).strip()


@dataclass
class ColumnIndex:
    """What one column holds."""

    name: str
    non_blank: int = 0
    blank: int = 0
    numeric: int = 0
    #: numeric cells that are whole numbers
    integer: int = 0
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    first_blank_row: Optional[int] = None
    #: first non-blank cell that is not a number (row numbers count the header as 1)
    first_text_row: Optional[int] = None
    #: value -> [count, first row], in first-appearance order
    values: dict[str, list[int]] = field(default_factory=dict)
    #: more distinct values than were tracked
    overflow: bool = False

    @property
    def is_numeric(self) -> bool:
        return self.non_blank > 0 and self.numeric == self.non_blank

    @property
    def distinct(self) -> Optional[int]:
        """Distinct non-blank values, or ``None`` when the column overflowed."""
        return None if self.overflow else len(self.values)

    def count(self, value: str) -> int:
        entry = self.values.get(value)
        return entry[0] if entry else 0


@dataclass
class EntityIndex:
    columns: dict[str, ColumnIndex]
    n_rows: int
    #: False when the row backstop stopped the scan before the end of the file
    rows_complete: bool = True

    def column(self, name: str) -> Optional[ColumnIndex]:
        return self.columns.get(name)

    def has_value(self, column: str, value: str) -> Optional[bool]:
        """True / False, or None when the index cannot tell (overflow, or a
        scan stopped early)."""
        col = self.columns.get(column)
        if col is None:
            return False
        if value in col.values:
            return True
        if col.overflow or not self.rows_complete:
            return None
        return False

    def value_count(self, column: str, value: str) -> Optional[int]:
        """Rows holding ``value`` in ``column``, or None when unknown.  A
        count of 2 or more is conclusive; a count of 1 is exact only when
        ``rows_complete``."""
        col = self.columns.get(column)
        if col is None:
            return 0
        if value in col.values:
            return col.values[value][0]
        if col.overflow or not self.rows_complete:
            return None
        return 0


def build_entity_index(
    rows: Iterable[dict[str, Any]],
    columns: list[str],
    *,
    track_cap: int,
    max_rows: int,
    total_budget: Optional[int] = None,
) -> EntityIndex:
    """Stream ``rows`` once and index every column.

    ``track_cap`` bounds the distinct values tracked per column and
    ``total_budget`` (default ``4 * track_cap``) across all columns; a column
    that would pass either is marked ``overflow``.  ``max_rows`` is the scan
    backstop.
    """
    budget = int(total_budget if total_budget is not None else 4 * track_cap)
    index = {c: ColumnIndex(c) for c in columns}
    tracked = 0
    n = 0
    complete = True
    for rownum, row in enumerate(rows, start=2):  # row 1 is the header
        if n >= max_rows:
            complete = False
            break
        n += 1
        for name, col in index.items():
            raw = row.get(name)
            text = cell_text(raw)
            if text == "":
                col.blank += 1
                if col.first_blank_row is None:
                    col.first_blank_row = rownum
                continue
            col.non_blank += 1
            number = to_number(raw)
            if number is not None:
                col.numeric += 1
                if float(number).is_integer():
                    col.integer += 1
                col.minimum = number if col.minimum is None else min(col.minimum, number)
                col.maximum = number if col.maximum is None else max(col.maximum, number)
            elif col.first_text_row is None:
                col.first_text_row = rownum
            if col.overflow:
                continue
            entry = col.values.get(text)
            if entry is not None:
                entry[0] += 1
                continue
            if len(col.values) >= track_cap or tracked >= budget:
                col.overflow = True
                continue
            col.values[text] = [1, rownum]
            tracked += 1
    return EntityIndex(columns=index, n_rows=n, rows_complete=complete)


__all__ = ["ColumnIndex", "EntityIndex", "build_entity_index", "cell_text"]
