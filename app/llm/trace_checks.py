"""Server-side checks on a traced formulation (FORMULATOR_V4).

The formulation prompt tells the engine: "Code checks your output before
anything is solved: quotes are matched against the text character by
character, entity names against the dataset, numbers against their quotes,
and every sentence of the text must be covered."  This module is that code.

``check_trace`` returns ``[{code, path, message}]`` -- the shape the
formulator's single repair round sends back to the engine -- and an empty
list when the trace is sound.  It runs twice for every solved trace: once
right after the engine answers (``POST /v1/formulate``) and again, with no
model call, when the customer sends the confirmed trace back to
``POST /v1/jobs``.  The second run is what binds a confirmation to the text
and the dataset it was made against: an edited figure, entity or quote, or a
sentence added to the text afterwards, fails it.

Besides the four promised checks, the trace is checked for everything the
lowering step relies on (columns exist and hold numbers, patterns are
supported for the chosen kind and carry the fields they need, references
resolve) and for the honesty rules the prompt states (no number that the
text does not contain, a direction that matches the text, a restatement that
names every figure and entity it models).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Iterable, Optional

from app.datasets.entities import EntityIndex
from app.ir.sense import read_sense
from app.llm.explainer import iter_number_spans
from app.llm.trace import (
    ALL_ROWS_PATTERNS,
    BINDING_SPECS,
    BONUS_PATTERNS,
    K_PATTERNS,
    LINEAR_PATTERNS,
    PATTERN_SUPPORT,
    SideConstraint,
    TracedFormulation,
)
from app.templates.registry import TEMPLATE_SENSES

Issue = dict[str, str]

READY = "ready"
NEEDS_ANSWER = "needs_answer"


# ---------------------------------------------------------------------------
# context
# ---------------------------------------------------------------------------


def canonical_text(text: str) -> str:
    """The text quotes are matched against: line endings unified, no-break
    spaces made plain, outer whitespace trimmed.  Nothing else changes."""
    return str(text).replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ").strip()


@dataclass
class TraceContext:
    """Everything a trace is checked against."""

    text: str
    columns: list[str]
    index: EntityIndex
    sample_rows: list[dict[str, Any]] = field(default_factory=list)
    #: the second file's columns, or None when no second file was supplied
    secondary_columns: Optional[list[str]] = None
    secondary_n_rows: int = 0

    @property
    def has_secondary(self) -> bool:
        return self.secondary_columns is not None

    @property
    def n_rows(self) -> int:
        return self.index.n_rows


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------


def occurrences(text: str, quote: str) -> list[tuple[int, int]]:
    """Every ``(start, end)`` at which ``quote`` occurs in ``text``."""
    out: list[tuple[int, int]] = []
    if not quote:
        return out
    start = text.find(quote)
    while start >= 0:
        out.append((start, start + len(quote)))
        start = text.find(quote, start + 1)
    return out


def _overlap(a: Iterable[tuple[int, int]], b: Iterable[tuple[int, int]]) -> bool:
    b = list(b)
    return any(s1 < e2 and s2 < e1 for s1, e1 in a for s2, e2 in b)


def _splits_number(text: str, start: int, end: int) -> bool:
    """True when a quote at ``[start, end)`` cuts a number in two."""
    def digit(i: int) -> bool:
        return 0 <= i < len(text) and text[i].isdigit()

    left = digit(start) and (digit(start - 1) or (start >= 1 and text[start - 1] in ".," and digit(start - 2)))
    right = digit(end - 1) and (digit(end) or (end < len(text) and text[end] in ".," and digit(end + 1)))
    return left or right


#: Words that end with a full stop without ending a sentence.
_ABBREVIATIONS = frozenset({
    "e.g", "i.e", "etc", "vs", "cf", "approx", "no", "nos", "dr", "mr", "mrs", "ms",
    "prof", "st", "sdn", "bhd", "dll", "dsb", "cth", "jln", "jl", "tel", "hj", "tn", "pn",
})
_TRAILING_WORD = re.compile(r"([A-Za-z][A-Za-z.]*)$")
_CLOSERS = ".!?\"')]}»”’"


def split_sentences(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of every sentence: split at line breaks and at
    ``.``/``!``/``?`` followed by whitespace, but not after an abbreviation
    ("e.g.", "Sdn. Bhd.", "dll.") or an initial, and never inside a number
    (a decimal point is not followed by whitespace)."""
    spans: list[tuple[int, int]] = []

    def add(s: int, e: int) -> None:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if any(ch.isalnum() for ch in text[s:e]):
            spans.append((s, e))

    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\n":
            add(start, i)
            start = i + 1
            i += 1
            continue
        if ch in ".!?":
            j = i + 1
            while j < n and text[j] in _CLOSERS:
                j += 1
            if j >= n or text[j].isspace():
                if ch == "." and _is_abbreviation(text[start:i]):
                    i = j
                    continue
                add(start, j)
                start = j
            i = j
            continue
        i += 1
    add(start, n)
    return spans


def _is_abbreviation(before: str) -> bool:
    match = _TRAILING_WORD.search(before)
    if not match:
        return False
    word = match.group(1).lower().rstrip(".")
    return word in _ABBREVIATIONS or (len(word) == 1 and word.isalpha() and before[-1:].isupper())


# ---------------------------------------------------------------------------
# numbers
# ---------------------------------------------------------------------------

_MULTIPLIER = re.compile(
    r"\s?(k|ribu|thousand|juta|million|bilion|billion)\b", re.IGNORECASE
)
_MULTIPLIER_VALUES = {
    "k": 1000, "ribu": 1000, "thousand": 1000,
    "juta": 1_000_000, "million": 1_000_000,
    "bilion": 1_000_000_000, "billion": 1_000_000_000,
}

#: 0-20 in English and Bahasa Melayu.
NUMBER_WORDS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20,
    "kosong": 0, "sifar": 0, "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5,
    "enam": 6, "tujuh": 7, "lapan": 8, "sembilan": 9, "sepuluh": 10, "sebelas": 11,
    "dua belas": 12, "tiga belas": 13, "empat belas": 14, "lima belas": 15,
    "enam belas": 16, "tujuh belas": 17, "lapan belas": 18, "sembilan belas": 19,
    "dua puluh": 20,
}
_NUMBER_WORD = re.compile(
    r"\b(" + "|".join(sorted((re.escape(w) for w in NUMBER_WORDS), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
#: "A or B but not both" -> exactly_k with k = 1, though the text holds no "1".
_NOT_BOTH = re.compile(r"\bnot\s+both\b|\b(?:bukan|tidak|tak)\s+kedua", re.IGNORECASE)
#: Requirement / constraint / question ids are labels, not figures.
_ID_TOKEN = re.compile(r"\b[RCQ][1-9][0-9]{0,3}\b")


def _token_value(token: str) -> Optional[Fraction]:
    t = token.strip()
    negative = t[:1] in ("-", "−")
    t = t.lstrip("+-−").rstrip("%")
    t = re.sub(r"(st|nd|rd|th)$", "", t).replace(",", "")
    try:
        value = Fraction(Decimal(t))
    except (InvalidOperation, ValueError):
        return None
    return -value if negative else value


def as_fraction(value: Any) -> Optional[Fraction]:
    """An exact value for a number the engine emitted (``0.15`` is 3/20)."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        if isinstance(value, int):
            return Fraction(value)
        return Fraction(Decimal(repr(float(value))))
    except (InvalidOperation, ValueError, OverflowError):
        return None


def numbers_in(text: str) -> set[Fraction]:
    """Every value ``text`` states: digit tokens (thousands separators, a
    percent sign taken literally, a k / ribu / juta / million multiplier also
    applied) and the number words 0-20 in English and Malay."""
    values: set[Fraction] = set()
    for _start, end, token, _sci in iter_number_spans(text):
        value = _token_value(token)
        if value is None:
            continue
        values.update((value, abs(value)))
        mult = _MULTIPLIER.match(text, end)
        if mult:
            values.add(abs(value) * _MULTIPLIER_VALUES[mult.group(1).lower()])
    for match in _NUMBER_WORD.finditer(text):
        values.add(Fraction(NUMBER_WORDS[match.group(1).lower()]))
    return values


def _fmt(value: Any) -> str:
    frac = as_fraction(value)
    if frac is None:
        return str(value)
    return str(int(frac)) if frac.denominator == 1 else f"{float(frac):g}"


# ---------------------------------------------------------------------------
# units: a figure stated in one unit against a column in another
# ---------------------------------------------------------------------------

_UNIT_WORDS: dict[str, tuple[str, str]] = {}
for _dim, _canon, _words in (
    ("mass", "kg", ("kg", "kgs", "kilo", "kilos", "kilogram", "kilograms", "kilogramme", "kilogrammes")),
    ("mass", "g", ("g", "gram", "grams", "gramme", "grammes")),
    ("mass", "t", ("tonne", "tonnes", "ton", "tons", "tan")),
    ("mass", "lb", ("lb", "lbs", "pound", "pounds")),
    ("length", "km", ("km", "kilometre", "kilometres", "kilometer", "kilometers")),
    ("length", "m", ("metre", "metres", "meter", "meters")),
    ("length", "mi", ("mile", "miles", "batu")),
    ("time", "h", ("h", "hr", "hrs", "hour", "hours", "jam")),
    ("time", "min", ("min", "mins", "minute", "minutes", "minit")),
    ("time", "s", ("sec", "secs", "second", "seconds", "saat")),
    ("time", "day", ("day", "days", "hari")),
    ("volume", "l", ("l", "litre", "litres", "liter", "liters")),
    ("volume", "ml", ("ml",)),
    ("money", "myr", ("rm", "myr", "ringgit")),
    ("money", "usd", ("usd", "$")),
    ("money", "sgd", ("sgd",)),
):
    for _w in _words:
        _UNIT_WORDS[_w] = (_dim, _canon)
del _dim, _canon, _words, _w

#: column-name tokens that are units only in a column name ("distance_m")
_COLUMN_ONLY_UNITS = {"m": ("length", "m"), "t": ("mass", "t"), "s": ("time", "s")}


def _quote_units(quote: str) -> set[tuple[str, str]]:
    units: set[tuple[str, str]] = set()
    for start, end, _token, _sci in iter_number_spans(quote):
        after = re.match(r"\s?([A-Za-z$]+)", quote[end:])
        before = re.search(r"([A-Za-z$]+)\s?$", quote[:start])
        for match in (after, before):
            if match:
                unit = _UNIT_WORDS.get(match.group(1).lower())
                if unit:
                    units.add(unit)
    return units


def _column_units(column: str) -> set[tuple[str, str]]:
    units: set[tuple[str, str]] = set()
    for token in re.split(r"[^a-z$]+", column.lower()):
        unit = _UNIT_WORDS.get(token) or _COLUMN_ONLY_UNITS.get(token)
        if unit:
            units.add(unit)
    return units


def unit_mismatch(quote: str, column: str) -> Optional[tuple[str, str]]:
    """``(quote unit, column unit)`` when the quote states the figure in a
    different unit of the same kind as the column's name declares."""
    column_units = _column_units(column)
    for dim, unit in _quote_units(quote):
        same_dim = {u for d, u in column_units if d == dim}
        if same_dim and unit not in same_dim:
            return unit, sorted(same_dim)[0]
    return None


# ---------------------------------------------------------------------------
# shared checks
#
# Pure functions returning ``[{code, path, message}]``: the traced
# formulation's ``_Checker`` below calls them, and so does the assisted
# check (``app/llm/assist_checks.py``), so a quote, a mention, a figure or a
# sentence is judged by the same code on both routes.  A side constraint is
# read by attribute (``pattern``, ``mentions``, ``group``, ``k``,
# ``coef_column``, ``rhs``, ``value``), so any model carrying those works.
# ---------------------------------------------------------------------------


def _issue(code: str, path: str, message: str) -> Issue:
    return {"code": code, "path": path, "message": message}


def check_duplicate_ids(groups: Iterable[tuple[str, Iterable[Any]]]) -> list[Issue]:
    """DUPLICATE_ID for every id used twice within one list."""
    issues: list[Issue] = []
    for label, items in groups:
        seen: set[str] = set()
        for i, item in enumerate(items):
            if item.id in seen:
                issues.append(_issue("DUPLICATE_ID", f"{label}[{i}].id",
                                     f"id {item.id!r} is used twice; ids must be unique"))
            seen.add(item.id)
    return issues


def check_quote_fields(text: str, fields: Iterable[tuple[str, str]]) -> list[Issue]:
    """Every ``(path, quote)`` must be copied from ``text`` and must not cut a
    number in two."""
    issues: list[Issue] = []
    folded = re.sub(r"\s+", " ", text).casefold()
    for path, quote in fields:
        spans = occurrences(text, quote)
        if not spans:
            hint = (
                " It differs from the text only in case or spacing: copy it exactly."
                if re.sub(r"\s+", " ", quote).casefold() in folded else ""
            )
            issues.append(_issue("QUOTE_NOT_VERBATIM", path,
                                 f"{quote!r} is not copied character by character from problem_text.{hint}"))
        elif all(_splits_number(text, s, e) for s, e in spans):
            issues.append(_issue("QUOTE_SPLITS_NUMBER", path,
                                 f"{quote!r} starts or ends in the middle of a number; quote the whole number"))
    return issues


def rule_quotes(p: str, sc: Any) -> list[tuple[str, str]]:
    """``(path, quote)`` for every quote a side constraint carries."""
    quoted: list[tuple[str, str]] = [
        (f"{p}.mentions[{j}].quote", m.quote) for j, m in enumerate(sc.mentions)
    ]
    for attr in ("group", "k", "rhs", "value"):
        obj = getattr(sc, attr, None)
        if obj is not None:
            quoted.append((f"{p}.{attr}.quote", obj.quote))
    return quoted


def check_rule_quotes_inside(text: str, p: str, sc: Any, requirement_id: str,
                             spans: list[tuple[int, int]]) -> list[Issue]:
    """A rule's own quotes lie inside the quote of the requirement it serves."""
    issues: list[Issue] = []
    for path, quote in rule_quotes(p, sc):
        occ = occurrences(text, quote)
        if occ and spans and not _overlap(occ, spans):
            issues.append(_issue("QUOTE_OUTSIDE_REQUIREMENT", path,
                                 f"{quote!r} must lie inside the quote of requirement {requirement_id}"))
    return issues


def check_pattern_fields(p: str, sc: Any) -> list[Issue]:
    """PATTERN_FIELDS_INVALID when a pattern lacks a field it needs or
    carries one it does not use."""
    problems: list[str] = []
    group = getattr(sc, "group", None)
    value = getattr(sc, "value", None)
    n_mentions = len(sc.mentions)
    if sc.pattern in ("requires", "pair_bonus"):
        if n_mentions != 2:
            problems.append("needs exactly two mentions")
        if group is not None:
            problems.append("takes no group")
    elif sc.pattern == "not_together":
        if n_mentions < 2 and group is None:
            problems.append("needs at least two rows (two mentions, or a group)")
    elif sc.pattern in ("include", "exclude"):
        if n_mentions == 0 and group is None:
            problems.append("needs the rows it is about (mentions or a group)")
    if (sc.k is None) == (sc.pattern in K_PATTERNS):
        problems.append("needs k" if sc.k is None else "takes no k")
    linear = sc.pattern in LINEAR_PATTERNS
    if linear and (sc.coef_column is None or sc.rhs is None):
        problems.append("needs coef_column and rhs")
    if not linear and (sc.coef_column is not None or sc.rhs is not None):
        problems.append("takes no coef_column or rhs")
    if (value is None) == (sc.pattern in BONUS_PATTERNS):
        problems.append("needs value" if value is None else "takes no value")
    if problems:
        return [_issue("PATTERN_FIELDS_INVALID", p, f"{sc.pattern} " + "; ".join(problems))]
    return []


def suggest_name(col: Any, entity: str, quote: str) -> str:
    """`` (did you mean 'x'?)`` when a value differs only in case or spacing."""
    if col is None:
        return ""
    wanted = {entity.casefold().strip(), quote.casefold().strip()}
    for value in col.values:
        if value.casefold() in wanted:
            return f" (did you mean {value!r}?)"
    return ""


def check_mentions(p: str, sc: Any, index: EntityIndex, column: str,
                   where: Optional[str] = None) -> list[Issue]:
    """Every mentioned entity is exactly one row of ``column``.  ``where``
    names the column in messages (default ``column 'x'``)."""
    issues: list[Issue] = []
    place = where if where is not None else f"column {column!r}"
    col = index.column(column)
    seen: set[str] = set()
    for j, m in enumerate(sc.mentions):
        path = f"{p}.mentions[{j}].entity"
        if m.entity in seen:
            issues.append(_issue("DUPLICATE_MENTION", path, f"{m.entity!r} is mentioned twice in {sc.id}"))
        seen.add(m.entity)
        known = index.has_value(column, m.entity)
        if known is False:
            issues.append(_issue("ENTITY_UNKNOWN", path,
                                 f"{m.entity!r} is not a name in {place}{suggest_name(col, m.entity, m.quote)}. "
                                 "Copy the name exactly from <entity_index>; if no row matches, set the "
                                 "requirement to needs_answer and ask"))
        elif known:
            count = index.value_count(column, m.entity) or 0
            if count > 1:
                issues.append(_issue("ENTITY_AMBIGUOUS", path,
                                     f"{m.entity!r} names {count} rows in {place}; set the "
                                     "requirement to needs_answer and ask which one is meant"))
    return issues


def scope_bound(sc: Any, index: EntityIndex, n_rows: int) -> Optional[int]:
    """An upper bound on how many rows a rule's scope holds (None = unknown)."""
    group = getattr(sc, "group", None)
    if not sc.mentions and group is None:
        return n_rows if sc.pattern in ALL_ROWS_PATTERNS else 0
    total = len({m.entity for m in sc.mentions})
    if group is not None:
        count = index.value_count(group.column, group.value.strip())
        if count is None:
            return None
        total += count
    return total


def check_satisfiable(p: str, sc: Any, index: EntityIndex, n_rows: int) -> list[Issue]:
    """Counts a scope can never meet, and a pair bonus that is not a bonus."""
    issues: list[Issue] = []
    if sc.k is not None and sc.pattern in ("at_least_k", "exactly_k"):
        bound = scope_bound(sc, index, n_rows)
        if bound is not None and sc.k.value > bound:
            issues.append(_issue("CONSTRAINT_UNSATISFIABLE", f"{p}.k",
                                 f"{sc.pattern} asks for {sc.k.value} rows, but its scope holds at most {bound}"))
    value = getattr(sc, "value", None)
    if sc.pattern in BONUS_PATTERNS and value is not None and not value.value > 0:
        issues.append(_issue("NUMBER_OUT_OF_RANGE", f"{p}.value.value", "a pair_bonus value must be greater than 0"))
    return issues


def check_include_exclude(side_constraints: list[Any]) -> list[Issue]:
    """A row one rule requires and another excludes."""
    issues: list[Issue] = []
    included: dict[str, str] = {}
    for sc in side_constraints:
        if sc.pattern == "include":
            for m in sc.mentions:
                included.setdefault(m.entity, sc.id)
    for i, sc in enumerate(side_constraints):
        if sc.pattern != "exclude":
            continue
        for j, m in enumerate(sc.mentions):
            if m.entity in included:
                issues.append(_issue("CONSTRAINT_CONFLICT", f"side_constraints[{i}].mentions[{j}]",
                                     f"{m.entity!r} is required by {included[m.entity]} and excluded by {sc.id}; "
                                     "no answer can satisfy both, so ask which rule holds"))
    return issues


def rule_figures(side_constraints: list[Any]) -> list[tuple[str, Any, str, bool]]:
    """``(path, value, quote, implicit_one_ok)`` for every figure a rule carries."""
    out: list[tuple[str, Any, str, bool]] = []
    for i, sc in enumerate(side_constraints):
        p = f"side_constraints[{i}]"
        if sc.k is not None:
            implicit = sc.pattern == "exactly_k" and sc.k.value == 1
            out.append((f"{p}.k", sc.k.value, sc.k.quote, implicit))
        for attr in ("rhs", "value"):
            obj = getattr(sc, attr, None)
            if obj is not None:
                out.append((f"{p}.{attr}", obj.value, obj.quote, False))
    return out


def check_figures_in_quotes(figures: Iterable[tuple[str, Any, str, bool]]) -> list[Issue]:
    """Every figure appears in its own quote ("not both" stands for 1)."""
    issues: list[Issue] = []
    for path, value, quote, implicit_ok in figures:
        wanted = as_fraction(value)
        if wanted is None:
            continue
        if wanted in numbers_in(quote):
            continue
        if implicit_ok and _NOT_BOTH.search(quote):
            continue
        issues.append(_issue("NUMBER_NOT_IN_QUOTE", f"{path}.value",
                             f"{_fmt(value)} does not appear in its quote {quote!r}; quote the words that state "
                             "the number, or leave the field null and ask for it"))
    return issues


def check_coverage(text: str, covered: list[tuple[int, int]]) -> list[Issue]:
    """Every sentence and every figure of the text lies inside some
    requirement quote."""
    issues: list[Issue] = []
    for s, e in split_sentences(text):
        if not _overlap([(s, e)], covered):
            issues.append(_issue("UNCOVERED_SENTENCE", "requirements",
                                 f"the sentence {text[s:e]!r} is not covered by any requirement quote; "
                                 "add a requirement for it (context if it states no rule)"))
    for s, e, token, _sci in iter_number_spans(text):
        if not any(rs <= s and e <= re_ for rs, re_ in covered):
            issues.append(_issue("UNCOVERED_NUMBER", "requirements",
                                 f"the figure {token!r} in the text lies outside every requirement quote"))
    return issues


def unsupported_numbers(prose: str, allowed: set[Fraction], id_token: re.Pattern = _ID_TOKEN) -> list[str]:
    """The number tokens of ``prose`` that ``allowed`` does not hold (ids
    matching ``id_token`` are labels, not figures)."""
    cleaned = id_token.sub(" ", prose)
    bad: list[str] = []
    for _s, _e, token, _sci in iter_number_spans(cleaned):
        value = _token_value(token)
        if value is None or (value in allowed or abs(value) in allowed):
            continue
        if token not in bad:
            bad.append(token)
    return bad


def check_prose_numbers(checks: Iterable[tuple[str, str, str]], allowed: set[Fraction],
                        id_token: re.Pattern = _ID_TOKEN, *, source: str = "problem_text",
                        rule: str = "never write a number the text does not state") -> list[Issue]:
    """``(code, path, prose)``: every number the prose writes is allowed."""
    issues: list[Issue] = []
    for code, path, prose in checks:
        bad = unsupported_numbers(prose, allowed, id_token)
        if bad:
            issues.append(_issue(code, path, f"{', '.join(bad[:5])} does not appear in {source}; {rule}"))
    return issues


def check_restatement(restatement: str, figures: Iterable[tuple[str, Any, str, bool]],
                      side_constraints: list[Any]) -> list[Issue]:
    """The restatement states every modelled figure and names every row (and
    group) a rule is about, as the dataset names it."""
    issues: list[Issue] = []
    stated = numbers_in(restatement)
    folded = restatement.casefold()
    for path, value, quote, implicit_ok in figures:
        wanted = as_fraction(value)
        if wanted is None or wanted in stated:
            continue
        if implicit_ok and _NOT_BOTH.search(quote):
            continue
        issues.append(_issue("RESTATEMENT_MISSING_FIGURE", "restatement",
                             f"the restatement never states {_fmt(value)} ({path}); it must say every modelled rule"))
    # The row itself must be named, as the dataset names it: the customer's
    # own words ("udang beku") cannot reveal a wrong mapping, the row name
    # ("frozen prawns (udang beku)") can -- and a confirmation edited to
    # point the same words at another row stops matching what was confirmed.
    for i, sc in enumerate(side_constraints):
        for j, m in enumerate(sc.mentions):
            if m.entity.casefold() not in folded:
                issues.append(_issue("RESTATEMENT_MISSING_ENTITY", "restatement",
                                     f"the restatement never names the row {m.entity!r} "
                                     f"(side_constraints[{i}].mentions[{j}]); name each row as <entity_index> "
                                     f"does, with the customer's words beside it if they differ"))
        group = getattr(sc, "group", None)
        if group is not None and group.value.casefold() not in folded:
            issues.append(_issue("RESTATEMENT_MISSING_ENTITY", "restatement",
                                 f"the restatement never names the group {group.value!r} "
                                 f"(side_constraints[{i}].group)"))
    return issues


# ---------------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------------


def trace_status(trace: TracedFormulation) -> str:
    """``needs_answer`` while any question is blocking, else ``ready``."""
    return NEEDS_ANSWER if trace.blocking_questions() else READY


def check_trace(trace: TracedFormulation, ctx: TraceContext) -> list[Issue]:
    """Every problem with ``trace`` against ``ctx``; empty when it is sound."""
    checker = _Checker(trace, ctx)
    checker.run()
    return checker.issues


class _Checker:
    def __init__(self, trace: TracedFormulation, ctx: TraceContext) -> None:
        self.t = trace
        self.ctx = ctx
        self.text = ctx.text
        self.issues: list[Issue] = []
        self.kind = trace.kind
        self.spec = BINDING_SPECS[self.kind]
        self.bindings = trace.binding_dict()
        self.blocking = bool(trace.blocking_questions())
        self.requirements = {r.id: r for r in reversed(trace.requirements)}
        self.constraint_ids = {sc.id for sc in trace.side_constraints}
        self.constraint_owner = {sc.id: sc.requirement_id for sc in reversed(trace.side_constraints)}
        self.questioned = {q.requirement_id for q in trace.open_questions}
        self.req_spans = {r.id: occurrences(self.text, r.quote) for r in trace.requirements}
        name = self.bindings.get("name")
        self.name_column: Optional[str] = (
            name.get("column") if isinstance(name, dict) and self.kind in ("knapsack", "portfolio", "generic")
            else None
        )

    def add(self, code: str, path: str, message: str) -> None:
        issue = {"code": code, "path": path, "message": message}
        if issue not in self.issues:
            self.issues.append(issue)

    def add_all(self, issues: Iterable[Issue]) -> None:
        for issue in issues:
            self.add(issue["code"], issue["path"], issue["message"])

    def run(self) -> None:
        self.check_ids()
        self.check_quotes()
        self.check_direction()
        self.check_bindings()
        for i, sc in enumerate(self.t.side_constraints):
            self.check_side_constraint(i, sc)
        self.check_conflicts()
        self.check_requirements()
        self.check_figures()
        self.check_coverage()
        self.check_text_numbers()
        self.check_restatement()

    # -- ids ------------------------------------------------------------------

    def check_ids(self) -> None:
        self.add_all(check_duplicate_ids((
            ("requirements", self.t.requirements),
            ("side_constraints", self.t.side_constraints),
            ("open_questions", self.t.open_questions),
        )))

    # -- quotes ---------------------------------------------------------------

    def quote_fields(self) -> list[tuple[str, str]]:
        fields: list[tuple[str, str]] = [("direction.quote", self.t.direction.quote)]
        for i, r in enumerate(self.t.requirements):
            fields.append((f"requirements[{i}].quote", r.quote))
        for name, bound in self.bindings.items():
            if isinstance(bound, dict) and "quote" in bound:
                fields.append((f"base.bindings.{name}.quote", bound["quote"]))
        for i, sc in enumerate(self.t.side_constraints):
            fields.extend(rule_quotes(f"side_constraints[{i}]", sc))
        return fields

    def check_quotes(self) -> None:
        self.add_all(check_quote_fields(self.text, self.quote_fields()))

    # -- direction ------------------------------------------------------------

    def check_direction(self) -> None:
        sense = self.t.direction.sense
        stated = read_sense(self.text).sense
        if stated is not None and stated != sense:
            self.add("DIRECTION_MISMATCH", "direction.sense",
                     f"problem_text asks to {stated}, but direction.sense is {sense}")
        quoted = read_sense(self.t.direction.quote).sense
        if quoted is not None and quoted != sense:
            self.add("DIRECTION_QUOTE_CONTRADICTS", "direction.quote",
                     f"the direction quote says {quoted}, but direction.sense is {sense}")
        fixed = TEMPLATE_SENSES.get(self.kind)
        if fixed is not None and fixed != sense:
            self.add("DIRECTION_TEMPLATE_MISMATCH", "base.kind",
                     f"the {self.kind} template can only {fixed}; a request to {sense} needs "
                     "another base kind (generic chooses a subset of rows in either direction)")
        objective_spans = [
            span for r in self.t.requirements if r.kind == "objective" for span in self.req_spans[r.id]
        ]
        spans = occurrences(self.text, self.t.direction.quote)
        if spans and not _overlap(spans, objective_spans):
            self.add("QUOTE_OUTSIDE_REQUIREMENT", "direction.quote",
                     "the direction quote must lie inside the quote of an objective requirement")

    # -- bindings -------------------------------------------------------------

    def check_bindings(self) -> None:
        missing: list[str] = []
        for f in self.spec.fields:
            bound = self.bindings.get(f.name)
            path = f"base.bindings.{f.name}"
            if bound is None:
                if f.required:
                    missing.append(f.name)
                continue
            if f.kind == "column":
                column = bound["column"]
                if column not in self.ctx.columns:
                    self.add("UNKNOWN_COLUMN", f"{path}.column",
                             f"{column!r} is not a column of this dataset; the columns are "
                             f"{', '.join(repr(c) for c in self.ctx.columns[:40])}")
                elif f.numeric:
                    self._require_numeric(column, f"{path}.column")
            else:
                self._check_scalar_range(f.name, bound.get("value"), path)
        if self.kind == "tsp":
            self._check_tsp_layout()
        if missing and not self.blocking:
            for name in missing:
                self.add("BINDING_MISSING", f"base.bindings.{name}",
                         f"{self.kind} needs {name}; bind it, or leave it null and ask a blocking "
                         "question for it")
        if self.spec.secondary_required and not self.ctx.has_secondary and not self.blocking:
            self.add("SECONDARY_MISSING", "base.kind",
                     f"{self.kind} needs a second file ({self.spec.secondary}) and none was "
                     "supplied; ask for it with a blocking question")

    def _require_numeric(self, column: str, path: str) -> None:
        col = self.ctx.index.column(column)
        if col is not None and col.non_blank and not col.is_numeric:
            where = f" (row {col.first_text_row} holds text)" if col.first_text_row else ""
            self.add("COLUMN_NOT_NUMERIC", path, f"column {column!r} does not hold numbers{where}")

    def _check_scalar_range(self, name: str, value: Any, path: str) -> None:
        if value is None:
            return
        n = self.ctx.n_rows
        bad = None
        if name == "capacity" and not value > 0:
            bad = "the capacity must be greater than 0"
        elif name == "risk_aversion" and value < 0:
            bad = "risk_aversion must be 0 or more"
        elif name == "n_slots" and value < 1:
            bad = "n_slots must be at least 1"
        elif name == "budget_k" and not (1 <= value < max(n, 2)):
            bad = f"budget_k must be at least 1 and less than the {n} assets"
        if bad:
            self.add("NUMBER_OUT_OF_RANGE", f"{path}.value", bad)

    def _check_tsp_layout(self) -> None:
        b = self.bindings
        matrix = b.get("city") is not None
        long_fields = [b.get(k) is not None for k in ("origin", "destination", "distance")]
        if matrix and not any(long_fields):
            first = self.ctx.columns[0] if self.ctx.columns else None
            if b["city"]["column"] != first:
                self.add("TSP_LAYOUT", "base.bindings.city",
                         f"the matrix layout reads city names from the first column ({first!r}); "
                         "bind city to it, or use the long layout (origin, destination, distance)")
        elif all(long_fields) and not matrix:
            pass
        elif not self.blocking:
            self.add("TSP_LAYOUT", "base.bindings",
                     "bind either city alone (matrix layout) or all of origin, destination and "
                     "distance (long layout)")

    # -- side constraints -----------------------------------------------------

    def check_side_constraint(self, i: int, sc: SideConstraint) -> None:
        p = f"side_constraints[{i}]"
        supported = PATTERN_SUPPORT[self.kind]
        if sc.pattern not in supported:
            allowed = ", ".join(supported) if supported else (
                "none: a hard rule here must be a needs_answer requirement with a question"
            )
            self.add("PATTERN_NOT_SUPPORTED", f"{p}.pattern",
                     f"{sc.pattern} is not supported on {self.kind}; supported: {allowed}")
            return
        self.add_all(check_pattern_fields(p, sc))

        req = self.t.requirement(sc.requirement_id)
        if req is None:
            self.add("DANGLING_REF", f"{p}.requirement_id",
                     f"no requirement has id {sc.requirement_id!r}")
        else:
            if sc.id not in req.model_refs:
                self.add("CONSTRAINT_NOT_REFERENCED", f"{p}.requirement_id",
                         f"requirement {req.id} must list {sc.id} in its model_refs")
            if sc.pattern in BONUS_PATTERNS:
                if req.kind not in ("soft", "objective"):
                    self.add("SOFT_AS_HARD", f"{p}.requirement_id",
                             f"{sc.pattern} is a weighted preference; it belongs to a soft or "
                             f"objective requirement, not a {req.kind} one")
            elif req.kind != "hard":
                self.add("SOFT_AS_HARD", f"{p}.requirement_id",
                         f"{sc.pattern} is a rule that must hold; it belongs to a hard requirement, "
                         f"not a {req.kind} one (a preference without a weight is not_modelled)")
            spans = self.req_spans.get(req.id) or []
            self.add_all(check_rule_quotes_inside(self.text, p, sc, req.id, spans))

        self._check_mentions(p, sc)
        if sc.group is not None:
            self._check_group(p, sc)
        if sc.coef_column is not None:
            if sc.coef_column not in self.ctx.columns:
                self.add("UNKNOWN_COLUMN", f"{p}.coef_column",
                         f"{sc.coef_column!r} is not a column of this dataset")
            else:
                self._require_numeric(sc.coef_column, f"{p}.coef_column")
        self.add_all(check_satisfiable(p, sc, self.ctx.index, self.ctx.n_rows))

    def _check_mentions(self, p: str, sc: SideConstraint) -> None:
        if not sc.mentions:
            return
        if self.name_column is None:
            self.add("ENTITY_NO_NAME_COLUMN", f"{p}.mentions",
                     "mentions name rows by the name column, so base.bindings.name must be bound")
            return
        self.add_all(check_mentions(p, sc, self.ctx.index, self.name_column))

    def _check_group(self, p: str, sc: SideConstraint) -> None:
        g = sc.group
        assert g is not None
        if g.column not in self.ctx.columns:
            self.add("UNKNOWN_COLUMN", f"{p}.group.column", f"{g.column!r} is not a column of this dataset")
            return
        known = self.ctx.index.has_value(g.column, g.value.strip())
        if known is False:
            col = self.ctx.index.column(g.column)
            listing = ""
            if col is not None and not col.overflow and len(col.values) <= 30:
                listing = "; its values are " + ", ".join(repr(v) for v in col.values)
            self.add("GROUP_VALUE_UNKNOWN", f"{p}.group.value",
                     f"{g.value!r} does not occur in column {g.column!r}"
                     f"{suggest_name(col, g.value, g.quote)}{listing}")

    def check_conflicts(self) -> None:
        self.add_all(check_include_exclude(self.t.side_constraints))

    # -- requirements ---------------------------------------------------------

    def check_requirements(self) -> None:
        bound = {name for name, b in self.bindings.items() if b is not None}
        for i, r in enumerate(self.t.requirements):
            p = f"requirements[{i}]"
            if r.kind in ("context", "out_of_scope") and r.status != "not_modelled":
                self.add("STATUS_INVALID", f"{p}.status", f"a {r.kind} requirement is not_modelled")
            if r.status == "modelled" and not r.model_refs:
                self.add("STATUS_INVALID", f"{p}.model_refs",
                         "a modelled requirement lists what implements it (objective, base.<field>, C1, ...)")
            if r.status == "not_modelled":
                if not (r.reason or "").strip():
                    self.add("STATUS_INVALID", f"{p}.reason", "a not_modelled requirement gives its reason")
                if r.model_refs:
                    self.add("STATUS_INVALID", f"{p}.model_refs", "a not_modelled requirement lists no model_refs")
            if r.status == "needs_answer" and r.id not in self.questioned:
                self.add("STATUS_INVALID", f"{p}.status",
                         f"a needs_answer requirement has a question in open_questions for {r.id}")
            if r.kind == "hard" and r.status == "not_modelled" and r.id not in self.questioned:
                self.add("HARD_REQUIREMENT_UNHANDLED", p,
                         "a hard rule is modelled, or has a question asking for what is missing")
            for j, ref in enumerate(r.model_refs):
                if ref in self.constraint_ids:
                    owner = self.constraint_owner.get(ref)
                    if owner != r.id:
                        self.add("CONSTRAINT_OWNER_MISMATCH", f"{p}.model_refs[{j}]",
                                 f"{ref} belongs to requirement {owner}; a requirement cites only its own "
                                 "side constraints (a sentence that repeats another rule is context)")
                    continue
                if ref == "objective":
                    continue
                if ref.startswith("base.") and ref[5:] in bound:
                    continue
                self.add("DANGLING_REF", f"{p}.model_refs[{j}]",
                         f"{ref!r} is not objective, a bound base.<field> or a side constraint id")
            if r.kind == "hard" and r.status == "modelled" and not self._implements(r):
                self.add("HARD_NOT_IMPLEMENTED", f"{p}.model_refs",
                         f"{r.id} is a hard rule marked modelled, but nothing in {r.model_refs} enforces "
                         "it: cite its own side constraint (a C<n> whose requirement_id is "
                         f"{r.id}) or the base field that carries its limit (a figure quoted from "
                         "this sentence, such as base.capacity). The objective never enforces a rule; "
                         "if no supported pattern can, set it to needs_answer with a question")
        objective = [r for r in self.t.requirements if r.kind == "objective"]
        if not any(r.status in ("modelled", "needs_answer") for r in objective):
            self.add("OBJECTIVE_UNMODELLED", "requirements",
                     "the objective sentence is a requirement of kind objective, modelled with model_refs [objective]")
        elif not self.blocking and not any(
            r.status == "modelled" and "objective" in r.model_refs for r in objective
        ):
            self.add("OBJECTIVE_UNMODELLED", "requirements",
                     "an objective requirement must list objective in its model_refs")
        for i, q in enumerate(self.t.open_questions):
            if q.requirement_id not in self.requirements:
                self.add("DANGLING_REF", f"open_questions[{i}].requirement_id",
                         f"no requirement has id {q.requirement_id!r}")
        refs = {ref for r in self.t.requirements for ref in r.model_refs}
        for f in self.spec.fields:
            if f.kind != "column" and self.bindings.get(f.name) is not None and f"base.{f.name}" not in refs:
                self.add("BINDING_UNREFERENCED", f"base.bindings.{f.name}",
                         f"no requirement lists base.{f.name}; the figure must come from a requirement")

    def _implements(self, r: Any) -> bool:
        """Does anything in a hard requirement's model_refs enforce it?  Its
        own side constraint does; so does a base figure quoted from inside
        its own sentence (the capacity of "the van can carry 90 kg"), and a
        base column, which the template's own structure uses (every city
        once, allowed slots).  The objective never does."""
        own = self.req_spans.get(r.id) or []
        for ref in r.model_refs:
            if ref in self.constraint_ids and self.constraint_owner.get(ref) == r.id:
                return True
            if not ref.startswith("base."):
                continue
            bound = self.bindings.get(ref[5:])
            if not isinstance(bound, dict):
                continue
            if "quote" not in bound:
                return True
            if _overlap(occurrences(self.text, bound["quote"]), own):
                return True
        return False

    # -- figures --------------------------------------------------------------

    def figures(self) -> list[tuple[str, Any, str, bool]]:
        """``(path, value, quote, implicit_one_ok)`` for every figure."""
        out: list[tuple[str, Any, str, bool]] = []
        for name, bound in self.bindings.items():
            if isinstance(bound, dict) and "value" in bound:
                out.append((f"base.bindings.{name}", bound["value"], bound["quote"], False))
        return out + rule_figures(self.t.side_constraints)

    def check_figures(self) -> None:
        self.add_all(check_figures_in_quotes(self.figures()))
        weight = self.bindings.get("weight")
        capacity = self.bindings.get("capacity")
        if self.kind == "knapsack" and isinstance(weight, dict) and isinstance(capacity, dict):
            self._check_unit("base.bindings.capacity.quote", capacity["quote"], weight["column"])
        for i, sc in enumerate(self.t.side_constraints):
            if sc.rhs is not None and sc.coef_column:
                self._check_unit(f"side_constraints[{i}].rhs.quote", sc.rhs.quote, sc.coef_column)

    def _check_unit(self, path: str, quote: str, column: str) -> None:
        mismatch = unit_mismatch(quote, column)
        if mismatch:
            said, holds = mismatch
            self.add("UNIT_MISMATCH", path,
                     f"{quote!r} is in {said} but column {column!r} is in {holds}; never convert: set "
                     f"the requirement to needs_answer with a blocking question asking for the figure in {holds}")

    # -- coverage -------------------------------------------------------------

    def check_coverage(self) -> None:
        covered = [span for spans in self.req_spans.values() for span in spans]
        self.add_all(check_coverage(self.text, covered))

    # -- honesty of the prose ---------------------------------------------------

    def allowed_numbers(self) -> set[Fraction]:
        allowed = numbers_in(self.text)
        names = list(self.ctx.columns)
        for sc in self.t.side_constraints:
            names.extend(m.entity for m in sc.mentions)
            if sc.group is not None:
                names.append(sc.group.value)
        for name in names:
            allowed |= numbers_in(str(name))
        return allowed

    def check_text_numbers(self) -> None:
        checks: list[tuple[str, str, str]] = [("RESTATEMENT_NUMBER_UNSUPPORTED", "restatement", self.t.restatement)]
        checks += [("ASSUMPTION_SUPPLIES_NUMBER", f"assumptions[{i}]", a) for i, a in enumerate(self.t.assumptions)]
        checks += [("NUMBER_UNSUPPORTED", f"open_questions[{i}].question", q.question)
                   for i, q in enumerate(self.t.open_questions)]
        checks += [("NUMBER_UNSUPPORTED", f"requirements[{i}].reason", r.reason)
                   for i, r in enumerate(self.t.requirements) if r.reason]
        self.add_all(check_prose_numbers(checks, self.allowed_numbers()))

    def check_restatement(self) -> None:
        self.add_all(check_restatement(self.t.restatement, self.figures(), self.t.side_constraints))


__all__ = [
    "Issue",
    "NEEDS_ANSWER",
    "NUMBER_WORDS",
    "READY",
    "TraceContext",
    "as_fraction",
    "canonical_text",
    "check_coverage",
    "check_duplicate_ids",
    "check_figures_in_quotes",
    "check_include_exclude",
    "check_mentions",
    "check_pattern_fields",
    "check_prose_numbers",
    "check_quote_fields",
    "check_restatement",
    "check_rule_quotes_inside",
    "check_satisfiable",
    "check_trace",
    "numbers_in",
    "occurrences",
    "rule_figures",
    "rule_quotes",
    "scope_bound",
    "split_sentences",
    "suggest_name",
    "trace_status",
    "unit_mismatch",
    "unsupported_numbers",
]
