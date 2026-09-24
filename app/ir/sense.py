"""The optimization direction stated in prose (SPEC section 3 stage 2).

``POST /v1/jobs`` asks the customer for two things and requires both: the
complete dataset (``data``) and a sentence saying what to optimize
(``problem_text``).  This module is the deterministic half of reading that
sentence - it extracts the direction, minimize or maximize, with no LLM in the
loop, so the check behaves identically online and offline and cannot drift
when a model is updated.

The direction read here is compared against the direction of the model that
was actually built (``ir.original_sense or ir.sense``).  A mismatch is a hard
422: solving the opposite of what the customer asked for and then reporting
the answer as "optimal" is exactly the failure this codebase exists to
prevent.

Scoring, rather than first-match, because a single sentence normally carries
both an objective and a constraint::

    "minimise total cost, maximum load 20 kg"

Only words that state an *objective* score.  The nouns ``maximum`` /
``minimum`` (and bare ``max`` / ``min``) score nothing at all: in this domain
they almost always introduce a limit, not a goal.  Imperative verbs score 3,
superlatives 2, softer directional verbs 1; the higher total wins, and a real
tie is reported as ambiguous rather than guessed at.

Bound phrases are blanked before scoring, for the same reason: "at least 3
items" and "paling sedikit 3 barang" state a limit, and the superlative
inside them is not a goal.  Without this, two "at least" bounds (2 + 2)
outvoted one "maximise" (3).  Only a bound is blanked: "at least cost"
is still a goal.

English and Bahasa Melayu are both recognised.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

MINIMIZE = "minimize"
MAXIMIZE = "maximize"

#: (pattern, weight) - see the module docstring for the weighting rationale.
_MINIMIZE_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    # imperative verbs (English + BM)
    (re.compile(r"\bminimi[sz](?:e|es|ed|ing)\b", re.I), 3),
    (re.compile(r"\bminimum[ck]an\b|\bminimakan\b", re.I), 3),
    (re.compile(r"\bkurangkan\b|\bmengurangkan\b", re.I), 3),
    (re.compile(r"\bjimatkan\b|\bmenjimatkan\b", re.I), 3),
    # superlatives
    (re.compile(r"\bshortest\b|\bcheapest\b|\bfastest\b|\bquickest\b", re.I), 2),
    (re.compile(r"\blowest\b|\bsmallest\b|\bleast\b", re.I), 2),
    (re.compile(r"\bterpendek\b|\btermurah\b|\bterendah\b|\btersingkat\b", re.I), 2),
    (re.compile(r"\bpaling\s+(?:pendek|murah|rendah|singkat|sedikit|cepat)\b", re.I), 2),
    (re.compile(r"\bas\s+(?:short|cheap|low|small|fast)\s+as\s+possible\b", re.I), 2),
    # softer directional verbs
    (re.compile(r"\breduc(?:e|es|ed|ing|tion)\b", re.I), 1),
    (re.compile(r"\bdecreas(?:e|es|ed|ing)\b", re.I), 1),
    (re.compile(r"\bcut\s+(?:down|back)\b", re.I), 1),
)

_MAXIMIZE_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    # imperative verbs (English + BM)
    (re.compile(r"\bmaximi[sz](?:e|es|ed|ing)\b", re.I), 3),
    (re.compile(r"\bmaksimum[ck]an\b|\bmaksimakan\b", re.I), 3),
    (re.compile(r"\btingkatkan\b|\bmeningkatkan\b", re.I), 3),
    (re.compile(r"\bbanyakkan\b", re.I), 3),
    # superlatives
    (re.compile(r"\bhighest\b|\blargest\b|\bbiggest\b|\bgreatest\b", re.I), 2),
    (re.compile(r"\btertinggi\b|\bterbanyak\b|\bterbesar\b", re.I), 2),
    (re.compile(r"\bpaling\s+(?:tinggi|banyak|besar|untung)\b", re.I), 2),
    (re.compile(r"\bas\s+(?:high|large|big|many|much)\s+as\s+possible\b", re.I), 2),
    # softer directional verbs
    (re.compile(r"\bincreas(?:e|es|ed|ing)\b", re.I), 1),
    (re.compile(r"\bboost(?:s|ed|ing)?\b", re.I), 1),
    (re.compile(r"\bmaximis?ation\b|\bmaximiz?ation\b", re.I), 1),
)

#: Bound phrases, blanked before scoring (see the module docstring): English
#: "at least" / "at most" and Bahasa Melayu "paling sedikit" / "paling banyak",
#: each when a number follows ("at least 3", "at most one", "at least a
#: third", "at least as many"; "paling sedikit 3" = at least 3).  Otherwise
#: they are superlatives and still score ("at least cost", "kos paling sedikit").
_BOUND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bat\s+(?:the\s+)?(?:least|most)\s+(?=(?:rm\s*|[$€£])?\d|(?:a|an|as|once|twice|double|triple|half"
        r"|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|twenty|thirty|forty|fifty"
        r"|sixty|seventy|eighty|ninety|hundred|thousand|million)\b)",
        re.I,
    ),
    re.compile(
        r"\bpaling\s+(?:sedikit|banyak)\s+(?=\d|(?:satu|dua|tiga|empat|lima|enam|tujuh|lapan|sembilan"
        r"|sepuluh|sebelas|seratus|seribu)\b)",
        re.I,
    ),
)

#: Shown to the customer whenever the direction cannot be read.
ACCEPTED_PHRASING = (
    "minimize / minimise, maximize / maximise, or a superlative such as "
    "shortest, cheapest, lowest, highest, largest "
    "(Bahasa Melayu: minimumkan, kurangkan, maksimumkan, tingkatkan, "
    "terpendek, termurah, tertinggi, terbanyak)"
)


@dataclass(frozen=True)
class SenseReading:
    """What ``read_sense`` found in the text."""

    sense: Optional[str]
    ambiguous: bool
    minimize_score: int
    maximize_score: int
    minimize_terms: tuple[str, ...]
    maximize_terms: tuple[str, ...]

    @property
    def stated(self) -> bool:
        """True when exactly one direction was stated."""
        return self.sense is not None

    def as_details(self) -> dict:
        """Machine-readable extension for an RFC7807 ``details`` block."""
        return {
            "stated_sense": self.sense,
            "ambiguous": self.ambiguous,
            "minimize_terms": list(self.minimize_terms),
            "maximize_terms": list(self.maximize_terms),
        }


def _score(text: str, patterns: tuple[tuple[re.Pattern[str], int], ...]) -> tuple[int, tuple[str, ...]]:
    total = 0
    terms: list[str] = []
    for pattern, weight in patterns:
        found = pattern.findall(text)
        if not found:
            continue
        total += weight * len(found)
        for hit in found:
            term = (hit if isinstance(hit, str) else " ".join(hit)).strip().lower()
            if term and term not in terms:
                terms.append(term)
    return total, tuple(terms)


def read_sense(problem_text: Optional[str]) -> SenseReading:
    """Read the optimization direction out of ``problem_text``.

    Pure and deterministic: the same text always yields the same reading.
    """
    if not isinstance(problem_text, str) or not problem_text.strip():
        return SenseReading(None, False, 0, 0, (), ())
    text = problem_text
    for bound in _BOUND_PATTERNS:
        text = bound.sub(" ", text)
    min_score, min_terms = _score(text, _MINIMIZE_PATTERNS)
    max_score, max_terms = _score(text, _MAXIMIZE_PATTERNS)
    if min_score == 0 and max_score == 0:
        return SenseReading(None, False, 0, 0, (), ())
    if min_score == max_score:
        # both directions stated with equal force - do not guess
        return SenseReading(None, True, min_score, max_score, min_terms, max_terms)
    sense = MINIMIZE if min_score > max_score else MAXIMIZE
    return SenseReading(sense, False, min_score, max_score, min_terms, max_terms)


def detect_sense(problem_text: Optional[str]) -> Optional[str]:
    """``read_sense(...).sense`` - the direction, or None if unstated/ambiguous."""
    return read_sense(problem_text).sense


def model_sense(ir) -> str:  # type: ignore[no-untyped-def]
    """The direction an IR optimizes in the CUSTOMER's terms.

    ``validate_ir`` normalizes every model to ``minimize`` and records the
    caller's original direction in ``original_sense``; reporting must always
    use the original (SPEC section 6.2, "original-sense reporting").
    """
    return str(getattr(ir, "original_sense", None) or getattr(ir, "sense", MINIMIZE))


__all__ = [
    "ACCEPTED_PHRASING",
    "MAXIMIZE",
    "MINIMIZE",
    "SenseReading",
    "detect_sense",
    "model_sense",
    "read_sense",
]
