"""Offline mode (SPEC section 9): formulation with no LLM in the loop.

``formulate_offline(problem_text, data)`` - the path the API actually uses,
because ``data`` is required (SPEC section 5) - identifies the template from
the DATASET's own shape, enforces that template's schema strictly, and uses
the supplied values verbatim.  The keyword router below is kept only as a
cross-check: when it disagrees with the shape, the dataset wins and a warning
records the disagreement.  A dataset matching no known shape raises
``DATASET_INVALID``.

``formulate_offline(problem_text)`` with no dataset is the legacy demo-grade
path - keyword router, regex number/list extraction, else the template's
bundled demo data with the assumption ``"demo data used (offline mode)"``, and
``NO_LLM_AVAILABLE`` for unroutable text.  It is NOT reachable over HTTP any
more and survives for ``scripts/demo.py`` and the offline tests: answering a
customer's question with demo numbers is exactly what the required-dataset
rule exists to prevent.

Both paths are pure functions of their inputs: the same input always yields a
byte-identical IR.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from pydantic import ValidationError

from app.errors import DatasetInvalidError, NoLlmAvailableError
from app.ir.model import TEMPLATE_DATA_MODELS
from app.llm.client import zero_usage
from app.llm.formulator import (
    FormulationOutcome,
    lower_formulation,
    parse_formulation,
    pydantic_errors_to_issues,
)
from app.templates.registry import (
    DATASET_SIGNATURES,
    TEMPLATE_IDS,
    dataset_shape_help,
    get_demo_data,
    infer_template_id,
)

DEMO_ASSUMPTION = "demo data used (offline mode)"
SUPPORTED_TYPES: tuple[str, ...] = tuple(TEMPLATE_IDS)

# (problem_type, [(pattern, weight), ...]) in SPEC order; ties -> first wins.
# Weight 3: the type name itself; 2: distinctive keywords; 1: overloaded words.
_ROUTES: list[tuple[str, list[tuple[re.Pattern[str], int]]]] = [
    (
        "tsp",
        [
            (re.compile(r"\btsp\b|\btravell?ing salesman\b", re.I), 3),
            (re.compile(r"\broutes?\b|\brouting\b", re.I), 2),
            (re.compile(r"\bcities\b|\bcity\b", re.I), 2),
            (re.compile(r"\btravel(?:s|ed|led|ing|ling)?\b", re.I), 2),
            (re.compile(r"\bvisit(?:s|ed|ing)?\b", re.I), 2),
        ],
    ),
    (
        "knapsack",
        [
            (re.compile(r"\bknapsacks?\b", re.I), 3),
            (re.compile(r"\bpack(?:s|ed|ing)?\b", re.I), 2),
            (re.compile(r"\bcapacit(?:y|ies)\b", re.I), 1),
            (re.compile(r"\bweigh(?:t|ts|s|ing|ed)?\b", re.I), 1),
        ],
    ),
    (
        "maxcut",
        [
            (re.compile(r"\bmax[- ]?cut\b", re.I), 3),
            (re.compile(r"\bcuts?\b|\bcutting\b", re.I), 2),
            (re.compile(r"\bpartition(?:s|ed|ing)?\b", re.I), 2),
            (re.compile(r"\btwo groups\b", re.I), 2),
        ],
    ),
    (
        "portfolio",
        [
            (re.compile(r"\bportfolios?\b", re.I), 3),
            (re.compile(r"\binvest(?:s|ed|ing|ment|ments|or|ors)?\b", re.I), 2),
            (re.compile(r"\bassets?\b", re.I), 2),
            (re.compile(r"\brisks?\b|\brisky\b", re.I), 1),
        ],
    ),
    (
        "scheduling",
        [
            (re.compile(r"\bschedul(?:e|es|ed|ing|er)\b", re.I), 3),
            (re.compile(r"\bshifts?\b", re.I), 2),
            (re.compile(r"\bslots?\b", re.I), 2),
            (re.compile(r"\bassign(?:s|ed|ing|ment|ments)?\b", re.I), 2),
        ],
    ),
]


def route_problem_type(problem_text: Optional[str]) -> Optional[str]:
    """Keyword router alone (so the pipeline can log the route)."""
    if not isinstance(problem_text, str) or not problem_text.strip():
        return None
    best: Optional[str] = None
    best_score = 0
    for problem_type, patterns in _ROUTES:
        score = sum(
            weight * len(pattern.findall(problem_text)) for pattern, weight in patterns
        )
        if score > best_score:
            best, best_score = problem_type, score
    return best


def no_llm_error(problem_text: Optional[str] = None) -> NoLlmAvailableError:
    names = ", ".join(SUPPORTED_TYPES)
    return NoLlmAvailableError(
        "No LLM is configured (offline mode) and the text could not be matched "
        f"to one of the five supported offline problem types: {names}. Mention "
        "one of them in the text, or submit problem_type + data to use a "
        "template directly (zero LLM tokens, works in every mode).",
        stage="formulating",
        details={"supported_types": list(SUPPORTED_TYPES)},
    )


# ---------------------------------------------------------------------------
# extraction helpers (demo-grade, deterministic)
# ---------------------------------------------------------------------------

_NUM = r"(\d+(?:\.\d+)?)"
_NAME = r"([A-Z][A-Za-z']*(?: [A-Z][A-Za-z']*)*)"
_UNIT = r"(?:km|kms|mi|miles|min|mins|minutes|h|hrs|hours|gbps|mbps|kg|kgs|units?)?"

_PAIR_RE = re.compile(
    _NAME + r"\s*(?:-|-|-|->|→|\bto\b)\s*" + _NAME
    + r"\s*(?:is|=|:)?\s*" + _NUM + r"\s*" + _UNIT
)
_CAPACITY_RE = re.compile(
    r"capacit(?:y|ies)\s*(?:(?:of|is|=|:)\s*)?(?:limit(?:ed)?\s*(?:to|of)?\s*)?"
    r"(?:rm|usd|myr|\$)?\s*" + _NUM,
    re.I,
)
_CAPACITY_BEFORE_RE = re.compile(
    _NUM + r"\s*(?:kg|kgs|g|lb|lbs|tons?|tonnes?|units?|litres?|liters?|m3)?\s*"
    r"(?:of\s+)?(?:spare\s+|free\s+|total\s+|available\s+)?capacity",
    re.I,
)
_ITEM_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?([A-Za-z][A-Za-z0-9 _'/&\-]*?)"
    r"(?:\s*[:(]\s*|\s+)"
    r"(?:weight\s*|weighs\s*|weighing\s*|w\s*=?\s*)?" + _NUM
    + r"\s*(?:kg|kgs|g|lb|lbs|units?)?"
    r"(?:\s*[,;)]\s*|\s+)"
    r"(?:(?:worth|value|valued at|v\s*=?|price|priced at)\s*)?"
    r"(?:rm|usd|myr|\$)?\s*" + _NUM + r"\s*\)?\s*\.?\s*$",
    re.I,
)
_SEGMENT_SPLIT = re.compile(r"[,;:\n]|(?<=[.!?])\s+|\band\b", re.I)
_BUDGET_K_RE = re.compile(
    r"(?:budget_k|k)\s*[:=]\s*(\d+)|"
    r"(?:pick|choose|select|hold|buy|invest in)\s+(?:exactly\s+|only\s+|at most\s+)?(\d+)\b",
    re.I,
)
_RISK_AVERSION_RE = re.compile(
    r"(?:risk[- ]aversion|lambda)\s*(?:of|is|=|:)?\s*" + _NUM, re.I
)
_N_SLOTS_RE = re.compile(
    r"n_slots\s*[:=]?\s*(\d+)|(\d+)\s*(?:time\s+|morning\s+|afternoon\s+|available\s+)?slots?\b",
    re.I,
)


def _pairs(text: str) -> list[tuple[str, str, float]]:
    return [(a.strip(), b.strip(), float(n)) for a, b, n in _PAIR_RE.findall(text)]


def _ordered_names(pairs: list[tuple[str, str, float]]) -> list[str]:
    names: list[str] = []
    for a, b, _ in pairs:
        for name in (a, b):
            if name not in names:
                names.append(name)
    return names


def _extract_tsp(text: str) -> tuple[Optional[dict[str, Any]], list[str]]:
    pairs = _pairs(text)
    names = _ordered_names(pairs)
    n = len(names)
    if not (3 <= n <= 12):
        return None, []
    dist: dict[tuple[str, str], float] = {}
    for a, b, d in pairs:
        if a != b:
            dist.setdefault((a, b), d)
            dist.setdefault((b, a), d)
    for i in range(n):
        for j in range(n):
            if i != j and (names[i], names[j]) not in dist:
                return None, []
    matrix = [
        [0.0 if i == j else dist[(names[i], names[j])] for j in range(n)]
        for i in range(n)
    ]
    return (
        {"cities": names, "distance_matrix": matrix},
        ["cities and pairwise distances extracted from the text; distances treated as symmetric"],
    )


def _extract_maxcut(text: str) -> tuple[Optional[dict[str, Any]], list[str]]:
    pairs = [(a, b, w) for a, b, w in _pairs(text) if a != b]
    names = _ordered_names(pairs)
    if len(names) < 2 or len(names) > 64 or not pairs:
        return None, []
    seen: set[tuple[str, str]] = set()
    edges = []
    for a, b, w in pairs:
        key = (a, b) if a <= b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        edges.append({"u": a, "v": b, "weight": w})
    return (
        {"nodes": names, "edges": edges},
        ["nodes and weighted links extracted from the text (undirected)"],
    )


def _extract_capacity(text: str) -> Optional[float]:
    m = _CAPACITY_RE.search(text) or _CAPACITY_BEFORE_RE.search(text)
    if not m:
        return None
    value = float(m.group(1))
    return value if value > 0 else None


def _extract_items(text: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for segment in _SEGMENT_SPLIT.split(text):
        if not segment or not segment.strip():
            continue
        m = _ITEM_RE.match(segment)
        if not m:
            continue
        name = re.sub(r"\s+", " ", m.group(1)).strip(" -")
        weight, value = float(m.group(2)), float(m.group(3))
        if not name or weight <= 0 or value < 0 or name.lower() in seen:
            continue
        seen.add(name.lower())
        items.append({"name": name, "weight": weight, "value": value})
    return items[:64]


def _extract_knapsack(text: str) -> tuple[dict[str, Any], list[str]]:
    capacity = _extract_capacity(text)
    items = _extract_items(text)
    assumptions: list[str] = []
    data = get_demo_data("knapsack")
    demo_used = False
    if items:
        data["items"] = items
        assumptions.append("items (name, weight, value) extracted from the text")
    else:
        demo_used = True
    if capacity is not None:
        data["capacity"] = capacity
        assumptions.append(f"capacity {capacity:g} taken from the text")
    else:
        demo_used = True
        if items:
            assumptions.append(
                f"no capacity found in the text; demo capacity {data['capacity']:g} used"
            )
    if demo_used:
        assumptions.insert(0, DEMO_ASSUMPTION)
    return data, assumptions


def _extract_portfolio(text: str) -> tuple[dict[str, Any], list[str]]:
    data = get_demo_data("portfolio")
    assumptions = [DEMO_ASSUMPTION]
    n_assets = len(data["assets"])
    m = _BUDGET_K_RE.search(text)
    if m:
        k = int(m.group(1) or m.group(2))
        if 1 <= k < n_assets:
            data["budget_k"] = k
            assumptions.append(f"budget_k {k} taken from the text")
    m = _RISK_AVERSION_RE.search(text)
    if m:
        lam = float(m.group(1))
        if lam >= 0:
            data["risk_aversion"] = lam
            assumptions.append(f"risk_aversion {lam:g} taken from the text")
    return data, assumptions


def _extract_scheduling(text: str) -> tuple[dict[str, Any], list[str]]:
    data = get_demo_data("scheduling")
    assumptions = [DEMO_ASSUMPTION]
    m = _N_SLOTS_RE.search(text)
    if m:
        n_slots = int(m.group(1) or m.group(2))
        max_slot = max(s for t in data["tasks"] for s in t["allowed_slots"])
        if n_slots > max_slot and len(data["tasks"]) * n_slots <= 400:
            data["n_slots"] = n_slots
            assumptions.append(f"n_slots {n_slots} taken from the text")
    return data, assumptions


def extract_data(problem_type: str, problem_text: str) -> tuple[dict[str, Any], list[str]]:
    """Template data for the routed type: extracted where the text carries
    numbers/lists, else the bundled demo dataset (assumption recorded)."""
    if problem_type == "tsp":
        data, notes = _extract_tsp(problem_text)
        return (data, notes) if data else (get_demo_data("tsp"), [DEMO_ASSUMPTION])
    if problem_type == "maxcut":
        data, notes = _extract_maxcut(problem_text)
        return (data, notes) if data else (get_demo_data("maxcut"), [DEMO_ASSUMPTION])
    if problem_type == "knapsack":
        return _extract_knapsack(problem_text)
    if problem_type == "portfolio":
        return _extract_portfolio(problem_text)
    if problem_type == "scheduling":
        return _extract_scheduling(problem_text)
    return get_demo_data(problem_type), [DEMO_ASSUMPTION]


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def formulate_offline(
    problem_text: str, data: Optional[dict[str, Any]] = None
) -> FormulationOutcome:
    """Offline formulation: byte-identical IR for identical input.

    ``data`` is the customer's dataset and is now always supplied by the API
    (SPEC section 5: ``data`` is required).  When present it is used verbatim
    and the regex extractors and bundled demo datasets are BYPASSED entirely -
    an offline job must never quietly answer a question about demo numbers.
    The template is identified from the dataset's own shape, with the keyword
    router used only as a cross-check.

    ``data=None`` keeps the legacy text-only behaviour for internal callers
    and the offline extraction tests; it is unreachable from the HTTP API.
    """
    if data is None:
        return _formulate_offline_from_text(problem_text)

    problem_type = infer_template_id(data)
    if problem_type is None:
        raise DatasetInvalidError(
            "The dataset does not match any supported format, so it cannot be "
            f"routed offline. Expected top-level keys - {dataset_shape_help()}.",
            stage="formulating",
            details={"expected_shapes": dict(DATASET_SIGNATURES)},
        )

    model = TEMPLATE_DATA_MODELS[problem_type]
    try:
        model.model_validate(data)
    except ValidationError as exc:
        raise DatasetInvalidError(
            f"The dataset was recognised as a {problem_type} dataset but does not "
            f"satisfy the {problem_type} schema; fix the fields listed in 'errors'.",
            stage="formulating",
            errors=pydantic_errors_to_issues(exc),
            details={"template_id": problem_type},
        ) from None

    assumptions = ["dataset supplied by the caller; values used verbatim"]
    warnings: list[str] = []
    routed = route_problem_type(problem_text)
    if routed is not None and routed != problem_type:
        # Not fatal: the dataset shape is authoritative and the objective
        # direction is verified separately by the pipeline.  Still worth
        # saying, because it usually means the wrong file was uploaded.
        warnings.append(
            f"the dataset has the shape of a '{problem_type}' problem, but the text "
            f"reads like a '{routed}' problem; the dataset was used"
        )
    formulation = parse_formulation(
        {"kind": problem_type, "data": data, "assumptions": assumptions}
    )
    ir = lower_formulation(formulation, source="offline", prompt_version=None)
    return FormulationOutcome(
        formulation=formulation,
        ir=ir,
        source="offline",
        prompt_version=None,
        assumptions=list(ir.assumptions),
        usage=zero_usage(),
        warnings=warnings,
    )


def _formulate_offline_from_text(problem_text: str) -> FormulationOutcome:
    """Legacy text-only offline path (demo-grade; not reachable from the API)."""
    problem_type = route_problem_type(problem_text)
    if problem_type is None:
        raise no_llm_error(problem_text)
    data, assumptions = extract_data(problem_type, problem_text)
    formulation = parse_formulation(
        {"kind": problem_type, "data": data, "assumptions": assumptions}
    )
    ir = lower_formulation(formulation, source="offline", prompt_version=None)
    return FormulationOutcome(
        formulation=formulation,
        ir=ir,
        source="offline",
        prompt_version=None,
        assumptions=list(ir.assumptions),
        usage=zero_usage(),
        warnings=[
            f"offline mode: demo-grade keyword router selected '{problem_type}'; "
            "submit problem_type + data for production use"
        ],
    )
