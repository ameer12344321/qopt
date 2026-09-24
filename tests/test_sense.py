"""The objective-direction reader and dataset-shape router (SPEC section 5).

``app/ir/sense.py`` and ``registry.infer_template_id`` are the two pieces that
let the API demand a complete dataset AND a stated objective without an LLM in
the loop, so both are pinned here as pure functions: same input, same answer,
online or offline.
"""

from __future__ import annotations

import pytest

from app.ir.sense import MAXIMIZE, MINIMIZE, detect_sense, model_sense, read_sense
from app.templates.registry import (
    DATASET_SIGNATURES,
    REGISTRY,
    TEMPLATE_SENSES,
    dataset_shape_help,
    get_demo_data,
    infer_template_id,
)


# ---------------------------------------------------------------- direction


@pytest.mark.parametrize(
    "text",
    [
        "Minimise the total distance of the round trip.",
        "Minimize total cost.",
        "Find the shortest route through every branch.",
        "Pick the cheapest combination.",
        "We want the lowest total travel time.",
        "Reduce the number of clashes.",
        "Kurangkan jumlah jarak perjalanan.",
        "Minimumkan kos penghantaran.",
        "Cari laluan terpendek untuk lori kami.",
    ],
)
def test_minimize_phrasings(text):
    assert detect_sense(text) == MINIMIZE, text


@pytest.mark.parametrize(
    "text",
    [
        "Maximise the total value loaded.",
        "Maximize expected return.",
        "Choose the highest total weight of cut edges.",
        "Get the largest possible payload value.",
        "Increase the value we carry.",
        "Maksimumkan jumlah nilai muatan.",
        "Tingkatkan pulangan pelaburan kami.",
        "Pilih nilai tertinggi yang boleh dimuatkan.",
    ],
)
def test_maximize_phrasings(text):
    assert detect_sense(text) == MAXIMIZE, text


@pytest.mark.parametrize(
    "text",
    [
        "Here is the van loading problem for tomorrow.",
        "Please process the attached dataset.",
        "Susun jadual kerja untuk esok.",
        "",
        "   ",
    ],
)
def test_no_direction_is_none(text):
    assert detect_sense(text) is None, text


def test_none_for_non_string():
    assert detect_sense(None) is None
    assert read_sense(None).sense is None


@pytest.mark.parametrize(
    "text",
    [
        "Minimise the weight and maximise the value.",
        "Kurangkan kos, tingkatkan pulangan.",
    ],
)
def test_both_directions_is_ambiguous_not_a_guess(text):
    reading = read_sense(text)
    assert reading.sense is None and reading.ambiguous is True, text
    assert reading.minimize_terms and reading.maximize_terms


# The whole reason for scoring rather than first-match: a limit is not a goal.


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Minimise total cost, maximum load 20 kg.", MINIMIZE),
        ("Maximise the value packed; the minimum order is 3 items.", MAXIMIZE),
        ("Maximise value subject to a maximum capacity of 100 kg.", MAXIMIZE),
        ("Minimise distance with a minimum of 3 stops.", MINIMIZE),
    ],
)
def test_limit_nouns_do_not_outvote_the_objective_verb(text, expected):
    assert detect_sense(text) == expected, text


@pytest.mark.parametrize(
    "text,expected",
    [
        # AF-6: two "at least" bounds (2 + 2) used to outvote one "maximise" (3)
        ("Maximise the value. Fund at least 2 projects. Fund at least one of alpha and beta.", MAXIMIZE),
        ("Maximise value; load at least 3 items, at least 2 crates and at the least 1 box.", MAXIMIZE),
        ("Minimise the cost; use at most 3 trucks.", MINIMIZE),
        # only a bound is blanked (spec review, 2026-09-24): "at least cost" is a goal
        ("Deliver every parcel at least cost.", MINIMIZE),
        ("Ship everything at the least cost.", MINIMIZE),
        ("Maximise value; keep at least as many crates as boxes and at least as many boxes as bags.", MAXIMIZE),
        ("Maximise the value, spending at most RM 500 and at least a third of the budget.", MAXIMIZE),
        # Bahasa Melayu: "paling sedikit 3" is "at least 3", "paling banyak 3" is "at most 3"
        ("Maksimumkan nilai. Muatkan paling sedikit 3 barang dan paling sedikit 2 kotak.", MAXIMIZE),
        ("Maksimumkan nilai, paling sedikit dua barang, paling sedikit tiga kotak.", MAXIMIZE),
        ("Minimumkan kos. Pilih paling banyak 3 pembekal, paling banyak 30 lori.", MINIMIZE),
    ],
)
def test_bound_phrases_do_not_outvote_the_objective_verb(text, expected):
    assert detect_sense(text) == expected, text


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Choose the least total cost.", MINIMIZE),  # a superlative, not a bound
        ("Pilih kos yang paling sedikit.", MINIMIZE),  # no number follows
        ("Nilai paling banyak untung.", MAXIMIZE),
        ("Load at least 3 items.", None),  # a bound alone states no goal
        ("Muatkan paling banyak 3 barang.", None),
    ],
)
def test_superlatives_still_count_and_a_bound_alone_is_no_goal(text, expected):
    assert detect_sense(text) == expected, text


@pytest.mark.parametrize("noun", ["maximum", "minimum", "max", "min"])
def test_bare_limit_nouns_state_no_objective_at_all(noun):
    assert detect_sense(f"The {noun} load is 20 kg.") is None


def test_reading_is_deterministic():
    text = "Minimise the total distance of the round trip."
    assert read_sense(text) == read_sense(text)


def test_as_details_is_json_shaped():
    d = read_sense("Maximise the value.").as_details()
    assert d["stated_sense"] == MAXIMIZE and d["ambiguous"] is False
    assert d["maximize_terms"] == ["maximise"] and d["minimize_terms"] == []


# ------------------------------------------------------- IR original sense


def test_model_sense_reports_the_customers_direction_not_the_normalized_one():
    """``validate_ir`` normalizes every model to a minimization and keeps the
    caller's direction in ``original_sense``; reporting must use the original
    (SPEC section 6.2), or a maximizing template would read as 'minimize'."""

    class _Ir:
        sense = "minimize"
        original_sense = "maximize"

    assert model_sense(_Ir()) == MAXIMIZE

    class _Plain:
        sense = "minimize"
        original_sense = None

    assert model_sense(_Plain()) == MINIMIZE


@pytest.mark.parametrize("template_id", sorted(REGISTRY))
def test_every_template_reports_the_sense_its_ir_actually_states(template_id):
    template = REGISTRY[template_id]
    data = template.data_model.model_validate(get_demo_data(template_id))
    assert template.build_ir(data).sense == template.sense == TEMPLATE_SENSES[template_id]


# ------------------------------------------------------- dataset shapes


@pytest.mark.parametrize("template_id", sorted(REGISTRY))
def test_demo_dataset_identifies_its_own_template(template_id):
    assert infer_template_id(get_demo_data(template_id)) == template_id


def test_signatures_are_pairwise_distinct():
    """``problem_type: 'auto'`` routes on shape alone, which is only sound
    while no dataset can satisfy two signatures at once."""
    for a, req_a in DATASET_SIGNATURES.items():
        for b, req_b in DATASET_SIGNATURES.items():
            if a >= b:
                continue
            assert not set(req_a).issuperset(req_b), (a, b)
            assert not set(req_b).issuperset(req_a), (a, b)


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"rows": [1, 2, 3]},
        {"items": [{"name": "x", "weight": 1, "value": 2}]},  # no capacity
        {"cities": ["A", "B", "C"]},  # no distance_matrix
        None,
        [],
        "items",
    ],
)
def test_unrecognised_payloads_route_nowhere(data):
    assert infer_template_id(data) is None


def test_extra_keys_do_not_prevent_recognition():
    """Signatures are a subset test: a dataset carrying an extra column still
    names its template, and the strict pydantic schema rejects it afterwards
    with a field-level message."""
    data = dict(get_demo_data("knapsack"))
    data["source_system"] = "SAP"
    assert infer_template_id(data) == "knapsack"


def test_shape_help_names_every_template_and_key():
    help_text = dataset_shape_help()
    for tid, req in DATASET_SIGNATURES.items():
        assert tid in help_text
        for key in req:
            assert key in help_text
