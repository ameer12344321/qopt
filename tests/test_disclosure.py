"""Discarded-input disclosure (external evaluation H-02).

``POST /v1/jobs`` requires BOTH the dataset and the objective sentence, and
SPEC section 3 stage 2 still builds the model from the dataset.  So the prose
is no longer "ignored" outright - its DIRECTION is read and checked against the
model (see ``test_objective_direction_is_checked_not_just_disclosed``) - but it
still cannot add structure, and that residue is exactly the auditor's finding:
a constraint stated only in prose is absent from the model.  What must never
happen again is that combination going out with ``warnings: []`` and an
explanation calling the answer "certified optimal for the stated model".
"""

from __future__ import annotations

import pytest

from app.services.pipeline import TEXT_SCOPE_WARNING
from app.templates.registry import get_demo_data

KNAPSACK_DATA = get_demo_data("knapsack")

#: The auditor's repro: a hard exclusion stated only in words.
PROSE_WITH_A_HIDDEN_CONSTRAINT = (
    "Maximise value under the capacity, but frozen durian must NEVER travel "
    "with electronic components."
)

GENERIC_MODEL = {
    "sense": "maximize",
    "variables": [{"name": "a", "meaning": "a"}, {"name": "b", "meaning": "b"}],
    "objective": {
        "linear": [{"var": "a", "coef": 1.0}, {"var": "b", "coef": 2.0}],
        "quadratic": [],
        "constant": 0.0,
    },
    "constraints": [
        {
            "label": "at_most_one",
            "type": "linear_le",
            "terms": [{"var": "a", "coef": 1.0}, {"var": "b", "coef": 1.0}],
            "rhs": 1.0,
            "group": None,
            "k": None,
            "penalty_hint": None,
        }
    ],
    "decode_spec": {"shape": "selection"},
    "assumptions": [],
}

#: matches GENERIC_MODEL's own sense, so only the hidden constraint is at issue
GENERIC_PROSE = "Maximise the total picked, but never pick b on a Tuesday."


def _scope(warnings: list[str]) -> list[str]:
    return [w for w in warnings if w == TEXT_SCOPE_WARNING]


def auth(key: str) -> dict[str, str]:
    return {"X-API-Key": key}


# ---------------------------------------------------------------- job path


def test_prose_only_constraint_is_disclosed_as_absent(client, tenants, submit_and_wait):
    status, result = submit_and_wait(
        client,
        tenants["a"]["api_key"],
        {
            "problem_text": PROSE_WITH_A_HIDDEN_CONSTRAINT,
            "problem_type": "knapsack",
            "data": KNAPSACK_DATA,
            "options": {"seed": 42},
        },
    )
    assert status["status"] == "succeeded"

    # the disclosure reaches result.warnings, where customers and API.md read it
    assert _scope(result["warnings"]) == [TEXT_SCOPE_WARNING], result["warnings"]
    warning = _scope(result["warnings"])[0]
    assert "built from the supplied data" in warning
    assert "NOT in the model" in warning

    # the fast path itself is unchanged: the model is still the one from data,
    # and the exclusion stated only in prose is genuinely not in it
    assert result["formulation"]["source"] == "template"
    assert [c["label"] for c in result["formulation"]["ir"]["constraints"]] == ["capacity"]


def test_generic_data_plus_text_also_warns(client, tenants, submit_and_wait):
    status, result = submit_and_wait(
        client,
        tenants["a"]["api_key"],
        {
            "problem_text": GENERIC_PROSE,
            "problem_type": "generic",
            "data": GENERIC_MODEL,
            "options": {"seed": 42, "explain": False},
        },
    )
    assert status["status"] == "succeeded"
    assert _scope(result["warnings"]) == [TEXT_SCOPE_WARNING], result["warnings"]


def test_warning_appears_once_not_per_stage(client, tenants, submit_and_wait):
    _status, result = submit_and_wait(
        client,
        tenants["a"]["api_key"],
        {
            "problem_text": PROSE_WITH_A_HIDDEN_CONSTRAINT,
            "problem_type": "knapsack",
            "data": KNAPSACK_DATA,
            "options": {"seed": 42},
        },
    )
    assert result["warnings"].count(TEXT_SCOPE_WARNING) == 1


# --------------------------------------------- both inputs are now mandatory
#
# The disclosure above only means something because the customer cannot opt out
# of either half: a dataset with no stated objective, or an objective with no
# dataset, would put the service back to guessing.


def test_data_without_text_is_rejected(client, tenants):
    r = client.post(
        "/v1/jobs",
        json={"problem_type": "knapsack", "data": KNAPSACK_DATA, "options": {"seed": 42}},
        headers=auth(tenants["a"]["api_key"]),
    )
    assert r.status_code == 422, r.text
    assert r.json()["error_code"] == "VALIDATION_ERROR"
    assert any(e["path"] == "problem_text" for e in r.json()["errors"]), r.json()


def test_text_without_data_is_rejected(client, tenants):
    r = client.post(
        "/v1/jobs",
        json={
            "problem_text": "Pack these shipments into the van, maximising the value carried.",
            "options": {"seed": 42},
        },
        headers=auth(tenants["a"]["api_key"]),
    )
    assert r.status_code == 422, r.text
    assert r.json()["error_code"] == "VALIDATION_ERROR"
    assert any(e["path"] == "data" for e in r.json()["errors"]), r.json()


def test_text_without_a_direction_is_rejected(client, tenants):
    """The sentence has to say which way to optimize, or the disclosure above
    would be the only thing the prose ever contributed."""
    r = client.post(
        "/v1/jobs",
        json={
            "problem_text": "Here is the van loading problem for tomorrow morning.",
            "problem_type": "knapsack",
            "data": KNAPSACK_DATA,
        },
        headers=auth(tenants["a"]["api_key"]),
    )
    assert r.status_code == 422, r.text
    assert r.json()["error_code"] == "VALIDATION_ERROR"
    assert "direction" in r.json()["detail"] or any(
        "direction" in e["message"] for e in r.json()["errors"]
    ), r.json()


def test_objective_direction_is_checked_not_just_disclosed(client, tenants):
    """The strengthening of H-02: the prose is read for its direction, and a
    contradiction is refused outright rather than solved and disclosed.

    knapsack maximizes; asking to minimize it must never produce an answer.
    """
    r = client.post(
        "/v1/jobs",
        json={
            "problem_text": "Minimise the total value of the items we load.",
            "problem_type": "knapsack",
            "data": KNAPSACK_DATA,
            "options": {"seed": 42},
        },
        headers=auth(tenants["a"]["api_key"]),
    )
    assert r.status_code == 422, r.text
    body = r.json()
    assert body["error_code"] == "OBJECTIVE_MISMATCH", body
    assert body["stated_sense"] == "minimize" and body["model_sense"] == "maximize", body
    # nothing was queued: no job id to poll, and no partial answer anywhere
    assert "job_id" not in body


# ------------------------------------------------------------- dry run


@pytest.mark.parametrize(
    "problem_type,data,text",
    [
        ("knapsack", KNAPSACK_DATA, PROSE_WITH_A_HIDDEN_CONSTRAINT),
        ("generic", GENERIC_MODEL, GENERIC_PROSE),
    ],
)
def test_dry_run_warns_too(client, tenants, problem_type, data, text):
    r = client.post(
        "/v1/formulate",
        json={"problem_text": text, "problem_type": problem_type, "data": data},
        headers=auth(tenants["a"]["api_key"]),
    )
    assert r.status_code == 200, r.text
    assert _scope(r.json()["warnings"]) == [TEXT_SCOPE_WARNING], r.json()["warnings"]


def test_dry_run_rejects_a_contradictory_objective(client, tenants):
    """The dry run exists so a buyer can check the model before paying for a
    solve; it must fail for the same reasons the job would."""
    r = client.post(
        "/v1/formulate",
        json={
            "problem_text": "Minimise the total value of the items we load.",
            "problem_type": "knapsack",
            "data": KNAPSACK_DATA,
        },
        headers=auth(tenants["a"]["api_key"]),
    )
    assert r.status_code == 422, r.text
    assert r.json()["error_code"] == "OBJECTIVE_MISMATCH", r.json()


def test_dry_run_requires_both_inputs(client, tenants):
    for body in (
        {"problem_type": "knapsack", "data": KNAPSACK_DATA},
        {"problem_text": "Maximise the value packed."},
    ):
        r = client.post("/v1/formulate", json=body, headers=auth(tenants["a"]["api_key"]))
        assert r.status_code == 422, r.text
        assert r.json()["error_code"] == "VALIDATION_ERROR", r.json()
