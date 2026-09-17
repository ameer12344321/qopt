"""Pipeline degradation regressions (honesty audit H3-2).

A template baseline doubles as the compile witness.  The compiler treats an
infeasible caller-supplied witness as a hard invariant failure by design, so a
buggy baseline used to abort the whole job with ``COMPILE_ERROR`` — while
``run_baseline`` discards exactly the same bad baseline with a warning one
stage later (SPEC section 3 stage 5).  The pipeline now audits the candidate
witness itself and drops it with a warning, so a template defect can never
cost a customer their answer.
"""

from __future__ import annotations

import pytest

from app.templates.registry import get_demo_data, get_template
from tests.conftest import OBJECTIVE_TEXT

KNAPSACK_DATA = get_demo_data("knapsack")
KNAPSACK_TEXT = OBJECTIVE_TEXT["knapsack"]


@pytest.fixture
def broken_knapsack_baseline(monkeypatch):
    """The auditor's repro: all-ones on the 8-item demo knapsack — weight 197
    against a capacity of 100, so the capacity constraint is violated."""
    template = get_template("knapsack")
    n = len(KNAPSACK_DATA["items"])

    def all_ones(data, budget_s, seed):
        return {f"x_{i}": 1 for i in range(n)}, "deliberately_broken"

    monkeypatch.setattr(type(template), "baseline", staticmethod(all_ones))
    return template


def test_infeasible_template_baseline_does_not_fail_the_job(
    client, tenants, submit_and_wait, broken_knapsack_baseline
):
    payload = {
        "problem_type": "knapsack",
        "problem_text": KNAPSACK_TEXT,
        "data": KNAPSACK_DATA,
        "options": {"seed": 42, "time_limit_s": 10},
    }
    status, result = submit_and_wait(client, tenants["a"]["api_key"], payload)

    assert status["status"] == "succeeded", status.get("error")
    assert result["status"] == "succeeded"

    warnings = result["warnings"]
    rejected = [w for w in warnings if "rejected as a compile witness" in w]
    assert rejected, warnings
    assert "knapsack" in rejected[0]
    assert "capacity" in rejected[0]

    # the answer is still a real, audited answer
    assert result["solution"]["feasible"] is True
    assert result["quality"]["certificate"] == "optimal"


def test_broken_baseline_never_reaches_the_reported_answer(
    client, tenants, submit_and_wait, broken_knapsack_baseline
):
    """Stage 5 is independent of the witness gate: at this size (8 IR
    variables <= exact_max_vars) the baseline is an IR-space enumeration, so
    the broken template baseline is never consulted at all — and the infeasible
    all-ones assignment can never be the returned solution."""
    _status, result = submit_and_wait(
        client,
        tenants["a"]["api_key"],
        {
            "problem_type": "knapsack",
            "problem_text": KNAPSACK_TEXT,
            "data": KNAPSACK_DATA,
            "options": {"seed": 42},
        },
    )
    assert result["quality"]["baseline_method"] == "exhaustive"
    assert result["solution"]["feasible"] is True
    n_items = len(KNAPSACK_DATA["items"])
    assert sum(result["solution"]["assignments"].values()) < n_items


def test_healthy_baseline_is_still_used_as_a_witness(client, tenants, submit_and_wait):
    _status, result = submit_and_wait(
        client,
        tenants["a"]["api_key"],
        {
            "problem_type": "knapsack",
            "problem_text": KNAPSACK_TEXT,
            "data": KNAPSACK_DATA,
            "options": {"seed": 42},
        },
    )
    assert not [w for w in result["warnings"] if "compile witness" in w]
