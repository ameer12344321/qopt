"""One knapsack job end to end through the TestClient (offline, seeded)."""

from __future__ import annotations

from app.llm.explainer import CAVEAT
from app.templates.registry import get_demo_data
from tests.conftest import OBJECTIVE_TEXT


def test_knapsack_end_to_end(client, tenants, submit_and_wait):
    api_key = tenants["a"]["api_key"]
    payload = {
        "problem_type": "knapsack",
        "problem_text": OBJECTIVE_TEXT["knapsack"],
        "data": get_demo_data("knapsack"),
        "options": {"seed": 42, "time_limit_s": 10},
    }
    status, result = submit_and_wait(client, api_key, payload)
    assert status["status"] == "succeeded", status
    assert [s["name"] for s in status["stages"]] == [
        "submit", "formulating", "compiling", "solving", "postprocessing", "explaining", "complete",
    ]
    assert all(s["status"] == "done" for s in status["stages"])
    assert status["stages"][1]["ms"] is not None

    assert result["status"] == "succeeded"
    assert result["solution"]["feasible"] is True
    assert result["quality"]["certificate"] == "optimal"
    assert result["explanation"]["caveat"] == CAVEAT
    assert result["explanation"]["text"].endswith(CAVEAT)
    assert result["formulation"]["source"] == "template"
    assert result["solver"]["mode"] == "simulated"
    assert result["usage"]["llm_input_tokens"] == 0
    assert result["kpis"]["total_value"] == result["objective_value"]
