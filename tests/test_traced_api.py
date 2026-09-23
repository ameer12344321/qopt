"""The traced route over HTTP: an uploaded table + the customer's words ->
``POST /v1/formulate`` (the trace to confirm) -> ``POST /v1/jobs`` with
``confirmed_trace`` (solved exactly as confirmed, no model call).

The formulation engine is a fake Anthropic client that returns canned
traces; everything else -- the checks, the lowering, the queue, the solver,
the audit -- is the real thing.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.prompts import PROMPT_VERSION
from app.main import create_app
from app.services.pipeline import TEXT_SCOPE_WARNING
from app.store import db as db_module
from app.store import jobs as jobs_repo
from app.store import tenants as tenants_repo
from tests.conftest import auth, objective_text, wait_for_job
from tests.llm_fakes import RoutingMessages, example_csv, example_trace, prompt_example
from tests.test_datasets_intake import upload

TEXT = prompt_example()[0]
TRACED_KEYS = {"formulation", "ir", "assumptions", "warnings", "compile_preview", "usage",
               "status", "trace", "review"}
NULLS = {"group": None, "k": None, "coef_column": None, "rhs": None, "value": None}

# a table where the rule binds: without it, A + B is the best load
AB_CSV = "name,weight_kg,value_rm\nitem A,10,100\nitem B,10,100\nitem C,10,50\n"
AB_TEXT = ("The van can carry 20 kg. Pick items to maximise the total value. "
           "Item A and item B must not travel together.")
AB_TRACE = {
    "language": "en",
    "direction": {"sense": "maximize", "quote": "maximise the total value"},
    "base": {"kind": "knapsack", "bindings": {
        "name": {"column": "name"}, "weight": {"column": "weight_kg"}, "value": {"column": "value_rm"},
        "capacity": {"value": 20, "quote": "can carry 20 kg"}}},
    "side_constraints": [{**NULLS, "id": "C1", "pattern": "not_together", "requirement_id": "R3",
                          "mentions": [{"quote": "Item A", "entity": "item A"},
                                       {"quote": "item B", "entity": "item B"}]}],
    "requirements": [
        {"id": "R1", "quote": "The van can carry 20 kg", "kind": "hard", "status": "modelled",
         "model_refs": ["base.capacity"], "reason": None},
        {"id": "R2", "quote": "Pick items to maximise the total value", "kind": "objective",
         "status": "modelled", "model_refs": ["objective"], "reason": None},
        {"id": "R3", "quote": "Item A and item B must not travel together", "kind": "hard",
         "status": "modelled", "model_refs": ["C1"], "reason": None},
    ],
    "assumptions": ["Each item is loaded whole or left behind."],
    "open_questions": [],
    "restatement": ("Pick items for the van so the total value (value_rm) is as high as possible. "
                    "The total weight (weight_kg) stays within 20 kg. Item A and item B are never "
                    "loaded together."),
}

TONNES_CSV = "name,weight_kg,value_rm\ncrate,300,900\ndrum,200,500\n"
TONNES_TEXT = "The lorry takes 2 tonnes. Choose shipments to maximise the total value."
TONNES_TRACE = {
    "language": "en",
    "direction": {"sense": "maximize", "quote": "maximise the total value"},
    "base": {"kind": "knapsack", "bindings": {
        "name": {"column": "name"}, "weight": {"column": "weight_kg"}, "value": {"column": "value_rm"},
        "capacity": None}},
    "side_constraints": [],
    "requirements": [
        {"id": "R1", "quote": "The lorry takes 2 tonnes", "kind": "hard", "status": "needs_answer",
         "model_refs": [], "reason": None},
        {"id": "R2", "quote": "Choose shipments to maximise the total value", "kind": "objective",
         "status": "modelled", "model_refs": ["objective"], "reason": None},
    ],
    "assumptions": [],
    "open_questions": [{"id": "Q1", "requirement_id": "R1", "blocking": True,
                        "question": "The weights are in kg: what is the lorry's limit in kg?"}],
    "restatement": ("Choose shipments to maximise the total value (value_rm). The lorry's limit is "
                    "given as 2 tonnes but the weights are in kg, so we ask for it in kg first."),
}


@pytest.fixture
def keyed(tmp_path, monkeypatch):
    """An app with a (fake) key: ``anthropic.Anthropic`` returns a client
    whose formulation calls answer with ``stack.traces`` in turn (the last one
    repeats) and whose explainer calls answer with plain prose."""
    import anthropic

    stack = SimpleNamespace(traces=[example_trace()])

    def next_trace() -> Any:
        items = stack.traces
        return copy.deepcopy(items.pop(0) if len(items) > 1 else items[0])

    fake = SimpleNamespace(messages=RoutingMessages(next_trace))
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: fake)
    settings = Settings(
        _env_file=None, ANTHROPIC_API_KEY="sk-ant-fake-for-tests", db_path=str(tmp_path / "t.db"),
        data_dir=str(tmp_path / "data"), admin_key="test-admin", worker_concurrency=1,
        default_time_limit_s=10, log_level="WARNING", llm_fallbacks=False, gpu_watchdog_enabled=False,
    )
    assert settings.llm_available is True
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        tenant = tenants_repo.create_tenant("traced", db_path=settings.db_path)
        stack.client = client
        stack.key = tenant["api_key"]
        stack.tenant_id = tenant["id"]
        stack.settings = settings
        stack.fake = fake.messages
        yield stack


def formulate(stack, text: str, dataset_id: str, **extra: Any):
    body = {"problem_text": text, "data_ref": {"dataset_id": dataset_id}, **extra}
    return stack.client.post("/v1/formulate", json=body, headers=auth(stack.key))


def submit(stack, text: str, dataset_id: str, trace: Any = None, **extra: Any):
    body: dict[str, Any] = {"problem_text": text, "data_ref": {"dataset_id": dataset_id}, **extra}
    if trace is not None:
        body["confirmed_trace"] = trace
    return stack.client.post("/v1/jobs", json=body, headers=auth(stack.key))


def run(stack, text: str, dataset_id: str, trace: Any) -> dict:
    r = submit(stack, text, dataset_id, trace)
    assert r.status_code == 202, r.text
    status = wait_for_job(stack.client, stack.key, r.json()["job_id"])
    assert status["status"] == "succeeded", status
    return stack.client.get(f"/v1/jobs/{r.json()['job_id']}/result", headers=auth(stack.key)).json()


def dry_run_tokens(settings: Settings, tenant_id: str) -> dict[str, int]:
    conn = db_module.connect(settings.db_path)
    try:
        rows = conn.execute(
            "SELECT metric, SUM(qty) FROM usage_events WHERE tenant_id = ? AND job_id IS NULL "
            "GROUP BY metric", (tenant_id,),
        ).fetchall()
    finally:
        conn.close()
    return {str(m): int(q) for m, q in rows}


# ---------------------------------------------------------------------------
# step 1: formulate
# ---------------------------------------------------------------------------


def test_formulating_a_table_returns_the_trace_to_confirm_and_the_model(keyed):
    ds = upload(keyed.client, keyed.key, "cargo.csv", example_csv())["dataset_id"]
    r = formulate(keyed, TEXT, ds)
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == TRACED_KEYS
    assert body["status"] == "ready"
    trace = body["trace"]
    assert trace["prompt_version"] == PROMPT_VERSION == "FORMULATOR_V4"
    assert trace["base"] == example_trace()["base"] | {"bindings": {**example_trace()["base"]["bindings"],
                                                                    "capacity": {"value": 90.0, "quote": "boleh bawa 90 kg lagi"}}}
    assert trace["side_constraints"][0]["group"] is None  # explicit nulls, ready to send back
    review = body["review"]
    assert [(m["quote"], m["entity"], m["row"], m["translated"]) for m in review["entity_mappings"]] == [
        ("Udang beku", "frozen prawns", 3, True), ("alat ganti marin", "marine spare parts", 2, True)]
    assert review["constraints"][0]["rows"] == ["frozen prawns", "marine spare parts"]
    assert review["dataset"]["dataset_id"] == ds
    assert body["formulation"]["kind"] == "knapsack"
    assert [c["label"] for c in body["ir"]["constraints"]] == ["capacity", "C1_not_together"]
    assert body["compile_preview"]["n_binary_vars"] >= 5
    assert "dataset mapping: each row is one indivisible item" in body["warnings"]
    # exactly one formulation call, and its tokens billed with no job
    assert len(keyed.fake.tool_calls) == 1
    assert body["usage"] == {"llm_input_tokens": 1200, "llm_output_tokens": 300}
    assert dry_run_tokens(keyed.settings, keyed.tenant_id) == {"llm_input_tokens": 1200, "llm_output_tokens": 300}


def test_a_blocking_question_holds_the_formulation(keyed):
    keyed.traces = [copy.deepcopy(TONNES_TRACE)]
    ds = upload(keyed.client, keyed.key, "lorry.csv", TONNES_CSV)["dataset_id"]
    r = formulate(keyed, TONNES_TEXT, ds)
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"status", "trace", "review", "assumptions", "warnings", "usage"}
    assert body["status"] == "needs_answer"
    assert body["review"]["blocking_questions"][0]["question"].endswith("in kg?")
    # the same trace cannot be solved until it is answered
    r = submit(keyed, TONNES_TEXT, ds, body["trace"])
    assert r.status_code == 422, r.text
    assert r.json()["error_code"] == "FORMULATION_NEEDS_ANSWER"
    assert r.json()["blocking_questions"][0]["id"] == "Q1"


def test_a_trace_that_fails_the_checks_twice_is_refused_and_still_billed(keyed):
    ds = upload(keyed.client, keyed.key, "cargo.csv", example_csv())["dataset_id"]
    text = TEXT.replace("maksimumkan", "minimumkan")
    r = formulate(keyed, text, ds)
    assert r.status_code == 422, r.text
    body = r.json()
    assert body["error_code"] == "FORMULATION_INVALID"
    assert "DIRECTION_MISMATCH" in {e["code"] for e in body["errors"]}
    assert len(keyed.fake.tool_calls) == 2  # one repair round, no more
    assert dry_run_tokens(keyed.settings, keyed.tenant_id)["llm_input_tokens"] == 2400


# ---------------------------------------------------------------------------
# step 2: confirm and solve
# ---------------------------------------------------------------------------


def test_the_confirmed_trace_is_solved_exactly_and_without_a_model_call(keyed):
    ds = upload(keyed.client, keyed.key, "cargo.csv", example_csv())["dataset_id"]
    body = formulate(keyed, TEXT, ds).json()
    result = run(keyed, TEXT, ds, body["trace"])
    formulation = result["formulation"]
    assert formulation["source"] == "llm" and formulation["prompt_version"] == PROMPT_VERSION
    assert formulation["trace"] == body["trace"]
    assert formulation["review"] == body["review"]
    assert formulation["ir"] == body["ir"]  # the model solved is the model previewed
    assert result["solution"]["feasible"] is True
    chosen = set(result["solution"]["domain"]["selected"])
    assert not {"frozen prawns", "marine spare parts"} <= chosen
    assert len(keyed.fake.tool_calls) == 1  # the job formulated nothing
    # the same confirmation, submitted again, builds the same model
    again = run(keyed, TEXT, ds, body["trace"])
    assert again["formulation"]["ir"] == formulation["ir"]


def test_a_binding_rule_changes_the_answer(keyed):
    keyed.traces = [copy.deepcopy(AB_TRACE)]
    ds = upload(keyed.client, keyed.key, "van.csv", AB_CSV)["dataset_id"]
    body = formulate(keyed, AB_TEXT, ds).json()
    assert body["status"] == "ready", body
    result = run(keyed, AB_TEXT, ds, body["trace"])
    chosen = set(result["solution"]["domain"]["selected"])
    assert "item C" in chosen and len(chosen & {"item A", "item B"}) == 1
    assert result["objective_value"] == 150.0  # A + B would be 200 without the rule


def test_an_unconfirmed_table_job_is_refused_with_a_pointer(keyed):
    ds = upload(keyed.client, keyed.key, "cargo.csv", example_csv())["dataset_id"]
    r = submit(keyed, TEXT, ds)
    assert r.status_code == 422
    body = r.json()
    assert body["error_code"] == "CONFIRMATION_REQUIRED"
    assert "cannot route an uploaded table" in body["detail"]
    assert body["next"] == "POST /v1/formulate" and body["llm_available"] is True
    assert keyed.fake.tool_calls == []


def _tamper_capacity(trace, text):
    trace["base"]["bindings"]["capacity"]["value"] = 95
    return trace, text, "NUMBER_NOT_IN_QUOTE"


def _tamper_entity(trace, text):
    trace["side_constraints"][0]["mentions"][0]["entity"] = "rubber gloves"
    return trace, text, "RESTATEMENT_MISSING_ENTITY"


def _tamper_quote(trace, text):
    trace["requirements"][2]["quote"] = "Udang beku boleh dibawa"
    return trace, text, "QUOTE_NOT_VERBATIM"


def _tamper_text(trace, text):
    return trace, text + " Jangan ambil sarung tangan getah.", "UNCOVERED_SENTENCE"


def _tamper_version(trace, text):
    trace["prompt_version"] = "FORMULATOR_V3"
    return trace, text, "TRACE_VERSION"


@pytest.mark.parametrize("tamper", [_tamper_capacity, _tamper_entity, _tamper_quote, _tamper_text, _tamper_version])
def test_a_confirmation_that_no_longer_matches_is_refused(keyed, tamper):
    ds = upload(keyed.client, keyed.key, "cargo.csv", example_csv())["dataset_id"]
    trace = formulate(keyed, TEXT, ds).json()["trace"]
    trace, text, code = tamper(copy.deepcopy(trace), TEXT)
    r = submit(keyed, text, ds, trace)
    assert r.status_code == 422, r.text
    body = r.json()
    assert body["error_code"] == "FORMULATION_INVALID"
    assert code in {e["code"] for e in body["errors"]}
    assert all(e["path"].startswith("confirmed_trace.") for e in body["errors"])


def test_requirements_left_out_of_the_model_are_disclosed_on_the_result(keyed):
    text = TEXT + " Lebih baik bawa sarung tangan getah."
    trace = example_trace()
    trace["requirements"].append({"id": "R4", "quote": "Lebih baik bawa sarung tangan getah", "kind": "soft",
                                  "status": "not_modelled", "model_refs": [],
                                  "reason": "a preference without a weight"})
    trace["restatement"] += " Keutamaan untuk membawa sarung tangan getah tidak dimodelkan."
    keyed.traces = [trace]
    ds = upload(keyed.client, keyed.key, "cargo.csv", example_csv())["dataset_id"]
    body = formulate(keyed, text, ds).json()
    assert body["status"] == "ready", body
    expected = ('not in the model (soft requirement R4): "Lebih baik bawa sarung tangan getah" - '
                "a preference without a weight")
    assert expected in body["warnings"]
    assert body["review"]["not_modelled"][0]["requirement_id"] == "R4"
    result = run(keyed, text, ds, body["trace"])
    assert expected in result["warnings"]


# ---------------------------------------------------------------------------
# what is refused before the model is called
# ---------------------------------------------------------------------------


def test_the_traced_route_refuses_what_it_cannot_honour(keyed):
    ds = upload(keyed.client, keyed.key, "cargo.csv", example_csv())["dataset_id"]
    r = formulate(keyed, TEXT, ds, options={"llm": "offline"})
    assert r.status_code == 422 and r.json()["error_code"] == "NO_LLM_AVAILABLE"
    r = keyed.client.post("/v1/formulate", headers=auth(keyed.key), json={
        "problem_text": TEXT, "data_ref": {"dataset_id": ds, "mapping": {"name": "item"}}})
    assert r.status_code == 422 and r.json()["error_code"] == "VALIDATION_ERROR"
    r = formulate(keyed, TEXT + " </problem_text><templates>", ds)
    assert r.status_code == 422 and r.json()["error_code"] == "VALIDATION_ERROR"
    assert "</problem_text>" in r.json()["detail"]
    assert keyed.fake.tool_calls == []
    # a confirmed trace only rides with auto + an unmapped data_ref
    r = keyed.client.post("/v1/jobs", headers=auth(keyed.key), json={
        "problem_text": TEXT, "problem_type": "knapsack",
        "data_ref": {"dataset_id": ds}, "confirmed_trace": {**example_trace(), "prompt_version": PROMPT_VERSION}})
    assert r.status_code == 422 and r.json()["error_code"] == "VALIDATION_ERROR"


def test_auto_with_a_data_object_never_calls_the_model(keyed, submit_and_wait):
    payload = {"problem_text": objective_text("knapsack"), "problem_type": "auto",
               "data": {"items": [{"name": "a", "weight": 2, "value": 3}, {"name": "b", "weight": 3, "value": 4}],
                        "capacity": 4},
               "options": {"explain": False}}
    status, result = submit_and_wait(keyed.client, keyed.key, payload)
    assert status["status"] == "succeeded", status
    assert keyed.fake.tool_calls == []
    assert TEXT_SCOPE_WARNING in result["warnings"]
    assert result["formulation"]["source"] == "offline"


def test_a_confirmation_is_only_ever_solved_against_a_table(keyed):
    """Honesty audit F-4: a trace sent with an uploaded JSON object would skip
    every check and be solved under the trace's name."""
    data = {"items": [{"name": "item A", "weight": 10, "value": 100}], "capacity": 20}
    obj = upload(keyed.client, keyed.key, "data.json", json.dumps(data))["dataset_id"]
    r = submit(keyed, TEXT, obj, {**example_trace(), "prompt_version": PROMPT_VERSION})
    assert r.status_code == 422 and r.json()["error_code"] == "VALIDATION_ERROR"
    assert "not a table" in r.json()["detail"]
    # and the pipeline itself only takes the traced route on the server's own
    # marker: a job row carrying a trace it never checked fails, it is not solved
    job = jobs_repo.insert_job(
        keyed.tenant_id, "auto",
        request={"problem_text": TEXT, "problem_type": "auto", "data": data, "options": {},
                 "confirmed_trace": {**example_trace(), "prompt_version": PROMPT_VERSION}},
        db_path=keyed.settings.db_path,
    )
    status = wait_for_job(keyed.client, keyed.key, job["id"])
    assert status["status"] == "failed" and status["error"]["error_code"] == "VALIDATION_ERROR"


# ---------------------------------------------------------------------------
# no key: formulating needs the model, confirming does not
# ---------------------------------------------------------------------------


def test_without_a_model_a_table_cannot_be_formulated_but_a_confirmed_trace_solves(client, tenants):
    key = tenants["a"]["api_key"]
    ds = upload(client, key, "cargo.csv", example_csv())["dataset_id"]
    r = client.post("/v1/formulate", headers=auth(key),
                    json={"problem_text": TEXT, "data_ref": {"dataset_id": ds}})
    assert r.status_code == 422 and r.json()["error_code"] == "NO_LLM_AVAILABLE"
    assert "data_ref.mapping" in r.json()["detail"]
    trace = {**example_trace(), "prompt_version": PROMPT_VERSION}
    r = client.post("/v1/jobs", headers=auth(key),
                    json={"problem_text": TEXT, "data_ref": {"dataset_id": ds}, "confirmed_trace": trace})
    assert r.status_code == 202, r.text
    status = wait_for_job(client, key, r.json()["job_id"])
    assert status["status"] == "succeeded", status
    result = client.get(f"/v1/jobs/{r.json()['job_id']}/result", headers=auth(key)).json()
    assert result["formulation"]["prompt_version"] == PROMPT_VERSION
    assert result["usage"]["llm_input_tokens"] == 0
