"""The MCP endpoint (``POST /mcp``, JSON-RPC 2.0).

What these tests hold to:

* it is **not a second security surface**: every tool authenticates with the
  same ``X-API-Key`` and is scoped to the same tenant as the REST route it
  wraps, so an agent can reach exactly what a browser can reach;
* **protocol** faults (unknown method, malformed body) are JSON-RPC ``error``
  objects, while **tool** faults come back as a normal result with
  ``isError: true`` and the problem detail as readable text -- so the model
  can fix its own call instead of seeing a transport failure;
* notifications get ``202`` and no body; batches answer in kind;
* the tools compose into the whole remote path: upload -> inspect -> map ->
  submit -> poll -> result.
"""

from __future__ import annotations

import base64
import json

from app.api.routes_mcp import LATEST_PROTOCOL, SUPPORTED_PROTOCOLS, TOOLS
from tests.conftest import auth, objective_text

CSV = "item,kg,profit\n" + "".join(f"w{n},{n % 9 + 1},{n * 3 % 17 + 2}\n" for n in range(14))
KNAPSACK_MAP = {"name": "item", "weight": "kg", "value": "profit"}


def rpc(client, key, method, params=None, msg_id=1):
    body = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        body["params"] = params
    return client.post("/mcp", json=body, headers=auth(key))


def call(client, key, name, arguments):
    """Invoke a tool; returns (result_envelope, parsed_payload)."""
    r = rpc(client, key, "tools/call", {"name": name, "arguments": arguments})
    assert r.status_code == 200, r.text
    result = r.json()["result"]
    text = result["content"][0]["text"]
    try:
        return result, json.loads(text)
    except ValueError:
        return result, text


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------


def test_initialize_advertises_tools_and_echoes_a_supported_protocol(client, tenants):
    key = tenants["a"]["api_key"]
    r = rpc(client, key, "initialize", {"protocolVersion": SUPPORTED_PROTOCOLS[-1],
                                        "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})
    assert r.status_code == 200
    result = r.json()["result"]
    assert result["protocolVersion"] == SUPPORTED_PROTOCOLS[-1]
    assert result["capabilities"]["tools"] == {"listChanged": False}
    assert result["serverInfo"]["name"] == "qopt"
    assert "qopt_submit_job" in result["instructions"]


def test_an_unknown_protocol_falls_back_to_the_latest(client, tenants):
    r = rpc(client, tenants["a"]["api_key"], "initialize", {"protocolVersion": "1999-01-01"})
    assert r.json()["result"]["protocolVersion"] == LATEST_PROTOCOL


def test_a_notification_gets_202_and_no_body(client, tenants):
    r = client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                    headers=auth(tenants["a"]["api_key"]))
    assert r.status_code == 202 and r.content == b""


def test_tools_list_matches_the_catalog_and_every_tool_has_a_schema(client, tenants):
    r = rpc(client, tenants["a"]["api_key"], "tools/list")
    tools = r.json()["result"]["tools"]
    assert [t["name"] for t in tools] == [t["name"] for t in TOOLS]
    for tool in tools:
        assert tool["description"].strip()
        assert tool["inputSchema"]["type"] == "object"


def test_an_unknown_method_is_a_json_rpc_error(client, tenants):
    r = rpc(client, tenants["a"]["api_key"], "no/such/method")
    assert r.status_code == 200
    assert r.json()["error"]["code"] == -32601


def test_a_malformed_body_is_a_parse_error(client, tenants):
    r = client.post("/mcp", content=b"{not json", headers=auth(tenants["a"]["api_key"]))
    assert r.status_code == 400 and r.json()["error"]["code"] == -32700


def test_a_batch_answers_only_the_requests(client, tenants):
    r = client.post("/mcp", headers=auth(tenants["a"]["api_key"]), json=[
        {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ])
    assert [item["id"] for item in r.json()] == [1, 2]


def test_the_get_channel_says_there_is_no_stream(client, tenants):
    r = client.get("/mcp", headers=auth(tenants["a"]["api_key"]))
    assert r.status_code == 405 and r.json()["error"]["code"] == -32601


# ---------------------------------------------------------------------------
# auth and tenancy -- the same rules as /v1, not a second surface
# ---------------------------------------------------------------------------


def test_mcp_requires_an_api_key(client):
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert r.status_code == 401 and r.json()["error_code"] == "UNAUTHORIZED"


def test_a_tool_cannot_reach_another_tenants_dataset(client, tenants):
    _, out = call(client, tenants["a"]["api_key"], "qopt_upload_dataset",
                  {"filename": "items.csv", "content": CSV, "final": True})
    dataset_id = out["dataset_id"]
    result, body = call(client, tenants["b"]["api_key"], "qopt_get_dataset",
                        {"dataset_id": dataset_id})
    assert result["isError"] is True
    assert body["error_code"] == "DATASET_NOT_FOUND"


def test_mcp_is_disabled_when_the_setting_is_off(settings):
    from fastapi.testclient import TestClient
    from app.main import create_app

    settings.mcp_enabled = False
    with TestClient(create_app(settings)) as c:
        assert c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}).status_code == 404


# ---------------------------------------------------------------------------
# tool failures are readable results, not transport faults
# ---------------------------------------------------------------------------


def test_a_tool_failure_comes_back_as_a_readable_result(client, tenants):
    result, body = call(client, tenants["a"]["api_key"], "qopt_get_dataset",
                        {"dataset_id": "nope"})
    assert result["isError"] is True
    assert body["error_code"] == "DATASET_NOT_FOUND"
    assert "nope" in body["detail"]


def test_an_unknown_tool_is_reported_in_band(client, tenants):
    result, text = call(client, tenants["a"]["api_key"], "qopt_not_a_tool", {})
    assert result["isError"] is True
    assert "Unknown tool" in text


def test_a_bad_mapping_reports_the_reason_the_model_can_act_on(client, tenants):
    key = tenants["a"]["api_key"]
    _, out = call(client, key, "qopt_upload_dataset",
                  {"filename": "items.csv", "content": CSV, "final": True})
    result, body = call(client, key, "qopt_preview_mapping", {
        "dataset_id": out["dataset_id"], "problem_type": "knapsack",
        "mapping": {"name": "item", "weight": "item", "value": "profit"},
        "options": {"capacity": 20},
    })
    assert result["isError"] is True
    assert body["error_code"] == "DATASET_INVALID"
    assert "never read as zero" in body["detail"]


# ---------------------------------------------------------------------------
# the whole remote path over MCP
# ---------------------------------------------------------------------------


def test_list_templates_describes_every_shape(client, tenants):
    _, out = call(client, tenants["a"]["api_key"], "qopt_list_templates", {})
    ids = {t["id"] for t in out["templates"]}
    assert {"tsp", "knapsack", "maxcut", "portfolio", "scheduling"} <= ids
    assert out["max_vars"] >= 1
    for template in out["templates"]:
        assert template["data_schema"]["type"] == "object"


def test_a_chunked_upload_over_mcp_reassembles_and_profiles(client, tenants):
    """Text and base64 chunks interleave; the offsets are the same protocol
    the REST route uses."""
    key = tenants["a"]["api_key"]
    half = len(CSV) // 2
    _, first = call(client, key, "qopt_upload_dataset",
                    {"filename": "items.csv", "content": CSV[:half], "offset": 0, "final": False})
    assert first["status"] == "uploading" and first["next_offset"] == half
    _, second = call(client, key, "qopt_upload_dataset", {
        "filename": "items.csv", "dataset_id": first["dataset_id"],
        "content_base64": base64.b64encode(CSV[half:].encode()).decode(),
        "offset": first["next_offset"], "final": True,
    })
    assert second["status"] == "ready"
    assert second["profile"]["n_rows"] == 14
    assert second["profile"]["columns"] == ["item", "kg", "profit"]


def test_upload_rejects_both_content_forms_at_once(client, tenants):
    result, body = call(client, tenants["a"]["api_key"], "qopt_upload_dataset",
                        {"filename": "x.csv", "content": "a", "content_base64": "YQ=="})
    assert result["isError"] is True
    assert "not both" in body["detail"]


def test_upload_rejects_invalid_base64(client, tenants):
    result, body = call(client, tenants["a"]["api_key"], "qopt_upload_dataset",
                        {"filename": "x.csv", "content_base64": "!!!not base64!!!"})
    assert result["isError"] is True
    assert "base64" in body["detail"]


def test_upload_map_submit_and_read_the_result_over_mcp(client, tenants):
    key = tenants["a"]["api_key"]
    _, uploaded = call(client, key, "qopt_upload_dataset",
                       {"filename": "items.csv", "content": CSV, "final": True})
    dataset_id = uploaded["dataset_id"]

    _, described = call(client, key, "qopt_get_dataset", {"dataset_id": dataset_id})
    assert described["profile"]["numeric_columns"] == ["kg", "profit"]

    _, preview = call(client, key, "qopt_preview_mapping", {
        "dataset_id": dataset_id, "problem_type": "knapsack",
        "mapping": KNAPSACK_MAP, "options": {"capacity": 20},
    })
    assert preview["valid"] and preview["n_binary_vars"] == 14

    _, submitted = call(client, key, "qopt_submit_job", {
        "problem_text": objective_text("knapsack"), "problem_type": "knapsack",
        "data_ref": {"dataset_id": dataset_id, "mapping": KNAPSACK_MAP,
                     "options": {"capacity": 20}},
        "options": {"solver": "auto", "seed": 7, "explain": False},
    })
    job_id = submitted["job_id"]

    import time

    deadline = time.monotonic() + 60
    status = {}
    while time.monotonic() < deadline:
        _, status = call(client, key, "qopt_job_status", {"job_id": job_id})
        if status["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.05)
    assert status["status"] == "succeeded", status

    _, result = call(client, key, "qopt_job_result", {"job_id": job_id})
    assert result["status"] == "succeeded"
    assert result["quality"]["certificate"] == "optimal"
    assert result["kpis"]["n_items"] == 14


def test_job_result_reports_not_ready_instead_of_failing(client, tenants):
    """An agent polling too early gets the job's status, not an exception."""
    key = tenants["a"]["api_key"]
    _, uploaded = call(client, key, "qopt_upload_dataset",
                       {"filename": "items.csv", "content": CSV, "final": True})
    _, submitted = call(client, key, "qopt_submit_job", {
        "problem_text": objective_text("knapsack"), "problem_type": "knapsack",
        "data_ref": {"dataset_id": uploaded["dataset_id"], "mapping": KNAPSACK_MAP,
                     "options": {"capacity": 20}},
        "options": {"solver": "auto", "seed": 1, "explain": False},
    })
    result, body = call(client, key, "qopt_job_result", {"job_id": submitted["job_id"]})
    assert result["isError"] is False
    assert body["status"] in ("queued", "formulating", "compiling", "solving",
                             "postprocessing", "explaining", "succeeded")


def test_list_datasets_is_scoped_to_the_calling_tenant(client, tenants):
    a, b = tenants["a"]["api_key"], tenants["b"]["api_key"]
    call(client, a, "qopt_upload_dataset", {"filename": "mine.csv", "content": CSV, "final": True})
    _, theirs = call(client, b, "qopt_list_datasets", {})
    assert theirs["datasets"] == []
    _, ours = call(client, a, "qopt_list_datasets", {})
    assert [d["filename"] for d in ours["datasets"]] == ["mine.csv"]
    assert ours["datasets"][0]["n_rows"] == 14


# ---------------------------------------------------------------------------
# the formulation engine over MCP (FORMULATOR_V4)
# ---------------------------------------------------------------------------


def test_qopt_formulate_previews_a_template_and_refuses_a_table_without_a_model(client, tenants):
    key = tenants["a"]["api_key"]
    assert "qopt_formulate" in [t["name"] for t in TOOLS]
    _, uploaded = call(client, key, "qopt_upload_dataset",
                       {"filename": "items.csv", "content": CSV, "final": True})
    ds = uploaded["dataset_id"]
    result, body = call(client, key, "qopt_formulate", {
        "problem_text": objective_text("knapsack"), "problem_type": "knapsack",
        "data_ref": {"dataset_id": ds, "mapping": KNAPSACK_MAP, "options": {"capacity": 20}},
    })
    assert result["isError"] is False
    assert body["formulation"]["kind"] == "knapsack" and body["compile_preview"]["n_binary_vars"] >= 14
    # a table under 'auto' is the engine's to read, and this box has no model
    result, body = call(client, key, "qopt_formulate",
                        {"problem_text": objective_text("knapsack"), "data_ref": {"dataset_id": ds}})
    assert result["isError"] is True and body["error_code"] == "NO_LLM_AVAILABLE"


def test_qopt_submit_job_carries_a_confirmed_trace(client, tenants):
    from app.llm.prompts import PROMPT_VERSION
    from tests.conftest import wait_for_job
    from tests.llm_fakes import example_csv, example_trace, prompt_example

    key = tenants["a"]["api_key"]
    text = prompt_example()[0]
    _, uploaded = call(client, key, "qopt_upload_dataset",
                       {"filename": "cargo.csv", "content": example_csv(), "final": True})
    ref = {"dataset_id": uploaded["dataset_id"]}
    # without the confirmation: refused, with the way forward
    result, body = call(client, key, "qopt_submit_job", {"problem_text": text, "data_ref": ref})
    assert result["isError"] is True and body["error_code"] == "CONFIRMATION_REQUIRED"
    assert body["details"]["next"] == "POST /v1/formulate"
    # a malformed trace is a readable VALIDATION_ERROR, never an opaque INTERNAL
    result, body = call(client, key, "qopt_submit_job",
                        {"problem_text": text, "data_ref": ref, "confirmed_trace": {"language": "fr"}})
    assert result["isError"] is True and body["error_code"] == "VALIDATION_ERROR" and body["errors"]
    # the confirmed trace is solved
    result, submitted = call(client, key, "qopt_submit_job", {
        "problem_text": text, "data_ref": ref,
        "confirmed_trace": {**example_trace(), "prompt_version": PROMPT_VERSION},
        "options": {"explain": False},
    })
    assert result["isError"] is False, submitted
    assert wait_for_job(client, key, submitted["job_id"])["status"] == "succeeded"
