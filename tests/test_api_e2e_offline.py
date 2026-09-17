"""HTTP contract, end to end, offline (SPEC section 11 row test_api_e2e_offline).

Independent verification of SPEC section 5 over ``TestClient``: auth codes,
the full submit -> poll -> result lifecycle for every template (named fast path
AND ``problem_type: "auto"`` offline routing off the dataset's own shape), the
dry-run formulate endpoint, the artifacts endpoint, cancel semantics,
pagination, RFC7807 problem bodies, the request-id middleware, size caps,
health/ops, the catalog endpoints and the caveat.

Every test is offline (conftest scrubs the key), seeded, and runs against a
fresh tmp DB with its own worker.  The three fixture tenants (a/b/c) are
interchangeable -- there are no plans, so any of them can do anything, and more
than one exists only to prove tenant isolation.  The rate limiter is exercised
deliberately in test_auth_metering under a tightened service limit.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import pytest

from app import __version__
from app.api.schemas import MAX_DATA_BYTES
from app.llm.explainer import CAVEAT
from app.llm.offline import DEMO_ASSUMPTION
from app.store import jobs as jobs_repo
from app.templates.registry import TEMPLATE_IDS, get_demo_data
from tests.conftest import OBJECTIVE_TEXT, auth, wait_for_job

PROBLEM_JSON = "application/problem+json"
PROBLEM_KEYS = {"type", "title", "status", "detail", "error_code", "stage", "request_id"}
RESULT_KEYS = {
    "job_id", "status", "solution", "objective_value", "kpis", "quality",
    "explanation", "formulation", "solver", "usage", "warnings",
}
STAGE_NAMES = ["submit", "formulating", "compiling", "solving", "postprocessing", "explaining", "complete"]

#: Customer prose for each template: names the problem the way a customer
#: would and states the direction ``app/ir/sense.py`` has to read out of it.
#: The dataset does the routing now (SPEC section 5), so the SPEC section 9
#: keyword router is only a cross-check - these are worded so that the two
#: agree and no "wrong file uploaded" warning is raised.
OFFLINE_TEXTS = {
    "tsp": "Find the shortest route visiting all the cities and returning home.",
    "knapsack": "Pack the highest total value into the knapsack, with capacity 15.",
    "maxcut": "Partition the network into two groups so the cut is as large as possible.",
    "portfolio": "Choose a portfolio of assets that maximises the risk-adjusted return.",
    "scheduling": "Schedule every task into a slot, minimising the number of conflicts.",
}

#: The offline route no longer falls back to the bundled demo dataset when the
#: caller supplies one; this is the assumption it records instead of
#: ``DEMO_ASSUMPTION`` (``app/llm/offline.py::formulate_offline``).
DATASET_ASSUMPTION = "dataset supplied by the caller; values used verbatim"

#: Prose the SPEC section 9 keyword router cannot map to any template (it does
#: state a direction, which the request schema requires of every submission).
UNROUTABLE_TEXT = "Please reduce something unspecified and vague."
#: A dataset carrying none of the five documented signatures.
UNROUTABLE_DATA = {"widgets": ["a", "b"], "budget": 7}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def assert_problem(r, http_status: int, error_code: str) -> dict[str, Any]:
    """RFC7807 shape (SPEC section 5). The integer ``status`` member is pinned
    separately in test_problem_status_member_is_the_http_status so that one
    defect does not mask the code-specific assertions here."""
    assert r.status_code == http_status, r.text
    assert r.headers.get("content-type", "").startswith(PROBLEM_JSON), r.headers.get("content-type")
    body = r.json()
    missing = PROBLEM_KEYS - set(body)
    assert not missing, f"problem body missing {missing}: {body}"
    assert body["error_code"] == error_code, body
    assert body["type"] == f"https://qopt.dev/errors/{error_code}", body
    assert isinstance(body["title"], str) and body["title"]
    assert isinstance(body["detail"], str) and body["detail"]
    assert body["request_id"] == r.headers.get("x-request-id")
    assert "Traceback" not in r.text and "traceback" not in r.text.lower()
    return body


def fast_path_payload(template_id: str, **options: Any) -> dict[str, Any]:
    opts = {"seed": 42, "time_limit_s": 10}
    opts.update(options)
    return {
        "problem_type": template_id,
        "problem_text": OBJECTIVE_TEXT[template_id],
        "data": get_demo_data(template_id),
        "options": opts,
    }


def submit(client, api_key: str, payload: dict[str, Any]) -> str:
    r = client.post("/v1/jobs", json=payload, headers=auth(api_key))
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["status"] == "queued"
    assert body["links"] == {
        "self": f"/v1/jobs/{body['job_id']}",
        "result": f"/v1/jobs/{body['job_id']}/result",
    }
    uuid.UUID(body["job_id"], version=4)
    return body["job_id"]


def assert_succeeded_result(result: dict[str, Any], job_id: str) -> None:
    assert set(result) >= RESULT_KEYS, set(result)
    assert result["job_id"] == job_id and result["status"] == "succeeded"
    sol = result["solution"]
    assert sol["feasible"] is True and sol["violations"] == []
    assert sol["source"] in ("solver", "repaired_solver", "classical_baseline")
    assert isinstance(sol["assignments"], dict) and sol["assignments"]
    assert isinstance(sol["domain"], dict)
    assert isinstance(result["objective_value"], (int, float))
    assert result["quality"]["certificate"] in ("optimal", "heuristic")
    assert result["explanation"]["caveat"] == CAVEAT
    assert result["explanation"]["text"].endswith(CAVEAT)
    assert result["explanation"]["generated_by"] == "template"
    assert result["formulation"]["source"] in ("template", "offline")
    assert isinstance(result["formulation"]["ir"], dict) and result["formulation"]["ir"]
    assert result["solver"]["mode"] == "simulated"
    assert result["solver"]["backend"] in ("exact", "annealer")
    assert result["solver"]["n_binary_vars"] >= 1
    assert result["usage"]["llm_input_tokens"] == 0 and result["usage"]["llm_output_tokens"] == 0
    assert result["usage"]["solver_wall_ms"] == result["solver"]["wall_ms"]
    assert isinstance(result["warnings"], list)


# ---------------------------------------------------------------------------
# auth (401 / 403)
# ---------------------------------------------------------------------------


def test_missing_key_is_401(client):
    assert_problem(client.get("/v1/jobs"), 401, "UNAUTHORIZED")


def test_unknown_key_is_401(client):
    assert_problem(client.get("/v1/jobs", headers=auth("qopt_sk_definitely-not-a-key")), 401, "UNAUTHORIZED")


def test_revoked_key_is_401(client, tenants, admin_headers):
    old = tenants["a"]["api_key"]
    assert client.get("/v1/jobs", headers=auth(old)).status_code == 200
    r = client.post(f"/v1/admin/tenants/{tenants['a']['id']}/rotate-key", headers=admin_headers)
    assert r.status_code == 200, r.text
    assert_problem(client.get("/v1/jobs", headers=auth(old)), 401, "UNAUTHORIZED")


def test_disabled_tenant_is_403(client, tenants, admin_headers):
    key = tenants["a"]["api_key"]
    r = client.patch(f"/v1/admin/tenants/{tenants['a']['id']}", json={"disabled": True}, headers=admin_headers)
    assert r.status_code == 200 and r.json()["disabled"] is True, r.text
    body = assert_problem(client.get("/v1/jobs", headers=auth(key)), 403, "FORBIDDEN_TIER")
    assert body.get("disabled") is True
    # re-enable restores access
    client.patch(f"/v1/admin/tenants/{tenants['a']['id']}", json={"disabled": False}, headers=admin_headers)
    assert client.get("/v1/jobs", headers=auth(key)).status_code == 200


# ---------------------------------------------------------------------------
# lifecycle: fast path (problem_type + data) for each template
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("template_id", TEMPLATE_IDS)
def test_fast_path_lifecycle(client, tenants, template_id):
    key = tenants["a"]["api_key"]
    job_id = submit(client, key, fast_path_payload(template_id))
    status = wait_for_job(client, key, job_id, timeout_s=30)
    assert status["status"] == "succeeded", status
    assert [s["name"] for s in status["stages"]] == STAGE_NAMES
    assert all(s["status"] == "done" for s in status["stages"]), status["stages"]
    for s in status["stages"][1:-1]:
        assert isinstance(s["ms"], (int, float)) and s["ms"] >= 0, s
    assert status["error"] is None
    assert status["started_at"] and status["finished_at"] and status["created_at"]

    r = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key))
    assert r.status_code == 200, r.text
    result = r.json()
    assert_succeeded_result(result, job_id)
    assert result["formulation"]["source"] == "template"
    assert result["formulation"]["prompt_version"] is None
    assert result["solver"]["params"].get("seed") == 42
    # the listing shows the job with its problem_type
    listed = client.get("/v1/jobs", headers=auth(key)).json()["jobs"]
    assert [j["job_id"] for j in listed] == [job_id]
    assert listed[0]["problem_type"] == template_id and listed[0]["status"] == "succeeded"


# ---------------------------------------------------------------------------
# lifecycle: problem_type "auto" routed offline off the dataset's own shape
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("template_id", TEMPLATE_IDS)
def test_offline_text_lifecycle(client, tenants, template_id):
    """``problem_type`` left at "auto" with no LLM: the DATASET's shape selects
    the template and its values are used verbatim (SPEC section 5), while the
    prose supplies the objective direction that is checked against the model."""
    key = tenants["a"]["api_key"]
    job_id = submit(client, key, {
        "problem_text": OFFLINE_TEXTS[template_id],
        "data": get_demo_data(template_id),
        "options": {"seed": 7, "time_limit_s": 10},
    })
    status = wait_for_job(client, key, job_id, timeout_s=30)
    assert status["status"] == "succeeded", status
    result = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()
    assert_succeeded_result(result, job_id)
    assert result["formulation"]["source"] == "offline"
    assert result["usage"]["llm_input_tokens"] == 0
    # the caller's dataset routed the job; the bundled demo fallback is gone
    assert DATASET_ASSUMPTION in result["formulation"]["assumptions"], result["formulation"]["assumptions"]
    assert DEMO_ASSUMPTION not in result["formulation"]["assumptions"], result["formulation"]["assumptions"]
    listed = client.get("/v1/jobs", headers=auth(key)).json()["jobs"][0]
    assert listed["job_id"] == job_id
    # numbers come from the dataset and never from the prose: the knapsack text
    # says "capacity 15", the dataset says 100, and the model is built on 100
    if template_id == "knapsack":
        assert "capacity 15" in OFFLINE_TEXTS["knapsack"]
        caps = [c for c in result["formulation"]["ir"]["constraints"] if c["label"] == "capacity"]
        assert caps and caps[0]["rhs"] == float(get_demo_data("knapsack")["capacity"])
        assert not any("15" in a for a in result["formulation"]["assumptions"]), result["formulation"]["assumptions"]


def test_offline_formulation_is_byte_identical(client, tenants):
    key = tenants["c"]["api_key"]
    irs = []
    for _ in range(2):
        job_id = submit(client, key, {
            "problem_text": OFFLINE_TEXTS["maxcut"],
            "data": get_demo_data("maxcut"),
            "options": {"seed": 3, "llm": "offline"},
        })
        assert wait_for_job(client, key, job_id, timeout_s=30)["status"] == "succeeded"
        irs.append(json.dumps(client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()["formulation"]["ir"], sort_keys=True))
    assert irs[0] == irs[1]


def test_unrecognisable_dataset_is_422_at_submit(client, tenants):
    """``data`` is mandatory and, under ``problem_type: "auto"``, has to name
    its own template: a dataset matching none of the five signatures is refused
    by the request schema and no job is created (SPEC section 5).

    This replaces the old "unroutable free text" job: prose alone can no longer
    be submitted, so the dataset - not the wording - is what an unsupported
    problem now fails on.  The ``NO_LLM_AVAILABLE`` path that used to fire here
    is unreachable over HTTP and is covered at unit level in test_offline.py.
    """
    key = tenants["a"]["api_key"]
    r = client.post(
        "/v1/jobs",
        json={"problem_text": UNROUTABLE_TEXT, "data": UNROUTABLE_DATA},
        headers=auth(key),
    )
    body = assert_problem(r, 422, "VALIDATION_ERROR")
    messages = " ".join(e["message"] for e in body["errors"])
    for name in TEMPLATE_IDS:
        assert name in messages, messages
    assert "problem_type" in messages  # the explicit-type / generic alternative
    assert client.get("/v1/jobs", headers=auth(key)).json()["jobs"] == []  # nothing queued
    # the very same prose is fine once a dataset names its shape: routing is
    # the dataset's job now, and the words only have to state the direction
    job_id = submit(client, key, {"problem_text": UNROUTABLE_TEXT, "data": get_demo_data("scheduling")})
    assert wait_for_job(client, key, job_id, timeout_s=30)["status"] == "succeeded"


def test_unrecognisable_dataset_dry_run_is_422(client, tenants):
    r = client.post(
        "/v1/formulate",
        json={"problem_text": UNROUTABLE_TEXT, "data": UNROUTABLE_DATA},
        headers=auth(tenants["a"]["api_key"]),
    )
    body = assert_problem(r, 422, "VALIDATION_ERROR")
    messages = " ".join(e["message"] for e in body["errors"])
    for name in TEMPLATE_IDS:
        assert name in messages, messages
    assert "generic" in messages  # the "supply your own formulation" alternative
    assert body["stage"] is None  # rejected at the schema layer, before any stage


def test_no_key_forces_offline_even_with_llm_auto(client, tenants):
    """The LLM path needs a server-side key and nothing else -- no plan gates it.
    With no key configured, ``llm: "auto"`` routes offline for every tenant."""
    key = tenants["b"]["api_key"]
    job_id = submit(client, key, {
        "problem_text": OFFLINE_TEXTS["knapsack"],
        "data": get_demo_data("knapsack"),
        "options": {"llm": "auto", "seed": 1},
    })
    status = wait_for_job(client, key, job_id, timeout_s=30, poll_s=0.25)
    assert status["status"] == "succeeded", status
    result = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()
    assert result["formulation"]["source"] == "offline"
    assert result["explanation"]["caveat"] == CAVEAT


# ---------------------------------------------------------------------------
# dry run: POST /v1/formulate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("template_id", TEMPLATE_IDS)
def test_formulate_dry_run_returns_ir_and_penalty_report_without_a_job(client, tenants, template_id):
    key = tenants["a"]["api_key"]
    r = client.post(
        "/v1/formulate",
        json={"problem_type": template_id, "problem_text": OBJECTIVE_TEXT[template_id], "data": get_demo_data(template_id)},
        headers=auth(key),
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"formulation", "ir", "assumptions", "warnings", "compile_preview", "usage"}
    assert body["formulation"]["kind"] == template_id and "data" in body["formulation"]
    assert isinstance(body["ir"], dict) and body["ir"].get("variables")
    assert isinstance(body["assumptions"], list) and isinstance(body["warnings"], list)
    preview = body["compile_preview"]
    assert preview["n_binary_vars"] >= 1
    assert isinstance(preview["penalty_report"], list)
    for row in preview["penalty_report"]:
        assert isinstance(row, dict)
    assert body["usage"] == {"llm_input_tokens": 0, "llm_output_tokens": 0}
    # no job created
    assert client.get("/v1/jobs", headers=auth(key)).json()["jobs"] == []
    assert jobs_repo.list_jobs(tenants["a"]["id"], db_path=client.app.state.settings.db_path)[0] == []


def test_formulate_dry_run_offline_text_matches_job_ir(client, tenants):
    key = tenants["a"]["api_key"]
    request = {"problem_text": OFFLINE_TEXTS["knapsack"], "data": get_demo_data("knapsack")}
    dry = client.post("/v1/formulate", json=request, headers=auth(key))
    assert dry.status_code == 200, dry.text
    job_id = submit(client, key, dict(request, options={"seed": 1}))
    assert wait_for_job(client, key, job_id, timeout_s=30)["status"] == "succeeded"
    ir_job = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()["formulation"]["ir"]
    assert json.dumps(dry.json()["ir"], sort_keys=True) == json.dumps(ir_job, sort_keys=True)


def test_formulate_dry_run_invalid_data_is_422_with_validator_list(client, tenants):
    """SPEC section 5, dry run: "Errors use the same codes (``FORMULATION_INVALID``
    carries the validator list)".  Note the deliberate divergence from
    ``POST /v1/jobs``, which validates the same ``data`` at submit time and
    reports ``DATASET_INVALID`` (both 422, both carrying the list; the error
    path prefix and the stage differ as well).  Pinned here so neither drifts."""
    key = tenants["a"]["api_key"]
    bad = {"items": [{"name": "a", "weight": -1, "value": 1}], "capacity": 5}
    request = {"problem_type": "knapsack", "problem_text": OBJECTIVE_TEXT["knapsack"], "data": bad}
    r = client.post("/v1/formulate", json=request, headers=auth(key))
    body = assert_problem(r, 422, "FORMULATION_INVALID")
    assert isinstance(body.get("errors"), list) and body["errors"]
    assert {"code", "path", "message"} <= set(body["errors"][0])
    assert body["errors"][0]["path"] == "data.items[0].weight", body["errors"]
    assert body["stage"] == "formulating"

    r = client.post("/v1/jobs", json=request, headers=auth(key))
    submit_body = assert_problem(r, 422, "DATASET_INVALID")
    assert submit_body["errors"][0]["path"] == "items[0].weight", submit_body["errors"]
    assert submit_body["template_id"] == "knapsack"
    assert submit_body["stage"] is None  # rejected before the job exists
    assert client.get("/v1/jobs", headers=auth(key)).json()["jobs"] == []  # no job created


def test_formulate_dry_run_generic_invalid_model_is_422_formulation_invalid(client, tenants):
    key = tenants["a"]["api_key"]
    dangling = {
        "sense": "minimize",
        "variables": [{"name": "x", "meaning": "x"}],
        "objective": {"linear": [{"var": "ghost", "coef": 1.0}], "quadratic": [], "constant": 0.0},
        "constraints": [],
        "decode_spec": {"shape": "selection"},
        "assumptions": [],
    }
    r = client.post(
        "/v1/formulate",
        json={"problem_type": "generic", "problem_text": OBJECTIVE_TEXT["generic"], "data": dangling},
        headers=auth(key),
    )
    body = assert_problem(r, 422, "FORMULATION_INVALID")
    assert isinstance(body.get("errors"), list) and body["errors"]


# ---------------------------------------------------------------------------
# artifacts: open to every tenant + shape
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("who", ["a", "b", "c"])
def test_artifacts_200_for_every_tenant(client, tenants, who):
    """Inspecting the compiled QUBO is how a customer checks our arithmetic, so
    it is never gated: every API key gets 200."""
    key = tenants[who]["api_key"]
    job_id = submit(client, key, fast_path_payload("maxcut"))
    assert wait_for_job(client, key, job_id, timeout_s=30)["status"] == "succeeded"
    r = client.get(f"/v1/jobs/{job_id}/artifacts", headers=auth(key))
    assert r.status_code == 200, r.text
    body = r.json()
    assert {"ir", "qubo", "penalty_report", "variable_map", "samples_top"} <= set(body)
    assert body["job_id"] == job_id
    for k in ("n_binary_vars", "n_terms", "density", "max_abs_coef", "dynamic_range", "norm_scale"):
        assert k in body["qubo"], body["qubo"]
    assert isinstance(body["penalty_report"], list)
    assert isinstance(body["variable_map"], dict) and body["variable_map"]
    assert isinstance(body["samples_top"], list) and body["samples_top"]
    top = body["samples_top"][0]
    assert {"bits", "energy", "occurrences"} <= set(top)
    result_ir = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()["formulation"]["ir"]
    assert body["ir"] == result_ir


def test_artifacts_before_compile_is_409(paused_client, paused_tenants):
    key = paused_tenants["a"]["api_key"]
    job_id = submit(paused_client, key, fast_path_payload("knapsack"))
    assert_problem(paused_client.get(f"/v1/jobs/{job_id}/artifacts", headers=auth(key)), 409, "RESULT_NOT_READY")


# ---------------------------------------------------------------------------
# cancel
# ---------------------------------------------------------------------------


def test_delete_cancels_a_queued_job(paused_client, paused_tenants):
    key = paused_tenants["a"]["api_key"]
    job_id = submit(paused_client, key, fast_path_payload("knapsack"))
    r = paused_client.delete(f"/v1/jobs/{job_id}", headers=auth(key))
    assert r.status_code == 200, r.text
    assert r.json() == {"job_id": job_id, "status": "cancelled"}
    status = paused_client.get(f"/v1/jobs/{job_id}", headers=auth(key)).json()
    assert status["status"] == "cancelled" and status["finished_at"]
    assert {s["name"]: s["status"] for s in status["stages"]}["formulating"] == "skipped"
    # a second DELETE is 409: the job is no longer queued
    assert_problem(paused_client.delete(f"/v1/jobs/{job_id}", headers=auth(key)), 409, "JOB_NOT_CANCELLABLE")
    # result of a cancelled job -> 409 RESULT_NOT_READY
    assert_problem(paused_client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)), 409, "RESULT_NOT_READY")


def test_delete_is_409_once_running(paused_client, paused_tenants, settings):
    key = paused_tenants["a"]["api_key"]
    job_id = submit(paused_client, key, fast_path_payload("knapsack"))
    jobs_repo.transition(job_id, status="solving", stage="solving", db_path=settings.db_path)
    body = assert_problem(paused_client.delete(f"/v1/jobs/{job_id}", headers=auth(key)), 409, "JOB_NOT_CANCELLABLE")
    assert body["stage"] == "solving"
    # best-effort abort flag was set for the running pipeline
    assert jobs_repo.get_job(job_id, db_path=settings.db_path)["cancel_requested"] is True


def test_delete_is_409_once_finished(client, tenants):
    key = tenants["a"]["api_key"]
    job_id = submit(client, key, fast_path_payload("knapsack"))
    assert wait_for_job(client, key, job_id, timeout_s=30)["status"] == "succeeded"
    assert_problem(client.delete(f"/v1/jobs/{job_id}", headers=auth(key)), 409, "JOB_NOT_CANCELLABLE")
    assert client.get(f"/v1/jobs/{job_id}", headers=auth(key)).json()["status"] == "succeeded"


def test_delete_unknown_job_is_404(client, tenants):
    assert_problem(client.delete(f"/v1/jobs/{uuid.uuid4()}", headers=auth(tenants['a']["api_key"])), 404, "JOB_NOT_FOUND")


# ---------------------------------------------------------------------------
# result readiness / failed closure
# ---------------------------------------------------------------------------


def test_result_409_while_queued_and_running(paused_client, paused_tenants, settings):
    key = paused_tenants["a"]["api_key"]
    job_id = submit(paused_client, key, fast_path_payload("knapsack"))
    assert_problem(paused_client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)), 409, "RESULT_NOT_READY")
    jobs_repo.transition(job_id, status="solving", stage="solving", db_path=settings.db_path)
    body = assert_problem(paused_client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)), 409, "RESULT_NOT_READY")
    assert body["stage"] == "solving"
    status = paused_client.get(f"/v1/jobs/{job_id}", headers=auth(key)).json()
    assert status["status"] == "solving"
    stages = {s["name"]: s["status"] for s in status["stages"]}
    assert stages == {
        "submit": "done", "formulating": "done", "compiling": "done", "solving": "running",
        "postprocessing": "pending", "explaining": "pending", "complete": "pending",
    }


def test_failed_job_returns_200_closure(client, tenants):
    key = tenants["a"]["api_key"]
    infeasible = {
        "sense": "minimize",
        "variables": [{"name": "x", "meaning": "x"}],
        "objective": {"linear": [{"var": "x", "coef": 1.0}], "quadratic": [], "constant": 0.0},
        "constraints": [{
            "label": "impossible", "type": "linear_le", "terms": [{"var": "x", "coef": 1.0}],
            "group": None, "rhs": -1.0, "k": None, "penalty_hint": None,
        }],
        "decode_spec": {"shape": "selection"},
        "assumptions": [],
    }
    job_id = submit(client, key, {
        "problem_type": "generic",
        "problem_text": OBJECTIVE_TEXT["generic"],
        "data": infeasible,
        "options": {"seed": 1},
    })
    status = wait_for_job(client, key, job_id, timeout_s=30)
    assert status["status"] == "failed", status
    assert status["error"]["error_code"] == "COMPILE_ERROR" and status["error"]["stage"] == "compiling"
    stages = {s["name"]: s["status"] for s in status["stages"]}
    assert stages["formulating"] == "done" and stages["compiling"] == "failed" and stages["solving"] == "skipped"
    r = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key))
    assert r.status_code == 200, r.text
    assert not r.headers["content-type"].startswith(PROBLEM_JSON)
    body = r.json()
    assert body["status"] == "failed" and body["job_id"] == job_id
    assert set(body["error"]) >= {"error_code", "detail", "stage"}
    assert body["error"]["error_code"] == "COMPILE_ERROR"
    assert "Traceback" not in json.dumps(body)


def test_result_of_foreign_or_unknown_job_is_404(client, tenants):
    assert_problem(client.get(f"/v1/jobs/{uuid.uuid4()}/result", headers=auth(tenants['a']["api_key"])), 404, "JOB_NOT_FOUND")
    assert_problem(client.get(f"/v1/jobs/{uuid.uuid4()}", headers=auth(tenants['a']["api_key"])), 404, "JOB_NOT_FOUND")


# ---------------------------------------------------------------------------
# listing / pagination
# ---------------------------------------------------------------------------


def test_list_jobs_pagination_with_opaque_cursor(paused_client, paused_tenants):
    key = paused_tenants["a"]["api_key"]
    ids = [submit(paused_client, key, fast_path_payload("knapsack")) for _ in range(5)]
    seen: list[str] = []
    cursor = None
    pages = 0
    while True:
        url = "/v1/jobs?limit=2" + (f"&cursor={cursor}" if cursor else "")
        r = paused_client.get(url, headers=auth(key))
        assert r.status_code == 200, r.text
        body = r.json()
        assert set(body) == {"jobs", "next_cursor"}
        assert len(body["jobs"]) <= 2
        for j in body["jobs"]:
            assert set(j) == {"job_id", "status", "problem_type", "created_at", "finished_at"}
            assert j["status"] == "queued" and j["problem_type"] == "knapsack"
        seen.extend(j["job_id"] for j in body["jobs"])
        pages += 1
        cursor = body["next_cursor"]
        if cursor is None:
            break
        assert isinstance(cursor, str) and cursor not in ids  # opaque: not a job id
        assert pages < 10
    assert pages == 3
    assert len(seen) == 5 and len(set(seen)) == 5 and set(seen) == set(ids)
    assert seen[0] == ids[-1]  # newest first
    # default page holds all five, no cursor
    body = paused_client.get("/v1/jobs", headers=auth(key)).json()
    assert [j["job_id"] for j in body["jobs"]] == seen and body["next_cursor"] is None


def test_list_jobs_limit_above_100_is_422(client, tenants):
    body = assert_problem(client.get("/v1/jobs?limit=101", headers=auth(tenants["a"]["api_key"])), 422, "VALIDATION_ERROR")
    assert any("limit" in e.get("path", "") for e in body.get("errors", [])), body
    assert_problem(client.get("/v1/jobs?limit=0", headers=auth(tenants["a"]["api_key"])), 422, "VALIDATION_ERROR")
    assert client.get("/v1/jobs?limit=100", headers=auth(tenants["a"]["api_key"])).status_code == 200


def test_list_jobs_status_filter(paused_client, paused_tenants):
    key = paused_tenants["a"]["api_key"]
    a = submit(paused_client, key, fast_path_payload("knapsack"))
    b = submit(paused_client, key, fast_path_payload("knapsack"))
    assert paused_client.delete(f"/v1/jobs/{a}", headers=auth(key)).status_code == 200
    assert [j["job_id"] for j in paused_client.get("/v1/jobs?status=cancelled", headers=auth(key)).json()["jobs"]] == [a]
    assert [j["job_id"] for j in paused_client.get("/v1/jobs?status=queued", headers=auth(key)).json()["jobs"]] == [b]
    assert paused_client.get("/v1/jobs?status=succeeded", headers=auth(key)).json()["jobs"] == []
    assert_problem(paused_client.get("/v1/jobs?status=bogus", headers=auth(key)), 422, "VALIDATION_ERROR")


def test_list_jobs_garbage_cursor_does_not_error(paused_client, paused_tenants):
    key = paused_tenants["a"]["api_key"]
    submit(paused_client, key, fast_path_payload("knapsack"))
    r = paused_client.get("/v1/jobs?cursor=not-a-real-cursor", headers=auth(key))
    assert r.status_code in (200, 422), r.text
    if r.status_code == 200:
        assert len(r.json()["jobs"]) == 1


# ---------------------------------------------------------------------------
# RFC7807 + request id
# ---------------------------------------------------------------------------


def test_problem_status_member_is_the_http_status(paused_client, paused_tenants, settings):
    """RFC7807 section 3.1 and the SPEC section 5 example body (``"status": 422``):
    the ``status`` member is the HTTP status code, as an integer.

    KNOWN DEFECT (finding A-1): ``QoptError.problem_dict`` in ``app/errors.py``
    ends with ``body.update(self.details)``, so the ``details={"status": ...}``
    that ``routes_jobs.py`` attaches to ``ResultNotReadyError`` and
    ``JobNotCancellableError`` overwrites the reserved member with the JOB
    status string ("queued"/"cancelled"/"succeeded").  Fix belongs in
    ``app/errors.py``: merge ``details`` first and then set the reserved keys
    (type/title/status/detail/error_code/stage/request_id), or expose the job
    status under a non-reserved name such as ``job_status``."""
    key = paused_tenants["a"]["api_key"]
    job_id = submit(paused_client, key, fast_path_payload("knapsack"))
    cases = [
        (paused_client.get("/v1/jobs"), 401),
        (paused_client.get(f"/v1/jobs/{uuid.uuid4()}", headers=auth(key)), 404),
        (paused_client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)), 409),
        (paused_client.get("/v1/jobs?limit=101", headers=auth(key)), 422),
        (paused_client.get("/no-such-route", headers=auth(key)), 404),
        (paused_client.put("/v1/jobs", headers=auth(key)), 405),
    ]
    assert paused_client.delete(f"/v1/jobs/{job_id}", headers=auth(key)).status_code == 200
    cases.append((paused_client.delete(f"/v1/jobs/{job_id}", headers=auth(key)), 409))
    cases.append((paused_client.get(f"/v1/jobs/{job_id}/artifacts", headers=auth(key)), 409))
    # another tenant's job is indistinguishable from a missing one (404).  This
    # used to be a 403 from the free-plan artifacts gate; with no plans left,
    # tenant isolation is the only thing that can refuse here.
    cases.append((paused_client.get(f"/v1/jobs/{job_id}/artifacts", headers=auth(paused_tenants['b']["api_key"])), 404))
    wrong = []
    for r, expected in cases:
        assert r.status_code == expected, r.text
        assert r.headers["content-type"].startswith(PROBLEM_JSON)
        body = r.json()
        if body.get("status") != expected or not isinstance(body.get("status"), int):
            wrong.append((expected, body.get("error_code"), body.get("status")))
    assert not wrong, f"problem+json 'status' member is not the HTTP status: {wrong}"


def test_sqa_knobs_round_trip_into_the_recorded_solver_params(client, tenants):
    """What the dashboard's sqa row sends is what the server ran with: every
    knob comes back in ``solver.params`` under its recorded name, and the
    solver block is honest about the class and the device."""
    key = tenants["a"]["api_key"]
    body = {
        "problem_type": "maxcut", "problem_text": OBJECTIVE_TEXT["maxcut"], "data": get_demo_data("maxcut"),
        "options": {"solver": "sqa", "seed": 1, "time_limit_s": 30, "explain": False, "llm": "offline",
                    "num_reads": 32, "sqa_trotter": 8, "sqa_num_sweeps": 50, "sqa_beta": 5, "sqa_gamma0": 1},
    }
    r = client.post("/v1/jobs", json=body, headers=auth(key))
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    status = wait_for_job(client, key, job_id, timeout_s=90, poll_s=0.25)
    assert status["status"] == "succeeded", status
    blk = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()["solver"]
    assert blk["backend"] == "sqa" and blk["mode"] == "simulated" and blk["solver_class"] == "quantum_inspired"
    p = blk["params"]
    assert (p["num_trotter"], p["num_sweeps"], p["beta"], p["gamma0"], p["num_replicas"]) == (8, 50, 5.0, 1.0, 32)
    assert p["gamma_end"] == pytest.approx(0.01) and p["energy_scale"] > 0
    assert p["device"] == blk["device"] and isinstance(p["cuda_graph"], bool)


def test_pt_knobs_round_trip_into_the_recorded_solver_params(client, tenants):
    """What a client sends for the pt row is what the server ran with: every
    knob comes back in ``solver.params`` under its recorded name, the solver
    block says classical (the GPU-classical row) and names the device."""
    key = tenants["a"]["api_key"]
    body = {
        "problem_type": "maxcut", "problem_text": OBJECTIVE_TEXT["maxcut"], "data": get_demo_data("maxcut"),
        "options": {"solver": "pt", "seed": 1, "time_limit_s": 30, "explain": False, "llm": "offline",
                    "pt_replicas": 4, "pt_temps": 8, "pt_sweeps": 500, "pt_swap_interval": 5},
    }
    r = client.post("/v1/jobs", json=body, headers=auth(key))
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    status = wait_for_job(client, key, job_id, timeout_s=90, poll_s=0.25)
    assert status["status"] == "succeeded", status
    blk = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()["solver"]
    assert blk["backend"] == "pt" and blk["mode"] == "simulated" and blk["solver_class"] == "classical"
    p = blk["params"]
    assert (p["num_replicas"], p["num_temps"], p["num_sweeps"], p["swap_interval"]) == (4, 8, 500, 5)
    assert p["num_chains"] == 32 and p["swap_rounds"] == 100 and len(p["swap_acceptance_rate"]) == 7
    assert p["ladder"] == "geometric" and p["beta_min"] < p["beta_max"] and len(p["betas"]) == 8
    assert p["device"] == blk["device"] and p["budget_capped"] is False


def test_every_error_is_problem_json_with_request_id(client, tenants):
    key = tenants["a"]["api_key"]
    for r, code, err in [
        (client.get("/v1/solvers"), 401, "UNAUTHORIZED"),
        (client.get(f"/v1/jobs/{uuid.uuid4()}", headers=auth(key)), 404, "JOB_NOT_FOUND"),
        (client.post("/v1/jobs", json={}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.post("/v1/jobs", json={"problem_type": "nope", "data": {}}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.post("/v1/jobs", json={"problem_text": "route", "bogus": 1}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.post("/v1/jobs", json={"problem_text": "route", "options": {"solver": "warp"}}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        # sqa knobs: an odd Trotter count has no checkerboard; out-of-range values are refused at intake
        (client.post("/v1/jobs", json={"problem_text": "route", "options": {"solver": "sqa", "sqa_trotter": 7}}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.post("/v1/jobs", json={"problem_text": "route", "options": {"solver": "sqa", "sqa_trotter": 0}}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.post("/v1/jobs", json={"problem_text": "route", "options": {"solver": "sqa", "sqa_num_sweeps": 5}}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.post("/v1/jobs", json={"problem_text": "route", "options": {"solver": "sqa", "sqa_beta": 0}}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.post("/v1/jobs", json={"problem_text": "route", "options": {"solver": "sqa", "sqa_gamma0": -1}}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        # pt knobs: a one-temperature ladder has no exchange; 0 is never "use the default"
        (client.post("/v1/jobs", json={"problem_text": "route", "options": {"solver": "pt", "pt_temps": 1}}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.post("/v1/jobs", json={"problem_text": "route", "options": {"solver": "pt", "pt_sweeps": 50}}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.post("/v1/jobs", json={"problem_text": "route", "options": {"solver": "pt", "pt_swap_interval": 0}}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.post("/v1/jobs", json={"problem_text": "route", "options": {"solver": "pt", "pt_replicas": 0}}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.post("/v1/jobs", json={"problem_type": "auto", "data": {"x": 1}}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.post("/v1/jobs", json={"problem_type": "knapsack", "data": {"items": [], "capacity": 0}}, headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.get("/v1/templates/nope", headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.get("/v1/usage?from=yesterday", headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.get("/v1/usage?format=xml", headers=auth(key)), 422, "VALIDATION_ERROR"),
        (client.get("/definitely/not/here"), 404, "NOT_FOUND"),
        (client.put("/v1/jobs", headers=auth(key)), 405, "METHOD_NOT_ALLOWED"),
    ]:
        body = assert_problem(r, code, err)
        uuid.UUID(body["request_id"], version=4)
        assert body["status"] == code, body


def test_validation_error_carries_validator_list(client, tenants):
    """A dataset that fails the template schema carries the machine-readable
    issue list, whichever of the two 422 codes it lands under."""
    key = tenants["a"]["api_key"]
    r = client.post(
        "/v1/jobs",
        json={"problem_type": "tsp", "problem_text": OBJECTIVE_TEXT["tsp"],
              "data": {"cities": ["A"], "distance_matrix": [[0]]}},
        headers=auth(key),
    )
    body = assert_problem(r, 422, "DATASET_INVALID")
    assert isinstance(body["errors"], list) and body["errors"]
    assert {"code", "path", "message"} <= set(body["errors"][0])


def test_missing_required_fields_carry_the_field_paths(client, tenants):
    """The other 422: the request body itself is incomplete.  Kept distinct
    from DATASET_INVALID so a caller can tell "you forgot a field" from
    "your dataset is wrong"."""
    key = tenants["a"]["api_key"]
    r = client.post("/v1/jobs", json={"problem_type": "tsp"}, headers=auth(key))
    body = assert_problem(r, 422, "VALIDATION_ERROR")
    paths = {e["path"] for e in body["errors"]}
    assert {"problem_text", "data"} <= paths, body["errors"]


def test_internal_error_is_opaque_problem_json(client, tenants, monkeypatch):
    from app.api import routes_meta

    def boom(*a, **k):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(routes_meta, "solver_catalog", boom)
    r = client.get("/v1/solvers", headers=auth(tenants["a"]["api_key"]))
    body = assert_problem(r, 500, "INTERNAL")
    assert "secret internal detail" not in r.text
    assert body["status"] == 500


def test_inbound_request_id_is_echoed_else_uuid4(client, tenants):
    key = tenants["a"]["api_key"]
    r = client.get("/healthz", headers={"X-Request-Id": "trace-abc-123"})
    assert r.headers["x-request-id"] == "trace-abc-123"
    r = client.get("/v1/solvers", headers={**auth(key), "X-Request-Id": "trace-xyz"})
    assert r.headers["x-request-id"] == "trace-xyz"
    r = client.get("/v1/solvers", headers={"X-Request-Id": "trace-err"})  # 401 path
    assert r.headers["x-request-id"] == "trace-err" and r.json()["request_id"] == "trace-err"
    r = client.get("/healthz")
    uuid.UUID(r.headers["x-request-id"], version=4)
    r = client.get("/v1/jobs")  # error without inbound id
    assert uuid.UUID(r.headers["x-request-id"], version=4) and r.json()["request_id"] == r.headers["x-request-id"]
    r = client.post("/v1/jobs", json=fast_path_payload("knapsack"), headers=auth(key))
    assert r.status_code == 202 and uuid.UUID(r.headers["x-request-id"], version=4)


# ---------------------------------------------------------------------------
# input caps
# ---------------------------------------------------------------------------


def test_problem_text_over_20000_chars_is_422(client, tenants):
    key = tenants["a"]["api_key"]
    over = {"problem_text": "r" * 20_001, "data": get_demo_data("knapsack")}
    body = assert_problem(client.post("/v1/jobs", json=over, headers=auth(key)), 422, "VALIDATION_ERROR")
    assert any("problem_text" in e.get("path", "") for e in body.get("errors", [])), body
    assert_problem(client.post("/v1/formulate", json=over, headers=auth(key)), 422, "VALIDATION_ERROR")
    # exactly 20 000 chars is accepted at the schema layer (then routed)
    exact = OBJECTIVE_TEXT["knapsack"] + " " + "r" * (20_000 - len(OBJECTIVE_TEXT["knapsack"]) - 1)
    assert len(exact) == 20_000
    r = client.post("/v1/formulate", json={"problem_text": exact, "data": get_demo_data("knapsack")}, headers=auth(key))
    assert r.status_code == 200, r.text


def test_data_over_the_payload_cap_is_422(client, tenants):
    """The request-body guard survives, at QOPT_MAX_DATA_BYTES (8 MB).  It is a
    memory limit on the upload -- peak RSS runs ~12.5x the raw payload on this
    stack -- and the message has to say so, because it is NOT a statement about
    how big a problem may be."""
    key = tenants["a"]["api_key"]
    per_item = 1200
    n = (MAX_DATA_BYTES // per_item) + 500
    big = {"items": [{"name": "x" * per_item, "weight": 1, "value": 1} for _ in range(n)], "capacity": 5}
    assert len(json.dumps(big, separators=(",", ":")).encode()) > MAX_DATA_BYTES
    r = client.post(
        "/v1/jobs",
        json={"problem_type": "knapsack", "problem_text": OBJECTIVE_TEXT["knapsack"], "data": big},
        headers=auth(key),
    )
    body = assert_problem(r, 422, "VALIDATION_ERROR")
    assert "8 MB" in json.dumps(body), body


def test_data_under_the_payload_cap_that_used_to_be_over_it_is_accepted(client, tenants):
    """~940 KB of maxcut -- the shape and size of the dataset that was
    refused with 'data exceeds the 512 KB cap' (200 nodes, ~19 900 edges).
    It is now an ordinary request."""
    key = tenants["a"]["api_key"]
    n = 200
    nodes = [f"node_{i:04d}" for i in range(n)]
    edges = [{"u": nodes[i], "v": nodes[j], "weight": 1.0 + ((i + j) % 5)}
             for i in range(n) for j in range(i + 1, n)]
    data = {"nodes": nodes, "edges": edges}
    size = len(json.dumps(data, separators=(",", ":")).encode())
    assert 512 * 1024 < size <= MAX_DATA_BYTES, size   # over the OLD cap, under the new one
    r = client.post(
        "/v1/jobs",
        json={"problem_type": "maxcut", "problem_text": OBJECTIVE_TEXT["maxcut"], "data": data},
        headers=auth(key),
    )
    assert r.status_code == 202, r.text


def test_dataset_over_max_vars_is_refused_naming_the_real_limit(client, tenants):
    """A tsp of 101 stops is 101**2 = 10 201 binaries, past QOPT_MAX_VARS.

    The refusal must name max_vars and nothing else -- no per-template number,
    no plan -- and must stay a refusal: no fallback, no smaller solver, no
    downgrade to a warning."""
    key = tenants["a"]["api_key"]
    n = 101
    data = {"cities": [f"c{i}" for i in range(n)],
            "distance_matrix": [[0 if i == j else 1 for j in range(n)] for i in range(n)]}
    r = client.post(
        "/v1/jobs",
        json={"problem_type": "tsp", "problem_text": OBJECTIVE_TEXT["tsp"], "data": data},
        headers=auth(key),
    )
    body = assert_problem(r, 422, "PROBLEM_TOO_LARGE_FOR_TIER")
    assert body["max_vars"] == 10_000 and body["n_binary_vars"] == n * n
    assert body["cap_kind"] == "deployment" and body["setting"] == "QOPT_MAX_VARS"
    assert "10000" in body["detail"] and "10201" in body["detail"]
    assert "plan" not in body["detail"] and "tier" not in body["detail"]


def test_thirteen_stop_tsp_that_the_old_cap_refused_now_runs(client, tenants):
    """The case this test used to assert was a DATASET_INVALID: 13 stops, one
    over the retired max_cities=12.  169 binaries -- 1.7% of the real limit."""
    key = tenants["a"]["api_key"]
    n = 13
    data = {"cities": [f"c{i}" for i in range(n)],
            "distance_matrix": [[0 if i == j else 1 + (i * 7 + j * 3) % 9 for j in range(n)] for i in range(n)]}
    r = client.post(
        "/v1/jobs",
        json={"problem_type": "tsp", "problem_text": OBJECTIVE_TEXT["tsp"], "data": data},
        headers=auth(key),
    )
    assert r.status_code == 202, r.text


def test_structural_dataset_rules_are_untouched_by_the_cap_removal(client, tenants):
    """Removing the SIZE caps must not have loosened a single structural rule:
    these are what keeps a dataset meaningful, and every one is still a 422."""
    key = tenants["a"]["api_key"]
    cases = [
        ("maxcut", {"nodes": ["a"], "edges": []}),                                    # < 2 nodes
        ("maxcut", {"nodes": ["a", "a"], "edges": []}),                               # duplicate names
        ("maxcut", {"nodes": ["a", "b"], "edges": [{"u": "a", "v": "zz"}]}),          # unknown endpoint
        ("tsp", {"cities": ["a", "b"], "distance_matrix": [[0, 1], [1, 0]]}),         # < 3 cities
        ("tsp", {"cities": ["a", "b", "c"], "distance_matrix": [[0, 1], [1, 0]]}),    # not square
        ("tsp", {"cities": ["a", "b", "c"],
                 "distance_matrix": [[0, -1, 2], [1, 0, 3], [2, 3, 0]]}),             # negative
        ("knapsack", {"items": [{"name": "a", "weight": 0, "value": 1}], "capacity": 5}),   # weight 0
        ("knapsack", {"items": [{"name": "a", "weight": 1, "value": 1}], "capacity": 0}),   # capacity 0
        ("portfolio", {"assets": [{"name": "a", "expected_return": 0.1},
                                  {"name": "b", "expected_return": 0.1}],
                       "covariance": [[1, 0], [0, 1]], "budget_k": 2}),               # k == n
        ("portfolio", {"assets": [{"name": "a", "expected_return": 0.1},
                                  {"name": "b", "expected_return": 0.1}],
                       "covariance": [[1, 0]], "budget_k": 1}),                       # not square
        ("scheduling", {"tasks": [{"name": "a", "allowed_slots": [3]}], "n_slots": 3}),      # slot >= n_slots
        ("scheduling", {"tasks": [{"name": "a", "allowed_slots": [0]}], "n_slots": 1,
                        "conflicts": [["a", "zz"]]}),                                 # unknown task
    ]
    for problem_type, data in cases:
        r = client.post(
            "/v1/jobs",
            json={"problem_type": problem_type, "problem_text": OBJECTIVE_TEXT[problem_type], "data": data},
            headers=auth(key),
        )
        assert r.status_code == 422, (problem_type, data, r.status_code, r.text)


# ---------------------------------------------------------------------------
# time_limit_s above the deployment cap: clamped with a warning (not rejected)
# ---------------------------------------------------------------------------


@pytest.mark.service_limits(max_time_limit_s=20)
@pytest.mark.parametrize("who", ["a", "b", "c"])
def test_time_limit_above_the_cap_is_clamped_with_warning(client, tenants, who):
    """The cap is deployment-wide (QOPT_MAX_TIME_LIMIT_S), so every tenant hits
    the same number and the warning names no plan."""
    cap = 20
    key = tenants[who]["api_key"]
    job_id = submit(client, key, fast_path_payload("knapsack", time_limit_s=cap + 1000))
    status = wait_for_job(client, key, job_id, timeout_s=30, poll_s=0.25)
    assert status["status"] == "succeeded", status
    result = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()
    hits = [w for w in result["warnings"] if "time_limit_s" in w and str(cap) in w]
    assert hits, result["warnings"]
    assert "plan" not in hits[0] and "tier" not in hits[0], hits
    assert result["explanation"]["caveat"] == CAVEAT


def test_time_limit_zero_or_negative_is_422(client, tenants):
    key = tenants["a"]["api_key"]
    for v in (0, -5):
        assert_problem(client.post("/v1/jobs", json=fast_path_payload("knapsack", time_limit_s=v), headers=auth(key)), 422, "VALIDATION_ERROR")


# ---------------------------------------------------------------------------
# solver gating on submit path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("who", ["a", "b", "c"])
def test_qaoa_runs_for_every_tenant(client, tenants, who):
    """qaoa used to need a paid plan.  There are no plans: an explicit request
    for it succeeds for any key, on any tenant."""
    key = tenants[who]["api_key"]
    job_id = submit(client, key, fast_path_payload("maxcut", solver="qaoa"))
    status = wait_for_job(client, key, job_id, timeout_s=60, poll_s=0.25)
    assert status["status"] == "succeeded", status
    result = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()
    assert result["solver"]["backend"] == "qaoa", result["solver"]


def test_explicit_exact_solver_yields_optimal_certificate(client, tenants):
    key = tenants["a"]["api_key"]
    job_id = submit(client, key, fast_path_payload("knapsack", solver="exact"))
    assert wait_for_job(client, key, job_id, timeout_s=30)["status"] == "succeeded"
    result = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()
    assert result["solver"]["backend"] == "exact"
    assert result["quality"]["certificate"] == "optimal"
    assert result["explanation"]["caveat"] == CAVEAT


# ---------------------------------------------------------------------------
# health & ops
# ---------------------------------------------------------------------------


def test_healthz_offline(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "mode": "offline", "version": __version__}


def test_readyz_200(client):
    r = client.get("/readyz")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ready" and body["db"] is True and body["llm_available"] is False
    assert {"exact", "annealer"} <= set(body["solvers"])


def test_readyz_503_when_db_unreachable(app, monkeypatch):
    from fastapi.testclient import TestClient
    from app.api import routes_meta

    def broken(*a, **k):
        raise RuntimeError("db gone")

    monkeypatch.setattr(routes_meta.db_module, "schema_version", broken)
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/readyz")
    assert r.status_code == 503, r.text
    assert r.headers["content-type"].startswith(PROBLEM_JSON)
    assert r.json()["status"] == 503 and "db gone" not in r.text


def test_metrics_exposes_qopt_counters(client, tenants):
    key = tenants["a"]["api_key"]
    job_id = submit(client, key, fast_path_payload("knapsack"))
    assert wait_for_job(client, key, job_id, timeout_s=30)["status"] == "succeeded"
    # the job's status flips to succeeded a few statements BEFORE the terminal
    # counter is incremented (pipeline.run_job), so a loaded machine can poll
    # between the two: wait for the counter rather than assume it is already there
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        r = client.get("/metrics")
        if 'qopt_jobs_total{status="succeeded"} 1' in r.text:
            break
        time.sleep(0.02)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    text = r.text
    assert 'qopt_jobs_total{status="succeeded"} 1' in text, text
    assert "qopt_queue_depth 0" in text
    assert 'qopt_http_requests_total{code="202"} 1' in text
    assert "qopt_solver_ms_total{backend=" in text


def test_health_routes_need_no_auth(client):
    for path in ("/healthz", "/readyz", "/metrics", "/openapi.json", "/docs"):
        assert client.get(path).status_code == 200, path


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------


def test_templates_catalog_shape(client, tenants):
    key = tenants["b"]["api_key"]
    r = client.get("/v1/templates", headers=auth(key))
    assert r.status_code == 200, r.text
    rows = r.json()
    assert [row["id"] for row in rows] == list(TEMPLATE_IDS)
    for row in rows:
        assert set(row) == {"id", "title", "description", "industries", "data_schema", "example_text", "example_request", "limits"}
        assert row["title"] and row["description"] and row["example_text"]
        assert isinstance(row["industries"], list) and row["industries"]
        assert "properties" in row["data_schema"]  # JSON Schema
        ex = row["example_request"]
        assert ex["problem_type"] == row["id"] and isinstance(ex["data"], dict) and "options" in ex
        assert isinstance(row["limits"], dict)
        # the catalog example is submittable through the dry run once the now
        # required objective sentence is added (example_request carries only
        # problem_type/data/options)
        dry = client.post(
            "/v1/formulate",
            json={"problem_type": ex["problem_type"], "problem_text": OBJECTIVE_TEXT[row["id"]], "data": ex["data"]},
            headers=auth(key),
        )
        assert dry.status_code == 200, dry.text
        single = client.get(f"/v1/templates/{row['id']}", headers=auth(key))
        assert single.status_code == 200 and single.json() == row
    assert_problem(client.get("/v1/templates/nope", headers=auth(key)), 422, "VALIDATION_ERROR")
    assert_problem(client.get("/v1/templates"), 401, "UNAUTHORIZED")


@pytest.mark.parametrize("who", ["a", "b", "c"])
def test_solvers_catalog_is_the_same_for_every_tenant(client, tenants, who):
    """Every registered backend is available to every key.  The only row that
    is not is the hardware slot, and only because no adapter is installed --
    never because of who is asking.  No row carries a plan field."""
    expected = {"exact": True, "annealer": True, "tabu": True, "pt": True, "sb": True, "sqa": True, "qaoa": True, "hardware": False}
    r = client.get("/v1/solvers", headers=auth(tenants[who]["api_key"]))
    assert r.status_code == 200, r.text
    rows = {row["name"]: row for row in r.json()}
    assert set(rows) == set(expected), rows.keys()
    for row in rows.values():
        assert set(row) == {
            "name", "description", "max_vars", "is_quantum_circuit", "solver_class", "device",
            "available_to_you",
        }
        assert row["solver_class"] in ("classical", "quantum_inspired", "quantum_simulated", "quantum_hardware")
        assert row["device"] in ("cpu", "cuda", None)
    assert {n: row["solver_class"] for n, row in rows.items()} == {
        "exact": "classical", "annealer": "classical", "tabu": "classical", "pt": "classical",
        "sb": "quantum_inspired", "sqa": "quantum_inspired", "qaoa": "quantum_simulated",
        "hardware": "quantum_hardware",
    }
    assert rows["exact"]["device"] == rows["annealer"]["device"] == rows["tabu"]["device"] == "cpu"
    assert rows["pt"]["device"] == rows["sb"]["device"] == rows["sqa"]["device"] == rows["qaoa"]["device"]
    assert rows["hardware"]["device"] is None
    assert {n: row["available_to_you"] for n, row in rows.items()} == expected
    assert rows["qaoa"]["is_quantum_circuit"] is True
    assert rows["exact"]["is_quantum_circuit"] is False
    # the hardware row explains itself by capability, not by plan
    hardware_desc = rows["hardware"]["description"].lower()
    assert "no adapter is installed" in hardware_desc, hardware_desc
    assert "plan" not in hardware_desc and "sales" not in hardware_desc, hardware_desc


# ---------------------------------------------------------------------------
# every result carries the caveat (already asserted per lifecycle; pinned once
# more against the persisted row so a serializer change cannot drop it)
# ---------------------------------------------------------------------------


def test_caveat_is_persisted_in_result_json(client, tenants, settings):
    key = tenants["a"]["api_key"]
    job_id = submit(client, key, fast_path_payload("portfolio"))
    assert wait_for_job(client, key, job_id, timeout_s=30)["status"] == "succeeded"
    row = jobs_repo.get_job(job_id, tenant_id=tenants["a"]["id"], db_path=settings.db_path)
    assert row["result_json"]["explanation"]["caveat"] == CAVEAT
    assert row["result_json"]["explanation"]["text"].endswith(CAVEAT)
