"""Tenancy, rate/quota gates, key rotation, admin gating and metering
(SPEC section 11 row test_auth_metering; sections 8.2-8.4).

Offline, seeded, one tmp DB per test.  Metering rows are inserted through the
single write path ``app.services.metering.record`` so the /v1/usage rollup
can be checked against exact known quantities.
"""

from __future__ import annotations

import csv
import io
import uuid
from datetime import datetime, timezone

import pytest

from app.api.schemas import USAGE_METRIC_KEYS
from app.errors import FormulationInvalidError
from app.security import sha256_hash
from app.services import metering
from app.store import db as db_module
from app.store import jobs as jobs_repo
from app.store import tenants as tenants_repo
from app.templates.registry import get_demo_data
from tests.conftest import ADMIN_KEY, OBJECTIVE_TEXT, auth, wait_for_job

PROBLEM_JSON = "application/problem+json"
USAGE_CSV_HEADER = ["date", *USAGE_METRIC_KEYS]


def today_utc() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def assert_problem(r, http_status: int, error_code: str) -> dict:
    assert r.status_code == http_status, r.text
    assert r.headers.get("content-type", "").startswith(PROBLEM_JSON)
    body = r.json()
    assert body["error_code"] == error_code, body
    assert body["request_id"] == r.headers.get("x-request-id")
    for k in ("type", "title", "status", "detail", "stage", "request_id"):
        assert k in body, body
    return body


def knapsack_payload(**options) -> dict:
    opts = {"seed": 42, "time_limit_s": 10}
    opts.update(options)
    return {
        "problem_type": "knapsack",
        "problem_text": OBJECTIVE_TEXT["knapsack"],
        "data": get_demo_data("knapsack"),
        "options": opts,
    }


def submit(client, api_key: str, payload: dict) -> str:
    r = client.post("/v1/jobs", json=payload, headers=auth(api_key))
    assert r.status_code == 202, r.text
    return r.json()["job_id"]


# ---------------------------------------------------------------------------
# tenant isolation (404, never 403)
# ---------------------------------------------------------------------------


def test_tenant_a_cannot_read_tenant_b_job(paused_client, paused_tenants):
    a, b = paused_tenants["a"]["api_key"], paused_tenants["c"]["api_key"]
    job_b = submit(paused_client, b, knapsack_payload())
    assert paused_client.get(f"/v1/jobs/{job_b}", headers=auth(b)).status_code == 200
    for r in (
        paused_client.get(f"/v1/jobs/{job_b}", headers=auth(a)),
        paused_client.get(f"/v1/jobs/{job_b}/result", headers=auth(a)),
        paused_client.get(f"/v1/jobs/{job_b}/artifacts", headers=auth(a)),
        paused_client.delete(f"/v1/jobs/{job_b}", headers=auth(a)),
    ):
        body = assert_problem(r, 404, "JOB_NOT_FOUND")
        assert body["status"] != 403
    # the foreign DELETE did not touch B's job
    assert paused_client.get(f"/v1/jobs/{job_b}", headers=auth(b)).json()["status"] == "queued"
    # listings are tenant-scoped
    assert paused_client.get("/v1/jobs", headers=auth(a)).json()["jobs"] == []
    assert [j["job_id"] for j in paused_client.get("/v1/jobs", headers=auth(b)).json()["jobs"]] == [job_b]


def test_foreign_job_looks_exactly_like_a_missing_one(paused_client, paused_tenants):
    a, b = paused_tenants["a"]["api_key"], paused_tenants["c"]["api_key"]
    job_b = submit(paused_client, b, knapsack_payload())
    foreign = paused_client.get(f"/v1/jobs/{job_b}", headers=auth(a)).json()
    missing = paused_client.get(f"/v1/jobs/{uuid.uuid4()}", headers=auth(a)).json()
    for body in (foreign, missing):
        body.pop("request_id")
        body.pop("detail")
        body.pop("job_id", None)
    assert foreign == missing


def test_usage_is_tenant_scoped(client, tenants, settings):
    a, b = tenants["a"], tenants["c"]
    metering.record(a["id"], None, metering.LLM_INPUT_TOKENS, 100, db_path=settings.db_path)
    metering.record(b["id"], None, metering.LLM_INPUT_TOKENS, 7, db_path=settings.db_path)
    ua = client.get("/v1/usage", headers=auth(a["api_key"])).json()
    ub = client.get("/v1/usage", headers=auth(b["api_key"])).json()
    assert ua["tenant_id"] == a["id"] and ua["metrics"]["llm_input_tokens"] == 100
    assert ub["tenant_id"] == b["id"] and ub["metrics"]["llm_input_tokens"] == 7


# ---------------------------------------------------------------------------
# rate limit -> 429 RATE_LIMITED + Retry-After
# ---------------------------------------------------------------------------


@pytest.mark.service_limits(rate_per_minute=30)
def test_rate_limit_429_with_retry_after(client, tenants):
    """The bucket is a deployment-wide abuse guard, not a plan: the body names
    the rate and nothing else, and it is scoped per tenant."""
    key = tenants["b"]["api_key"]
    codes = [client.get("/v1/solvers", headers=auth(key)).status_code for _ in range(30)]
    assert codes == [200] * 30, codes
    r = client.get("/v1/solvers", headers=auth(key))
    body = assert_problem(r, 429, "RATE_LIMITED")
    assert r.headers.get("Retry-After") and int(r.headers["Retry-After"]) >= 1
    assert body.get("rate_per_minute") == 30
    assert "tier" not in body and "upgrade_to" not in body, body
    assert "plan" not in body["detail"], body["detail"]
    # buckets are per tenant: another tenant is unaffected
    assert client.get("/v1/solvers", headers=auth(tenants["a"]["api_key"])).status_code == 200
    # health/ops are outside the limiter
    assert client.get("/healthz").status_code == 200


@pytest.mark.service_limits(rate_per_minute=30)
def test_rate_limit_applies_to_submit_too(paused_client, paused_tenants):
    key = paused_tenants["b"]["api_key"]
    for _ in range(30):
        assert paused_client.get("/v1/templates", headers=auth(key)).status_code == 200
    r = paused_client.post("/v1/jobs", json=knapsack_payload(), headers=auth(key))
    assert_problem(r, 429, "RATE_LIMITED")
    assert paused_client.get("/v1/jobs", headers=auth(paused_tenants["a"]["api_key"])).status_code == 200


# ---------------------------------------------------------------------------
# jobs/day quota -> 429 QUOTA_EXCEEDED
# ---------------------------------------------------------------------------


@pytest.mark.service_limits(jobs_per_day=25)
def test_daily_quota_429_quota_exceeded(paused_client, paused_tenants, settings):
    """A quota only exists when the operator sets one, and then it applies to
    everybody equally.  The body offers no upgrade, because there is none."""
    who = paused_tenants["b"]
    # 25 jobs today at the repository layer (no HTTP, so the rate bucket is untouched)
    for _ in range(25):
        jobs_repo.insert_job(who["id"], "knapsack", request=knapsack_payload(), db_path=settings.db_path)
    r = paused_client.post("/v1/jobs", json=knapsack_payload(), headers=auth(who["api_key"]))
    body = assert_problem(r, 429, "QUOTA_EXCEEDED")
    assert "Retry-After" not in r.headers  # quota is not a rate limit
    assert body.get("jobs_per_day") == 25 and body.get("used_today") == 25
    assert "tier" not in body and "upgrade_to" not in body, body
    # GETs still work under quota exhaustion; only submission is blocked
    assert paused_client.get("/v1/jobs?limit=5", headers=auth(who["api_key"])).status_code == 200
    # the counter is per tenant: another tenant is not affected
    assert paused_client.post("/v1/jobs", json=knapsack_payload(), headers=auth(paused_tenants["a"]["api_key"])).status_code == 202


@pytest.mark.service_limits(jobs_per_day=25)
def test_quota_counts_the_24th_and_25th_job(paused_client, paused_tenants, settings):
    who = paused_tenants["b"]
    for _ in range(24):
        jobs_repo.insert_job(who["id"], "knapsack", request=knapsack_payload(), db_path=settings.db_path)
    assert paused_client.post("/v1/jobs", json=knapsack_payload(), headers=auth(who["api_key"])).status_code == 202
    assert_problem(paused_client.post("/v1/jobs", json=knapsack_payload(), headers=auth(who["api_key"])), 429, "QUOTA_EXCEEDED")


@pytest.mark.parametrize("who", ["a", "b", "c"])
def test_quota_is_unlimited_by_default_for_every_tenant(paused_client, paused_tenants, settings, who):
    """The shipped default is no quota at all (``jobs_per_day is None``), so the
    counter is never consulted and no tenant can be throttled into an upsell."""
    assert settings.jobs_per_day is None
    tenant = paused_tenants[who]
    for _ in range(30):
        jobs_repo.insert_job(tenant["id"], "knapsack", request=knapsack_payload(), db_path=settings.db_path)
    assert paused_client.post("/v1/jobs", json=knapsack_payload(), headers=auth(tenant["api_key"])).status_code == 202


# ---------------------------------------------------------------------------
# key rotation
# ---------------------------------------------------------------------------


def test_rotate_key_revokes_old_immediately_and_shows_new_once(client, tenants, admin_headers, settings):
    tenant = tenants["a"]
    old = tenant["api_key"]
    r = client.post(f"/v1/admin/tenants/{tenant['id']}/rotate-key", headers=admin_headers)
    assert r.status_code == 200, r.text
    assert set(r.json()) == {"tenant_id", "api_key"}
    new = r.json()["api_key"]
    assert new.startswith("qopt_sk_") and new != old and len(new) > 30
    assert_problem(client.get("/v1/jobs", headers=auth(old)), 401, "UNAUTHORIZED")
    assert client.get("/v1/jobs", headers=auth(new)).status_code == 200
    # shown once: no admin surface returns key material, and the DB holds only hashes
    listing = client.get("/v1/admin/tenants", headers=admin_headers).json()
    assert new not in r.text.replace(new, "") and all("api_key" not in row for row in listing)
    conn = db_module.connect(settings.db_path)
    try:
        rows = conn.execute("SELECT key_hash, revoked_at FROM api_keys WHERE tenant_id = ?", (tenant["id"],)).fetchall()
    finally:
        conn.close()
    hashes = {row["key_hash"] for row in rows}
    assert sha256_hash(new) in hashes and sha256_hash(old) in hashes
    assert new not in hashes and old not in hashes
    revoked = {row["key_hash"]: row["revoked_at"] for row in rows}
    assert revoked[sha256_hash(old)] is not None and revoked[sha256_hash(new)] is None
    # rotating twice revokes the intermediate key too
    newer = client.post(f"/v1/admin/tenants/{tenant['id']}/rotate-key", headers=admin_headers).json()["api_key"]
    assert_problem(client.get("/v1/jobs", headers=auth(new)), 401, "UNAUTHORIZED")
    assert client.get("/v1/jobs", headers=auth(newer)).status_code == 200


def test_rotate_or_patch_unknown_tenant_is_422(client, admin_headers):
    assert_problem(client.post(f"/v1/admin/tenants/{uuid.uuid4().hex}/rotate-key", headers=admin_headers), 422, "VALIDATION_ERROR")
    assert_problem(client.patch(f"/v1/admin/tenants/{uuid.uuid4().hex}", json={"disabled": True}, headers=admin_headers), 422, "VALIDATION_ERROR")


# ---------------------------------------------------------------------------
# admin gating
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("post", "/v1/admin/tenants", {"name": "x"}),
        ("get", "/v1/admin/tenants", None),
        ("patch", "/v1/admin/tenants/abc", {"disabled": True}),
        ("post", "/v1/admin/tenants/abc/rotate-key", None),
        ("get", "/v1/admin/usage", None),
    ],
)
def test_admin_routes_refuse_without_admin_key(client, tenants, method, path, body):
    kwargs = {"json": body} if body is not None else {}
    # no header at all
    assert_problem(getattr(client, method)(path, **kwargs), 401, "UNAUTHORIZED")
    # wrong admin key
    assert_problem(getattr(client, method)(path, headers={"X-Admin-Key": "nope"}, **kwargs), 401, "UNAUTHORIZED")
    # a tenant API key is not an admin key
    assert_problem(getattr(client, method)(path, headers={**auth(tenants["c"]["api_key"])}, **kwargs), 401, "UNAUTHORIZED")
    assert_problem(getattr(client, method)(path, headers={"X-Admin-Key": tenants["c"]["api_key"]}, **kwargs), 401, "UNAUTHORIZED")


def test_admin_key_prefix_or_case_variant_is_rejected(client):
    for bad in (ADMIN_KEY + "x", ADMIN_KEY[:-1], ADMIN_KEY.upper(), ""):
        assert_problem(client.get("/v1/admin/tenants", headers={"X-Admin-Key": bad}), 401, "UNAUTHORIZED")
    assert client.get("/v1/admin/tenants", headers={"X-Admin-Key": ADMIN_KEY}).status_code == 200


def test_admin_disabled_when_no_admin_key_configured(settings, tmp_path):
    from fastapi.testclient import TestClient
    from app.config import Settings
    from app.main import create_app

    s = Settings(_env_file=None, anthropic_api_key=None, db_path=str(tmp_path / "noadmin.db"),
                 admin_key=None, worker_concurrency=1, default_time_limit_s=10, log_level="WARNING")
    with TestClient(create_app(s), raise_server_exceptions=False) as c:
        assert_problem(c.get("/v1/admin/tenants", headers={"X-Admin-Key": ADMIN_KEY}), 401, "UNAUTHORIZED")
        assert_problem(c.get("/v1/admin/tenants", headers={"X-Admin-Key": ""}), 401, "UNAUTHORIZED")


def test_admin_create_list_patch_tenant(client, admin_headers):
    """Onboarding has one input, the name: there is no plan to pick and no plan
    field to store, so a tenant is created with everything switched on."""
    r = client.post("/v1/admin/tenants", json={"name": "acme"}, headers=admin_headers)
    assert r.status_code == 201, r.text
    created = r.json()
    assert set(created) == {"tenant_id", "api_key", "name"}
    assert created["api_key"].startswith("qopt_sk_")
    key = created["api_key"]
    assert client.get("/v1/jobs", headers=auth(key)).status_code == 200
    rows = client.get("/v1/admin/tenants", headers=admin_headers).json()
    mine = [row for row in rows if row["id"] == created["tenant_id"]]
    assert len(mine) == 1 and set(mine[0]) == {"id", "name", "disabled", "created_at"}
    assert "demo" in {row["name"] for row in rows}  # seeded on the empty DB
    # disabled is the only per-tenant switch, and it bites immediately
    r = client.patch(f"/v1/admin/tenants/{created['tenant_id']}", json={"disabled": True}, headers=admin_headers)
    assert r.status_code == 200 and r.json()["disabled"] is True
    assert_problem(client.get("/v1/jobs", headers=auth(key)), 403, "FORBIDDEN_TIER")
    r = client.patch(f"/v1/admin/tenants/{created['tenant_id']}", json={"disabled": False}, headers=admin_headers)
    assert r.status_code == 200 and client.get("/v1/jobs", headers=auth(key)).status_code == 200
    # a plan cannot be smuggled back in through either admin payload
    assert_problem(client.post("/v1/admin/tenants", json={"name": "x", "tier": "pro"}, headers=admin_headers), 422, "VALIDATION_ERROR")
    assert_problem(client.patch(f"/v1/admin/tenants/{created['tenant_id']}", json={"tier": "pro"}, headers=admin_headers), 422, "VALIDATION_ERROR")
    assert_problem(client.patch(f"/v1/admin/tenants/{created['tenant_id']}", json={}, headers=admin_headers), 422, "VALIDATION_ERROR")


# ---------------------------------------------------------------------------
# /v1/usage rollup math + CSV
# ---------------------------------------------------------------------------


def test_usage_rollup_matches_inserted_events_exactly(paused_client, paused_tenants, settings):
    """The rollup is pure arithmetic over usage_events, so the job rows here
    must never actually RUN: ``paused_client``'s worker never claims.

    (Regression: this test first used the live-worker ``client``.  The worker
    claimed these two repo-inserted jobs, ran them for real, and each added a
    legitimate ``num_variables = 15`` row for the knapsack demo model -- so the
    assertion saw 41 alone but 56 or 71 under suite load, purely on timing.
    That was a fixture defect, never a double count: see
    ``test_completed_job_usage_matches_per_job_usage_block``, which pins one
    row per metric per executed job.)"""
    client = paused_client
    tenant = paused_tenants["a"]
    tid = tenant["id"]
    j1 = jobs_repo.insert_job(tid, "knapsack", request=knapsack_payload(), db_path=settings.db_path)["id"]
    j2 = jobs_repo.insert_job(tid, "tsp", request=knapsack_payload(), db_path=settings.db_path)["id"]
    # direct rows through the single write path
    events = [
        (j1, metering.LLM_INPUT_TOKENS, 120), (j1, metering.LLM_OUTPUT_TOKENS, 35),
        (j1, metering.SOLVER_WALL_MS, 640), (j1, metering.NUM_VARIABLES, 16), (j1, metering.JOB_SUCCEEDED, 1),
        (j2, metering.LLM_INPUT_TOKENS, 80), (j2, metering.SOLVER_WALL_MS, 10), (j2, metering.NUM_VARIABLES, 25),
        (j2, metering.JOB_FAILED, 1), (j2, metering.BASELINE_WALL_MS, 5), (j2, metering.NUM_READS, 500),
        (None, metering.LLM_INPUT_TOKENS, 1),  # a dry-run formulate row (job_id NULL)
    ]
    for job_id, metric, qty in events:
        assert metering.record(tid, job_id, metric, qty, db_path=settings.db_path) is True
    # nothing but this test's 12 rows exists for this tenant, and both jobs are
    # still queued -- so the rollup below can only be reading what we wrote
    conn = db_module.connect(settings.db_path)
    try:
        written = conn.execute(
            "SELECT job_id, metric, qty FROM usage_events WHERE tenant_id = ?", (tid,)
        ).fetchall()
    finally:
        conn.close()
    assert len(written) == len(events), [tuple(r) for r in written]
    key = lambda t: (t[0] or "", t[1], t[2])  # noqa: E731 - job_id is NULL for dry runs
    assert sorted(((r["job_id"], r["metric"], r["qty"]) for r in written), key=key) == sorted(
        ((jid, metric, float(qty)) for jid, metric, qty in events), key=key
    )
    assert {jobs_repo.get_job(j, db_path=settings.db_path)["status"] for j in (j1, j2)} == {"queued"}

    r = client.get("/v1/usage", headers=auth(tenant["api_key"]))
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"tenant_id", "period", "metrics", "daily"}
    assert body["tenant_id"] == tid
    assert set(body["metrics"]) == set(USAGE_METRIC_KEYS)
    assert body["metrics"] == {
        "jobs_submitted": 2, "jobs_succeeded": 1, "jobs_failed": 1,
        "llm_input_tokens": 201, "llm_output_tokens": 35, "solver_wall_ms": 650, "variables_total": 41,
    }
    assert body["period"]["to"] == today_utc() and body["period"]["from"] <= body["period"]["to"]
    assert len(body["daily"]) == 1 and body["daily"][0]["date"] == today_utc()
    assert {k: body["daily"][0][k] for k in USAGE_METRIC_KEYS} == body["metrics"]
    # period filtering: a window that excludes today is empty
    r = client.get("/v1/usage?from=2000-01-01&to=2000-01-31", headers=auth(tenant["api_key"]))
    assert r.status_code == 200 and r.json()["daily"] == []
    assert r.json()["metrics"] == {k: 0 for k in USAGE_METRIC_KEYS}
    assert r.json()["period"] == {"from": "2000-01-01", "to": "2000-01-31"}
    assert_problem(client.get("/v1/usage?from=2020-02-02&to=2020-01-01", headers=auth(tenant["api_key"])), 422, "VALIDATION_ERROR")


def test_usage_csv_columns_match_json(client, tenants, settings):
    tenant = tenants["a"]
    metering.record(tenant["id"], None, metering.LLM_INPUT_TOKENS, 42, db_path=settings.db_path)
    metering.record(tenant["id"], None, metering.SOLVER_WALL_MS, 9, db_path=settings.db_path)
    r = client.get("/v1/usage?format=csv", headers=auth(tenant["api_key"]))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv"), r.headers
    rows = list(csv.reader(io.StringIO(r.text)))
    assert rows[0] == USAGE_CSV_HEADER
    assert len(rows) == 2
    day = dict(zip(rows[0], rows[1]))
    assert day["date"] == today_utc()
    assert day["llm_input_tokens"] == "42" and day["solver_wall_ms"] == "9" and day["jobs_submitted"] == "0"
    json_day = client.get("/v1/usage", headers=auth(tenant["api_key"])).json()["daily"][0]
    assert {k: int(day[k]) for k in USAGE_METRIC_KEYS} == {k: json_day[k] for k in USAGE_METRIC_KEYS}


def test_completed_job_usage_matches_per_job_usage_block(client, tenants, settings):
    key = tenants["a"]["api_key"]
    job_id = submit(client, key, knapsack_payload())
    assert wait_for_job(client, key, job_id, timeout_s=30)["status"] == "succeeded"
    result = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()
    usage = client.get("/v1/usage", headers=auth(key)).json()["metrics"]
    assert usage["jobs_submitted"] == 1 and usage["jobs_succeeded"] == 1 and usage["jobs_failed"] == 0
    assert usage["solver_wall_ms"] == result["usage"]["solver_wall_ms"]
    assert usage["variables_total"] == result["solver"]["n_binary_vars"]
    assert usage["llm_input_tokens"] == 0 and usage["llm_output_tokens"] == 0
    # job_id-scoped: exactly ONE row per metric for this job (no double count),
    # and the billed variable count equals the compiled model size exactly
    conn = db_module.connect(settings.db_path)
    try:
        rows = conn.execute(
            "SELECT metric, COUNT(*) AS n, SUM(qty) AS q FROM usage_events"
            " WHERE job_id = ? GROUP BY metric", (job_id,)
        ).fetchall()
    finally:
        conn.close()
    per_metric = {row["metric"]: (row["n"], row["q"]) for row in rows}
    assert {"solver_wall_ms", "num_variables", "job_succeeded"} <= set(per_metric)
    assert set(per_metric) <= set(metering.METRICS)
    duplicated = {m: n for m, (n, _) in per_metric.items() if n != 1}
    assert not duplicated, f"metric written more than once for one job: {duplicated}"
    assert per_metric["num_variables"][1] == result["solver"]["n_binary_vars"]
    assert per_metric["job_succeeded"][1] == 1


# ---------------------------------------------------------------------------
# failed jobs still bill
# ---------------------------------------------------------------------------


def test_failed_job_bills_solver_metrics(client, tenants, settings, monkeypatch):
    """Fail at 'explaining' so solving already ran: solver_wall_ms and
    num_variables must be in the rollup with jobs_failed = 1."""
    from app.services import pipeline

    def explode(*a, **k):
        raise RuntimeError("explainer down")

    monkeypatch.setattr(pipeline, "explain", explode)
    key = tenants["a"]["api_key"]
    job_id = submit(client, key, knapsack_payload())
    status = wait_for_job(client, key, job_id, timeout_s=30)
    assert status["status"] == "failed" and status["error"]["error_code"] == "INTERNAL", status
    assert status["error"]["stage"] == "explaining"
    assert "explainer down" not in status["error"]["detail"]
    usage = client.get("/v1/usage", headers=auth(key)).json()["metrics"]
    assert usage["jobs_failed"] == 1 and usage["jobs_succeeded"] == 0 and usage["jobs_submitted"] == 1
    assert usage["solver_wall_ms"] >= 0 and usage["variables_total"] > 0
    conn = db_module.connect(settings.db_path)
    try:
        rows = {row["metric"]: row["qty"] for row in conn.execute("SELECT metric, SUM(qty) AS qty FROM usage_events WHERE job_id = ? GROUP BY metric", (job_id,))}
    finally:
        conn.close()
    assert rows["job_failed"] == 1 and "solver_wall_ms" in rows and rows["num_variables"] > 0


def test_failed_formulation_bills_llm_tokens(client, tenants, settings, monkeypatch):
    """Tokens consumed before a formulation failure are billed (SPEC 8.4)."""
    from app.services import pipeline

    def failing_formulate(text, *a, **k):
        exc = FormulationInvalidError("model rejected twice", stage="formulating", errors=[{"code": "X", "path": "$", "message": "bad"}])
        exc.usage = {"llm_input_tokens": 1234, "llm_output_tokens": 56}
        raise exc

    monkeypatch.setattr(pipeline, "formulate_offline", failing_formulate)
    key = tenants["a"]["api_key"]
    # problem_type defaults to "auto", so the offline route (the patched call)
    # is the one that runs; the dataset is required and rides along unused
    job_id = submit(
        client,
        key,
        {"problem_text": OBJECTIVE_TEXT["knapsack"], "data": get_demo_data("knapsack")},
    )
    status = wait_for_job(client, key, job_id, timeout_s=30)
    assert status["status"] == "failed" and status["error"]["error_code"] == "FORMULATION_INVALID", status
    usage = client.get("/v1/usage", headers=auth(key)).json()["metrics"]
    assert usage["llm_input_tokens"] == 1234 and usage["llm_output_tokens"] == 56
    assert usage["jobs_failed"] == 1 and usage["jobs_succeeded"] == 0


def test_dry_run_failure_bills_llm_tokens(client, tenants, monkeypatch):
    from app.api import routes_formulate

    def failing_formulate(text, *a, **k):
        exc = FormulationInvalidError("nope", stage="formulating")
        exc.usage = {"llm_input_tokens": 77, "llm_output_tokens": 0}
        raise exc

    monkeypatch.setattr(routes_formulate, "formulate_offline", failing_formulate)
    key = tenants["a"]["api_key"]
    dry = client.post(
        "/v1/formulate",
        json={"problem_text": OBJECTIVE_TEXT["knapsack"], "data": get_demo_data("knapsack")},
        headers=auth(key),
    )
    assert_problem(dry, 422, "FORMULATION_INVALID")
    usage = client.get("/v1/usage", headers=auth(key)).json()["metrics"]
    assert usage["llm_input_tokens"] == 77 and usage["jobs_submitted"] == 0


# ---------------------------------------------------------------------------
# admin export spans tenants
# ---------------------------------------------------------------------------


def test_admin_usage_export_spans_tenants(client, tenants, admin_headers, settings):
    a, b = tenants["b"], tenants["c"]
    metering.record(a["id"], None, metering.LLM_INPUT_TOKENS, 10, db_path=settings.db_path)
    metering.record(a["id"], None, metering.LLM_INPUT_TOKENS, 5, db_path=settings.db_path)
    metering.record(b["id"], None, metering.SOLVER_WALL_MS, 250, db_path=settings.db_path)
    r = client.get("/v1/admin/usage", headers=admin_headers)
    assert r.status_code == 200, r.text
    rows = r.json()
    for row in rows:
        assert set(row) == {"tenant_id", "date", "metric", "qty"}
    by = {(row["tenant_id"], row["metric"]): row["qty"] for row in rows}
    assert by[(a["id"], "llm_input_tokens")] == 15.0
    assert by[(b["id"], "solver_wall_ms")] == 250.0
    assert {row["tenant_id"] for row in rows} == {a["id"], b["id"]}
    assert all(row["date"] == today_utc() for row in rows)
    # CSV
    r = client.get("/v1/admin/usage?format=csv", headers=admin_headers)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    parsed = list(csv.reader(io.StringIO(r.text)))
    assert parsed[0] == ["tenant_id", "date", "metric", "qty"]
    assert len(parsed) == 1 + len(rows)
    assert {(p[0], p[2], float(p[3])) for p in parsed[1:]} == {(row["tenant_id"], row["metric"], row["qty"]) for row in rows}
    # date window
    assert client.get("/v1/admin/usage?from=2000-01-01&to=2000-01-02", headers=admin_headers).json() == []
    assert_problem(client.get("/v1/admin/usage?from=bad", headers=admin_headers), 422, "VALIDATION_ERROR")


# ---------------------------------------------------------------------------
# repository-layer auth invariants
# ---------------------------------------------------------------------------


def test_key_lookup_only_by_hash_and_only_active(settings):
    db_module.migrate(settings.db_path)
    created = tenants_repo.create_tenant("t", db_path=settings.db_path)
    assert tenants_repo.lookup_by_key_hash(sha256_hash(created["api_key"]), db_path=settings.db_path)["id"] == created["id"]
    assert tenants_repo.lookup_by_key_hash(created["api_key"], db_path=settings.db_path) is None  # plaintext never matches
    new = tenants_repo.rotate_key(created["id"], db_path=settings.db_path)
    assert tenants_repo.lookup_by_key_hash(sha256_hash(created["api_key"]), db_path=settings.db_path) is None
    assert tenants_repo.lookup_by_key_hash(sha256_hash(new), db_path=settings.db_path)["id"] == created["id"]
    assert tenants_repo.rotate_key("no-such-tenant", db_path=settings.db_path) is None
