"""There are no plans, tiers or per-tenant feature gates (SPEC section 8.3).

This file replaces ``test_tier_freeze.py``, which pinned a tier table that has
been deleted.  Where that file proved "the freeze makes everyone enterprise",
this one proves the stronger and simpler property: there is nothing left to
freeze.  Every API key gets every solver, every template, the LLM path, the
artifacts endpoint and the dashboard; the only limits that exist are
deployment-wide operational guards, and the only per-tenant switch is
``disabled``.

What is pinned here:

* (a) the tier vocabulary is gone from the code -- no ``TIERS`` table, no
  ``Settings.tier``, no ``tier_of``, no ``tier`` column, no ``tier_required``
  on a backend or a catalog row;
* (b) three different tenants get byte-identical capability over HTTP: the same
  solver catalog, the same templates, artifacts on all of them, and a job on
  every backend including the ones that used to be paid;
* (c) the operational guards are real and deployment-wide -- tightening
  ``QOPT_MAX_VARS`` / ``QOPT_MAX_TIME_LIMIT_S`` bites every tenant at exactly
  the same number, and the message names the setting, never an upgrade;
* (d) auth is untouched: an unknown key is still 401 and a disabled tenant is
  still 403.  Removing plans removed gates on FEATURES, not on identity.
"""

from __future__ import annotations

import uuid

import pytest

from app.config import Settings, get_settings
from app.solvers import SOLVERS, choose_solver, solver_catalog
from app.store import db as db_module
from app.store import tenants as tenants_repo
from app.templates.registry import TEMPLATE_IDS, get_demo_data
from tests.conftest import OBJECTIVE_TEXT, auth, wait_for_job

ALL_TENANTS = ("a", "b", "c")

#: Everything a caller could once have been denied for commercial reasons.
ONCE_PAID_SOLVERS = ("sb", "qaoa")


def payload(template: str, **options):
    body = {
        "problem_type": template,
        "problem_text": OBJECTIVE_TEXT[template],
        "data": get_demo_data(template),
    }
    if options:
        body["options"] = options
    return body


# ---------------------------------------------------------------------------
# (a) the vocabulary is gone from the code
# ---------------------------------------------------------------------------


def test_the_tier_table_and_its_accessors_no_longer_exist():
    import app.config as config_mod

    assert not hasattr(config_mod, "TIERS")
    assert not hasattr(config_mod, "TierLimits")
    s = get_settings()
    for gone in ("tier", "tiers_frozen", "tier_enforcement", "frozen_tier"):
        assert not hasattr(s, gone), gone


def test_the_request_path_has_no_tier_hook():
    import app.api.deps as deps_mod
    import app.services.pipeline as pipeline_mod

    assert not hasattr(deps_mod, "tier_of")
    assert "tier_of" not in deps_mod.__all__
    assert not hasattr(pipeline_mod, "_resolve_tier")


def test_the_service_limits_are_deployment_wide_and_wide_open_by_default():
    s = get_settings()
    assert s.max_vars == 10_000
    assert s.max_time_limit_s == 300.0
    assert s.rate_per_minute == 600
    assert s.jobs_per_day is None  # no quota at all unless an operator sets one


def test_no_backend_or_catalog_row_declares_a_plan():
    for name, backend in SOLVERS.items():
        assert not hasattr(backend, "tier_required"), name
    for row in solver_catalog():
        assert "tier_required" not in row, row
        assert row["available_to_you"] is (row["name"] != "hardware"), row


def test_the_tenants_table_has_no_tier_column(tmp_path):
    db_path = str(tmp_path / "schema.db")
    version = db_module.migrate(db_path)
    assert version >= 2, "migration 2 drops tenants.tier"
    conn = db_module.connect(db_path)
    try:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(tenants)")}
    finally:
        conn.close()
    assert cols == {"id", "name", "disabled", "created_at"}, cols


def test_migrating_a_database_that_still_has_the_column_drops_it_and_keeps_the_rows(tmp_path):
    """An existing deployment upgrades in place: the plan column goes, every
    tenant and key survives, and re-running the migration is a no-op."""
    db_path = str(tmp_path / "legacy.db")
    conn = db_module.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE tenants (id TEXT PRIMARY KEY, name TEXT NOT NULL,"
            " tier TEXT NOT NULL DEFAULT 'free', disabled INTEGER NOT NULL DEFAULT 0,"
            " created_at TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        conn.execute("INSERT INTO schema_migrations VALUES (1, '2020-01-01T00:00:00.000Z')")
        for i, plan in enumerate(("free", "pro", "enterprise")):
            conn.execute(
                "INSERT INTO tenants VALUES (?, ?, ?, 0, '2020-01-01T00:00:00.000Z')",
                (f"t{i}", f"legacy-{plan}", plan),
            )
    finally:
        conn.close()

    assert db_module.migrate(db_path) >= 2
    assert db_module.migrate(db_path) == db_module.schema_version(db_path)  # idempotent

    rows = tenants_repo.list_tenants(db_path=db_path)
    assert len(rows) == 3, rows
    assert {r["name"] for r in rows} == {"legacy-free", "legacy-pro", "legacy-enterprise"}
    assert all("tier" not in r for r in rows), rows
    # and the formerly-free tenant is now indistinguishable from the others
    assert len({tuple(sorted(set(r) - {"id", "name", "created_at"})) for r in rows}) == 1


# ---------------------------------------------------------------------------
# (b) three tenants, identical capability
# ---------------------------------------------------------------------------


def test_every_tenant_sees_the_same_solver_catalog(client, tenants):
    seen = [client.get("/v1/solvers", headers=auth(tenants[w]["api_key"])).json() for w in ALL_TENANTS]
    assert seen[0] == seen[1] == seen[2], seen
    by_name = {row["name"]: row for row in seen[0]}
    for name in SOLVERS:
        assert by_name[name]["available_to_you"] is True, name
    assert by_name["hardware"]["available_to_you"] is False  # no adapter installed here


def test_every_tenant_sees_the_same_template_catalog(client, tenants):
    seen = [client.get("/v1/templates", headers=auth(tenants[w]["api_key"])).json() for w in ALL_TENANTS]
    assert seen[0] == seen[1] == seen[2]
    assert {row["id"] for row in seen[0]} == set(TEMPLATE_IDS)


@pytest.mark.parametrize("who", ALL_TENANTS)
@pytest.mark.parametrize("solver", ONCE_PAID_SOLVERS)
def test_the_formerly_paid_solvers_run_for_every_tenant(client, tenants, who, solver):
    """sb and qaoa were 'pro plan and up'.  Any key may name either one now."""
    key = tenants[who]["api_key"]
    r = client.post("/v1/jobs", json=payload("maxcut", solver=solver, seed=5), headers=auth(key))
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    status = wait_for_job(client, key, job_id, timeout_s=90, poll_s=0.25)
    assert status["status"] == "succeeded", status
    result = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()
    assert result["solver"]["backend"] == solver
    assert result["solver"]["mode"] == "simulated"


@pytest.mark.parametrize("who", ALL_TENANTS)
def test_artifacts_are_open_to_every_tenant(client, tenants, who):
    key = tenants[who]["api_key"]
    r = client.post("/v1/jobs", json=payload("knapsack", seed=1), headers=auth(key))
    job_id = r.json()["job_id"]
    assert wait_for_job(client, key, job_id, timeout_s=60, poll_s=0.25)["status"] == "succeeded"
    art = client.get(f"/v1/jobs/{job_id}/artifacts", headers=auth(key))
    assert art.status_code == 200, art.text
    assert {"ir", "qubo", "penalty_report", "variable_map", "samples_top"} <= set(art.json())


@pytest.mark.parametrize("who", ALL_TENANTS)
def test_the_formulate_dry_run_is_open_to_every_tenant(client, tenants, who):
    key = tenants[who]["api_key"]
    r = client.post("/v1/formulate", json=payload("portfolio"), headers=auth(key))
    assert r.status_code == 200, r.text
    assert r.json()["compile_preview"]["n_binary_vars"] > 0


def test_onboarding_offers_no_plan_to_choose(client, admin_headers):
    r = client.post("/v1/admin/tenants", json={"name": "no-plan-co"}, headers=admin_headers)
    assert r.status_code == 201, r.text
    assert set(r.json()) == {"tenant_id", "api_key", "name"}
    # the closed schemas refuse a plan on both admin payloads
    assert client.post("/v1/admin/tenants", json={"name": "x", "tier": "pro"}, headers=admin_headers).status_code == 422
    tid = r.json()["tenant_id"]
    assert client.patch(f"/v1/admin/tenants/{tid}", json={"tier": "pro"}, headers=admin_headers).status_code == 422


# ---------------------------------------------------------------------------
# (c) the guards that remain are operational and deployment-wide
# ---------------------------------------------------------------------------


@pytest.mark.service_limits(max_vars=12)
@pytest.mark.parametrize("who", ALL_TENANTS)
def test_the_size_guard_bites_every_tenant_at_the_same_number(client, tenants, who):
    key = tenants[who]["api_key"]
    r = client.post("/v1/formulate", json=payload("tsp"), headers=auth(key))
    assert r.status_code == 422, r.text
    body = r.json()
    assert body["error_code"] == "PROBLEM_TOO_LARGE_FOR_TIER"  # legacy wire code
    assert body["max_vars"] == 12 and body["cap_kind"] == "deployment"
    assert "QOPT_MAX_VARS" in body["detail"]
    for banned in ("plan", "upgrade", "tier"):
        assert banned not in body["detail"].lower(), body["detail"]


@pytest.mark.service_limits(max_time_limit_s=15)
@pytest.mark.parametrize("who", ALL_TENANTS)
def test_the_time_guard_clamps_every_tenant_at_the_same_number(client, tenants, who):
    key = tenants[who]["api_key"]
    r = client.post("/v1/jobs", json=payload("knapsack", seed=1, time_limit_s=999), headers=auth(key))
    job_id = r.json()["job_id"]
    assert wait_for_job(client, key, job_id, timeout_s=60, poll_s=0.25)["status"] == "succeeded"
    warnings = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()["warnings"]
    clamp = [w for w in warnings if "time_limit_s" in w]
    assert clamp and "15" in clamp[0], warnings
    assert "plan" not in clamp[0] and "tier" not in clamp[0], clamp


def test_a_guard_is_one_number_not_a_lookup():
    """``choose_solver`` takes the guard as a plain int and has no argument
    that could carry who is asking, so no future edit can make the limit
    depend on the caller without changing the signature."""
    import inspect

    params = inspect.signature(choose_solver).parameters
    assert "tier" not in params and "tenant" not in params, sorted(params)
    assert params["max_vars"].kind is inspect.Parameter.KEYWORD_ONLY


# ---------------------------------------------------------------------------
# (d) auth is untouched
# ---------------------------------------------------------------------------


def test_an_unknown_key_is_still_401(client):
    r = client.get("/v1/solvers", headers=auth(f"qopt_sk_{uuid.uuid4().hex}"))
    assert r.status_code == 401 and r.json()["error_code"] == "UNAUTHORIZED"


def test_a_disabled_tenant_is_still_403_on_every_route(client, tenants, admin_headers, settings):
    """Removing plans removed gates on features, not on identity: ``disabled``
    is the one per-tenant switch left and it still shuts everything."""
    tenant = tenants["a"]
    key = tenant["api_key"]
    assert client.get("/v1/solvers", headers=auth(key)).status_code == 200
    tenants_repo.patch_tenant(tenant["id"], disabled=True, db_path=settings.db_path)
    for path in ("/v1/solvers", "/v1/templates", "/v1/jobs", "/v1/usage"):
        r = client.get(path, headers=auth(key))
        assert r.status_code == 403, (path, r.status_code)
        assert r.json()["error_code"] == "FORBIDDEN_TIER"  # legacy wire code
    r = client.post("/v1/jobs", json=payload("knapsack"), headers=auth(key))
    assert r.status_code == 403
    # ... and re-enabling restores everything at once
    tenants_repo.patch_tenant(tenant["id"], disabled=False, db_path=settings.db_path)
    assert client.get("/v1/solvers", headers=auth(key)).status_code == 200


def test_the_403_body_does_not_offer_an_upgrade(client, tenants, settings):
    tenant = tenants["b"]
    tenants_repo.patch_tenant(tenant["id"], disabled=True, db_path=settings.db_path)
    body = client.get("/v1/solvers", headers=auth(tenant["api_key"])).json()
    assert body["error_code"] == "FORBIDDEN_TIER"
    assert "upgrade_to" not in body and "tier" not in body, body
    for banned in ("upgrade", "plan", "sales"):
        assert banned not in body["detail"].lower(), body["detail"]


def test_the_settings_object_cannot_be_handed_a_plan():
    """A stray QOPT_TIER_ENFORCEMENT in someone's .env must not resurrect
    anything: Settings ignores extras, and there is no field to bind it to."""
    s = Settings(_env_file=None, tier_enforcement="enforced", frozen_tier="free")  # type: ignore[call-arg]
    assert not hasattr(s, "tier_enforcement") and not hasattr(s, "frozen_tier")
    assert s.max_vars == 10_000 and s.jobs_per_day is None
