"""App-level fixtures (SPEC section 11 conftest row).

* every test runs OFFLINE: ``ANTHROPIC_API_KEY`` and every ``QOPT_*`` variable
  are scrubbed (autouse), the settings cache and the metrics registry reset;
* ``settings`` -> a tmp SQLite and a tmp ``data_dir`` per test, admin key
  ``test-admin``, one worker, a 10 s default time limit;
* ``app`` / ``client`` -> ``create_app(settings)`` under ``TestClient`` with
  the lifespan running (migration, demo tenant, worker);
* ``tenants`` -> three interchangeable tenants ``{"a"|"b"|"c": {"id", "api_key"}}``.
  They differ only in identity: there are no plans, so any of them can do
  anything, and more than one exists purely to prove tenant isolation;
* the service limits (``rate_per_minute``, ``jobs_per_day``, ``max_vars``,
  ``max_time_limit_s``) are deployment-wide.  A test that needs a tighter one
  than the shipped default asks for it with
  ``@pytest.mark.service_limits(rate_per_minute=5)`` (see
  ``tests/test_no_tiers.py``);
* ``submit_and_wait(client, api_key, payload)`` -> (status_json, result_json).

api-e2e-tester extends these additively.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.llm.client import reset_clients
from app.main import create_app
from app.observability import metrics
from app.store import tenants as tenants_repo

ADMIN_KEY = "test-admin"
#: Three tenants with nothing to distinguish them but their ids.
TENANT_NAMES = ("a", "b", "c")
TERMINAL = ("succeeded", "failed", "cancelled")

#: ``POST /v1/jobs`` requires ``problem_text`` alongside ``data``, and the
#: direction it states must match the template's own sense (SPEC section 5,
#: ``app/ir/sense.py``).  One canonical sentence per template, so a test that
#: only cares about solving/metering/auth does not have to invent one.
OBJECTIVE_TEXT: dict[str, str] = {
    "tsp": "Minimize the total distance of a round trip visiting every city once.",
    "knapsack": "Maximize the total value packed without exceeding the capacity.",
    "maxcut": "Maximize the total weight of the edges cut between the two groups.",
    "portfolio": "Maximize the risk-adjusted return of the selected assets.",
    "scheduling": "Minimize the number of conflicting assignments across the slots.",
    # customer-authored generic models: the sense lives in the payload, so the
    # sentence has to be set per test - this is the minimize default
    "generic": "Minimize the objective of the model supplied below.",
}


def objective_text(problem_type: str, sense: str = "minimize") -> str:
    """The canonical ``problem_text`` for a problem type (``sense`` is used
    only for ``generic``/``auto``, whose direction is not fixed)."""
    if problem_type in OBJECTIVE_TEXT and problem_type != "generic":
        return OBJECTIVE_TEXT[problem_type]
    return f"{'Maximize' if sense == 'maximize' else 'Minimize'} the objective of the model supplied below."


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch: pytest.MonkeyPatch):
    """No key, no QOPT_* env, fresh caches: CI can never touch the network."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for name in list(os.environ):
        if name.upper().startswith("QOPT_"):
            monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    reset_clients()
    metrics.reset()
    yield
    get_settings.cache_clear()
    reset_clients()
    metrics.reset()


#: Settings a ``service_limits`` marker is allowed to tighten.  Everything
#: here is a deployment-wide operational guard, never a per-tenant feature
#: gate -- there is no such thing on this service.
SERVICE_LIMIT_KEYS = frozenset(
    {"rate_per_minute", "jobs_per_day", "max_vars", "max_time_limit_s"}
)


def service_limits_for(request) -> dict[str, Any]:
    """Service-limit overrides for a test: none by default (the shipped values
    apply), unless the test asks for a tighter one with
    ``@pytest.mark.service_limits(rate_per_minute=5, jobs_per_day=3)``."""
    marker = request.node.get_closest_marker("service_limits")
    if marker is None:
        return {}
    unknown = set(marker.kwargs) - SERVICE_LIMIT_KEYS
    assert not unknown, f"unknown service limit(s) {sorted(unknown)}"
    return dict(marker.kwargs)


@pytest.fixture
def settings(tmp_path, request) -> Settings:
    return Settings(
        _env_file=None,
        anthropic_api_key=None,
        db_path=str(tmp_path / "qopt.db"),
        # dataset blobs and materialized models are files, not rows: give each
        # test its own directory so a run never writes into the checkout
        data_dir=str(tmp_path / "data"),
        admin_key=ADMIN_KEY,
        worker_concurrency=1,
        default_time_limit_s=10,
        log_level="WARNING",
        # the watchdog probes the real GPU and may exec the process: tests that
        # want it build it directly (tests/test_gpu_watchdog.py)
        gpu_watchdog_enabled=False,
        **service_limits_for(request),
    )


@pytest.fixture
def app(settings: Settings):
    return create_app(settings)


@pytest.fixture
def client(app):
    # raise_server_exceptions=False so the 500 INTERNAL problem body is observable
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def admin_headers() -> dict[str, str]:
    return {"X-Admin-Key": ADMIN_KEY}


@pytest.fixture
def tenants(settings: Settings, client: TestClient) -> dict[str, dict[str, str]]:
    """Three interchangeable tenants, created at the repository layer (keys in
    plaintext).  They exist to prove isolation, not to compare plans."""
    out: dict[str, dict[str, str]] = {}
    for name in TENANT_NAMES:
        created = tenants_repo.create_tenant(f"test-{name}", db_path=settings.db_path)
        out[name] = {"id": created["id"], "api_key": created["api_key"]}
    return out


def auth(api_key: str) -> dict[str, str]:
    return {"X-API-Key": api_key}


def wait_for_job(
    client: TestClient, api_key: str, job_id: str, timeout_s: float = 60.0, poll_s: float = 0.05
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        r = client.get(f"/v1/jobs/{job_id}", headers=auth(api_key))
        assert r.status_code == 200, r.text
        last = r.json()
        if last["status"] in TERMINAL:
            return last
        time.sleep(poll_s)
    raise AssertionError(f"job {job_id} did not finish within {timeout_s}s: {last}")


def _submit_and_wait(
    client: TestClient, api_key: str, payload: dict[str, Any], timeout_s: float = 60.0
) -> tuple[dict[str, Any], dict[str, Any]]:
    r = client.post("/v1/jobs", json=payload, headers=auth(api_key))
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    status = wait_for_job(client, api_key, job_id, timeout_s=timeout_s)
    result = client.get(f"/v1/jobs/{job_id}/result", headers=auth(api_key))
    body = result.json() if result.headers.get("content-type", "").startswith("application") else {}
    return status, body


@pytest.fixture
def submit_and_wait() -> Callable[..., tuple[dict[str, Any], dict[str, Any]]]:
    return _submit_and_wait


# ---------------------------------------------------------------------------
# Additive extensions by api-e2e-tester (SPEC section 11 rows
# test_api_e2e_offline / test_auth_metering / test_store).  Nothing above
# this line was changed.
# ---------------------------------------------------------------------------


def make_tenants(settings: Settings) -> dict[str, dict[str, str]]:
    """Repository-layer tenant creation, three of them (same shape as ``tenants``)."""
    out: dict[str, dict[str, str]] = {}
    for name in TENANT_NAMES:
        created = tenants_repo.create_tenant(f"test-{name}", db_path=settings.db_path)
        out[name] = {"id": created["id"], "api_key": created["api_key"]}
    return out


@pytest.fixture
def paused_client(app, monkeypatch: pytest.MonkeyPatch):
    """A ``client`` whose worker never claims: submitted jobs stay ``queued``
    deterministically (cancel-queued, RESULT_NOT_READY, quota and pagination
    tests).  Implemented by patching ``app.store.jobs.claim_next`` to a no-op;
    the pipeline itself is untouched."""
    from app.store import jobs as jobs_repo

    monkeypatch.setattr(jobs_repo, "claim_next", lambda *a, **k: None)
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def paused_tenants(settings: Settings, paused_client: TestClient) -> dict[str, dict[str, str]]:
    """``tenants`` for the paused-worker client."""
    return make_tenants(settings)
