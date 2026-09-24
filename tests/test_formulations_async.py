"""POST /v1/formulations + GET /v1/formulations/{id}: the dry run of
POST /v1/formulate, run in the background so a proxy that cuts requests at
60 seconds never sees a long model call.  The body is the sync route's."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from app.errors import FormulationNotFoundError, RateLimitedError
from app.services.formulations import FormulationRunner

from tests.assist_fakes import EXAMPLE_TEXT, template_data
from tests.conftest import OBJECTIVE_TEXT, auth
from tests.test_assist_api import assisted, body, formulate  # noqa: F401  (fixture)


def wait_done(client, key: str, fid: str, timeout: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = client.get(f"/v1/formulations/{fid}", headers=auth(key))
        assert r.status_code == 200, r.text
        if r.json()["status"] != "running":
            return r.json()
        time.sleep(0.05)
    raise AssertionError("the check never finished")


def plain_body() -> dict[str, Any]:
    return {"problem_type": "knapsack", "problem_text": OBJECTIVE_TEXT["knapsack"],
            "data": template_data("knapsack")}


def test_a_background_dry_run_returns_what_the_sync_route_returns(client, tenants):
    key = tenants["a"]["api_key"]
    sync = client.post("/v1/formulate", json=plain_body(), headers=auth(key)).json()
    r = client.post("/v1/formulations", json=plain_body(), headers=auth(key))
    assert r.status_code == 202, r.text
    started = r.json()
    assert set(started) == {"formulation_id", "status", "links", "deduplicated"}
    assert r.headers["location"] == started["links"]["self"] == f"/v1/formulations/{started['formulation_id']}"
    done = wait_done(client, key, started["formulation_id"])
    assert done["status"] == "done" and "error" not in done and done["finished_at"]
    assert done["result"] == sync


def test_the_assisted_check_runs_in_the_background_too(assisted):
    sync = formulate(assisted, body()).json()
    r = assisted.client.post("/v1/formulations", json=body(EXAMPLE_TEXT), headers=auth(assisted.key))
    assert r.status_code == 202
    done = wait_done(assisted.client, assisted.key, r.json()["formulation_id"])
    assert done["status"] == "done"
    result = done["result"]
    assert result == sync  # the same check, the same body (the fake answers alike)


def test_a_failure_comes_back_as_the_same_problem_body(client, tenants):
    key = tenants["a"]["api_key"]
    wrong = dict(plain_body(), problem_text="Choose items to minimise the total value.")
    sync = client.post("/v1/formulate", json=wrong, headers=auth(key))
    assert sync.status_code == 422
    r = client.post("/v1/formulations", json=wrong, headers=auth(key))
    assert r.status_code == 202
    done = wait_done(client, key, r.json()["formulation_id"])
    assert done["status"] == "failed" and "result" not in done
    error = done["error"]
    assert error["error_code"] == sync.json()["error_code"] == "OBJECTIVE_MISMATCH"
    assert error["status"] == 422 and error["detail"] == sync.json()["detail"]
    assert error["request_id"] == r.headers["x-request-id"]  # the id travels with the check


def test_refusals_that_need_no_work_come_back_at_once(client, tenants):
    key = tenants["a"]["api_key"]
    r = client.post("/v1/formulations", json=dict(plain_body(), options={"assist": True}), headers=auth(key))
    assert r.status_code == 422 and r.json()["error_code"] == "NO_LLM_AVAILABLE"  # no key on this app
    r = client.post("/v1/formulations", json=dict(plain_body(), problem_type="auto", options={"assist": True}),
                    headers=auth(key))
    assert r.status_code == 422 and r.json()["error_code"] == "VALIDATION_ERROR"
    assert client.post("/v1/formulations", json=plain_body()).status_code == 401


def test_a_check_is_only_ever_its_tenants(client, tenants):
    r = client.post("/v1/formulations", json=plain_body(), headers=auth(tenants["a"]["api_key"]))
    fid = r.json()["formulation_id"]
    wait_done(client, tenants["a"]["api_key"], fid)
    other = client.get(f"/v1/formulations/{fid}", headers=auth(tenants["b"]["api_key"]))
    assert other.status_code == 404 and other.json()["error_code"] == "FORMULATION_NOT_FOUND"
    unknown = client.get("/v1/formulations/does-not-exist", headers=auth(tenants["a"]["api_key"]))
    assert unknown.status_code == 404


def test_the_same_request_twice_is_one_check(client, tenants):
    key = tenants["a"]["api_key"]
    first = client.post("/v1/formulations", json=plain_body(), headers=auth(key)).json()
    second = client.post("/v1/formulations", json=plain_body(), headers=auth(key)).json()
    assert second["formulation_id"] == first["formulation_id"] and second["deduplicated"] is True
    other = client.post("/v1/formulations", json=dict(plain_body(), problem_text=OBJECTIVE_TEXT["knapsack"] + " Now."),
                        headers=auth(key)).json()
    assert other["formulation_id"] != first["formulation_id"] and other["deduplicated"] is False


# ---------------------------------------------------------------------------
# the runner itself
# ---------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def finish(runner: FormulationRunner, tenant: str, fid: str, timeout: float = 5.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        entry = runner.get(tenant, fid)
        if entry.status != "running":
            return entry
        time.sleep(0.01)
    raise AssertionError("never finished")


def test_at_most_n_checks_run_per_tenant_and_others_are_not_blocked():
    runner = FormulationRunner(workers=3, per_tenant=1)
    gate = threading.Event()
    try:
        first, _ = runner.submit("t1", "k1", lambda: (gate.wait(5), {"ok": 1})[1])
        with pytest.raises(RateLimitedError) as exc:
            runner.submit("t1", "k2", lambda: {"ok": 2})
        assert exc.value.retry_after_s >= 1
        other, _ = runner.submit("t2", "k2", lambda: {"ok": 3})  # another tenant still runs
        assert finish(runner, "t2", other.id).result == {"ok": 3}
        gate.set()
        assert finish(runner, "t1", first.id).result == {"ok": 1}
    finally:
        gate.set()
        runner.stop()


def test_finished_checks_expire_and_the_store_is_capped():
    clock = Clock()
    runner = FormulationRunner(workers=1, ttl_s=60, max_entries=3, dedup_s=10, clock=clock)
    try:
        entry, _ = runner.submit("t", "a", lambda: {"n": 1})
        finish(runner, "t", entry.id)
        again, dedup = runner.submit("t", "a", lambda: {"n": 99})
        assert dedup and again.id == entry.id  # within the dedup window
        clock.t += 11
        fresh, dedup = runner.submit("t", "a", lambda: {"n": 2})
        assert not dedup and fresh.id != entry.id  # past it: a new check
        finish(runner, "t", fresh.id)
        clock.t += 61
        with pytest.raises(FormulationNotFoundError):
            runner.get("t", entry.id)  # expired
        ids = []
        for i in range(5):
            e, _ = runner.submit("t", f"cap{i}", lambda i=i: {"n": i})
            finish(runner, "t", e.id)
            ids.append(e.id)
        with pytest.raises(FormulationNotFoundError):
            runner.get("t", ids[0])  # evicted, oldest first
        assert runner.get("t", ids[-1]).result == {"n": 4}
    finally:
        runner.stop()


def test_an_unexpected_failure_is_an_opaque_internal_error():
    runner = FormulationRunner(workers=1)
    try:
        entry, _ = runner.submit("t", "boom", lambda: 1 / 0)
        done = finish(runner, "t", entry.id)
        assert done.status == "failed" and done.error["error_code"] == "INTERNAL"
        assert "ZeroDivision" not in str(done.error)  # no internals leak
    finally:
        runner.stop()
