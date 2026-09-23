"""Store layer (SPEC section 11 row test_store; sections 8.1, 10).

* migrations idempotent (run twice -> same version, one migration row);
* ``claim_next`` race: two threads claim one queued job concurrently, exactly
  one wins;
* ``requeue_unfinished``: mid-run jobs re-queued with attempts += 1, queued
  jobs untouched (no attempts), poison guard fails at attempts > 2; verified
  again through a second ``create_app(settings)`` lifespan on the same DB;
* ``purge_terminal_older_than`` keeps usage_events;
* tenant-scoped reads at the repository layer.
"""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services import metering
from app.store import db as db_module
from app.store import jobs as jobs_repo
from app.store import tenants as tenants_repo
from app.store import usage as usage_repo
from app.templates.registry import get_demo_data
from tests.conftest import OBJECTIVE_TEXT, auth, wait_for_job

TABLES = {"tenants", "api_keys", "jobs", "usage_events", "schema_migrations"}


@pytest.fixture
def db(settings) -> str:
    db_module.migrate(settings.db_path)
    return settings.db_path


@pytest.fixture
def tenant(db) -> dict:
    return tenants_repo.create_tenant("store-t", db_path=db)


def _sql(db_path: str, sql: str, params=()):
    conn = db_module.connect(db_path)
    try:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def _exec(db_path: str, sql: str, params=()) -> int:
    conn = db_module.connect(db_path)
    try:
        return conn.execute(sql, params).rowcount
    finally:
        conn.close()


def _knapsack_request() -> dict:
    # POST /v1/jobs requires problem_text alongside data (SPEC section 5); the
    # jobs rows fabricated below go through the same shape as the HTTP payload
    return {
        "problem_type": "knapsack",
        "problem_text": OBJECTIVE_TEXT["knapsack"],
        "data": get_demo_data("knapsack"),
        "options": {"seed": 1, "time_limit_s": 10},
    }


# ---------------------------------------------------------------------------
# migrations
# ---------------------------------------------------------------------------


def test_migrations_are_idempotent(settings):
    v1 = db_module.migrate(settings.db_path)
    v2 = db_module.migrate(settings.db_path)
    assert v1 == v2 >= 1
    assert db_module.schema_version(settings.db_path) == v1
    rows = _sql(settings.db_path, "SELECT version FROM schema_migrations ORDER BY version")
    assert [r["version"] for r in rows] == list(range(1, v1 + 1))
    names = {r["name"] for r in _sql(settings.db_path, "SELECT name FROM sqlite_master WHERE type='table'")}
    assert TABLES <= names
    # data survives a re-run
    t = tenants_repo.create_tenant("x", db_path=settings.db_path)
    db_module.migrate(settings.db_path)
    assert tenants_repo.get_tenant(t["id"], db_path=settings.db_path)["name"] == "x"
    # schema has the SPEC 8.1 columns and indexes
    cols = {r["name"] for r in _sql(settings.db_path, "PRAGMA table_info(jobs)")}
    assert {"id", "tenant_id", "status", "stage", "problem_type", "request_json", "ir_json", "artifacts_json",
            "result_json", "error_json", "stage_timings_json", "prompt_version", "seed", "attempts",
            "cancel_requested", "created_at", "started_at", "finished_at"} <= cols
    idx = {r["name"] for r in _sql(settings.db_path, "PRAGMA index_list(jobs)")}
    assert any("tenant" in n for n in idx) and any("status" in n for n in idx)
    assert _sql(settings.db_path, "PRAGMA journal_mode")[0]["journal_mode"].lower() == "wal"


def test_schema_version_zero_before_migration(settings):
    assert db_module.schema_version(settings.db_path) == 0


# ---------------------------------------------------------------------------
# claim_next race
# ---------------------------------------------------------------------------


def test_claim_next_two_threads_exactly_one_wins(db, tenant):
    job = jobs_repo.insert_job(tenant["id"], "knapsack", request={}, db_path=db)
    n = 2
    barrier = threading.Barrier(n)
    results: list = [None] * n
    errors: list = []

    def claimer(i: int) -> None:
        try:
            barrier.wait(timeout=5)
            results[i] = jobs_repo.claim_next(db_path=db)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=claimer, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not errors, errors
    winners = [r for r in results if r is not None]
    assert len(winners) == 1, results
    assert winners[0]["id"] == job["id"] and winners[0]["status"] == "formulating"
    assert winners[0]["started_at"] is not None
    row = jobs_repo.get_job(job["id"], db_path=db)
    assert row["status"] == "formulating" and row["stage"] == "formulating"
    assert jobs_repo.claim_next(db_path=db) is None  # queue drained


def test_claim_next_many_threads_many_jobs_no_double_claim(db, tenant):
    ids = [jobs_repo.insert_job(tenant["id"], "knapsack", request={}, db_path=db)["id"] for _ in range(6)]
    claimed: list = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait(timeout=5)
        while True:
            job = jobs_repo.claim_next(db_path=db)
            if job is None:
                return
            with lock:
                claimed.append(job["id"])

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert sorted(claimed) == sorted(ids)
    assert len(set(claimed)) == len(ids)


def test_claim_next_is_fifo_by_created_at(db, tenant):
    first = jobs_repo.insert_job(tenant["id"], "a", request={}, db_path=db)["id"]
    time.sleep(0.002)
    second = jobs_repo.insert_job(tenant["id"], "b", request={}, db_path=db)["id"]
    assert jobs_repo.claim_next(db_path=db)["id"] == first
    assert jobs_repo.claim_next(db_path=db)["id"] == second
    assert jobs_repo.claim_next(db_path=db) is None


# ---------------------------------------------------------------------------
# requeue_unfinished (restart safety + poison guard)
# ---------------------------------------------------------------------------


def test_requeue_unfinished_semantics(db, tenant):
    tid = tenant["id"]
    queued = jobs_repo.insert_job(tid, "k", request={}, db_path=db)["id"]
    midrun = jobs_repo.insert_job(tid, "k", request={}, db_path=db)["id"]
    jobs_repo.transition(midrun, status="solving", stage="solving", db_path=db)
    poison = jobs_repo.insert_job(tid, "k", request={}, db_path=db)["id"]
    jobs_repo.transition(poison, status="compiling", stage="compiling", db_path=db)
    _exec(db, "UPDATE jobs SET attempts = 2 WHERE id = ?", (poison,))
    done = jobs_repo.insert_job(tid, "k", request={}, db_path=db)["id"]
    jobs_repo.transition(done, status="succeeded", stage="complete", db_path=db)
    cancelled = jobs_repo.insert_job(tid, "k", request={}, db_path=db)["id"]
    assert jobs_repo.cancel_if_queued(cancelled, db_path=db) is True

    out = jobs_repo.requeue_unfinished(max_attempts=2, db_path=db)
    assert out == {"requeued": 1, "failed": 1}, out

    q = jobs_repo.get_job(queued, db_path=db)
    assert q["status"] == "queued" and q["attempts"] == 0  # never ran: untouched
    m = jobs_repo.get_job(midrun, db_path=db)
    assert m["status"] == "queued" and m["attempts"] == 1 and m["stage"] is None and m["started_at"] is None
    p = jobs_repo.get_job(poison, db_path=db)
    assert p["status"] == "failed" and p["attempts"] == 3 and p["finished_at"]
    assert p["error_json"]["error_code"] == "INTERNAL"
    assert jobs_repo.get_job(done, db_path=db)["status"] == "succeeded"
    assert jobs_repo.get_job(cancelled, db_path=db)["status"] == "cancelled"

    # a second restart: the re-queued job is still queued and accrues nothing more
    out = jobs_repo.requeue_unfinished(max_attempts=2, db_path=db)
    assert out == {"requeued": 0, "failed": 0}
    assert jobs_repo.get_job(midrun, db_path=db)["attempts"] == 1
    assert jobs_repo.get_job(queued, db_path=db)["attempts"] == 0


def test_requeue_poison_guard_boundary(db, tenant):
    """attempts == max_attempts after the increment still runs; > fails."""
    tid = tenant["id"]
    at_limit = jobs_repo.insert_job(tid, "k", request={}, db_path=db)["id"]
    jobs_repo.transition(at_limit, status="solving", stage="solving", db_path=db)
    _exec(db, "UPDATE jobs SET attempts = 1 WHERE id = ?", (at_limit,))
    assert jobs_repo.requeue_unfinished(max_attempts=2, db_path=db) == {"requeued": 1, "failed": 0}
    assert jobs_repo.get_job(at_limit, db_path=db)["status"] == "queued"
    assert jobs_repo.get_job(at_limit, db_path=db)["attempts"] == 2
    jobs_repo.transition(at_limit, status="solving", stage="solving", db_path=db)
    assert jobs_repo.requeue_unfinished(max_attempts=2, db_path=db) == {"requeued": 0, "failed": 1}
    assert jobs_repo.get_job(at_limit, db_path=db)["status"] == "failed"


def test_restart_requeues_midrun_job_through_lifespan(settings):
    """A second create_app(settings) lifespan on the same DB re-queues the
    mid-run job, which then runs to completion with attempts == 1, while a
    queued job keeps attempts == 0."""
    db_path = settings.db_path
    app1 = create_app(settings)
    with TestClient(app1, raise_server_exceptions=False) as c1:
        tenant = tenants_repo.create_tenant("restart", db_path=db_path)
        key = tenant["api_key"]
        r = c1.post("/v1/jobs", json=_knapsack_request(), headers=auth(key))
        assert r.status_code == 202
        finished = r.json()["job_id"]
        assert wait_for_job(c1, key, finished, timeout_s=30)["status"] == "succeeded"
    # worker 1 is stopped: fabricate a crash mid-run and a never-claimed job
    midrun = jobs_repo.insert_job(tenant["id"], "knapsack", request=_knapsack_request(), db_path=db_path)["id"]
    jobs_repo.transition(midrun, status="solving", stage="solving", db_path=db_path)
    queued_before = jobs_repo.insert_job(tenant["id"], "knapsack", request=_knapsack_request(), db_path=db_path)["id"]
    app2 = create_app(settings)
    with TestClient(app2, raise_server_exceptions=False) as c2:
        assert c2.get("/readyz").status_code == 200
        st = wait_for_job(c2, key, midrun, timeout_s=30)
        assert st["status"] == "succeeded", st
        st2 = wait_for_job(c2, key, queued_before, timeout_s=30)
        assert st2["status"] == "succeeded", st2
        # the earlier finished job is untouched by the restart
        assert c2.get(f"/v1/jobs/{finished}", headers=auth(key)).json()["status"] == "succeeded"
    assert jobs_repo.get_job(midrun, db_path=db_path)["attempts"] == 1
    assert jobs_repo.get_job(queued_before, db_path=db_path)["attempts"] == 0
    assert jobs_repo.get_job(finished, db_path=db_path)["attempts"] == 0
    # the demo tenant is seeded only on an EMPTY tenants table
    assert [t["name"] for t in tenants_repo.list_tenants(db_path=db_path)].count("demo") == 1


# ---------------------------------------------------------------------------
# purge_terminal_older_than keeps usage_events
# ---------------------------------------------------------------------------


def test_purge_keeps_usage_events(db, tenant):
    tid = tenant["id"]
    old_done = jobs_repo.insert_job(tid, "k", request={}, db_path=db)["id"]
    jobs_repo.transition(old_done, status="succeeded", stage="complete", db_path=db)
    old_failed = jobs_repo.insert_job(tid, "k", request={}, db_path=db)["id"]
    jobs_repo.transition(old_failed, status="failed", stage="solving", db_path=db)
    fresh_done = jobs_repo.insert_job(tid, "k", request={}, db_path=db)["id"]
    jobs_repo.transition(fresh_done, status="succeeded", stage="complete", db_path=db)
    old_running = jobs_repo.insert_job(tid, "k", request={}, db_path=db)["id"]
    jobs_repo.transition(old_running, status="solving", stage="solving", db_path=db)
    old_ts = (datetime.now(timezone.utc) - timedelta(days=40)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    _exec(db, "UPDATE jobs SET finished_at = ? WHERE id IN (?, ?)", (old_ts, old_done, old_failed))
    _exec(db, "UPDATE jobs SET created_at = ?, started_at = ? WHERE id = ?", (old_ts, old_ts, old_running))
    for jid in (old_done, old_failed, fresh_done):
        assert metering.record(tid, jid, metering.SOLVER_WALL_MS, 12, db_path=db)
        assert metering.record(tid, jid, metering.JOB_SUCCEEDED if jid != old_failed else metering.JOB_FAILED, 1, db_path=db)
    before = _sql(db, "SELECT COUNT(*) AS n FROM usage_events")[0]["n"]
    assert before == 6

    assert jobs_repo.purge_terminal_older_than(0, db_path=db) == 0  # disabled -> no-op
    assert jobs_repo.purge_terminal_older_than(-1, db_path=db) == 0
    assert _sql(db, "SELECT COUNT(*) AS n FROM jobs")[0]["n"] == 4

    deleted = jobs_repo.purge_terminal_older_than(30, db_path=db)
    assert deleted == 2
    remaining = {r["id"] for r in _sql(db, "SELECT id FROM jobs")}
    assert remaining == {fresh_done, old_running}  # non-terminal never purged, fresh kept
    assert _sql(db, "SELECT COUNT(*) AS n FROM usage_events")[0]["n"] == before
    # the billing rollup still sees the purged jobs' events
    rolled = usage_repo.rollup(tid, db_path=db)
    assert rolled["totals"]["solver_wall_ms"] == 36 and rolled["totals"]["job_failed"] == 1
    by_job = {r["job_id"] for r in _sql(db, "SELECT DISTINCT job_id FROM usage_events")}
    assert {old_done, old_failed, fresh_done} <= by_job


# ---------------------------------------------------------------------------
# tenant-scoped reads at the repository layer
# ---------------------------------------------------------------------------


def test_repository_reads_are_tenant_scoped(db):
    a = tenants_repo.create_tenant("a", db_path=db)["id"]
    b = tenants_repo.create_tenant("b", db_path=db)["id"]
    ja = jobs_repo.insert_job(a, "k", request={}, db_path=db)["id"]
    jb = jobs_repo.insert_job(b, "k", request={}, db_path=db)["id"]
    # get_job
    assert jobs_repo.get_job(ja, tenant_id=a, db_path=db)["id"] == ja
    assert jobs_repo.get_job(ja, tenant_id=b, db_path=db) is None
    assert jobs_repo.get_job(jb, tenant_id=a, db_path=db) is None
    assert jobs_repo.get_job(uuid.uuid4().hex, tenant_id=a, db_path=db) is None
    # list_jobs
    assert [j["id"] for j in jobs_repo.list_jobs(a, db_path=db)[0]] == [ja]
    assert [j["id"] for j in jobs_repo.list_jobs(b, db_path=db)[0]] == [jb]
    assert jobs_repo.list_jobs("nobody", db_path=db) == ([], None)
    # cancel_if_queued honours the scope: the foreign cancel is a no-op
    assert jobs_repo.cancel_if_queued(jb, tenant_id=a, db_path=db) is False
    row = jobs_repo.get_job(jb, db_path=db)
    assert row["status"] == "queued" and row["cancel_requested"] is False
    assert jobs_repo.cancel_if_queued(jb, tenant_id=b, db_path=db) is True
    assert jobs_repo.get_job(jb, db_path=db)["status"] == "cancelled"
    # count_jobs_since is per tenant
    assert jobs_repo.count_jobs_since(a, "2000-01-01T00:00:00.000Z", db_path=db) == 1
    assert jobs_repo.count_jobs_since(b, "2000-01-01T00:00:00.000Z", db_path=db) == 1
    # usage rollups are per tenant
    metering.record(a, ja, metering.NUM_VARIABLES, 9, db_path=db)
    assert usage_repo.rollup(a, db_path=db)["totals"] == {"num_variables": 9.0}
    assert usage_repo.rollup(b, db_path=db)["totals"] == {}


def test_a_cursor_from_another_tenants_listing_never_reaches_its_rows(db):
    """docs/API.md: "a forged cursor cannot reach another tenant's rows".  A
    cursor is only a position; the tenant filter is always applied beside it."""
    a = tenants_repo.create_tenant("cursor-a", db_path=db)["id"]
    b = tenants_repo.create_tenant("cursor-b", db_path=db)["id"]
    own = [jobs_repo.insert_job(a, "k", request={}, db_path=db)["id"] for _ in range(2)]
    theirs = [jobs_repo.insert_job(b, "k", request={}, db_path=db)["id"] for _ in range(5)]
    _, b_cursor = jobs_repo.list_jobs(b, limit=1, db_path=db)
    assert b_cursor is not None
    for cursor in (b_cursor, "not-a-cursor", None):
        page, _ = jobs_repo.list_jobs(a, limit=100, cursor=cursor, db_path=db)
        assert {j["id"] for j in page} <= set(own), cursor
        assert not {j["id"] for j in page} & set(theirs), cursor


def test_list_jobs_keyset_pagination_at_repository_layer(db, tenant):
    tid = tenant["id"]
    ids = []
    for _ in range(7):
        ids.append(jobs_repo.insert_job(tid, "k", request={}, db_path=db)["id"])
    seen: list[str] = []
    cursor = None
    while True:
        page, cursor = jobs_repo.list_jobs(tid, limit=3, cursor=cursor, db_path=db)
        seen.extend(j["id"] for j in page)
        if cursor is None:
            break
    assert len(seen) == 7 and set(seen) == set(ids) and len(set(seen)) == 7
    assert seen[0] == ids[-1]
    # ties on created_at are broken deterministically: same result on re-run
    again: list[str] = []
    cursor = None
    while True:
        page, cursor = jobs_repo.list_jobs(tid, limit=3, cursor=cursor, db_path=db)
        again.extend(j["id"] for j in page)
        if cursor is None:
            break
    assert again == seen
    # limit is clamped to [1, 100]
    assert len(jobs_repo.list_jobs(tid, limit=0, db_path=db)[0]) == 1
    assert len(jobs_repo.list_jobs(tid, limit=1000, db_path=db)[0]) == 7
    # status filter
    jobs_repo.cancel_if_queued(ids[0], db_path=db)
    assert [j["id"] for j in jobs_repo.list_jobs(tid, status="cancelled", db_path=db)[0]] == [ids[0]]


# ---------------------------------------------------------------------------
# transition / cancel semantics
# ---------------------------------------------------------------------------


def test_transition_accumulates_stage_timings_and_stamps(db, tenant):
    jid = jobs_repo.insert_job(tenant["id"], "k", request={}, db_path=db)["id"]
    row = jobs_repo.transition(jid, status="compiling", stage="compiling", stage_name="formulating", stage_ms=10.5, db_path=db)
    assert row["status"] == "compiling" and row["started_at"] is not None and row["finished_at"] is None
    assert row["stage_timings_json"] == {"formulating": 10.5}
    row = jobs_repo.transition(jid, stage_name="formulating", stage_ms=1.5, db_path=db)
    assert row["stage_timings_json"] == {"formulating": 12.0}
    row = jobs_repo.transition(jid, status="succeeded", stage="complete", db_path=db)
    assert row["finished_at"] is not None
    assert jobs_repo.transition("no-such-job", status="failed", db_path=db) is None


def test_cancel_if_queued_sets_flag_on_running_jobs(db, tenant):
    jid = jobs_repo.insert_job(tenant["id"], "k", request={}, db_path=db)["id"]
    jobs_repo.transition(jid, status="solving", stage="solving", db_path=db)
    assert jobs_repo.cancel_if_queued(jid, db_path=db) is False
    row = jobs_repo.get_job(jid, db_path=db)
    assert row["status"] == "solving" and row["cancel_requested"] is True
    jobs_repo.transition(jid, status="succeeded", stage="complete", db_path=db)
    assert jobs_repo.cancel_if_queued(jid, db_path=db) is False
    assert jobs_repo.get_job(jid, db_path=db)["status"] == "succeeded"


def test_insert_job_requires_existing_tenant(db):
    with pytest.raises(sqlite3.IntegrityError):
        jobs_repo.insert_job("ghost-tenant", "k", request={}, db_path=db)


def test_metering_rejects_unknown_metric_and_bad_qty(db, tenant):
    with pytest.raises(ValueError):
        metering.record(tenant["id"], None, "not_a_metric", 1, db_path=db)
    assert metering.record(tenant["id"], None, metering.SHOTS, None, db_path=db) is False
    assert metering.record(tenant["id"], None, metering.SHOTS, float("nan"), db_path=db) is False
    assert metering.record(tenant["id"], None, metering.SHOTS, "abc", db_path=db) is False
    assert _sql(db, "SELECT COUNT(*) AS n FROM usage_events")[0]["n"] == 0
