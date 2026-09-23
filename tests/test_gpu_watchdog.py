"""GPU watchdog (app/services/gpu_watchdog.py): the repair ladder, the restart
guards, the status route, and one real probe on this box's GPU."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services import gpu_watchdog as wd
from app.solvers import _gpu

OK = {"ok": True, "latency_ms": 1.0, "mem_free_bytes": 1, "mem_total_bytes": 2}
BROKEN = {"ok": False, "reason": "cuda_error", "error": "RuntimeError: CUDA error: unknown error"}
LOST = {"ok": False, "reason": "cuda_unavailable", "error": "torch.cuda.is_available() is False"}


class FakeWorker:
    def __init__(self, in_flight: int = 0) -> None:
        self.in_flight = in_flight
        self.stopped = False

    async def stop(self) -> None:
        self.stopped = True


def make(settings, monkeypatch, probes: list[dict], fresh: list[dict] | None = None, **kw: Any):
    """A watchdog whose probes replay the given answers (last one repeats)."""
    probes, fresh = list(probes), list(fresh or [])
    calls = {"fresh": 0, "soft": 0, "restart": 0}

    def fake_probe():
        return probes.pop(0) if len(probes) > 1 else probes[0]

    def fake_fresh(timeout_s):
        calls["fresh"] += 1
        return fresh.pop(0) if len(fresh) > 1 else fresh[0]

    def fake_soft():
        calls["soft"] += 1
        return ["gc.collect=0", "empty_cache"]

    monkeypatch.setattr(wd, "probe_in_process", fake_probe)
    monkeypatch.setattr(wd, "probe_fresh_process", fake_fresh)
    monkeypatch.setattr(wd, "soft_repair", fake_soft)
    monkeypatch.delenv(wd.RESTART_STAMP_ENV, raising=False)
    worker = kw.pop("worker", FakeWorker())
    s = settings.model_copy(update=kw)

    def restart():
        calls["restart"] += 1

    dog = wd.GpuWatchdog(s, get_worker=lambda: worker, restart_fn=restart)
    return dog, calls, worker


def run(coro):
    return asyncio.run(coro)


def test_healthy_probe_is_ok(settings, monkeypatch):
    dog, calls, _ = make(settings, monkeypatch, [OK])
    snap = run(dog.check())
    assert snap["status"] == "ok" and snap["healthy"] is True
    assert calls == {"fresh": 0, "soft": 0, "restart": 0}


def test_busy_gpu_skips_the_tick(settings, monkeypatch):
    dog, calls, _ = make(settings, monkeypatch, [{"ok": None, "reason": "busy"}])
    assert run(dog.check())["status"] == "starting"
    assert calls["fresh"] == 0 and dog.consecutive_failures == 0


def test_soft_repair_fixes_a_transient_error(settings, monkeypatch):
    dog, calls, _ = make(settings, monkeypatch, [BROKEN, OK])
    snap = run(dog.check())
    assert snap["status"] == "recovered" and snap["healthy"] is True
    assert calls == {"fresh": 0, "soft": 1, "restart": 0}
    assert snap["repairs"][-1]["action"] == "soft_reset" and snap["repairs"][-1]["ok"] is True


def test_broken_process_with_working_gpu_restarts(settings, monkeypatch):
    dog, calls, worker = make(settings, monkeypatch, [BROKEN], fresh=[{"ok": True, "device_name": "X"}])
    snap = run(dog.check())
    assert calls["restart"] == 1 and worker.stopped
    assert snap["status"] == "restarting"
    assert [r["action"] for r in snap["repairs"]] == ["soft_reset", "process_restart"]
    assert wd.RESTART_STAMP_ENV in __import__("os").environ


def test_lost_cuda_skips_soft_repair_and_restarts(settings, monkeypatch):
    dog, calls, _ = make(settings, monkeypatch, [LOST], fresh=[{"ok": True}])
    run(dog.check())
    assert calls == {"fresh": 1, "soft": 0, "restart": 1}


def test_restart_waits_for_running_jobs_then_forces(settings, monkeypatch):
    busy = FakeWorker(in_flight=1)
    dog, calls, _ = make(settings, monkeypatch, [BROKEN], fresh=[{"ok": True}], worker=busy,
                         gpu_watchdog_restart_max_defer_s=1000.0)
    run(dog.check())
    assert dog.status == "needs_restart" and calls["restart"] == 0
    run(dog.check())  # still busy: no re-probe, still deferred
    assert calls["restart"] == 0 and calls["fresh"] == 1
    dog._restart_wanted_since -= 1000.0  # the job is stuck: max defer reached
    run(dog.check())
    assert calls["restart"] == 1 and busy.stopped is False  # forced: no wait on a dead job
    assert "forced" in dog.repairs[-1]["detail"]


def test_restart_respects_cooldown_and_the_switch(settings, monkeypatch):
    dog, calls, _ = make(settings, monkeypatch, [BROKEN], fresh=[{"ok": True}])
    monkeypatch.setenv(wd.RESTART_STAMP_ENV, str(int(__import__("time").time())))
    run(dog.check())
    assert dog.status == "needs_restart" and calls["restart"] == 0

    dog2, calls2, _ = make(settings, monkeypatch, [BROKEN], fresh=[{"ok": True}], gpu_watchdog_self_restart=False)
    run(dog2.check())
    assert dog2.status == "needs_restart" and calls2["restart"] == 0


def test_real_exec_is_never_used_under_pytest(settings):
    dog = wd.GpuWatchdog(settings)
    assert "pytest" in dog._restart_blocker()


def test_driver_outage_is_reported_with_backoff(settings, monkeypatch):
    dog, calls, _ = make(settings, monkeypatch, [BROKEN], fresh=[{"ok": False, "error": "no device"}])
    snap = run(dog.check())
    assert snap["status"] == "gpu_unreachable" and snap["healthy"] is False
    assert snap["last_error"] == "no device" and calls["restart"] == 0
    run(dog.check())  # inside the backoff window: no second fresh interpreter
    assert calls["fresh"] == 1
    assert run(dog.check(force_fresh=True))["status"] == "gpu_unreachable"
    assert calls["fresh"] == 2


def test_driver_comes_back_then_restart(settings, monkeypatch):
    dog, calls, _ = make(settings, monkeypatch, [LOST], fresh=[{"ok": False, "error": "x"}, {"ok": True}])
    run(dog.check())
    assert dog.status == "gpu_unreachable"
    run(dog.check(force_fresh=True))
    assert calls["restart"] == 1


def test_recovery_clears_failures(settings, monkeypatch):
    dog, _, _ = make(settings, monkeypatch, [LOST, OK], fresh=[{"ok": False, "error": "x"}])
    run(dog.check())
    assert dog.consecutive_failures == 1
    assert run(dog.check())["status"] == "ok" and dog.consecutive_failures == 0


def test_hung_probe_is_bounded(settings, monkeypatch):
    import threading

    release = threading.Event()
    monkeypatch.setattr(wd, "probe_in_process", lambda: (release.wait(5), OK)[1])
    monkeypatch.setattr(wd, "probe_fresh_process", lambda t: {"ok": False, "error": "x"})
    dog = wd.GpuWatchdog(settings.model_copy(update={"gpu_watchdog_probe_timeout_s": 0.2}), restart_fn=lambda: None)
    snap = run(dog.check())
    assert snap["last_probe"]["reason"] == "hung"
    snap = run(dog.check(force_fresh=True))  # never stacks a second probe on the stuck one
    assert "still stuck" in (dog.last_probe.get("error") or "")
    release.set()


# --- the route -----------------------------------------------------------------


def test_healthz_gpu_disabled(client):
    r = client.get("/healthz/gpu")
    assert r.status_code == 200 and r.json()["status"] == "disabled"


def test_healthz_gpu_and_admin_check(settings, monkeypatch):
    monkeypatch.setattr(wd, "probe_in_process", lambda: dict(OK))
    s = settings.model_copy(update={"gpu_watchdog_enabled": True, "gpu_watchdog_initial_delay_s": 3600.0})
    with TestClient(create_app(s)) as c:
        assert c.get("/healthz/gpu").json()["status"] == "starting"
        r = c.post("/v1/admin/gpu/check", headers={"X-Admin-Key": "test-admin"})
        assert r.status_code == 200 and r.json()["status"] == "ok"
        assert c.get("/healthz/gpu").status_code == 200
        assert "qopt_gpu_healthy 1" in c.get("/metrics").text
        monkeypatch.setattr(wd, "probe_in_process", lambda: dict(LOST))
        monkeypatch.setattr(wd, "probe_fresh_process", lambda t: {"ok": False, "error": "gone"})
        c.post("/v1/admin/gpu/check", headers={"X-Admin-Key": "test-admin"})
        r = c.get("/healthz/gpu")
        assert r.status_code == 503 and r.json()["status"] == "gpu_unreachable"
        assert c.post("/v1/admin/gpu/check").status_code in (401, 403)


# --- the real GPU on this box ----------------------------------------------------


needs_cuda = pytest.mark.skipif(not _gpu.cuda_available(), reason="no CUDA device")


@needs_cuda
def test_real_probe_in_process_does_not_touch_lease_hooks():
    seen: list[str] = []
    hook = lambda event, lease: seen.append(event)  # noqa: E731
    _gpu.add_hook(hook)
    try:
        out = wd.probe_in_process()
    finally:
        _gpu.remove_hook(hook)
    assert out["ok"] is True, out
    assert out["mem_total_bytes"] > 0 and not seen and not _gpu.lease_is_held()


@needs_cuda
def test_real_fresh_process_probe():
    out = wd.probe_fresh_process(120.0)
    assert out["ok"] is True, out
    assert out.get("device_name")
