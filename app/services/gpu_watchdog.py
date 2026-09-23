"""GPU watchdog: probe the CUDA connection on a timer and repair it when it breaks.

Why a watchdog and not a retry inside the solvers: torch caches the CUDA state
PER PROCESS.  When the WSL GPU bridge (dxg) is not up yet at boot, or a
Windows driver reset (TDR) or a sticky kernel error poisons the context, the
process that saw it never gets the GPU back -- ``torch.cuda.is_available()``
stays False, or every CUDA call keeps raising, until the process is replaced.
So the repair ladder is:

1. **In-process probe** (every ``gpu_watchdog_interval_s``): take the GPU lock
   WITHOUT waiting (a running GPU solve is proof enough; the tick is skipped),
   run a small matmul on the device, synchronize, compare with the CPU answer,
   read ``mem_get_info``.  Bounded by ``gpu_watchdog_probe_timeout_s``.
2. **Soft repair** on failure: ``gc.collect`` + ``empty_cache`` +
   ``ipc_collect``, then probe once more.  Fixes leaked cache and transient
   allocation failures.
3. **Fresh-process probe**: a new interpreter imports torch and runs the same
   check.  This is the diagnosis that decides what can be repaired:

   * fresh process OK, this one not -> THIS process's CUDA context is broken.
     Repair = restart the server (``gpu_watchdog_self_restart``): wait until no
     job is in flight and the lease is free, stop the worker gracefully, then
     ``os.execv`` the exact same command line.  Same pid, same environment
     (the admin key survives), same cwd; ``requeue_unfinished`` at startup
     re-queues anything that was mid-run.  At most one restart per
     ``gpu_watchdog_restart_cooldown_s`` (remembered across the exec).
   * fresh process fails too -> the driver / WSL layer is down.  Nothing the
     app can repair; the status says so, GPU backends fall back to the CPU
     with their customer-visible warning, and the fresh probe is retried with
     exponential backoff.  When it succeeds again, step 3's restart picks the
     GPU back up.

The status is served at ``GET /healthz/gpu`` and as Prometheus metrics.  The
probe never touches the solver hooks or the ``gpu_lease_*`` log events, so
lease accounting and its tests see only real solves.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from app.config import Settings
from app.observability import log_event, metrics
from app.solvers import _gpu

#: Environment variable that carries the last self-restart time across os.execv.
RESTART_STAMP_ENV = "QOPT_GPU_WATCHDOG_LAST_RESTART"
#: Probe size: big enough to launch real kernels, small enough to cost ~1 ms.
PROBE_N = 256
#: Cap on the fresh-process backoff while the driver stays unreachable.
MAX_BACKOFF_S = 1800.0

#: The fresh-interpreter probe.  Prints one JSON line; exit code 0 only when OK.
_FRESH_PROBE = r"""
import json, sys
out = {"ok": False}
try:
    import torch
    out["torch"] = torch.__version__
    if not torch.cuda.is_available():
        out["error"] = "torch.cuda.is_available() is False"
    else:
        a = torch.arange(%(n)d * %(n)d, dtype=torch.float32, device="cuda").reshape(%(n)d, %(n)d) %% 7
        s = float((a @ a).sum().item())
        torch.cuda.synchronize()
        ref = float((a.cpu() @ a.cpu()).sum().item())
        out["ok"] = abs(s - ref) <= 1e-3 * max(1.0, abs(ref))
        if not out["ok"]:
            out["error"] = "device result %%r != cpu result %%r" %% (s, ref)
        out["device_name"] = torch.cuda.get_device_name(0)
except Exception as exc:
    out["error"] = "%%s: %%s" %% (type(exc).__name__, str(exc).splitlines()[0][:300] if str(exc) else "")
print(json.dumps(out))
sys.exit(0 if out["ok"] else 1)
""" % {"n": PROBE_N}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _err(exc: BaseException) -> str:
    text = str(exc).splitlines()[0][:300] if str(exc) else ""
    return f"{type(exc).__name__}: {text}"


# ---------------------------------------------------------------------------
# probes (blocking; run off the event loop)
# ---------------------------------------------------------------------------


def probe_in_process() -> dict[str, Any]:
    """One CUDA round trip in THIS process.  ``{"ok": None}`` means skipped
    (a solve holds the GPU lock); never raises."""
    torch = _gpu.torch
    if torch is None:
        return {"ok": False, "reason": "torch_missing", "error": _gpu.TORCH_IMPORT_ERROR}
    if not _gpu.cuda_available():
        return {"ok": False, "reason": "cuda_unavailable",
                "error": "torch.cuda.is_available() is False in the server process"}
    if not _gpu._LOCK.acquire(blocking=False):
        return {"ok": None, "reason": "busy"}
    t0 = time.perf_counter()
    a = b = None
    try:
        a = torch.arange(PROBE_N * PROBE_N, dtype=torch.float32, device="cuda").reshape(PROBE_N, PROBE_N) % 7
        b = a @ a
        got = float(b.sum().item())
        torch.cuda.synchronize()
        a_cpu = a.cpu()
        ref = float((a_cpu @ a_cpu).sum().item())
        free, total = torch.cuda.mem_get_info()
        out: dict[str, Any] = {
            "ok": abs(got - ref) <= 1e-3 * max(1.0, abs(ref)),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "mem_free_bytes": int(free),
            "mem_total_bytes": int(total),
        }
        if not out["ok"]:
            out.update(reason="wrong_result", error=f"device result {got!r} != cpu result {ref!r}")
        return out
    except Exception as exc:  # noqa: BLE001 - every CUDA failure is a finding, not a crash
        return {"ok": False, "reason": "cuda_error", "error": _err(exc)}
    finally:
        a = b = None  # noqa: F841 - drop device tensors before the lock is released
        _gpu._LOCK.release()


def soft_repair() -> list[str]:
    """Free what this process can free without a restart; returns what ran."""
    done = [f"gc.collect={gc.collect()}"]
    torch = _gpu.torch
    if torch is None or not _gpu.cuda_available():
        return done
    if not _gpu._LOCK.acquire(blocking=False):
        return done
    try:
        for name in ("synchronize", "empty_cache", "ipc_collect"):
            try:
                getattr(torch.cuda, name)()
                done.append(name)
            except Exception as exc:  # noqa: BLE001
                done.append(f"{name} failed ({_err(exc)})")
    finally:
        _gpu._LOCK.release()
    return done


def probe_fresh_process(timeout_s: float) -> dict[str, Any]:
    """Run the probe in a brand-new interpreter (no inherited CUDA state)."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _FRESH_PROBE],
            capture_output=True, text=True, timeout=timeout_s, cwd=os.getcwd(),
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"fresh probe timed out after {timeout_s:g} s"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": _err(exc)}
    out: dict[str, Any] = {"ok": False}
    for line in reversed(proc.stdout.strip().splitlines()):
        try:
            out = json.loads(line)
            break
        except ValueError:
            continue
    else:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        out["error"] = f"exit {proc.returncode}: {tail[-1][:300] if tail else 'no output'}"
    out["ok"] = bool(out.get("ok")) and proc.returncode == 0
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return out


# ---------------------------------------------------------------------------
# the watchdog
# ---------------------------------------------------------------------------


class GpuWatchdog:
    """Asyncio task that owns the probe loop and the repair decisions.

    ``status`` values: ``starting``, ``ok``, ``recovered`` (soft repair fixed
    it), ``needs_restart`` (this process is broken, the GPU is fine; restart
    pending or disabled), ``restarting``, ``gpu_unreachable`` (driver / WSL
    level; not repairable from here), ``no_torch``.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        get_worker: Callable[[], Any] = lambda: None,
        restart_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        self.settings = settings
        self.interval_s = float(settings.gpu_watchdog_interval_s)
        self.probe_timeout_s = float(settings.gpu_watchdog_probe_timeout_s)
        self.get_worker = get_worker
        self.restart_fn = restart_fn or _exec_self
        self.status = "starting"
        self.last_check_at: Optional[str] = None
        self.last_ok_at: Optional[str] = None
        self.last_probe: dict[str, Any] = {}
        self.last_fresh_probe: Optional[dict[str, Any]] = None
        self.last_error: Optional[str] = None
        self.consecutive_failures = 0
        self.checks = 0
        self.repairs: list[dict[str, Any]] = []  # newest last, capped
        self._fresh_backoff_s = self.interval_s
        self._next_fresh_at = 0.0
        self._probe_thread: Optional[threading.Thread] = None
        self._restart_wanted_since: Optional[float] = None
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()
        self._check_lock = asyncio.Lock()
        metrics.register_gauge("qopt_gpu_healthy", lambda: 1.0 if self.status in ("ok", "recovered") else 0.0,
                               "1 when the GPU watchdog's last probe succeeded")
        metrics.register_gauge("qopt_gpu_watchdog_consecutive_failures", lambda: float(self.consecutive_failures),
                               "Consecutive failed GPU watchdog checks")

    # -- lifecycle ------------------------------------------------------------

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="qopt-gpu-watchdog")
            log_event("gpu_watchdog_started", interval_s=self.interval_s,
                      self_restart=bool(self.settings.gpu_watchdog_self_restart))

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        delay = float(self.settings.gpu_watchdog_initial_delay_s)
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=delay)
                return
            except asyncio.TimeoutError:
                pass
            try:
                await self.check()
            except Exception as exc:  # noqa: BLE001 - the watchdog must outlive its own bugs
                log_event("gpu_watchdog_error", level="ERROR", error=_err(exc))
            delay = self.interval_s

    # -- one check --------------------------------------------------------------

    async def check(self, *, force_fresh: bool = False) -> dict[str, Any]:
        """Probe, repair if needed, and return the snapshot."""
        async with self._check_lock:
            await self._check(force_fresh)
        return self.snapshot()

    async def _check(self, force_fresh: bool) -> None:
        self.checks += 1
        self.last_check_at = _now_iso()
        if _gpu.torch is None:
            self.status = "no_torch"
            self.last_error = _gpu.TORCH_IMPORT_ERROR
            return

        # A restart is already decided: only wait for the box to go idle.
        if self.status == "needs_restart" and not force_fresh:
            await self._maybe_restart()
            return

        probe = await self._probe_bounded()
        if probe.get("ok") is None:  # a solve holds the GPU: nothing to learn this tick
            return
        self.last_probe = probe
        if probe["ok"]:
            self._mark_ok("ok")
            return

        self.consecutive_failures += 1
        self.last_error = probe.get("error")
        log_event("gpu_watchdog_probe_failed", level="WARNING", reason=probe.get("reason"),
                  error=probe.get("error"), consecutive=self.consecutive_failures)

        # Step 2: soft repair, then look again (not when the probe hung: the
        # stuck thread still owns the lock and the context).
        if probe.get("reason") in ("cuda_error", "wrong_result"):
            actions = await asyncio.to_thread(soft_repair)
            again = await self._probe_bounded()
            if again.get("ok"):
                self.last_probe = again
                self._record_repair("soft_reset", ok=True, detail=", ".join(actions))
                self._mark_ok("recovered")
                return
            self._record_repair("soft_reset", ok=False, detail=", ".join(actions))

        # Step 3: is it this process, or the GPU itself?
        now = time.monotonic()
        if not force_fresh and now < self._next_fresh_at:
            return  # still backing off from a driver-level failure
        fresh = await asyncio.to_thread(probe_fresh_process, float(self.settings.gpu_watchdog_fresh_timeout_s))
        self.last_fresh_probe = fresh
        if fresh.get("ok"):
            self._fresh_backoff_s = self.interval_s
            self._next_fresh_at = 0.0
            self.status = "needs_restart"
            log_event("gpu_watchdog_process_broken", level="ERROR", error=self.last_error,
                      fresh_device=fresh.get("device_name"))
            await self._maybe_restart()
        else:
            self.status = "gpu_unreachable"
            self.last_error = fresh.get("error") or self.last_error
            self._next_fresh_at = now + self._fresh_backoff_s
            log_event("gpu_watchdog_gpu_unreachable", level="ERROR", error=fresh.get("error"),
                      retry_in_s=round(self._fresh_backoff_s))
            self._fresh_backoff_s = min(MAX_BACKOFF_S, self._fresh_backoff_s * 2)

    async def _probe_bounded(self) -> dict[str, Any]:
        """``probe_in_process`` on its own daemon thread, with a timeout.  A
        hung CUDA call cannot be interrupted, so a stuck thread is remembered
        and no second probe is stacked behind it."""
        if self._probe_thread is not None and self._probe_thread.is_alive():
            return {"ok": False, "reason": "hung", "error": "the previous GPU probe is still stuck in a CUDA call"}
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()

        def run() -> None:
            res = probe_in_process()
            try:
                loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(res))
            except RuntimeError:  # the loop closed while the probe was stuck (shutdown)
                pass

        self._probe_thread = threading.Thread(target=run, name="qopt-gpu-probe", daemon=True)
        self._probe_thread.start()
        try:
            return await asyncio.wait_for(asyncio.shield(fut), timeout=self.probe_timeout_s)
        except asyncio.TimeoutError:
            return {"ok": False, "reason": "hung",
                    "error": f"GPU probe did not return within {self.probe_timeout_s:g} s"}

    def _mark_ok(self, status: str) -> None:
        if self.consecutive_failures:
            log_event("gpu_watchdog_healthy_again", after_failures=self.consecutive_failures)
        self.status = status
        self.consecutive_failures = 0
        self.last_error = None
        self.last_ok_at = self.last_check_at
        self._fresh_backoff_s = self.interval_s
        self._next_fresh_at = 0.0

    def _record_repair(self, action: str, *, ok: bool, detail: str = "") -> None:
        self.repairs.append({"at": _now_iso(), "action": action, "ok": ok, "detail": detail})
        del self.repairs[:-20]
        metrics.inc("qopt_gpu_watchdog_repairs_total", 1, {"action": action, "ok": str(ok).lower()},
                    "GPU watchdog repair attempts")
        log_event("gpu_watchdog_repair", level="INFO" if ok else "WARNING", action=action, ok=ok, detail=detail)

    # -- the process restart ---------------------------------------------------

    def _restart_blocker(self) -> Optional[str]:
        if not self.settings.gpu_watchdog_self_restart:
            return "self-restart is disabled (QOPT_GPU_WATCHDOG_SELF_RESTART=false)"
        if self.restart_fn is _exec_self and "pytest" in sys.modules:
            return "running under pytest (would exec the test runner)"
        last = _last_restart_epoch()
        cooldown = float(self.settings.gpu_watchdog_restart_cooldown_s)
        if last is not None and time.time() - last < cooldown:
            return f"last self-restart was {int(time.time() - last)} s ago (cooldown {cooldown:g} s)"
        if self._overdue():
            return None  # a solve stuck in a dead context would block forever
        worker = self.get_worker()
        if worker is not None and getattr(worker, "in_flight", 0):
            return f"{worker.in_flight} job(s) still running"
        probe_stuck = self._probe_thread is not None and self._probe_thread.is_alive()
        if _gpu.lease_is_held() and not probe_stuck:  # a hung probe holds the lock itself
            return "a GPU solve holds the lease"
        return None

    def _overdue(self) -> bool:
        since = self._restart_wanted_since
        return since is not None and time.monotonic() - since >= float(self.settings.gpu_watchdog_restart_max_defer_s)

    async def _maybe_restart(self) -> None:
        if self._restart_wanted_since is None:
            self._restart_wanted_since = time.monotonic()
        blocker = self._restart_blocker()
        if blocker is not None:
            log_event("gpu_watchdog_restart_deferred", level="WARNING", reason=blocker)
            return
        forced = self._overdue()
        self.status = "restarting"
        self._record_repair("process_restart", ok=True,
                            detail=f"{'forced after max defer; ' if forced else ''}CUDA context broken: {self.last_error}")
        worker = self.get_worker()
        if worker is not None and not forced:
            # stop claiming; waits for anything claimed in the meantime.  When
            # forced, a job is stuck in the dead context and would never return:
            # skip the wait, requeue_unfinished re-runs it after the exec.
            await worker.stop()
        os.environ[RESTART_STAMP_ENV] = str(int(time.time()))
        log_event("gpu_watchdog_restarting", level="WARNING", argv=list(getattr(sys, "orig_argv", sys.argv)))
        for handler in __import__("logging").getLogger("qopt").handlers:
            try:
                handler.flush()
            except Exception:  # noqa: BLE001
                pass
        self.restart_fn()

    # -- reporting ------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "healthy": self.status in ("ok", "recovered"),
            "device_at_startup": _gpu.DEVICE_AT_IMPORT,
            "torch_version": _gpu.TORCH_VERSION,
            "interval_s": self.interval_s,
            "checks": self.checks,
            "last_check_at": self.last_check_at,
            "last_ok_at": self.last_ok_at,
            "consecutive_failures": self.consecutive_failures,
            "last_error": self.last_error,
            "last_probe": self.last_probe,
            "last_fresh_probe": self.last_fresh_probe,
            "self_restart": bool(self.settings.gpu_watchdog_self_restart),
            "last_self_restart_at": _epoch_iso(_last_restart_epoch()),
            "repairs": list(self.repairs),
        }


def _last_restart_epoch() -> Optional[float]:
    try:
        return float(os.environ[RESTART_STAMP_ENV])
    except (KeyError, ValueError):
        return None


def _epoch_iso(epoch: Optional[float]) -> Optional[str]:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _exec_self() -> None:
    """Replace this process with a fresh copy of itself: same pid, argv, env, cwd.
    The listening socket is close-on-exec, so the new server can bind again."""
    argv = list(getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv])
    os.execv(sys.executable, argv)


__all__ = ["GpuWatchdog", "probe_fresh_process", "probe_in_process", "soft_repair", "RESTART_STAMP_ENV"]
