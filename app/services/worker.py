"""Asyncio worker (SPEC section 10): N consumer tasks + a ThreadPoolExecutor.

* ``settings.worker_concurrency`` consumer tasks each loop: atomically
  ``claim_next`` (the BEGIN IMMEDIATE seam), run ``pipeline.run_job`` in the
  thread pool, repeat.  An idle consumer waits on an ``asyncio.Event`` that
  ``notify()`` sets on submit, with a 250 ms poll fallback.
* No ProcessPoolExecutor, no multiprocessing (Windows spawn/pickling risk).
* Restart safety happens in ``main.py``'s lifespan (``requeue_unfinished``)
  before ``start()``; ``Worker`` itself is stateless across restarts.
* Retention: when ``settings.retention_days > 0`` a daily tick purges terminal
  jobs older than N days (usage_events are kept for billing).
* Graceful shutdown: consumers stop claiming, in-flight jobs are awaited up
  to ``SHUTDOWN_GRACE_S``, the executor is shut down.
* A job exception never kills the pool: ``run_job`` never raises, and the
  consumer loop guards anyway.
"""

from __future__ import annotations

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from app.config import Settings
from app.observability import log_event
from app.services.pipeline import run_job
from app.store import jobs as jobs_repo

POLL_INTERVAL_S = 0.25
PURGE_INTERVAL_S = 24 * 60 * 60
SHUTDOWN_GRACE_S = 30.0


class Worker:
    """Lifecycle owner for the consumer tasks and the thread pool."""

    def __init__(self, settings: Settings, db_path: Optional[str] = None) -> None:
        self.settings = settings
        self.db_path = db_path if db_path is not None else settings.db_path
        self.concurrency = max(1, int(settings.worker_concurrency))
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._wake: Optional[asyncio.Event] = None
        self._stop: Optional[asyncio.Event] = None
        self._executor: Optional[ThreadPoolExecutor] = None
        self._tasks: list[asyncio.Task] = []
        self._in_flight = 0
        self.jobs_run = 0
        self.running = False

    # -- lifecycle -------------------------------------------------------------

    async def start(self) -> None:
        if self.running:
            return
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self._stop = asyncio.Event()
        self._executor = ThreadPoolExecutor(
            max_workers=self.concurrency, thread_name_prefix="qopt-pipeline"
        )
        self.running = True
        self._tasks = [
            asyncio.create_task(self._consume(i), name=f"qopt-consumer-{i}")
            for i in range(self.concurrency)
        ]
        if int(self.settings.retention_days) > 0:
            self._tasks.append(asyncio.create_task(self._purge_loop(), name="qopt-retention"))
        log_event("worker_started", concurrency=self.concurrency, retention_days=self.settings.retention_days)

    async def stop(self, grace_s: float = SHUTDOWN_GRACE_S) -> None:
        if not self.running:
            return
        self.running = False
        assert self._stop is not None and self._wake is not None
        self._stop.set()
        self._wake.set()
        if self._tasks:
            done, pending = await asyncio.wait(self._tasks, timeout=grace_s)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        self._tasks = []
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        log_event("worker_stopped", jobs_run=self.jobs_run)

    def notify(self) -> None:
        """Wake an idle consumer (called on submit; safe from any thread)."""
        loop, wake = self._loop, self._wake
        if loop is None or wake is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            wake.set()
        else:
            loop.call_soon_threadsafe(wake.set)

    @property
    def in_flight(self) -> int:
        return self._in_flight

    # -- consumers ---------------------------------------------------------------

    async def _consume(self, index: int) -> None:
        assert self._loop is not None and self._wake is not None and self._stop is not None
        while not self._stop.is_set():
            try:
                job = await self._loop.run_in_executor(None, functools.partial(jobs_repo.claim_next, self.db_path))
            except Exception as exc:  # noqa: BLE001 — DB hiccup: back off, keep the pool alive
                log_event("worker_claim_error", level="ERROR", error=f"{type(exc).__name__}: {exc}")
                await self._sleep_or_wake(1.0)
                continue
            if job is None:
                await self._sleep_or_wake(POLL_INTERVAL_S)
                continue
            await self._run(job)

    async def _run(self, job: dict[str, Any]) -> None:
        assert self._loop is not None and self._executor is not None
        job_id = str(job["id"])
        db_path = self.db_path
        settings = self.settings

        def cancel_check() -> bool:
            try:
                row = jobs_repo.get_job(job_id, db_path=db_path)
            except Exception:  # noqa: BLE001
                return False
            return bool(row and row.get("cancel_requested"))

        self._in_flight += 1
        try:
            await self._loop.run_in_executor(
                self._executor,
                functools.partial(run_job, job, settings=settings, db_path=db_path, cancel_check=cancel_check),
            )
        except Exception as exc:  # noqa: BLE001 — run_job never raises; belt and braces
            log_event(
                "worker_job_crashed", level="ERROR", job_id=job_id,
                tenant_id=job.get("tenant_id"), error=f"{type(exc).__name__}: {exc}",
            )
            try:
                jobs_repo.set_error(
                    job_id,
                    {"error_code": "INTERNAL", "detail": "An internal error occurred.", "stage": job.get("stage")},
                    db_path=db_path,
                )
                jobs_repo.transition(job_id, status="failed", db_path=db_path)
            except Exception:  # noqa: BLE001
                pass
        finally:
            self._in_flight -= 1
            self.jobs_run += 1

    async def _sleep_or_wake(self, timeout: float) -> None:
        assert self._wake is not None
        try:
            await asyncio.wait_for(self._wake.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
        self._wake.clear()

    # -- retention ---------------------------------------------------------------

    async def _purge_loop(self) -> None:
        assert self._stop is not None
        while not self._stop.is_set():
            await self._purge_once()
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=PURGE_INTERVAL_S)
            except asyncio.TimeoutError:
                continue

    async def _purge_once(self) -> int:
        days = int(self.settings.retention_days)
        if days <= 0:
            return 0
        try:
            assert self._loop is not None
            deleted = await self._loop.run_in_executor(
                None, functools.partial(jobs_repo.purge_terminal_older_than, days, self.db_path)
            )
        except Exception as exc:  # noqa: BLE001
            log_event("retention_purge_error", level="ERROR", error=f"{type(exc).__name__}: {exc}")
            return 0
        log_event("retention_purge", deleted=int(deleted), retention_days=days)
        return int(deleted)


__all__ = ["Worker", "POLL_INTERVAL_S", "PURGE_INTERVAL_S", "SHUTDOWN_GRACE_S"]
