"""Background dry runs: ``POST /v1/formulations`` and ``GET /v1/formulations/{id}``.

A dry run that calls the language model (``options.assist``, or a table read
by the formulation engine) can take longer than a proxy allows a request to
stay open -- the dev tunnel in front of this deployment answers 504 after 60
seconds.  This runner takes the same request, answers 202 at once, and runs
exactly the same code (``routes_formulate.run_dry_run``) in the background;
the client polls for the result.  The result body is the one ``POST
/v1/formulate`` would have returned.

Deliberately small:

* **in memory, one process.**  A check is a dry run, not a job: nothing is
  solved or persisted, so a restart loses running and finished checks alike
  (the client runs the check again).  ``run.py`` serves one process.
* **daemon threads fed by a queue**, not an executor: an executor's threads
  are joined at interpreter exit, so a model call hanging on the network
  would hold the port through a restart.
* **tenant-scoped**: another tenant's id is a 404, as is an expired one.
* **bounded**: at most ``per_tenant`` checks running per tenant (429), at
  most ``max_entries`` held (past that the oldest finished one goes first),
  each kept ``ttl_s`` after it finishes.
* **idempotent within a window**: the same body from the same tenant while a
  check is running, or within ``dedup_s`` of it finishing successfully,
  returns that check -- so a client can safely resend a POST the proxy
  dropped.  A failed check is not reused: sending the body again runs it
  again.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from app.errors import FormulationNotFoundError, InternalError, QoptError, RateLimitedError
from app.observability import get_request_id, log_event

_log = logging.getLogger("qopt.formulations")

RUNNING = "running"
DONE = "done"
FAILED = "failed"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def body_key(body: dict[str, Any]) -> str:
    """The dedup key of a request body."""
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class FormulationEntry:
    id: str
    tenant_id: str
    key: str
    status: str
    created_at: str
    created_mono: float
    finished_at: Optional[str] = None
    finished_mono: Optional[float] = None
    result: Optional[dict[str, Any]] = None
    error: Optional[dict[str, Any]] = None

    def view(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "formulation_id": self.id,
            "status": self.status,
            "created_at": self.created_at,
        }
        if self.finished_at is not None:
            out["finished_at"] = self.finished_at
        if self.result is not None:
            out["result"] = self.result
        if self.error is not None:
            out["error"] = self.error
        return out


class FormulationRunner:
    def __init__(
        self,
        *,
        workers: int = 2,
        ttl_s: float = 3600.0,
        max_entries: int = 100,
        per_tenant: int = 2,
        dedup_s: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.workers = max(1, int(workers))
        self.ttl_s = float(ttl_s)
        self.max_entries = max(1, int(max_entries))
        self.per_tenant = max(1, int(per_tenant))
        self.dedup_s = float(dedup_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: dict[str, FormulationEntry] = {}
        self._queue: "queue.Queue[Optional[tuple[FormulationEntry, Callable[[], dict[str, Any]], contextvars.Context]]]" = queue.Queue()
        self._threads: list[threading.Thread] = []
        self._started = False

    # -- lifecycle ------------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
        for i in range(self.workers):
            thread = threading.Thread(target=self._loop, name=f"qopt-formulation-{i}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        """Ask the workers to finish; never waits for a running model call."""
        for _ in self._threads:
            self._queue.put(None)
        self._threads = []
        with self._lock:
            self._started = False

    # -- the API --------------------------------------------------------------

    def submit(self, tenant_id: str, key: str, run: Callable[[], dict[str, Any]]) -> tuple[FormulationEntry, bool]:
        """``(entry, deduplicated)``.  ``run`` returns the dry-run body or
        raises; it runs in a worker thread with the caller's context (so its
        log lines keep the request id)."""
        self.start()
        now = self._clock()
        with self._lock:
            self._purge_locked(now)
            for entry in reversed(list(self._entries.values())):
                if entry.tenant_id != tenant_id or entry.key != key:
                    continue
                # a failed check is not held against a resend: "try again" runs again
                if entry.status == RUNNING or (
                    entry.status == DONE and entry.finished_mono is not None
                    and now - entry.finished_mono <= self.dedup_s
                ):
                    return entry, True
            running = sum(1 for e in self._entries.values() if e.tenant_id == tenant_id and e.status == RUNNING)
            if running >= self.per_tenant:
                raise RateLimitedError(
                    f"{running} checks are already running for this account; wait for one to finish "
                    "and poll GET /v1/formulations/{id}.",
                    retry_after_s=5,
                )
            entry = FormulationEntry(
                id=uuid.uuid4().hex, tenant_id=tenant_id, key=key, status=RUNNING,
                created_at=_utc_now(), created_mono=now,
            )
            self._entries[entry.id] = entry
            self._evict_locked()
        self._queue.put((entry, run, contextvars.copy_context()))
        return entry, False

    def get(self, tenant_id: str, formulation_id: str) -> FormulationEntry:
        with self._lock:
            self._purge_locked(self._clock())
            entry = self._entries.get(str(formulation_id))
            if entry is None or entry.tenant_id != tenant_id:
                raise FormulationNotFoundError(
                    "No formulation check with that id for this account. Checks are kept for "
                    f"{int(self.ttl_s)} seconds after they finish and are lost when the server "
                    "restarts; run the check again.",
                    details={"formulation_id": str(formulation_id)},
                )
            return entry

    # -- internals ------------------------------------------------------------

    def _purge_locked(self, now: float) -> None:
        expired = [
            fid for fid, e in self._entries.items()
            if e.finished_mono is not None and now - e.finished_mono > self.ttl_s
        ]
        for fid in expired:
            del self._entries[fid]

    def _evict_locked(self) -> None:
        """Past the cap, drop the oldest finished checks (never a running one)."""
        while len(self._entries) > self.max_entries:
            oldest = next((fid for fid, e in self._entries.items() if e.status != RUNNING), None)
            if oldest is None:
                return
            del self._entries[oldest]

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            entry, run, ctx = item
            try:
                result = ctx.run(run)
            except QoptError as exc:
                self._finish(entry, error=exc.problem_dict(ctx.run(get_request_id)))
                continue
            except Exception:  # noqa: BLE001 - never lose a worker; the client sees INTERNAL
                _log.exception("formulation check %s failed", entry.id)
                internal = InternalError("An internal error occurred.")
                self._finish(entry, error=internal.problem_dict(ctx.run(get_request_id)))
                continue
            self._finish(entry, result=result)

    def _finish(self, entry: FormulationEntry, *, result: Optional[dict[str, Any]] = None,
                error: Optional[dict[str, Any]] = None) -> None:
        with self._lock:
            entry.status = DONE if error is None else FAILED
            entry.result = result
            entry.error = error
            entry.finished_at = _utc_now()
            entry.finished_mono = self._clock()
        issue_codes = sorted({str(e.get("code")) for e in (error or {}).get("errors") or [] if isinstance(e, dict)})
        log_event("formulation_check_finished", tenant_id=entry.tenant_id, formulation_id=entry.id,
                  status=entry.status, error_code=(error or {}).get("error_code"),
                  issue_codes=issue_codes[:12] or None)


def get_runner(app: Any) -> FormulationRunner:
    """The app's runner, created on first use when the lifespan did not."""
    runner = getattr(app.state, "formulations", None)
    if runner is None:
        settings = app.state.settings
        runner = FormulationRunner(
            workers=int(getattr(settings, "formulation_workers", 2)),
            ttl_s=float(getattr(settings, "formulation_ttl_s", 3600)),
        )
        runner.start()
        app.state.formulations = runner
    return runner


__all__ = ["DONE", "FAILED", "FormulationEntry", "FormulationRunner", "RUNNING", "body_key", "get_runner"]
