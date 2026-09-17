"""The GPU lease: exactly one GPU method at a time (SPEC section 7.1; OPERATIONS "GPU solvers").

* A process-wide ``threading.Lock`` behind the ``gpu_lease(backend, job_id)``
  context manager.  Every GPU backend (``sb``; ``qaoa`` on CUDA) acquires it
  before touching torch/CUDA and releases it in ``finally``, so two GPU jobs
  (sb+sb, sb+qaoa, qaoa+qaoa) never overlap.  CPU backends (exact, annealer,
  tabu) and the postprocess classical baseline are NOT gated and keep running
  in parallel on the worker's ThreadPoolExecutor.  A job waiting for the
  lease does hold its worker-pool slot while it waits (documented in
  OPERATIONS); the wait is cancellable through ``cancel_check``.
* The solver's ``time_limit_s`` clock starts when the lease is ACQUIRED, not
  when the job was claimed.  The wait is recorded separately
  (``GpuLease.wait_ms`` -> ``params_used["gpu_queue_wait_ms"]``) and logged as
  ``gpu_lease_acquired``.  Waits longer than ``settings.gpu_lease_max_wait_s``
  raise SOLVER_TIMEOUT with a customer-readable "GPU queue was full" message.
* On release: the finished frames of any in-flight exception are cleared (so
  a failed solve's tensors are not pinned by its traceback),
  ``torch.cuda.synchronize()``, the tensors tracked in ``GpuLease.keep`` are
  dropped, ``torch.cuda.empty_cache()`` -- so the next method starts on a
  clean device.  The lock itself is released unconditionally.
* Seeds: ``torch.manual_seed(seed)`` and ``torch.cuda.manual_seed_all(seed)``
  are set inside the lease.  Same-seed reproducibility is guaranteed on the
  same GPU model (and torch version); it is NOT guaranteed across GPU models,
  whose kernels may reduce in a different order.
* The lock is unordered (``threading.Lock`` gives no FIFO guarantee); with
  the default worker_concurrency of 2 there is at most one waiter.

torch is optional at import: when it is missing ``DEVICE_AT_IMPORT`` is
``"cpu"`` and the GPU backends raise a clean SOLVER_ERROR (``require_torch``).
``cuda_available()`` re-asks torch on every call so a device that disappears
(or a test that monkeypatches ``torch.cuda.is_available``) is honoured at
solve time; ``DEVICE_AT_IMPORT`` is the import-time answer the catalog shows.
On a deployment without a CUDA device the torch CPU fallback of ``sb`` still
runs under this lease (two torch CPU runs would oversubscribe every core and
make the budget pilot meaningless); the wait is then reported in the same
field and the message says so.
"""

from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

from app.config import get_settings
from app.errors import SolverError, SolverTimeoutError
from app.observability import log_event

try:  # torch is a pinned dependency, but a broken CUDA install must not sink the app
    import torch

    TORCH_VERSION: Optional[str] = str(torch.__version__)
    TORCH_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # noqa: BLE001 - ImportError or a DLL load failure
    torch = None  # type: ignore[assignment]
    TORCH_VERSION = None
    TORCH_IMPORT_ERROR = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"


def torch_available() -> bool:
    return torch is not None


def cuda_available() -> bool:
    """A fresh ``torch.cuda.is_available()`` on every call (never cached)."""
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


#: The device GPU backends will use on THIS machine, resolved at import.
DEVICE_AT_IMPORT: str = "cuda" if cuda_available() else "cpu"


def gpu_name() -> Optional[str]:
    if not cuda_available():
        return None
    try:
        return str(torch.cuda.get_device_name(0))
    except Exception:  # noqa: BLE001
        return None


def cuda_mem_info() -> Optional[tuple[int, int]]:
    """(free_bytes, total_bytes) of device 0, or None without CUDA.

    Signature used (verbatim, torch 2.5.1):
        torch.cuda.mem_get_info(device: Union[torch.device, str, int, None] = None) -> Tuple[int, int]
    """
    if not cuda_available():
        return None
    try:
        free, total = torch.cuda.mem_get_info()
        return int(free), int(total)
    except Exception:  # noqa: BLE001
        return None


def require_torch(backend: str) -> None:
    if torch is None:
        raise SolverError(
            f"Solver '{backend}' needs the torch library, which is not installed or failed "
            "to load on this deployment. Use solver 'annealer' or 'tabu', or ask the "
            "operator to install torch (see requirements.txt).",
            stage="solving",
            details={"backend": backend, "reason": TORCH_IMPORT_ERROR or "torch not importable"},
        )


# ---------------------------------------------------------------------------
# the lease
# ---------------------------------------------------------------------------

_LOCK = threading.Lock()
#: Observers called as fn(event, lease) with event in {"acquired", "released"};
#: used by tests to prove the intervals never overlap.
_HOOKS: list[Callable[[str, "GpuLease"], None]] = []
#: The wait is sliced so a cancellation is noticed within this many seconds.
ACQUIRE_SLICE_S = 0.25


class GpuLeaseCancelled(Exception):
    """The job was cancelled while it waited for the lease (the pipeline maps
    this to the job's ``cancelled`` status; it never reaches a customer as an error)."""


def add_hook(fn: Callable[[str, "GpuLease"], None]) -> None:
    _HOOKS.append(fn)


def remove_hook(fn: Callable[[str, "GpuLease"], None]) -> None:
    if fn in _HOOKS:
        _HOOKS.remove(fn)


def _notify(event: str, lease: "GpuLease") -> None:
    for fn in list(_HOOKS):
        try:
            fn(event, lease)
        except Exception:  # noqa: BLE001 - an observer must never break a solve
            pass


def lease_is_held() -> bool:
    return _LOCK.locked()


#: Frames of a suspended generator / coroutine: ``frame.clear()`` FINALIZES those
#: rather than merely dropping locals (it throws GeneratorExit into them), which
#: would run a live generator's cleanup at an arbitrary point.  They are skipped.
_GENERATOR_FLAGS = 0x20 | 0x80 | 0x100  # CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR


def release_exception_frames(exc: Optional[BaseException]) -> int:
    """Clear the FINISHED frames referenced by an exception's traceback chain
    (``__cause__`` / ``__context__`` included) so the locals of a failed solve
    -- device tensors above all -- are dropped before ``empty_cache()`` instead
    of living on with the exception until the job runner has logged it.

    Only the exception that actually propagated out of the solve is passed in
    (never ``sys.exc_info()``, which on the success path is whatever exception
    some *caller* happens to be handling).  Frames still executing raise
    RuntimeError on clear() and are skipped, as are suspended generator and
    coroutine frames.  Returns the number of frames cleared."""
    cleared = 0
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        tb = exc.__traceback__
        while tb is not None:
            frame = tb.tb_frame
            if not (frame.f_code.co_flags & _GENERATOR_FLAGS):
                try:
                    frame.clear()
                    cleared += 1
                except RuntimeError:  # frame still executing
                    pass
            tb = tb.tb_next
        exc = exc.__cause__ if exc.__cause__ is not None else exc.__context__
    return cleared


@dataclass
class GpuLease:
    """What a GPU backend gets inside ``with gpu_lease(...) as lease``."""

    backend: str
    job_id: Optional[str]
    device: str  # "cuda" | "cpu" (CPU fallback still runs under the lease)
    gpu_name: Optional[str]
    wait_ms: int  # time spent waiting for the lock
    acquired_at: float  # perf_counter at acquisition: the solver clock starts HERE
    seed: Optional[int] = None
    torch_version: Optional[str] = TORCH_VERSION
    released_at: Optional[float] = None
    #: tensors to drop at release (before empty_cache)
    keep: list[Any] = field(default_factory=list)

    def elapsed_s(self) -> float:
        return time.perf_counter() - self.acquired_at

    def describe(self) -> dict[str, Any]:
        """The params_used keys every GPU backend records."""
        return {
            "device": self.device,
            "device_name": self.gpu_name if self.device == "cuda" else "cpu",
            "torch_version": self.torch_version,
            "gpu_queue_wait_ms": int(self.wait_ms),
            "exclusive_gpu": self.device == "cuda",
        }


def _wait_cap(max_wait_s: Optional[float]) -> float:
    """The configured cap, made finite and non-negative (settings validates the
    range; this is the belt and braces for a value handed in directly)."""
    raw = get_settings().gpu_lease_max_wait_s if max_wait_s is None else max_wait_s
    try:
        cap = float(raw)
    except (TypeError, ValueError):
        cap = 300.0
    if not math.isfinite(cap) or cap < 0.0:
        cap = 0.0 if cap < 0.0 else float(threading.TIMEOUT_MAX)
    return min(cap, float(threading.TIMEOUT_MAX))


def _acquire(wait_cap: float, cancel_check: Optional[Callable[[], bool]], backend: str, job_id: Optional[str]) -> bool:
    """Wait for the lock in ACQUIRE_SLICE_S slices, checking cancellation between
    slices; returns whether it was acquired within wait_cap."""
    deadline = time.perf_counter() + wait_cap
    while True:
        if cancel_check is not None and cancel_check():
            raise GpuLeaseCancelled(f"job {job_id or '?'} was cancelled while waiting for the GPU lease ({backend})")
        remaining = deadline - time.perf_counter()
        if remaining <= 0.0:
            return _LOCK.acquire(blocking=False)
        if _LOCK.acquire(timeout=min(ACQUIRE_SLICE_S, remaining)):
            return True


@contextmanager
def gpu_lease(
    backend: str,
    job_id: Optional[str] = None,
    *,
    seed: Optional[int] = None,
    max_wait_s: Optional[float] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Iterator[GpuLease]:
    """Acquire exclusive use of the GPU for one solve (see the module docstring)."""
    wait_cap = _wait_cap(max_wait_s)
    device = "cuda" if cuda_available() else "cpu"  # decided before waiting
    t0 = time.perf_counter()
    if not _acquire(wait_cap, cancel_check, backend, job_id):
        wait_ms = int((time.perf_counter() - t0) * 1000)
        what = "exclusive use of the GPU" if device == "cuda" else "the shared torch solver slot (this deployment has no CUDA device)"
        raise SolverTimeoutError(
            f"The GPU queue was full: solver '{backend}' waited {wait_cap:g} s for {what} "
            "and no slot freed up, so the solve was not started. Retry later, or use a CPU "
            "solver ('annealer' or 'tabu').",
            stage="solving",
            details={
                "backend": backend,
                "gpu_queue_wait_ms": wait_ms,
                "gpu_lease_max_wait_s": wait_cap,
                "device": device,
                "suggested_solver": "tabu",
            },
        )
    # The lock is HELD from here on: the try whose finally releases it must be the
    # very next statement, so an asynchronous exception (KeyboardInterrupt, a signal
    # handler) cannot land in an unguarded window and leak the lock for the process.
    lease: Optional[GpuLease] = None
    announced = False
    failure: Optional[BaseException] = None
    try:
        wait_ms = int((time.perf_counter() - t0) * 1000)
        lease = GpuLease(
            backend=backend,
            job_id=job_id,
            device=device,
            gpu_name=gpu_name() if device == "cuda" else None,
            wait_ms=wait_ms,
            acquired_at=time.perf_counter(),
            seed=seed,
        )
        log_event(
            "gpu_lease_acquired", job_id=job_id, stage="solving", backend=backend,
            wait_ms=wait_ms, device=device, gpu_name=lease.gpu_name,
        )
        _notify("acquired", lease)
        announced = True
        if torch is not None and seed is not None:
            torch.manual_seed(int(seed))
            if device == "cuda":
                torch.cuda.manual_seed_all(int(seed))
        yield lease
    except BaseException as exc:  # noqa: BLE001 - recorded, re-raised untouched
        failure = exc
        raise
    finally:
        held_ms: Optional[int] = None
        try:
            # only the exception that propagated through THIS frame, never a
            # caller's still-live one (sys.exc_info() would give us that)
            release_exception_frames(failure)
            if lease is not None:
                lease.keep.clear()
            if device == "cuda" and torch is not None:
                try:
                    torch.cuda.synchronize()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
            if lease is not None:
                lease.released_at = time.perf_counter()
                held_ms = int((lease.released_at - lease.acquired_at) * 1000)
                if announced:  # never a "released" without its "acquired"
                    _notify("released", lease)
            try:  # logged BEFORE the unlock, so the log can never show two holders
                log_event(
                    "gpu_lease_released", job_id=job_id, stage="solving", backend=backend,
                    held_ms=held_ms, device=device,
                )
            except Exception:  # noqa: BLE001
                pass
        finally:
            _LOCK.release()  # unconditional: a leaked lock would silence the GPU for the process


__all__ = [
    "ACQUIRE_SLICE_S",
    "DEVICE_AT_IMPORT",
    "TORCH_VERSION",
    "GpuLease",
    "GpuLeaseCancelled",
    "add_hook",
    "cuda_available",
    "cuda_mem_info",
    "gpu_lease",
    "gpu_name",
    "lease_is_held",
    "release_exception_frames",
    "remove_hook",
    "require_torch",
    "torch",
    "torch_available",
]
