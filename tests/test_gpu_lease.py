"""The GPU lease (app/solvers/_gpu.py): exactly one GPU method at a time.

* two threads calling GPU backends concurrently -> the lease intervals never
  overlap (recorded through the lease hooks, enter/exit timestamps);
* a CPU backend running at the same time is NOT delayed by a held lease;
* the solver clock starts at lease acquisition, the wait is recorded separately;
* waiting longer than settings.gpu_lease_max_wait_s is SOLVER_TIMEOUT with a
  customer-readable "GPU queue" message;
* the postprocess classical baseline never imports torch (it is the honesty
  reference and must never contend with, or be measured on, the GPU);
* seeds are set inside the lease;
* the GPU-classical row (pt) contends for the same lease as the quantum-inspired
  rows: pt+sb never overlap, the queue wait is recorded on both.

Everything here runs with or without a CUDA device (the lease also serialises
the CPU fallback of the GPU backends); the few CUDA-only assertions are skipped
when no device is present so `pytest -q` stays green on CI.
"""

from __future__ import annotations

import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import dimod
import pytest

from app.config import get_settings
from app.errors import ProblemTooLargeForTierError, SolverError, SolverTimeoutError
from app.solvers import (
    AnnealerBackend,
    ExactBackend,
    PtBackend,
    SbBackend,
    SolveParams,
    TabuBackend,
)
from app.solvers import _gpu

ROOT = Path(__file__).resolve().parents[1]
HAS_CUDA = _gpu.cuda_available()
gpu_only = pytest.mark.skipif(not HAS_CUDA, reason="no CUDA device on this machine")


def ring_bqm(n: int = 6) -> dimod.BinaryQuadraticModel:
    linear = {f"x{i}": 0.0 for i in range(n)}
    quadratic: dict[tuple[str, str], float] = {}
    for i in range(n):
        j = (i + 1) % n
        linear[f"x{i}"] -= 1.0
        linear[f"x{j}"] -= 1.0
        quadratic[(f"x{i}", f"x{j}")] = 2.0
    return dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.BINARY)


def random_bqm(n: int, density: float, seed: int = 1) -> dimod.BinaryQuadraticModel:
    rng = random.Random(seed)
    linear = {f"v{i}": rng.uniform(-1, 1) for i in range(n)}
    quadratic = {
        (f"v{i}", f"v{j}"): rng.uniform(-1, 1)
        for i in range(n)
        for j in range(i + 1, n)
        if rng.random() < density
    }
    return dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.BINARY)


class _Recorder:
    """Collects (event, backend, job_id, perf_counter) from the lease hooks."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str, str | None, float]] = []
        self._lock = threading.Lock()

    def __call__(self, event: str, lease: _gpu.GpuLease) -> None:
        with self._lock:
            self.events.append((event, lease.backend, lease.job_id, time.perf_counter()))

    def intervals(self) -> list[tuple[str | None, float, float]]:
        opened: dict[str | None, float] = {}
        out: list[tuple[str | None, float, float]] = []
        for event, _backend, job_id, t in self.events:
            if event == "acquired":
                opened[job_id] = t
            elif event == "released":
                out.append((job_id, opened.pop(job_id), t))
        return out


@pytest.fixture
def recorder():
    rec = _Recorder()
    _gpu.add_hook(rec)
    try:
        yield rec
    finally:
        _gpu.remove_hook(rec)


@pytest.fixture
def held_lease():
    """A background thread holding the lease for ``hold_s`` seconds."""
    holders: list[threading.Thread] = []
    started = threading.Event()

    def hold(hold_s: float, job_id: str = "holder") -> threading.Thread:
        def run() -> None:
            with _gpu.gpu_lease("holder", job_id, max_wait_s=30.0):
                started.set()
                time.sleep(hold_s)

        t = threading.Thread(target=run, name="qopt-test-holder", daemon=True)
        t.start()
        assert started.wait(10.0), "the holder never acquired the lease"
        holders.append(t)
        return t

    yield hold
    for t in holders:
        t.join(30.0)


# ---------------------------------------------------------------------------
# one GPU method at a time
# ---------------------------------------------------------------------------


def test_two_gpu_solves_in_parallel_never_overlap(recorder):
    bqm = random_bqm(80, 0.3, seed=5)
    results: dict[str, object] = {}
    errors: list[BaseException] = []

    def work(job_id: str, seed: int) -> None:
        try:
            results[job_id] = SbBackend().solve(
                bqm,
                SolveParams(seed=seed, job_id=job_id, num_reads=256, sb_num_steps=1500, time_limit_s=120.0),
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(f"job-{i}", i)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(300.0)
    assert not errors, errors
    assert set(results) == {"job-0", "job-1"}

    spans = sorted(recorder.intervals(), key=lambda s: s[1])
    assert len(spans) == 2
    (_, a0, a1), (_, b0, b1) = spans
    assert a1 <= b0, f"lease intervals overlap: {spans}"
    # each result knows how long it queued, and the run clock excludes the queue
    waits = {job: results[job].gpu_queue_wait_ms for job in results}
    assert all(isinstance(w, int) and w >= 0 for w in waits.values())
    second = max(results, key=lambda j: waits[j])
    assert waits[second] >= int((a1 - a0) * 1000) - 50  # it waited for the first to finish
    for job, res in results.items():
        assert res.params_used["gpu_queue_wait_ms"] == res.gpu_queue_wait_ms
        assert res.params_used["exclusive_gpu"] is (res.device == "cuda")
        assert res.wall_ms <= int((b1 - a0) * 1000) + 50


def test_sb_and_qaoa_share_the_same_lease(recorder):
    """The lock is process-wide, not per backend: sb+qaoa never overlap either."""
    from app.solvers import QaoaBackend

    errors: list[BaseException] = []

    def run_sb() -> None:
        try:
            SbBackend().solve(random_bqm(60, 0.3, seed=2), SolveParams(seed=1, job_id="sb", num_reads=128, sb_num_steps=1500))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def run_qaoa() -> None:
        try:
            QaoaBackend().solve(ring_bqm(8), SolveParams(seed=1, job_id="qaoa", shots=256, qaoa_reps=1))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run_sb), threading.Thread(target=run_qaoa)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(300.0)
    assert not errors, errors
    spans = sorted(recorder.intervals(), key=lambda s: s[1])
    # the qaoa Aer path (no CUDA) does not take the lease; whatever was leased must not overlap
    for (_, s0, s1), (_, t0, _t1) in zip(spans, spans[1:]):
        assert s1 <= t0, spans


def test_pt_and_sb_never_overlap_on_the_lease(recorder):
    """Parallel tempering is classical but runs on the GPU, so it queues on the
    very same lease as sb: the two intervals never overlap and each result
    records the wait it spent in the queue."""
    bqm = random_bqm(80, 0.3, seed=5)
    results: dict[str, object] = {}
    errors: list[BaseException] = []

    def run_pt() -> None:
        try:
            results["pt"] = PtBackend().solve(
                bqm, SolveParams(seed=1, job_id="pt", pt_replicas=8, pt_sweeps=4000, time_limit_s=120.0)
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def run_sb() -> None:
        try:
            results["sb"] = SbBackend().solve(
                bqm, SolveParams(seed=2, job_id="sb", num_reads=256, sb_num_steps=1500, time_limit_s=120.0)
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run_pt), threading.Thread(target=run_sb)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(300.0)
    assert not errors, errors
    assert set(results) == {"pt", "sb"}
    spans = sorted(recorder.intervals(), key=lambda s: s[1])
    assert [job for job, *_ in spans] in (["pt", "sb"], ["sb", "pt"])
    (first, a0, a1), (second, b0, _b1) = spans
    assert a1 <= b0, f"lease intervals overlap: {spans}"
    for res in results.values():
        assert isinstance(res.gpu_queue_wait_ms, int) and res.gpu_queue_wait_ms >= 0
        assert res.params_used["gpu_queue_wait_ms"] == res.gpu_queue_wait_ms
        assert res.params_used["exclusive_gpu"] is (res.device == "cuda")
    assert results[second].gpu_queue_wait_ms >= int((a1 - a0) * 1000) - 50  # it waited for the first
    assert results["pt"].params_used["budget_capped"] is False  # the wait was not charged to its budget
    assert PtBackend.solver_class == "classical" and PtBackend.device == SbBackend.device


def test_pt_solver_clock_starts_at_lease_acquisition(held_lease):
    """The same rule as sb: with the lease held for 0.8 s and a 0.6 s budget the
    queued pt solve still succeeds, and the wait is reported separately."""
    held_lease(0.8)
    res = PtBackend().solve(
        ring_bqm(6), SolveParams(seed=3, job_id="queued-pt", pt_replicas=2, pt_sweeps=200, time_limit_s=0.6)
    )
    assert res.best_energy == -6.0
    assert res.gpu_queue_wait_ms >= 500
    assert res.params_used["gpu_queue_wait_ms"] == res.gpu_queue_wait_ms
    assert res.wall_ms < 600 and res.params_used["budget_capped"] is False
    assert not _gpu.lease_is_held()


def test_cpu_backends_are_not_gated_by_a_held_lease(held_lease):
    held_lease(1.5)
    assert _gpu.lease_is_held()
    bqm = ring_bqm(6)
    t0 = time.perf_counter()
    exact = ExactBackend().solve(bqm, SolveParams(seed=1))
    annealer = AnnealerBackend().solve(bqm, SolveParams(seed=1))
    tabu = TabuBackend().solve(bqm, SolveParams(seed=1, num_reads=2))
    elapsed = time.perf_counter() - t0
    assert _gpu.lease_is_held(), "the CPU solves must finish while the GPU lease is still held"
    assert elapsed < 1.4
    assert exact.best_energy == annealer.best_energy == tabu.best_energy == -6.0
    assert (exact.device, annealer.device, tabu.device) == ("cpu", "cpu", "cpu")
    assert exact.gpu_queue_wait_ms is None and annealer.gpu_queue_wait_ms is None


def test_solver_clock_starts_at_lease_acquisition(held_lease):
    """A queued GPU solve is not charged for its wait: with the lease held for
    0.8 s and a 0.6 s budget the solve still succeeds, and the wait is reported."""
    held_lease(0.8)
    res = SbBackend().solve(
        ring_bqm(6), SolveParams(seed=3, job_id="queued", num_reads=32, sb_num_steps=100, time_limit_s=0.6)
    )
    assert res.best_energy == -6.0
    assert res.gpu_queue_wait_ms >= 500
    assert res.params_used["gpu_queue_wait_ms"] == res.gpu_queue_wait_ms
    assert res.wall_ms < 600
    assert not _gpu.lease_is_held()


def test_lease_wait_cap_is_a_customer_readable_timeout(held_lease):
    held_lease(1.0)
    t0 = time.perf_counter()
    with pytest.raises(SolverTimeoutError) as info:
        with _gpu.gpu_lease("sb", "impatient", max_wait_s=0.1):
            pass
    assert time.perf_counter() - t0 < 0.9
    err = info.value
    assert err.error_code == "SOLVER_TIMEOUT" and err.stage == "solving"
    assert "GPU queue" in err.detail and "sb" in err.detail and "tabu" in err.detail
    assert err.details["backend"] == "sb" and err.details["gpu_lease_max_wait_s"] == 0.1
    assert err.details["gpu_queue_wait_ms"] >= 90 and err.details["suggested_solver"] == "tabu"
    assert "Traceback" not in err.detail


def test_lease_wait_cap_comes_from_settings(held_lease, monkeypatch):
    monkeypatch.setenv("QOPT_GPU_LEASE_MAX_WAIT_S", "0.1")
    get_settings.cache_clear()
    assert get_settings().gpu_lease_max_wait_s == 0.1
    held_lease(1.0)
    with pytest.raises(SolverTimeoutError) as info:
        SbBackend().solve(ring_bqm(6), SolveParams(seed=1, job_id="capped"))
    assert "GPU queue was full" in info.value.detail
    assert get_settings().gpu_lease_max_wait_s == 0.1  # default is 300 s


def test_default_lease_wait_cap_is_300_s():
    assert get_settings().gpu_lease_max_wait_s == 300.0


def test_lease_logs_the_wait_and_releases_on_error(monkeypatch, recorder):
    lines: list[dict] = []
    monkeypatch.setattr(_gpu, "log_event", lambda event, **kw: lines.append({"event": event, **kw}) or "")
    with pytest.raises(RuntimeError):
        with _gpu.gpu_lease("sb", "boom", seed=11):
            raise RuntimeError("kernel exploded")
    assert not _gpu.lease_is_held()
    events = [ln["event"] for ln in lines]
    assert events == ["gpu_lease_acquired", "gpu_lease_released"]
    assert lines[0]["job_id"] == "boom" and lines[0]["backend"] == "sb"
    assert isinstance(lines[0]["wait_ms"], int) and lines[0]["wait_ms"] >= 0
    assert lines[0]["device"] in ("cpu", "cuda") and lines[1]["held_ms"] >= 0
    assert [e for e, *_ in recorder.events] == ["acquired", "released"]


def test_seed_is_set_inside_the_lease():
    if _gpu.torch is None:
        pytest.skip("torch not installed")
    with _gpu.gpu_lease("sb", "seeded", seed=1234) as lease:
        assert lease.seed == 1234
        assert _gpu.torch.initial_seed() == 1234
    with _gpu.gpu_lease("sb", "seeded", seed=99):
        assert _gpu.torch.initial_seed() == 99


def test_lease_describe_records_torch_and_device():
    with _gpu.gpu_lease("qaoa", "desc", seed=1) as lease:
        d = lease.describe()
    assert set(d) == {"device", "device_name", "torch_version", "gpu_queue_wait_ms", "exclusive_gpu"}
    assert d["device"] == ("cuda" if HAS_CUDA else "cpu")
    assert d["exclusive_gpu"] is HAS_CUDA
    assert d["torch_version"] == _gpu.TORCH_VERSION
    if HAS_CUDA:
        assert d["device_name"] == _gpu.gpu_name() and d["device_name"]
    else:
        assert d["device_name"] == "cpu"


def test_lease_is_released_even_when_logging_fails(monkeypatch):
    """Everything after the lock is taken runs inside the release guard: a log
    sink that raises cannot leak the lock (a leaked lock would silence the GPU
    for the life of the process)."""

    def broken(*args, **kwargs):
        raise RuntimeError("log sink down")

    monkeypatch.setattr(_gpu, "log_event", broken)
    with pytest.raises(RuntimeError, match="log sink down"):
        with _gpu.gpu_lease("sb", "log-fail"):
            pass
    assert not _gpu.lease_is_held()
    monkeypatch.undo()
    with _gpu.gpu_lease("sb", "after"):
        assert _gpu.lease_is_held()
    assert not _gpu.lease_is_held()


def test_cancel_check_aborts_the_wait_promptly(held_lease):
    """A cancelled job does not sit in the GPU queue for gpu_lease_max_wait_s:
    the wait polls cancel_check between short acquire slices."""
    held_lease(1.5)
    t0 = time.perf_counter()
    with pytest.raises(_gpu.GpuLeaseCancelled):
        with _gpu.gpu_lease("sb", "cancelled", cancel_check=lambda: True):
            pass
    assert time.perf_counter() - t0 < 0.6
    # through a backend: SolveParams.cancel_check reaches the lease unchanged
    t0 = time.perf_counter()
    with pytest.raises(_gpu.GpuLeaseCancelled):
        SbBackend().solve(ring_bqm(6), SolveParams(seed=1, cancel_check=lambda: True))
    assert time.perf_counter() - t0 < 0.6
    assert _gpu.lease_is_held()  # the holder still owns it; nothing was taken from it
    # a cancel that arrives DURING the wait is noticed within a slice
    flag = {"cancel": False}
    threading.Timer(0.3, lambda: flag.__setitem__("cancel", True)).start()
    t0 = time.perf_counter()
    with pytest.raises(_gpu.GpuLeaseCancelled):
        with _gpu.gpu_lease("qaoa", "late-cancel", cancel_check=lambda: flag["cancel"]):
            pass
    assert 0.25 <= time.perf_counter() - t0 < 1.0


def test_a_job_cancelled_in_the_gpu_queue_ends_as_cancelled(client, tenants, settings, held_lease):
    """End to end through the API and the worker: a job blocked in the GPU queue
    that the customer cancels ends as `cancelled` within a second, without
    waiting for the lease holder (the wait polls the job's cancel flag)."""
    from app.store import jobs as jobs_repo
    from app.templates.registry import get_demo_data
    from tests.conftest import OBJECTIVE_TEXT, auth, wait_for_job

    held_lease(4.0, "holder")
    key = tenants["a"]["api_key"]
    payload = {
        "problem_type": "maxcut",
        "problem_text": OBJECTIVE_TEXT["maxcut"],
        "data": get_demo_data("maxcut"),
        "options": {"solver": "sb", "seed": 1, "time_limit_s": 10},
    }
    r = client.post("/v1/jobs", json=payload, headers=auth(key))
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    deadline = time.monotonic() + 15.0
    row: dict = {}
    while time.monotonic() < deadline:
        row = client.get(f"/v1/jobs/{job_id}", headers=auth(key)).json()
        if row["status"] in ("solving", "succeeded", "failed", "cancelled"):
            break
        time.sleep(0.05)
    assert row["status"] == "solving", row  # queued behind the holder inside the solving stage
    assert _gpu.lease_is_held()
    t0 = time.perf_counter()
    assert jobs_repo.cancel_if_queued(job_id, db_path=settings.db_path) is False  # running: flag set
    final = wait_for_job(client, key, job_id, timeout_s=5.0)
    assert final["status"] == "cancelled", final
    assert time.perf_counter() - t0 < 2.0
    assert _gpu.lease_is_held()  # the holder never gave it up: the job left the queue, not the lease


def test_gpu_lease_max_wait_must_be_finite():
    from pydantic import ValidationError

    from app.config import Settings

    for bad in (float("inf"), float("nan"), -1.0, 1e9):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, gpu_lease_max_wait_s=bad)
    assert Settings(_env_file=None, gpu_lease_max_wait_s=0).gpu_lease_max_wait_s == 0.0
    # a raw value handed to the lease directly is clamped, never passed to the lock as inf/nan
    for raw in (float("inf"), float("nan"), -5.0):
        with _gpu.gpu_lease("sb", "clamp", max_wait_s=raw):
            assert _gpu.lease_is_held()
        assert not _gpu.lease_is_held()


def test_release_exception_frames_drops_finished_frame_locals():
    """A failed solve's traceback must not keep its locals (device tensors)
    alive while the lease cleans the device."""
    import weakref

    class Big:
        pass

    refs: list = []

    def inner() -> None:
        big = Big()
        refs.append(weakref.ref(big))
        raise ValueError("boom")

    try:
        inner()
    except ValueError as exc:
        assert refs[0]() is not None  # pinned by the traceback's frame
        cleared = _gpu.release_exception_frames(exc)
        assert cleared >= 1
        assert refs[0]() is None  # the finished frame was cleared, the local is gone
    # a chained cause is walked too
    refs.clear()
    try:
        try:
            inner()
        except ValueError as cause:
            raise RuntimeError("wrapped") from cause
    except RuntimeError as exc:
        assert refs[0]() is not None
        _gpu.release_exception_frames(exc)
        assert refs[0]() is None
    assert _gpu.release_exception_frames(None) == 0


# ---------------------------------------------------------------------------
# the baseline stays CPU-only
# ---------------------------------------------------------------------------


def test_postprocess_baseline_never_imports_torch():
    source = (ROOT / "app" / "postprocess" / "baseline.py").read_text(encoding="utf-8")
    assert "torch" not in source
    code = (
        "import sys; import app.postprocess.baseline; import app.postprocess; "
        "print('torch' in sys.modules, 'app.solvers' in sys.modules)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=180
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.split() == ["False", "False"]


def test_no_cpu_backend_touches_the_lease(recorder):
    bqm = ring_bqm(6)
    ExactBackend().solve(bqm, SolveParams(seed=1))
    AnnealerBackend().solve(bqm, SolveParams(seed=1))
    TabuBackend().solve(bqm, SolveParams(seed=1, num_reads=2))
    assert recorder.events == []


# ---------------------------------------------------------------------------
# CUDA-only checks
# ---------------------------------------------------------------------------


@gpu_only
def test_release_leaves_a_clean_device():
    torch = _gpu.torch
    bqm = random_bqm(300, 0.1, seed=3)
    SbBackend().solve(bqm, SolveParams(seed=1, num_reads=512))  # warm-up: cuBLAS keeps a workspace
    allocated_before = torch.cuda.memory_allocated()
    free_before = torch.cuda.mem_get_info()[0]
    res = SbBackend().solve(bqm, SolveParams(seed=1, num_reads=512))
    assert res.device == "cuda" and res.gpu_name
    # nothing of ours is left allocated (the persistent cuBLAS workspace is the baseline)
    assert torch.cuda.memory_allocated() <= allocated_before + 2**20
    free_after = torch.cuda.mem_get_info()[0]
    assert free_after >= free_before - 64 * 2**20  # empty_cache() returned the blocks


def _clean_baseline(torch) -> int:
    """memory_allocated after one warm-up solve per GPU backend (cuBLAS keeps a
    persistent workspace that no release can return)."""
    from app.solvers import QaoaBackend

    SbBackend().solve(ring_bqm(6), SolveParams(seed=1, num_reads=64))
    PtBackend().solve(ring_bqm(6), SolveParams(seed=1, pt_replicas=2, pt_sweeps=200))
    QaoaBackend().solve(ring_bqm(6), SolveParams(seed=1, shots=64, qaoa_reps=1))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return int(torch.cuda.memory_allocated())


@gpu_only
def test_failed_sb_solves_leave_a_clean_device(monkeypatch):
    """The device is clean at release on the FAILURE paths too (deadline hit,
    library error): the next job's memory guard must not read a stale figure."""
    from app.solvers import sb as sb_mod

    torch = _gpu.torch
    base = _clean_baseline(torch)
    at_release: list[int] = []

    def probe(event, lease):
        if event == "released":
            at_release.append(int(torch.cuda.memory_allocated()))

    _gpu.add_hook(probe)
    try:
        bqm = random_bqm(400, 0.2, seed=3)  # W = 401^2 x 4 B, plus 512 x 401 x 4 B x 2
        monkeypatch.setattr(sb_mod, "run_dynamics", lambda *a, **k: 0)  # the deadline path
        with pytest.raises(SolverTimeoutError) as info:
            SbBackend().solve(bqm, SolveParams(seed=1, num_reads=512))
        assert info.value.details["num_steps_completed"] == 0

        def boom(*args, **kwargs):
            raise RuntimeError("CUDA error: device-side assert triggered")

        monkeypatch.setattr(sb_mod, "run_dynamics", boom)  # the library-error path
        with pytest.raises(SolverError) as info:
            SbBackend().solve(bqm, SolveParams(seed=1, num_reads=512))
        assert info.value.details["reason"].startswith("RuntimeError: CUDA error")
    finally:
        _gpu.remove_hook(probe)
    assert len(at_release) == 2
    for allocated in at_release:
        assert allocated <= base + 2**20, (allocated, base)
    assert torch.cuda.memory_allocated() <= base + 2**20
    assert not _gpu.lease_is_held()


@gpu_only
def test_failed_pt_solves_leave_a_clean_device(monkeypatch):
    """pt's failure paths (deadline hit, library error, memory refusal) leave
    nothing of its state on the device at release."""
    from app.solvers import pt as pt_mod

    torch = _gpu.torch
    base = _clean_baseline(torch)
    at_release: list[int] = []

    def probe(event, lease):
        if event == "released":
            at_release.append(int(torch.cuda.memory_allocated()))

    _gpu.add_hook(probe)
    try:
        bqm = random_bqm(400, 0.2, seed=3)  # W = 401^2 x 4 B, plus 256 chains x 401 spins x 16 slots
        real_run = pt_mod.run_sweeps

        def nothing_done(state, gen, *, num_sweeps, swap_interval, deadline=None, first_round=0):
            if deadline is None:  # the pilot measures normally
                return real_run(state, gen, num_sweeps=num_sweeps, swap_interval=swap_interval, first_round=first_round)
            return 0, 0  # the deadline path

        monkeypatch.setattr(pt_mod, "run_sweeps", nothing_done)
        with pytest.raises(SolverTimeoutError) as info:
            PtBackend().solve(bqm, SolveParams(seed=1, pt_sweeps=1000))
        assert info.value.details["num_sweeps_completed"] == 0

        def boom(*args, **kwargs):
            raise RuntimeError("CUDA error: device-side assert triggered")

        monkeypatch.setattr(pt_mod, "run_sweeps", boom)  # the library-error path
        with pytest.raises(SolverError) as info:
            PtBackend().solve(bqm, SolveParams(seed=1))
        assert info.value.details["reason"].startswith("RuntimeError: CUDA error")
        monkeypatch.setattr(pt_mod, "run_sweeps", real_run)

        monkeypatch.setattr(pt_mod, "cuda_mem_info", lambda: (1000, 8 * 2**30))  # the memory refusal
        with pytest.raises(ProblemTooLargeForTierError):
            PtBackend().solve(bqm, SolveParams(seed=1))
    finally:
        _gpu.remove_hook(probe)
    assert len(at_release) == 3
    for allocated in at_release:
        assert allocated <= base + 2**20, (allocated, base)
    assert torch.cuda.memory_allocated() <= base + 2**20
    assert not _gpu.lease_is_held()


@gpu_only
def test_failed_qaoa_solves_leave_a_clean_device(monkeypatch):
    from app.solvers import QaoaBackend
    from app.solvers import _qaoa_kernel as kernel

    torch = _gpu.torch
    base = _clean_baseline(torch)
    at_release: list[int] = []

    def probe(event, lease):
        if event == "released":
            at_release.append(int(torch.cuda.memory_allocated()))

    _gpu.add_hook(probe)
    try:
        bqm = ring_bqm(22)  # 2^22 x 20 B = 80 MiB on the device
        # the pilot refusal: a budget too small for COBYLA's first simplex
        with pytest.raises(SolverTimeoutError) as info:
            QaoaBackend().solve(bqm, SolveParams(seed=1, time_limit_s=0.02))
        assert info.value.details["backend"] == "qaoa"

        def boom(*args, **kwargs):
            raise RuntimeError("CUDA out of memory (fake)")

        monkeypatch.setattr(kernel, "statevector", boom)  # the library-error path
        with pytest.raises(SolverError):
            QaoaBackend().solve(bqm, SolveParams(seed=1, time_limit_s=30.0))
    finally:
        _gpu.remove_hook(probe)
    assert len(at_release) == 2
    for allocated in at_release:
        assert allocated <= base + 2**20, (allocated, base)
    assert torch.cuda.memory_allocated() <= base + 2**20
    assert not _gpu.lease_is_held()


@gpu_only
def test_device_at_import_matches_cuda():
    assert _gpu.DEVICE_AT_IMPORT == "cuda"
    assert SbBackend.device == "cuda"
    assert PtBackend.device == "cuda" and PtBackend.solver_class == "classical"
    from app.solvers import QaoaBackend

    assert QaoaBackend.device == "cuda"
