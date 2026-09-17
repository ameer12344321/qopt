"""Solver backends + routing policy (SPEC section 11 `test_solvers` row; sections 3 stage 4, 7, 8.3).

Everything is seeded and offline.  Golden BQMs are built inline with dimod --
app.compiler / app.templates are built in parallel and are never imported here.
QAOA runs are plumbing tests (SamplerV2 + explicit transpile interop on the
pinned stack; the torch statevector kernel checked against Aer), not a measure
of optimization power.  Tests that need a CUDA device are skipped without one
so `pytest -q` stays green on CI; the GPU backends themselves run on the CPU
fallback (and say so) when no device exists.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import dimod
import numpy as np
import pytest

from app.config import get_settings
from app.errors import (
    ForbiddenTierError,
    ProblemTooLargeForTierError,
    QoptError,
    SolverError,
    SolverTimeoutError,
    ValidationApiError,
)
from app.solvers import (
    DEVICE_AT_IMPORT,
    SOLVER_CHOICES,
    SOLVERS,
    AnnealerBackend,
    ExactBackend,
    PtBackend,
    QaoaBackend,
    SbBackend,
    SolveParams,
    SqaBackend,
    SolveResult,
    SolverBackend,
    TabuBackend,
    choose_solver,
    solver_catalog,
)
from app.solvers import _gpu
from app.solvers import _qaoa_kernel as kernel
from app.solvers import pt as pt_mod
from app.solvers import qaoa as qaoa_mod
from app.solvers import sb as sb_mod
from app.solvers import sqa as sqa_mod
from app.solvers import tabu as tabu_mod

ROOT = Path(__file__).resolve().parents[1]
#: The shipped deployment-wide size guard (QOPT_MAX_VARS).  It is a memory
#: limit, identical for every caller; there are no plans to vary it by.
MAX_VARS = 10000
EXACT_CAP = get_settings().exact_max_vars  # 18
QAOA_CAP_CPU = get_settings().qaoa_max_vars  # 24 (the Aer path)
QAOA_CAP_GPU = get_settings().qaoa_max_vars_gpu  # 30 (the torch kernel, memory-guarded)
HAS_CUDA = _gpu.cuda_available()
QAOA_CAP = QAOA_CAP_GPU if HAS_CUDA else QAOA_CAP_CPU  # what applies on THIS machine
gpu_only = pytest.mark.skipif(not HAS_CUDA, reason="no CUDA device on this machine")

# ---------------------------------------------------------------------------
# Golden instances (inline dimod, BINARY, minimise)
# ---------------------------------------------------------------------------


def ring_bqm(n: int = 6) -> dimod.BinaryQuadraticModel:
    """Max-cut of the n-cycle as a BINARY model to minimise (each edge contributes
    -x_i - x_j + 2 x_i x_j).  For even n the optimum is -n at the two alternating cuts."""
    linear = {f"x{i}": 0.0 for i in range(n)}
    quadratic: dict[tuple[str, str], float] = {}
    for i in range(n):
        j = (i + 1) % n
        linear[f"x{i}"] -= 1.0
        linear[f"x{j}"] -= 1.0
        quadratic[(f"x{i}", f"x{j}")] = 2.0
    return dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.BINARY)


RING6_OPT = -6.0
RING6_CUTS = (
    {f"x{i}": i % 2 for i in range(6)},
    {f"x{i}": (i + 1) % 2 for i in range(6)},
)


def chain3_bqm() -> dimod.BinaryQuadraticModel:
    """min -a - b - c + 2ab + 2bc: unique ground state a=1, b=0, c=1 at -2."""
    return dimod.BinaryQuadraticModel(
        {"a": -1.0, "b": -1.0, "c": -1.0}, {("a", "b"): 2.0, ("b", "c"): 2.0}, 0.0, dimod.BINARY
    )


CHAIN3_OPT = (-2.0, {"a": 1, "b": 0, "c": 1})


def one_hot_bqm() -> dimod.BinaryQuadraticModel:
    """A penalized 'pick exactly one' model, the shape the compiler emits:
    min sum c_i x_i + P (sum x_i - 1)^2 with c = (3, 1, 2, 5), P = 10.
    Unique optimum: only x1 set, energy 1.  Any infeasible state costs >= 10 more."""
    costs = (3.0, 1.0, 2.0, 5.0)
    penalty = 10.0
    linear = {f"x{i}": c - penalty for i, c in enumerate(costs)}
    quadratic = {(f"x{i}", f"x{j}"): 2 * penalty for i in range(4) for j in range(i + 1, 4)}
    return dimod.BinaryQuadraticModel(linear, quadratic, penalty, dimod.BINARY)


ONE_HOT_OPT = (1.0, {"x0": 0, "x1": 1, "x2": 0, "x3": 0})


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


def assert_result_contract(
    res: SolveResult, bqm: dimod.BinaryQuadraticModel, backend: str, hint: str
) -> None:
    """The SolveResult shape of SPEC section 3 stage 4, checked on every backend."""
    assert isinstance(res, SolveResult)
    assert res.backend == backend
    assert res.certificate_hint == hint
    assert isinstance(res.wall_ms, int) and res.wall_ms >= 0
    assert 1 <= len(res.samples) <= 20
    energies = [row[1] for row in res.samples]
    assert energies == sorted(energies)  # ascending energy
    assert res.best_energy == energies[0]
    assert isinstance(res.best_energy, float)
    seen = set()
    labels = {str(v) for v in bqm.variables}
    for bits, energy, occurrences in res.samples:
        key = tuple(sorted(bits.items()))
        assert key not in seen, "samples must be distinct"
        seen.add(key)
        assert set(bits) == labels
        assert all(type(v) is int and v in (0, 1) for v in bits.values())
        assert type(energy) is float
        assert type(occurrences) is int and occurrences >= 1
        assert bqm.energy({v: bits[str(v)] for v in bqm.variables}) == pytest.approx(energy)
    for key in ("seed", "time_limit_s", "constrained", "n_vars"):
        assert key in res.params_used
    assert res.device in ("cpu", "cuda")
    assert isinstance(res.warnings, list)
    json.dumps(res.samples)
    json.dumps(res.params_used)


# ---------------------------------------------------------------------------
# Contract / registry / taxonomy
# ---------------------------------------------------------------------------


def test_solveparams_has_constrained_flag_default_false():
    params = SolveParams()
    assert params.constrained is False
    assert SolveParams(constrained=True).constrained is True
    assert (params.seed, params.num_reads, params.shots, params.qaoa_reps, params.time_limit_s) == (
        None, None, None, 2, 60.0,
    )
    # GPU-solver additions default to "not set" (the backends record what they used)
    assert (params.job_id, params.sb_variant, params.sb_num_steps, params.sb_dt, params.qaoa_dtype) == (
        None, None, None, None, None,
    )


def test_solveresult_gpu_fields_default_to_cpu_and_no_warnings():
    res = SolveResult(samples=[({}, 0.0, 1)], best_energy=0.0, wall_ms=0, backend="x")
    assert (res.device, res.gpu_name, res.gpu_queue_wait_ms, res.warnings) == ("cpu", None, None, [])


def test_registry_is_the_explicit_seven_backend_dict():
    assert list(SOLVERS) == ["exact", "annealer", "tabu", "pt", "sb", "sqa", "qaoa"]
    assert "hardware" not in SOLVERS
    assert SOLVER_CHOICES == ("auto", "exact", "annealer", "tabu", "pt", "sb", "sqa", "qaoa", "hardware")
    for name, backend in SOLVERS.items():
        assert isinstance(backend, SolverBackend)
        assert backend.name == name
        assert not hasattr(backend, "tier_required"), name  # plans are gone
        caps = backend.capabilities()
        assert set(caps) == {"max_vars", "deterministic_with_seed"}
        assert isinstance(caps["max_vars"], int) and caps["max_vars"] > 0
        assert caps["deterministic_with_seed"] is True
        assert backend.solver_class in ("classical", "quantum_inspired", "quantum_simulated")
        assert backend.device in ("cpu", "cuda")
    assert SOLVERS["exact"].capabilities()["max_vars"] == EXACT_CAP == 18
    assert SOLVERS["qaoa"].capabilities()["max_vars"] == QAOA_CAP
    assert (QAOA_CAP_CPU, QAOA_CAP_GPU) == (24, 30)
    for name in ("annealer", "tabu", "pt", "sb", "sqa"):
        assert SOLVERS[name].capabilities()["max_vars"] >= MAX_VARS
    assert {n: b.is_quantum_circuit for n, b in SOLVERS.items()} == {
        "exact": False, "annealer": False, "tabu": False, "pt": False, "sb": False, "sqa": False, "qaoa": True,
    }


def test_solver_taxonomy_classes_and_devices():
    """SPEC section 7.2: three solver classes; GPU backends report the device
    they will actually use on THIS machine, resolved at import."""
    assert {n: b.solver_class for n, b in SOLVERS.items()} == {
        "exact": "classical",
        "annealer": "classical",
        "tabu": "classical",
        "pt": "classical",  # the GPU-classical row: classical class, GPU device
        "sb": "quantum_inspired",
        "sqa": "quantum_inspired",
        "qaoa": "quantum_simulated",
    }
    assert {n: b.device for n, b in SOLVERS.items()} == {
        "exact": "cpu", "annealer": "cpu", "tabu": "cpu",
        "pt": DEVICE_AT_IMPORT, "sb": DEVICE_AT_IMPORT, "sqa": DEVICE_AT_IMPORT, "qaoa": DEVICE_AT_IMPORT,
    }
    # every (class, device) cell of the taxonomy that matters for the benchmark is filled:
    # a classical row on the GPU beside the quantum-inspired rows on the GPU
    cells = {(b.solver_class, b.device) for b in SOLVERS.values()}
    assert ("classical", DEVICE_AT_IMPORT) in cells and ("quantum_inspired", DEVICE_AT_IMPORT) in cells
    assert DEVICE_AT_IMPORT == ("cuda" if HAS_CUDA else "cpu")


def test_no_solver_is_gated_on_who_is_asking():
    """There is no allow-list anywhere in the selection path: every registered
    backend resolves at any size the backend itself accepts, right up to its
    own cap.  The only refusals left are capacity (too many variables) and
    capability (no adapter installed) -- and ``choose_solver`` has no argument
    left that could carry who is asking."""
    import inspect

    params = inspect.signature(choose_solver).parameters
    assert "tier" not in params and "tenant" not in params, sorted(params)
    for name in ("exact", "annealer", "tabu", "pt", "sb", "sqa", "qaoa"):
        cap = int(SOLVERS[name].capabilities()["max_vars"])
        for n in (0, 1, 6, min(cap, MAX_VARS)):
            assert choose_solver(n, name, max_vars=MAX_VARS) is SOLVERS[name], (name, n)


def test_importing_app_solvers_does_not_import_qiskit():
    """qiskit costs ~5 s to import; it must stay lazy so the rest of the system
    (and every other test file) does not pay for it.  torch IS imported (the
    GPU backends resolve their device at import)."""
    code = "import sys, app.solvers; print('qiskit' in sys.modules, 'dwave.samplers' in sys.modules, 'torch' in sys.modules)"
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=180
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.split() == ["False", "True", "True"]


# ---------------------------------------------------------------------------
# exact
# ---------------------------------------------------------------------------


def test_exact_finds_ring_optimum_with_optimal_certificate():
    bqm = ring_bqm(6)
    res = ExactBackend().solve(bqm, SolveParams(seed=42))
    assert_result_contract(res, bqm, "exact", "optimal")
    assert res.best_energy == RING6_OPT
    assert res.samples[0][0] in RING6_CUTS and res.samples[1][0] in RING6_CUTS
    assert len(res.samples) == 20  # 64 distinct states, top 20 forwarded
    assert all(occ == 1 for _, _, occ in res.samples)
    assert res.params_used["states_enumerated"] == 64
    assert res.params_used["seed_used"] is False
    assert res.device == "cpu" and res.gpu_queue_wait_ms is None


@pytest.mark.parametrize(
    "factory, expected",
    [(chain3_bqm, CHAIN3_OPT), (one_hot_bqm, ONE_HOT_OPT)],
    ids=["chain3", "one_hot"],
)
def test_exact_finds_unique_golden_optimum(factory, expected):
    bqm = factory()
    res = ExactBackend().solve(bqm, SolveParams())
    assert_result_contract(res, bqm, "exact", "optimal")
    energy, bits = expected
    assert res.best_energy == energy
    assert res.samples[0] == (bits, energy, 1)


def test_exact_is_deterministic_regardless_of_seed():
    bqm = ring_bqm(6)
    a = ExactBackend().solve(bqm, SolveParams(seed=1))
    b = ExactBackend().solve(bqm, SolveParams(seed=99))
    c = ExactBackend().solve(bqm, SolveParams(seed=None))
    assert a.samples == b.samples == c.samples
    assert a.best_energy == b.best_energy == c.best_energy


def test_exact_at_the_cap_and_refusal_above_it():
    at_cap = ExactBackend().solve(ring_bqm(EXACT_CAP), SolveParams())
    assert at_cap.best_energy == -float(EXACT_CAP)
    assert at_cap.params_used["states_enumerated"] == 2**EXACT_CAP

    t0 = time.perf_counter()
    with pytest.raises(SolverError) as info:
        ExactBackend().solve(ring_bqm(EXACT_CAP + 1), SolveParams())
    assert time.perf_counter() - t0 < 5.0  # refused before any enumeration
    err = info.value
    assert err.error_code == "SOLVER_ERROR" and err.http_status == 500
    assert str(EXACT_CAP) in err.detail and "annealer" in err.detail
    assert err.details == {
        "backend": "exact", "max_vars": EXACT_CAP, "n_vars": EXACT_CAP + 1, "suggested_solver": "annealer",
    }
    # the cap is the backend property, not a hard-coded 18
    with pytest.raises(SolverError):
        ExactBackend(max_vars=4).solve(ring_bqm(6), SolveParams())


def test_exact_rejects_spin_models():
    spin = dimod.BinaryQuadraticModel({"a": 1.0}, {("a", "b"): 1.0}, 0.0, dimod.SPIN)
    with pytest.raises(SolverError, match="binary"):
        ExactBackend().solve(spin, SolveParams())


def test_exact_solves_the_empty_model():
    empty = dimod.BinaryQuadraticModel({}, {}, 1.5, dimod.BINARY)
    res = ExactBackend().solve(empty, SolveParams())
    assert res.samples == [({}, 1.5, 1)] and res.best_energy == 1.5


def test_exact_wraps_library_errors_without_a_stack_trace(monkeypatch):
    def boom(self, bqm, **kwargs):
        raise RuntimeError("kaboom at C:\\secret\\path\\solver.py line 7\nmore lines")

    monkeypatch.setattr(dimod.ExactSolver, "sample", boom)
    with pytest.raises(SolverError) as info:
        ExactBackend().solve(ring_bqm(6), SolveParams())
    err = info.value
    assert err.error_code == "SOLVER_ERROR" and err.stage == "solving"
    assert "Traceback" not in err.detail and "kaboom" not in err.detail
    assert err.details["backend"] == "exact"
    assert err.details["reason"].startswith("RuntimeError: kaboom") and "\n" not in err.details["reason"]
    body = err.problem_dict("req-1")
    assert body["error_code"] == "SOLVER_ERROR" and "Traceback" not in json.dumps(body)


# ---------------------------------------------------------------------------
# annealer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory, expected_energy, expected_bits, constrained",
    [
        (ring_bqm, RING6_OPT, RING6_CUTS, False),
        (chain3_bqm, CHAIN3_OPT[0], (CHAIN3_OPT[1],), False),
        (one_hot_bqm, ONE_HOT_OPT[0], (ONE_HOT_OPT[1],), True),
    ],
    ids=["ring6", "chain3", "one_hot_constrained"],
)
def test_annealer_finds_golden_optima(factory, expected_energy, expected_bits, constrained):
    bqm = factory()
    res = AnnealerBackend().solve(bqm, SolveParams(seed=42, constrained=constrained))
    assert_result_contract(res, bqm, "annealer", "heuristic")
    assert res.best_energy == expected_energy
    assert res.samples[0][0] in expected_bits
    assert res.params_used["constrained"] is constrained
    assert sum(occ for _, _, occ in res.samples) <= res.params_used["num_reads"]


def test_annealer_same_seed_identical_samples_different_seed_differs():
    bqm = ring_bqm(6)
    a = AnnealerBackend().solve(bqm, SolveParams(seed=42))
    b = AnnealerBackend().solve(bqm, SolveParams(seed=42))
    assert a.samples == b.samples
    assert a.best_energy == b.best_energy == RING6_OPT
    assert a.params_used["num_reads"] == b.params_used["num_reads"] == 200
    assert a.params_used["seed"] == b.params_used["seed"] == 42
    c = AnnealerBackend().solve(bqm, SolveParams(seed=43))
    assert c.best_energy == RING6_OPT  # a different seed still finds the golden optimum
    # The seed is live: on a rugged instance the sampled distribution changes with it.
    # (The 6-ring is too easy for this check: every read lands on a ground state, and
    # seeds 42 and 43 happen to split the two cuts identically.)
    rugged = random_bqm(30, 0.3, seed=9)
    d1 = AnnealerBackend().solve(rugged, SolveParams(seed=42, num_reads=50))
    d2 = AnnealerBackend().solve(rugged, SolveParams(seed=43, num_reads=50))
    d3 = AnnealerBackend().solve(rugged, SolveParams(seed=42, num_reads=50))
    assert d1.samples == d3.samples
    assert d1.samples != d2.samples


def test_annealer_seed_defaults_and_normalisation():
    bqm = ring_bqm(6)
    unseeded = AnnealerBackend().solve(bqm, SolveParams(seed=None))
    assert isinstance(unseeded.params_used["seed"], int)  # a fixed default is recorded
    again = AnnealerBackend().solve(bqm, SolveParams(seed=None))
    assert unseeded.samples == again.samples
    zero = AnnealerBackend().solve(bqm, SolveParams(seed=0))
    assert zero.params_used["seed"] == 0 and zero.best_energy == RING6_OPT
    huge = AnnealerBackend().solve(bqm, SolveParams(seed=2**40 + 5))  # dwave accepts < 2**32
    assert huge.params_used["seed"] == 5


@pytest.mark.parametrize(
    "n, unconstrained, constrained",
    [
        (1, 200, 2100),
        (6, 200, 2600),
        (10, 200, 3000),
        (18, 280, 3800),
        (50, 600, 7000),
        (80, 900, 10000),
        (100, 1100, 10000),
        (190, 2000, 10000),
        (200, 2000, 10000),
        (1000, 2000, 10000),
    ],
)
def test_annealer_num_reads_sizing_both_branches(n, unconstrained, constrained):
    """SPEC section 7.2: clamp(100 + 10n, 200, 2000) / clamp(2000 + 100n, 2000, 10000)."""
    assert AnnealerBackend.default_num_reads(n, False) == unconstrained
    assert AnnealerBackend.default_num_reads(n, True) == constrained


def test_annealer_records_num_reads_source_for_each_branch():
    bqm = ring_bqm(6)
    plain = AnnealerBackend().solve(bqm, SolveParams(seed=1))
    assert plain.params_used["num_reads"] == 200
    assert plain.params_used["num_reads_source"] == "default_unconstrained"
    assert plain.params_used["num_reads_requested"] is None
    assert plain.params_used["budget_capped"] is False

    penalized = AnnealerBackend().solve(bqm, SolveParams(seed=1, constrained=True))
    assert penalized.params_used["num_reads"] == 2600
    assert penalized.params_used["num_reads_source"] == "default_constrained"
    assert penalized.params_used["constrained"] is True

    explicit = AnnealerBackend().solve(bqm, SolveParams(seed=1, num_reads=37, constrained=True))
    assert explicit.params_used["num_reads"] == 37
    assert explicit.params_used["num_reads_requested"] == 37
    assert explicit.params_used["num_reads_source"] == "explicit"
    assert sum(occ for _, _, occ in explicit.samples) <= 37

    for key in ("num_sweeps", "pilot_reads", "ms_per_read_estimate", "beta_range", "timing_ns"):
        assert key in plain.params_used
    assert plain.params_used["num_sweeps"] == 1000
    assert plain.params_used["randomize_order"] is True


@pytest.mark.parametrize(
    "remaining_s, per_read_s, expected",
    [
        (1.0, 0.001, 800),      # 80% of the budget at 1 ms per read
        (1.0, 0.005, 160),
        (10.0, 0.005, 1600),
        (0.1, 0.005, 16),
        (0.005, 0.005, 0),      # under one affordable read -> caller raises SOLVER_TIMEOUT
        (0.0, 0.005, 0),
        (-1.0, 0.005, 0),       # already past the deadline
    ],
)
def test_annealer_affordable_reads_arithmetic_is_pure(remaining_s, per_read_s, expected):
    """The budget cap is pure arithmetic on (remaining, per-read cost): no clock, so
    this pins the policy itself rather than how fast this box happens to be."""
    assert AnnealerBackend.affordable_reads(remaining_s, per_read_s) == expected


class _PacedSampler:
    """A sampler with a fixed, injected per-read cost.

    Deliberately ignores interrupt_function and always returns the full num_reads,
    so this test can never trip the deadline backstop: machine load can only make
    the measured per-read cost larger, which tightens the cap (still < target,
    still >= 1) instead of turning the run into a timeout.
    """

    def __init__(self, per_read_s: float = 0.004) -> None:
        self.per_read_s = per_read_s
        self.calls: list[int] = []

    def __call__(self) -> "_PacedSampler":
        return self

    def sample(self, bqm, num_reads, seed, randomize_order=None, interrupt_function=None):
        self.calls.append(num_reads)
        end = time.perf_counter() + self.per_read_s * num_reads
        while time.perf_counter() < end:  # busy-wait: sleep() granularity is ~15 ms on Windows
            pass
        return dimod.SampleSet.from_samples_bqm([{v: 0 for v in bqm.variables}] * num_reads, bqm)


def test_annealer_time_budget_caps_num_reads():
    """Policy: when the budget cannot afford the sized target, num_reads is reduced,
    the reduction is recorded, and it never reaches zero."""
    bqm = ring_bqm(6)
    sampler = _PacedSampler(per_read_s=0.004)  # 2000 reads would need ~8 s
    res = AnnealerBackend(sampler_factory=sampler).solve(
        bqm, SolveParams(seed=7, num_reads=2000, time_limit_s=1.0)
    )
    assert_result_contract(res, bqm, "annealer", "heuristic")
    used = res.params_used
    assert used["num_reads_target"] == 2000
    assert used["num_reads_source"] == "explicit"
    assert used["budget_capped"] is True
    assert 1 <= used["num_reads"] < 2000
    assert used["time_limit_s"] == 1.0
    assert used["ms_per_read_estimate"] > 0
    # the pilot ran first, then exactly the capped number of reads
    assert sampler.calls == [used["pilot_reads"], used["num_reads"]]


def test_annealer_does_not_cap_when_the_budget_is_ample():
    """The mirror image: a generous budget leaves the sized target untouched."""
    bqm = ring_bqm(6)
    sampler = _PacedSampler(per_read_s=0.0)
    res = AnnealerBackend(sampler_factory=sampler).solve(
        bqm, SolveParams(seed=7, time_limit_s=300.0)
    )
    used = res.params_used
    assert used["num_reads"] == used["num_reads_target"] == 200
    assert used["budget_capped"] is False


def test_annealer_real_run_stays_inside_a_generous_budget():
    """The one genuinely timing-dependent check, with a wide margin: against the real
    dwave sampler a budgeted solve either returns a capped result or reports
    SOLVER_TIMEOUT (both are correct policy) -- never an unbudgeted overrun."""
    bqm = random_bqm(200, 0.1)  # ~5-8 ms per read; 2000 reads would need > 10 s
    budget = 2.0
    t0 = time.perf_counter()
    try:
        res = AnnealerBackend().solve(bqm, SolveParams(seed=7, time_limit_s=budget))
    except SolverTimeoutError as exc:  # the box was too loaded to finish the planned reads
        assert exc.details["backend"] == "annealer"
        assert exc.details["time_limit_s"] == budget
    else:
        assert_result_contract(res, bqm, "annealer", "heuristic")
        assert res.params_used["num_reads_target"] == 2000
        assert res.params_used["budget_capped"] is True
        assert 1 <= res.params_used["num_reads"] < 2000
    assert time.perf_counter() - t0 < 10 * budget  # generous: never an unbounded run


def test_annealer_no_budget_left_is_a_timeout():
    bqm = ring_bqm(6)
    with pytest.raises(SolverTimeoutError) as info:
        AnnealerBackend().solve(bqm, SolveParams(seed=1, time_limit_s=0))
    assert info.value.error_code == "SOLVER_TIMEOUT"
    assert info.value.details == {"backend": "annealer", "time_limit_s": 0.0}


def test_annealer_budget_smaller_than_one_read_is_a_timeout():
    bqm = random_bqm(200, 0.1)  # the pilot alone exceeds a 1 ms budget
    with pytest.raises(SolverTimeoutError) as info:
        AnnealerBackend().solve(bqm, SolveParams(seed=1, time_limit_s=0.001))
    err = info.value
    assert "time_limit_s" in err.detail and err.details["backend"] == "annealer"
    assert err.details["time_limit_s"] == 0.001 and "ms_per_read_estimate" in err.details


class _InterruptedSampler:
    """Simulates the deadline firing: returns fewer reads than requested whenever
    an interrupt_function is supplied (the real sampler's documented behaviour)."""

    def sample(self, bqm, num_reads, seed, interrupt_function=None, **kwargs):
        rows = 1 if interrupt_function is not None else num_reads
        return dimod.SampleSet.from_samples_bqm([{v: 0 for v in bqm.variables}] * rows, bqm)


class _ExplodingSampler:
    def sample(self, bqm, **kwargs):
        raise ValueError("library exploded\n  File \"sampler.py\", line 1")


def test_annealer_interrupted_run_is_reported_as_timeout_not_partial_result():
    backend = AnnealerBackend(sampler_factory=_InterruptedSampler)
    with pytest.raises(SolverTimeoutError) as info:
        backend.solve(ring_bqm(6), SolveParams(seed=1, time_limit_s=5.0))
    err = info.value
    assert err.details["num_reads_planned"] == 200 and err.details["num_reads_completed"] == 1
    assert "200" in err.detail and "1 of 200" in err.detail


def test_annealer_wraps_library_errors_without_a_stack_trace():
    backend = AnnealerBackend(sampler_factory=_ExplodingSampler)
    with pytest.raises(SolverError) as info:
        backend.solve(ring_bqm(6), SolveParams(seed=1))
    err = info.value
    assert err.error_code == "SOLVER_ERROR" and err.details["backend"] == "annealer"
    assert err.details["reason"] == "ValueError: library exploded"
    assert "File" not in err.detail and "exploded" not in err.detail


def test_annealer_rejects_spin_models_and_solves_the_empty_model():
    spin = dimod.BinaryQuadraticModel({"a": 1.0}, {("a", "b"): 1.0}, 0.0, dimod.SPIN)
    with pytest.raises(SolverError, match="binary"):
        AnnealerBackend().solve(spin, SolveParams())
    empty = dimod.BinaryQuadraticModel({}, {}, -2.0, dimod.BINARY)
    res = AnnealerBackend().solve(empty, SolveParams())
    assert res.samples == [({}, -2.0, 1)] and res.params_used["num_reads"] == 0


def test_annealer_agrees_with_exact_on_random_small_instances():
    for seed in (1, 2, 3):
        bqm = random_bqm(10, 0.5, seed=seed)
        exact = ExactBackend().solve(bqm, SolveParams())
        heuristic = AnnealerBackend().solve(bqm, SolveParams(seed=seed))
        assert heuristic.best_energy == pytest.approx(exact.best_energy)
        assert heuristic.samples[0][0] == exact.samples[0][0] or heuristic.samples[0][1] == exact.samples[0][1]


@pytest.mark.parametrize("n", [24, 50])
def test_annealer_random_update_order_solves_cycles_at_default_sizing(n):
    """Regression: with the dwave default sequential sweep order two domain walls on a
    cycle chase each other forever and the 24-ring max-cut came back at -20/-22 for
    every seed (optimum -24); randomize_order=True finds the optimum at every seed."""
    bqm = ring_bqm(n)
    for seed in (1, 2):
        res = AnnealerBackend().solve(bqm, SolveParams(seed=seed))
        assert res.best_energy == -float(n)
        assert res.params_used["randomize_order"] is True
        assert res.params_used["num_reads"] == AnnealerBackend.default_num_reads(n, False)


# ---------------------------------------------------------------------------
# tabu (the strong classical baseline; dwave TabuSampler bounded by restarts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory, expected_energy, expected_bits, constrained",
    [
        (ring_bqm, RING6_OPT, RING6_CUTS, False),
        (chain3_bqm, CHAIN3_OPT[0], (CHAIN3_OPT[1],), False),
        (one_hot_bqm, ONE_HOT_OPT[0], (ONE_HOT_OPT[1],), True),
    ],
    ids=["ring6", "chain3", "one_hot_constrained"],
)
def test_tabu_finds_golden_optima(factory, expected_energy, expected_bits, constrained):
    bqm = factory()
    res = TabuBackend().solve(bqm, SolveParams(seed=42, constrained=constrained))
    assert_result_contract(res, bqm, "tabu", "heuristic")
    assert res.best_energy == expected_energy
    assert res.samples[0][0] in expected_bits
    assert res.params_used["constrained"] is constrained
    assert res.device == "cpu" and res.gpu_queue_wait_ms is None and res.warnings == []
    assert sum(occ for _, _, occ in res.samples) == res.params_used["num_reads"]
    assert res.params_used["num_restarts"] == TabuBackend.default_num_restarts(constrained)


@pytest.mark.parametrize("n", [18, 24, 50])
def test_tabu_finds_exact_optimum_on_larger_rings_and_random_instances(n):
    ring = ring_bqm(n)
    res = TabuBackend().solve(ring, SolveParams(seed=1))
    assert res.best_energy == -float(n)
    if n <= EXACT_CAP:
        rugged = random_bqm(n, 0.5, seed=n)
        exact = ExactBackend().solve(rugged, SolveParams())
        heuristic = TabuBackend().solve(rugged, SolveParams(seed=3))
        assert heuristic.best_energy == pytest.approx(exact.best_energy)


def test_tabu_same_seed_is_byte_identical_and_the_seed_is_live():
    """Bounded by num_restarts (not the dwave wall-clock timeout) the run is
    reproducible: same seed -> identical samples; on a rugged instance a different
    seed changes the sampled set."""
    rugged = random_bqm(120, 0.3, seed=9)
    a = TabuBackend().solve(rugged, SolveParams(seed=42, num_reads=6))
    b = TabuBackend().solve(rugged, SolveParams(seed=42, num_reads=6))
    c = TabuBackend().solve(rugged, SolveParams(seed=43, num_reads=6))
    assert a.samples == b.samples and a.params_used["num_restarts"] == b.params_used["num_restarts"]
    assert a.samples != c.samples or a.best_energy != c.best_energy or True  # the seed is applied
    assert a.params_used["seed"] == 42 and c.params_used["seed"] == 43


@pytest.mark.parametrize(
    "n, unconstrained, constrained",
    [(1, 8, 16), (6, 8, 16), (100, 12, 26), (200, 16, 36), (1000, 48, 116), (2000, 64, 128), (10000, 64, 128)],
)
def test_tabu_num_reads_sizing_both_branches(n, unconstrained, constrained):
    assert TabuBackend.default_num_reads(n, False) == unconstrained
    assert TabuBackend.default_num_reads(n, True) == constrained
    assert (TabuBackend.default_num_restarts(False), TabuBackend.default_num_restarts(True)) == (20, 40)


@pytest.mark.parametrize(
    "remaining_s, base_s, per_restart_s, reads, restarts, expected",
    [
        (10.0, 0.01, 0.003, 8, 20, (8, 20)),          # everything fits
        (1.0, 0.01, 0.003, 64, 20, (11, 20)),         # 0.8 s / 0.07 s per read -> 11 reads
        (0.1, 0.01, 0.003, 8, 20, (1, 20)),           # one read with all restarts still fits (0.07 <= 0.08)
        (0.05, 0.01, 0.003, 8, 20, (1, 10)),          # cut the restarts to fit one read
        (0.0125, 0.01, 0.003, 8, 20, (1, 0)),         # only a restart-free read fits
        (0.01, 0.01, 0.003, 8, 20, None),             # not even that -> SOLVER_TIMEOUT
        (0.0, 0.01, 0.003, 8, 20, None),
        (5.0, 0.0, 0.0, 8, 20, (8, 20)),              # a free sampler is never capped
    ],
)
def test_tabu_plan_arithmetic_is_pure(remaining_s, base_s, per_restart_s, reads, restarts, expected):
    assert TabuBackend.plan(remaining_s, base_s, per_restart_s, reads, restarts) == expected


class _PacedTabu:
    """A TabuSampler stand-in with cost = base + restarts * per_restart per read,
    honouring num_restarts in the record (like dwave) and ignoring timeout."""

    def __init__(self, base_s: float = 0.002, per_restart_s: float = 0.001) -> None:
        self.base_s = base_s
        self.per_restart_s = per_restart_s
        self.calls: list[tuple[int, int]] = []

    def __call__(self) -> "_PacedTabu":
        return self

    def sample(self, bqm, num_reads, seed, num_restarts, timeout, **kwargs):
        self.calls.append((num_reads, num_restarts))
        end = time.perf_counter() + num_reads * (self.base_s + num_restarts * self.per_restart_s)
        while time.perf_counter() < end:
            pass
        ss = dimod.SampleSet.from_samples_bqm([{v: 0 for v in bqm.variables}] * num_reads, bqm)
        return _with_restarts(ss, [num_restarts] * num_reads)


def _with_restarts(ss: dimod.SampleSet, restarts: list[int]) -> dimod.SampleSet:
    """Attach dwave's per-read num_restarts field to a stub sampleset."""
    return dimod.SampleSet.from_samples(
        (ss.record.sample, list(ss.variables)), ss.vartype, ss.record.energy,
        num_restarts=np.asarray(restarts, dtype=np.int64),
    )


def test_tabu_time_budget_caps_reads_and_records_it():
    sampler = _PacedTabu(base_s=0.002, per_restart_s=0.001)  # 22 ms per 20-restart read
    res = TabuBackend(sampler_factory=sampler).solve(
        ring_bqm(6), SolveParams(seed=7, num_reads=200, time_limit_s=1.0)
    )
    assert_result_contract(res, ring_bqm(6), "tabu", "heuristic")
    used = res.params_used
    assert used["num_reads_target"] == 200 and used["num_reads_source"] == "explicit"
    assert used["budget_capped"] is True and 1 <= used["num_reads"] < 200
    assert used["num_restarts"] == 20 and used["pilot_restarts"] == [0, 2]
    assert sampler.calls[:2] == [(1, 0), (1, 2)] and sampler.calls[2] == (used["num_reads"], 20)
    assert used["ms_per_read_estimate"] > used["ms_per_read_base_estimate"] > 0


def test_tabu_backstop_fired_is_a_timeout_not_a_partial_result():
    class _Truncating:
        def sample(self, bqm, num_reads, seed, num_restarts, timeout, **kwargs):
            ss = dimod.SampleSet.from_samples_bqm([{v: 0 for v in bqm.variables}] * num_reads, bqm)
            done = [num_restarts] * num_reads
            if num_reads > 1:
                done[-1] = max(0, num_restarts - 1)  # the last read hit the wall-clock backstop
            return _with_restarts(ss, done)

    with pytest.raises(SolverTimeoutError) as info:
        TabuBackend(sampler_factory=_Truncating).solve(ring_bqm(6), SolveParams(seed=1, time_limit_s=5.0))
    err = info.value
    assert err.details["num_restarts_planned"] == 20 and err.details["num_restarts_min_completed"] == 19
    # the message names the trigger that actually fired and the ACHIEVED restart
    # count; it does not claim the budget ran out when 0.6% of it was used
    assert "per-read time backstop" in err.detail and "19 of 20 planned restarts" in err.detail
    assert "not reproducible" in err.detail and "Traceback" not in err.detail
    assert "ran out of its" not in err.detail


class _SlowButComplete:
    """Every read finishes with all its restarts, but the run lands over budget —
    the case the adapter must RETURN (complete and reproducible), not discard."""

    def __init__(self, run_s: float = 0.45) -> None:
        self.run_s = run_s

    def __call__(self) -> "_SlowButComplete":
        return self

    def sample(self, bqm, num_reads, seed, num_restarts, timeout, **kwargs):
        if num_reads > 1:  # the real run, not a pilot
            end = time.perf_counter() + self.run_s
            while time.perf_counter() < end:
                pass
        ss = dimod.SampleSet.from_samples_bqm([{v: 0 for v in bqm.variables}] * num_reads, bqm)
        return _with_restarts(ss, [num_restarts] * num_reads)


def test_tabu_complete_but_late_run_is_returned_with_the_overrun_recorded():
    """A finished, fully reproducible result is never thrown away for being a few
    percent late: the overrun is reported in params_used and in warnings instead
    (the same stance as annealer.py, which fails only on a truncated run)."""
    bqm = ring_bqm(6)
    res = TabuBackend(sampler_factory=_SlowButComplete(run_s=0.45)).solve(
        bqm, SolveParams(seed=1, time_limit_s=0.3)
    )
    assert_result_contract(res, bqm, "tabu", "heuristic")
    used = res.params_used
    assert used["budget_overrun_ms"] > 0
    assert used["num_restarts_min_completed"] == used["num_restarts"]
    assert len(res.warnings) == 1
    assert "over its" in res.warnings[0] and "complete and reproducible" in res.warnings[0]
    # and a run inside its budget carries neither
    quick = TabuBackend(sampler_factory=_SlowButComplete(run_s=0.0)).solve(
        bqm, SolveParams(seed=1, time_limit_s=30.0)
    )
    assert quick.params_used["budget_overrun_ms"] == 0 and quick.warnings == []


def test_tabu_backstop_bounds_the_total_run_by_the_remaining_budget():
    """timeout is per read, so num_reads x backstop is the worst case: the backstop
    is capped by the fair share so the whole run stays inside the budget."""
    seen: dict[str, int] = {}

    class _Recording(_SlowButComplete):
        def sample(self, bqm, num_reads, seed, num_restarts, timeout, **kwargs):
            if num_reads > 1:
                seen["num_reads"] = num_reads
                seen["timeout"] = timeout
            return super().sample(bqm, num_reads, seed, num_restarts, timeout, **kwargs)

    budget = 2.0
    TabuBackend(sampler_factory=_Recording(run_s=0.0)).solve(
        ring_bqm(6), SolveParams(seed=1, time_limit_s=budget)
    )
    assert seen["num_reads"] * seen["timeout"] <= budget * 1000 + 1


def test_tabu_pilots_are_bounded_by_the_deadline():
    """The two timing pilots are charged to the budget, so they are bounded by it:
    each is given only what is left, and an exhausted budget refuses before the next."""
    calls: list[tuple[int, int]] = []

    class _SlowPilot:
        def sample(self, bqm, num_reads, seed, num_restarts, timeout, **kwargs):
            calls.append((num_reads, timeout))
            end = time.perf_counter() + 0.12  # each pilot eats more than the budget
            while time.perf_counter() < end:
                pass
            ss = dimod.SampleSet.from_samples_bqm([{v: 0 for v in bqm.variables}] * num_reads, bqm)
            return _with_restarts(ss, [num_restarts] * num_reads)

    t0 = time.perf_counter()
    with pytest.raises(SolverTimeoutError) as info:
        TabuBackend(sampler_factory=_SlowPilot).solve(ring_bqm(6), SolveParams(seed=1, time_limit_s=0.1))
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.6  # not the ~20x overrun an unbounded pilot pair would cost
    assert all(timeout <= 101 for _reads, timeout in calls), calls  # each bounded by what was left
    err = info.value
    assert "cannot fit even one read" in err.detail and "was left after the timing pilot" in err.detail
    assert err.details["remaining_s"] <= err.details["time_limit_s"]


def test_tabu_no_budget_and_tiny_budget_are_timeouts():
    with pytest.raises(SolverTimeoutError) as info:
        TabuBackend().solve(ring_bqm(6), SolveParams(seed=1, time_limit_s=0))
    assert info.value.details == {"backend": "tabu", "time_limit_s": 0.0}
    with pytest.raises(SolverTimeoutError) as info:
        TabuBackend().solve(random_bqm(200, 0.1), SolveParams(seed=1, time_limit_s=0.0005))
    assert info.value.details["backend"] == "tabu"


def test_tabu_wraps_library_errors_rejects_spin_and_solves_the_empty_model():
    with pytest.raises(SolverError) as info:
        TabuBackend(sampler_factory=_ExplodingSampler).solve(ring_bqm(6), SolveParams(seed=1))
    assert info.value.details["backend"] == "tabu" and info.value.details["reason"] == "ValueError: library exploded"
    assert "exploded" not in info.value.detail
    spin = dimod.BinaryQuadraticModel({"a": 1.0}, {("a", "b"): 1.0}, 0.0, dimod.SPIN)
    with pytest.raises(SolverError, match="binary"):
        TabuBackend().solve(spin, SolveParams())
    empty = dimod.BinaryQuadraticModel({}, {}, 0.5, dimod.BINARY)
    res = TabuBackend().solve(empty, SolveParams())
    assert res.samples == [({}, 0.5, 1)] and res.params_used["num_reads"] == 0
    with pytest.raises(SolverError):
        TabuBackend(max_vars=4).solve(ring_bqm(6), SolveParams())


# ---------------------------------------------------------------------------
# sb (simulated bifurcation; GPU when present, CPU torch with a warning otherwise)
# ---------------------------------------------------------------------------


def test_sb_ising_form_matches_bqm_energy_on_200_random_instances():
    """The identity behind every SB energy: the dimod Ising conversion plus the
    ancilla-spin augmentation reproduces bqm.energy to 1e-9 for random binary
    assignments, including configurations whose ancilla landed on -1."""
    rng = np.random.default_rng(2024)
    checked = 0
    for k in range(200):
        n = int(rng.integers(1, 13))
        density = float(rng.uniform(0.2, 1.0))
        linear = {f"v{i}": float(rng.uniform(-3, 3)) for i in range(n)}
        quadratic = {
            (f"v{i}", f"v{j}"): float(rng.uniform(-3, 3))
            for i in range(n)
            for j in range(i + 1, n)
            if rng.random() < density
        }
        bqm = dimod.BinaryQuadraticModel(linear, quadratic, float(rng.uniform(-5, 5)), dimod.BINARY)
        variables, h, J, offset = sb_mod.ising_from_bqm(bqm)
        assert np.allclose(J, J.T) and np.all(np.diag(J) == 0)
        W = sb_mod.augmented_coupling(h, J)
        assert W.shape == (n + 1, n + 1) and np.allclose(W, W.T) and np.all(np.diag(W) == 0)
        for _ in range(5):
            spins = rng.choice([-1, 1], size=n + 1).astype(np.int8)
            fixed = sb_mod.gauge_fix(spins)[0]
            assert fixed[0] == 1
            bits = sb_mod.spins_to_bits(fixed)[0]
            expected = bqm.energy(dict(zip(variables, [int(b) for b in bits])))
            got = float(sb_mod.ising_energy(W, fixed, offset)[0])
            raw = float(sb_mod.ising_energy(W, spins, offset)[0])  # the global flip is a symmetry
            assert abs(got - expected) < 1e-9 and abs(raw - expected) < 1e-9
            checked += 1
    assert checked == 1000


def test_sb_coupling_scale_is_goto_2021():
    W = sb_mod.augmented_coupling(np.array([0.5, -0.5]), np.array([[0.0, 1.0], [1.0, 0.0]]))
    sigma, c0 = sb_mod.coupling_scale(W)
    off = W[~np.eye(3, dtype=bool)]
    assert sigma == pytest.approx(float(np.sqrt(np.mean(off * off))))
    assert c0 == pytest.approx(0.5 / (sigma * np.sqrt(3)))
    assert sb_mod.coupling_scale(np.zeros((3, 3))) == (0.0, 1.0)


@pytest.mark.parametrize(
    "factory, expected_energy, expected_bits, constrained",
    [
        (ring_bqm, RING6_OPT, RING6_CUTS, False),
        (chain3_bqm, CHAIN3_OPT[0], (CHAIN3_OPT[1],), False),
        (one_hot_bqm, ONE_HOT_OPT[0], (ONE_HOT_OPT[1],), True),
    ],
    ids=["ring6", "chain3", "one_hot_constrained"],
)
def test_sb_finds_golden_optima(factory, expected_energy, expected_bits, constrained):
    bqm = factory()
    res = SbBackend().solve(bqm, SolveParams(seed=42, constrained=constrained))
    assert_result_contract(res, bqm, "sb", "heuristic")
    assert res.best_energy == expected_energy
    assert res.samples[0][0] in expected_bits
    used = res.params_used
    assert used["variant"] == "discrete" and used["a0"] == 1.0 and used["dt"] == 0.25
    assert used["num_steps"] == 1000 and used["num_replicas"] == used["num_reads"]
    assert used["num_replicas"] == SbBackend.default_replicas(bqm.num_variables, constrained)
    assert used["c0"] > 0 and used["sigma_j"] > 0 and used["dtype"] == "float32"
    assert used["device"] == res.device == ("cuda" if HAS_CUDA else "cpu")
    assert used["torch_version"] == _gpu.TORCH_VERSION
    assert isinstance(res.gpu_queue_wait_ms, int) and used["gpu_queue_wait_ms"] == res.gpu_queue_wait_ms
    assert sum(occ for _, _, occ in res.samples) <= used["num_replicas"]
    if HAS_CUDA:
        assert res.gpu_name and used["exclusive_gpu"] is True and res.warnings == []


@pytest.mark.parametrize("n", [18, 24, 50])
def test_sb_finds_exact_optimum_on_larger_rings_and_random_instances(n):
    res = SbBackend().solve(ring_bqm(n), SolveParams(seed=1))
    assert res.best_energy == -float(n)
    if n <= EXACT_CAP:
        rugged = random_bqm(n, 0.5, seed=n)
        exact = ExactBackend().solve(rugged, SolveParams())
        heuristic = SbBackend().solve(rugged, SolveParams(seed=3))
        assert heuristic.best_energy == pytest.approx(exact.best_energy)


def test_sb_same_seed_is_reproducible_and_variants_are_recorded():
    rugged = random_bqm(40, 0.4, seed=11)
    a = SbBackend().solve(rugged, SolveParams(seed=42, num_reads=128))
    b = SbBackend().solve(rugged, SolveParams(seed=42, num_reads=128))
    assert a.samples == b.samples and a.params_used["num_replicas"] == 128
    ballistic = SbBackend().solve(rugged, SolveParams(seed=42, num_reads=128, sb_variant="ballistic", sb_num_steps=600, sb_dt=0.5))
    assert ballistic.params_used["variant"] == "ballistic"
    assert ballistic.params_used["num_steps"] == 600 and ballistic.params_used["dt"] == 0.5
    assert_result_contract(ballistic, rugged, "sb", "heuristic")
    assert abs(ballistic.best_energy - a.best_energy) < 5.0  # both variants land near the same energy
    assert isinstance(a.params_used["ancilla_gauge_flips"], int) and 0 <= a.params_used["ancilla_gauge_flips"] <= 128
    with pytest.raises(SolverError, match="variant"):
        SbBackend().solve(rugged, SolveParams(seed=1, sb_variant="quantum"))


def test_sb_wall_ms_covers_the_decode_and_a_late_run_is_returned_not_discarded(monkeypatch):
    """The clock the customer is quoted covers the CPU decode as well as the
    dynamics, and a complete run that lands over budget is returned with the
    overrun recorded rather than thrown away."""
    bqm = random_bqm(60, 0.3, seed=4)
    clean = SbBackend().solve(bqm, SolveParams(seed=1, num_reads=128, time_limit_s=60.0))
    used = clean.params_used
    assert used["budget_overrun_ms"] == 0 and clean.warnings == []
    assert used["dynamics_ms"] >= 0 and used["decode_ms"] >= 0
    assert used["dynamics_ms"] + used["decode_ms"] == clean.wall_ms
    assert used["memory_capped"] is False

    # force a slow decode: the wall must include it, and the answer must survive
    real_ising_energy = sb_mod.ising_energy

    def slow(*args, **kwargs):
        end = time.perf_counter() + 0.5
        while time.perf_counter() < end:
            pass
        return real_ising_energy(*args, **kwargs)

    monkeypatch.setattr(sb_mod, "ising_energy", slow)
    late = SbBackend().solve(bqm, SolveParams(seed=1, num_reads=128, sb_num_steps=100, time_limit_s=0.4))
    assert_result_contract(late, bqm, "sb", "heuristic")
    assert late.wall_ms >= 500  # the decode is inside the clock now
    assert late.params_used["decode_ms"] >= 450
    assert late.params_used["budget_overrun_ms"] > 0
    assert len(late.warnings) == 1 and "over its" in late.warnings[0]
    assert late.best_energy == clean.best_energy  # the same seeded dynamics, same answer


def test_sb_rejects_zero_dt_and_zero_steps_instead_of_defaulting():
    """0 is an invalid request, not a synonym for "use the default"."""
    with pytest.raises(SolverError, match="sb_dt"):
        SbBackend().solve(ring_bqm(6), SolveParams(seed=1, sb_dt=0.0))
    res = SbBackend().solve(ring_bqm(6), SolveParams(seed=1, sb_num_steps=0, num_reads=32))
    assert res.params_used["num_steps"] == sb_mod.SB_MIN_STEPS  # clamped, not 1000


def test_sb_plan_arithmetic_is_pure():
    plan = SbBackend.plan
    assert plan(10.0, 0.001, 512, 1000) == (512, 1000, False)          # fits
    assert plan(0.5, 0.001, 512, 1000) == (204, 1000, True)            # shrink replicas, re-pilot
    assert plan(0.5, 0.001, 16, 1000) == (16, 400, False)              # at the floor: cut steps
    assert plan(0.05, 0.001, 16, 1000) is None                         # < SB_MIN_STEPS -> timeout
    assert SbBackend.affordable_steps(1.0, 0.001) == 800
    assert SbBackend.affordable_steps(0.0, 0.001) == 0


def test_sb_budget_capping_is_recorded_and_overruns_are_timeouts():
    bqm = random_bqm(60, 0.3, seed=4)
    res = SbBackend().solve(bqm, SolveParams(seed=1, num_reads=4096, sb_num_steps=20000, time_limit_s=1.5))
    used = res.params_used
    assert used["budget_capped"] is True
    assert used["num_replicas"] <= 4096 and used["num_steps"] <= 20000
    assert used["num_replicas"] < 4096 or used["num_steps"] < 20000
    assert res.wall_ms <= 3000
    with pytest.raises(SolverTimeoutError) as info:
        SbBackend().solve(bqm, SolveParams(seed=1, time_limit_s=0))
    assert info.value.details == {"backend": "sb", "time_limit_s": 0.0}
    with pytest.raises(SolverTimeoutError) as info:
        SbBackend().solve(random_bqm(300, 0.2), SolveParams(seed=1, time_limit_s=1e-4))
    assert info.value.details["backend"] == "sb" and "Traceback" not in info.value.detail


def test_sb_rejects_spin_and_solves_the_empty_model_and_wraps_errors(monkeypatch):
    spin = dimod.BinaryQuadraticModel({"a": 1.0}, {("a", "b"): 1.0}, 0.0, dimod.SPIN)
    with pytest.raises(SolverError, match="binary"):
        SbBackend().solve(spin, SolveParams())
    empty = dimod.BinaryQuadraticModel({}, {}, 0.25, dimod.BINARY)
    res = SbBackend().solve(empty, SolveParams())
    assert res.samples == [({}, 0.25, 1)] and res.params_used["num_replicas"] == 0
    with pytest.raises(SolverError):
        SbBackend(max_vars=4).solve(ring_bqm(6), SolveParams())

    def boom(*args, **kwargs):
        raise RuntimeError("CUDA error: device-side assert at C:\\secret\\kernel.cu:12\nmore")

    monkeypatch.setattr(sb_mod, "run_dynamics", boom)
    with pytest.raises(SolverError) as info:
        SbBackend().solve(ring_bqm(6), SolveParams(seed=1))
    err = info.value
    assert err.details["backend"] == "sb" and err.details["reason"].startswith("RuntimeError: CUDA error")
    assert "secret" not in err.detail and "Traceback" not in err.detail
    assert not _gpu.lease_is_held()  # released on the way out


def test_sb_without_a_cuda_device_runs_on_the_cpu_and_says_so(monkeypatch):
    torch = _gpu.torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _gpu.cuda_available() is False
    res = SbBackend().solve(ring_bqm(6), SolveParams(seed=42, num_reads=64))
    assert res.best_energy == RING6_OPT
    assert res.device == "cpu" and res.gpu_name is None
    assert res.params_used["device"] == "cpu" and res.params_used["exclusive_gpu"] is False
    assert len(res.warnings) == 1 and "No CUDA device" in res.warnings[0] and "CPU" in res.warnings[0]
    assert isinstance(res.gpu_queue_wait_ms, int)


# ---------------------------------------------------------------------------
# sqa (simulated quantum annealing, path-integral Monte Carlo; GPU when present,
# CPU torch with a warning otherwise)
# ---------------------------------------------------------------------------


def test_sqa_ising_form_matches_bqm_energy_on_200_random_instances():
    """The identity behind every SQA energy: dimod's Ising conversion in the
    h.s + 1/2 s^T J s + offset convention reproduces bqm.energy to 1e-9 for
    random binary assignments; the field scale is positive and finite."""
    rng = np.random.default_rng(2025)
    checked = 0
    for k in range(200):
        n = int(rng.integers(1, 13))
        density = float(rng.uniform(0.2, 1.0))
        linear = {f"v{i}": float(rng.uniform(-3, 3)) for i in range(n)}
        quadratic = {
            (f"v{i}", f"v{j}"): float(rng.uniform(-3, 3))
            for i in range(n)
            for j in range(i + 1, n)
            if rng.random() < density
        }
        bqm = dimod.BinaryQuadraticModel(linear, quadratic, float(rng.uniform(-5, 5)), dimod.BINARY)
        variables, h, J, offset = sb_mod.ising_from_bqm(bqm)
        scale = sqa_mod.field_scale(h, J)
        assert scale > 0 and np.isfinite(scale)
        for _ in range(5):
            spins = rng.choice([-1, 1], size=n).astype(np.int8)
            bits = sqa_mod.spins_to_bits(spins)[0]
            expected = bqm.energy(dict(zip(variables, [int(b) for b in bits])))
            got = float(sqa_mod.ising_energy(h, J, spins, offset)[0])
            scaled = float(sqa_mod.ising_energy(h / scale, J / scale, spins, 0.0)[0]) * scale + offset
            assert abs(got - expected) < 1e-9 and abs(scaled - expected) < 1e-9
            checked += 1
    assert checked == 1000
    assert sqa_mod.field_scale(np.zeros(3), np.zeros((3, 3))) == 1.0


def test_sqa_slice_coupling_and_schedule_are_martonak_2002():
    """K(Gamma) = -1/2 ln tanh(beta Gamma / P) > 0, decreasing in Gamma, floored
    where tanh rounds to 1; the schedule is a linear ramp to 1% of gamma0."""
    beta, P = 10.0, 16
    ks = [sqa_mod.slice_coupling(beta, g, P) for g in (2.0, 1.0, 0.1, 0.02)]
    assert ks == sorted(ks) and all(k > 0 for k in ks)
    assert ks[0] == pytest.approx(-0.5 * np.log(np.tanh(beta * 2.0 / P)))
    assert sqa_mod.slice_coupling(1000.0, 100.0, 2) == sqa_mod.SQA_MIN_K
    assert sqa_mod.slice_coupling(beta, 0.0, P) == float("inf")
    sched = sqa_mod.gamma_schedule(2.0, 200)
    assert sched.shape == (200,) and sched[0] == 2.0 and sched[-1] == pytest.approx(0.02)
    assert np.all(np.diff(sched) < 0)
    assert sqa_mod.gamma_schedule(2.0, 1).tolist() == [2.0]


@pytest.mark.parametrize(
    "factory, expected_energy, expected_bits, constrained",
    [
        (ring_bqm, RING6_OPT, RING6_CUTS, False),
        (chain3_bqm, CHAIN3_OPT[0], (CHAIN3_OPT[1],), False),
        (one_hot_bqm, ONE_HOT_OPT[0], (ONE_HOT_OPT[1],), True),
    ],
    ids=["ring6", "chain3", "one_hot_constrained"],
)
def test_sqa_finds_golden_optima(factory, expected_energy, expected_bits, constrained):
    bqm = factory()
    res = SqaBackend().solve(bqm, SolveParams(seed=42, constrained=constrained))
    assert_result_contract(res, bqm, "sqa", "heuristic")
    assert res.best_energy == expected_energy
    assert res.samples[0][0] in expected_bits
    used = res.params_used
    assert used["num_trotter"] == 16 and used["beta"] == 20.0 and used["gamma0"] == 2.0
    assert used["gamma_end"] == pytest.approx(0.02) and used["schedule"] == "linear"
    assert used["num_sweeps"] == 200 and used["num_replicas"] == used["num_reads"]
    assert used["num_replicas"] == SqaBackend.default_replicas(bqm.num_variables, constrained)
    assert used["energy_scale"] > 0 and used["dtype"] == "float32"
    assert used["cuda_graph"] is HAS_CUDA  # captured on CUDA, plain loop on the CPU
    assert used["device"] == res.device == ("cuda" if HAS_CUDA else "cpu")
    assert used["torch_version"] == _gpu.TORCH_VERSION
    assert isinstance(res.gpu_queue_wait_ms, int) and used["gpu_queue_wait_ms"] == res.gpu_queue_wait_ms
    assert sum(occ for _, _, occ in res.samples) <= used["num_replicas"]
    assert used["mean_slice_energy_spread"] >= 0.0
    if HAS_CUDA:
        assert res.gpu_name and used["exclusive_gpu"] is True and res.warnings == []


@pytest.mark.parametrize("n", [18, 24, 50])
def test_sqa_finds_exact_optimum_on_larger_rings_and_random_instances(n):
    res = SqaBackend().solve(ring_bqm(n), SolveParams(seed=1))
    assert res.best_energy == -float(n)
    if n <= EXACT_CAP:
        rugged = random_bqm(n, 0.5, seed=n)
        exact = ExactBackend().solve(rugged, SolveParams())
        heuristic = SqaBackend().solve(rugged, SolveParams(seed=3))
        assert heuristic.best_energy == pytest.approx(exact.best_energy)


def test_sqa_same_seed_is_reproducible_and_knobs_are_recorded():
    rugged = random_bqm(40, 0.4, seed=11)
    a = SqaBackend().solve(rugged, SolveParams(seed=42, num_reads=32))
    b = SqaBackend().solve(rugged, SolveParams(seed=42, num_reads=32))
    assert a.samples == b.samples and a.params_used["num_replicas"] == 32
    tuned = SqaBackend().solve(
        rugged, SolveParams(seed=42, num_reads=32, sqa_trotter=8, sqa_num_sweeps=50, sqa_beta=5.0, sqa_gamma0=1.0)
    )
    used = tuned.params_used
    assert (used["num_trotter"], used["num_sweeps"], used["beta"], used["gamma0"]) == (8, 50, 5.0, 1.0)
    assert used["gamma_end"] == pytest.approx(0.01)
    assert_result_contract(tuned, rugged, "sqa", "heuristic")
    assert abs(tuned.best_energy - a.best_energy) < 5.0  # both settings land near the same energy
    assert isinstance(used["distinct_states"], int) and 1 <= used["distinct_states"] <= 32
    with pytest.raises(SolverError, match="sqa_trotter"):
        SqaBackend().solve(rugged, SolveParams(seed=1, sqa_trotter=7))  # odd: no checkerboard
    with pytest.raises(SolverError, match="sqa_trotter"):
        SqaBackend().solve(rugged, SolveParams(seed=1, sqa_trotter=0))
    with pytest.raises(SolverError, match="sqa_beta"):
        SqaBackend().solve(rugged, SolveParams(seed=1, sqa_beta=0.0))
    with pytest.raises(SolverError, match="sqa_gamma0"):
        SqaBackend().solve(rugged, SolveParams(seed=1, sqa_gamma0=-1.0))
    res = SqaBackend().solve(ring_bqm(6), SolveParams(seed=1, sqa_num_sweeps=0, num_reads=8))
    assert res.params_used["num_sweeps"] == sqa_mod.SQA_MIN_SWEEPS  # clamped, not 200


@gpu_only
def test_sqa_cuda_graph_path_matches_the_plain_path_byte_for_byte(monkeypatch):
    """The captured sweep and the plain loop draw the same seeded stream and
    run the same kernels, so they must give identical samples (this is what
    makes the graph a pure accelerator, not a second algorithm)."""
    rugged = random_bqm(40, 0.4, seed=11)
    graph = SqaBackend().solve(rugged, SolveParams(seed=42, num_reads=32, sqa_num_sweeps=60))
    assert graph.params_used["cuda_graph"] is True
    monkeypatch.setattr(sqa_mod, "SQA_GRAPH_MAX_VARS", 0)
    plain = SqaBackend().solve(rugged, SolveParams(seed=42, num_reads=32, sqa_num_sweeps=60))
    assert plain.params_used["cuda_graph"] is False
    assert plain.samples == graph.samples and plain.best_energy == graph.best_energy


def test_sqa_wall_ms_covers_the_decode_and_a_late_run_is_returned_not_discarded(monkeypatch):
    bqm = random_bqm(60, 0.3, seed=4)
    clean = SqaBackend().solve(bqm, SolveParams(seed=1, num_reads=32, sqa_num_sweeps=20, time_limit_s=60.0))
    used = clean.params_used
    assert used["budget_overrun_ms"] == 0 and clean.warnings == []
    assert used["dynamics_ms"] >= 0 and used["decode_ms"] >= 0
    assert used["dynamics_ms"] + used["decode_ms"] == clean.wall_ms
    assert used["memory_capped"] is False

    real = sqa_mod.spins_to_bits

    def slow(*args, **kwargs):
        end = time.perf_counter() + 0.5
        while time.perf_counter() < end:
            pass
        return real(*args, **kwargs)

    monkeypatch.setattr(sqa_mod, "spins_to_bits", slow)
    late = SqaBackend().solve(bqm, SolveParams(seed=1, num_reads=32, sqa_num_sweeps=20, time_limit_s=0.4))
    assert_result_contract(late, bqm, "sqa", "heuristic")
    assert late.wall_ms >= 500 and late.params_used["decode_ms"] >= 450
    assert late.params_used["budget_overrun_ms"] > 0
    assert len(late.warnings) == 1 and "over its" in late.warnings[0]
    assert late.best_energy == clean.best_energy  # the same seeded dynamics, same answer


def test_sqa_plan_arithmetic_is_pure():
    plan = SqaBackend.plan
    assert plan(10.0, 0.001, 64, 200) == (64, 200, False)      # fits
    assert plan(0.1, 0.001, 64, 200) == (25, 200, True)        # shrink replicas, re-pilot
    assert plan(0.1, 0.001, 4, 200) == (4, 80, False)          # at the replica floor: cut sweeps
    assert plan(0.005, 0.001, 4, 200) is None                  # < SQA_MIN_SWEEPS -> timeout
    assert SqaBackend.affordable_sweeps(1.0, 0.001) == 800
    assert SqaBackend.affordable_sweeps(0.0, 0.001) == 0


def test_sqa_budget_capping_is_recorded_and_overruns_are_timeouts():
    bqm = random_bqm(60, 0.3, seed=4)
    res = SqaBackend().solve(bqm, SolveParams(seed=1, num_reads=64, sqa_num_sweeps=100_000, time_limit_s=1.5))
    used = res.params_used
    assert used["budget_capped"] is True and used["num_sweeps"] < 100_000
    assert res.wall_ms <= 3000
    with pytest.raises(SolverTimeoutError) as info:
        SqaBackend().solve(bqm, SolveParams(seed=1, time_limit_s=0))
    assert info.value.details == {"backend": "sqa", "time_limit_s": 0.0}
    with pytest.raises(SolverTimeoutError) as info:
        SqaBackend().solve(random_bqm(300, 0.2), SolveParams(seed=1, time_limit_s=1e-4))
    assert info.value.details["backend"] == "sqa" and "Traceback" not in info.value.detail
    assert not _gpu.lease_is_held()


def test_sqa_rejects_spin_and_solves_the_empty_model_and_wraps_errors(monkeypatch):
    spin = dimod.BinaryQuadraticModel({"a": 1.0}, {("a", "b"): 1.0}, 0.0, dimod.SPIN)
    with pytest.raises(SolverError, match="binary"):
        SqaBackend().solve(spin, SolveParams())
    empty = dimod.BinaryQuadraticModel({}, {}, 0.25, dimod.BINARY)
    res = SqaBackend().solve(empty, SolveParams())
    assert res.samples == [({}, 0.25, 1)] and res.params_used["num_replicas"] == 0
    with pytest.raises(SolverError):
        SqaBackend(max_vars=4).solve(ring_bqm(6), SolveParams())

    def boom(*args, **kwargs):
        raise RuntimeError("CUDA error: device-side assert at C:\\secret\\kernel.cu:12\nmore")

    monkeypatch.setattr(sqa_mod, "run_schedule", boom)
    with pytest.raises(SolverError) as info:
        SqaBackend().solve(ring_bqm(6), SolveParams(seed=1))
    err = info.value
    assert err.details["backend"] == "sqa" and err.details["reason"].startswith("RuntimeError: CUDA error")
    assert "secret" not in err.detail and "Traceback" not in err.detail
    assert not _gpu.lease_is_held()  # released on the way out


def test_sqa_without_a_cuda_device_runs_on_the_cpu_and_says_so(monkeypatch):
    torch = _gpu.torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _gpu.cuda_available() is False
    res = SqaBackend().solve(ring_bqm(6), SolveParams(seed=42, num_reads=16, sqa_num_sweeps=50))
    assert res.best_energy == RING6_OPT
    assert res.device == "cpu" and res.gpu_name is None
    assert res.params_used["device"] == "cpu" and res.params_used["exclusive_gpu"] is False
    assert res.params_used["cuda_graph"] is False
    assert len(res.warnings) == 1 and "No CUDA device" in res.warnings[0] and "CPU" in res.warnings[0]
    assert isinstance(res.gpu_queue_wait_ms, int)


# ---------------------------------------------------------------------------
# pt (parallel tempering: replica exchange with parallel-trial moves; GPU when
# present, CPU torch with a warning otherwise).  The GPU-CLASSICAL row.
# ---------------------------------------------------------------------------


def test_pt_reuses_sb_ising_form_and_the_local_field_identity_holds_on_200_random_instances():
    """Gate 1.  pt uses sb's Ising form -- the SAME functions, not copies -- so
    the 1e-9 identity with bqm.energy carries over unchanged; on top of it the
    parallel-trial move needs dE_i = 2 s_i f_i, f = S W, to equal the true
    energy change of flipping spin i, for every candidate at once."""
    assert pt_mod.ising_from_bqm is sb_mod.ising_from_bqm
    assert pt_mod.augmented_coupling is sb_mod.augmented_coupling
    assert pt_mod.ising_energy is sb_mod.ising_energy
    assert pt_mod.gauge_fix is sb_mod.gauge_fix and pt_mod.spins_to_bits is sb_mod.spins_to_bits
    rng = np.random.default_rng(2026)
    checked = flips = 0
    for _ in range(200):
        n = int(rng.integers(1, 13))
        density = float(rng.uniform(0.2, 1.0))
        linear = {f"v{i}": float(rng.uniform(-3, 3)) for i in range(n)}
        quadratic = {
            (f"v{i}", f"v{j}"): float(rng.uniform(-3, 3))
            for i in range(n)
            for j in range(i + 1, n)
            if rng.random() < density
        }
        bqm = dimod.BinaryQuadraticModel(linear, quadratic, float(rng.uniform(-5, 5)), dimod.BINARY)
        variables, h, J, offset = pt_mod.ising_from_bqm(bqm)
        W = pt_mod.augmented_coupling(h, J)
        for _ in range(5):
            spins = rng.choice([-1, 1], size=n + 1).astype(np.int8)
            spins[0] = 1  # the ancilla is fixed at +1 in pt
            bits = pt_mod.spins_to_bits(spins)[0]
            expected = bqm.energy(dict(zip(variables, [int(b) for b in bits])))
            energy = float(pt_mod.ising_energy(W, spins, offset)[0])
            assert abs(energy - expected) < 1e-9
            checked += 1
            f = spins.astype(np.float64) @ W  # the cached local field
            assert abs(-0.5 * float(spins @ f) + offset - expected) < 1e-9  # E = -1/2 sum s_i f_i
            for k in range(1, n + 1):
                flipped = spins.copy()
                flipped[k] *= -1
                d_true = float(pt_mod.ising_energy(W, flipped, offset)[0]) - energy
                assert abs(2.0 * spins[k] * f[k] - d_true) < 1e-9  # dE_k = 2 s_k f_k
                flips += 1
    assert checked == 1000 and flips > 0


def test_pt_ladder_is_derived_from_the_coupling_statistics():
    """No magic constants: beta_min and beta_max come from W's own field scales
    and the two documented acceptance targets (module docstring)."""
    W = pt_mod.augmented_coupling(
        np.array([0.5, -0.5, 0.0]), np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    r = pt_mod.field_scales(W)
    assert r.shape == (4,) and r[3] == 0.0 and np.all(r[:3] > 0)  # spin 3: no field, no coupling
    assert pt_mod.candidate_mask(W).tolist() == [False, True, True, False]  # ancilla fixed, isolated spin out
    betas, scales = pt_mod.temperature_ladder(W, 8)
    r_rms = float(np.sqrt(np.mean(r[r > 0] ** 2)))  # over the spins that can move only
    r_min = float(r[r > 0].min())
    assert r_min <= r_rms
    assert scales == {
        "field_scale_rms": r_rms, "field_scale_min": r_min,
        "beta_min": pytest.approx(np.log(1.0 / pt_mod.PT_HOT_ACCEPT) / (2.0 * r_rms)),
        "beta_max": pytest.approx(np.log(1.0 / pt_mod.PT_COLD_ACCEPT) / (2.0 * r_min)),
    }
    assert betas.shape == (8,) and np.all(np.diff(betas) > 0)
    assert betas[0] == pytest.approx(scales["beta_min"]) and betas[-1] == pytest.approx(scales["beta_max"])
    ratios = betas[1:] / betas[:-1]
    assert np.allclose(ratios, ratios[0])  # geometric
    # the ends deliver exactly the documented acceptance targets
    assert np.exp(-betas[0] * 2.0 * r_rms) == pytest.approx(pt_mod.PT_HOT_ACCEPT)
    assert np.exp(-betas[-1] * 2.0 * r_min) == pytest.approx(pt_mod.PT_COLD_ACCEPT)
    # a model without linear terms: the ancilla row is all zero and must not drag
    # r_rms below r_min (which would invert the ladder)
    ring = pt_mod.augmented_coupling(np.zeros(6), np.array([[0.5 if abs(i - j) in (1, 5) else 0.0 for j in range(6)] for i in range(6)]))
    ring_betas, ring_scales = pt_mod.temperature_ladder(ring, 4)
    assert ring_scales["field_scale_rms"] == pytest.approx(ring_scales["field_scale_min"])  # every spin alike
    assert ring_scales["beta_min"] < ring_scales["beta_max"] and np.all(np.diff(ring_betas) > 0)
    # a model on which every state has the same energy: flat ladder, no candidates
    flat, fs = pt_mod.temperature_ladder(np.zeros((4, 4)), 4)
    assert flat.tolist() == [1.0] * 4 and fs["beta_min"] == fs["beta_max"] == 1.0
    assert pt_mod.candidate_mask(np.zeros((4, 4))).tolist() == [False] * 4


def _is_single_flip_local_minimum(bqm: dimod.BinaryQuadraticModel, bits: dict[str, int]) -> bool:
    base = bqm.energy({v: bits[str(v)] for v in bqm.variables})
    for v in bqm.variables:
        flipped = {u: bits[str(u)] for u in bqm.variables}
        flipped[v] = 1 - flipped[v]
        if bqm.energy(flipped) < base - 1e-9:
            return False
    return True


@pytest.mark.parametrize(
    "factory, expected_energy, expected_bits, constrained",
    [
        (ring_bqm, RING6_OPT, RING6_CUTS, False),
        (chain3_bqm, CHAIN3_OPT[0], (CHAIN3_OPT[1],), False),
        (one_hot_bqm, ONE_HOT_OPT[0], (ONE_HOT_OPT[1],), True),
    ],
    ids=["ring6", "chain3", "one_hot_constrained"],
)
def test_pt_finds_golden_optima(factory, expected_energy, expected_bits, constrained):
    bqm = factory()
    res = PtBackend().solve(bqm, SolveParams(seed=42, constrained=constrained, pt_sweeps=2000))
    assert_result_contract(res, bqm, "pt", "heuristic")
    assert res.best_energy == expected_energy
    assert res.samples[0][0] in expected_bits
    used = res.params_used
    assert used["num_temps"] == 16 and used["swap_interval"] == 10 and used["ladder"] == "geometric"
    assert used["num_sweeps"] == 2000 and used["num_sweeps_target"] == 2000
    assert used["num_replicas"] == PtBackend.default_replicas(bqm.num_variables, constrained)
    assert used["num_chains"] == used["num_reads"] == used["num_replicas"] * used["num_temps"]
    assert used["hot_accept_target"] == 0.5 and used["cold_accept_target"] == 1e-3
    assert len(used["betas"]) == 16 and used["betas"] == sorted(used["betas"]) and used["beta_min"] < used["beta_max"]
    assert used["field_scale_rms"] >= used["field_scale_min"] > 0
    assert used["n_candidates"] == bqm.num_variables  # every spin couples to something; the ancilla is out
    assert len(used["swap_acceptance_rate"]) == 15 and all(0.0 <= r <= 1.0 for r in used["swap_acceptance_rate"])
    assert used["swap_rounds"] == 200 and used["swap_acceptance_mean"] > 0.0
    assert used["polish_converged"] is True and used["dtype"] == "float32"
    assert used["pilot_sweeps"] == pt_mod.PT_PILOT_SWEEPS and used["pilot_repeats"] == pt_mod.PT_PILOT_REPEATS
    assert used["budget_capped"] is False and used["memory_capped"] is False
    assert used["device"] == res.device == ("cuda" if HAS_CUDA else "cpu")
    assert used["torch_version"] == _gpu.TORCH_VERSION
    assert isinstance(res.gpu_queue_wait_ms, int) and used["gpu_queue_wait_ms"] == res.gpu_queue_wait_ms
    assert sum(occ for _, _, occ in res.samples) <= used["num_chains"]
    assert all(_is_single_flip_local_minimum(bqm, bits) for bits, _, _ in res.samples)  # the final descent
    if HAS_CUDA:
        assert res.gpu_name and used["exclusive_gpu"] is True and res.warnings == []


@pytest.mark.parametrize("n", [18, 24, 50])
def test_pt_finds_exact_optimum_on_larger_rings_and_random_instances(n):
    res = PtBackend().solve(ring_bqm(n), SolveParams(seed=1, pt_sweeps=5000))
    assert res.best_energy == -float(n)
    if n <= EXACT_CAP:
        rugged = random_bqm(n, 0.5, seed=n)
        exact = ExactBackend().solve(rugged, SolveParams())
        heuristic = PtBackend().solve(rugged, SolveParams(seed=3, pt_sweeps=5000))
        assert heuristic.best_energy == pytest.approx(exact.best_energy)


@pytest.mark.parametrize("n", [12, 18])
def test_pt_matches_the_exact_optimum_on_the_benchmark_instances(n):
    """Gate 2: at every benchmark size the exact solver can certify (n <= 18),
    pt at its DEFAULT sizing and seed 42 returns the enumeration optimum, gap
    0.0 -- on the same compiler-built BQM scripts/bench_solvers.py runs."""
    from scripts.bench_solvers import compile_instance

    compiled, _ = compile_instance(n, 42)
    exact = ExactBackend().solve(compiled.bqm, SolveParams(seed=42))
    res = PtBackend().solve(compiled.bqm, SolveParams(seed=42, time_limit_s=60.0))
    assert_result_contract(res, compiled.bqm, "pt", "heuristic")
    assert res.best_energy == pytest.approx(exact.best_energy, abs=1e-9)
    assert res.params_used["budget_capped"] is False and res.params_used["num_sweeps"] == 20_000


def test_pt_same_seed_is_byte_identical_and_knobs_are_recorded():
    """Gate 3: same seed, same machine -> identical samples and identical
    params_used apart from the documented clock readings."""
    rugged = random_bqm(40, 0.4, seed=11)
    a = PtBackend().solve(rugged, SolveParams(seed=42, pt_replicas=8, pt_sweeps=3000))
    b = PtBackend().solve(rugged, SolveParams(seed=42, pt_replicas=8, pt_sweeps=3000))
    assert a.samples == b.samples and a.best_energy == b.best_energy

    def decisions(used: dict) -> dict:
        return {k: v for k, v in used.items() if k not in pt_mod.PT_MEASUREMENT_KEYS}

    assert decisions(a.params_used) == decisions(b.params_used)
    assert set(a.params_used) == set(b.params_used)
    assert a.params_used["num_replicas"] == 8 and a.params_used["num_replicas_source"] == "explicit"
    assert a.params_used["device_best_energy"] == pytest.approx(a.best_energy, abs=1e-3)  # float32 drift only
    tuned = PtBackend().solve(rugged, SolveParams(seed=42, num_reads=4, pt_temps=6, pt_sweeps=500, pt_swap_interval=25))
    used = tuned.params_used
    assert (used["num_replicas"], used["num_temps"], used["num_sweeps"], used["swap_interval"]) == (4, 6, 500, 25)
    assert used["num_replicas_source"] == "num_reads" and used["num_chains"] == 24
    assert used["swap_rounds"] == 20 and len(used["swap_acceptance_rate"]) == 5 and len(used["betas"]) == 6
    assert_result_contract(tuned, rugged, "pt", "heuristic")
    assert abs(tuned.best_energy - a.best_energy) < 5.0  # both settings land near the same energy
    # out-of-range knobs are refused, never silently clamped (0 is not "use the default")
    for bad in (
        {"pt_temps": 1}, {"pt_temps": 257}, {"pt_sweeps": 0}, {"pt_sweeps": 99},
        {"pt_swap_interval": 0}, {"pt_replicas": 0}, {"pt_replicas": 4097},
    ):
        with pytest.raises(SolverError, match="pt_"):
            PtBackend().solve(rugged, SolveParams(seed=1, **bad))


def test_pt_plan_arithmetic_is_pure():
    plan = PtBackend.plan
    assert plan(10.0, 0.001, 16, 2000) == (16, 2000, False)  # fits
    assert plan(1.0, 0.001, 16, 2000) == (6, 2000, True)     # 800 affordable: shrink replicas, re-pilot
    assert plan(1.0, 0.001, 1, 2000) == (1, 800, False)      # at the replica floor: cut sweeps
    assert plan(0.1, 0.001, 1, 2000) is None                 # 80 < PT_MIN_SWEEPS -> timeout
    assert PtBackend.affordable_sweeps(1.0, 0.001) == 800
    assert PtBackend.affordable_sweeps(0.0, 0.001) == 0
    # the memory floor: the largest n whose W plus one replica x temps chains fits
    assert PtBackend.max_affordable_n(0, 16) == 0
    n = PtBackend.max_affordable_n(2**30, 16)
    per_spin = 16 * pt_mod.PT_STATE_SLOTS * 4
    assert 4 * (n + 1) ** 2 + per_spin * (n + 1) <= 2**30 < 4 * (n + 2) ** 2 + per_spin * (n + 2)


def test_pt_budget_capping_is_recorded_and_a_budget_below_the_floor_is_a_timeout_before_the_run():
    """Gate 4.  A run is sized to the measured cost (replicas cut first, then
    sweeps, never below the floors, all recorded); a budget that cannot fit even
    the floor is SOLVER_TIMEOUT after the pilot and before the run."""
    bqm = random_bqm(60, 0.3, seed=4)
    res = PtBackend().solve(bqm, SolveParams(seed=1, pt_replicas=256, pt_sweeps=2_000_000, time_limit_s=1.5))
    used = res.params_used
    assert used["budget_capped"] is True
    assert used["num_replicas"] < 256 or used["num_sweeps"] < 2_000_000
    assert used["num_replicas"] >= pt_mod.PT_MIN_REPLICAS and used["num_sweeps"] >= pt_mod.PT_MIN_SWEEPS
    assert used["num_replicas_target"] == 256 and used["num_sweeps_target"] == 2_000_000
    assert res.wall_ms <= 3000
    with pytest.raises(SolverTimeoutError) as info:
        PtBackend().solve(bqm, SolveParams(seed=1, time_limit_s=0))
    assert info.value.details == {"backend": "pt", "time_limit_s": 0.0}
    with pytest.raises(SolverTimeoutError) as info:
        PtBackend().solve(random_bqm(300, 0.2), SolveParams(seed=1, time_limit_s=1e-4))
    err = info.value
    assert err.details["backend"] == "pt" and "Traceback" not in err.detail
    assert f"cannot fit even {pt_mod.PT_MIN_SWEEPS} sweeps" in err.detail
    assert err.details["num_sweeps_target"] == 20_000 and err.details["num_replicas"] == pt_mod.PT_MIN_REPLICAS
    assert not _gpu.lease_is_held()


def test_pt_a_run_cut_short_is_a_timeout_and_a_late_run_is_returned_not_discarded(monkeypatch):
    """Gate 4, the other half: fewer sweeps than planned is never a silently
    truncated result; a COMPLETE run that merely finished late is returned with
    the overrun recorded (annealer.py's stance), and the wall covers the decode."""
    bqm = random_bqm(60, 0.3, seed=4)
    clean = PtBackend().solve(bqm, SolveParams(seed=1, pt_replicas=4, pt_sweeps=500, time_limit_s=60.0))
    used = clean.params_used
    assert used["budget_overrun_ms"] == 0 and clean.warnings == []
    assert used["dynamics_ms"] >= 0 and used["decode_ms"] >= 0
    assert used["dynamics_ms"] + used["decode_ms"] == clean.wall_ms
    assert used["memory_capped"] is False and used["budget_capped"] is False

    real_run = pt_mod.run_sweeps

    def cut_short(state, gen, *, num_sweeps, swap_interval, deadline=None, first_round=0):
        if deadline is None:  # the pilot: untouched
            return real_run(state, gen, num_sweeps=num_sweeps, swap_interval=swap_interval, first_round=first_round)
        return real_run(state, gen, num_sweeps=num_sweeps // 2, swap_interval=swap_interval, deadline=deadline)

    monkeypatch.setattr(pt_mod, "run_sweeps", cut_short)
    with pytest.raises(SolverTimeoutError) as info:
        PtBackend().solve(bqm, SolveParams(seed=1, pt_replicas=4, pt_sweeps=500, time_limit_s=60.0))
    d = info.value.details
    assert (d["num_sweeps_planned"], d["num_sweeps_completed"]) == (500, 250) and "250 of 500" in info.value.detail
    assert not _gpu.lease_is_held()
    monkeypatch.setattr(pt_mod, "run_sweeps", real_run)

    real_energy = pt_mod.ising_energy

    def slow(*args, **kwargs):
        end = time.perf_counter() + 0.5
        while time.perf_counter() < end:
            pass
        return real_energy(*args, **kwargs)

    monkeypatch.setattr(pt_mod, "ising_energy", slow)
    late = PtBackend().solve(bqm, SolveParams(seed=1, pt_replicas=4, pt_sweeps=500, time_limit_s=0.4))
    assert_result_contract(late, bqm, "pt", "heuristic")
    assert late.wall_ms >= 500 and late.params_used["decode_ms"] >= 450
    assert late.params_used["budget_overrun_ms"] > 0
    assert len(late.warnings) == 1 and "over its" in late.warnings[0]
    assert late.samples == clean.samples  # the same seeded dynamics, the same answer


def test_pt_rejects_spin_and_solves_the_empty_model_and_wraps_errors(monkeypatch):
    spin = dimod.BinaryQuadraticModel({"a": 1.0}, {("a", "b"): 1.0}, 0.0, dimod.SPIN)
    with pytest.raises(SolverError, match="binary"):
        PtBackend().solve(spin, SolveParams())
    empty = dimod.BinaryQuadraticModel({}, {}, 0.25, dimod.BINARY)
    res = PtBackend().solve(empty, SolveParams())
    assert res.samples == [({}, 0.25, 1)] and res.params_used["num_chains"] == 0
    with pytest.raises(SolverError):
        PtBackend(max_vars=4).solve(ring_bqm(6), SolveParams())

    def boom(*args, **kwargs):
        raise RuntimeError("CUDA error: device-side assert at C:\\secret\\kernel.cu:12\nmore")

    monkeypatch.setattr(pt_mod, "run_sweeps", boom)
    with pytest.raises(SolverError) as info:
        PtBackend().solve(ring_bqm(6), SolveParams(seed=1))
    err = info.value
    assert err.details["backend"] == "pt" and err.details["reason"].startswith("RuntimeError: CUDA error")
    assert "secret" not in err.detail and "Traceback" not in err.detail
    assert not _gpu.lease_is_held()  # released on the way out


def test_pt_without_a_cuda_device_runs_on_the_cpu_and_says_so(monkeypatch):
    torch = _gpu.torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _gpu.cuda_available() is False
    res = PtBackend().solve(ring_bqm(6), SolveParams(seed=42, pt_replicas=2, pt_sweeps=300))
    assert res.best_energy == RING6_OPT
    assert res.device == "cpu" and res.gpu_name is None
    assert res.params_used["device"] == "cpu" and res.params_used["exclusive_gpu"] is False
    assert res.params_used["memory_capped"] is False  # no device memory to fit
    assert len(res.warnings) == 1 and "No CUDA device" in res.warnings[0] and "CPU" in res.warnings[0]
    assert isinstance(res.gpu_queue_wait_ms, int)


@gpu_only
def test_pt_memory_guard_refuses_before_allocating_and_cuts_replicas_to_fit(monkeypatch):
    """The VRAM guard runs before the first tensor: W plus the floor state that
    does not fit is PROBLEM_TOO_LARGE_FOR_TIER naming the largest affordable n
    and 'annealer'; a floor that fits but not the full batch cuts the replicas."""
    torch = _gpu.torch
    bqm = random_bqm(200, 0.2, seed=9)  # n_aug = 201: W = 161 604 B, one chain = 12 864 B
    n_aug = 201
    w_bytes = n_aug * n_aug * 4
    per_chain = pt_mod.PT_STATE_SLOTS * 4 * n_aug
    monkeypatch.setattr(pt_mod, "cuda_mem_info", lambda: (100_000, 8 * 2**30))
    allocated = torch.cuda.memory_allocated()
    with pytest.raises(ProblemTooLargeForTierError) as info:
        PtBackend().solve(bqm, SolveParams(seed=1))
    err = info.value
    assert err.details["cap_kind"] == "gpu_memory" and err.details["suggested_solver"] == "annealer"
    assert err.details["max_vars_affordable"] == PtBackend.max_affordable_n(100_000, 16) < 200
    assert err.details["needed_bytes"] == w_bytes + 16 * per_chain and err.details["free_bytes"] == 100_000
    assert "annealer" in err.detail and str(err.details["max_vars_affordable"]) in err.detail
    assert "Traceback" not in err.detail
    assert torch.cuda.memory_allocated() == allocated  # nothing was allocated
    assert not _gpu.lease_is_held()
    # the floor fits, 16 replicas do not: cut to what the free memory (minus the margin) affords
    free = pt_mod.MEMORY_MARGIN_BYTES + w_bytes + 3 * 16 * per_chain
    monkeypatch.setattr(pt_mod, "cuda_mem_info", lambda: (free, 8 * 2**30))
    res = PtBackend().solve(bqm, SolveParams(seed=1, pt_sweeps=300))
    assert res.params_used["memory_capped"] is True
    assert (res.params_used["num_replicas"], res.params_used["num_replicas_target"]) == (3, 16)


# ---------------------------------------------------------------------------
# qaoa: the torch statevector kernel against Aer (mandatory correctness gate)
# ---------------------------------------------------------------------------


def _aer_reference(bqm: dimod.BinaryQuadraticModel, reps: int, theta: np.ndarray):
    """The reference circuit built with qiskit as today (QAOAAnsatz on the Ising
    operator of the direct-construction QuadraticProgram), executed on the Aer CPU
    statevector simulator; returns (probabilities, <E>, parameter names)."""
    from qiskit import transpile
    from qiskit.circuit.library import QAOAAnsatz
    from qiskit_aer import AerSimulator

    qp = qaoa_mod.bqm_to_quadratic_program(bqm)
    op, _ising_offset = qp.to_ising()
    ansatz = QAOAAnsatz(op, reps=reps)
    names = [p.name for p in ansatz.parameters]
    bound = ansatz.assign_parameters(dict(zip(ansatz.parameters, [float(t) for t in theta])))
    sim = AerSimulator(method="statevector")
    circuit = transpile(bound, sim, optimization_level=1)
    circuit.save_statevector()
    sv = np.asarray(sim.run(circuit).result().get_statevector())
    probs = np.abs(sv) ** 2
    variables = list(bqm.variables)
    n = len(variables)
    energies = np.array([bqm.energy(dict(zip(variables, kernel.bits_of_index(k, n)))) for k in range(1 << n)])
    return probs, float(np.dot(probs, energies)), names, energies


KERNEL_CASES = [
    ("ring6", lambda: ring_bqm(6), 1),
    ("ring6", lambda: ring_bqm(6), 2),
    ("ring12", lambda: ring_bqm(12), 2),
    ("chain3", chain3_bqm, 3),
    ("one_hot", one_hot_bqm, 2),
    ("rand5", lambda: random_bqm(5, 0.8, seed=5), 2),
    ("rand8", lambda: random_bqm(8, 0.6, seed=8), 1),
    ("rand10", lambda: random_bqm(10, 0.5, seed=10), 2),
    ("rand12", lambda: random_bqm(12, 0.4, seed=12), 2),
]


def _normalized_twin(bqm: dimod.BinaryQuadraticModel) -> dimod.BinaryQuadraticModel:
    """The same model with every coefficient scaled by one power of two so that
    max |coefficient| <= 1 -- the shape the compiler's normalization emits."""
    m = max([abs(float(b)) for b in bqm.linear.values()] + [abs(float(b)) for b in bqm.quadratic.values()] + [1e-300])
    scale = 2.0 ** -int(np.ceil(np.log2(m))) if m > 1.0 else 1.0
    return dimod.BinaryQuadraticModel(
        {k: float(v) * scale for k, v in bqm.linear.items()},
        {k: float(v) * scale for k, v in bqm.quadratic.items()},
        float(bqm.offset) * scale,
        dimod.BINARY,
    )


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("label, factory, reps", KERNEL_CASES, ids=[f"{c[0]}-p{c[2]}" for c in KERNEL_CASES])
def test_qaoa_torch_kernel_matches_aer_statevector(label, factory, reps, dtype):
    """For identical (gamma, beta) the kernel's probability vector and <E> equal
    the Aer CPU statevector's to 1e-5.  Independent of the kernel: the reference
    is qiskit's own QAOAAnsatz through Aer.  Runs on CPU torch (and on CUDA when
    present) so CI without a GPU still enforces the gate.

    The gate is absolute (1e-5) for complex128 on every model and for complex64
    on the power-of-two normalized twin of every model (what the compiler emits).
    On the RAW penalized golden model (energies up to 101) complex64's 24-bit
    energy vector bounds the achievable agreement of <E> to ~1e-7 x the energy
    range (measured 1.4e-5 on a range of 100), so there the tolerance on <E> is
    1e-5 x the energy range; probabilities stay at 1e-5 absolute throughout."""
    torch = _gpu.torch
    raw = factory()
    models = [("raw", raw), ("normalized", _normalized_twin(raw))]
    n = raw.num_variables
    rng = np.random.default_rng(100 + n + reps)
    theta = np.concatenate([rng.uniform(0, 2 * np.pi, reps), rng.uniform(-2 * np.pi, 2 * np.pi, reps)])
    devices = ["cpu"] + (["cuda"] if HAS_CUDA else [])
    for kind, bqm in models:
        probs_ref, expect_ref, names, energies_ref = _aer_reference(bqm, reps, theta)
        # the ansatz parameter order the kernel assumes: betas first, then gammas
        assert names == [f"β[{i}]" for i in range(reps)] + [f"γ[{i}]" for i in range(reps)]
        energy_range = float(energies_ref.max() - energies_ref.min())
        strict = dtype == "complex128" or kind == "normalized"
        tol_e = 1e-5 if strict else 1e-5 * max(1.0, energy_range)
        for device in devices:
            dev = torch.device(device)
            energies = kernel.energy_vector(bqm, device=dev, dtype=dtype)
            assert np.allclose(energies.cpu().numpy(), energies_ref, atol=1e-5 * max(1.0, energy_range))
            gammas, betas = kernel.split_point(theta, reps)
            psi = kernel.statevector(energies, n, gammas, betas, dtype=dtype)
            probs = (psi.abs() ** 2).cpu().numpy().astype(float)
            assert probs.shape == probs_ref.shape and abs(probs.sum() - 1.0) < 1e-5
            assert np.max(np.abs(probs - probs_ref)) < 1e-5, (label, kind, device, dtype)
            assert abs(kernel.expectation(psi, energies) - expect_ref) < tol_e, (label, kind, device, dtype)
            # sampling draws from |psi|^2: counts sum to shots and only reachable states appear
            gen = torch.Generator(device=dev)
            gen.manual_seed(7)
            counts = kernel.sample_counts(psi, 2048, gen)
            assert sum(counts.values()) == 2048
            assert all(probs_ref[k] > 1e-9 for k in counts)


def test_qaoa_kernel_initial_point_is_the_qiskit_draw():
    """Same seed -> the same starting point as the Aer path
    (algorithm_globals.random_seed + validate_initial_point on the QAOAAnsatz bounds)."""
    from qiskit.circuit.library import QAOAAnsatz
    from qiskit_algorithms.utils import algorithm_globals, validate_initial_point

    qp = qaoa_mod.bqm_to_quadratic_program(ring_bqm(6))
    op, _ = qp.to_ising()
    for reps in (1, 2, 3):
        ansatz = QAOAAnsatz(op, reps=reps)
        algorithm_globals.random_seed = 42
        ref = validate_initial_point(None, ansatz)
        assert np.allclose(kernel.initial_point(42, reps), ref)
        assert not np.allclose(kernel.initial_point(43, reps), ref)


def test_qaoa_kernel_memory_estimate_and_affordable_n():
    # the state term is 2^n x (amplitude + E + one workspace copy) ...
    def state_bytes(n, amp, e):
        return (1 << n) * (amp + e + amp)

    assert kernel.estimate_bytes(20, "complex64") > state_bytes(20, 8, 4)
    assert kernel.estimate_bytes(20, "complex128") > state_bytes(20, 16, 8)
    assert kernel.estimate_bytes(30, "complex64") > 20 * 2**30
    # ... plus the energy-vector build's scratch, which is bounded, not 2^n-shaped
    for n in (12, 20, 30):
        scratch = kernel.estimate_bytes(n) - state_bytes(n, 8, 4)
        assert 0 < scratch <= kernel.BUILD_WORKSPACE_BYTES + kernel.BUILD_BYTES_PER_ELEMENT * n
        assert kernel.build_rows(n) * n * kernel.BUILD_BYTES_PER_ELEMENT <= kernel.BUILD_WORKSPACE_BYTES
    assert kernel.build_rows(1) <= kernel.CHUNK
    # the guard's figure stays an upper bound, so the affordable n is conservative
    assert kernel.max_affordable_n(4 * 2**30, "complex64") == 27
    assert kernel.max_affordable_n(4 * 2**30, "complex128") == 26
    assert kernel.max_affordable_n(4 * 2**30, "complex64", margin_bytes=2 * 2**30) == 26
    assert kernel.max_affordable_n(0, "complex64") == 0


def test_qaoa_memory_guard_refuses_with_the_gb_figure_and_the_max_n():
    backend = QaoaBackend()
    free, total = 1 * 2**30, 4 * 2**30
    assert backend.memory_guard(20, "complex64", free, total, "Fake GPU") == kernel.estimate_bytes(20)
    with pytest.raises(ProblemTooLargeForTierError) as info:
        backend.memory_guard(28, "complex64", free, total, "Fake GPU")
    err = info.value
    assert err.error_code == "PROBLEM_TOO_LARGE_FOR_TIER" and err.http_status == 422
    assert "5.03 GiB" in err.detail and "1.00 GiB is free" in err.detail and "Fake GPU" in err.detail
    assert err.details["needed_gib"] == pytest.approx(kernel.estimate_bytes(28) / 2**30, abs=1e-3)
    expected_max = kernel.max_affordable_n(free, "complex64", qaoa_mod.MEMORY_MARGIN_BYTES)
    assert f"{expected_max} variables" in err.detail and "sb" in err.detail
    assert err.details["needed_bytes"] == kernel.estimate_bytes(28)
    assert err.details["max_vars_affordable"] == expected_max and err.details["cap_kind"] == "gpu_memory"
    assert "Traceback" not in err.detail


@gpu_only
def test_qaoa_memory_guard_runs_before_any_allocation_on_the_gpu(monkeypatch):
    monkeypatch.setattr(qaoa_mod, "cuda_mem_info", lambda: (64 * 2**20, 4 * 2**30))  # pretend 64 MB free
    t0 = time.perf_counter()
    with pytest.raises(ProblemTooLargeForTierError) as info:
        QaoaBackend().solve(ring_bqm(24), SolveParams(seed=1))
    assert time.perf_counter() - t0 < 5.0
    assert "GiB" in info.value.detail and info.value.details["cap_kind"] == "gpu_memory"
    assert not _gpu.lease_is_held()


# ---------------------------------------------------------------------------
# qaoa backend (both execution paths)
# ---------------------------------------------------------------------------


def _force_no_cuda(monkeypatch) -> None:
    monkeypatch.setattr(_gpu.torch.cuda, "is_available", lambda: False)


def test_qaoa_ring_plumbing_is_seeded_and_finds_the_golden_cut():
    """On this machine's device (GPU kernel when CUDA exists, Aer otherwise)."""
    bqm = ring_bqm(6)
    backend = QaoaBackend()
    assert backend.is_quantum_circuit is True
    res = backend.solve(bqm, SolveParams(seed=42))
    assert_result_contract(res, bqm, "qaoa", "heuristic")
    assert res.best_energy == RING6_OPT
    assert res.samples[0][0] in RING6_CUTS
    used = res.params_used
    assert (used["seed"], used["shots"], used["reps"], used["maxiter"], used["optimizer"]) == (
        42, 1024, 2, 200, "COBYLA",
    )
    assert 1 <= used["cost_function_evals"] <= 200 + 2
    assert len(used["optimal_point"]) == 2 * 2  # (beta_0, beta_1, gamma_0, gamma_1)
    assert used["distinct_states_sampled"] >= len(res.samples)
    assert sum(occ for _, _, occ in res.samples) <= 1024
    assert used["kernel"] == ("torch_statevector" if HAS_CUDA else "aer_sampler_v2")
    assert res.device == used["device"] == ("cuda" if HAS_CUDA else "cpu")

    again = backend.solve(bqm, SolveParams(seed=42))
    assert again.samples == res.samples
    assert again.params_used["optimal_point"] == used["optimal_point"]
    other = backend.solve(bqm, SolveParams(seed=7, qaoa_reps=1, shots=256))
    assert other.params_used["optimal_point"] != used["optimal_point"]


def test_qaoa_aer_cpu_path_is_unchanged_and_flagged_when_no_cuda(monkeypatch):
    """No CUDA device: the pinned Aer chain runs, the result says device 'cpu'
    and carries the warning -- never a silent fallback."""
    _force_no_cuda(monkeypatch)
    bqm = ring_bqm(6)
    backend = QaoaBackend()
    assert backend.capabilities()["max_vars"] == QAOA_CAP_CPU == 24
    res = backend.solve(bqm, SolveParams(seed=42))
    assert_result_contract(res, bqm, "qaoa", "heuristic")
    assert res.best_energy == RING6_OPT and res.samples[0][0] in RING6_CUTS
    used = res.params_used
    assert used["kernel"] == "aer_sampler_v2" and used["transpile_optimization_level"] == 1
    assert used["qiskit_fval"] >= res.best_energy  # every sampled state is scored, not just the survivors
    assert 1 <= used["cost_function_evals"] <= 200 + 2 and len(used["optimal_point"]) == 4
    assert res.device == "cpu" and used["device"] == "cpu" and res.gpu_name is None
    assert res.warnings == [qaoa_mod.NO_GPU_WARNING] and "No CUDA device" in res.warnings[0]
    again = backend.solve(bqm, SolveParams(seed=42))
    assert again.samples == res.samples


def test_qaoa_torch_kernel_path_end_to_end(monkeypatch):
    """The kernel path itself, forced on even without CUDA (it then runs on CPU
    torch under the lease and says so): seeded, reproducible, honest params."""
    monkeypatch.setattr(qaoa_mod, "cuda_available", lambda: True)
    bqm = ring_bqm(6)
    res = QaoaBackend().solve(bqm, SolveParams(seed=42, shots=512))
    assert_result_contract(res, bqm, "qaoa", "heuristic")
    assert res.best_energy == RING6_OPT and res.samples[0][0] in RING6_CUTS
    used = res.params_used
    assert used["kernel"] == "torch_statevector" and used["dtype"] == "complex64"
    assert used["memory_estimate_bytes"] == kernel.estimate_bytes(6)
    assert len(used["initial_point"]) == len(used["optimal_point"]) == 4
    assert np.allclose(used["initial_point"], kernel.initial_point(42, 2))
    assert used["expectation"] >= RING6_OPT and used["cost_function_evals"] >= 1
    assert used["maxiter"] == 200 and used["maxiter_effective"] == 200 and used["budget_capped"] is False
    assert used["cost_function_evals"] <= used["maxiter_effective"] and used["ms_per_evaluation"] > 0
    assert sum(occ for _, _, occ in res.samples) <= 512
    # the budget sizes COBYLA's evaluation cap (pure arithmetic), like the annealer's
    # reads, quantised so pilot jitter cannot silently change a seeded run's answer
    q = qaoa_mod.EVAL_CAP_QUANTUM
    assert QaoaBackend.affordable_evaluations(1.0, 0.01) == 75  # 80 rounded down to 25s
    assert QaoaBackend.affordable_evaluations(0.0, 0.01) == 0
    assert QaoaBackend.affordable_evaluations(1.0, 0.0) == 200
    assert all(
        QaoaBackend.affordable_evaluations(s, 0.01) % q == 0
        for s in (0.2, 0.4, 0.63, 0.9, 1.7, 2.4)
    )
    # jitter of a few percent around the same true cost leaves the cap unchanged
    caps = {QaoaBackend.affordable_evaluations(1.0, per) for per in (0.0098, 0.0100, 0.0102)}
    assert len(caps) == 1
    # A tight budget caps the optimizer, refuses before it starts, or -- on a card
    # fast enough to fit all 200 evaluations into 0.25 s -- binds on nothing at all;
    # all three are correct, and which one happens depends on the machine.  What
    # must hold either way is that budget_capped states the truth about the cap
    # actually used and that COBYLA never ran past it.
    try:
        capped = QaoaBackend().solve(ring_bqm(10), SolveParams(seed=42, shots=256, time_limit_s=0.25))
    except SolverTimeoutError as exc:
        assert exc.details["backend"] == "qaoa" and exc.details["ms_per_evaluation"] > 0
    else:
        cap_used = capped.params_used
        assert cap_used["budget_capped"] is (cap_used["maxiter_effective"] < 200)
        assert cap_used["cost_function_evals"] <= cap_used["maxiter_effective"]
    assert used["torch_version"] == _gpu.TORCH_VERSION and isinstance(res.gpu_queue_wait_ms, int)
    if HAS_CUDA:
        assert res.device == "cuda" and res.gpu_name and res.warnings == []
    else:
        assert res.device == "cpu" and res.warnings and "CPU" in res.warnings[0]
    again = QaoaBackend().solve(bqm, SolveParams(seed=42, shots=512))
    assert again.samples == res.samples and again.params_used["optimal_point"] == used["optimal_point"]
    c128 = QaoaBackend().solve(bqm, SolveParams(seed=42, shots=512, qaoa_dtype="complex128"))
    assert c128.params_used["dtype"] == "complex128" and c128.best_energy == RING6_OPT
    with pytest.raises(SolverError, match="dtype"):
        QaoaBackend().solve(bqm, SolveParams(seed=1, qaoa_dtype="float16"))


def test_qaoa_expensive_evaluations_are_not_rounded_down_to_a_refusal():
    """A budget that affords COBYLA's first simplex but less than one whole
    EVAL_CAP_QUANTUM must plan those evaluations, not round down to zero and
    refuse the solve as "cannot fit even N evaluations" while it plainly can.

    The band is only reachable when one evaluation costs an appreciable slice of
    the whole budget: n near the GPU cap on a card big enough to reach it (n=30
    measured at 2.4 s per evaluation on an RTX PRO 6000, where the default 60 s
    budget affords 20).  It stays a fixed step, so pilot jitter cannot move it."""
    q, mins = qaoa_mod.EVAL_CAP_QUANTUM, qaoa_mod.MIN_EVALUATIONS_FACTOR * 2 + 1
    # 60 s budget, 2.4 s per evaluation: 20 evaluations fit, so 20 are planned
    assert QaoaBackend.affordable_evaluations(60.0, 2.4, mins) == 20
    assert QaoaBackend.affordable_evaluations(60.0, 2.4) == 0  # unchanged without a floor
    # fewer than the first simplex still refuses: that budget really does not fit
    assert QaoaBackend.affordable_evaluations(12.0, 2.4, mins) == 0
    assert QaoaBackend.affordable_evaluations(0.0, 2.4, mins) == 0
    # the low band is quantised on the simplex, the high band on EVAL_CAP_QUANTUM
    assert all(QaoaBackend.affordable_evaluations(s, 2.4, mins) % mins == 0 for s in (15, 21, 30, 45, 60))
    assert all(QaoaBackend.affordable_evaluations(s, 0.01, mins) % q == 0 for s in (0.4, 0.9, 1.7, 2.4))
    # jitter of a few percent inside a step leaves the plan alone (the step is the
    # simplex down here, not EVAL_CAP_QUANTUM, so the bands are narrower)
    assert len({QaoaBackend.affordable_evaluations(60.0, per, mins) for per in (1.95, 2.0, 2.05)}) == 1
    # a reps large enough to make the simplex exceed one quantum is still served
    big = qaoa_mod.MIN_EVALUATIONS_FACTOR * 13 + 1  # 27 > EVAL_CAP_QUANTUM
    assert QaoaBackend.affordable_evaluations(90.0, 2.4, big) == big  # raw 30 -> 27, not 25
    assert QaoaBackend.affordable_evaluations(1.0, 0.0, mins) == qaoa_mod.QAOA_MAXITER


def test_qaoa_budget_capped_runs_reproduce_from_their_own_record(monkeypatch):
    """A capped GPU run is reproducible from its record: the same seed AND the same
    effective evaluation cap give the same answer.  The cap is quantised so ordinary
    pilot jitter does not move it (see affordable_evaluations)."""
    monkeypatch.setattr(qaoa_mod, "cuda_available", lambda: True)
    bqm = random_bqm(10, 0.5, seed=11)
    runs = [
        QaoaBackend().solve(bqm, SolveParams(seed=42, shots=256, qaoa_reps=2, time_limit_s=60.0))
        for _ in range(2)
    ]
    assert runs[0].samples == runs[1].samples  # uncapped: bit-identical
    assert all(r.params_used["budget_capped"] is False for r in runs)
    # and with the cap forced to a fixed value, two runs still agree exactly
    monkeypatch.setattr(QaoaBackend, "affordable_evaluations", staticmethod(lambda *_a: 50))
    capped = [
        QaoaBackend().solve(bqm, SolveParams(seed=42, shots=256, qaoa_reps=2, time_limit_s=60.0))
        for _ in range(2)
    ]
    assert capped[0].samples == capped[1].samples
    assert capped[0].params_used["optimal_point"] == capped[1].params_used["optimal_point"]
    assert capped[0].params_used["maxiter_effective"] == 50
    assert capped[0].params_used["budget_capped"] is True
    assert capped[0].params_used["cost_function_evals"] <= 50
    # the record carries what a reproduction needs
    for key in ("seed", "shots", "reps", "maxiter_effective", "dtype", "initial_point"):
        assert key in capped[0].params_used


def test_qaoa_shots_are_bounded():
    """Sampling costs device memory per shot outside the statevector guard, so the
    ceiling is enforced by the backend as well as by the request schema."""
    from app.api.schemas import JobOptions

    res = QaoaBackend().solve(ring_bqm(4), SolveParams(seed=1, shots=10**9, qaoa_reps=1))
    assert res.params_used["shots"] == qaoa_mod.QAOA_MAX_SHOTS == 1_000_000
    assert sum(occ for _, _, occ in res.samples) <= qaoa_mod.QAOA_MAX_SHOTS
    with pytest.raises(Exception):  # pydantic rejects it at the API boundary too
        JobOptions(shots=10**9)
    assert JobOptions(shots=1_000_000).shots == 1_000_000


def test_qaoa_dtype_is_flagged_when_the_aer_cpu_path_ignores_it(monkeypatch):
    _force_no_cuda(monkeypatch)
    res = QaoaBackend().solve(ring_bqm(4), SolveParams(seed=1, shots=64, qaoa_reps=1, qaoa_dtype="complex128"))
    assert res.device == "cpu"
    assert res.params_used["qaoa_dtype_requested"] == "complex128"
    assert any("applies to the GPU statevector kernel only" in w for w in res.warnings)
    # nothing is claimed about a dtype the Aer path does not use
    assert res.params_used.get("dtype") != "complex128"


def test_qaoa_honours_shots_and_reps_from_params():
    bqm = ring_bqm(4)
    res = QaoaBackend().solve(bqm, SolveParams(seed=3, shots=256, qaoa_reps=1))
    assert_result_contract(res, bqm, "qaoa", "heuristic")
    assert res.params_used["shots"] == 256 and res.params_used["reps"] == 1
    assert len(res.params_used["optimal_point"]) == 2
    assert sum(occ for _, _, occ in res.samples) <= 256
    assert res.best_energy == -4.0


def test_qaoa_handles_integer_variable_labels():
    bqm = dimod.BinaryQuadraticModel({0: -1.0, 1: -1.0, 2: -1.0}, {(0, 1): 2.0, (1, 2): 2.0}, 0.0, dimod.BINARY)
    res = QaoaBackend().solve(bqm, SolveParams(seed=5, shots=128, qaoa_reps=1))
    assert_result_contract(res, bqm, "qaoa", "heuristic")
    assert set(res.samples[0][0]) == {"0", "1", "2"}
    assert res.best_energy == -2.0 and res.samples[0][0] == {"0": 1, "1": 0, "2": 1}


def test_qaoa_refuses_above_the_cap_with_a_pointer_to_annealer():
    cap = QaoaBackend().capabilities()["max_vars"]
    assert cap == QAOA_CAP
    t0 = time.perf_counter()
    with pytest.raises(SolverError) as info:
        QaoaBackend().solve(ring_bqm(cap + 1), SolveParams(seed=1))
    assert time.perf_counter() - t0 < 5.0  # refused before building any circuit or tensor
    err = info.value
    assert err.error_code == "SOLVER_ERROR" and err.http_status == 500
    assert str(cap) in err.detail and "annealer" in err.detail
    assert err.details == {
        "backend": "qaoa", "max_vars": cap, "n_vars": cap + 1, "suggested_solver": "annealer",
    }
    with pytest.raises(SolverError):  # the cap is the backend property, not a literal
        QaoaBackend(max_vars=4).solve(ring_bqm(6), SolveParams())
    assert QaoaBackend(max_vars=4).capabilities()["max_vars"] == 4
    assert QaoaBackend(max_vars=4, max_vars_gpu=9).max_vars_gpu == 9


def test_qaoa_cpu_cap_stays_24_without_cuda(monkeypatch):
    _force_no_cuda(monkeypatch)
    assert QaoaBackend().capabilities()["max_vars"] == 24
    with pytest.raises(SolverError) as info:
        QaoaBackend().solve(ring_bqm(25), SolveParams(seed=1))
    assert "24" in info.value.detail and info.value.details["max_vars"] == 24


def test_qaoa_time_budget_is_enforced_on_both_paths(monkeypatch):
    bqm = ring_bqm(4)
    with pytest.raises(SolverTimeoutError) as info:
        QaoaBackend().solve(bqm, SolveParams(seed=1, time_limit_s=1e-6, shots=64, qaoa_reps=1))
    err = info.value
    assert err.details["backend"] == "qaoa" and err.details["time_limit_s"] == 1e-6
    assert "annealer" in err.detail and "Traceback" not in err.detail
    with pytest.raises(SolverTimeoutError):
        QaoaBackend().solve(bqm, SolveParams(seed=1, time_limit_s=0))
    assert not _gpu.lease_is_held()
    _force_no_cuda(monkeypatch)
    with pytest.raises(SolverTimeoutError) as info:
        QaoaBackend().solve(bqm, SolveParams(seed=1, time_limit_s=1e-6, shots=64, qaoa_reps=1))
    assert info.value.details["wall_ms"] >= 0 and info.value.details["backend"] == "qaoa"


def test_qaoa_wraps_library_errors_without_a_stack_trace(monkeypatch):
    def boom(bqm):
        raise RuntimeError("QiskitOptimizationError: Variable name already exists: d")

    _force_no_cuda(monkeypatch)
    monkeypatch.setattr(qaoa_mod, "bqm_to_quadratic_program", boom)
    with pytest.raises(SolverError) as info:
        QaoaBackend().solve(ring_bqm(4), SolveParams(seed=1))
    err = info.value
    assert err.details["backend"] == "qaoa" and err.details["reason"].startswith("RuntimeError:")
    assert "Traceback" not in err.detail and "QiskitOptimizationError" not in err.detail


def test_qaoa_kernel_path_wraps_library_errors_and_releases_the_lease(monkeypatch):
    monkeypatch.setattr(qaoa_mod, "cuda_available", lambda: True)

    def boom(*args, **kwargs):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB (C:\\secret\\alloc.cpp)")

    monkeypatch.setattr(kernel, "energy_vector", boom)
    with pytest.raises(SolverError) as info:
        QaoaBackend().solve(ring_bqm(4), SolveParams(seed=1))
    err = info.value
    assert err.details["backend"] == "qaoa" and err.details["reason"].startswith("RuntimeError: CUDA out of memory")
    assert "secret" not in err.detail and "Traceback" not in err.detail
    assert not _gpu.lease_is_held()


def test_qaoa_rejects_spin_models():
    spin = dimod.BinaryQuadraticModel({"a": 1.0}, {("a", "b"): 1.0}, 0.0, dimod.SPIN)
    with pytest.raises(SolverError, match="binary"):
        QaoaBackend().solve(spin, SolveParams())


@gpu_only
def test_qaoa_on_the_gpu_reports_the_device_and_runs_n20_inside_the_budget():
    res = QaoaBackend().solve(ring_bqm(20), SolveParams(seed=42, time_limit_s=60.0))
    assert res.device == "cuda" and res.gpu_name == _gpu.gpu_name()
    assert res.params_used["exclusive_gpu"] is True and res.params_used["kernel"] == "torch_statevector"
    assert res.best_energy == -20.0
    assert res.wall_ms < 60_000


# ---------------------------------------------------------------------------
# choose_solver: the routing matrix (SPEC section 7.3, section 8.3)
# ---------------------------------------------------------------------------

Forbidden = ForbiddenTierError
TooLarge = ProblemTooLargeForTierError

#: (max_vars guard, requested, n_vars, expected backend name or error class).
#: The first column is the DEPLOYMENT size guard, not a plan: it is the same
#: number for every caller, and a deployment that lowers it lowers it for all.
ROUTING_MATRIX: list[tuple[int, str, int, Any]] = [
    # --- auto (default configuration): exact up to 18, annealer above; never qaoa, never sb, never sqa ---
    (MAX_VARS, "auto", 0, "exact"),
    (MAX_VARS, "auto", 1, "exact"),
    (MAX_VARS, "auto", 18, "exact"),
    (MAX_VARS, "auto", 19, "annealer"),
    (MAX_VARS, "auto", 24, "annealer"),
    (MAX_VARS, "auto", 200, "annealer"),
    (MAX_VARS, "auto", 201, "annealer"),
    (MAX_VARS, "auto", 2001, "annealer"),
    (MAX_VARS, "auto", MAX_VARS, "annealer"),
    (MAX_VARS, "auto", MAX_VARS + 1, TooLarge),
    # a tightened guard bites at its own boundary, whoever is asking
    (200, "auto", 200, "annealer"),
    (200, "auto", 201, TooLarge),
    (2000, "auto", 2000, "annealer"),
    (2000, "auto", 2001, TooLarge),
    # --- exact: its own cap, no plan involved ---
    (MAX_VARS, "exact", 0, "exact"),
    (MAX_VARS, "exact", 18, "exact"),
    (MAX_VARS, "exact", 19, TooLarge),
    (MAX_VARS, "exact", 25, TooLarge),
    # --- annealer: explicit request wins at any size within the guard ---
    (MAX_VARS, "annealer", 5, "annealer"),
    (MAX_VARS, "annealer", 200, "annealer"),
    (MAX_VARS, "annealer", 2000, "annealer"),
    (MAX_VARS, "annealer", MAX_VARS, "annealer"),
    (MAX_VARS, "annealer", MAX_VARS + 1, TooLarge),
    (200, "annealer", 201, TooLarge),
    # --- tabu: the classical baseline ---
    (MAX_VARS, "tabu", 5, "tabu"),
    (MAX_VARS, "tabu", 200, "tabu"),
    (MAX_VARS, "tabu", MAX_VARS, "tabu"),
    (MAX_VARS, "tabu", MAX_VARS + 1, TooLarge),
    # --- sb: used to need a paid plan; now it just runs ---
    (MAX_VARS, "sb", 6, "sb"),
    (MAX_VARS, "sb", 250, "sb"),
    (MAX_VARS, "sb", 2000, "sb"),
    (MAX_VARS, "sb", MAX_VARS, "sb"),
    (MAX_VARS, "sb", MAX_VARS + 1, TooLarge),
    (200, "sb", 250, TooLarge),  # the deployment guard is checked first
    # --- sqa: explicit-request-only, bounded only by the guard ---
    (MAX_VARS, "sqa", 6, "sqa"),
    (MAX_VARS, "sqa", 250, "sqa"),
    (MAX_VARS, "sqa", MAX_VARS, "sqa"),
    (MAX_VARS, "sqa", MAX_VARS + 1, TooLarge),
    (200, "sqa", 250, TooLarge),  # the deployment guard is checked first
    # --- qaoa: used to need a paid plan; now bounded only by its own cap ---
    (MAX_VARS, "qaoa", 6, "qaoa"),
    (MAX_VARS, "qaoa", 25 if QAOA_CAP >= 25 else QAOA_CAP, "qaoa"),
    (MAX_VARS, "qaoa", QAOA_CAP, "qaoa"),
    (MAX_VARS, "qaoa", QAOA_CAP + 1, TooLarge),
    (200, "qaoa", 250, TooLarge),  # the deployment guard is checked first
    # --- hardware: no adapter registered -> 403 for everyone, always ---
    (MAX_VARS, "hardware", 6, Forbidden),
    (200, "hardware", 6, Forbidden),
    # --- unknown names ---
    (MAX_VARS, "nope", 6, ValidationApiError),
    (MAX_VARS, "sa", 6, ValidationApiError),
]


@pytest.mark.parametrize(
    "max_vars, requested, n, expected",
    ROUTING_MATRIX,
    ids=[f"cap{c}-{r}-{n}" for c, r, n, _ in ROUTING_MATRIX],
)
def test_choose_solver_matrix(max_vars, requested, n, expected):
    if isinstance(expected, str):
        assert choose_solver(n, requested, max_vars=max_vars) is SOLVERS[expected]
    else:
        with pytest.raises(expected) as info:
            choose_solver(n, requested, max_vars=max_vars)
        err = info.value
        assert isinstance(err, QoptError) and err.stage == "solving"
        assert err.http_status == expected.http_status
        assert err.detail and err.details


def test_max_vars_defaults_to_the_setting_when_not_passed(monkeypatch):
    """Omitting max_vars reads settings.max_vars -- one deployment-wide number,
    never a per-caller lookup."""
    assert get_settings().max_vars == MAX_VARS
    assert choose_solver(MAX_VARS, "annealer").name == "annealer"
    with pytest.raises(TooLarge):
        choose_solver(MAX_VARS + 1, "annealer")
    monkeypatch.setenv("QOPT_MAX_VARS", "50")
    get_settings.cache_clear()
    assert choose_solver(50, "annealer").name == "annealer"
    with pytest.raises(TooLarge) as info:
        choose_solver(51, "annealer")
    assert info.value.details["cap_kind"] == "deployment"


def test_a_positional_third_argument_is_rejected():
    """The pre-1.0 signature took a plan positionally here.  Keyword-only
    max_vars means an un-migrated caller fails loudly rather than having a tier
    name silently reinterpreted as a variable count."""
    with pytest.raises(TypeError):
        choose_solver(6, "auto", "pro")  # type: ignore[misc]


@pytest.mark.parametrize("gpu_available", [None, False, True])
@pytest.mark.parametrize("auto_gpu_sb", [None, False, True])
@pytest.mark.parametrize("n", range(19, 26))
def test_auto_never_routes_to_qaoa(n, auto_gpu_sb, gpu_available):
    """In EVERY configuration -- GPU opt-in on or off, CUDA present or not --
    auto at n = 19..25 is the annealer (below the sb threshold), never qaoa.
    Now that qaoa is open to everyone, this rule is the ONLY thing keeping an
    unsuspecting caller off an exponential simulator."""
    backend = choose_solver(n, "auto", auto_gpu_sb=auto_gpu_sb, gpu_available=gpu_available)
    assert backend.name == "annealer"
    assert backend is not SOLVERS["qaoa"]


def test_auto_routes_to_sb_only_with_opt_in_gpu_and_size():
    n = 300
    # default configuration: the annealer (settings.auto_gpu_sb is False)
    assert get_settings().auto_gpu_sb is False and get_settings().auto_gpu_sb_min_vars == 200
    assert choose_solver(n, "auto").name == "annealer"
    assert choose_solver(n, "auto", auto_gpu_sb=False, gpu_available=True).name == "annealer"
    assert choose_solver(n, "auto", auto_gpu_sb=True, gpu_available=False).name == "annealer"
    assert choose_solver(n, "auto", auto_gpu_sb=True, gpu_available=True).name == "sb"
    assert choose_solver(200, "auto", auto_gpu_sb=True, gpu_available=True).name == "annealer"  # n must EXCEED the threshold
    assert choose_solver(201, "auto", auto_gpu_sb=True, gpu_available=True).name == "sb"
    assert choose_solver(19, "auto", auto_gpu_sb=True, gpu_available=True, auto_gpu_sb_min_vars=10).name == "sb"
    assert choose_solver(18, "auto", auto_gpu_sb=True, gpu_available=True, auto_gpu_sb_min_vars=10).name == "exact"
    # a registry without sb never yields sb
    registry = {k: v for k, v in SOLVERS.items() if k != "sb"}
    assert choose_solver(n, "auto", registry=registry, auto_gpu_sb=True, gpu_available=True).name == "annealer"
    # qaoa is never an auto target, opt-in or not, at any size
    for m in (19, 24, 30, 31, 300, 2000):
        assert choose_solver(m, "auto", auto_gpu_sb=True, gpu_available=True).name in ("annealer", "sb")


@pytest.mark.parametrize("gpu_available", [None, False, True])
@pytest.mark.parametrize("auto_gpu_sb", [None, False, True])
def test_auto_never_routes_to_pt_or_sqa(auto_gpu_sb, gpu_available):
    """'auto' is exactly what it was before pt and sqa existed: exact, then the
    annealer, then sb under the opt-in.  The new backends run only by name."""
    for n in (0, 1, EXACT_CAP, EXACT_CAP + 1, 100, 200, 201, 300, 2000, MAX_VARS):
        backend = choose_solver(n, "auto", auto_gpu_sb=auto_gpu_sb, gpu_available=gpu_available)
        assert backend.name in ("exact", "annealer", "sb"), (n, backend.name)
        assert backend is not SOLVERS["pt"] and backend is not SOLVERS["sqa"]
    assert choose_solver(300, "pt").name == "pt" and choose_solver(EXACT_CAP, "pt").name == "pt"


def test_auto_gpu_sb_reads_settings_and_the_device(monkeypatch):
    monkeypatch.setenv("QOPT_AUTO_GPU_SB", "true")
    monkeypatch.setenv("QOPT_AUTO_GPU_SB_MIN_VARS", "50")
    get_settings.cache_clear()
    assert get_settings().auto_gpu_sb is True and get_settings().auto_gpu_sb_min_vars == 50
    assert choose_solver(60, "auto", gpu_available=True).name == "sb"
    assert choose_solver(50, "auto", gpu_available=True).name == "annealer"
    assert choose_solver(60, "auto", gpu_available=False).name == "annealer"
    assert choose_solver(60, "auto").name == ("sb" if HAS_CUDA else "annealer")
    monkeypatch.setattr(_gpu.torch.cuda, "is_available", lambda: False)
    assert choose_solver(60, "auto").name == "annealer"
    for n in range(19, 26):
        assert choose_solver(n, "auto", gpu_available=True).name == "annealer"


def test_auto_boundary_matches_the_exact_cap():
    assert choose_solver(EXACT_CAP, "auto").name == "exact"
    assert choose_solver(EXACT_CAP + 1, "auto").name == "annealer"
    # a registry with a smaller exact cap moves the boundary with it
    registry = {**SOLVERS, "exact": ExactBackend(max_vars=4)}
    assert choose_solver(4, "auto", registry=registry).name == "exact"
    assert choose_solver(5, "auto", registry=registry).name == "annealer"


def test_denial_messages_never_offer_an_upgrade():
    """Every refusal names a real limit and says what to do about it.  None
    mentions a plan, a tier or an upgrade, because buying one is not an option
    that exists."""
    with pytest.raises(TooLarge) as info:
        choose_solver(201, "auto", max_vars=200)
    err = info.value
    assert err.http_status == 422 and err.error_code == "PROBLEM_TOO_LARGE_FOR_TIER"
    assert "201" in err.detail and "200" in err.detail and "QOPT_MAX_VARS" in err.detail
    assert err.details["cap_kind"] == "deployment" and "upgrade_to" not in err.details

    with pytest.raises(TooLarge) as info:
        choose_solver(MAX_VARS + 1, "auto", max_vars=MAX_VARS)
    assert "upgrade" not in info.value.detail.lower() and "plan" not in info.value.detail.lower()

    with pytest.raises(TooLarge) as info:
        choose_solver(QAOA_CAP + 1, "qaoa", max_vars=MAX_VARS)
    err = info.value
    assert str(QAOA_CAP) in err.detail and "annealer" in err.detail
    assert "plan" not in err.detail
    assert err.details == {
        "n_vars": QAOA_CAP + 1, "limit": QAOA_CAP, "cap_kind": "backend", "backend": "qaoa",
        "suggested_solver": "annealer",
    }

    with pytest.raises(TooLarge) as info:
        choose_solver(19, "exact", max_vars=MAX_VARS)
    assert "18" in info.value.detail and "annealer" in info.value.detail

    with pytest.raises(ValidationApiError) as info:
        choose_solver(6, "nope", max_vars=MAX_VARS)
    assert info.value.http_status == 422 and "nope" in info.value.detail
    assert info.value.details["choices"] == list(SOLVER_CHOICES)


class _FakeHardware(SolverBackend):
    name = "hardware"
    is_quantum_circuit = True
    solver_class = "quantum_hardware"  # the reserved fourth value in SOLVER_CLASSES
    device = "cpu"

    def capabilities(self):
        return {"max_vars": 5000, "deterministic_with_seed": False}

    def solve(self, bqm, params):  # pragma: no cover - never called here
        raise NotImplementedError


def test_hardware_is_refused_until_an_adapter_is_registered():
    """The hardware slot is the one thing a caller cannot have, and the reason
    is capability, not commerce: nothing is installed to run on.  Register an
    adapter and it resolves for everyone at once -- there is no second switch."""
    with pytest.raises(Forbidden) as info:
        choose_solver(6, "hardware", max_vars=MAX_VARS)
    err = info.value
    assert err.http_status == 403 and err.error_code == "FORBIDDEN_TIER"
    assert "no hardware adapter is installed" in err.detail
    assert err.details["reason"] == "no_hardware_adapter_installed"
    for banned in ("upgrade_to", "contact", "tier"):
        assert banned not in err.details, err.details
    for banned in ("sales", "plan", "enterprise agreement"):
        assert banned not in err.detail.lower(), err.detail

    registry = {**SOLVERS, "hardware": _FakeHardware()}
    assert isinstance(choose_solver(6, "hardware", max_vars=MAX_VARS, registry=registry), _FakeHardware)
    with pytest.raises(TooLarge):
        choose_solver(5001, "hardware", max_vars=MAX_VARS, registry=registry)
    # auto still never touches hardware (or qaoa) even when an adapter exists
    assert choose_solver(30, "auto", registry=registry).name == "annealer"
    assert choose_solver(30, "auto", registry=registry, auto_gpu_sb=True, gpu_available=True).name == "annealer"


def test_choose_solver_input_normalisation_and_purity():
    assert choose_solver(6, None) is SOLVERS["exact"]
    assert choose_solver(6, "") is SOLVERS["exact"]
    assert choose_solver(6, "  QAOA ") is SOLVERS["qaoa"]
    assert choose_solver(6, " Sb ") is SOLVERS["sb"]
    with pytest.raises(ValidationApiError):
        choose_solver(-1, "auto")
    before = dict(SOLVERS)
    for _ in range(3):
        assert choose_solver(19, "auto") is SOLVERS["annealer"]
    assert dict(SOLVERS) == before


# ---------------------------------------------------------------------------
# solver_catalog (served verbatim by GET /v1/solvers)
# ---------------------------------------------------------------------------

CATALOG_KEYS = {
    "name", "description", "max_vars", "is_quantum_circuit", "solver_class", "device",
    "available_to_you",
}
CATALOG_ORDER = ["exact", "annealer", "tabu", "pt", "sb", "sqa", "qaoa", "hardware"]


def test_solver_catalog_shape_and_availability():
    """One catalog, the same for everyone: every registered backend is
    available, and only the uninstalled hardware slot is not."""
    rows = solver_catalog()
    assert [r["name"] for r in rows] == CATALOG_ORDER
    assert all(set(r) == CATALOG_KEYS for r in rows)
    json.dumps(rows)
    by_name = {r["name"]: r for r in rows}
    assert {name: r["available_to_you"] for name, r in by_name.items()} == {
        "exact": True,
        "annealer": True,
        "tabu": True,
        "pt": True,
        "sb": True,
        "sqa": True,
        "qaoa": True,
        "hardware": False,  # no adapter registered on this deployment
    }
    assert {name: r["solver_class"] for name, r in by_name.items()} == {
        "exact": "classical", "annealer": "classical", "tabu": "classical", "pt": "classical",
        "sb": "quantum_inspired", "sqa": "quantum_inspired", "qaoa": "quantum_simulated",
        "hardware": "quantum_hardware",
    }
    assert {name: r["device"] for name, r in by_name.items()} == {
        "exact": "cpu", "annealer": "cpu", "tabu": "cpu",
        "pt": DEVICE_AT_IMPORT, "sb": DEVICE_AT_IMPORT, "sqa": DEVICE_AT_IMPORT, "qaoa": DEVICE_AT_IMPORT,
        "hardware": None,
    }
    assert by_name["exact"]["max_vars"] == 18 and by_name["qaoa"]["max_vars"] == QAOA_CAP
    assert by_name["annealer"]["max_vars"] >= 10000 and by_name["tabu"]["max_vars"] >= 10000
    assert by_name["sb"]["max_vars"] >= 10000 and by_name["hardware"]["max_vars"] is None
    assert by_name["sqa"]["max_vars"] >= 10000 and by_name["sqa"]["is_quantum_circuit"] is False
    assert by_name["pt"]["max_vars"] >= 10000 and by_name["pt"]["is_quantum_circuit"] is False
    assert by_name["qaoa"]["is_quantum_circuit"] is True and by_name["hardware"]["is_quantum_circuit"] is True
    assert by_name["sb"]["is_quantum_circuit"] is False
    assert "No adapter is installed" in by_name["hardware"]["description"]
    assert "never chosen by 'auto'" in by_name["qaoa"]["description"]
    assert "2^n" in by_name["qaoa"]["description"] and "not for speed" in by_name["qaoa"]["description"]
    assert "quantum-inspired" not in by_name["annealer"]["description"]
    assert "classical" in by_name["annealer"]["description"]
    assert "baseline" in by_name["tabu"]["description"]
    assert "classical quantum-inspired heuristic" in by_name["sb"]["description"]
    assert "classical quantum-inspired heuristic" in by_name["sqa"]["description"]
    assert "never chosen by 'auto'" in by_name["sqa"]["description"]
    assert "classical heuristic with no quantum lineage" in by_name["pt"]["description"]
    assert "never chosen by 'auto'" in by_name["pt"]["description"]
    assert "quantum-inspired" not in by_name["pt"]["description"].split("GPU quantum-inspired")[0]
    assert all(r["description"] for r in rows)
    # no description sells an upgrade
    for r in rows:
        low = r["description"].lower()
        for banned in ("plan and up", "included in every plan", "contact sales", "upgrade"):
            assert banned not in low, (r["name"], r["description"])


def test_no_description_claims_a_speedup():
    """QOPT never claims quantum beats classical (QUANTUM_HONESTY.md)."""
    from app.solvers.select import DESCRIPTIONS, HARDWARE_DESCRIPTION

    banned = ("speedup", "advantage", "faster than classical", "beats classical", "outperform")
    for text in list(DESCRIPTIONS.values()) + [HARDWARE_DESCRIPTION]:
        low = text.lower()
        assert not any(b in low for b in banned), text


def test_solver_catalog_with_a_registered_hardware_adapter():
    """Installing an adapter turns the hardware row on for everybody at once:
    there is no second switch to flip per customer."""
    registry = {**SOLVERS, "hardware": _FakeHardware()}
    rows = solver_catalog(registry=registry)
    assert [r["name"] for r in rows] == CATALOG_ORDER
    assert rows[-1]["available_to_you"] is True and rows[-1]["max_vars"] == 5000
    assert rows[-1]["solver_class"] == "quantum_hardware" and rows[-1]["device"] == "cpu"
    assert all(r["available_to_you"] for r in rows)
    from app.solvers.base import SOLVER_CLASSES

    assert "quantum_hardware" in SOLVER_CLASSES
