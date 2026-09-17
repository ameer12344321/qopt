"""Backend C -- QAOA, statevector-simulated (SPEC section 7.2; INTEROP_NOTES sections 4 and 6).

Explicit-request-only quantum-algorithm readiness path: choose_solver never
routes 'auto' here (audit finding S-2: at n=20 the annealer found the optimum
in 0.08 s where QAOA returned a 22% worse answer in 10.3 s).
Statevector simulation costs 2^n memory and is exponentially slower as the
problem grows; it exists to validate the formulation and demonstrate
readiness, not for speed.

Two execution paths, one contract:

* **GPU (CUDA present)** -- ``qiskit-aer-gpu`` publishes Linux-only wheels
  (INTEROP_NOTES section 6) and is never used; whenever a CUDA device is
  present (on any OS) the circuit is simulated by the purpose-built torch
  kernel in ``solvers/_qaoa_kernel.py``: E(z) precomputed
  once on the device, cost layer = elementwise exp(-i gamma E), mixer =
  RX(2 beta) per qubit on the (2,)*n view, <E> = sum |psi|^2 E, scipy COBYLA
  (maxiter 200, sized down to what fits 0.8 x the remaining budget after a
  timed pilot evaluation -- scipy's COBYLA ``maxiter`` is a cap on function
  evaluations, INTEROP_NOTES 6.5) over (gamma, beta) from the same seeded
  initial point the Aer path draws, ``shots`` samples from |psi|^2.  Aer stays the oracle: the
  kernel is required to match Aer's CPU statevector to 1e-5 (tests).  Cap
  ``settings.qaoa_max_vars_gpu`` (30), always subject to the free-memory
  guard, which refuses with the GB figure and the largest n this GPU affords.
  Runs under the exclusive GPU lease (solvers/_gpu.py).
* **CPU (no CUDA device)** -- the pinned Qiskit Aer chain, unchanged
  (INTEROP_NOTES 4.1/4.2/4.7): QuadraticProgram by direct construction,
  ``SamplerV2`` + explicit transpile, ``MinimumEigenOptimizer(QAOA(...))``;
  cap ``settings.qaoa_max_vars`` (24).  The result records ``device: "cpu"``
  and a warning, never a silent fallback.

Reading the Aer result: occurrences come from min_eigen_solver_result.eigenstate
({little-endian bitstring: counts/shots}); result.samples is a strict subset
(single-shot states are dropped by a 1e-6 threshold on a squared frequency --
the quirk in INTEROP_NOTES 4.5), so every sampled state is scored here with
bqm.energy and the true best sampled energy is reported.

qiskit is imported lazily (about 5 s cold) so importing app.solvers stays cheap
for the rest of the system.  algorithm_globals.random_seed is process-global
state, so Aer solves are serialized through a module lock (the worker pool
runs threads); annealer/exact/tabu runs are unaffected.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any, Optional

import dimod
import numpy as np

from app.config import get_settings
from app.errors import ProblemTooLargeForTierError, SolverError, SolverTimeoutError
from app.solvers import _qaoa_kernel as kernel
from app.solvers._common import (
    TOP_K,
    base_params_used,
    clamp,
    effective_seed,
    finalize_rows,
    library_errors,
    num_vars,
    require_binary,
    require_time_budget,
    trivial_result,
)
from app.solvers._gpu import (
    DEVICE_AT_IMPORT,
    cuda_available,
    cuda_mem_info,
    gpu_lease,
    gpu_name,
    require_torch,
    torch,
    torch_available,
)
from app.solvers.base import SolveParams, SolveResult, SolverBackend

QAOA_MAXITER = 200
QAOA_DEFAULT_SHOTS = 1024
#: Sampling costs ~56 bytes of device memory per shot (the draw plus its chunk
#: bookkeeping), outside the statevector the memory guard sizes; this ceiling
#: keeps an extreme request from exhausting the card.  Mirrored in JobOptions.
QAOA_MAX_SHOTS = 1_000_000
QAOA_DEFAULT_REPS = 2
TRANSPILE_OPTIMIZATION_LEVEL = 1
COBYLA_RHOBEG = 1.0
#: Keep this much of the free device memory untouched by the memory guard.
MEMORY_MARGIN_BYTES = 128 * 2**20
#: COBYLA needs about 2p+1 evaluations to build its first simplex; if even
#: those do not fit the budget the run is refused after the timing pilot.
MIN_EVALUATIONS_FACTOR = 2
#: Fraction of the remaining budget the sized optimizer run may plan to use.
BUDGET_SAFETY = 0.8
#: The budget-derived evaluation cap is rounded DOWN to a multiple of this, so
#: pilot timing jitter does not silently change a seeded run's answer.
EVAL_CAP_QUANTUM = 25

_QAOA_LOCK = threading.Lock()
_QISKIT: Optional[SimpleNamespace] = None

NO_GPU_WARNING = (
    "No CUDA device is available on this deployment: QAOA ran on the Qiskit Aer CPU "
    "statevector simulator instead of the GPU kernel. The result is valid; only the "
    "execution device differs."
)


class _DeadlineHit(Exception):
    pass


def _qiskit() -> SimpleNamespace:
    """Lazy, cached import of the qiskit chain (INTEROP_NOTES 4.1 import lines)."""
    global _QISKIT
    if _QISKIT is None:
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import SamplerV2
        from qiskit_algorithms.minimum_eigensolvers import QAOA
        from qiskit_algorithms.optimizers import COBYLA
        from qiskit_algorithms.utils import algorithm_globals
        from qiskit_optimization import QuadraticProgram
        from qiskit_optimization.algorithms import MinimumEigenOptimizer

        _QISKIT = SimpleNamespace(
            generate_preset_pass_manager=generate_preset_pass_manager,
            AerSimulator=AerSimulator,
            SamplerV2=SamplerV2,
            QAOA=QAOA,
            COBYLA=COBYLA,
            algorithm_globals=algorithm_globals,
            QuadraticProgram=QuadraticProgram,
            MinimumEigenOptimizer=MinimumEigenOptimizer,
        )
    return _QISKIT


def bqm_to_quadratic_program(bqm: dimod.BinaryQuadraticModel) -> Any:
    """Direct construction (INTEROP_NOTES 4.2): objective identical to the BQM
    energy for every assignment; variable order == list(bqm.variables)."""
    q = _qiskit()
    qp = q.QuadraticProgram("bqm")
    for v in bqm.variables:
        qp.binary_var(name=str(v))
    qp.minimize(
        constant=float(bqm.offset),
        linear={str(v): float(b) for v, b in bqm.linear.items()},
        quadratic={(str(u), str(v)): float(b) for (u, v), b in bqm.quadratic.items()},
    )
    return qp


class QaoaBackend(SolverBackend):
    name = "qaoa"
    is_quantum_circuit = True
    solver_class = "quantum_simulated"
    device = DEVICE_AT_IMPORT

    def __init__(self, max_vars: Optional[int] = None, max_vars_gpu: Optional[int] = None) -> None:
        """max_vars=None reads settings.qaoa_max_vars (CPU/Aer) and
        settings.qaoa_max_vars_gpu (GPU kernel) at call time (env-overridable)."""
        self._max_vars = max_vars
        self._max_vars_gpu = max_vars_gpu

    # -- caps -----------------------------------------------------------------

    @property
    def max_vars_cpu(self) -> int:
        if self._max_vars is not None:
            return int(self._max_vars)
        return int(get_settings().qaoa_max_vars)

    @property
    def max_vars_gpu(self) -> int:
        if self._max_vars_gpu is not None:
            return int(self._max_vars_gpu)
        if self._max_vars is not None:  # an explicit CPU cap also bounds the GPU path
            return int(self._max_vars)
        return int(get_settings().qaoa_max_vars_gpu)

    @staticmethod
    def on_gpu() -> bool:
        return torch_available() and cuda_available()

    @staticmethod
    def affordable_evaluations(remaining_s: float, per_eval_s: float, min_evals: int = 0) -> int:
        """Circuit evaluations that fit in BUDGET_SAFETY x remaining_s (pure
        arithmetic, no clock): the GPU path sizes COBYLA's maxiter (which scipy
        defines as the maximum number of function evaluations) to the budget,
        the same discipline as the annealer's num_reads cap.

        The answer is quantised to EVAL_CAP_QUANTUM so ordinary timing jitter in
        the pilot does not change it: without that, two runs of the same seeded
        job under a binding budget stop after different evaluation counts and
        return different answers (a capped run is otherwise reproducible only
        from its own record, which is why maxiter_effective is in params_used).

        Below one whole quantum the unit becomes ``min_evals``, COBYLA's own
        first simplex (2p+1), instead of rounding down to zero.  One evaluation
        can cost an appreciable slice of the whole budget -- n near the GPU cap
        on a card large enough to reach it: 2.4 s per evaluation at n=30, where
        a 60 s budget affords 20 -- and rounding that band to zero refused the
        solve with "cannot fit even the {min_evals} evaluations COBYLA needs"
        while it plainly could.  The low band is a fixed step of its own, so
        pilot jitter cannot move it either."""
        if per_eval_s <= 0:
            return QAOA_MAXITER
        raw = int(max(remaining_s, 0.0) * BUDGET_SAFETY / per_eval_s)
        if raw >= QAOA_MAXITER:
            return QAOA_MAXITER
        capped = (raw // EVAL_CAP_QUANTUM) * EVAL_CAP_QUANTUM
        floor = int(min_evals)
        if floor > 0 and capped < floor <= raw:
            capped = (raw // floor) * floor
        return capped

    @property
    def max_vars(self) -> int:
        """The cap that applies on this machine right now."""
        return self.max_vars_gpu if self.on_gpu() else self.max_vars_cpu

    def capabilities(self) -> dict[str, Any]:
        return {"max_vars": self.max_vars, "deterministic_with_seed": True}

    # -- solve ----------------------------------------------------------------

    def solve(self, bqm: dimod.BinaryQuadraticModel, params: SolveParams) -> SolveResult:
        require_binary(bqm, self.name)
        n = num_vars(bqm)
        use_gpu = self.on_gpu()
        cap = self.max_vars_gpu if use_gpu else self.max_vars_cpu
        if n > cap:
            where = "on the GPU" if use_gpu else "on the CPU simulator"
            raise SolverError(
                f"QAOA {where} is capped at {cap} binary variables (statevector cost "
                f"doubles with every variable); this model has {n}. Use solver 'annealer' "
                "(or 'auto') for this size.",
                stage="solving",
                details={
                    "backend": self.name,
                    "max_vars": cap,
                    "n_vars": n,
                    "suggested_solver": "annealer",
                },
            )
        seed = effective_seed(params)
        # sampling allocates on the order of 56 B per shot on the device, so the
        # ceiling is enforced here as well as in the request schema
        shots = clamp(int(params.shots or QAOA_DEFAULT_SHOTS), 1, QAOA_MAX_SHOTS)
        reps = max(1, int(params.qaoa_reps or QAOA_DEFAULT_REPS))
        budget = require_time_budget(self.name, params.time_limit_s)

        params_used = base_params_used(params, seed, n)
        params_used.update(
            {
                "shots": shots,
                "reps": reps,
                "maxiter": QAOA_MAXITER,
                "optimizer": "COBYLA",
            }
        )
        if n == 0:
            params_used.update({"device": "cpu", "kernel": None})
            return trivial_result(self.name, bqm, params_used, "heuristic")

        if use_gpu:
            return self._solve_gpu(bqm, params, n=n, seed=seed, shots=shots, reps=reps, budget=budget, params_used=params_used)
        result = self._solve_aer(bqm, n=n, seed=seed, shots=shots, reps=reps, budget=budget, params_used=params_used)
        result.device = "cpu"
        result.warnings = [NO_GPU_WARNING]
        if params.qaoa_dtype:
            # the option selects the torch kernel's amplitude precision; Aer has its
            # own, so say so rather than appearing to have honoured the request
            result.params_used["qaoa_dtype_requested"] = str(params.qaoa_dtype)
            result.warnings.append(
                f"qaoa_dtype {params.qaoa_dtype!r} applies to the GPU statevector kernel only; "
                "this solve ran on the Qiskit Aer CPU simulator, which uses its own precision."
            )
        return result

    # -- GPU: the torch statevector kernel ------------------------------------

    def memory_guard(self, n: int, dtype: str, free_bytes: int, total_bytes: int, device_name: Optional[str]) -> int:
        """Refuse with PROBLEM_TOO_LARGE_FOR_TIER (a real memory limit, not a
        plan) when 2^n x (amplitude + E +
        workspace) does not fit the free device memory (minus a margin); returns
        the estimate.  Pure arithmetic so the policy is testable without a GPU."""
        estimate = kernel.estimate_bytes(n, dtype)
        usable = int(free_bytes) - MEMORY_MARGIN_BYTES
        if estimate > usable:
            max_n = kernel.max_affordable_n(free_bytes, dtype, MEMORY_MARGIN_BYTES)
            raise ProblemTooLargeForTierError(
                f"QAOA statevector simulation of {n} binary variables needs about "
                f"{estimate / 2**30:.2f} GiB of GPU memory in {dtype}, but only "
                f"{max(free_bytes, 0) / 2**30:.2f} GiB is free on this GPU"
                f"{' (' + device_name + ')' if device_name else ''} of "
                f"{total_bytes / 2**30:.2f} GiB. The largest model this GPU affords is "
                f"{max_n} variables in {dtype}. Reduce the problem size, or use solver "
                "'annealer', 'tabu' or 'sb'.",
                stage="solving",
                details={
                    "backend": self.name,
                    "n_vars": n,
                    "dtype": dtype,
                    "needed_bytes": int(estimate),
                    "needed_gib": round(estimate / 2**30, 3),
                    "free_bytes": int(free_bytes),
                    "total_bytes": int(total_bytes),
                    "max_vars_affordable": int(max_n),
                    "cap_kind": "gpu_memory",
                    "suggested_solver": "sb",
                },
            )
        return estimate

    def _solve_gpu(
        self,
        bqm: dimod.BinaryQuadraticModel,
        params: SolveParams,
        *,
        n: int,
        seed: int,
        shots: int,
        reps: int,
        budget: float,
        params_used: dict[str, Any],
    ) -> SolveResult:
        require_torch(self.name)
        dtype = str(params.qaoa_dtype or kernel.DEFAULT_DTYPE).strip().lower()
        if dtype not in kernel.DTYPES:
            raise SolverError(
                f"Unknown QAOA amplitude dtype {params.qaoa_dtype!r}; choose one of: "
                f"{', '.join(kernel.DTYPES)}.",
                stage="solving",
                details={"backend": self.name, "qaoa_dtype": params.qaoa_dtype, "choices": list(kernel.DTYPES)},
            )
        variables = list(bqm.variables)
        names = [str(v) for v in variables]
        params_used.update({"kernel": "torch_statevector", "dtype": dtype})
        warnings: list[str] = []
        from scipy.optimize import minimize  # scipy is pinned; local import keeps app.solvers cheap

        with gpu_lease(self.name, params.job_id, seed=seed, cancel_check=params.cancel_check) as lease:
            dev = torch.device(lease.device)
            if lease.device != "cuda":
                # the device vanished between on_gpu() and the lease: run the kernel on
                # host memory, but only up to the CPU cap (2^24 x 20 B = 335 MiB)
                if n > self.max_vars_cpu:
                    raise SolverError(
                        f"The CUDA device became unavailable before the solve started and the "
                        f"QAOA statevector of {n} variables is above the CPU cap of "
                        f"{self.max_vars_cpu}. Retry, or use solver 'annealer', 'tabu' or 'sb'.",
                        stage="solving",
                        details={"backend": self.name, "max_vars": self.max_vars_cpu, "n_vars": n, "suggested_solver": "sb"},
                    )
                warnings.append(
                    "The CUDA device became unavailable before the solve started: the QAOA "
                    "statevector kernel ran on the CPU (torch). The result is valid; only the "
                    "execution device differs."
                )
            t0 = time.perf_counter()  # the solver clock starts at lease acquisition
            deadline = t0 + budget
            estimate = kernel.estimate_bytes(n, dtype)
            if lease.device == "cuda":
                info = cuda_mem_info()
                if info is not None:
                    estimate = self.memory_guard(n, dtype, info[0], info[1], lease.gpu_name)
            params_used["memory_estimate_bytes"] = int(estimate)

            energies = psi = idx = None
            try:
                with library_errors(self.name, "the QAOA statevector run"):
                    energies = kernel.energy_vector(bqm, device=dev, dtype=dtype)
                    psi = kernel.plus_state(n, device=dev, dtype=dtype)
                    lease.keep.extend([energies, psi])
                    x0 = kernel.initial_point(seed, reps)
                    nfev = 0

                    def evaluate(theta: np.ndarray) -> float:
                        gammas, betas = kernel.split_point(theta, reps)
                        kernel.statevector(energies, n, gammas, betas, dtype=dtype, out=psi)
                        return kernel.expectation(psi, energies)

                    # --- pilot: one warm-up evaluation (first CUDA launches), one timed ---
                    evaluate(x0)
                    tp = time.perf_counter()
                    evaluate(x0)
                    per_eval_s = max(time.perf_counter() - tp, 1e-6)
                    remaining = deadline - time.perf_counter()
                    min_evals = MIN_EVALUATIONS_FACTOR * reps + 1  # COBYLA's first simplex
                    affordable = self.affordable_evaluations(remaining, per_eval_s, min_evals)
                    if affordable < min_evals:
                        raise SolverTimeoutError(
                            f"QAOA on the GPU cannot fit even the {min_evals} circuit evaluations "
                            f"COBYLA needs to start in the remaining {budget:.1f} s time budget "
                            f"(n={n}, reps={reps}; about {per_eval_s * 1000:.0f} ms per evaluation). "
                            "Increase time_limit_s, lower qaoa_reps, or use solver 'annealer', "
                            "'tabu' or 'sb'.",
                            stage="solving",
                            details={
                                "backend": self.name,
                                "time_limit_s": budget,
                                "ms_per_evaluation": round(per_eval_s * 1000, 3),
                                "min_evaluations": min_evals,
                            },
                        )
                    maxiter = min(QAOA_MAXITER, affordable)  # scipy COBYLA: maxiter == evaluations

                    def objective(theta: np.ndarray) -> float:
                        nonlocal nfev
                        if time.perf_counter() > deadline:  # backstop only: the cap above should hold
                            raise _DeadlineHit()
                        nfev += 1
                        return evaluate(theta)

                    try:
                        opt = minimize(
                            objective, x0, method="COBYLA",
                            options={"maxiter": maxiter, "rhobeg": COBYLA_RHOBEG},
                        )
                    except _DeadlineHit:
                        raise SolverTimeoutError(
                            f"QAOA on the GPU ran out of its {budget:.1f} s time budget "
                            f"(n={n}, reps={reps}; about {per_eval_s * 1000:.0f} ms per circuit "
                            f"evaluation, {nfev} of {maxiter} evaluations done). Increase "
                            "time_limit_s, lower qaoa_reps, or use solver 'annealer', 'tabu' or 'sb'.",
                            stage="solving",
                            details={
                                "backend": self.name,
                                "time_limit_s": budget,
                                "ms_per_evaluation": round(per_eval_s * 1000, 3),
                                "cost_function_evals": nfev,
                                "maxiter_effective": maxiter,
                            },
                        ) from None
                    theta = np.asarray(opt.x, dtype=float)
                    gammas, betas = kernel.split_point(theta, reps)
                    kernel.statevector(energies, n, gammas, betas, dtype=dtype, out=psi)
                    expectation = kernel.expectation(psi, energies)
                    gen = torch.Generator(device=dev)
                    gen.manual_seed(seed)
                    counts = kernel.sample_counts(psi, shots, gen)
                    idx = torch.as_tensor(sorted(counts), device=dev, dtype=torch.int64)
                    approx = energies[idx].tolist()
                    keys = sorted(counts)
                if lease.device == "cuda":
                    torch.cuda.synchronize()
                circuit_s = time.perf_counter() - t0
            finally:
                # drop every device tensor BEFORE the lease cleans up, on every path
                # (the closures see the same cells, so they hold nothing either)
                energies = psi = idx = None
                lease.keep.clear()

        # rows: every sampled state, ranked by the kernel's energy, then the top
        # candidates re-scored exactly with bqm.energy on the CPU
        order = sorted(range(len(keys)), key=lambda i: (approx[i], keys[i]))[:TOP_K]
        rows = []
        for i in order:
            bits = kernel.bits_of_index(keys[i], n)
            exact = float(bqm.energy(dict(zip(variables, bits))))
            rows.append((dict(zip(names, bits)), exact, int(counts[keys[i]])))
        rows = finalize_rows(rows)

        # the clock covers the CPU re-scoring too: it is part of the solve
        wall_s = time.perf_counter() - t0
        wall_ms = int(wall_s * 1000)
        overrun_ms = max(0, int((wall_s - budget) * 1000))
        params_used.update(lease.describe())
        params_used.update(
            {
                "initial_point": [float(v) for v in x0],
                "optimal_point": [float(v) for v in theta],
                # every circuit evaluation, the two pilots and the final restatevector
                # included -- not just the ones COBYLA asked for
                "cost_function_evals": int(nfev),
                "circuit_evaluations_total": int(nfev) + 3,
                "maxiter_effective": int(maxiter),
                "budget_capped": maxiter < QAOA_MAXITER,
                "budget_overrun_ms": overrun_ms,
                "circuit_ms": int(circuit_s * 1000),
                "expectation": float(expectation),
                "distinct_states_sampled": len(counts),
                "ms_per_evaluation": round(per_eval_s * 1000, 3),
            }
        )
        if overrun_ms:
            # a complete run is reported, never discarded, for finishing late
            warnings.append(
                f"The QAOA run finished {overrun_ms} ms over its {budget:.3f} s time budget "
                f"(n={n}, reps={reps}, shots={shots}, {nfev} circuit evaluations). The answer "
                "is complete; lower qaoa_reps or shots, or raise time_limit_s."
            )
        return SolveResult(
            samples=rows,
            best_energy=rows[0][1],
            wall_ms=wall_ms,
            backend=self.name,
            params_used=params_used,
            certificate_hint="heuristic",
            device=lease.device,
            gpu_name=lease.gpu_name,
            gpu_queue_wait_ms=lease.wait_ms,
            warnings=warnings,
        )

    # -- CPU: the pinned Qiskit Aer chain (unchanged behaviour) ----------------

    def _solve_aer(
        self,
        bqm: dimod.BinaryQuadraticModel,
        *,
        n: int,
        seed: int,
        shots: int,
        reps: int,
        budget: float,
        params_used: dict[str, Any],
    ) -> SolveResult:
        params_used.update(
            {
                "kernel": "aer_sampler_v2",
                "device": "cpu",
                "device_name": "cpu",
                "transpile_optimization_level": TRANSPILE_OPTIMIZATION_LEVEL,
            }
        )
        variables = list(bqm.variables)  # original labels (may be ints) for bqm.energy
        names = [str(v) for v in variables]  # == [v.name for v in qp.variables]

        with library_errors(self.name, "loading the QAOA simulator"):
            q = _qiskit()  # lazy import on first use: excluded from wall_ms

        t0 = time.perf_counter()
        with library_errors(self.name, "the QAOA run"):
            qp = bqm_to_quadratic_program(bqm)
            with _QAOA_LOCK:
                q.algorithm_globals.random_seed = seed  # process-global: set on EVERY call
                sampler = q.SamplerV2(default_shots=shots, seed=seed)
                pass_manager = q.generate_preset_pass_manager(
                    backend=q.AerSimulator(), optimization_level=TRANSPILE_OPTIMIZATION_LEVEL
                )
                qaoa = q.QAOA(
                    sampler, q.COBYLA(maxiter=QAOA_MAXITER), reps=reps, transpiler=pass_manager
                )
                result = q.MinimumEigenOptimizer(qaoa).solve(qp)
            mes = result.min_eigen_solver_result
            eigenstate = dict(mes.eigenstate)  # {bitstring: counts/shots}, sums to 1
            rows = []
            for bits, frequency in eigenstate.items():
                x = [int(b) for b in bits[::-1]]  # rightmost character is variable 0
                energy = float(bqm.energy(dict(zip(variables, x))))
                rows.append((dict(zip(names, x)), energy, int(round(float(frequency) * shots))))
            reported_fval = float(result.fval)
            cost_function_evals = int(mes.cost_function_evals)
            optimal_point = [float(p) for p in mes.optimal_point]
        wall_s = time.perf_counter() - t0
        wall_ms = int(wall_s * 1000)

        rows = finalize_rows(rows)
        params_used.update(
            {
                "cost_function_evals": cost_function_evals,
                "optimal_point": optimal_point,
                "qiskit_fval": reported_fval,
                "distinct_states_sampled": len(eigenstate),
            }
        )
        # NOTE the deliberate asymmetry with the GPU path, which records an overrun
        # and returns the (complete, reproducible) answer: this Aer chain is the
        # pinned pre-GPU path and its behaviour is kept unchanged by requirement.
        if wall_s > budget:  # best-effort check: the optimizer loop cannot be interrupted
            raise SolverTimeoutError(
                f"QAOA took {wall_s:.1f} s, above the {budget:.1f} s time budget "
                f"(n={n}, reps={reps}, shots={shots}). Increase time_limit_s, lower "
                "qaoa_reps or shots, or use solver 'annealer'.",
                stage="solving",
                details={"backend": self.name, "time_limit_s": budget, "wall_ms": wall_ms},
            )
        return SolveResult(
            samples=rows,
            best_energy=rows[0][1],
            wall_ms=wall_ms,
            backend=self.name,
            params_used=params_used,
            certificate_hint="heuristic",
            device="cpu",
        )


__all__ = ["NO_GPU_WARNING", "QaoaBackend", "bqm_to_quadratic_program", "gpu_name"]
