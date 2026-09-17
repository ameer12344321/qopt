"""Backend E -- simulated bifurcation (SB) on the GPU (SPEC section 7.2).

References (the algorithm, its variants and the coefficients used here):
  * H. Goto, K. Tatsumura, A. R. Dixon, "Combinatorial optimization by simulating
    adiabatic bifurcations in nonlinear Hamiltonian systems", Sci. Adv. 5, eaav2372
    (2019) -- the adiabatic SB algorithm.
  * H. Goto et al., "High-performance combinatorial optimization based on simulated
    bifurcation", Sci. Adv. 7, eabe7953 (2021) -- ballistic SB (bSB) and discrete SB
    (dSB), the variants implemented here, with a0 = 1, a(t) a linear ramp 0 -> a0,
    c0 = 0.5 / (sigma_J sqrt(N)), inelastic walls at |x| = 1.

What it is.  SB is a CLASSICAL heuristic: it integrates a set of coupled nonlinear
oscillators (a classical model of a quantum adiabatic bifurcation) with a
symplectic Euler scheme, in parallel over R independent replicas, and reads the
signs of the positions as spins.  ``solver_class = "quantum_inspired"`` names
the lineage, not the physics; nothing about it is quantum hardware and no speed
claim is made -- the benchmark harness always shows the tabu baseline beside it.

The update (per replica, all N+1 spins at once; f = sgn(x) for dSB, f = x for bSB):

    y <- y + [ -(a0 - a(t)) x + c0 W f ] dt
    x <- x + a0 y dt
    |x_i| > 1  ->  x_i = sgn(x_i), y_i = 0

Ising form.  The BINARY BQM is converted with dimod's own ``bqm.to_ising()`` (h,
J, offset).  The linear terms get the standard ancilla-spin augmentation: one
extra spin s_0 with W_0i = W_i0 = -h_i, W_ij = -J_ij (symmetrised), so
E = -1/2 s^T W s + offset for every augmented configuration with s_0 = +1;
the whole configuration is flipped when s_0 lands on -1 (the energy is a
quadratic form, so it is invariant under the global flip).  ``ising_energy``
is asserted equal to ``bqm.energy`` to 1e-9 on 200 random instances in
tests/test_solvers.py before anything else.

Time budget.  A pilot of a few steps measures the per-step wall time; R and
num_steps are capped so the run fits 0.8 x the remaining budget (replicas are
cut first, then steps, never below SB_MIN_REPLICAS / SB_MIN_STEPS); an overrun
against the deadline is SOLVER_TIMEOUT, the same discipline as annealer.py.
The clock starts when the GPU lease is acquired (solvers/_gpu.py).

Output: at most 20 distinct samples in ascending energy, occurrences counted
across replicas, certificate_hint "heuristic".  Every reported energy is
recomputed with ``bqm.energy`` on the CPU in float64.
"""

from __future__ import annotations

import math
import time
from typing import Any, Optional

import dimod
import numpy as np

from app.config import get_settings
from app.errors import ProblemTooLargeForTierError, SolverError, SolverTimeoutError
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
from app.solvers._gpu import DEVICE_AT_IMPORT, cuda_mem_info, gpu_lease, require_torch, torch
from app.solvers.base import SolveParams, SolveResult, SolverBackend

#: No algorithmic cap; equals the enterprise "max compiled binary vars" (SPEC 8.3).
SB_MAX_VARS = 10_000
SB_VARIANTS = ("discrete", "ballistic")
SB_A0 = 1.0
SB_DEFAULT_DT = 0.25
SB_DEFAULT_NUM_STEPS = 1000
SB_DEFAULT_REPLICAS = 512
SB_DEFAULT_REPLICAS_CONSTRAINED = 1024
SB_MAX_REPLICAS = 65_536
SB_MAX_STEPS = 1_000_000
SB_MIN_REPLICAS = 16
SB_MIN_STEPS = 100
SB_PILOT_STEPS = 5
#: Initial |x|, |y| <= this (uniform), per Goto 2021 (small random start).
SB_INIT_SCALE = 0.1
BUDGET_SAFETY = 0.8
DEADLINE_CHECK_EVERY = 25
#: Keep this much of the free device memory untouched.
MEMORY_MARGIN_BYTES = 128 * 2**20


# ---------------------------------------------------------------------------
# Ising form (numpy, float64, CPU) -- the part the 200-instance identity test pins
# ---------------------------------------------------------------------------


def ising_from_bqm(bqm: dimod.BinaryQuadraticModel) -> tuple[list[Any], np.ndarray, np.ndarray, float]:
    """(variables, h (N,), J symmetric (N, N) with zero diagonal, offset) from
    ``bqm.to_ising()`` -- signature (verbatim, dimod 0.12.22):
        BinaryQuadraticModel.to_ising(self) -> (linear: dict, quadratic: dict, offset: float)
    with quadratic keys in either order (INTEROP_NOTES 2.2)."""
    variables = list(bqm.variables)
    pos = {v: i for i, v in enumerate(variables)}
    n = len(variables)
    h_d, j_d, offset = bqm.to_ising()
    h = np.zeros(n, dtype=np.float64)
    J = np.zeros((n, n), dtype=np.float64)
    for v, b in h_d.items():
        h[pos[v]] = float(b)
    for (u, v), b in j_d.items():
        i, j = pos[u], pos[v]
        J[i, j] += float(b)
        J[j, i] += float(b)
    return variables, h, J, float(offset)


def augmented_coupling(h: np.ndarray, J: np.ndarray) -> np.ndarray:
    """W of shape (N+1, N+1): W[1:, 1:] = -J, W[0, 1:] = W[1:, 0] = -h, zero diagonal.
    Then E(s) = -1/2 s^T W s + offset for s = (+1, s_1..s_N)."""
    n = h.shape[0]
    W = np.zeros((n + 1, n + 1), dtype=np.float64)
    W[1:, 1:] = -J
    W[0, 1:] = -h
    W[1:, 0] = -h
    np.fill_diagonal(W, 0.0)
    return W


def ising_energy(W: np.ndarray, spins: np.ndarray, offset: float) -> np.ndarray:
    """-1/2 s^T W s + offset for each row of ``spins`` (shape (R, N+1), entries +-1)."""
    S = np.asarray(spins, dtype=np.float64)
    if S.ndim == 1:
        S = S[None, :]
    return -0.5 * np.einsum("ri,ij,rj->r", S, W, S) + float(offset)


def gauge_fix(spins: np.ndarray) -> np.ndarray:
    """Flip every row whose ancilla (column 0) is -1 so that s_0 = +1 everywhere."""
    S = np.array(spins, dtype=np.int8, copy=True)
    if S.ndim == 1:
        S = S[None, :]
    flip = S[:, 0] < 0
    S[flip] *= -1
    return S


def spins_to_bits(spins: np.ndarray) -> np.ndarray:
    """(R, N+1) gauge-fixed spins -> (R, N) bits, x = (s + 1) / 2, ancilla dropped."""
    S = np.asarray(spins)
    if S.ndim == 1:
        S = S[None, :]
    return ((S[:, 1:] + 1) // 2).astype(np.int8)


def coupling_scale(W: np.ndarray) -> tuple[float, float]:
    """(sigma_J, c0): sigma_J = RMS of the off-diagonal entries of W,
    c0 = 0.5 / (sigma_J sqrt(N)) with N the augmented size (Goto 2021)."""
    n = W.shape[0]
    if n < 2:
        return 0.0, 1.0
    off = W[~np.eye(n, dtype=bool)]
    sigma = float(np.sqrt(np.mean(off * off))) if off.size else 0.0
    if sigma <= 0.0:
        return 0.0, 1.0
    return sigma, 0.5 / (sigma * math.sqrt(n))


# ---------------------------------------------------------------------------
# the dynamics (torch, any device)
# ---------------------------------------------------------------------------


def initial_state(n_aug: int, replicas: int, *, generator: Any, device: Any) -> tuple[Any, Any]:
    x = (torch.rand(replicas, n_aug, generator=generator, device=device, dtype=torch.float32) - 0.5) * (2 * SB_INIT_SCALE)
    y = (torch.rand(replicas, n_aug, generator=generator, device=device, dtype=torch.float32) - 0.5) * (2 * SB_INIT_SCALE)
    return x, y


def run_dynamics(
    W: Any,
    x: Any,
    y: Any,
    *,
    num_steps: int,
    dt: float,
    a0: float,
    c0: float,
    variant: str,
    deadline: Optional[float] = None,
) -> int:
    """Integrate up to ``num_steps`` steps IN PLACE on (x, y); a(t) ramps 0 -> a0.

    Returns the number of steps completed: fewer than ``num_steps`` means the
    deadline was hit (the caller reports SOLVER_TIMEOUT).  It returns rather
    than raises so no exception traceback keeps the device tensors alive
    while the lease cleans up."""
    discrete = variant == "discrete"
    denom = max(num_steps - 1, 1)
    done = 0
    for k in range(num_steps):
        if deadline is not None and k % DEADLINE_CHECK_EVERY == 0 and time.perf_counter() > deadline:
            break
        a_t = a0 * k / denom
        # sgn in the paper is +-1; torch.sign returns 0 at exactly 0, which would
        # drop that spin out of the coupling term.  +1 there matches decode_positions.
        f = torch.where(x >= 0, 1.0, -1.0) if discrete else x
        force = f @ W
        force.mul_(c0).add_(x, alpha=(a_t - a0))
        y.add_(force, alpha=dt)
        x.add_(y, alpha=a0 * dt)
        wall = x.abs() > 1.0
        x.clamp_(-1.0, 1.0)
        y.masked_fill_(wall, 0.0)
        del f, force, wall
        done = k + 1
    return done


def decode_positions(x: Any) -> np.ndarray:
    """Positions (R, N+1) -> gauge-fixed +-1 spins (numpy int8); x == 0 reads as +1."""
    spins = torch.where(x >= 0, 1, -1).to(torch.int8).cpu().numpy()
    return gauge_fix(spins)


# ---------------------------------------------------------------------------
# the backend
# ---------------------------------------------------------------------------


class SbBackend(SolverBackend):
    name = "sb"
    is_quantum_circuit = False
    solver_class = "quantum_inspired"
    device = DEVICE_AT_IMPORT

    def __init__(self, max_vars: int = SB_MAX_VARS) -> None:
        self._max_vars = int(max_vars)

    @staticmethod
    def default_replicas(n: int, constrained: bool) -> int:
        settings = get_settings()
        base = int(getattr(settings, "sb_replicas", SB_DEFAULT_REPLICAS))
        if constrained:
            return clamp(2 * base, SB_MIN_REPLICAS, SB_MAX_REPLICAS)
        return clamp(base, SB_MIN_REPLICAS, SB_MAX_REPLICAS)

    @staticmethod
    def affordable_steps(remaining_s: float, per_step_s: float) -> int:
        """Steps that fit in BUDGET_SAFETY x remaining_s (pure arithmetic)."""
        if per_step_s <= 0:
            return SB_MAX_STEPS
        return int(max(remaining_s, 0.0) * BUDGET_SAFETY / per_step_s)

    @staticmethod
    def plan(remaining_s: float, per_step_s: float, replicas: int, num_steps: int) -> Optional[tuple[int, int, bool]]:
        """(replicas, num_steps, needs_repilot).  Keep the schedule if it fits; else
        shrink the replica batch proportionally (per-step cost ~ replicas), then
        the steps (never below SB_MIN_STEPS); None when nothing fits."""
        affordable = SbBackend.affordable_steps(remaining_s, per_step_s)
        if affordable >= num_steps:
            return replicas, num_steps, False
        if replicas > SB_MIN_REPLICAS:
            shrunk = max(SB_MIN_REPLICAS, int(replicas * affordable / max(num_steps, 1)))
            if shrunk < replicas:
                return shrunk, num_steps, True
        if affordable >= SB_MIN_STEPS:
            return replicas, int(affordable), False
        return None

    def capabilities(self) -> dict[str, Any]:
        return {"max_vars": self._max_vars, "deterministic_with_seed": True}

    def solve(self, bqm: dimod.BinaryQuadraticModel, params: SolveParams) -> SolveResult:
        require_binary(bqm, self.name)
        require_torch(self.name)
        n = num_vars(bqm)
        if n > self._max_vars:
            raise SolverError(
                f"Simulated bifurcation accepts at most {self._max_vars} binary variables on "
                f"this deployment; this model has {n}. Reduce the problem size or contact sales.",
                stage="solving",
                details={"backend": self.name, "max_vars": self._max_vars, "n_vars": n},
            )
        settings = get_settings()
        seed = effective_seed(params)
        budget = require_time_budget(self.name, params.time_limit_s)
        constrained = bool(params.constrained)
        variant = str(params.sb_variant or getattr(settings, "sb_variant", "discrete")).strip().lower()
        if variant not in SB_VARIANTS:
            raise SolverError(
                f"Unknown simulated-bifurcation variant {params.sb_variant!r}; choose one of: "
                f"{', '.join(SB_VARIANTS)}.",
                stage="solving",
                details={"backend": self.name, "sb_variant": params.sb_variant, "choices": list(SB_VARIANTS)},
            )
        # `is None`, never truthiness: 0 is an invalid request that must be rejected,
        # not silently replaced by the default
        steps_request = params.sb_num_steps if params.sb_num_steps is not None else getattr(settings, "sb_num_steps", SB_DEFAULT_NUM_STEPS)
        num_steps_target = clamp(int(steps_request), SB_MIN_STEPS, SB_MAX_STEPS)
        dt = float(params.sb_dt if params.sb_dt is not None else getattr(settings, "sb_dt", SB_DEFAULT_DT))
        if not (dt > 0):
            raise SolverError(
                f"sb_dt must be positive, got {params.sb_dt!r}.",
                stage="solving",
                details={"backend": self.name, "sb_dt": params.sb_dt},
            )
        if params.num_reads is not None:
            replicas_target = clamp(int(params.num_reads), 1, SB_MAX_REPLICAS)
            replicas_source = "explicit"
        else:
            replicas_target = self.default_replicas(n, constrained)
            replicas_source = "default_constrained" if constrained else "default_unconstrained"

        params_used = base_params_used(params, seed, n)
        params_used.update(
            {
                "variant": variant,
                "a0": SB_A0,
                "dt": dt,
                "num_steps_target": num_steps_target,
                "num_replicas_target": replicas_target,
                "num_replicas_source": replicas_source,
                "dtype": "float32",
            }
        )
        if n == 0:
            params_used.update({"num_steps": 0, "num_replicas": 0, "num_reads": 0, "budget_capped": False, "device": "cpu"})
            return trivial_result(self.name, bqm, params_used, "heuristic")

        # Ising form on the CPU (float64), before the lease: cheap and device-free.
        variables, h, J, offset = ising_from_bqm(bqm)
        W_np = augmented_coupling(h, J)
        sigma_j, c0 = coupling_scale(W_np)
        n_aug = n + 1
        params_used.update({"sigma_j": sigma_j, "c0": c0})
        names = [str(v) for v in variables]

        warnings: list[str] = []
        steps_done = 0
        num_steps = num_steps_target
        replicas = replicas_target
        with gpu_lease(self.name, params.job_id, seed=seed, cancel_check=params.cancel_check) as lease:
            dev = torch.device(lease.device)
            if lease.device != "cuda":
                warnings.append(
                    "No CUDA device is available on this deployment: simulated bifurcation "
                    "ran on the CPU (torch) instead of the GPU. The result is valid; only the "
                    "execution device differs (a CUDA run with the same seed draws a different "
                    "random stream, so its samples and wall time would differ)."
                )
            t0 = time.perf_counter()  # the solver clock starts at lease acquisition
            deadline = t0 + budget
            replicas = replicas_capped_target = self._fit_memory(lease.device, n_aug, replicas_target, n)
            W = x = y = None
            try:
                with library_errors(self.name, "the simulated bifurcation run"):
                    W = torch.as_tensor(W_np, dtype=torch.float32, device=dev)
                    lease.keep.append(W)
                    gen = torch.Generator(device=dev)
                    gen.manual_seed(seed)
                    x, y = initial_state(n_aug, replicas, generator=gen, device=dev)

                    # --- pilot: per-step cost right here, right now ----------------
                    per_step_s, replicas, x, y, gen = self._pilot(
                        W, x, y, gen, n_aug, replicas, dev, dt, c0, variant, seed
                    )
                    remaining = deadline - time.perf_counter()
                    planned = self.plan(remaining, per_step_s, replicas, num_steps_target)
                    if planned is not None and planned[2]:
                        # shrink the batch, re-measure (cost is not exactly linear in R)
                        replicas = planned[0]
                        x = y = None
                        gen = torch.Generator(device=dev)
                        gen.manual_seed(seed)
                        x, y = initial_state(n_aug, replicas, generator=gen, device=dev)
                        per_step_s, replicas, x, y, gen = self._pilot(
                            W, x, y, gen, n_aug, replicas, dev, dt, c0, variant, seed
                        )
                        remaining = deadline - time.perf_counter()
                        planned = self.plan(remaining, per_step_s, replicas, num_steps_target)
                        if planned is not None and planned[2]:  # still too slow: take the steps cut
                            affordable = self.affordable_steps(remaining, per_step_s)
                            planned = (replicas, int(affordable), False) if affordable >= SB_MIN_STEPS else None
                    if planned is None:
                        raise SolverTimeoutError(
                            f"Simulated bifurcation cannot fit even {SB_MIN_STEPS} steps with "
                            f"{replicas} replicas: {max(remaining, 0.0):.3f} s of the "
                            f"{budget:.3f} s time budget was left after the timing pilot, and a "
                            f"step costs about {per_step_s * 1000:.2f} ms at this problem size. "
                            "Increase time_limit_s or reduce the problem size.",
                            stage="solving",
                            details={
                                "backend": self.name,
                                "time_limit_s": budget,
                                "remaining_s": round(max(remaining, 0.0), 4),
                                "ms_per_step_estimate": round(per_step_s * 1000, 3),
                                "num_replicas": replicas,
                                "num_steps_target": num_steps_target,
                            },
                        )
                    replicas, num_steps, _ = planned

                    # --- the run ----------------------------------------------------
                    steps_done = run_dynamics(
                        W, x, y, num_steps=num_steps, dt=dt, a0=SB_A0, c0=c0,
                        variant=variant, deadline=deadline,
                    )
                    if lease.device == "cuda":
                        torch.cuda.synchronize()
                    flips = int((x[:, 0] < 0).sum())  # replicas whose ancilla landed on -1 (gauge-flipped below)
                    spins = decode_positions(x)  # (R, N+1) gauge-fixed, numpy int8
                dynamics_s = time.perf_counter() - t0
            finally:
                # drop every device tensor BEFORE the lease cleans up, on every path
                W = x = y = None
                lease.keep.clear()
        if steps_done < num_steps:
            raise SolverTimeoutError(
                f"Simulated bifurcation ran out of its {budget:.2f} s time budget "
                f"({replicas} replicas, {steps_done} of {num_steps} steps done). Increase "
                "time_limit_s, pass a smaller num_reads, or reduce the problem size.",
                stage="solving",
                details={
                    "backend": self.name,
                    "time_limit_s": budget,
                    "num_replicas": replicas,
                    "num_steps_planned": num_steps,
                    "num_steps_completed": steps_done,
                    "wall_ms": int(dynamics_s * 1000),
                },
            )

        # decode on the CPU: distinct configurations, energies in float64.  The
        # Ising energies are the SAME numbers bqm.energy returns (asserted to
        # 1e-9 on 200 random instances), so they order the rows; only the rows
        # actually returned are re-scored with bqm.energy, which is both the
        # honesty rule and four times less Python than re-scoring every candidate.
        bits = spins_to_bits(spins)
        if np.any(spins[:, 0] < 0):  # never an assert: python -O would drop the guard
            raise SolverError(
                "The simulated-bifurcation result could not be decoded (internal gauge "
                "invariant violated). Retry, or use solver 'annealer' or 'tabu'.",
                stage="solving",
                details={"backend": self.name, "reason": "gauge fix left an ancilla spin at -1"},
            )
        uniq, counts = np.unique(bits, axis=0, return_counts=True)
        spins_u = np.concatenate([np.ones((uniq.shape[0], 1), dtype=np.int8), (2 * uniq.astype(np.int8) - 1)], axis=1)
        energies = ising_energy(W_np, spins_u, offset)
        order = np.argsort(energies, kind="stable")[:TOP_K]
        rows = []
        for i in order:
            sample = {name: int(b) for name, b in zip(names, uniq[i])}
            exact = float(bqm.energy(dict(zip(variables, [int(b) for b in uniq[i]]))))
            rows.append((sample, exact, int(counts[i])))
        rows = finalize_rows(rows)
        # the clock covers the decode too: it is part of the solve the customer waited for
        wall_s = time.perf_counter() - t0
        wall_ms = int(wall_s * 1000)
        overrun_ms = max(0, int((wall_s - budget) * 1000))
        if overrun_ms:
            # A complete run is never discarded for finishing late: the answer exists,
            # it is reproducible from this record, and the overrun is reported instead
            # (the same stance as annealer.py, which fails only on a truncated run).
            warnings.append(
                f"The simulated-bifurcation run finished {overrun_ms} ms over its "
                f"{budget:.3f} s time budget ({replicas} replicas, {num_steps} steps, plus the "
                "decode of the sampled states). The answer is complete; pass a smaller "
                "num_reads or sb_num_steps to stay inside the budget."
            )
        params_used.update(lease.describe())
        params_used.update(
            {
                "num_steps": num_steps,
                "num_replicas": replicas,
                "num_reads": replicas,
                "budget_capped": num_steps < num_steps_target or replicas < replicas_capped_target,
                "memory_capped": replicas_capped_target < replicas_target,
                "budget_overrun_ms": overrun_ms,
                "dynamics_ms": int(dynamics_s * 1000),
                "decode_ms": max(0, wall_ms - int(dynamics_s * 1000)),
                "pilot_steps": SB_PILOT_STEPS,
                "ms_per_step_estimate": round(per_step_s * 1000, 3),
                "distinct_states": int(uniq.shape[0]),
                "ancilla_gauge_flips": flips,
            }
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

    # -- helpers -------------------------------------------------------------

    def _fit_memory(self, device: str, n_aug: int, replicas: int, n: int) -> int:
        """Refuse when W alone cannot be allocated; otherwise shrink the replica
        batch to what the free device memory affords.

        The margin is a SIZING reserve, not a refusal threshold: a model whose
        coupling matrix genuinely fits is never refused just because the card is
        within 128 MiB of full (a 10-variable model needs 484 bytes)."""
        if device != "cuda":
            return replicas
        info = cuda_mem_info()
        if info is None:
            return replicas
        free, total = info
        usable = max(free - MEMORY_MARGIN_BYTES, 0)
        w_bytes = n_aug * n_aug * 4
        if w_bytes > free:
            raise ProblemTooLargeForTierError(
                f"Simulated bifurcation needs {w_bytes / 2**30:.2f} GiB of GPU memory for the "
                f"{n}-variable coupling matrix but only {max(free, 0) / 2**30:.2f} GiB is free "
                f"on this GPU ({total / 2**30:.2f} GiB total). Reduce the problem size or use "
                "solver 'tabu' or 'annealer'.",
                stage="solving",
                details={
                    "backend": self.name,
                    "n_vars": n,
                    "needed_bytes": int(w_bytes),
                    "needed_gib": round(w_bytes / 2**30, 3),
                    "free_bytes": int(free),
                    "total_bytes": int(total),
                    "cap_kind": "gpu_memory",
                    "suggested_solver": "tabu",
                },
            )
        # x, y, their pilot clones and the per-step temporaries (f, force, the bool
        # wall mask) live at once; measured peak is ~21% above a 6-tensor model, so
        # the batch is sized against 8
        per_replica = 8 * n_aug * 4
        affordable = int((usable - w_bytes) / per_replica) if per_replica > 0 else replicas
        return max(1, min(replicas, affordable))

    def _pilot(self, W, x, y, gen, n_aug, replicas, dev, dt, c0, variant, seed):
        """Time SB_PILOT_STEPS steps on a clone of the initial state; returns
        (per_step_s, replicas, x, y, gen) with the real state untouched."""
        xp, yp = x.clone(), y.clone()
        # warm-up: the first CUDA kernel launches (and cuBLAS init) cost tens of
        # milliseconds that no later step pays; measured 22 ms vs 0.3 ms per step
        run_dynamics(W, xp, yp, num_steps=2, dt=dt, a0=SB_A0, c0=c0, variant=variant)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tp = time.perf_counter()
        run_dynamics(W, xp, yp, num_steps=SB_PILOT_STEPS, dt=dt, a0=SB_A0, c0=c0, variant=variant)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        per_step_s = max((time.perf_counter() - tp) / SB_PILOT_STEPS, 1e-6)
        del xp, yp
        return per_step_s, replicas, x, y, gen


__all__ = [
    "SB_A0",
    "SB_DEFAULT_DT",
    "SB_DEFAULT_NUM_STEPS",
    "SB_DEFAULT_REPLICAS",
    "SB_MAX_VARS",
    "SB_VARIANTS",
    "SbBackend",
    "augmented_coupling",
    "coupling_scale",
    "decode_positions",
    "gauge_fix",
    "initial_state",
    "ising_energy",
    "ising_from_bqm",
    "run_dynamics",
    "spins_to_bits",
]
