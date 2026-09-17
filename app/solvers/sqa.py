"""Backend F -- simulated quantum annealing (SQA) on the GPU (SPEC section 7.2).

References (the algorithm and the discretisation used here):
  * T. Kadowaki, H. Nishimori, "Quantum annealing in the transverse Ising model",
    Phys. Rev. E 58, 5355 (1998) -- quantum annealing.
  * R. Martonak, G. E. Santoro, E. Tosatti, "Quantum annealing by the path-integral
    Monte Carlo method: the two-dimensional random Ising model", Phys. Rev. B 66,
    094203 (2002) -- the path-integral Monte Carlo (PIMC) simulation of quantum
    annealing implemented here: P Trotter slices, a fixed temperature and a
    transverse field ramped down linearly.
  * G. E. Santoro et al., Science 295, 2427 (2002) -- the same scheme on spin glasses.

What it is.  SQA is a CLASSICAL Monte Carlo heuristic.  The Suzuki-Trotter
decomposition maps the transverse-field Ising Hamiltonian

    H(Gamma) = sum_i h_i s_i + sum_{i<j} J_ij s_i s_j  -  Gamma sum_i sigma^x_i

at inverse temperature beta onto P coupled copies ("Trotter slices") of the
classical model, with Boltzmann weight

    exp( -(beta/P) sum_k E(s^k) + K(Gamma) sum_k sum_i s_i^k s_i^{k+1} ),
    K(Gamma) = -1/2 ln tanh(beta Gamma / P) > 0,   s^{P+1} = s^1,

which is then sampled with single-spin Metropolis moves while Gamma is ramped
from gamma0 towards zero.  The inter-slice coupling K grows without bound as
Gamma -> 0, so the slices lock together and the final configuration is a
classical state at inverse temperature beta.  Quantum-mechanical tunnelling is
*modelled* by the slice coupling; nothing here runs on quantum hardware and no
speed claim is made -- ``solver_class = "quantum_inspired"`` names the lineage,
exactly as for sb, and the benchmark harness shows the tabu baseline beside it.

The move (spin i in slice k of replica r; F_i = h_i + sum_j J_ij s_j the local
field, which excludes s_i itself):

    Delta = (beta/P) * (-2 s_i^k F_i^k)  +  2 K s_i^k (s_i^{k-1} + s_i^{k+1})
    accept with probability min(1, exp(-Delta))

Parallelism.  R independent replicas (restarts) x P slices are updated at once
for each spin, in a random spin order per sweep.  Slices k and k+-1 interact,
so the ring of slices is updated as a checkerboard: all even slices, then all
odd slices (P must be even).  The local fields are kept incrementally
(F += 2 J[i] * ds after every accepted flip) instead of being recomputed, so a
sweep costs O(N * N * P * R) arithmetic in N sequential steps.  On CUDA the
whole sweep (its ~24 N kernels) is captured once into a CUDA graph and
replayed, which removes the per-kernel launch overhead that dominates at small
and medium sizes (at the 10 000-variable cap the sweep is memory-bandwidth
bound instead and the batch width is what the budget planner shrinks);
the plain loop is the reference path (CPU fallback, or when capture is
unavailable) and draws the same random stream, so both give the same answer for
the same seed on the same device.

Scaling.  h and J are divided by the RMS local-field scale
sqrt(mean_i (h_i^2 + sum_j J_ij^2)) so that beta and gamma0 are dimensionless
(a single flip at a random state changes the classical energy by ~2 in these
units); the scale is recorded and every reported energy is recomputed with
``bqm.energy`` on the CPU in float64.

Time budget.  A pilot of a few sweeps measures the per-sweep wall time; the
replica batch (re-measured after the cut), then the sweeps, are capped so the
run fits 0.8 x the remaining budget (never below SQA_MIN_REPLICAS / SQA_MIN_SWEEPS); an overrun against the
deadline is SOLVER_TIMEOUT, the discipline of annealer.py and sb.py.  The clock
starts when the GPU lease is acquired (solvers/_gpu.py).

Output: one read per replica (its lowest-energy slice at the end of the
schedule), at most 20 distinct samples in ascending energy, occurrences
counted across replicas, certificate_hint "heuristic".
"""

from __future__ import annotations

import math
import time
from typing import Any, Optional

import dimod
import numpy as np

from app.config import get_settings
from app.errors import ProblemTooLargeForTierError, SolverError, SolverTimeoutError
from app.observability import log_event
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
from app.solvers.sb import ising_from_bqm

#: No algorithmic cap; equals the enterprise "max compiled binary vars" (SPEC 8.3).
SQA_MAX_VARS = 10_000
SQA_DEFAULT_TROTTER = 16
SQA_DEFAULT_NUM_SWEEPS = 200
SQA_DEFAULT_BETA = 20.0
SQA_DEFAULT_GAMMA0 = 2.0
#: The schedule ends at gamma0 * this (never exactly 0: K(0) is infinite).
SQA_GAMMA_END_FRACTION = 0.01
SQA_DEFAULT_REPLICAS = 256
SQA_DEFAULT_REPLICAS_CONSTRAINED = 512
SQA_MIN_TROTTER = 2
SQA_MAX_TROTTER = 256
SQA_MIN_REPLICAS = 4
SQA_MAX_REPLICAS = 16_384
SQA_MIN_SWEEPS = 10
SQA_MAX_SWEEPS = 100_000
SQA_PILOT_SWEEPS = 2
#: Sweeps whose kernels are captured into one CUDA graph (about 24 nodes per
#: variable; capture measured at 6 s for 10 000 variables, replay 2.5 s per
#: sweep with 256 replicas -- bandwidth-bound, so the batch is what the budget
#: planner shrinks at that size).
SQA_GRAPH_MAX_VARS = SQA_MAX_VARS
#: K(Gamma) floor, so the slice coupling never divides by zero when a user
#: passes a beta * gamma0 / P so large that tanh() rounds to 1.
SQA_MIN_K = 1e-6
BUDGET_SAFETY = 0.8
#: The plain (non-graph) sweep looks at the deadline every this many spins.
DEADLINE_CHECK_EVERY = 256
#: Keep this much of the free device memory untouched.
MEMORY_MARGIN_BYTES = 128 * 2**20
#: Distinct states re-scored exactly (float64, bqm.energy) before the top-20 cut.
SHORTLIST = 4 * TOP_K


# ---------------------------------------------------------------------------
# the model (numpy, float64, CPU)
# ---------------------------------------------------------------------------


def field_scale(h: np.ndarray, J: np.ndarray) -> float:
    """RMS local-field scale sqrt(mean_i (h_i^2 + sum_j J_ij^2)); 1.0 for an
    all-zero model so the division is always defined."""
    n = h.shape[0]
    if n == 0:
        return 1.0
    per_spin = h * h + np.sum(J * J, axis=1)
    scale = float(np.sqrt(np.mean(per_spin)))
    return scale if scale > 0.0 else 1.0


def ising_energy(h: np.ndarray, J: np.ndarray, spins: np.ndarray, offset: float) -> np.ndarray:
    """h.s + 1/2 s^T J s + offset for each row of ``spins`` (entries +-1), the
    dimod Ising convention (J symmetric, zero diagonal)."""
    S = np.asarray(spins, dtype=np.float64)
    if S.ndim == 1:
        S = S[None, :]
    return S @ h + 0.5 * np.einsum("ri,rj,ij->r", S, S, J) + float(offset)


def slice_coupling(beta: float, gamma: float, trotter: int) -> float:
    """K(Gamma) = -1/2 ln tanh(beta Gamma / P), floored at SQA_MIN_K."""
    x = float(beta) * float(gamma) / float(trotter)
    if x <= 0.0:
        return float("inf")
    t = math.tanh(x)
    if t >= 1.0:
        return SQA_MIN_K
    return max(-0.5 * math.log(t), SQA_MIN_K)


def gamma_schedule(gamma0: float, num_sweeps: int) -> np.ndarray:
    """Linear ramp gamma0 -> gamma0 * SQA_GAMMA_END_FRACTION over num_sweeps sweeps."""
    end = float(gamma0) * SQA_GAMMA_END_FRACTION
    return np.linspace(float(gamma0), end, num=max(int(num_sweeps), 1), dtype=np.float64)


def spins_to_bits(spins: np.ndarray) -> np.ndarray:
    """(R, N) +-1 spins -> (R, N) bits, x = (s + 1) / 2."""
    S = np.asarray(spins)
    if S.ndim == 1:
        S = S[None, :]
    return ((S + 1) // 2).astype(np.int8)


# ---------------------------------------------------------------------------
# the dynamics (torch, any device)
# ---------------------------------------------------------------------------


class _State:
    """The static tensors one run works on (static so a CUDA graph can be
    captured over them).  Layout (N, P, R): replicas innermost."""

    def __init__(self, h: Any, J: Any, trotter: int, replicas: int, *, generator: Any, device: Any) -> None:
        n = int(h.shape[0])
        self.n, self.trotter, self.replicas = n, int(trotter), int(replicas)
        self.device = device
        self.J = J  # (N, N) float32, zero diagonal, normalised
        self.h = h  # (N,) float32, normalised
        u = torch.rand(n, trotter, replicas, generator=generator, device=device, dtype=torch.float32)
        self.S = torch.where(u < 0.5, -1.0, 1.0)  # (N, P, R)
        self.F = torch.empty_like(self.S)
        self.recompute_fields()
        self.perm = torch.arange(n, device=device, dtype=torch.int64)
        self.thr = torch.empty(n, 2, trotter // 2, replicas, device=device, dtype=torch.float32)
        self.c = torch.zeros((), device=device, dtype=torch.float32)

    def recompute_fields(self) -> None:
        """F = h + J s, from scratch (float32 matmul)."""
        flat = self.S.reshape(self.n, -1)
        self.F.copy_((self.J @ flat).reshape(self.n, self.trotter, self.replicas))
        self.F.add_(self.h[:, None, None])

    def fill_draws(self, generator: Any, a: float, b: float) -> None:
        """One sweep's random spin order and acceptance thresholds.  With
        Delta = s (a F + b nb) and b > 0 the test exp(-Delta) > u becomes
        s (a/b F + nb) < -ln(u) / b; u = 1 - rand() is never 0."""
        n = self.n
        self.perm.copy_(torch.randperm(n, generator=generator, device=self.device))
        u = torch.rand(self.thr.shape, generator=generator, device=self.device, dtype=torch.float32)
        self.thr.copy_(torch.log1p(-u).neg_().div_(float(b)))
        self.c.fill_(float(a) / float(b))

    def energies(self) -> Any:
        """Classical energy (normalised units, no offset) of every (slice,
        replica): (P, R), from freshly recomputed fields."""
        self.recompute_fields()
        return 0.5 * torch.sum(self.S * (self.F + self.h[:, None, None]), dim=0)

    def tensors(self) -> list[Any]:
        return [self.J, self.h, self.S, self.F, self.perm, self.thr, self.c]

    def release(self) -> None:
        self.J = self.h = self.S = self.F = self.perm = self.thr = self.c = None


def sweep(state: _State, *, deadline: Optional[float] = None) -> bool:
    """One Metropolis sweep over every spin, in the order ``state.perm``, on all
    P x R (slice, replica) pairs at once; even slices then odd slices so the
    ring of slices is a proper checkerboard.  Returns False when the deadline
    was hit part-way (plain path only; a captured graph never sees it)."""
    S, F, J, perm, thr, c = state.S, state.F, state.J, state.perm, state.thr, state.c
    n = state.n
    for j in range(n):
        if deadline is not None and j % DEADLINE_CHECK_EVERY == 0 and time.perf_counter() > deadline:
            return False
        idx = perm[j : j + 1]
        col = S.index_select(0, idx)[0]  # (P, R) copy of spin idx over every slice/replica
        fld = F.index_select(0, idx)[0]  # (P, R): the local field on spin idx (excludes itself)
        jrow = J.index_select(0, idx).view(n, 1, 1)
        for par, shift in ((0, 1), (1, -1)):
            mine = col[par::2]  # (P/2, R) view into col
            oth = col[1 - par :: 2]
            nb = oth + torch.roll(oth, shift, dims=0)  # s^{k-1} + s^{k+1}
            delta = (fld[par::2] * c + nb) * mine
            flip = delta < thr[j, par]
            ds = torch.where(flip, mine, 0.0).mul_(-2.0)  # -2 s where flipped, else 0
            mine.add_(ds)
            F[:, par::2, :].addcmul_(jrow, ds.unsqueeze(0))
        S.index_copy_(0, idx, col.unsqueeze(0))
    return True


class _Graph:
    """A CUDA graph of one sweep over ``state``; ``replay()`` runs it."""

    def __init__(self, state: _State) -> None:
        self.graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # the warm-up capture needs (cuBLAS, allocator)
            sweep(state)
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(self.graph):
            sweep(state)

    def replay(self) -> None:
        self.graph.replay()


def run_schedule(
    state: _State,
    generator: Any,
    *,
    beta: float,
    gammas: np.ndarray,
    graph: Optional[_Graph] = None,
    deadline: Optional[float] = None,
) -> int:
    """Run the sweeps of ``gammas`` IN PLACE on ``state``.  Returns the number of
    sweeps completed: fewer than len(gammas) means the deadline was hit (the
    caller reports SOLVER_TIMEOUT).  Returns rather than raises so no traceback
    keeps the device tensors alive while the lease cleans up."""
    P = state.trotter
    a = -2.0 * float(beta) / P
    done = 0
    for t, gamma in enumerate(gammas):
        if deadline is not None and time.perf_counter() > deadline:
            break
        b = 2.0 * slice_coupling(beta, float(gamma), P)
        state.fill_draws(generator, a, b)
        if graph is not None:
            graph.replay()
        elif not sweep(state, deadline=deadline):
            break
        done = t + 1
    return done


# ---------------------------------------------------------------------------
# the backend
# ---------------------------------------------------------------------------


class SqaBackend(SolverBackend):
    name = "sqa"
    is_quantum_circuit = False
    solver_class = "quantum_inspired"
    device = DEVICE_AT_IMPORT

    def __init__(self, max_vars: int = SQA_MAX_VARS) -> None:
        self._max_vars = int(max_vars)

    @staticmethod
    def default_replicas(n: int, constrained: bool) -> int:
        settings = get_settings()
        base = int(getattr(settings, "sqa_replicas", SQA_DEFAULT_REPLICAS))
        if constrained:
            return clamp(2 * base, SQA_MIN_REPLICAS, SQA_MAX_REPLICAS)
        return clamp(base, SQA_MIN_REPLICAS, SQA_MAX_REPLICAS)

    @staticmethod
    def affordable_sweeps(remaining_s: float, per_sweep_s: float) -> int:
        """Sweeps that fit in BUDGET_SAFETY x remaining_s (pure arithmetic)."""
        if per_sweep_s <= 0:
            return SQA_MAX_SWEEPS
        return int(max(remaining_s, 0.0) * BUDGET_SAFETY / per_sweep_s)

    @staticmethod
    def plan(remaining_s: float, per_sweep_s: float, replicas: int, num_sweeps: int) -> Optional[tuple[int, int, bool]]:
        """(replicas, num_sweeps, needs_repilot).  Keep the schedule if it fits;
        else shrink the replica batch proportionally (per-sweep cost ~ replicas
        once the sweep is bandwidth-bound, which is where the budget bites) and
        re-measure; then the sweeps (never below SQA_MIN_SWEEPS); None when
        nothing fits.  The same shape as sb.plan; the caller takes the sweep
        cut when the re-measured batch still does not fit."""
        affordable = SqaBackend.affordable_sweeps(remaining_s, per_sweep_s)
        if affordable >= num_sweeps:
            return replicas, num_sweeps, False
        if replicas > SQA_MIN_REPLICAS:
            shrunk = max(SQA_MIN_REPLICAS, int(replicas * affordable / max(num_sweeps, 1)))
            if shrunk < replicas:
                return shrunk, num_sweeps, True
        if affordable >= SQA_MIN_SWEEPS:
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
                f"Simulated quantum annealing accepts at most {self._max_vars} binary variables "
                f"on this deployment; this model has {n}. Reduce the problem size or contact sales.",
                stage="solving",
                details={"backend": self.name, "max_vars": self._max_vars, "n_vars": n},
            )
        settings = get_settings()
        seed = effective_seed(params)
        budget = require_time_budget(self.name, params.time_limit_s)
        constrained = bool(params.constrained)

        # `is None`, never truthiness: 0 is an invalid request that must be
        # rejected or clamped, not silently replaced by the default
        trotter_request = params.sqa_trotter if params.sqa_trotter is not None else getattr(settings, "sqa_trotter", SQA_DEFAULT_TROTTER)
        trotter = int(trotter_request)
        if trotter < SQA_MIN_TROTTER or trotter > SQA_MAX_TROTTER or trotter % 2:
            raise SolverError(
                f"sqa_trotter must be an even number of Trotter slices between {SQA_MIN_TROTTER} "
                f"and {SQA_MAX_TROTTER}, got {params.sqa_trotter!r}.",
                stage="solving",
                details={"backend": self.name, "sqa_trotter": params.sqa_trotter},
            )
        sweeps_request = params.sqa_num_sweeps if params.sqa_num_sweeps is not None else getattr(settings, "sqa_num_sweeps", SQA_DEFAULT_NUM_SWEEPS)
        num_sweeps_target = clamp(int(sweeps_request), SQA_MIN_SWEEPS, SQA_MAX_SWEEPS)
        beta = float(params.sqa_beta if params.sqa_beta is not None else getattr(settings, "sqa_beta", SQA_DEFAULT_BETA))
        gamma0 = float(params.sqa_gamma0 if params.sqa_gamma0 is not None else getattr(settings, "sqa_gamma0", SQA_DEFAULT_GAMMA0))
        for label, value, raw in (("sqa_beta", beta, params.sqa_beta), ("sqa_gamma0", gamma0, params.sqa_gamma0)):
            if not (value > 0.0 and math.isfinite(value)):
                raise SolverError(
                    f"{label} must be a positive number, got {raw!r}.",
                    stage="solving",
                    details={"backend": self.name, label: raw},
                )
        if params.num_reads is not None:
            replicas_target = clamp(int(params.num_reads), 1, SQA_MAX_REPLICAS)
            replicas_source = "explicit"
        else:
            replicas_target = self.default_replicas(n, constrained)
            replicas_source = "default_constrained" if constrained else "default_unconstrained"

        gammas = gamma_schedule(gamma0, num_sweeps_target)
        params_used = base_params_used(params, seed, n)
        params_used.update(
            {
                "num_trotter": trotter,
                "beta": beta,
                "gamma0": gamma0,
                "gamma_end": float(gammas[-1]),
                "schedule": "linear",
                "num_sweeps_target": num_sweeps_target,
                "num_replicas_target": replicas_target,
                "num_replicas_source": replicas_source,
                "dtype": "float32",
            }
        )
        if n == 0:
            params_used.update({"num_sweeps": 0, "num_replicas": 0, "num_reads": 0, "budget_capped": False, "device": "cpu"})
            return trivial_result(self.name, bqm, params_used, "heuristic")

        # Ising form on the CPU (float64), before the lease: cheap and device-free.
        variables, h, J, offset = ising_from_bqm(bqm)
        scale = field_scale(h, J)
        h_n = h / scale
        J_n = J / scale
        params_used["energy_scale"] = scale
        names = [str(v) for v in variables]

        warnings: list[str] = []
        sweeps_done = 0
        num_sweeps = num_sweeps_target
        replicas = replicas_target
        use_graph = False
        with gpu_lease(self.name, params.job_id, seed=seed, cancel_check=params.cancel_check) as lease:
            dev = torch.device(lease.device)
            if lease.device != "cuda":
                warnings.append(
                    "No CUDA device is available on this deployment: simulated quantum annealing "
                    "ran on the CPU (torch) instead of the GPU. The result is valid; only the "
                    "execution device differs (a CUDA run with the same seed draws a different "
                    "random stream, so its samples and wall time would differ)."
                )
            t0 = time.perf_counter()  # the solver clock starts at lease acquisition
            deadline = t0 + budget
            replicas = replicas_capped_target = self._fit_memory(lease.device, n, trotter, replicas_target)
            state: Optional[_State] = None
            graph: Optional[_Graph] = None
            try:
                with library_errors(self.name, "the simulated quantum annealing run"):
                    h_t = torch.as_tensor(h_n, dtype=torch.float32, device=dev)
                    J_t = torch.as_tensor(J_n, dtype=torch.float32, device=dev)
                    lease.keep.extend([h_t, J_t])
                    gen = torch.Generator(device=dev)
                    gen.manual_seed(seed)
                    state = _State(h_t, J_t, trotter, replicas, generator=gen, device=dev)
                    lease.keep.extend(state.tensors())
                    graph, use_graph = self._capture(state, lease.device, n, seed)

                    # --- pilot: per-sweep cost right here, right now ---------------
                    per_sweep_s = self._pilot(state, graph, beta, gammas[0], seed)
                    remaining = deadline - time.perf_counter()
                    planned = self.plan(remaining, per_sweep_s, replicas, num_sweeps_target)
                    if planned is not None and planned[2]:
                        # shrink the batch, rebuild the state from the same seed, re-measure
                        replicas = planned[0]
                        state.release()
                        graph = None
                        gen = torch.Generator(device=dev)
                        gen.manual_seed(seed)
                        state = _State(h_t, J_t, trotter, replicas, generator=gen, device=dev)
                        lease.keep.extend(state.tensors())
                        graph, use_graph = self._capture(state, lease.device, n, seed)
                        per_sweep_s = self._pilot(state, graph, beta, gammas[0], seed)
                        remaining = deadline - time.perf_counter()
                        planned = self.plan(remaining, per_sweep_s, replicas, num_sweeps_target)
                        if planned is not None and planned[2]:  # still too slow: take the sweep cut
                            affordable = self.affordable_sweeps(remaining, per_sweep_s)
                            planned = (replicas, int(affordable), False) if affordable >= SQA_MIN_SWEEPS else None
                    if planned is None:
                        raise SolverTimeoutError(
                            f"Simulated quantum annealing cannot fit even {SQA_MIN_SWEEPS} sweeps with "
                            f"{replicas} replicas x {trotter} Trotter slices: {max(remaining, 0.0):.3f} s "
                            f"of the {budget:.3f} s time budget was left after the timing pilot, and a "
                            f"sweep costs about {per_sweep_s * 1000:.2f} ms at this problem size. "
                            "Increase time_limit_s or reduce the problem size.",
                            stage="solving",
                            details={
                                "backend": self.name,
                                "time_limit_s": budget,
                                "remaining_s": round(max(remaining, 0.0), 4),
                                "ms_per_sweep_estimate": round(per_sweep_s * 1000, 3),
                                "num_replicas": replicas,
                                "num_trotter": trotter,
                                "num_sweeps_target": num_sweeps_target,
                            },
                        )
                    replicas, num_sweeps, _ = planned
                    if num_sweeps != num_sweeps_target:
                        gammas = gamma_schedule(gamma0, num_sweeps)

                    # --- the run ----------------------------------------------------
                    sweeps_done = run_schedule(state, gen, beta=beta, gammas=gammas, graph=graph, deadline=deadline)
                    if lease.device == "cuda":
                        torch.cuda.synchronize()
                    # one read per replica: its lowest-energy slice
                    e_dev = state.energies()  # (P, R) normalised
                    best_slice = torch.argmin(e_dev, dim=0)  # (R,)
                    picked = state.S[:, best_slice, torch.arange(replicas, device=dev)]  # (N, R)
                    spins = picked.t().to(torch.int8).cpu().numpy()  # (R, N) +-1
                    e_rank = e_dev[best_slice, torch.arange(replicas, device=dev)].to(torch.float64).cpu().numpy()
                    slice_spread = float((e_dev.max(dim=0).values - e_dev.min(dim=0).values).mean()) * scale
                dynamics_s = time.perf_counter() - t0
            finally:
                # drop every device tensor BEFORE the lease cleans up, on every path
                graph = None
                if state is not None:
                    state.release()
                h_t = J_t = None
                lease.keep.clear()
        if sweeps_done < len(gammas):
            raise SolverTimeoutError(
                f"Simulated quantum annealing ran out of its {budget:.2f} s time budget "
                f"({replicas} replicas x {trotter} Trotter slices, {sweeps_done} of {len(gammas)} sweeps "
                "done). Increase time_limit_s, pass a smaller num_reads or sqa_num_sweeps, or reduce "
                "the problem size.",
                stage="solving",
                details={
                    "backend": self.name,
                    "time_limit_s": budget,
                    "num_replicas": replicas,
                    "num_trotter": trotter,
                    "num_sweeps_planned": int(len(gammas)),
                    "num_sweeps_completed": sweeps_done,
                    "wall_ms": int(dynamics_s * 1000),
                },
            )

        # decode on the CPU: distinct configurations, ranked by the device energy
        # (float32, normalised) to a shortlist, then every shortlisted state
        # re-scored exactly with bqm.energy in float64 -- the honesty rule.
        bits = spins_to_bits(spins)
        uniq, first_index, counts = np.unique(bits, axis=0, return_index=True, return_counts=True)
        approx = e_rank[first_index] * scale + offset
        order = np.argsort(approx, kind="stable")[:SHORTLIST]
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
            # A complete run is never discarded for finishing late (annealer.py's stance).
            warnings.append(
                f"The simulated-quantum-annealing run finished {overrun_ms} ms over its "
                f"{budget:.3f} s time budget ({replicas} replicas x {trotter} Trotter slices, "
                f"{num_sweeps} sweeps, plus the decode of the sampled states). The answer is "
                "complete; pass a smaller num_reads or sqa_num_sweeps to stay inside the budget."
            )
        params_used.update(lease.describe())
        params_used.update(
            {
                "num_sweeps": int(len(gammas)),
                "gamma_end": float(gammas[-1]),
                "num_replicas": replicas,
                "num_reads": replicas,
                "budget_capped": num_sweeps < num_sweeps_target or replicas < replicas_capped_target,
                "memory_capped": replicas_capped_target < replicas_target,
                "budget_overrun_ms": overrun_ms,
                "dynamics_ms": int(dynamics_s * 1000),
                "decode_ms": max(0, wall_ms - int(dynamics_s * 1000)),
                "pilot_sweeps": SQA_PILOT_SWEEPS,
                "ms_per_sweep_estimate": round(per_sweep_s * 1000, 3),
                "cuda_graph": bool(use_graph),
                "distinct_states": int(uniq.shape[0]),
                "mean_slice_energy_spread": slice_spread,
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

    def _fit_memory(self, device: str, n: int, trotter: int, replicas: int) -> int:
        """Refuse when J alone cannot be allocated; otherwise shrink the replica
        batch to what the free device memory affords (S, F, thr and the
        per-step temporaries: ~8 floats per (variable, slice, replica))."""
        if device != "cuda":
            return replicas
        info = cuda_mem_info()
        if info is None:
            return replicas
        free, total = info
        usable = max(free - MEMORY_MARGIN_BYTES, 0)
        j_bytes = n * n * 4
        if j_bytes > free:
            raise ProblemTooLargeForTierError(
                f"Simulated quantum annealing needs {j_bytes / 2**30:.2f} GiB of GPU memory for the "
                f"{n}-variable coupling matrix but only {max(free, 0) / 2**30:.2f} GiB is free "
                f"on this GPU ({total / 2**30:.2f} GiB total). Reduce the problem size or use "
                "solver 'tabu' or 'annealer'.",
                stage="solving",
                details={
                    "backend": self.name,
                    "n_vars": n,
                    "needed_bytes": int(j_bytes),
                    "needed_gib": round(j_bytes / 2**30, 3),
                    "free_bytes": int(free),
                    "total_bytes": int(total),
                    "cap_kind": "gpu_memory",
                    "suggested_solver": "tabu",
                },
            )
        per_replica = 8 * n * trotter * 4
        affordable = int((usable - j_bytes) / per_replica) if per_replica > 0 else replicas
        return max(1, min(replicas, affordable))

    def _capture(self, state: _State, device: str, n: int, seed: int) -> tuple[Optional[_Graph], bool]:
        """Capture one sweep into a CUDA graph when the device and size allow.
        The warm-up sweep the capture needs draws from a throwaway generator
        and its effect on the state is undone, so the graph path and the plain
        path consume the seeded stream identically."""
        if device != "cuda" or n > SQA_GRAPH_MAX_VARS:
            return None, False
        S0, F0 = state.S.clone(), state.F.clone()
        scratch = torch.Generator(device=state.device)
        scratch.manual_seed(seed + 1)
        state.fill_draws(scratch, -1.0, 1.0)
        try:
            graph = _Graph(state)
        except Exception as exc:  # noqa: BLE001 - capture is an accelerator, never a requirement
            log_event("sqa_cuda_graph_unavailable", stage="solving", backend=self.name, reason=f"{type(exc).__name__}: {str(exc)[:200]}")
            graph = None
        finally:
            state.S.copy_(S0)
            state.F.copy_(F0)
            del S0, F0
        return graph, graph is not None

    def _pilot(self, state: _State, graph: Optional[_Graph], beta: float, gamma: float, seed: int) -> float:
        """Time SQA_PILOT_SWEEPS sweeps (after one warm-up sweep) with draws from
        a throwaway generator, then restore the state, so the measured run
        starts from the seeded initial state with the seeded stream untouched."""
        S0, F0 = state.S.clone(), state.F.clone()
        scratch = torch.Generator(device=state.device)
        scratch.manual_seed(seed + 2)
        gammas = np.full(SQA_PILOT_SWEEPS + 1, float(gamma))
        try:
            run_schedule(state, scratch, beta=beta, gammas=gammas[:1], graph=graph)  # warm-up
            if state.device.type == "cuda":
                torch.cuda.synchronize()
            tp = time.perf_counter()
            run_schedule(state, scratch, beta=beta, gammas=gammas[1:], graph=graph)
            if state.device.type == "cuda":
                torch.cuda.synchronize()
            per_sweep_s = max((time.perf_counter() - tp) / SQA_PILOT_SWEEPS, 1e-6)
        finally:
            state.S.copy_(S0)
            state.F.copy_(F0)
            del S0, F0
        return per_sweep_s


__all__ = [
    "SQA_DEFAULT_BETA",
    "SQA_DEFAULT_GAMMA0",
    "SQA_DEFAULT_NUM_SWEEPS",
    "SQA_DEFAULT_REPLICAS",
    "SQA_DEFAULT_TROTTER",
    "SQA_GRAPH_MAX_VARS",
    "SQA_MAX_VARS",
    "SQA_MIN_SWEEPS",
    "SqaBackend",
    "field_scale",
    "gamma_schedule",
    "ising_energy",
    "run_schedule",
    "slice_coupling",
    "spins_to_bits",
    "sweep",
]
