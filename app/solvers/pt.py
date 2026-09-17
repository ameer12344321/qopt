"""Backend G -- parallel tempering (replica exchange) with parallel-trial moves on the GPU
(SPEC section 7.2).

References:
  * R. H. Swendsen, J.-S. Wang, "Replica Monte Carlo simulation of spin-glasses",
    Phys. Rev. Lett. 57, 2607 (1986); K. Hukushima, K. Nemoto, "Exchange Monte Carlo
    method and application to spin glass simulations", J. Phys. Soc. Jpn. 65, 1604
    (1996) -- replica exchange and the swap criterion min(1, exp(dbeta * dE)).
  * D. J. Earl, M. W. Deem, "Parallel tempering: theory, applications, and new
    perspectives", Phys. Chem. Chem. Phys. 7, 3910 (2005) -- the review; the
    geometric temperature ladder.
  * A. B. Bortz, M. H. Kalos, J. L. Lebowitz, J. Comput. Phys. 17, 10 (1975) -- the
    n-fold way, the ancestor of "evaluate every single-flip candidate at once and
    then perform one".

What it is.  A CLASSICAL Markov-chain heuristic on the compiled QUBO and nothing
else: ``solver_class = "classical"``.  It runs on the GPU only because the state of
R x M chains is updated as one batched tensor operation; the arithmetic is the
same as on a CPU.  No quantum lineage, no quantum hardware, no speed claim -- the
benchmark harness shows the CPU rows (annealer, tabu) beside it.

Ising form.  REUSED from sb.py unchanged: ``ising_from_bqm`` (dimod's own
``to_ising``), ``augmented_coupling`` (one ancilla spin s_0 carrying the linear
terms, W symmetric with zero diagonal), so that E(s) = -1/2 s^T W s + offset for
every configuration with s_0 = +1; ``ising_energy``, ``gauge_fix`` and
``spins_to_bits`` decode.  The ancilla is FIXED at +1 here and never proposed
(flipping it is the global spin flip, a symmetry of the energy that moves
nothing), and so is any spin whose row of W is all zero: such a spin cannot
change the energy, so proposing it would only steal moves.  The candidate mask
is recorded as ``n_candidates``.

State.  Spins S in {-1, +1} of shape (C, n_aug) with C = R x M chains (chain
c = r * M + m sits at temperature m of replica r), a cached local field
f = S @ W kept incrementally (rank-1 update after each flip), the chain energy
E = -1/2 sum_i s_i f_i kept incrementally, and the best state and energy seen by
each chain.  float32 on the device; f and E therefore carry float32 rounding
drift over the run, which only affects move selection and the swap test: every
energy REPORTED is recomputed with ``bqm.energy`` on the CPU in float64.

The sweep (one parallel-trial move on every chain at once, cost O(C x n_aug)):

    dE_i  = 2 s_i f_i                                  for every candidate i at once
    accept_i  =  u_i < exp(-beta dE_i)                 u_i ~ U[0,1): the Metropolis test
                                                       with the chain's own beta
    k  =  argmax_i (accept_i ? key_i : -1)             key_i ~ U[0,1): ONE accepted flip,
                                                       chosen uniformly among the accepted
    s_k <- -s_k;   f <- f - 2 s_k W[:, k];   E <- E + dE_k

No n x n matrix is built per sweep: the rank-1 update reads one row of W per
chain.  At low temperature this is rejection-free in the sense that whenever a
downhill candidate exists it is taken; a chain with no accepted candidate skips
the sweep.  The parallel-trial selection does not satisfy detailed balance
exactly (it is not a Boltzmann sampler), which is irrelevant here: pt is an
optimization heuristic with ``certificate_hint = "heuristic"``.

Replica exchange.  Every ``pt_swap_interval`` sweeps, adjacent temperatures
(m, m+1) of every replica -- even pairs on one round, odd pairs on the next --
swap their configurations with probability min(1, exp((beta_m - beta_{m+1}) x
(E_m - E_{m+1}))).  The measured acceptance rate of every pair is recorded in
``params_used["swap_acceptance_rate"]``: a ladder whose pairs (almost) never
swap is not doing parallel tempering, and the record says so.

Temperature ladder.  Geometric in beta between beta_min and beta_max, both
derived from W's own statistics, with two documented acceptance targets and no
other constant.  Let r_k = sqrt(sum_j W_kj^2) be the RMS local field on spin k
at a uniformly random state, so 2 r_k is the RMS single-flip energy change of
spin k there; r_rms = sqrt(mean_k r_k^2) over the spins that can move (r_k > 0;
the ancilla row is all zero whenever the model has no linear terms, and a spin
with an all-zero row is never proposed, so neither belongs in the average).
Without zero rows r_rms equals sigma_J sqrt(n_aug - 1), sigma_J the RMS
off-diagonal entry of W that ``coupling_scale`` in sb.py uses.
  * hot end:   exp(-beta_min x 2 r_rms) = PT_HOT_ACCEPT (0.5): at the hottest
    temperature a typical uphill move is accepted half the time, so that chain
    walks freely and does not get stuck;
  * cold end:  exp(-beta_max x 2 r_min) = PT_COLD_ACCEPT (1e-3), r_min the
    smallest non-zero r_k: at the coldest temperature even the most weakly coupled
    spin accepts its typical uphill move one time in a thousand, so every chain
    there is a near-greedy descent.
Because r_min <= r_rms (both over the same spins) and ln(1e3) > ln 2,
beta_max > beta_min always, so the ladder is strictly ascending in beta; the
ratio is ln(1e3)/ln(2) x r_rms/r_min (10 to about 300 on compiler-built models,
measured).  An all-zero W (every state has the same energy) gets a flat ladder.

Final descent.  After the last sweep every chain is set to its best-seen state
and polished at zero temperature (only downhill candidates accepted, one per
sweep, uniformly chosen) until no chain has a downhill move or n_aug sweeps have
run; ``polish_sweeps`` / ``polish_converged`` are recorded.  So every reported
state is a local minimum under single flips.

Out of scope (deliberately): isoenergetic cluster moves (Houdayer 2001; Zhu,
Ochoa, Katzgraber 2015).  ICM helps on sparse graphs with a small cluster
percolation threshold and is close to useless on the dense penalized QUBOs the
compiler produces, where the overlap clusters percolate immediately; not
implemented, by decision.

Time budget (the annealer.py / sb.py discipline).  A short pilot on a clone of
the state, with a throwaway generator, measures the per-sweep wall time on this
machine right now: PT_WARMUP_SWEEPS warm-up sweeps plus one exchange round of
each parity first (the first launch of every kernel the run uses -- lazily
loaded CUDA modules, the allocator -- costs milliseconds that no later sweep
pays; measured on a cold process, an unwarmed pilot read 2-4x the true cost
and cut the replicas of a run that would have fitted), then PT_PILOT_REPEATS
timed passes of PT_PILOT_SWEEPS sweeps with swap rounds at the real interval,
of which the FASTEST is the estimate (the standard defence against one-off
stalls; a slow pass can only over-estimate).  The plan fits BUDGET_SAFETY x the
remaining budget by cutting replicas R first (cost is ~ C = R x M; re-measured
after the cut), then sweeps, never below PT_MIN_REPLICAS / PT_MIN_SWEEPS; when
not even the floor fits the solve raises SOLVER_TIMEOUT before running.  A run
cut short by the deadline is SOLVER_TIMEOUT (not reproducible from its record);
a complete run that merely finished late is returned with ``budget_overrun_ms``
and a warning.  Every sizing decision is in ``params_used``.  The clock starts
when the GPU lease is acquired (solvers/_gpu.py); the wait is
``gpu_queue_wait_ms``.  The pilot allocates the state it times (as sb.py does):
the refusal comes before the RUN, not before the first tensor.

Determinism.  One ``torch.Generator`` seeded from ``effective_seed(params)``
inside the lease draws everything (initial spins, the Metropolis and selection
uniforms, the swap uniforms); the pilot draws from a throwaway generator on a
clone and restores the state.  Same seed => byte-identical samples and sizing
decisions ON THE SAME GPU MODEL AND TORCH VERSION ONLY: another card (or a CPU
fallback) reduces in a different order and draws a different stream.  The
measurement keys in ``PT_MEASUREMENT_KEYS`` (clock readings) are the only
params_used entries that legitimately differ between two identical runs.

Memory.  W is n_aug^2 x 4 bytes (float32); the state costs PT_STATE_SLOTS
float32 per spin per chain (S, f, best state, the pilot's clones and the
per-sweep temporaries; measured peak, see the constant).  Free device memory is
checked before anything is allocated (``cuda_mem_info``, as qaoa.py does); a
model whose W plus the floor state does not fit is refused with
PROBLEM_TOO_LARGE_FOR_TIER naming the largest n this GPU affords and pointing at
'annealer'; otherwise R is cut to what fits.  torch is never allowed to OOM.

Output: at most 20 distinct samples in ascending energy, occurrences counted
across chains, certificate_hint "heuristic", every reported energy recomputed
with ``bqm.energy`` on the CPU in float64.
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
from app.solvers.sb import augmented_coupling, gauge_fix, ising_energy, ising_from_bqm, spins_to_bits

#: No algorithmic cap; equals the enterprise "max compiled binary vars" (SPEC 8.3).
PT_MAX_VARS = 10_000
PT_DEFAULT_REPLICAS = 16
PT_DEFAULT_TEMPS = 16
PT_DEFAULT_SWEEPS = 20_000
PT_DEFAULT_SWAP_INTERVAL = 10
#: Floors and ceilings.  One replica per temperature is a complete parallel
#: tempering run; two temperatures are the smallest ladder with an exchange.
PT_MIN_REPLICAS = 1
PT_MAX_REPLICAS = 4096
PT_MIN_TEMPS = 2
PT_MAX_TEMPS = 256
#: Below PT_MIN_SWEEPS a chain has not even completed one descent of a small model.
PT_MIN_SWEEPS = 100
PT_MAX_SWEEPS = 10_000_000
PT_MIN_SWAP_INTERVAL = 1
PT_MAX_SWAP_INTERVAL = 100_000
#: The two acceptance targets the ladder is derived from (module docstring).
PT_HOT_ACCEPT = 0.5
PT_COLD_ACCEPT = 1e-3
#: The pilot: warm-up sweeps plus an exchange round of each parity (first CUDA
#: launches, lazily loaded kernels, the allocator), then PT_PILOT_REPEATS timed
#: passes of PT_PILOT_SWEEPS sweeps with exchange rounds at the real interval so
#: their cost is amortised in; the fastest pass is the estimate.
PT_WARMUP_SWEEPS = 5
PT_PILOT_SWEEPS = 20
PT_PILOT_REPEATS = 3
BUDGET_SAFETY = 0.8
#: The sweep loop looks at the clock (after a device sync) every this many sweeps.
DEADLINE_CHECK_EVERY = 100
#: Keep this much of the free device memory untouched.
MEMORY_MARGIN_BYTES = 128 * 2**20
#: float32 slots per spin per chain the run needs at its peak: S, f, best S (3),
#: the pilot's clones of them (3) and the per-sweep temporaries dE, u, exp, keys,
#: the masked keys, W rows and the accept mask (~7); measured peak on CUDA at
#: n=2000, C=256 was 14.6 slots, so the batch is sized against 16.
PT_STATE_SLOTS = 16
#: params_used keys that are clock readings, not decisions: the only entries
#: two same-seed runs on the same device may legitimately differ in.
PT_MEASUREMENT_KEYS: frozenset[str] = frozenset(
    {"gpu_queue_wait_ms", "ms_per_sweep_estimate", "dynamics_ms", "decode_ms", "budget_overrun_ms"}
)


# ---------------------------------------------------------------------------
# the ladder (numpy, float64, CPU)
# ---------------------------------------------------------------------------


def field_scales(W: np.ndarray) -> np.ndarray:
    """r_k = sqrt(sum_j W_kj^2): the RMS local field on spin k at a random state."""
    Wf = np.asarray(W, dtype=np.float64)
    return np.sqrt(np.sum(Wf * Wf, axis=1))


def candidate_mask(W: np.ndarray) -> np.ndarray:
    """Spins that may be proposed: not the ancilla (column 0, fixed at +1) and not
    a spin with an all-zero row of W (it cannot change the energy)."""
    r = field_scales(W)
    mask = r > 0.0
    if mask.shape[0]:
        mask[0] = False
    return mask


def temperature_ladder(W: np.ndarray, num_temps: int) -> tuple[np.ndarray, dict[str, float]]:
    """Geometric betas (ascending, length num_temps) from W's own statistics; see
    the module docstring for the derivation.  Returns (betas, the scales used)."""
    m = max(int(num_temps), 1)
    r = field_scales(W)
    positive = r[r > 0.0]  # the spins that can move: zero rows (the ancilla on a
    # model without linear terms, isolated spins) are never proposed and stay out
    r_rms = float(np.sqrt(np.mean(positive * positive))) if positive.size else 0.0
    if positive.size == 0 or r_rms <= 0.0:
        # every configuration has the same energy: the ladder is irrelevant
        return np.ones(m, dtype=np.float64), {"field_scale_rms": 0.0, "field_scale_min": 0.0, "beta_min": 1.0, "beta_max": 1.0}
    r_min = float(positive.min())
    beta_min = math.log(1.0 / PT_HOT_ACCEPT) / (2.0 * r_rms)
    beta_max = math.log(1.0 / PT_COLD_ACCEPT) / (2.0 * r_min)
    if m == 1:
        betas = np.array([beta_max], dtype=np.float64)
    else:
        betas = np.geomspace(beta_min, beta_max, num=m, dtype=np.float64)
    return betas, {"field_scale_rms": r_rms, "field_scale_min": r_min, "beta_min": beta_min, "beta_max": beta_max}


# ---------------------------------------------------------------------------
# the dynamics (torch, any device)
# ---------------------------------------------------------------------------


class _State:
    """The tensors one run works on.  Layout (C, n_aug), C = R x M chains, chain
    c = r * M + m at temperature index m of replica r."""

    def __init__(self, W: Any, betas: Any, cand: Any, replicas: int, temps: int, *, generator: Any, device: Any) -> None:
        self.W = W  # (n_aug, n_aug) float32
        self.n = int(W.shape[0])
        self.replicas, self.temps = int(replicas), int(temps)
        self.chains = self.replicas * self.temps
        self.device = device
        self.betas = betas  # (M,) float32
        self.beta = betas.repeat(self.replicas).unsqueeze(1)  # (C, 1)
        self.cand = cand  # (n_aug,) bool
        u = torch.rand(self.chains, self.n, generator=generator, device=device, dtype=torch.float32)
        self.S = torch.where(u < 0.5, -1.0, 1.0)
        self.S[:, 0] = 1.0  # the ancilla is fixed at +1
        self.f = self.S @ self.W
        self.E = -0.5 * torch.sum(self.S * self.f, dim=1)
        self.bestE = self.E.clone()
        self.bestS = self.S.clone()
        pairs = max(self.temps - 1, 0)
        self.swap_attempts = torch.zeros(pairs, device=device, dtype=torch.int64)
        self.swap_accepts = torch.zeros(pairs, device=device, dtype=torch.int64)

    def snapshot(self) -> tuple[Any, ...]:
        return (self.S.clone(), self.f.clone(), self.E.clone(), self.bestE.clone(), self.bestS.clone(),
                self.swap_attempts.clone(), self.swap_accepts.clone())

    def restore(self, snap: tuple[Any, ...]) -> None:
        self.S, self.f, self.E, self.bestE, self.bestS, self.swap_attempts, self.swap_accepts = snap

    def reset_to_best(self) -> None:
        """Current state := best-seen state, fields recomputed exactly (one matmul)."""
        self.S = self.bestS.clone()
        self.f = self.S @ self.W
        self.E = -0.5 * torch.sum(self.S * self.f, dim=1)
        self.bestE = self.E.clone()

    def tensors(self) -> list[Any]:
        return [self.W, self.betas, self.beta, self.cand, self.S, self.f, self.E, self.bestE, self.bestS,
                self.swap_attempts, self.swap_accepts]

    def release(self) -> None:
        self.W = self.betas = self.beta = self.cand = None
        self.S = self.f = self.E = self.bestE = self.bestS = None
        self.swap_attempts = self.swap_accepts = None


def sweep(state: _State, generator: Any, *, greedy: bool = False) -> Any:
    """One parallel-trial move on every chain (module docstring).  greedy=True is
    the zero-temperature variant (only downhill candidates).  Returns the (C, 1)
    bool tensor of chains that moved (no host sync)."""
    S, f, cand = state.S, state.f, state.cand
    dE = 2.0 * S * f  # (C, n)
    if greedy:
        accept = (dE < 0.0) & cand
    else:
        u = torch.rand(dE.shape, generator=generator, device=state.device, dtype=torch.float32)
        accept = (u < torch.exp(-state.beta * dE)) & cand  # dE <= 0 -> exp >= 1 > u: always accepted
    keys = torch.rand(dE.shape, generator=generator, device=state.device, dtype=torch.float32)
    keys = torch.where(accept, keys, -1.0)
    pick = torch.argmax(keys, dim=1, keepdim=True)  # (C, 1): uniform among the accepted
    moved = torch.gather(keys, 1, pick) >= 0.0  # (C, 1)
    s_old = torch.gather(S, 1, pick)
    delta = torch.where(moved, -2.0 * s_old, 0.0)  # s_new - s_old
    rows = state.W.index_select(0, pick.squeeze(1))  # (C, n): one row of W per chain
    f.addcmul_(rows, delta)  # f += (s_new - s_old) W[k, :]  ==  f - 2 s_k W[:, k]
    S.scatter_add_(1, pick, delta)
    state.E.add_(torch.where(moved, torch.gather(dE, 1, pick), 0.0).squeeze(1))
    improved = state.E < state.bestE
    state.bestE = torch.where(improved, state.E, state.bestE)
    state.bestS = torch.where(improved.unsqueeze(1), S, state.bestS)
    return moved


def exchange(state: _State, generator: Any, parity: int) -> None:
    """One replica-exchange round over the pairs (m, m+1) with m == parity (mod 2),
    for every replica: swap with probability min(1, exp(dbeta x dE))."""
    R, M, n = state.replicas, state.temps, state.n
    if M < 2:
        return
    left = torch.arange(int(parity) % 2, M - 1, 2, device=state.device)
    if left.numel() == 0:
        return
    E = state.E.view(R, M)
    dbeta = (state.betas[left] - state.betas[left + 1]).unsqueeze(0)  # (1, P), negative
    dE = E[:, left] - E[:, left + 1]  # (R, P)
    u = torch.rand(dE.shape, generator=generator, device=state.device, dtype=torch.float32)
    acc = u < torch.exp(dbeta * dE)  # (R, P)
    state.swap_attempts[left] += R
    state.swap_accepts[left] += acc.sum(dim=0)
    src = torch.arange(M, device=state.device).unsqueeze(0).expand(R, M).clone()
    src[:, left] = torch.where(acc, left + 1, left)
    src[:, left + 1] = torch.where(acc, left, left + 1)
    idx = src.unsqueeze(2).expand(R, M, n)
    state.S = torch.gather(state.S.view(R, M, n), 1, idx).reshape(R * M, n)
    state.f = torch.gather(state.f.view(R, M, n), 1, idx).reshape(R * M, n)
    state.bestS = torch.gather(state.bestS.view(R, M, n), 1, idx).reshape(R * M, n)
    state.E = torch.gather(E, 1, src).reshape(R * M)
    state.bestE = torch.gather(state.bestE.view(R, M), 1, src).reshape(R * M)


def run_sweeps(
    state: _State,
    generator: Any,
    *,
    num_sweeps: int,
    swap_interval: int,
    deadline: Optional[float] = None,
    first_round: int = 0,
) -> tuple[int, int]:
    """Run up to ``num_sweeps`` sweeps IN PLACE with an exchange round every
    ``swap_interval`` sweeps.  Returns (sweeps completed, exchange rounds run):
    fewer sweeps than asked means the deadline was hit (the caller reports
    SOLVER_TIMEOUT).  Returns rather than raises so no traceback keeps the device
    tensors alive while the lease cleans up."""
    done = 0
    rounds = 0
    interval = max(int(swap_interval), 1)
    cuda = state.device.type == "cuda"
    for t in range(int(num_sweeps)):
        if deadline is not None and t and t % DEADLINE_CHECK_EVERY == 0:
            if cuda:
                torch.cuda.synchronize()
            if time.perf_counter() > deadline:
                break
        sweep(state, generator)
        if (t + 1) % interval == 0:
            exchange(state, generator, first_round + rounds)
            rounds += 1
        done = t + 1
    return done, rounds


def polish(state: _State, generator: Any, max_sweeps: int) -> tuple[int, bool]:
    """Zero-temperature descent of every chain from its best-seen state until no
    chain has a downhill candidate (or max_sweeps).  Returns (sweeps, converged)."""
    state.reset_to_best()
    for t in range(int(max_sweeps)):
        moved = sweep(state, generator, greedy=True)
        if not bool(moved.any()):
            return t + 1, True
    return int(max_sweeps), False


# ---------------------------------------------------------------------------
# the backend
# ---------------------------------------------------------------------------


class PtBackend(SolverBackend):
    name = "pt"
    is_quantum_circuit = False
    solver_class = "classical"
    device = DEVICE_AT_IMPORT

    def __init__(self, max_vars: int = PT_MAX_VARS) -> None:
        self._max_vars = int(max_vars)

    @staticmethod
    def default_replicas(n: int, constrained: bool) -> int:
        """Replicas per temperature: the setting, doubled on penalized models
        (big-M landscapes reward diversification, the sb rule)."""
        settings = get_settings()
        base = int(getattr(settings, "pt_replicas", PT_DEFAULT_REPLICAS))
        if constrained:
            return clamp(2 * base, PT_MIN_REPLICAS, PT_MAX_REPLICAS)
        return clamp(base, PT_MIN_REPLICAS, PT_MAX_REPLICAS)

    @staticmethod
    def affordable_sweeps(remaining_s: float, per_sweep_s: float) -> int:
        """Sweeps that fit in BUDGET_SAFETY x remaining_s (pure arithmetic)."""
        if per_sweep_s <= 0:
            return PT_MAX_SWEEPS
        return int(max(remaining_s, 0.0) * BUDGET_SAFETY / per_sweep_s)

    @staticmethod
    def plan(remaining_s: float, per_sweep_s: float, replicas: int, num_sweeps: int) -> Optional[tuple[int, int, bool]]:
        """(replicas, num_sweeps, needs_repilot).  Keep the schedule if it fits;
        else shrink the replica count proportionally (per-sweep cost ~ chains)
        and re-measure; then the sweeps (never below PT_MIN_SWEEPS); None when
        nothing fits.  The same shape as sb.plan."""
        affordable = PtBackend.affordable_sweeps(remaining_s, per_sweep_s)
        if affordable >= num_sweeps:
            return replicas, num_sweeps, False
        if replicas > PT_MIN_REPLICAS:
            shrunk = max(PT_MIN_REPLICAS, int(replicas * affordable / max(num_sweeps, 1)))
            if shrunk < replicas:
                return shrunk, num_sweeps, True
        if affordable >= PT_MIN_SWEEPS:
            return replicas, int(affordable), False
        return None

    @staticmethod
    def max_affordable_n(free_bytes: int, temps: int) -> int:
        """Largest n whose W (n+1)^2 x 4 B plus the floor state (PT_MIN_REPLICAS x
        temps chains x PT_STATE_SLOTS x 4 B per spin) fits free_bytes (0 if none).
        Pure arithmetic: 4 a^2 + c a <= free with a = n + 1."""
        c = float(PT_MIN_REPLICAS * max(int(temps), 1) * PT_STATE_SLOTS * 4)
        free = float(max(int(free_bytes), 0))
        a = int((-c + math.sqrt(c * c + 16.0 * free)) / 8.0)
        return max(a - 1, 0)

    def capabilities(self) -> dict[str, Any]:
        return {"max_vars": self._max_vars, "deterministic_with_seed": True}

    def _int_option(self, label: str, value: Optional[int], setting_default: int, lo: int, hi: int) -> int:
        """A per-job integer knob: the request when given (``is None``, never
        truthiness: 0 is invalid, not "use the default"), else the setting;
        out-of-range requests are refused, not silently clamped."""
        raw = value if value is not None else getattr(get_settings(), f"pt_{label}", setting_default)
        try:
            out = int(raw)
        except (TypeError, ValueError):
            out = lo - 1
        if out < lo or out > hi:
            raise SolverError(
                f"pt_{label} must be an integer between {lo} and {hi}, got {raw!r}.",
                stage="solving",
                details={"backend": self.name, f"pt_{label}": raw, "min": lo, "max": hi},
            )
        return out

    def solve(self, bqm: dimod.BinaryQuadraticModel, params: SolveParams) -> SolveResult:
        require_binary(bqm, self.name)
        require_torch(self.name)
        n = num_vars(bqm)
        if n > self._max_vars:
            raise SolverError(
                f"Parallel tempering accepts at most {self._max_vars} binary variables on "
                f"this deployment; this model has {n}. Reduce the problem size or contact sales.",
                stage="solving",
                details={"backend": self.name, "max_vars": self._max_vars, "n_vars": n},
            )
        seed = effective_seed(params)
        budget = require_time_budget(self.name, params.time_limit_s)
        constrained = bool(params.constrained)
        temps = self._int_option("temps", params.pt_temps, PT_DEFAULT_TEMPS, PT_MIN_TEMPS, PT_MAX_TEMPS)
        sweeps_target = self._int_option("sweeps", params.pt_sweeps, PT_DEFAULT_SWEEPS, PT_MIN_SWEEPS, PT_MAX_SWEEPS)
        swap_interval = self._int_option(
            "swap_interval", params.pt_swap_interval, PT_DEFAULT_SWAP_INTERVAL, PT_MIN_SWAP_INTERVAL, PT_MAX_SWAP_INTERVAL
        )
        if params.pt_replicas is not None:
            replicas_target = self._int_option("replicas", params.pt_replicas, PT_DEFAULT_REPLICAS, PT_MIN_REPLICAS, PT_MAX_REPLICAS)
            replicas_source = "explicit"
        elif params.num_reads is not None:
            # num_reads is the generic "how many parallel copies" knob (sb/sqa replicas)
            replicas_target = clamp(int(params.num_reads), PT_MIN_REPLICAS, PT_MAX_REPLICAS)
            replicas_source = "num_reads"
        else:
            replicas_target = self.default_replicas(n, constrained)
            replicas_source = "default_constrained" if constrained else "default_unconstrained"

        params_used = base_params_used(params, seed, n)
        params_used.update(
            {
                "num_temps": temps,
                "num_replicas_target": replicas_target,
                "num_replicas_source": replicas_source,
                "num_sweeps_target": sweeps_target,
                "swap_interval": swap_interval,
                "ladder": "geometric",
                "hot_accept_target": PT_HOT_ACCEPT,
                "cold_accept_target": PT_COLD_ACCEPT,
                "dtype": "float32",
            }
        )
        if n == 0:
            params_used.update({"num_sweeps": 0, "num_replicas": 0, "num_chains": 0, "num_reads": 0, "budget_capped": False, "device": "cpu"})
            return trivial_result(self.name, bqm, params_used, "heuristic")

        # Ising form on the CPU (float64), before the lease: cheap and device-free.
        variables, h, J, offset = ising_from_bqm(bqm)
        W_np = augmented_coupling(h, J)
        n_aug = n + 1
        betas_np, scales = temperature_ladder(W_np, temps)
        cand_np = candidate_mask(W_np)
        params_used.update(scales)
        params_used.update({"betas": [float(b) for b in betas_np], "n_candidates": int(cand_np.sum())})
        names = [str(v) for v in variables]

        warnings: list[str] = []
        sweeps_done = 0
        rounds = 0
        num_sweeps = sweeps_target
        replicas = replicas_target
        with gpu_lease(self.name, params.job_id, seed=seed, cancel_check=params.cancel_check) as lease:
            dev = torch.device(lease.device)
            if lease.device != "cuda":
                warnings.append(
                    "No CUDA device is available on this deployment: parallel tempering ran on "
                    "the CPU (torch) instead of the GPU. The result is valid; only the execution "
                    "device differs (a CUDA run with the same seed draws a different random "
                    "stream, so its samples and wall time would differ)."
                )
            t0 = time.perf_counter()  # the solver clock starts at lease acquisition
            deadline = t0 + budget
            replicas = replicas_capped_target = self._fit_memory(lease.device, n_aug, replicas_target, temps, n)
            state: Optional[_State] = None
            W = betas = cand = None
            try:
                with library_errors(self.name, "the parallel tempering run"):
                    W = torch.as_tensor(W_np, dtype=torch.float32, device=dev)
                    betas = torch.as_tensor(betas_np, dtype=torch.float32, device=dev)
                    cand = torch.as_tensor(cand_np, dtype=torch.bool, device=dev)
                    lease.keep.extend([W, betas, cand])
                    gen = torch.Generator(device=dev)
                    gen.manual_seed(seed)
                    state = _State(W, betas, cand, replicas, temps, generator=gen, device=dev)
                    lease.keep.extend(state.tensors())

                    # --- pilot: per-sweep cost right here, right now ---------------
                    per_sweep_s = self._pilot(state, swap_interval, seed)
                    remaining = deadline - time.perf_counter()
                    planned = self.plan(remaining, per_sweep_s, replicas, sweeps_target)
                    if planned is not None and planned[2]:
                        # shrink the batch, rebuild the state from the same seed, re-measure
                        replicas = planned[0]
                        state.release()
                        gen = torch.Generator(device=dev)
                        gen.manual_seed(seed)
                        state = _State(W, betas, cand, replicas, temps, generator=gen, device=dev)
                        lease.keep.extend(state.tensors())
                        per_sweep_s = self._pilot(state, swap_interval, seed)
                        remaining = deadline - time.perf_counter()
                        planned = self.plan(remaining, per_sweep_s, replicas, sweeps_target)
                        if planned is not None and planned[2]:  # still too slow: take the sweep cut
                            affordable = self.affordable_sweeps(remaining, per_sweep_s)
                            planned = (replicas, int(affordable), False) if affordable >= PT_MIN_SWEEPS else None
                    if planned is None:
                        raise SolverTimeoutError(
                            f"Parallel tempering cannot fit even {PT_MIN_SWEEPS} sweeps with "
                            f"{replicas} replicas x {temps} temperatures: {max(remaining, 0.0):.3f} s of "
                            f"the {budget:.3f} s time budget was left after the timing pilot, and a "
                            f"sweep costs about {per_sweep_s * 1000:.3f} ms at this problem size. "
                            "Increase time_limit_s or reduce the problem size.",
                            stage="solving",
                            details={
                                "backend": self.name,
                                "time_limit_s": budget,
                                "remaining_s": round(max(remaining, 0.0), 4),
                                "ms_per_sweep_estimate": round(per_sweep_s * 1000, 4),
                                "num_replicas": replicas,
                                "num_temps": temps,
                                "num_sweeps_target": sweeps_target,
                            },
                        )
                    replicas, num_sweeps, _ = planned

                    # --- the run ----------------------------------------------------
                    sweeps_done, rounds = run_sweeps(
                        state, gen, num_sweeps=num_sweeps, swap_interval=swap_interval, deadline=deadline
                    )
                    if sweeps_done == num_sweeps:
                        polish_sweeps, polish_converged = polish(state, gen, n_aug)
                    else:
                        polish_sweeps, polish_converged = 0, False
                    if lease.device == "cuda":
                        torch.cuda.synchronize()
                    attempts = state.swap_attempts.cpu().numpy()
                    accepts = state.swap_accepts.cpu().numpy()
                    spins = gauge_fix(torch.where(state.S >= 0, 1, -1).to(torch.int8).cpu().numpy())
                    e_dev = state.E.to(torch.float64).cpu().numpy()
                dynamics_s = time.perf_counter() - t0
            finally:
                # drop every device tensor BEFORE the lease cleans up, on every path
                if state is not None:
                    state.release()
                W = betas = cand = None
                lease.keep.clear()
        if sweeps_done < num_sweeps:
            raise SolverTimeoutError(
                f"Parallel tempering ran out of its {budget:.2f} s time budget ({replicas} replicas "
                f"x {temps} temperatures, {sweeps_done} of {num_sweeps} sweeps done). Increase "
                "time_limit_s, pass a smaller pt_replicas or pt_sweeps, or reduce the problem size.",
                stage="solving",
                details={
                    "backend": self.name,
                    "time_limit_s": budget,
                    "num_replicas": replicas,
                    "num_temps": temps,
                    "num_sweeps_planned": num_sweeps,
                    "num_sweeps_completed": sweeps_done,
                    "wall_ms": int(dynamics_s * 1000),
                },
            )

        # decode on the CPU: distinct configurations, energies in float64.  The
        # Ising energies are the same numbers bqm.energy returns (the 200-instance
        # identity test); they order the rows, and only the rows returned are
        # re-scored with bqm.energy -- the honesty rule.
        if np.any(spins[:, 0] < 0):  # never an assert: python -O would drop the guard
            raise SolverError(
                "The parallel-tempering result could not be decoded (internal gauge invariant "
                "violated). Retry, or use solver 'annealer' or 'tabu'.",
                stage="solving",
                details={"backend": self.name, "reason": "gauge fix left an ancilla spin at -1"},
            )
        bits = spins_to_bits(spins)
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
            # A complete run is never discarded for finishing late (annealer.py's stance).
            warnings.append(
                f"The parallel-tempering run finished {overrun_ms} ms over its {budget:.3f} s "
                f"time budget ({replicas} replicas x {temps} temperatures, {num_sweeps} sweeps, "
                "plus the final descent and the decode of the sampled states). The answer is "
                "complete; pass a smaller pt_replicas or pt_sweeps to stay inside the budget."
            )
        rate = [float(a / t) if t else 0.0 for a, t in zip(accepts.tolist(), attempts.tolist())]
        params_used.update(lease.describe())
        params_used.update(
            {
                "num_sweeps": int(num_sweeps),
                "num_replicas": replicas,
                "num_chains": replicas * temps,
                "num_reads": replicas * temps,
                "budget_capped": num_sweeps < sweeps_target or replicas < replicas_capped_target,
                "memory_capped": replicas_capped_target < replicas_target,
                "budget_overrun_ms": overrun_ms,
                "dynamics_ms": int(dynamics_s * 1000),
                "decode_ms": max(0, wall_ms - int(dynamics_s * 1000)),
                "pilot_sweeps": PT_PILOT_SWEEPS,
                "pilot_repeats": PT_PILOT_REPEATS,
                "ms_per_sweep_estimate": round(per_sweep_s * 1000, 4),
                "swap_rounds": int(rounds),
                "swap_acceptance_rate": rate,
                "swap_acceptance_mean": float(np.mean(rate)) if rate else 0.0,
                "polish_sweeps": int(polish_sweeps),
                "polish_converged": bool(polish_converged),
                "distinct_states": int(uniq.shape[0]),
                "device_best_energy": float(e_dev.min() + offset),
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

    def _fit_memory(self, device: str, n_aug: int, replicas: int, temps: int, n: int) -> int:
        """Before anything is allocated: refuse when W plus the floor state cannot
        fit the free device memory (naming the largest n this GPU affords);
        otherwise cut the replica count to what the free memory (minus the
        margin) affords.  Pure arithmetic over ``cuda_mem_info``."""
        if device != "cuda":
            return replicas
        info = cuda_mem_info()
        if info is None:
            return replicas
        free, total = info
        w_bytes = n_aug * n_aug * 4
        per_chain = PT_STATE_SLOTS * 4 * n_aug
        floor_bytes = w_bytes + PT_MIN_REPLICAS * temps * per_chain
        if floor_bytes > free:
            max_n = self.max_affordable_n(free, temps)
            raise ProblemTooLargeForTierError(
                f"Parallel tempering needs {floor_bytes / 2**30:.2f} GiB of GPU memory for the "
                f"{n}-variable coupling matrix and the state of {PT_MIN_REPLICAS * temps} chains, but "
                f"only {max(free, 0) / 2**30:.2f} GiB is free on this GPU ({total / 2**30:.2f} GiB "
                f"total). The largest model this GPU affords with {temps} temperatures is {max_n} "
                "variables. Reduce the problem size, or use solver 'annealer' (or 'tabu').",
                stage="solving",
                details={
                    "backend": self.name,
                    "n_vars": n,
                    "needed_bytes": int(floor_bytes),
                    "needed_gib": round(floor_bytes / 2**30, 3),
                    "free_bytes": int(free),
                    "total_bytes": int(total),
                    "max_vars_affordable": int(max_n),
                    "num_temps": temps,
                    "cap_kind": "gpu_memory",
                    "suggested_solver": "annealer",
                },
            )
        usable = max(free - MEMORY_MARGIN_BYTES, 0)
        affordable = int((usable - w_bytes) / (temps * per_chain)) if per_chain > 0 else replicas
        return max(PT_MIN_REPLICAS, min(replicas, affordable))

    def _pilot(self, state: _State, swap_interval: int, seed: int) -> float:
        """The per-sweep cost on this machine right now (module docstring, "Time
        budget"): warm up every kernel the run launches, then time
        PT_PILOT_REPEATS passes of PT_PILOT_SWEEPS sweeps (exchange rounds at the
        real interval included) and keep the fastest.  Draws come from a
        throwaway generator on a snapshot of the state; the state is restored so
        the measured run starts from the seeded initial state with the seeded
        stream untouched."""
        snap = state.snapshot()
        scratch = torch.Generator(device=state.device)
        scratch.manual_seed(seed + 2)
        cuda = state.device.type == "cuda"
        try:
            run_sweeps(state, scratch, num_sweeps=PT_WARMUP_SWEEPS, swap_interval=swap_interval)
            exchange(state, scratch, 0)  # both exchange parities launch their kernels once
            exchange(state, scratch, 1)
            if cuda:
                torch.cuda.synchronize()
            best = float("inf")
            for _ in range(PT_PILOT_REPEATS):
                tp = time.perf_counter()
                run_sweeps(state, scratch, num_sweeps=PT_PILOT_SWEEPS, swap_interval=swap_interval)
                if cuda:
                    torch.cuda.synchronize()
                best = min(best, (time.perf_counter() - tp) / PT_PILOT_SWEEPS)
            per_sweep_s = max(best, 1e-6)
        finally:
            state.restore(snap)
            del snap
        return per_sweep_s


__all__ = [
    "PT_COLD_ACCEPT",
    "PT_DEFAULT_REPLICAS",
    "PT_DEFAULT_SWAP_INTERVAL",
    "PT_DEFAULT_SWEEPS",
    "PT_DEFAULT_TEMPS",
    "PT_HOT_ACCEPT",
    "PT_MAX_VARS",
    "PT_MEASUREMENT_KEYS",
    "PT_MIN_REPLICAS",
    "PT_MIN_SWEEPS",
    "PT_PILOT_REPEATS",
    "PT_PILOT_SWEEPS",
    "PT_STATE_SLOTS",
    "PtBackend",
    "candidate_mask",
    "exchange",
    "field_scales",
    "polish",
    "run_sweeps",
    "sweep",
    "temperature_ladder",
]
