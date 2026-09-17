"""Backend D -- dwave.samplers.TabuSampler (SPEC section 7.2): a second, independent
classical heuristic and the designated baseline row the GPU solvers are measured
against (how it compares with the annealer and sb is measured, never assumed --
see docs/benchmarks/).  CPU, no new dependency.

Signature used (verbatim from the pinned stack, dwave-samplers 1.8.0; long type
annotations elided):

    TabuSampler().sample(bqm, initial_states=None, initial_states_generator='random',
                         num_reads: int | None = None, seed: int | None = None,
                         tenure: int | None = None, timeout: int = 20,
                         num_restarts: int = 1000000, energy_threshold=None,
                         coefficient_z_first=None, coefficient_z_restart=None,
                         lower_bound_z=None, **kwargs) -> dimod.SampleSet

    sampleset.record fields: sample, energy, num_occurrences, num_restarts
    (num_restarts = restarts each read actually completed).  sampleset.info == {}.

Determinism.  The dwave default bounds each read by ``timeout`` (20 ms of wall
clock) and its own docstring warns that "results from the same seed may not be
identical between runs due to finite clock resolution" -- measured: two seeded
default runs on a 3-variable model differed.  This adapter therefore bounds the
search by ``num_restarts`` (measured byte-identical records for the same seed at
n = 6..2000) and uses ``timeout`` only as the deadline backstop.  If the backstop
fires -- ``record.num_restarts`` below the plan, or fewer reads than planned --
the result is not reproducible from its own record, so it is reported as
SOLVER_TIMEOUT rather than returned.  A run that merely finished LATE is a
different matter: the answer is complete and reproducible, so it is returned with
``budget_overrun_ms`` recorded and a warning, exactly as annealer.py returns
rather than discards.  Note the guarantee is weaker than the annealer's: dwave's
tabu ignores ``interrupt_function`` (verified), so a read cannot be stopped part
way; the per-read ``timeout`` is the only lever, and it is capped by the fair
share of the remaining budget so ``num_reads x backstop`` cannot exceed it.

Sizing.  Cost per read is ~ base(n) + num_restarts * per_restart(n) (measured:
n=200 -> 15 ms + 3 ms/restart; n=2000 -> 0.45 s + 0.11 s/restart).  Two one-read
pilots (0 restarts, then 2) fit that line on this machine right now, and then:

  target    num_reads = params.num_reads, else clamp(8 + n/25, 8, 64) unconstrained
            / clamp(16 + n/10, 16, 128) constrained (penalized landscapes reward
            more diversification); num_restarts = 20 (40 constrained).
  cap       keep the restarts, cut reads to what fits in 0.8 x the remaining
            budget; if even one read does not fit, cut the restarts; if not even
            a restart-free read fits -> SOLVER_TIMEOUT before running.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

import dimod
import numpy as np
from dwave.samplers import TabuSampler

from app.errors import SolverError, SolverTimeoutError
from app.solvers._common import (
    base_params_used,
    clamp,
    effective_seed,
    finalize_rows,
    library_errors,
    num_vars,
    require_binary,
    require_time_budget,
    rows_from_sampleset,
    trivial_result,
)
from app.solvers.base import SolveParams, SolveResult, SolverBackend

#: No algorithmic cap; equals the enterprise "max compiled binary vars" (SPEC 8.3).
TABU_MAX_VARS = 10_000
#: Sanity ceilings for explicit requests.
MAX_NUM_READS = 10_000
MAX_NUM_RESTARTS = 100_000
DEFAULT_NUM_RESTARTS = 20
DEFAULT_NUM_RESTARTS_CONSTRAINED = 40
#: Fraction of the remaining budget the sized run may plan to use.
BUDGET_SAFETY = 0.8
#: A per-read backstop this far above the planned per-read share means the plan
#: was wrong (machine load); the run is then reported as a timeout.
BACKSTOP_FACTOR = 1.5
#: ``timeout`` is an int of milliseconds; keep it far from any C overflow.
TIMEOUT_CEILING_MS = 10**8
#: Restart counts used by the two timing pilots.
PILOT_RESTARTS = (0, 2)


class TabuBackend(SolverBackend):
    name = "tabu"
    is_quantum_circuit = False
    solver_class = "classical"
    device = "cpu"

    def __init__(
        self,
        max_vars: int = TABU_MAX_VARS,
        sampler_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        """sampler_factory exists for tests (fault injection); production uses dwave."""
        self._max_vars = int(max_vars)
        self._sampler_factory = sampler_factory or TabuSampler

    @staticmethod
    def default_num_reads(n: int, constrained: bool) -> int:
        if constrained:
            return clamp(16 + n // 10, 16, 128)
        return clamp(8 + n // 25, 8, 64)

    @staticmethod
    def default_num_restarts(constrained: bool) -> int:
        return DEFAULT_NUM_RESTARTS_CONSTRAINED if constrained else DEFAULT_NUM_RESTARTS

    @staticmethod
    def plan(
        remaining_s: float,
        base_s: float,
        per_restart_s: float,
        target_reads: int,
        target_restarts: int,
    ) -> Optional[tuple[int, int]]:
        """(num_reads, num_restarts) that fit BUDGET_SAFETY x remaining_s under the
        cost model reads * (base + restarts * per_restart), or None when not even a
        restart-free read fits.  Pure arithmetic (no clock), so the policy is
        testable independently of how fast this machine happens to be."""
        budget = max(remaining_s, 0.0) * BUDGET_SAFETY
        base = max(base_s, 0.0)
        per = max(per_restart_s, 0.0)
        per_read = base + target_restarts * per
        if per_read > 0 and budget / per_read >= 1.0:
            return min(target_reads, int(budget / per_read)), target_restarts
        if per_read <= 0:
            return target_reads, target_restarts
        if base <= 0 and per <= 0:
            return target_reads, target_restarts
        if budget < base:
            return None
        restarts = int((budget - base) / per) if per > 0 else target_restarts
        return 1, max(0, min(target_restarts, restarts))

    def capabilities(self) -> dict[str, Any]:
        return {"max_vars": self._max_vars, "deterministic_with_seed": True}

    def _no_time(self, *, base_s: float, budget: float, remaining: float, target_reads: int) -> SolverTimeoutError:
        """The 'not even one read fits' refusal, raised from the pilot loop and
        from the plan.  ``remaining`` is what was actually left, not the budget."""
        return SolverTimeoutError(
            f"Tabu search cannot fit even one read: {max(remaining, 0.0):.3f} s of the "
            f"{budget:.3f} s time budget was left after the timing pilot, and a read costs "
            f"about {base_s * 1000:.1f} ms at this problem size. Increase time_limit_s or "
            "reduce the problem size.",
            stage="solving",
            details={
                "backend": self.name,
                "time_limit_s": budget,
                "remaining_s": round(max(remaining, 0.0), 4),
                "ms_per_read_estimate": round(base_s * 1000, 3),
                "num_reads_target": target_reads,
            },
        )

    def solve(self, bqm: dimod.BinaryQuadraticModel, params: SolveParams) -> SolveResult:
        require_binary(bqm, self.name)
        n = num_vars(bqm)
        if n > self._max_vars:
            raise SolverError(
                f"Tabu search accepts at most {self._max_vars} binary variables on this "
                f"deployment; this model has {n}. Reduce the problem size or contact sales.",
                stage="solving",
                details={"backend": self.name, "max_vars": self._max_vars, "n_vars": n},
            )
        seed = effective_seed(params)
        budget = require_time_budget(self.name, params.time_limit_s)
        constrained = bool(params.constrained)

        if params.num_reads is not None:
            requested = int(params.num_reads)
            target_reads = clamp(requested, 1, MAX_NUM_READS)
            source = "explicit"
        else:
            requested = None
            target_reads = self.default_num_reads(n, constrained)
            source = "default_constrained" if constrained else "default_unconstrained"
        target_restarts = clamp(self.default_num_restarts(constrained), 0, MAX_NUM_RESTARTS)

        warnings: list[str] = []
        params_used = base_params_used(params, seed, n)
        params_used.update(
            {
                "num_reads_requested": requested,
                "num_reads_target": target_reads,
                "num_reads_source": source,
                "num_restarts_target": target_restarts,
                "device": "cpu",
            }
        )
        if n == 0:
            params_used.update({"num_reads": 0, "num_restarts": 0, "budget_capped": False})
            return trivial_result(self.name, bqm, params_used, "heuristic")

        t0 = time.perf_counter()
        deadline = t0 + budget
        with library_errors(self.name, "the tabu search"):
            sampler = self._sampler_factory()

            # --- two one-read pilots fit cost = base + restarts * per_restart -------
            # Each pilot is itself bounded by what is left of the budget: an
            # unbounded pilot pair costs base + (base + 2*per_restart) regardless
            # of the budget, which is worst exactly when the budget is smallest
            # (measured: 1.0 s of pilots against a 0.05 s budget at n=2000).
            timings: list[float] = []
            for restarts in PILOT_RESTARTS:
                left = deadline - time.perf_counter()
                if left <= 0:
                    raise self._no_time(base_s=timings[0] if timings else 0.0, budget=budget,
                                        remaining=left, target_reads=target_reads)
                tp = time.perf_counter()
                sampler.sample(
                    bqm, num_reads=1, seed=seed, num_restarts=restarts,
                    timeout=max(1, int(left * 1000)),
                )
                timings.append(max(time.perf_counter() - tp, 1e-6))
            base_s = timings[0]
            per_restart_s = max((timings[1] - timings[0]) / PILOT_RESTARTS[1], 0.0)
            remaining = deadline - time.perf_counter()
            planned = self.plan(remaining, base_s, per_restart_s, target_reads, target_restarts)
            if planned is None:
                raise self._no_time(base_s=base_s, budget=budget, remaining=remaining,
                                    target_reads=target_reads)
            num_reads, num_restarts = planned
            per_read_est = base_s + num_restarts * per_restart_s

            # --- the run, with a per-read backstop that also bounds the TOTAL -----
            # timeout is per read, so num_reads * backstop is the worst case: cap the
            # backstop by the fair share as well as by 1.5x the per-read estimate, and
            # the whole run stays inside what is left of the budget.
            remaining = max(deadline - time.perf_counter(), 0.0)
            share = remaining / max(num_reads, 1)
            backstop_s = min(share, BACKSTOP_FACTOR * per_read_est) if per_read_est > 0 else share
            backstop_ms = int(min(max(1.0, backstop_s * 1000.0), TIMEOUT_CEILING_MS))
            sampleset = sampler.sample(
                bqm,
                num_reads=num_reads,
                seed=seed,
                num_restarts=num_restarts,
                timeout=backstop_ms,
            )
            completed = len(sampleset)
            restarts_done = _restarts_done(sampleset)
            restarts_min = int(restarts_done.min()) if restarts_done is not None else None
            # A read cut short by the backstop did fewer restarts than planned, so the
            # run is NOT reproducible from its record: that is the failure. A complete
            # run that merely finished late is never discarded -- the answer exists and
            # is reproducible; the overrun is reported instead (annealer.py's stance).
            truncated = completed < num_reads or (restarts_min is not None and restarts_min < num_restarts)
            if truncated:
                if completed < num_reads:
                    detail = (
                        f"Tabu search was cut short by its {budget:.3f} s time budget: only "
                        f"{completed} of {num_reads} reads finished. Increase time_limit_s, pass "
                        "a smaller num_reads, or reduce the problem size."
                    )
                else:
                    detail = (
                        f"Tabu search was cut short by its per-read time backstop: a read "
                        f"completed only {restarts_min} of {num_restarts} planned restarts in "
                        f"{time.perf_counter() - t0:.3f} s of a {budget:.3f} s budget, so the "
                        "result is not reproducible and was discarded. Increase time_limit_s, "
                        "pass a smaller num_reads, or reduce the problem size."
                    )
                raise SolverTimeoutError(
                    detail,
                    stage="solving",
                    details={
                        "backend": self.name,
                        "time_limit_s": budget,
                        "wall_ms": int((time.perf_counter() - t0) * 1000),
                        "num_reads_planned": num_reads,
                        "num_reads_completed": completed,
                        "num_restarts_planned": num_restarts,
                        "num_restarts_min_completed": restarts_min,
                    },
                )
            best_energy = float(sampleset.first.energy)
            rows = rows_from_sampleset(sampleset, distinct=True)
        wall_s = time.perf_counter() - t0
        wall_ms = int(wall_s * 1000)
        overrun_ms = max(0, int((wall_s - budget) * 1000))
        if overrun_ms:
            warnings.append(
                f"The tabu run finished {overrun_ms} ms over its {budget:.3f} s time budget "
                f"({num_reads} reads x {num_restarts} restarts). The answer is complete and "
                "reproducible; pass a smaller num_reads to stay inside the budget."
            )

        params_used.update(
            {
                "num_reads": num_reads,
                "num_restarts": num_restarts,
                "num_restarts_min_completed": restarts_min,
                "budget_capped": num_reads < target_reads or num_restarts < target_restarts,
                "budget_overrun_ms": overrun_ms,
                "pilot_restarts": list(PILOT_RESTARTS),
                "ms_per_read_base_estimate": round(base_s * 1000, 3),
                "ms_per_restart_estimate": round(per_restart_s * 1000, 3),
                "ms_per_read_estimate": round(per_read_est * 1000, 3),
                "backstop_timeout_ms": backstop_ms,
                "tenure": None,  # dwave default (derived from n)
            }
        )
        return SolveResult(
            samples=finalize_rows(rows),
            best_energy=best_energy,
            wall_ms=wall_ms,
            backend=self.name,
            params_used=params_used,
            certificate_hint="heuristic",
            device="cpu",
            warnings=warnings,
        )


def _restarts_done(sampleset: dimod.SampleSet) -> Optional[np.ndarray]:
    """The per-read restart counts dwave records (None when a stub sampler lacks them)."""
    try:
        return np.asarray(sampleset.record.num_restarts)
    except (AttributeError, ValueError):
        return None
