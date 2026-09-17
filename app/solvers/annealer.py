"""Backend B -- dwave.samplers.SimulatedAnnealingSampler (SPEC section 7.2; INTEROP_NOTES section 3).

The workhorse at any size.  Seeded and reproducible.  num_reads is sized from
the model and then capped by the remaining time budget:

  target    params.num_reads, else clamp(100 + 10n, 200, 2000) for unconstrained
            models and clamp(2000 + 100n, 2000, 10000) when params.constrained
            (big-M landscapes freeze single-flip moves; audit finding S-4).
  cost      a pilot of 1-4 reads with the same seed measures the per-read wall
            time on this machine right now.  num_sweeps stays at the dwave
            default (1000), so cost ~ sweeps * (n + interactions).  The pilot
            includes per-call overhead and therefore over-estimates at small n,
            which errs on the side of fitting the budget (measured: 4 reads at
            n=6 -> 0.75 ms/read vs 0.17 ms/read over 100 reads).
  cap       num_reads = min(target, floor(0.8 * remaining_budget / per_read)).
            Fewer than one affordable read -> SOLVER_TIMEOUT before running.
  backstop  interrupt_function (called between reads) stops the run at the
            deadline.  If it fires, fewer reads than planned come back and the
            run is reported as an overrun -> SOLVER_TIMEOUT (never a silently
            truncated, non-reproducible result).

Signature used (verbatim from the pinned stack, other kwargs at their defaults):
    SimulatedAnnealingSampler().sample(bqm, num_reads=..., seed=..., randomize_order=True,
                                       interrupt_function=...)
Determinism: same seed + same num_reads -> byte-identical SampleSet.  The time
cap can lower num_reads on a slower machine; num_reads is always recorded in
params_used so a run is reproducible from its own record.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

import dimod
from dwave.samplers import SimulatedAnnealingSampler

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

#: The dwave default; recorded so params_used is self-describing.
NUM_SWEEPS = 1000
#: Random single-flip update order.  With the dwave default (sequential sweeps)
#: two domain walls on a cycle chase each other and never annihilate: measured on
#: the 24/50/100-node ring max-cut, the sequential order returned -20/-36/-66 at
#: every seed (optima -24/-50/-100) while the random order returned the optimum at
#: every seed, with identical quality on random instances and ~30% more cost per
#: read.  Still byte-deterministic for a fixed seed.
RANDOMIZE_ORDER = True
#: There is no algorithmic cap; this equals the enterprise "max compiled binary
#: vars" (SPEC section 8.3) so the catalog never advertises more than a plan admits.
ANNEALER_MAX_VARS = 10_000
#: Sanity ceiling for explicit num_reads (memory is reads * n bytes plus energies).
MAX_NUM_READS = 100_000
#: Fraction of the remaining budget the sized run may plan to use.
BUDGET_SAFETY = 0.8


class AnnealerBackend(SolverBackend):
    name = "annealer"
    is_quantum_circuit = False

    def __init__(
        self,
        max_vars: int = ANNEALER_MAX_VARS,
        sampler_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        """sampler_factory exists for tests (fault injection); production uses dwave."""
        self._max_vars = int(max_vars)
        self._sampler_factory = sampler_factory or SimulatedAnnealingSampler

    @staticmethod
    def default_num_reads(n: int, constrained: bool) -> int:
        """SPEC section 7.2 sizing: restarts scale with n, far more when constrained."""
        if constrained:
            return clamp(2000 + 100 * n, 2000, 10_000)
        return clamp(100 + 10 * n, 200, 2000)

    @staticmethod
    def affordable_reads(remaining_s: float, per_read_s: float) -> int:
        """How many reads fit in remaining_s at per_read_s, keeping BUDGET_SAFETY
        headroom.  Pure arithmetic (no clock) so the cap policy is testable without
        depending on how fast this machine happens to be right now."""
        if per_read_s <= 0:
            return MAX_NUM_READS
        return int(max(remaining_s, 0.0) * BUDGET_SAFETY / per_read_s)

    @staticmethod
    def pilot_reads(n: int) -> int:
        """4 reads up to n=500, 2 up to n=1999, then 1 (a single read at n=10 000
        can cost seconds; the pilot must stay a small fraction of any budget)."""
        return max(1, min(4, 2000 // max(n, 1)))

    def capabilities(self) -> dict[str, Any]:
        return {"max_vars": self._max_vars, "deterministic_with_seed": True}

    def solve(self, bqm: dimod.BinaryQuadraticModel, params: SolveParams) -> SolveResult:
        require_binary(bqm, self.name)
        n = num_vars(bqm)
        if n > self._max_vars:
            raise SolverError(
                f"The annealer accepts at most {self._max_vars} binary variables on this "
                f"deployment; this model has {n}. Reduce the problem size or contact sales.",
                stage="solving",
                details={"backend": self.name, "max_vars": self._max_vars, "n_vars": n},
            )
        seed = effective_seed(params)
        budget = require_time_budget(self.name, params.time_limit_s)
        constrained = bool(params.constrained)

        if params.num_reads is not None:
            requested = int(params.num_reads)
            target = clamp(requested, 1, MAX_NUM_READS)
            source = "explicit"
        else:
            requested = None
            target = self.default_num_reads(n, constrained)
            source = "default_constrained" if constrained else "default_unconstrained"

        params_used = base_params_used(params, seed, n)
        params_used.update(
            {
                "num_reads_requested": requested,
                "num_reads_target": target,
                "num_reads_source": source,
                "num_sweeps": NUM_SWEEPS,
                "randomize_order": RANDOMIZE_ORDER,
            }
        )
        if n == 0:
            params_used.update({"num_reads": 0, "budget_capped": False})
            return trivial_result(self.name, bqm, params_used, "heuristic")

        t0 = time.perf_counter()
        deadline = t0 + budget
        with library_errors(self.name, "the annealing run"):
            sampler = self._sampler_factory()

            # --- pilot: measure the per-read cost right here, right now -------------
            pilot = min(self.pilot_reads(n), target)
            tp = time.perf_counter()
            sampler.sample(bqm, num_reads=pilot, seed=seed, randomize_order=RANDOMIZE_ORDER)
            per_read_s = max((time.perf_counter() - tp) / pilot, 1e-6)
            remaining = deadline - time.perf_counter()
            affordable = self.affordable_reads(remaining, per_read_s)
            if affordable < 1:
                raise SolverTimeoutError(
                    f"The annealer cannot fit even one read in the remaining {budget:.2f} s "
                    f"time budget (about {per_read_s * 1000:.1f} ms per read at this problem "
                    "size). Increase time_limit_s or reduce the problem size.",
                    stage="solving",
                    details={
                        "backend": self.name,
                        "time_limit_s": budget,
                        "ms_per_read_estimate": round(per_read_s * 1000, 3),
                        "num_reads_target": target,
                    },
                )
            num_reads = min(target, affordable)

            # --- the run, with the deadline as a hard backstop ----------------------
            sampleset = sampler.sample(
                bqm,
                num_reads=num_reads,
                seed=seed,
                randomize_order=RANDOMIZE_ORDER,
                interrupt_function=lambda: time.perf_counter() >= deadline,
            )
            completed = len(sampleset)
            if completed < num_reads:
                raise SolverTimeoutError(
                    f"The annealer ran out of its {budget:.2f} s time budget after "
                    f"{completed} of {num_reads} reads. Increase time_limit_s, pass a "
                    "smaller num_reads, or reduce the problem size.",
                    stage="solving",
                    details={
                        "backend": self.name,
                        "time_limit_s": budget,
                        "num_reads_planned": num_reads,
                        "num_reads_completed": completed,
                    },
                )
            best_energy = float(sampleset.first.energy)
            rows = rows_from_sampleset(sampleset, distinct=True)
            info = dict(getattr(sampleset, "info", None) or {})
        wall_ms = int((time.perf_counter() - t0) * 1000)

        timing = info.get("timing") or {}
        params_used.update(
            {
                "num_reads": num_reads,
                "budget_capped": num_reads < target,
                "pilot_reads": pilot,
                "ms_per_read_estimate": round(per_read_s * 1000, 3),
                "beta_range": [float(b) for b in (info.get("beta_range") or [])],
                "beta_schedule_type": info.get("beta_schedule_type"),
                "timing_ns": {str(k): int(v) for k, v in timing.items()},
            }
        )
        return SolveResult(
            samples=finalize_rows(rows),
            best_energy=best_energy,
            wall_ms=wall_ms,
            backend=self.name,
            params_used=params_used,
            certificate_hint="heuristic",
        )
