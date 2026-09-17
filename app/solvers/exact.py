"""Backend A -- dimod.ExactSolver (SPEC section 7.2; INTEROP_NOTES section 2).

Enumerates all 2**n assignments, so the answer is the true optimum and the
certificate hint is "optimal".  Bounded by settings.exact_max_vars (18): n=18
costs ~0.2 s and ~9 MB on the reference machine and both double per extra
variable; dimod itself has no cap, this class is the guard.  Zero
marginal cost, and it keeps trivially enumerable problems away from heuristics.

Signature used (verbatim from the pinned stack):
    dimod.ExactSolver().sample(bqm: BinaryQuadraticModel, **kwargs) -> SampleSet
It takes no solver kwargs (parameters == {}); the seed is irrelevant and is
recorded as given with "seed_used": False.
"""

from __future__ import annotations

import time
from typing import Any, Optional

import dimod

from app.config import get_settings
from app.errors import SolverError
from app.solvers._common import (
    TOP_K,
    base_params_used,
    finalize_rows,
    library_errors,
    num_vars,
    require_binary,
    rows_from_sampleset,
    trivial_result,
)
from app.solvers.base import SolveParams, SolveResult, SolverBackend


class ExactBackend(SolverBackend):
    name = "exact"
    is_quantum_circuit = False

    def __init__(self, max_vars: Optional[int] = None) -> None:
        """max_vars=None reads settings.exact_max_vars at call time (env-overridable)."""
        self._max_vars = max_vars

    @property
    def max_vars(self) -> int:
        if self._max_vars is not None:
            return int(self._max_vars)
        return int(get_settings().exact_max_vars)

    def capabilities(self) -> dict[str, Any]:
        return {"max_vars": self.max_vars, "deterministic_with_seed": True}

    def solve(self, bqm: dimod.BinaryQuadraticModel, params: SolveParams) -> SolveResult:
        require_binary(bqm, self.name)
        n = num_vars(bqm)
        cap = self.max_vars
        if n > cap:
            raise SolverError(
                f"The exact solver enumerates every assignment and accepts at most {cap} "
                f"binary variables; this model has {n}. Use solver 'annealer' (or 'auto') "
                "for this size.",
                stage="solving",
                details={
                    "backend": self.name,
                    "max_vars": cap,
                    "n_vars": n,
                    "suggested_solver": "annealer",
                },
            )

        params_used = base_params_used(params, params.seed, n)
        params_used.update({"seed_used": False, "states_enumerated": 2**n})
        if n == 0:
            return trivial_result(self.name, bqm, params_used, "optimal")

        t0 = time.perf_counter()
        with library_errors(self.name, "the exhaustive enumeration"):
            sampleset = dimod.ExactSolver().sample(bqm)  # all 2**n rows, enumeration order
            best_energy = float(sampleset.first.energy)  # .first is a minimum-energy row
            # truncate() is the cheap ascending top-k (2 ms at n=18); rows are distinct.
            rows = rows_from_sampleset(sampleset.truncate(TOP_K), distinct=False)
        wall_ms = int((time.perf_counter() - t0) * 1000)

        return SolveResult(
            samples=finalize_rows(rows),
            best_energy=best_energy,
            wall_ms=wall_ms,
            backend=self.name,
            params_used=params_used,
            certificate_hint="optimal",  # this IS the ground state
        )
