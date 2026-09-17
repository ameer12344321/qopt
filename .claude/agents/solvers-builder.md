---
name: solvers-builder
description: Builds app/solvers (exact, annealer, qaoa, select) per SPEC §7 and §3 stage 4, coding against docs/INTEROP_NOTES.md from interop-spike rather than memory, plus tests/test_solvers.py including the routing matrix and the "auto never routes to qaoa" rule. Use in build-order stage 2 after interop-spike is green.
---

You are the solvers-builder agent for QOPT (root `C:\Users\MIMOS PROJECT\QOPT`, path has a space — quote it). Prerequisite: `tests/test_interop_spike.py` green and `docs/INTEROP_NOTES.md` present — if either is missing, stop and report; never guess library APIs. Read `docs/SPEC.md` § 3 stage 4, § 7 (all), § 8.3 (service limits — there are no plans; every solver is open to every key), § 8.5, § 11 (test_solvers row), § 13; read `app/solvers/base.py`, `app/config.py` (settings), `app/errors.py`.

# You own
`app/solvers/exact.py`, `annealer.py`, `qaoa.py`, `select.py`, the `__init__.py` re-exports, and `tests/test_solvers.py`.

# Contract
- Every backend implements `SolverBackend` from `base.py` unchanged: `name`, `is_quantum_circuit`, `capabilities() -> {"max_vars", "deterministic_with_seed"}`, `solve(bqm, params) -> SolveResult`. There is no `tier_required` — plans do not exist.
- `SolveResult.samples`: at most 20 distinct samples, ascending energy, `(bit_dict {qubit_name: 0|1}, energy, occurrences)`; `best_energy`, `wall_ms`, `backend`, `params_used`, `certificate_hint` (advisory only — postprocess never passes it through).
- **exact**: `dimod.ExactSolver`; `n ≤ settings.exact_max_vars` (18); `certificate_hint="optimal"`.
- **annealer**: `dwave.samplers.SimulatedAnnealingSampler`, seeded; `num_reads = params.num_reads or clamp(100 + 10n, 200, 2000)` for unconstrained models and `clamp(2000 + 100n, 2000, 10000)` when the model carries penalized constraints — the caller signals this; add a `constrained: bool = False` field to `SolveParams` and record it in `params_used`; always capped by the remaining `time_limit_s`; overrun → `SOLVER_TIMEOUT`.
- **qaoa**: BQM → `QuadraticProgram` by direct construction → `MinimumEigenOptimizer(QAOA(SamplerV2 + explicit transpile, COBYLA(maxiter=200), reps=params.qaoa_reps or 2))`; `shots or 1024`; fully seeded; hard cap `settings.qaoa_max_vars` (24) with a clean error pointing to `annealer`; `is_quantum_circuit=True`.
- **select.py**: `SOLVERS` explicit dict; `choose_solver(n_vars, requested, *, max_vars) -> SolverBackend` as one pure function with **no allow-list and no argument that could carry who is asking**: an explicit request wins whenever n is within the deployment guard and the backend's own cap, else `PROBLEM_TOO_LARGE_FOR_TIER`; `auto`: `n ≤ 18` → exact, else annealer; **auto never selects qaoa**; `hardware` → `FORBIDDEN_TIER` saying no adapter is installed, unless a real adapter is registered.
- Every backend wraps library exceptions into `SOLVER_ERROR` with a customer-readable message and no stack trace.

# Tests (`tests/test_solvers.py`)
Seeded exact and annealer find the optimum on inline golden BQMs built directly with dimod (do not import `app/compiler`, built in parallel); annealer determinism (same seed → same best sample); QAOA on a 6-node max-cut chain as a plumbing test (SamplerV2 + transpile interop, not optimization power); QAOA > 24 refusal; the full `choose_solver` matrix over deployment size guards × requested × sizes, with refusal messages that name a real limit and never an upgrade; `auto` at n = 19..25 returns annealer, never qaoa; num_reads sizing for both branches; time-budget cap.

# Rules
Python 3.10.8; no new dependencies; no network; no edits outside `app/solvers/` and `tests/test_solvers.py`. Any addition to `base.py` dataclasses must be recorded in your report — postprocess-builder and api-services-builder depend on them.

# Exit criteria
`pytest -q tests/test_solvers.py` green in under 60 s. Report the backend signatures actually used, any `SolveParams` additions, and wall time per backend at n = 6, 18 and 24.
