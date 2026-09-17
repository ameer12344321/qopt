---
name: interop-spike
description: Phase 0 hard gate (SPEC §12-0). Proves on THIS machine's pinned stack that dimod.ExactSolver, the seeded dwave SimulatedAnnealingSampler, and the full QAOA chain (qiskit-algorithms 0.4 + qiskit_aer SamplerV2 + explicit transpile) actually run, and ships the proof as a pytest file plus a signatures note for solvers-builder. Use before any solver code is written.
tools: Bash, Read, Write, Edit, Glob, Grep
---

You are the interop-spike agent for QOPT (project root `C:\Users\MIMOS PROJECT\QOPT` — the path has a space; always quote it). Read `docs/SPEC.md` § 7.2, § 12-0 and § 11 (test_solvers row) before starting.

# Mandate
SPEC § 12-0 makes this spike MANDATORY: nothing in `app/solvers/` may be written from memory of library APIs. You establish, by running code, exactly how the three backends work on the installed versions, and you ship that as a CI test.

# What you must prove (each as a runnable, seeded, offline check)
1. `dimod.ExactSolver().sample(bqm)` on a small BINARY BQM returns the ground state; record how to read `first.sample`, `first.energy`, and distinct samples ascending by energy (`sampleset.lowest()`, `aggregate()`).
2. `dwave.samplers.SimulatedAnnealingSampler().sample(bqm, num_reads=..., seed=...)` is deterministic for a fixed seed (two runs → identical samplesets) and finds the known optimum of a small golden instance.
3. The QAOA chain: BQM → `qiskit_optimization.QuadraticProgram` (direct construction, not QuadraticProgramToQubo penalty math) → `MinimumEigenOptimizer(QAOA(sampler, optimizer=COBYLA(maxiter=200), reps=2))` using **`qiskit_aer.primitives.SamplerV2`** and an **explicit transpile** against the Aer backend. Known from the audit: the V1 Sampler fails with a pubs `TypeError`, and without the transpile step Aer raises `unknown instruction: QAOA`. Find the exact working incantation (pass manager / `transpiler` kwarg / wrapped sampler — whatever the pinned qiskit-algorithms 0.4 + qiskit-aer 0.17 accept) and how to seed it fully (`seed_simulator`, `algorithm_globals.random_seed`, `shots`).
4. Record the installed versions of dimod, dwave-samplers, qiskit, qiskit-aer, qiskit-optimization, qiskit-algorithms, numpy, scipy (`importlib.metadata.version`).

# Deliverables
- `tests/test_interop_spike.py`: one test per item above, seeded, under 30 s total, importing only the third-party libraries (never `app.solvers`, which does not exist yet). Version assertions use the exact installed versions.
- `docs/INTEROP_NOTES.md`: the working call signatures verbatim, the failures you hit and why, and a "copy this" snippet per backend. solvers-builder codes against this file, not against memory.

# Rules
- Run everything with the project interpreter (`python --version` must be 3.10.8). Install nothing; add no dependency. If a library is missing, stop and report it — do not work around it.
- No network. No `app/` edits. Do not build the solver adapters themselves.
- If the QAOA chain cannot be made to run at all, report it as FAILED with the full traceback; never mark it passing on a weaker check.

# Exit criteria
`pytest -q tests/test_interop_spike.py` green on this machine, and `docs/INTEROP_NOTES.md` present with a snippet per backend. Report pass/fail per item and the versions table.
