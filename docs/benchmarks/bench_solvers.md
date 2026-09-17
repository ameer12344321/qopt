# Solver benchmark — one compiled QUBO, every backend, equal time budgets

Generated 2026-09-09 09:02 UTC by `scripts/bench_solvers.py` on DESKTOP-4URBEKB (Linux 6.6.87.2-microsoft-standard-WSL2, x86_64) (Python 3.12.3, torch 2.14.0+cu130, GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition, free GPU memory at start: 93.1 GiB). Seed 42; **60 s wall-clock budget per backend per size**; instance: max-cut on a seeded random graph (~3 edges per node, integer weights 1..10) built as IR and compiled by the real compiler, so every backend solved the **same compiled BQM**.

**Read this first.** These tables demonstrate that one QUBO is portable across classical (`exact`, `annealer`, `tabu` on the CPU; `pt` on the GPU), quantum-inspired (`sb`, `sqa`) and quantum-simulated (`qaoa`) backends and how each fares against the reference (the exact optimum where it exists, else the best energy any backend found) under the same budget, with the classical `tabu` and `annealer` rows beside every GPU row. They do **not** show, and QOPT does not claim, that quantum beats classical or that a GPU solver beats a CPU solver in general: `pt`, `sb`, `sqa` and `qaoa` are classical computations on a GPU. `pt` (parallel tempering) is the GPU-**classical** row: a classical Markov-chain heuristic with no quantum lineage, on the same chip and under the same budget as `sb` and `sqa`, so the `pt` vs `sb`/`sqa` sentences compare algorithms, not hardware. Each size ends with sentences per GPU heuristic row (`pt`, `sb`, `sqa`): against the best classical CPU row (whichever of `annealer`/`tabu` did better), then against the fixed `tabu` baseline row, and for `sb` and `sqa` against `pt`; where the CPU row or the classical GPU row wins, it says so. `gap` is the energy above the reference (0 = matched it); `objective_cut` is the cut weight decoded from the same energy. `mode` is `simulated` for every row (docs/QUANTUM_HONESTY.md).

Sizes above 256 variables (500, 2000) exceed the IR semantic-lint cap of the public formulation path (`app/ir/validate.py`, `MAX_VARIABLES`); for those the harness lifts that one cap while validating and compiling — every other lint, the sense normalization, the penalty math, the normalization and the verification pass run unchanged — so they benchmark the solver layer on a genuinely compiler-built BQM that a customer could not submit through `POST /v1/jobs` today.

## n = 12 binary variables

Reference: -1.26562 (exact optimum).

| backend | class | device | status | best energy | cut weight | gap | gap % | wall ms | GPU queue wait ms | sized to |
|---|---|---|---|---|---|---|---|---|---|---|
| `exact` | classical | cpu | ok | -1.26562 | 81 | 0 | 0 | 2 | — | states_enumerated=4096 |
| `annealer` | classical | cpu | ok | -1.26562 | 81 | 0 | 0 | 38 | — | num_reads=220, num_sweeps=1000 |
| `pt` | classical | cuda | ok | -1.26562 | 81 | 0 | 0 | 4582 | 0 | num_reads=256, num_replicas=16, num_temps=16, num_sweeps=20000 |
| `sb` | quantum_inspired | cuda | ok | -1.26562 | 81 | 0 | 0 | 170 | 0 | num_reads=512, num_replicas=512, num_steps=1000 |
| `sqa` | quantum_inspired | cuda | ok | -1.26562 | 81 | 0 | 0 | 196 | 0 | num_reads=256, num_replicas=256, num_sweeps=200 |
| `tabu` | classical | cpu | failed:SOLVER_TIMEOUT — Tabu search was cut short by its per-read time backstop: a read completed only 19 of 20 planned restarts in 0.295 s of a 60.000 s budget, so the result is not reproducible and was discarded. Increase time_limit_s, pass a smaller num_reads, or reduce the problem size. | — | — | — | — | 294 | — |  |
| `qaoa` | quantum_simulated | cuda | ok | -1.26562 | 81 | 0 | 0 | 323 | 0 | shots=1024, cost_function_evals=200, kernel=torch_statevector |

pt vs classical CPU: pt and the best classical CPU row (`annealer`) found the same best energy; wall 38 ms (`annealer`) vs 4582 ms (`pt`) under the same 60 s budget. No speedup claim follows from this.

sb vs classical CPU: sb and the best classical CPU row (`annealer`) found the same best energy; wall 38 ms (`annealer`) vs 170 ms (`sb`) under the same 60 s budget. No speedup claim follows from this.
pt vs sb: pt (classical) and sb (quantum-inspired) found the same best energy on the same GPU; wall 4582 ms (`pt`) vs 170 ms (`sb`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

sqa vs classical CPU: sqa and the best classical CPU row (`annealer`) found the same best energy; wall 38 ms (`annealer`) vs 196 ms (`sqa`) under the same 60 s budget. No speedup claim follows from this.
pt vs sqa: pt (classical) and sqa (quantum-inspired) found the same best energy on the same GPU; wall 4582 ms (`pt`) vs 196 ms (`sqa`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

## n = 18 binary variables

Reference: -4.375 (exact optimum).

| backend | class | device | status | best energy | cut weight | gap | gap % | wall ms | GPU queue wait ms | sized to |
|---|---|---|---|---|---|---|---|---|---|---|
| `exact` | classical | cpu | ok | -4.375 | 140 | 0 | 0 | 104 | — | states_enumerated=262144 |
| `annealer` | classical | cpu | ok | -4.375 | 140 | 0 | 0 | 62 | — | num_reads=280, num_sweeps=1000 |
| `pt` | classical | cuda | ok | -4.375 | 140 | 0 | 0 | 4493 | 0 | num_reads=256, num_replicas=16, num_temps=16, num_sweeps=20000 |
| `sb` | quantum_inspired | cuda | ok | -4.375 | 140 | 0 | 0 | 88 | 0 | num_reads=512, num_replicas=512, num_steps=1000 |
| `sqa` | quantum_inspired | cuda | ok | -4.375 | 140 | 0 | 0 | 147 | 0 | num_reads=256, num_replicas=256, num_sweeps=200 |
| `tabu` | classical | cpu | ok | -4.375 | 140 | 0 | 0 | 206 | — | num_reads=8, num_restarts=20 |
| `qaoa` | quantum_simulated | cuda | ok | -4.375 | 140 | 0 | 0 | 341 | 0 | shots=1024, cost_function_evals=200, kernel=torch_statevector |

pt vs classical CPU: pt and the best classical CPU row (`annealer`) found the same best energy; wall 62 ms (`annealer`) vs 4493 ms (`pt`) under the same 60 s budget. No speedup claim follows from this.
tabu vs pt: tabu and pt found the same best energy; wall 206 ms vs 4493 ms.

sb vs classical CPU: sb and the best classical CPU row (`annealer`) found the same best energy; wall 62 ms (`annealer`) vs 88 ms (`sb`) under the same 60 s budget. No speedup claim follows from this.
tabu vs sb: tabu and sb found the same best energy; wall 206 ms vs 88 ms.
pt vs sb: pt (classical) and sb (quantum-inspired) found the same best energy on the same GPU; wall 4493 ms (`pt`) vs 88 ms (`sb`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

sqa vs classical CPU: sqa and the best classical CPU row (`annealer`) found the same best energy; wall 62 ms (`annealer`) vs 147 ms (`sqa`) under the same 60 s budget. No speedup claim follows from this.
tabu vs sqa: tabu and sqa found the same best energy; wall 206 ms vs 147 ms.
pt vs sqa: pt (classical) and sqa (quantum-inspired) found the same best energy on the same GPU; wall 4493 ms (`pt`) vs 147 ms (`sqa`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

## n = 24 binary variables

Reference: -3.0625 (best found by any backend).

| backend | class | device | status | best energy | cut weight | gap | gap % | wall ms | GPU queue wait ms | sized to |
|---|---|---|---|---|---|---|---|---|---|---|
| `exact` | classical | cpu | refused:PROBLEM_TOO_LARGE_FOR_TIER — Solver 'exact' accepts at most 18 binary variables; this problem has 24. Use solver 'annealer' (or 'auto') for this size. | — | — | — | — | — | — |  |
| `annealer` | classical | cpu | ok | -3.0625 | 196 | 0 | 0 | 106 | — | num_reads=340, num_sweeps=1000 |
| `pt` | classical | cuda | ok | -3.0625 | 196 | 0 | 0 | 4535 | 0 | num_reads=256, num_replicas=16, num_temps=16, num_sweeps=20000 |
| `sb` | quantum_inspired | cuda | ok | -3.0625 | 196 | 0 | 0 | 90 | 0 | num_reads=512, num_replicas=512, num_steps=1000 |
| `sqa` | quantum_inspired | cuda | ok | -3.0625 | 196 | 0 | 0 | 188 | 0 | num_reads=256, num_replicas=256, num_sweeps=200 |
| `tabu` | classical | cpu | ok | -3.0625 | 196 | 0 | 0 | 215 | — | num_reads=8, num_restarts=20 |
| `qaoa` | quantum_simulated | cuda | ok | -3.03125 | 194 | 0.03125 | 1.02 | 4905 | 0 | shots=1024, cost_function_evals=200, kernel=torch_statevector |

pt vs classical CPU: pt and the best classical CPU row (`annealer`) found the same best energy; wall 106 ms (`annealer`) vs 4535 ms (`pt`) under the same 60 s budget. No speedup claim follows from this.
tabu vs pt: tabu and pt found the same best energy; wall 215 ms vs 4535 ms.

sb vs classical CPU: sb and the best classical CPU row (`annealer`) found the same best energy; wall 106 ms (`annealer`) vs 90 ms (`sb`) under the same 60 s budget. No speedup claim follows from this.
tabu vs sb: tabu and sb found the same best energy; wall 215 ms vs 90 ms.
pt vs sb: pt (classical) and sb (quantum-inspired) found the same best energy on the same GPU; wall 4535 ms (`pt`) vs 90 ms (`sb`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

sqa vs classical CPU: sqa and the best classical CPU row (`annealer`) found the same best energy; wall 106 ms (`annealer`) vs 188 ms (`sqa`) under the same 60 s budget. No speedup claim follows from this.
tabu vs sqa: tabu and sqa found the same best energy; wall 215 ms vs 188 ms.
pt vs sqa: pt (classical) and sqa (quantum-inspired) found the same best energy on the same GPU; wall 4535 ms (`pt`) vs 188 ms (`sqa`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

## n = 30 binary variables

Reference: -6.8125 (best found by any backend).

| backend | class | device | status | best energy | cut weight | gap | gap % | wall ms | GPU queue wait ms | sized to |
|---|---|---|---|---|---|---|---|---|---|---|
| `exact` | classical | cpu | refused:PROBLEM_TOO_LARGE_FOR_TIER — Solver 'exact' accepts at most 18 binary variables; this problem has 30. Use solver 'annealer' (or 'auto') for this size. | — | — | — | — | — | — |  |
| `annealer` | classical | cpu | ok | -6.8125 | 218 | 0 | 0 | 150 | — | num_reads=400, num_sweeps=1000 |
| `pt` | classical | cuda | ok | -6.8125 | 218 | 0 | 0 | 4520 | 0 | num_reads=256, num_replicas=16, num_temps=16, num_sweeps=20000 |
| `sb` | quantum_inspired | cuda | ok | -6.8125 | 218 | 0 | 0 | 89 | 0 | num_reads=512, num_replicas=512, num_steps=1000 |
| `sqa` | quantum_inspired | cuda | ok | -6.8125 | 218 | 0 | 0 | 230 | 0 | num_reads=256, num_replicas=256, num_sweeps=200 |
| `tabu` | classical | cpu | ok | -6.8125 | 218 | 0 | 0 | 199 | — | num_reads=9, num_restarts=20 |
| `qaoa` | quantum_simulated | cuda | ok | -6.71875 | 215 | 0.09375 | 1.38 | 49771 | 0 | shots=1024, cost_function_evals=15, kernel=torch_statevector, budget-capped |

pt vs classical CPU: pt and the best classical CPU row (`annealer`) found the same best energy; wall 150 ms (`annealer`) vs 4520 ms (`pt`) under the same 60 s budget. No speedup claim follows from this.
tabu vs pt: tabu and pt found the same best energy; wall 199 ms vs 4520 ms.

sb vs classical CPU: sb and the best classical CPU row (`annealer`) found the same best energy; wall 150 ms (`annealer`) vs 89 ms (`sb`) under the same 60 s budget. No speedup claim follows from this.
tabu vs sb: tabu and sb found the same best energy; wall 199 ms vs 89 ms.
pt vs sb: pt (classical) and sb (quantum-inspired) found the same best energy on the same GPU; wall 4520 ms (`pt`) vs 89 ms (`sb`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

sqa vs classical CPU: sqa and the best classical CPU row (`annealer`) found the same best energy; wall 150 ms (`annealer`) vs 230 ms (`sqa`) under the same 60 s budget. No speedup claim follows from this.
tabu vs sqa: tabu and sqa found the same best energy; wall 199 ms vs 230 ms.
pt vs sqa: pt (classical) and sqa (quantum-inspired) found the same best energy on the same GPU; wall 4520 ms (`pt`) vs 230 ms (`sqa`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

## n = 100 binary variables

Reference: -12.8125 (best found by any backend).

| backend | class | device | status | best energy | cut weight | gap | gap % | wall ms | GPU queue wait ms | sized to |
|---|---|---|---|---|---|---|---|---|---|---|
| `exact` | classical | cpu | refused:PROBLEM_TOO_LARGE_FOR_TIER — Solver 'exact' accepts at most 18 binary variables; this problem has 100. Use solver 'annealer' (or 'auto') for this size. | — | — | — | — | — | — |  |
| `annealer` | classical | cpu | ok | -12.8125 | 820 | 0 | 0 | 1384 | — | num_reads=1100, num_sweeps=1000 |
| `pt` | classical | cuda | ok | -12.8125 | 820 | 0 | 0 | 4821 | 0 | num_reads=256, num_replicas=16, num_temps=16, num_sweeps=20000 |
| `sb` | quantum_inspired | cuda | ok | -12.8125 | 820 | 0 | 0 | 103 | 0 | num_reads=512, num_replicas=512, num_steps=1000 |
| `sqa` | quantum_inspired | cuda | ok | -12.8125 | 820 | 0 | 0 | 730 | 0 | num_reads=256, num_replicas=256, num_sweeps=200 |
| `tabu` | classical | cpu | ok | -12.8125 | 820 | 0 | 0 | 512 | — | num_reads=12, num_restarts=20 |
| `qaoa` | quantum_simulated | cuda | refused:PROBLEM_TOO_LARGE_FOR_TIER — Solver 'qaoa' accepts at most 30 binary variables; this problem has 100. Use solver 'annealer' (or 'auto') for this size. | — | — | — | — | — | — |  |

pt vs classical CPU: pt and the best classical CPU row (`annealer`) found the same best energy; wall 1384 ms (`annealer`) vs 4821 ms (`pt`) under the same 60 s budget. No speedup claim follows from this.
tabu vs pt: tabu and pt found the same best energy; wall 512 ms vs 4821 ms.

sb vs classical CPU: sb and the best classical CPU row (`annealer`) found the same best energy; wall 1384 ms (`annealer`) vs 103 ms (`sb`) under the same 60 s budget. No speedup claim follows from this.
tabu vs sb: tabu and sb found the same best energy; wall 512 ms vs 103 ms.
pt vs sb: pt (classical) and sb (quantum-inspired) found the same best energy on the same GPU; wall 4821 ms (`pt`) vs 103 ms (`sb`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

sqa vs classical CPU: sqa and the best classical CPU row (`annealer`) found the same best energy; wall 1384 ms (`annealer`) vs 730 ms (`sqa`) under the same 60 s budget. No speedup claim follows from this.
tabu vs sqa: tabu and sqa found the same best energy; wall 512 ms vs 730 ms.
pt vs sqa: pt (classical) and sqa (quantum-inspired) found the same best energy on the same GPU; wall 4821 ms (`pt`) vs 730 ms (`sqa`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

## n = 500 binary variables

Reference: -61.2188 (best found by any backend).

| backend | class | device | status | best energy | cut weight | gap | gap % | wall ms | GPU queue wait ms | sized to |
|---|---|---|---|---|---|---|---|---|---|---|
| `exact` | classical | cpu | refused:PROBLEM_TOO_LARGE_FOR_TIER — Solver 'exact' accepts at most 18 binary variables; this problem has 500. Use solver 'annealer' (or 'auto') for this size. | — | — | — | — | — | — |  |
| `annealer` | classical | cpu | ok | -61.2031 | 3917 | 0.015625 | 0.0255 | 12536 | — | num_reads=2000, num_sweeps=1000 |
| `pt` | classical | cuda | ok | -60.5 | 3872 | 0.71875 | 1.17 | 5150 | 0 | num_reads=256, num_replicas=16, num_temps=16, num_sweeps=20000 |
| `sb` | quantum_inspired | cuda | ok | -61.0938 | 3910 | 0.125 | 0.204 | 206 | 0 | num_reads=512, num_replicas=512, num_steps=1000 |
| `sqa` | quantum_inspired | cuda | ok | -61.2188 | 3918 | 0 | 0 | 3851 | 0 | num_reads=256, num_replicas=256, num_sweeps=200 |
| `tabu` | classical | cpu | ok | -59.4375 | 3804 | 1.78125 | 2.91 | 1789 | — | num_reads=28, num_restarts=20 |
| `qaoa` | quantum_simulated | cuda | refused:PROBLEM_TOO_LARGE_FOR_TIER — Solver 'qaoa' accepts at most 30 binary variables; this problem has 500. Use solver 'annealer' (or 'auto') for this size. | — | — | — | — | — | — |  |

pt vs classical CPU: **the classical `annealer` beat pt on this size** (lower energy); wall 12536 ms (`annealer`) vs 5150 ms (`pt`) under the same 60 s budget. No speedup claim follows from this.
tabu vs pt: pt found a lower energy than the tabu baseline row; wall 1789 ms vs 5150 ms.

sb vs classical CPU: **the classical `annealer` beat sb on this size** (lower energy); wall 12536 ms (`annealer`) vs 206 ms (`sb`) under the same 60 s budget. No speedup claim follows from this.
tabu vs sb: sb found a lower energy than the tabu baseline row; wall 1789 ms vs 206 ms.
pt vs sb: sb (quantum-inspired) found a lower energy than pt, the classical row on the same GPU; wall 5150 ms (`pt`) vs 206 ms (`sb`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

sqa vs classical CPU: sqa found a lower energy than the best classical CPU row (`annealer`); wall 12536 ms (`annealer`) vs 3851 ms (`sqa`) under the same 60 s budget. No speedup claim follows from this.
tabu vs sqa: sqa found a lower energy than the tabu baseline row; wall 1789 ms vs 3851 ms.
pt vs sqa: sqa (quantum-inspired) found a lower energy than pt, the classical row on the same GPU; wall 5150 ms (`pt`) vs 3851 ms (`sqa`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

## n = 2000 binary variables

Reference: -243.797 (best found by any backend).

| backend | class | device | status | best energy | cut weight | gap | gap % | wall ms | GPU queue wait ms | sized to |
|---|---|---|---|---|---|---|---|---|---|---|
| `exact` | classical | cpu | refused:PROBLEM_TOO_LARGE_FOR_TIER — Solver 'exact' accepts at most 18 binary variables; this problem has 2000. Use solver 'annealer' (or 'auto') for this size. | — | — | — | — | — | — |  |
| `annealer` | classical | cpu | ok | -242.891 | 15545 | 0.90625 | 0.372 | 37946 | — | num_reads=1517, num_sweeps=1000, budget-capped |
| `pt` | classical | cuda | ok | -237.703 | 15213 | 6.09375 | 2.5 | 5586 | 0 | num_reads=256, num_replicas=16, num_temps=16, num_sweeps=20000 |
| `sb` | quantum_inspired | cuda | ok | -242.859 | 15543 | 0.9375 | 0.385 | 1691 | 0 | num_reads=512, num_replicas=512, num_steps=1000 |
| `sqa` | quantum_inspired | cuda | ok | -243.797 | 15603 | 0 | 0 | 20452 | 0 | num_reads=256, num_replicas=256, num_sweeps=200 |
| `tabu` | classical | cpu | ok | -231.281 | 14802 | 12.5156 | 5.13 | 59347 | — | num_reads=64, num_restarts=20 |
| `qaoa` | quantum_simulated | cuda | refused:PROBLEM_TOO_LARGE_FOR_TIER — Solver 'qaoa' accepts at most 30 binary variables; this problem has 2000. Use solver 'annealer' (or 'auto') for this size. | — | — | — | — | — | — |  |

pt vs classical CPU: **the classical `annealer` beat pt on this size** (lower energy); wall 37946 ms (`annealer`) vs 5586 ms (`pt`) under the same 60 s budget. No speedup claim follows from this.
tabu vs pt: pt found a lower energy than the tabu baseline row; wall 59347 ms vs 5586 ms.

sb vs classical CPU: **the classical `annealer` beat sb on this size** (lower energy); wall 37946 ms (`annealer`) vs 1691 ms (`sb`) under the same 60 s budget. No speedup claim follows from this.
tabu vs sb: sb found a lower energy than the tabu baseline row; wall 59347 ms vs 1691 ms.
pt vs sb: sb (quantum-inspired) found a lower energy than pt, the classical row on the same GPU; wall 5586 ms (`pt`) vs 1691 ms (`sb`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

sqa vs classical CPU: sqa found a lower energy than the best classical CPU row (`annealer`); wall 37946 ms (`annealer`) vs 20452 ms (`sqa`) under the same 60 s budget. No speedup claim follows from this.
tabu vs sqa: sqa found a lower energy than the tabu baseline row; wall 59347 ms vs 20452 ms.
pt vs sqa: sqa (quantum-inspired) found a lower energy than pt, the classical row on the same GPU; wall 5586 ms (`pt`) vs 20452 ms (`sqa`). Same chip, same budget: this compares the algorithms, and still claims no speedup.

## Statevector memory versus n — the scaling wall

QAOA statevector simulation stores 2ⁿ complex amplitudes (8 B each in complex64). The memory guard's estimate adds the energy vector and one workspace copy (2ⁿ × 20 B) and refuses any model that does not fit the free GPU memory, naming the GB figure and the largest n the card affords. The table is the reason QAOA is a readiness path and not a solver, on any device.

| n | 2ⁿ × 8 B (complex64) | 2ⁿ × 16 B (complex128) | guard estimate 2ⁿ × 20 B | fits this GPU? |
|---|---|---|---|---|
| 10 | 8.0 KiB | 16.0 KiB | 500.0 KiB | yes |
| 11 | 16.0 KiB | 32.0 KiB | 1.1 MiB | yes |
| 12 | 32.0 KiB | 64.0 KiB | 2.3 MiB | yes |
| 13 | 64.0 KiB | 128.0 KiB | 5.0 MiB | yes |
| 14 | 128.0 KiB | 256.0 KiB | 10.8 MiB | yes |
| 15 | 256.0 KiB | 512.0 KiB | 23.1 MiB | yes |
| 16 | 512.0 KiB | 1.0 MiB | 33.2 MiB | yes |
| 17 | 1.0 MiB | 2.0 MiB | 34.5 MiB | yes |
| 18 | 2.0 MiB | 4.0 MiB | 37.0 MiB | yes |
| 19 | 4.0 MiB | 8.0 MiB | 42.0 MiB | yes |
| 20 | 8.0 MiB | 16.0 MiB | 52.0 MiB | yes |
| 21 | 16.0 MiB | 32.0 MiB | 72.0 MiB | yes |
| 22 | 32.0 MiB | 64.0 MiB | 112.0 MiB | yes |
| 23 | 64.0 MiB | 128.0 MiB | 192.0 MiB | yes |
| 24 | 128.0 MiB | 256.0 MiB | 352.0 MiB | yes |
| 25 | 256.0 MiB | 512.0 MiB | 672.0 MiB | yes |
| 26 | 512.0 MiB | 1.0 GiB | 1.3 GiB | yes |
| 27 | 1.0 GiB | 2.0 GiB | 2.5 GiB | yes |
| 28 | 2.0 GiB | 4.0 GiB | 5.0 GiB | yes |
| 29 | 4.0 GiB | 8.0 GiB | 10.0 GiB | yes |
| 30 | 8.0 GiB | 16.0 GiB | 20.0 GiB | yes |
| 31 | 16.0 GiB | 32.0 GiB | 40.0 GiB | yes |
| 32 | 32.0 GiB | 64.0 GiB | 80.0 GiB | yes |
| 33 | 64.0 GiB | 128.0 GiB | 160.0 GiB | no |
| 34 | 128.0 GiB | 256.0 GiB | 320.0 GiB | no |
| 35 | 256.0 GiB | 512.0 GiB | 640.0 GiB | no |
| 36 | 512.0 GiB | 1.0 TiB | 1.3 TiB | no |
| 37 | 1.0 TiB | 2.0 TiB | 2.5 TiB | no |
| 38 | 2.0 TiB | 4.0 TiB | 5.0 TiB | no |
| 39 | 4.0 TiB | 8.0 TiB | 10.0 TiB | no |
| 40 | 8.0 TiB | 16.0 TiB | 20.0 TiB | no |

```text
n    2^n x 8 B (complex64 statevector)   fits this GPU?
---  ---------------------------------   --------------
10   #                                   8.0 KiB   yes
11   ##                                 16.0 KiB   yes
12   ###                                32.0 KiB   yes
13   ####                               64.0 KiB   yes
14   #####                             128.0 KiB   yes
15   ######                            256.0 KiB   yes
16   #######                           512.0 KiB   yes
17   ########                            1.0 MiB   yes
18   #########                           2.0 MiB   yes
19   ##########                          4.0 MiB   yes
20   ###########                         8.0 MiB   yes
21   ############                       16.0 MiB   yes
22   #############                      32.0 MiB   yes
23   ##############                     64.0 MiB   yes
24   ###############                   128.0 MiB   yes
25   ################                  256.0 MiB   yes
26   #################                 512.0 MiB   yes
27   ##################                  1.0 GiB   yes
28   ###################                 2.0 GiB   yes
29   ####################                4.0 GiB   yes
30   #####################               8.0 GiB   yes
31   ######################             16.0 GiB   yes
32   #######################            32.0 GiB   yes
33   ########################           64.0 GiB   no
34   #########################         128.0 GiB   no
35   ##########################        256.0 GiB   no
36   ###########################       512.0 GiB   no
37   ############################        1.0 TiB   no
38   #############################       2.0 TiB   no
39   ##############################      4.0 TiB   no
40   ###############################     8.0 TiB   no
```

## Environment

- date: 2026-09-09 09:02 UTC
- machine: DESKTOP-4URBEKB (Linux 6.6.87.2-microsoft-standard-WSL2, x86_64)
- python: 3.12.3
- torch: 2.14.0+cu130
- cuda_runtime: 13.0
- gpu: NVIDIA RTX PRO 6000 Blackwell Workstation Edition
- gpu_total: 95.6 GiB
- gpu_free: 93.1 GiB
- gpu_free_bytes: 99970314240
- device_at_import: cuda
- qaoa_max_n_this_gpu_complex64: 32
