# What "quantum" means here

This document exists so that nobody — a salesperson, a customer, a journalist or an engineer reading
the code six months from now — can be misled about what QOPT does. It is not marketing copy with a
disclaimer at the bottom. It is the position, and the product is built to enforce it.

**The one-line version: QOPT runs classical heuristics — two of them, simulated bifurcation and
simulated quantum annealing, quantum-inspired in lineage only; one of them, parallel tempering, plainly
classical on the GPU — and exact classical methods, on a CPU or a GPU, and, on request, one quantum
*algorithm* (QAOA) on a *classical simulator*. There is no quantum hardware in this deployment, and QOPT
claims no quantum speedup.** A GPU does not make anything quantum; it makes a
classical simulation run on a different chip.

---

## Simulators versus hardware

Every solve on this deployment runs on this server's CPU or GPU. Seven backends in three solver
classes, all classical computation; `GET /v1/solvers` labels each row with its `solver_class` and the
`device` it will actually use on this machine:

| Backend | `solver_class` | What it actually is | Quantum circuit? | Hardware? |
|---|---|---|---|---|
| `exact` | classical | `dimod.ExactSolver` — brute-force enumeration of all 2ⁿ states, n ≤ 18 | no | no |
| `annealer` | classical | `dwave.samplers.SimulatedAnnealingSampler` — a **classical** Metropolis annealing heuristic, run on your CPU | no | no |
| `tabu` | classical | `dwave.samplers.TabuSampler` — a **classical** tabu search, run on your CPU; the baseline every GPU solver is benchmarked against | no | no |
| `pt` | classical | parallel tempering (Swendsen & Wang; Hukushima & Nemoto) — a **classical** replica-exchange Monte Carlo heuristic with parallel-trial moves, batched over replicas × temperatures on your GPU (PyTorch/CUDA; CPU with a warning when no GPU exists). No quantum lineage at all: the GPU-classical row the quantum-inspired GPU rows are compared with | no | no |
| `sb` | quantum_inspired | simulated bifurcation (Goto et al.) — a **classical** dynamical-systems heuristic with a quantum lineage, integrated in parallel replicas on your GPU (PyTorch/CUDA; CPU with a warning when no GPU exists) | no | no |
| `sqa` | quantum_inspired | simulated quantum annealing (Martoňák et al.) — a **classical** path-integral Monte Carlo heuristic: Trotter slices of the transverse-field Ising model sampled with Metropolis moves on your GPU (PyTorch/CUDA; CPU with a warning when no GPU exists); "tunnelling" is the coupling between slices | no | no |
| `qaoa` | quantum_simulated | QAOA circuits **simulated** — on your GPU by a purpose-built statevector kernel validated against Qiskit Aer, or on your CPU by Qiskit Aer itself | yes (simulated) | no |
| `hardware` | (slot) | the pluggable slot for a future D-Wave Leap or IBM Runtime adapter | yes | **not enabled** |

Three names invite confusion, so be precise about all three:

- **Simulated annealing is not quantum.** `dwave-samplers`' simulated annealing is a classical
  algorithm from the 1980s. It shares vocabulary and a problem format (QUBO) with D-Wave's quantum
  annealers; it shares no physics. It is here because it is one of the strongest solvers in the box at
  scale — on the committed max-cut benchmark it came second only to `sqa` at 500 and 2 000 variables —
  not because of the word "quantum" in the vendor's name. QOPT does not call it
  "quantum-inspired" anywhere.
- **Simulated bifurcation is a classical quantum-inspired heuristic.** It was derived from a
  quantum-adiabatic model of Kerr-nonlinear oscillators (Goto 2019), and what QOPT runs is the
  classical equations of motion from Goto et al. 2021 (ballistic and discrete SB), integrated with a
  symplectic Euler step on a GPU. "Quantum-inspired" names the lineage of the equations, nothing
  else: there is no superposition, no entanglement and no quantum hardware, and no speedup is
  claimed for it. The benchmark tables never show an `sb` row without the classical `tabu` row
  beside it, and when tabu wins on a size, the table says so.
- **QAOA on a simulator is not a quantum computer.** The Quantum Approximate Optimization Algorithm is
  a real quantum algorithm, and QOPT really runs it — the circuits, the COBYLA parameter optimization,
  the measurement sampling. All of it is simulated on classical hardware, which is *slower* than
  running the classical algorithm directly, because simulating a quantum computer costs more than
  solving the problem does.

Every result says so in machine-readable form: `solver.mode` is `"simulated"` on every job, on every
backend, always. The `hardware` slot is advertised in `GET /v1/solvers` with
`"available_to_you": false` and a description saying no adapter is installed; requesting it is a
`403`, never a silent fallback to a simulator.

If a real adapter is ever registered, it is one file implementing the solver interface plus one
registry entry, and `mode` would change. Until then, treat any claim of hardware execution as false.

## The caveat line

Every explanation QOPT returns ends with a caveat that server code builds for that job. It always opens
*"Computed on a classical computer, not on quantum hardware."* and always closes *"Solutions are audited
for feasibility; optimality is certified only where marked."* Between the two it names only what this
job actually ran, and the method that produced the answer shown:

- the solver backend that sampled the compiled QUBO, with its class and device: simulated annealing,
  tabu search and parallel tempering are classical heuristics; simulated quantum annealing is a classical
  path-integral Monte Carlo heuristic; simulated bifurcation is a classical quantum-inspired heuristic;
  QAOA is a quantum algorithm, simulated on a GPU statevector kernel or with Qiskit Aer on the CPU;
- the classical baseline and, unless it was skipped, the exact classical reference, which ran on the
  original model rather than the QUBO;
- the method whose answer is shown (`solution.produced_by`).

A method that did not run is never named. For the 12-city tour at seed 42 on the annealer, whose answer
the nearest-neighbour + 2-opt baseline replaced, the caveat reads:

> *"Computed on a classical computer, not on quantum hardware. In this job, simulated annealing (the annealer), a classical heuristic, ran on the CPU against the compiled QUBO; the classical nearest-neighbour + 2-opt baseline and the exact classical reference (Held-Karp) ran on the original model. The answer shown was produced by the classical nearest-neighbour + 2-opt baseline. Solutions are audited for feasibility; optimality is certified only where marked."*

and for a max-cut solved on the GPU with simulated bifurcation, whose own answer was returned:

> *"Computed on a classical computer, not on quantum hardware. In this job, simulated bifurcation, a classical quantum-inspired heuristic, ran on the GPU against the compiled QUBO; the classical greedy local flip baseline and the exact classical reference (exact MILP (HiGHS)) ran on the original model. The answer shown was produced by the simulated bifurcation solver. Solutions are audited for feasibility; optimality is certified only where marked."*

Until 2026-09-24 every job carried one fixed caveat that listed QAOA, simulated annealing, tabu search,
simulated quantum annealing and simulated bifurcation whatever had run, and never the method whose answer
was shown. A reader could not tell from it that a classical baseline, not the solver, produced the
answer. The caveat of a GPU job still names simulated bifurcation or simulated quantum annealing as what
it is, so a result produced on the GPU cannot be read as a quantum result by omission.

It is appended by server code after the explanation is produced, in every mode — offline renderer,
Claude prose, `explain: false`, and the fallback paths when the LLM errors or returns nothing. It is
never written by the model, so the model cannot forget it, reword it or be talked out of it. It is
also returned as its own field, `explanation.caveat`, so a client that reformats the prose cannot drop
it by accident.

An independent honesty audit tested exactly this on the earlier fixed caveat, including an explainer
instructed to assert *"Computed on real quantum hardware; no caveat applies"*: the caveat still appeared,
exactly once, at the end, in all six explainer paths and in every API mode. `tests/test_honesty.py`
runs the same six paths on the per-job caveat, and checks for every backend that the caveat names that
backend with its class and no other.

**If you reproduce a QOPT result in a deck, a report or a UI, carry the caveat with it.** That is a
product requirement, not a style preference.

## QAOA is the readiness path, not a solver we recommend

QAOA is in the product for one honest reason: customers want to know whether their problem is the
*kind* of problem a quantum computer could eventually attack, and they want to see it formulated,
compiled and executed through a genuine quantum-algorithm path before they commit to a hardware
budget. That is the value — **quantum-algorithm validation and hardware readiness**, on real circuits,
on their own data, today.

It is not a competitive solver, and the product refuses to pretend otherwise:

- **Explicit request only.** `options.solver: "qaoa"` is the only way to reach it. It is available to
  every API key — there are no plans here, and gating a *weaker* option behind a paywall was never an
  honest thing to sell anyway.
- **`auto` never selects it.** Automatic routing is `n ≤ 18` → `exact`, `n > 18` → `annealer` — or
  `sb` only when the operator has opted in (`QOPT_AUTO_GPU_SB`, default off, on a CUDA machine, for
  models above 200 variables). It is never `qaoa`, in any configuration. With no plan standing
  between a caller and the simulator, **this rule is the only thing keeping an unsuspecting request
  off an exponential path**, so it is swept exhaustively: an independent audit checked n from 0 to
  10 000 across three deployment size guards, including every boundary, and `auto` returned `qaoa`
  zero times; `tests/test_solvers.py` re-checks every combination of the opt-in flag and GPU
  presence. A customer is never defaulted into the measurably weakest option.
- **Hard cap of 24 binary variables on the CPU** (`QOPT_QAOA_MAX_VARS`) **and 30 on the GPU**
  (`QOPT_QAOA_MAX_VARS_GPU`), the latter always subject to a memory guard. Above the cap the backend
  refuses with a clean pointer to the annealer. Simulating a quantum computer costs memory
  exponential in the qubit count — 2ⁿ amplitudes — and the guard refuses any model whose statevector
  would not fit the free GPU memory, stating the GB figure and the largest n the card affords. On a
  4 GB card (the RTX 3050 these docs were first written on) that is **n = 27** in complex64 and 26 in
  complex128, and n = 30, which needs 20 GB, is refused; the guard's arithmetic is tested
  (`tests/test_solvers.py`). The committed benchmark's much larger card (an RTX PRO 6000) ran n = 30. The GPU moves the wall a few qubits out; it does not remove it,
  and it does not make QAOA competitive (see "The GPU is not a quantum computer either").
- **A QAOA run never *earns* a certificate.** The backend's own `certificate_hint` is always
  `heuristic` and is never passed through — nothing QAOA reports can license a claim of optimality.
  A QAOA job can still come back `certificate: "optimal"`, and legitimately so: at 18 IR variables or
  fewer an **independent classical enumeration** of your original model runs alongside every job, and
  if it confirms the returned answer is the true optimum, the certificate is earned by that
  enumeration — which does not care, and cannot tell, which backend produced the sample. Captured
  once while writing these docs (not re-run by a test): a 6-node max-cut submitted with
  `options.solver: "qaoa"` returned `solver.backend: "qaoa"`, `quality.certificate: "optimal"`,
  `quality.baseline_method: "exhaustive"`, `objective_value: 21.0`. Read such a result as "the
  classical enumeration proved this optimal", never as "QAOA proved this optimal". Above that size
  only the exact classical reference can certify or bound a QAOA answer, on exactly the same terms as
  any other backend's.

### The measurement

The committed benchmark (`docs/benchmarks/bench_solvers.md`: seeded random max-cut, one compiled QUBO,
every backend under the same 60 s cap, 2026-09-09) is the number to quote:

| n | `annealer` | `qaoa` (GPU statevector) |
|---|---|---|
| 12 | 38 ms, the optimum | 323 ms, the optimum |
| 18 | 62 ms, the optimum | 341 ms, the optimum |
| 24 | 106 ms, the optimum | 4.9 s, 1.02 % short |
| 30 | 150 ms, the optimum | 49.8 s, 1.38 % short |

QAOA was slower at every size it could run, and from 24 variables it also found a worse cut; above 30
it refuses. That is why it is explicit-request-only. (A design-time measurement on a constrained
20-variable instance — the annealer at 0.08 s finding the optimum, QAOA at 10.3 s 22 % short — pointed
the same way, but no committed benchmark or test reproduces it.)

A smaller run captured once while writing these docs (not re-run by a test) points the same way. The 8-node max-cut demo instance,
`seed: 42`, same server:

| Backend | solver `wall_ms` | `objective_value` | `certificate` |
|---|---|---|---|
| `exact` | **1** | 75.0 | `optimal` |
| `qaoa` (reps = 2, 1024 shots) | **3098** | 75.0 | `optimal`¹ |

¹ Both runs reported `certificate: "optimal"` — but *not* on the strength of the backend. At 8
variables the independent IR-space enumeration confirms the optimum, so the certificate is earned by
that enumeration, not by QAOA. Had the enumeration disagreed, the QAOA answer would have been reported
`heuristic` no matter what the backend claimed. At this size a shot sampler finds the optimum
regardless of parameter quality, which is precisely why a small successful QAOA run certifies the
plumbing and not the optimization power.

### What the QAOA path does prove

That your problem compiles to a QUBO, that the QUBO maps to a circuit, that the circuit runs and
returns a sampled distribution over your decision variables, and that the whole chain is
reproducible under a fixed seed. That is a genuine readiness result, and it is worth what customers
pay for it. It does not prove any advantage, present or future.

## The GPU is not a quantum computer either

Four backends run on the GPU when the deployment has one: `pt` (parallel tempering), `sb` (simulated
bifurcation), `sqa` (simulated quantum annealing) and `qaoa` (the statevector kernel). All four are
classical computation; the GPU is a fast way to do a lot of floating-point arithmetic at once, which is
exactly what a classical simulation is. What QOPT claims for the GPU work, and can show:

- **The two labels are independent, and `pt` shows it.** `solver_class` names where an algorithm's
  equations came from; `device` names the chip it ran on. Before `pt` every classical row was CPU and
  every GPU row was quantum-inspired or quantum-simulated, so a GPU row that beat a CPU row could be
  read as "the quantum-flavoured method won" when all it showed was that a GPU is faster than a CPU.
  `pt` is a classical Markov-chain heuristic with no quantum lineage on the **same** GPU under the
  **same** budget, so the benchmark now asks the question that matters: does the quantum-inspired
  algorithm beat a classical algorithm on the same chip? The tables answer it size by size: on the
  committed max-cut run `pt` tied `sb` and `sqa` up to 100 variables and trailed both at 500 and 2 000.
  All three are classical computations on the same GPU, so that ranks three classical heuristics on
  one problem family — it is not quantum beating classical — and the tables would say so if `pt` won.
  That is a stronger honesty position than the one before it, and a weaker marketing one — by design.

- **One QUBO, three solver classes.** The same compiled model goes unchanged to `exact`/`annealer`/
  `tabu`/`pt` (classical), `sb` and `sqa` (quantum-inspired) and `qaoa` (quantum-simulated). That portability is the
  product claim, and the benchmark harness (`scripts/bench_solvers.py`, tables under
  [`benchmarks/`](benchmarks/)) demonstrates it on seeded random max-cut instances, backend against
  backend, each under the **same 60 s cap** with seed 42 (most rows finish well inside it).
- **The classical rows sit beside every GPU row.** The harness never prints a `pt`, `sb`, `sqa` or
  `qaoa` result without the `tabu` baseline row (and the `annealer` row) next to it; it reports the gap
  of each backend to the exact optimum (n ≤ 18) or to the best energy any backend found, and each size
  ends with sentences naming the best classical CPU row against each GPU heuristic row, and `pt`
  against `sb` and `sqa`. If the annealer or tabu beats a GPU row on some size, or `pt` beats `sb`, the
  table says so — and that is the product working as designed, not a defect to be hidden.
- **No speedup claim, anywhere.** Not in code, not in docs, not in API strings. A GPU heuristic that
  finds a good answer quickly is a good classical heuristic on a fast chip. `solver.mode` stays
  `"simulated"` on every result, GPU or not, and the caveat of a job that ran one names simulated
  bifurcation as a classical quantum-inspired heuristic and simulated quantum annealing as a classical
  path-integral Monte Carlo heuristic.
- **One GPU method at a time.** GPU solves run under an exclusive lease: two GPU jobs never overlap,
  the wait is reported per job (`solver.gpu_queue_wait_ms`) and is not charged to the solver's time
  budget, a cancelled job leaves the queue within about one 0.25 s polling slice (the test allows
  0.6 s), and a wait above
  `QOPT_GPU_LEASE_MAX_WAIT_S` (300 s) fails loudly as `SOLVER_TIMEOUT` ("GPU queue was full") rather
  than degrading silently. A job that is waiting does hold its worker-pool slot meanwhile
  ([`OPERATIONS.md`](OPERATIONS.md) says how to size the pool). CPU backends and the classical
  baseline are never gated and never touch the GPU: the honesty reference must not contend with, or
  be measured on, the device it is meant to check.
- **Honest fallbacks.** Without a CUDA device `pt`, `sb` and `sqa` run on the CPU (torch) and `qaoa` on Qiskit Aer,
  and each result says `device: "cpu"` with a warning — never a fake `"cuda"`.
- **Reproducibility has a scope.** Same seed, same GPU model, same torch build, and a time limit that
  did not cut the run short (the reads or steps actually run are recorded) → identical samples.
  Across GPU models the floating-point reduction order can differ, so bit-identical results are not
  promised there; the torch version and the device name are recorded in `solver.params`.
- **The statevector wall is real.** QAOA's memory is 2ⁿ amplitudes: 8 MB at n = 20, 2 GB at n = 28,
  8 TB at n = 40. The benchmark document plots it. A GPU with 4 GB affords n = 27; a data-centre card
  with 80 GB affords about n = 31. No card affords n = 50. This is why QAOA is a readiness path and
  not a solver, on any device.

## When annealing wins, and when exact does

Choosing a backend is a size question, and `auto` already answers it. The reasoning, if you want to
override it:

**`exact` — up to 18 binary variables.** Enumerates every state, so the answer *is* the optimum and
the certificate is earned. Cost is 2ⁿ: 2¹⁸ is a quarter of a million states and takes milliseconds;
2²⁴ is sixteen million and does not. Available to every API key, because sending a trivially enumerable
problem to a heuristic and calling the answer "quantum" would be embarrassing.

**`annealer` — the default above 18, at any size.** Simulated annealing scales to thousands of
variables, is seeded (the same seed repeats its answer unless the time limit cut its reads short;
`solver.params.num_reads` records what ran), and is the answer `auto` gives when the problem is too
big to enumerate; whether it, `tabu` or `sb` finds the better energy for a given size and budget is
what the benchmark table shows for this hardware. Its restarts are sized to the model and to the remaining time
budget — and to whether the model has penalized constraints, because big-M penalty landscapes freeze
single-flip moves and constrained problems need far more restarts (a design-time case, not re-run by
a test: 300 reads missed a 20-variable constrained optimum that 2000 reads found in 0.72 s). The annealer's own answer carries
no proof — its hint is `heuristic` — and QOPT tells you the truth about that rather than dressing a
good answer up as a proven one: whether the result is certified is decided by the exact classical
reference, which proves or bounds it independently of the solver.

**`qaoa` — never for the answer.** Use it when the question is "can this run as a quantum algorithm",
not "what is the best schedule". Up to 24 variables on the CPU and 30 on the GPU (always subject to
the memory guard; 27 on a 4 GB card), by name.

**`tabu`, `pt` and `sb` — measured, not assumed.** Tabu search is a second, independent classical heuristic
and the designated baseline row the GPU solvers are benchmarked against; parallel tempering is the
classical heuristic on the GPU; simulated bifurcation is the quantum-inspired GPU heuristic. All are
open to every API key. `tabu`, `pt` and `sqa` are never chosen by `auto`; `sb` only when the
operator opts in (`QOPT_AUTO_GPU_SB`, default off, for models above 200 variables on a CUDA machine).
Which of `annealer`, `tabu`, `sb`, `sqa` and `pt` gives the best answer for a given size and time
budget is an empirical question the benchmark tables answer, for max-cut and for the machine they
ran on — on that run `sqa` found the best cut at 500 and 2 000 variables, the annealer came second at
both (ahead of `sb`), and the restart-bounded tabu adapter trailed the annealer, `sb` and `sqa` at both
— so pick from the table, not from the name.

**The honest ranking on this deployment: `exact` where it fits; above that, whichever of `annealer`,
`tabu`, `sb`, `sqa` or `pt` the benchmark table shows for your size and budget — measured on max-cut
only; `qaoa` only when you asked for a readiness demonstration.**

## What `certificate` means

`quality.certificate` takes one of four values, and each is a claim QOPT makes only when it holds:

| `certificate` | What proved it | Arithmetic |
|---|---|---|
| `optimal` | **(a)** every constraint carries a separation certificate from the compiler, the model-level verification flag holds, and the exact solver's ground state passed the feasibility audit against your original constraints; or **(b)** an independent exact method **in the original model's space** proved that the returned objective equals the true optimum: the enumeration of every assignment (up to `QOPT_EXACT_MAX_VARS`, 18 variables), or, above that, the exact reference's knapsack dynamic program or Held-Karp tour algorithm on an unmodified template model | exact (rational) |
| `optimal_milp` | the exact reference's HiGHS mixed-integer solver proved the returned objective optimal: HiGHS's answer passed the feasibility audit, its objective recomputed exactly equals the returned one, and HiGHS's own lower bound, rounded up on the objective's integer grid, reaches it | **floating point**: HiGHS's proof, not an exact one |
| `bounded` | the exact reference stopped at its time limit but left a proven bound: the answer is at most `optimality_gap_bound` from the best possible | floating point (HiGHS's bound) |
| `heuristic` | nothing certified or bounded the returned answer: no reference could run (budget, size, switched off), it failed or was voided, or the answer itself is infeasible | none |

The exact methods of rule (b), and the whole exact reference, work **on the original model** —
original variables, original constraints checked directly, no slack bits, no penalty terms — and never
read the compiled QUBO: if the compiler were wrong, they would disagree with it.

### The certification envelope — read this before pricing on it

Before v1.3, `optimal` stopped at 18 IR variables and above that no bound was reported at all (the
external audit's condition 5). Every job now also runs the exact classical reference, so the envelope
is set by what that reference can finish within its budget — `min(QOPT_REFERENCE_TIME_LIMIT_S, 25 % of
the job's time limit, 25 % of the time left)`, which is 10 s on a default 60 s job:

- **Exact-arithmetic proofs (`optimal`) above 18 variables** exist for two unmodified template
  models: the knapsack (dynamic programming, while items × integer-scaled capacity stays within
  `QOPT_REFERENCE_DP_MAX_CELLS`, 20 million) and the tour up to `QOPT_REFERENCE_HELD_KARP_MAX_CITIES`
  (12) cities (Held-Karp). A template model with an added side constraint or bonus is no longer the
  template's model, so it goes to HiGHS instead.
- **Floating-point proofs (`optimal_milp`)** cover any other model HiGHS solves to optimality within
  the budget.
- **A proven bound (`bounded`)** is what is left when HiGHS runs out of time first.
- **`heuristic`** remains wherever no reference certifies or bounds the answer.

Measured once on this deployment on 2026-09-24 (default settings, seed 42). The goldens are re-run
by `scripts/reference_goldens.py` (recorded output: [`benchmarks/reference_goldens.md`](benchmarks/reference_goldens.md)) and their
optima are checked by `tests/test_reference_pipeline.py`; the other rows are one-off measurements:

| Instance | IR vars | compiled binaries | exact reference | certificate |
|---|---|---|---|---|
| knapsack, 8 items (demo data) | 8 | 15 | enumeration, 0.4 ms | `optimal` |
| TSP, 5 cities (catalog example) | 25 | 25 | Held-Karp, 0.6 ms | `optimal` |
| knapsack, 24 items (5 seeds) | 24 | 31 | dynamic program, 0.5 ms | `optimal` |
| TSP, 12 cities (5 seeds) | 144 | 144 | Held-Karp, 12–61 ms | `optimal` |
| TSP, 12 cities, Held-Karp switched off | 144 | 144 | HiGHS on an MTZ tour model, 12–152 ms | `optimal_milp` |
| scheduling, 10 tasks × 6 slots | 39 | 39 | HiGHS, 3 ms | `optimal_milp` |
| max-cut, 30 nodes | 30 | 30 | HiGHS, 0.57 s | `optimal_milp` |
| max-cut, 100 nodes, dense | 100 | 100 | HiGHS, stopped at its 10 s limit | `bounded` |

The five-city tour shows the change most plainly: it returns 955, which Held-Karp proves optimal, so
the result now says `optimal` where it used to say `heuristic`.

**The bound can be loose, and the reference's own answer can be worse than yours.** On the dense
100-node max-cut above, HiGHS stopped at its 10 s limit holding 6982 while the QUBO path's own answer
was 7583, and HiGHS's proven upper bound was 12537: the returned 7583 is `bounded`, at most 4954
(39.5 %) short of the best possible. That is true and weak — linearising products of binaries
(McCormick) gives loose bounds on dense quadratic objectives. `bounded` means "no worse than this",
never "close".

**A bounded result can differ on a rerun.** A HiGHS run stopped by the clock depends on machine speed:
another run can stop with a different incumbent or bound and, because a strictly better incumbent is
swapped in, can even return a different answer. Such results carry a warning saying so. Wherever the
reference finished, the result is reproducible under its seed like every other.

A second ceiling sits under rule (a) specifically. On ordinary **two-decimal** business data, the
integer scaling needed to keep the penalty maths exact inflates the energy scale until the compiled
model's worst-case float tolerance exceeds half the objective's granularity — at which point the
model **de-certifies itself**. Measured once on a 2-decimal knapsack sweep (not re-run by a test):

| items | compiled binaries | `constraints_certified` | model `separation_certified` | `float_resolution_ok` |
|---|---|---|---|---|
| 10 | 22 | true | true | true |
| 12 | 24 | true | true | true |
| **16** | **28** | true | **false** | **false** |

with a warning naming the cause and the remedy (fewer decimals in the data shrinks the scale). So on
decimal data, **rule (a) stops being available at roughly 28 compiled binaries.** Rule (b) is
unaffected — it enumerates the original model, not the compiled artifact — which is why the 16-item
instance above still reported `optimal`: it has 16 IR variables, inside rule (b)'s range.

Two properties are worth knowing:

**A solver's own opinion is never passed through.** Backends report a `certificate_hint`; the exact
solver says `"optimal"`; the annealer, tabu, simulated bifurcation, simulated quantum annealing and QAOA say `"heuristic"`. QOPT
reads none of them. The audit forged an `"optimal"` hint from the annealer, from QAOA, and from an
invented hardware backend, on a correctly certified compile — every one came back `"heuristic"`.
Today such a job can still come back `optimal` or `optimal_milp`, but only because the exact reference
proved it on the original model — never because of the hint.

**The model-level bar is deliberately stricter than the per-constraint one.** In `/artifacts`,
`verification.separation_certified` is true only when every constraint is certified *and* the compiled
float artifact was proven able to resolve the objective *and* the model was not proven infeasible. The
plain AND over the per-constraint flags is reported separately as `constraints_certified`. A model can
therefore show `constraints_certified: true` and still fail rule (a), with a warning saying so — for instance when an objective coefficient genuinely carries more decimals than the snapping
grid (the warning names the coefficient, the value sent and the decimal places it needs, and says the
cause is precision rather than size). Float representation noise is not such a case:
`4.2700000000000005` is read as 4.27, because every float is re-read at the 15 significant digits
binary64 carries faithfully before snapping is judged. That is the system declining to claim an
optimality it cannot prove from the compiled model, which is the behaviour you want; the exact
reference may still prove it independently, from the original one.

`quality.optimal_objective` is populated only when optimality was proven in exact arithmetic (rule (a)
or (b)); a HiGHS optimum is reported in `quality.reference.objective` instead. Do not read `null` as
zero.

## What `gap_vs_baseline` means

Every job also runs a **classical baseline** — exhaustive enumeration of the original model when it has
at most 18 binary atoms (`QOPT_EXACT_MAX_VARS`), otherwise the template's own greedy heuristic (for a
`generic` model, `multi_start_local_search`) plus a steepest-descent local search, within
min(2 s, 20 % of the time left when postprocessing starts). Then:

```
gap_vs_baseline = baseline_objective − solution_objective     (computed on minimize-normalized values,
                                                               reported in your original sense)
gap_vs_baseline_pct                                            (the same, relative; present when
                                                               |baseline_objective| > 1e-9)
```

**Positive always means "the returned answer beat the classical baseline", in both a minimize and a
maximize problem.**

### `gap_vs_baseline: 0.0` does NOT mean optimal

This is the single easiest number in the payload to misread, so it is worth being blunt about.
`gap_vs_baseline: 0.0` means exactly one thing: **the returned answer and the classical baseline
scored the same.** It says nothing whatsoever about how far either of them is from the true optimum.

Whether a zero gap is good news depends entirely on `baseline_method`:

| `baseline_method` | `gap_vs_baseline: 0.0` means | Optimal? |
|---|---|---|
| `exhaustive` | the enumeration and the solver agree, and the enumeration proved the optimum | yes — and `certificate` will say `optimal` and `optimal_objective` will be populated |
| `ratio_greedy`, `nearest_neighbour_2opt`, `greedy_local_flip`, `score_greedy_swap`, `earliest_feasible_greedy`, `multi_start_local_search` | the answer scored the same as a **greedy heuristic** (it may be that heuristic's own answer: see `solution.produced_by`). Both may be short of optimal; the exact reference, when it ran, says by how much | **unknown** from this field alone |

Measured on this repository before the exact reference existed: the 24-item knapsack at seed 42 (one
of the published goldens) returned 1021 with `gap_vs_baseline: 0.0` — because the ratio-greedy
baseline's answer *was* the returned answer (`source: "classical_baseline"`) — while the true optimum
is 1033: 1.2 % short, with every field correct. The same job now returns 1033, from the exact
reference.

**The rule: `certificate` is the optimality claim; `gap_vs_baseline` is not.** Check `certificate`
first, then `quality.reference` and `optimality_gap_bound` for how far from optimal the answer can be,
and treat the baseline gap as a comparison, never as a guarantee.

What the gap is **not**, more generally: not a comparison against a commercial solver, not a benchmark
against Gurobi or CPLEX, and above all **not evidence of a quantum advantage**. It compares QOPT's
answer against a simple classical method on the same model, and it cannot go negative: a better
baseline answer is returned instead. So it says nothing about the solver. To judge the QUBO path
itself, read `quality.solver_objective` against the baseline (`quality.solver_gap_vs_baseline`,
positive = worse) and against the exact reference (`quality.solver_gap_vs_exact`).

Two honest details:

- **The baseline can win, and when it does you get its answer.** If the classical baseline is feasible
  and strictly better (or the solver's answer is infeasible and the baseline is not), the baseline
  becomes the returned solution, `solution.source` is set to `"classical_baseline"`,
  `solution.produced_by` names the baseline method, and the explanation says so with numbers — the
  solver's own answer and how much worse it was (checked by `tests/test_attribution.py` through the
  whole pipeline). QOPT would rather hand you the better classical answer, labelled, than defend a
  worse "quantum" one. The exact classical reference can win the same way; see the next section.
- **The baseline is gated by the same audit as everything else.** A baseline that violates your
  constraints is discarded with a warning, never swapped in. `quality.baseline_feasible` tells you
  what happened; when it is `false`, `baseline_objective` and `gap_vs_baseline` are `null` rather than
  a misleading number.

## The exact classical reference

Every job also attempts to solve its model — the same IR the compiler receives, never the compiled
QUBO — with an exact classical method, before compiling (`quality.reference.status` is `skipped` when
the budget, the size or a setting ruled it out): the enumeration when the model is small enough, the knapsack
dynamic program or Held-Karp on an unmodified template model, otherwise HiGHS on a mixed-integer
linear model built from yours (products of variables linearised exactly, bounded integers on the grid
their encoding uses). It reports:

```
reference = {method, status, objective, bound, time_s, reason}
  method     exhaustive | knapsack_dp | held_karp | tsp_mtz_milp | milp
  status     proven_optimal | time_limit | infeasible | skipped | error
  objective  the reference's answer; bound = the best any solution can reach (both in your sense)
gap_vs_exact, gap_vs_exact_pct                   returned answer vs the reference objective
optimality_gap_bound, optimality_gap_bound_pct   returned answer vs the proven bound
solver_objective                                 the QUBO path's own best feasible answer, before any swap-in
solver_gap_vs_exact, solver_gap_vs_exact_pct     that answer vs the reference objective
```

Every exact-reference gap reads the same way in both senses: **0 = equal, positive = worse by that
amount** — the opposite orientation to `gap_vs_baseline`, whose positive means "beat the baseline".
With a proven reference `optimality_gap_bound` equals `gap_vs_exact`; with a time-limited one it is the
guaranteed worst case.

Every reference answer is re-checked in exact arithmetic — values in their domains, every original
constraint, the objective recomputed from your model — before it is used or reported, and a failing
one is discarded with a warning. An audited answer that contradicts the reference (better than its
"proven" optimum, feasible although it said infeasible, below its bound) voids it, again with a
warning. The reference never fails a job; the solver gets the time that is left after it.

**When the reference is better, you get its answer:** `solution.source: "exact_reference"`,
`solution.produced_by` naming the method, a warning, and a sentence in the explanation that names the
reference, gives the solver's own answer and how much worse it was — like the classical baseline
swap-in. No explanation says an answer "matches" a method it was copied from (audit finding H-16):
the deterministic renderers never do, and Claude's prose is discarded for the renderer's when it
omits the producer or the solver's own answer, or says "match" (`tests/test_attribution.py`).

### QUBO path vs exact

`solver_objective` keeps the QUBO path's own result visible whatever is returned. On the ten published
goldens (`scripts/reference_goldens.py`, seed 42, default settings; the run recorded in
[`benchmarks/reference_goldens.md`](benchmarks/reference_goldens.md)):

| Instances | exact reference | QUBO path's own answer vs the optimum | returned |
|---|---|---|---|
| TSP, 12 cities, seeds 42–46 | Held-Karp, 12–61 ms | 4.2 % to 35.6 % longer | the optimum: the nearest-neighbour + 2-opt baseline already reached it |
| knapsack, 24 items, seeds 42–46 | dynamic program, 0.5 ms | 5.4 % to 9.6 % less value | the optimum, from the exact reference |

The QUBO path did not reach the optimum on any of the ten; the exact classical methods found it in
milliseconds. That is the measurement, reported as measured: at these sizes an exact classical method
is the right tool, and QOPT hands you its answer while showing you what the QUBO path found.

## Feasibility is a separate claim, and a stronger one

Optimality is often unprovable. **Feasibility is always checked.** Every returned answer is
re-evaluated against your *original* constraints — not against the compiled penalty terms, not against
the QUBO energy — and `solution.feasible` reports the result, with `violations[]` listing
`{label, type, lhs, rhs, slack}` for anything broken. Repaired answers must re-pass the *full* audit
over every constraint before they may be called feasible: fixing one constraint can break another, and
a repair is only a success if the whole model still holds.

When nothing feasible can be found, the job still **succeeds**, flagged, and the explanation *opens*
with a server-authored notice:

> *"Note: this answer violates N constraint(s) — see `violations[]`. It is the least-violating
> candidate found, returned so you have a starting point, not a feasible solution."*

That notice is prepended by code, for the same reason the caveat is appended by code: the numeral
post-check on LLM prose validates *numbers*, not *claims*, so infeasibility has to be asserted by the
server rather than trusted to a paragraph. The audit confirmed this holds even when the model's prose
insists every constraint is satisfied.

**Always check `solution.feasible`.** A `200` and `"status": "succeeded"` mean the pipeline ran, not
that your constraints can be satisfied.

## The reported number is your number

`objective_value` is recomputed from your original model and reported in your original sense. It is
never the QUBO energy, never the penalized energy, never a normalized or offset value. `best_energy`
in the `solver` block is internal provenance; it is not comparable to anything you care about.

An audit corrupted the internal energies, the normalization scale and the offset — including setting
them to NaN and to nonsense values — across twelve runs on three templates. Every customer-facing
number came back byte-identical to the clean run, because none of them are derived from those fields.

## What we do not claim

To be said plainly, because these are the sentences that get people in trouble:

1. **We do not claim a quantum speedup.** Not today, not on this deployment, not on any workload.
2. **We do not claim to run on quantum hardware.** Every solve is classical, on your CPU or your GPU.
   `mode` is `"simulated"` on every result, and a GPU result is still a classical result.
3. **We do not claim QAOA is competitive.** On the committed max-cut benchmark it is slower than the
   classical annealer at every size it runs and, from 24 variables, worse. It is a readiness path,
   priced and positioned as one.
4. **We do not claim the annealer, tabu search, parallel tempering, simulated bifurcation or simulated
   quantum annealing is quantum.** All five are classical heuristics; "quantum-inspired" (sb, sqa)
   describes where their equations came from, not what runs — sqa's "quantum" is the name of the model
   it samples classically — and parallel tempering (pt) has no quantum lineage at all, GPU or not.
5. **We do not claim optimality unless we proved it.** `heuristic` means "we do not know", not "close
   enough".
6. **We do not claim exact-arithmetic optimality at every size.** Above 18 variables, `optimal` comes
   only from the knapsack dynamic program or Held-Karp on an unmodified template model (rule (a) on
   the compiled model aside, which in practice never decides: `exact` stops at 18 binaries, where the
   enumeration of rule (b) always runs); `optimal_milp` is HiGHS's floating-point proof; `bounded` is a proven
   gap, not optimality, and can be loose; where no reference finishes or runs, the answer is
   `heuristic` with no bound.
7. **We do not claim `gap_vs_baseline` is a benchmark or a bound.** It is a comparison against a
   simple classical method on the same model, and `0.0` means "scored the same as the baseline",
   never "optimal". Where a bound exists it is `optimality_gap_bound`.
8. **We do not claim the LLM's formulation is guaranteed correct.** A model can be valid and
   semantically wrong. The formulation engine (FORMULATOR_V4) reads only an uploaded table and the
   customer's words, and is built so that a wrong reading shows before anything is solved: every
   sentence becomes a requirement with a verbatim quote and a status (modelled, not modelled, or
   waiting for an answer); the template's fields are bound to the customer's own columns, so tested
   code still builds the maths, and extra rules become explicit side constraints; server-side checks
   match every quote, name and figure against the text and the whole table, with one repair round;
   nothing is solved until the customer confirms a plain-language restatement that states every
   figure and names every row a rule is about, and that confirmation is checked again against the same
   text and table when it comes back; every requirement left out of the model is disclosed, with its
   reason, on the dry run and on the result. The template renderers read the audit's verdict over
   every constraint, so an answer that breaks one of those added rules is never narrated as having
   passed the audit. The checks bound what the engine can invent, not what it understood — a
   misreading the customer confirms is solved as confirmed — so the risk is stated, not hidden,
   alongside the strict schema, the feasibility audit, full IR transparency and the dry-run endpoint.
   Templates are the supported product; `generic` is labelled best-effort.
9. **We do not claim a performance SLA.** One process and one SQLite file; see
   [`OPERATIONS.md`](OPERATIONS.md).
10. **We do not claim quantum beats classical, or that the GPU solvers beat the CPU ones.** The
    benchmark tables report what was measured, with the classical tabu baseline beside every GPU row
    and the gap to the optimum where it is known; a size where tabu wins is reported as such.
11. **We do not claim bit-identical results across different GPU models.** Same seed, same GPU
    model, same torch build — yes; across models, no promise. Nor across reruns of a job whose exact
    reference stopped at its time limit: that result depends on machine speed, and says so.
12. **We do not claim the QUBO path is competitive with exact classical methods.** On the published
    goldens (the recorded run in `benchmarks/reference_goldens.md`) it never reached the optimum the
    exact reference found in milliseconds; `solver_objective` and `solver_gap_vs_exact` show by how
    much, on every result where a reference ran.
13. **We do not claim the LLM formulation route is validated.** It exists — an uploaded table, a model
    key, a traced formulation the customer confirms — but its QA suite (`qa/formulation_suite`) has
    not been run, and the dashboard never uses it. **Nor do we claim the language model's check
    (`options.assist`, ASSIST_V1) is validated.** The dashboard does use it, when its switch is on: the
    model reads the customer's sentence against their data and adds rules to the model they
    confirm. Code checks every reading before it is shown (quotes, row names, figures, every data
    fact accounted for, and that a field said to carry a rule can carry it) and the compiler proves
    each added rule's penalty, but whether the model read the sentence the way the customer meant it
    is judged only by the customer, on the review, which states in the server's own words what the
    model optimises and what carries each sentence. Some mislabels no code can catch: a rule filed
    as background, a rule about no row in particular said to be carried by a whole-model limit, a
    slot rule whose opposite reading the data happens to hold. It has had an honesty audit
    (`docs/audits/honesty_audit_assist_v1.md`: seven findings, each fixed and pinned by a test), a
    handful of live runs and no QA suite.

## What we do claim, and can show

- Your problem was compiled to a QUBO by a deterministic compiler whose penalty weights carry a
  proof, not a heuristic guess, and whose output is verified before any solver sees it.
- Every answer was audited against your original constraints and, if infeasible, said so loudly.
- Every answer was compared with a classical baseline, and if the baseline was better you got the
  baseline, with the method that produced it named and the solver's own answer shown beside it.
- Every job also attempted an exact classical reference on the same model; where one ran and was
  better you got its answer, with the QUBO path's own result shown beside it.
- Optimality is asserted only where it was proven, by a check independent of the compiler — in exact
  arithmetic for `optimal`, by HiGHS in floating point for `optimal_milp`.
- Runs are seeded and reproducible, except where the exact reference stopped at its time limit (the
  result states it) or the time limit cut the solver's reads short (`solver.params` records the reads
  that ran).
- The exact model that was solved is returned to you in `formulation.ir`, and for every API key
  `GET /v1/jobs/{id}/artifacts` hands you the compiled QUBO summary, the penalty weights with
  per-constraint certificates, the variable map and the raw samples — enough to re-audit every claim
  above yourself, without trusting us.

### The evidence behind these claims

These are independent verifications, run against this codebase as it stood at the time of each audit,
by reviewers who were not allowed to change it. Their counts are the audits' own; nothing re-runs
them, and the code has changed since:

| Audit | Scope | Result |
|---|---|---|
| [`audits/qubo_adversary_report.md`](audits/qubo_adversary_report.md) | the compiler's three correctness theorems, checked against an independently written oracle and brute force, plus a differential comparison against qiskit-optimization's own converter | **915 tests, 0 failed**; 0 disagreements across 150 differential instances |
| [`audits/honesty_audit.md`](audits/honesty_audit.md) | the trust layer: certificate rules, repair re-audit, baseline gating, original-sense reporting, the caveat, the infeasibility notice, the numeral post-check, `auto` never routing to qaoa — re-run after the GPU solver work for the solver taxonomy, the extended caveat, the GPU device fields, the no-GPU fallback, the GPU-queue wait and cancellation, and the benchmark's own wording | **22 of 22 checklist items VERIFIED, 0 failed** (97 tests; the one finding it opened, a developer-docstring wording slip, has since been fixed) |
| [`audits/platform_check.md`](audits/platform_check.md) | the delivery constraints and the ship gate: interpreter, 3.10 syntax, no dependency beyond the pinned stack (torch included), Windows safety, cold boot, offline `pytest`, the demo script, restart safety, the path with a space, and the GPU release checks (`/v1/solvers` rows, sb/qaoa/tabu jobs, two GPU jobs back to back, the benchmark harness) | **13 of 13 checks PASS**, verdict **ship** |
| [`audits/security_review.md`](audits/security_review.md) | keys, tenant scoping, error hygiene, input caps, rate limits, SQL, LLM privacy, log hygiene | 0 critical, 0 major; the two minor findings have since been fixed |
| [`audits/api_e2e_findings.md`](audits/api_e2e_findings.md) | the HTTP contract end to end | see the report |

Every other claim in this document is backed by a test named beside it, by a committed benchmark under
[`benchmarks/`](benchmarks/), or is marked as a one-off or design-time measurement.

---

## For the sales conversation

**Do say:** "We build a validated model from your data — tested templates bind your own columns; an LLM
route that drafts a model from your words exists but has not been validated yet — compile it to a QUBO
with provable penalty weights, and solve that one QUBO with classical solvers, with classical
quantum-inspired heuristics on the GPU, or, on request, with a quantum algorithm on a simulator: the
same model, portable across all three. We have compared the backends against each other on max-cut
under the same time cap; every job also compares its answer with a quick classical baseline (within
min(2 s, 20 % of the time left)) and an exact classical reference, and when either is better you get
that answer, labelled with the method that produced it and the solver's own result beside it. Every
answer is audited against your constraints. For models up to 24 variables (30 on a GPU) the QAOA path
shows today that your problem runs as a simulated quantum circuit, so that when hardware is worth
using you already have the pipeline."

**Do not say:** "quantum speedup", "runs on a quantum computer", "quantum advantage", "faster than
classical solvers", "the GPU solver is quantum", "quantum beats classical", or anything that lets a
listener infer any of those. If a prospect walks away
believing QOPT runs on quantum hardware, the sale was mis-made, however carefully the slide was
worded.

**When they ask "so is this actually quantum?":** no hardware is; the default solvers are classical
heuristics and exact classical methods; only QAOA, on request and on small models, is a quantum
algorithm, and it runs on a simulator. Here is the caveat we attach to every single result, naming
what ran and what produced the answer; here is the readiness path when hardware becomes worth using;
and here is the audit trail on every answer, which is the part that is worth money today.
