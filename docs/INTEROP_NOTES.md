# INTEROP_NOTES — Phase 0 interop spike (SPEC § 12-0, § 7.2, § 11 `test_solvers` row)

**Status: all four mandated items PASS** on this machine, 2026-09-02.
CI test: `tests/test_interop_spike.py` (6 tests, `python -m pytest -q tests/test_interop_spike.py`
→ `6 passed in 4.92s`).

Everything below was established by *running* the pinned libraries on the project interpreter.
`app/solvers/` must be written against this file, not against memory of the library APIs
(SPEC § 12-0). Where a call signature is load-bearing it is quoted verbatim from `inspect.signature`
on the installed version. Anything not listed under a backend was **not tested** (see § 5).

---

## 0. Pinned versions (item 4)

| Package | Installed | How read |
|---|---|---|
| Python | 3.10.8 (`C:\Users\ameer\AppData\Local\Programs\Python\Python310\python.exe`; do **not** use `py`, it launches 3.14) | `sys.version` |
| dimod | **0.12.22** | `importlib.metadata.version("dimod")` |
| dwave-samplers | **1.8.0** | `importlib.metadata.version("dwave-samplers")` |
| qiskit | **1.4.6** | `importlib.metadata.version("qiskit")` |
| qiskit-aer | **0.17.2** | `importlib.metadata.version("qiskit-aer")` |
| qiskit-optimization | **0.7.0** | `importlib.metadata.version("qiskit-optimization")` |
| qiskit-algorithms | **0.4.0** | `importlib.metadata.version("qiskit-algorithms")` |
| numpy | **2.2.6** | `importlib.metadata.version("numpy")` |
| scipy | **1.15.3** | `importlib.metadata.version("scipy")` |

`test_item4_installed_versions_are_the_pinned_ones` asserts these exact strings (and Python 3.10.x).
If a version bump is ever needed, re-run the whole spike and update this file first.

---

## 1. Golden instance used everywhere (matches SPEC § 11 "6-node max-cut chain")

Max-cut on the 6-cycle, written as a **BINARY BQM to minimise**:
`min Σ_(i,j)∈ring (-x_i - x_j + 2 x_i x_j)` → linear bias -2.0 on every `x{i}`, quadratic +2.0 on
each ring edge, offset 0. Optimum energy **-6.0** at exactly two states, `010101` and `101010`
(`x0..x5` order). Verified by brute force (`dimod.ExactSolver`, 64 rows).

```python
import dimod
RING_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]
def ring_maxcut_bqm() -> dimod.BinaryQuadraticModel:
    linear = {f"x{i}": 0.0 for i in range(6)}; quadratic = {}
    for i, j in RING_EDGES:
        linear[f"x{i}"] -= 1.0; linear[f"x{j}"] -= 1.0; quadratic[(f"x{i}", f"x{j}")] = 2.0
    return dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.BINARY)
```

---

## 2. Backend A — `dimod.ExactSolver` (item 1)  — PASS

### 2.1 Call

```python
ss = dimod.ExactSolver().sample(bqm)      # signature: sample(self, bqm: BinaryQuadraticModel, **kwargs) -> SampleSet
```
`ExactSolver().parameters == {}` and `.properties == {}` — it takes **no** solver kwargs. It enumerates
all `2**n` assignments; `len(ss) == 2**n`, `ss.info == {}`, `ss.vartype is dimod.BINARY` (for a BINARY BQM).

Measured cost (chain BQM): n=10 → 1 ms, n=14 → 12 ms, **n=18 → 183 ms, record = 8.9 MB (262 144 rows)**.
Memory doubles per variable; the SPEC cap `exact_max_vars = 18` is the guard — there is no cap in dimod.

### 2.2 How to read a `SampleSet` (applies to every dimod-style sampleset, incl. the annealer)

| Accessor | Returns | Verified behaviour on 0.12.22 |
|---|---|---|
| `ss.first` | `Sample(sample=<dict>, energy=<np.float64>, num_occurrences=<np.int64>)` | `next(ss.data(sorted_by="energy"))` — **a** minimum-energy row (`first.energy == ss.record.energy.min()`). Tie order among equal energies uses non-stable `np.argsort` → deterministic for the same record, but an implementation detail; don't depend on *which* ground state it is. |
| `ss.first.sample` | plain `dict` `{variable: np.int8}` | `dict(first.sample)` works; cast values with `int()` before JSON. `first.sample["x0"]` indexing works. |
| `ss.record` | numpy structured array, dtype `[('sample','i1',(n,)), ('energy','<f8'), ('num_occurrences','<i8')]` | **Raw order is NOT energy order.** ExactSolver = enumeration order (`000,100,110,010,…`); annealer = read order. Column order of `record.sample` == `list(ss.variables)`. |
| `ss.variables` | `Variables([...])` | BQM insertion order (`list(bqm.variables)`). |
| `ss.data(fields=None, sorted_by='energy', name='Sample', reverse=False, sample_dict_cast=True, index=False)` | iterator of namedtuples | **Ascending energy by default**; `sorted_by=None` keeps record order. `d.sample` is a dict when `sample_dict_cast=True`. |
| `ss.lowest(rtol=1e-05, atol=1e-08)` | `SampleSet` | All rows with energy `np.isclose` to the minimum. **NOT deduplicated** — an annealer run returned 41 rows for 2 distinct ground states. Use `ss.lowest().aggregate()` (== `ss.aggregate().lowest()`) for *distinct* ground states. |
| `ss.aggregate()` | `SampleSet` | Merges identical samples, sums `num_occurrences` (sum == `num_reads` for the annealer). **Result is NOT energy-sorted** (the printed repr sorts, the record doesn't). Cost: 1.4 s at 262 144 rows — skip it for ExactSolver output (rows are already distinct). |
| `ss.truncate(n, sorted_by='energy')` | `SampleSet` | First `n` rows ascending by energy; 2 ms at n=18. |
| `ss.samples(n=None, sorted_by='energy')` | `SamplesArray` | Indexable; `ss.samples()[0]` is a dict-like view of the best sample. |
| `bqm.energy(sample_dict)` | float | Equals the recorded `energy` for every row (asserted). |

Other facts: `bqm.linear` / `bqm.quadratic` are mapping views; quadratic keys come back in **either**
order (`('b','a')` for a model built with `('a','b')`); `bqm.offset` is a float; `bqm.vartype is dimod.BINARY`
is the right vartype check. All numeric values are numpy scalars (`np.int8`, `np.float64`, `np.int64`) —
cast to `int` / `float` for JSON.

### 2.3 Copy this — exact backend

```python
import time, dimod

def solve_exact(bqm: dimod.BinaryQuadraticModel, *, top_k: int = 20):
    """Returns (rows, best_energy, wall_ms). rows: <= top_k distinct samples, ascending energy."""
    assert bqm.vartype is dimod.BINARY
    t0 = time.perf_counter()
    ss = dimod.ExactSolver().sample(bqm)                # all 2**n assignments, unsorted record
    wall_ms = int((time.perf_counter() - t0) * 1000)
    rows = [
        ({str(k): int(v) for k, v in d.sample.items()}, float(d.energy), int(d.num_occurrences))
        for d in ss.truncate(top_k).data(["sample", "energy", "num_occurrences"], sorted_by="energy")
    ]                                                   # ExactSolver rows are all distinct: no aggregate() needed
    return rows, float(ss.first.energy), wall_ms        # certificate_hint="optimal": this IS the ground state
```

---

## 3. Backend B — `dwave.samplers.SimulatedAnnealingSampler` (item 2) — PASS

### 3.1 Signature (verbatim, long type annotations elided)

```
SimulatedAnnealingSampler().sample(
    bqm: dimod.BinaryQuadraticModel,
    beta_range: list[float] | tuple[float, float] | None = None,
    num_reads: int | None = None,
    num_sweeps: int | None = None,
    num_sweeps_per_beta: int = 1,
    beta_schedule_type: Literal['linear', 'geometric', 'custom'] = 'geometric',
    seed: int | None = None,
    interrupt_function=None,
    beta_schedule: Sequence[float] | np.ndarray | None = None,
    initial_states=None,                                  # dimod samples-like
    initial_states_generator: Literal['none', 'tile', 'random'] = 'random',
    randomize_order: bool = False,
    proposal_acceptance_criteria: str = 'Metropolis',
    **kwargs) -> dimod.SampleSet
```
`sampler.parameters` keys: `beta_range, num_reads, num_sweeps, num_sweeps_per_beta, beta_schedule_type,
beta_schedule, seed, interrupt_function, initial_states, initial_states_generator, randomize_order,
proposal_acceptance_criteria`. `sample_qubo` / `sample_ising` also exist (not used).

### 3.2 Verified behaviour

* **Determinism:** `sample(bqm, num_reads=200, seed=42)` twice → `np.array_equal(ss1.record, ss2.record)`
  is `True` (samples, energies and occurrences byte-identical). `seed=43` → different samples. Docstring:
  "Specifying a particular seed with a constant set of parameters produces identical results."
  `numpy.int64` seeds are accepted and equivalent.
* **Golden optimum:** 200 reads on the 6-ring: `first.energy == -6.0`; both ground states present
  (18 and 23 occurrences at seed 42); 13 ms wall.
* **`num_reads` default is 1** ("If `num_reads` is not explicitly given, it is selected to match the number
  of initial states given. If initial states are not provided, only one read is performed.") — **always pass it.**
* **`num_sweeps` default is 1000** (docstring). Cost scales linearly: 6 vars × 200 reads → 1 ms at 100 sweeps,
  10 ms at 1000. n=50 (~30 % density) × 2000 reads × 1000 sweeps → **0.84 s**.
* **Time budget:** `interrupt_function` is "called with no parameters between each sample … If the function
  returns True, simulated annealing terminates and returns with all of the samples and energies found so far."
  Verified: requested 50 reads, callback returned True on the 3rd call → 3 rows returned. If it fires, the row
  count depends on wall time, so `deterministic_with_seed` only holds while it does not fire.
* **`ss.info`** = `{'beta_range': [lo, hi], 'beta_schedule_type': 'geometric', 'timing': {'preprocessing_ns',
  'sampling_ns', 'postprocessing_ns'}}` — use for `params_used` / wall accounting.
* **It accepts SPIN BQMs** and returns a SPIN sampleset — the adapter must enforce `bqm.vartype is dimod.BINARY`.
* Raw `record` is read order, `aggregate()` is unsorted, `lowest()` keeps duplicates — see § 2.2.

### 3.3 Copy this — annealer backend

```python
import time, dimod
from dwave.samplers import SimulatedAnnealingSampler

def solve_annealer(bqm: dimod.BinaryQuadraticModel, *, seed: int, num_reads: int,
                   time_limit_s: float | None = None, top_k: int = 20):
    """Returns (rows, best_energy, wall_ms, info). rows: <= top_k distinct samples ascending by energy."""
    assert bqm.vartype is dimod.BINARY
    t0 = time.perf_counter()
    interrupt = (lambda: time.perf_counter() - t0 > time_limit_s) if time_limit_s else None
    ss = SimulatedAnnealingSampler().sample(
        bqm, num_reads=num_reads, seed=seed, interrupt_function=interrupt)   # num_sweeps defaults to 1000
    wall_ms = int((time.perf_counter() - t0) * 1000)
    rows = []
    for d in ss.aggregate().data(["sample", "energy", "num_occurrences"], sorted_by="energy"):
        rows.append(({str(k): int(v) for k, v in d.sample.items()}, float(d.energy), int(d.num_occurrences)))
        if len(rows) == top_k:
            break
    return rows, float(ss.first.energy), wall_ms, ss.info
```

---

## 4. Backend C — the QAOA chain (item 3) — PASS

### 4.1 The exact working incantation (verbatim from `tests/test_interop_spike.py::run_qaoa`)

```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager   # also: from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2
from qiskit_algorithms.minimum_eigensolvers import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_algorithms.utils import algorithm_globals
from qiskit_optimization.algorithms import MinimumEigenOptimizer

algorithm_globals.random_seed = seed                                   # (1) seeds the random initial point
pass_manager = generate_preset_pass_manager(backend=AerSimulator(), optimization_level=1)
sampler = SamplerV2(default_shots=shots, seed=seed)                    # (2) seed -> seed_simulator on every run
qaoa = QAOA(sampler, COBYLA(maxiter=maxiter), reps=reps, transpiler=pass_manager)   # (3) explicit transpile
result = MinimumEigenOptimizer(qaoa).solve(qp)                         # qp: see 4.2
```

Signatures on the pinned stack (verbatim):

```
QAOA(self, sampler: BaseSamplerV2, optimizer: Optimizer | Minimizer, *, reps: int = 1,
     initial_state: QuantumCircuit | None = None, mixer: QuantumCircuit | BaseOperator = None,
     initial_point: np.ndarray | None = None, aggregation: float | Callable[[list[float]], float] | None = None,
     callback: Callable[[int, np.ndarray, float, dict[str, Any]], None] | None = None,
     transpiler: Transpiler | None = None, transpiler_options: dict[str, Any] | None = None) -> None

SamplerV2(self, *, default_shots: int = 1024, seed: int | None = None, options: dict | None = None)
SamplerV2.run(self, pubs: Iterable[SamplerPubLike], *, shots: int | None = None) -> PrimitiveJob[...]

MinimumEigenOptimizer(self, min_eigen_solver: MinimumEigensolver, penalty: float | None = None,
                      converters: QuadraticProgramConverter | list[QuadraticProgramConverter] | None = None)

COBYLA(self, maxiter: int = 1000, disp: bool = False, rhobeg: float = 1.0, tol: float | None = None,
       options: dict | None = None, **kwargs)
```

How the pieces connect (read from the installed source, not memory):

* `qiskit_algorithms.custom_types.Transpiler` is a `Protocol` with one method
  `run(self, circuits: list[QuantumCircuit] | QuantumCircuit, **options)`. A `PassManager` from
  `generate_preset_pass_manager` satisfies it. `qaoa.py:147-154` (`_check_operator_ansatz`) builds
  `QAOAAnsatz(operator, self.reps, initial_state=..., mixer_operator=...)` and then, if a transpiler was given,
  `ansatz = self._transpiler.run(ansatz, **self._transpiler_options)`. So the transpile happens **once per
  `solve`**, on the parameterised ansatz, before any sampling.
* `sampling_vqe.py:256` runs `self.sampler.run([(self.ansatz, optimizer_result.x)]).result()` — **V2 pubs**
  (`(circuit, parameter_values)` tuples). Lines 257-261 turn the final counts into
  `{bitstring: counts / num_shots}`; that dict is `result.min_eigen_solver_result.eigenstate`.
* `qiskit_aer/primitives/sampler_v2.py:166-176`: `seed_simulator=self._seed` is passed to `AerSimulator.run`
  for **every** pub batch (and any `seed_simulator` in `options["run_options"]` is dropped when `seed` is set).
  `options` = `{"backend_options": {...AerSimulator kwargs}, "run_options": {...run kwargs}}`.

### 4.2 BQM → `QuadraticProgram` by direct construction (no `QuadraticProgramToQubo` penalty math)

```python
import dimod
from qiskit_optimization import QuadraticProgram

def bqm_to_quadratic_program(bqm: dimod.BinaryQuadraticModel) -> QuadraticProgram:
    assert bqm.vartype is dimod.BINARY
    qp = QuadraticProgram("bqm")
    for v in bqm.variables:
        qp.binary_var(name=str(v))                 # signature: binary_var(self, name: str | None = None) -> Variable
    qp.minimize(                                   # signature: minimize(self, constant: float = 0.0, linear=None, quadratic=None)
        constant=float(bqm.offset),                #   linear:    dict[str | int, float]
        linear={str(v): float(b) for v, b in bqm.linear.items()},
        quadratic={(str(u), str(v)): float(b) for (u, v), b in bqm.quadratic.items()},   # dict[tuple[str, str], float]
    )
    return qp
```

Verified:

* `qp.objective.evaluate(x) == bqm.energy(...)` for **all 64** assignments of the ring; variable order
  `[v.name for v in qp.variables] == [str(v) for v in bqm.variables]`.
* `MinimumEigenOptimizer(...).get_compatibility_msg(qp) == ""` and `QuadraticProgramToQubo().convert(qp)`
  returns an objective identical to `qp`'s (linear, quadratic, constant, 6 vars) — the converter that
  `MinimumEigenOptimizer.solve` applies internally is a **no-op** on a QP built this way. No penalties are ever
  synthesised by qiskit; the compiler's own penalties are the only ones in the model.
* `qp.to_ising()` → `(SparsePauliOp, offset)`; for the ring `num_qubits == 6`, `offset == -3.0`.
* Variable names: any unique string is legal (`'x[0]'`, `'x_0'`, `'0'`, `'q-1'`, `'x.y'`, `'x 1'` all OK).
  A duplicate raises `QiskitOptimizationError: 'Variable name already exists: d'`. BQM labels may be ints —
  always `str()` them, and map back by position (`names[i]`).
* Quadratic keys given reversed (`('v','u')`) are normalised to `('u','v')`; a diagonal key `('u','u')` is
  accepted as an `x²` term (dimod never emits one for BINARY models, it folds it into `linear`).

### 4.3 Seeding — what controls what (measured, n=6, reps=2, COBYLA(maxiter=200), 1024 shots)

| Configuration | Two runs identical? |
|---|---|
| `algorithm_globals.random_seed = s` **and** `SamplerV2(seed=s)` | **Yes** — `fval`, `x`, `optimal_point`, every `(x, fval, probability)` in `samples` identical |
| `SamplerV2(seed=s)` only (globals unseeded) | No (initial point differs) |
| `algorithm_globals.random_seed = s` only (sampler unseeded) | No (shot noise differs) |
| Different seed (7 vs 42) with both set | Different `optimal_point` (seed is live) |

* `algorithm_globals.random_seed` feeds `validate_initial_point` → `algorithm_globals.random.uniform(bounds)`
  (bounds from the ansatz, else ±2π). It is **process-global state**: set it inside the adapter on every call.
  `initial_point=` would replace it — not tested.
* `SamplerV2(seed=…)` is the shot-noise seed (`seed_simulator`). `default_shots` is what SamplingVQE uses
  (it never passes `shots=`): verified every `eigenstate` probability is a multiple of `1/1024`.
* Not needed: `seed_transpiler`, `AerSimulator(seed_simulator=…)` on the *pass-manager's* backend (that
  backend only supplies the target; SamplerV2 builds its own `AerSimulator`). `optimization_level=0` and
  `1` produced identical circuits (`rzz×12, rx×12, h×6, measure×6, barrier×1`, depth 11) and identical results.
* COBYLA (scipy 1.15.3) is deterministic given identical objective values; `cost_function_evals` was 42 for
  `maxiter=200` (it converged early).

### 4.4 The two failures (audit finding S-1), reproduced verbatim

**F1 — `qiskit_aer.primitives.Sampler` (V1) with qiskit-algorithms 0.4.0** (fails with or without the
transpile step; locked by `test_item3_lock_v1_sampler_fails_with_pubs_typeerror`):

```
  File ".../qiskit_algorithms/minimum_eigensolvers/diagonal_estimator.py", line 122, in _run_pub
    job = self.sampler.run(sampler_pubs)
  File ".../qiskit/primitives/base/base_sampler.py", line 132, in run
    circuits, parameter_values = validation._validate_sampler_args(circuits, parameter_values)
  File ".../qiskit/primitives/base/validation.py", line 87, in _validate_sampler_args
    circuits = _validate_circuits(circuits, requires_measure=True)
  File ".../qiskit/primitives/base/validation.py", line 108, in _validate_circuits
    raise TypeError("Invalid circuits, expected Sequence[QuantumCircuit].")
TypeError: Invalid circuits, expected Sequence[QuantumCircuit].
```
Why: qiskit-algorithms 0.4's `_DiagonalEstimator` hands the sampler a list of V2 pubs
(`(circuit, parameter_values)` tuples); the V1 `BaseSampler.run(circuits, parameter_values)` validates
`circuits` as a sequence of `QuantumCircuit` and rejects the tuples. `QAOA.__init__` is annotated
`sampler: BaseSamplerV2` — V1 is simply unsupported.

**F2 — `SamplerV2` without `transpiler=`** (locked by `test_item3_lock_no_transpile_fails_with_unknown_instruction_qaoa`):

```
  File ".../qiskit_aer/backends/aerbackend.py", line 456, in _execute_circuits_job
    aer_circuits, idx_maps = assemble_circuits(circuits)
  File ".../qiskit_aer/backends/aer_compiler.py", line 750, in assemble_circuit
    num_of_aer_ops += _assemble_op(
  File ".../qiskit_aer/backends/aer_compiler.py", line 1048, in _assemble_op
    raise AerError(f"unknown instruction: {name}")
qiskit_aer.aererror.AerError: 'unknown instruction: QAOA'
```
Why: `QAOAAnsatz` is a blueprint circuit whose body is a single composite instruction named `QAOA`;
Aer's `SamplerV2` does **no** transpilation of its own (qiskit-aer 0.17.2), so the opaque instruction reaches
the assembler. `generate_preset_pass_manager(backend=AerSimulator(), …)` decomposes it into Aer basis gates
(`rzz`, `rx`, `h`). Import the exception as `from qiskit_aer.aererror import AerError`.

**Alternative that also works** (identical results to the pass manager): any object with a `run` method, e.g.

```python
from qiskit import transpile
class TranspileForAer:
    def __init__(self, backend): self.backend = backend
    def run(self, circuits, **options): return transpile(circuits, backend=self.backend, **options)
QAOA(sampler, COBYLA(maxiter=200), reps=2, transpiler=TranspileForAer(AerSimulator()))
```

### 4.5 Reading the result (`MinimumEigenOptimizationResult`)

| Attribute | Verified content |
|---|---|
| `result.status` | `OptimizationResultStatus.SUCCESS` (enum; compare with `is`) |
| `result.fval` | `np.float64`, the objective of `result.x` in the **original** QP (== BQM energy incl. offset). `-6.0` on the ring. |
| `result.x` | `np.ndarray` of **`float64` 0./1.** in `qp.variables` order — cast with `int()`. |
| `result.variable_names` / `result.variables_dict` | `['x0', …]` / `{'x0': 0.0, …}` (floats). |
| `result.samples` | `list[SolutionSample(x: ndarray float64, fval: np.float64, probability: float, status)]`, **distinct** states, sorted by `(status, fval)` ascending → `samples[0]` is the best. 36 entries on the ring run. |
| `result.raw_samples` | Same shape, pre-`interpret` (identical here because the converter is a no-op). |
| `result.min_eigen_solver_result` | `SamplingVQEResult`: `.eigenvalue` (Ising expectation, **no offset**, e.g. -2.02), `.eigenstate` (**`dict` `{bitstring: counts/shots}`**, sums to 1, 41 keys), `.best_measurement` (`{'state': int, 'bitstring': str, 'value': complex Ising energy without offset, 'probability': float}`; `value.real + to_ising()[1] == fval` of that state), `.optimal_point` (len `2*reps`), `.cost_function_evals`, `.optimizer_time`. |
| `qaoa.ansatz` (after `solve`) | the transpiled, measured circuit: `num_parameters == 2*reps`, ops `{'rzz','rx','h','measure','barrier'}` |

**Bit order:** qiskit bitstrings are little-endian — the **rightmost** character is variable 0.
`result.samples[i].x` is already in variable order (qiskit-optimization reverses internally);
`eigenstate` / `best_measurement['bitstring']` keys are **not** — reverse them: `x = [int(b) for b in bits[::-1]]`.

**QUIRK — `SolutionSample.probability` is the SQUARE of the sampling frequency.**
`qiskit_optimization/algorithms/optimization_algorithm.py:576-579` (`_eigenvector_to_solutions`) does
`probabilities = {bitstr: val**2 for ...}` when the eigenstate is a `dict` (it assumes amplitudes), but
qiskit-algorithms 0.4.0's SamplingVQE puts *probabilities* (`counts/shots`) in that dict. Verified on the ring:
`sum(s.probability) == 0.16`, `s.probability == eigenstate[bits]**2` for every sample, and states with frequency
`< 1e-3` (a single shot at 1024 shots, `(1/1024)**2 ≈ 9.5e-7 < _MIN_PROBABILITY = 1e-6`) are **dropped**
(41 eigenstate keys → 36 samples). Consequences for the adapter:

* `occurrences` must come from `eigenstate`: `round(p * shots)`; they sum to `shots` exactly.
  (Equivalent: `round(sqrt(sample.probability) * shots)`.)
* Never report `SolutionSample.probability` as a probability.
* If every sampled state is wanted (not just those surviving the threshold), iterate `eigenstate` and score with
  `bqm.energy` — `result.samples` is a strict subset.

### 4.6 Wall time (reps=2, COBYLA(maxiter=200), 1024 shots, ring instances, this machine)

| n | wall | found optimum | `cost_function_evals` |
|---|---|---|---|
| 6 | **0.54 s** | yes (-6) | 42 |
| 12 | 1.10 s | yes (-12) | 46 |
| 20 | 3.83 s | yes (-20) | 49 |
| 24 (SPEC cap) | **30.97 s** | yes (-24) | 41 |

Statevector cost is 2^n per evaluation, so n=24 is ~8× n=20. Budget accordingly (`time_limit_s` default 60 s
is enough for n ≤ 24 on this hardware only if nothing else is running). The ring is an *easy* instance —
SPEC audit S-2 (QAOA missed a 20-var optimum the annealer found) still stands; this table certifies plumbing,
not optimisation power. The failure-lock tests use `reps=1, maxiter=5` and cost < 0.3 s.

### 4.7 Copy this — qaoa backend

```python
import time, dimod
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2
from qiskit_algorithms.minimum_eigensolvers import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_algorithms.utils import algorithm_globals
from qiskit_optimization.algorithms import MinimumEigenOptimizer
# bqm_to_quadratic_program: see 4.2

def solve_qaoa(bqm: dimod.BinaryQuadraticModel, *, seed: int, shots: int = 1024, reps: int = 2,
               maxiter: int = 200, top_k: int = 20):
    """Returns (rows, best_energy, wall_ms, meta). rows: <= top_k distinct samples ascending by energy."""
    qp = bqm_to_quadratic_program(bqm)
    names = [v.name for v in qp.variables]                       # == [str(v) for v in bqm.variables]
    algorithm_globals.random_seed = seed                          # process-global: set on EVERY call
    sampler = SamplerV2(default_shots=shots, seed=seed)
    pass_manager = generate_preset_pass_manager(backend=AerSimulator(), optimization_level=1)
    qaoa = QAOA(sampler, COBYLA(maxiter=maxiter), reps=reps, transpiler=pass_manager)
    t0 = time.perf_counter()
    res = MinimumEigenOptimizer(qaoa).solve(qp)
    wall_ms = int((time.perf_counter() - t0) * 1000)
    mes = res.min_eigen_solver_result
    counts = {bits[::-1]: int(round(p * shots)) for bits, p in mes.eigenstate.items()}   # true occurrences
    rows = []
    for s in res.samples:                                         # distinct, ascending fval, SUCCESS first
        key = "".join(str(int(v)) for v in s.x)
        rows.append(({n: int(v) for n, v in zip(names, s.x)}, float(s.fval), counts[key]))
        if len(rows) == top_k:
            break
    meta = {"reps": reps, "shots": shots, "maxiter": maxiter, "seed": seed,
            "cost_function_evals": int(mes.cost_function_evals),
            "optimal_point": [float(p) for p in mes.optimal_point]}
    return rows, float(res.fval), wall_ms, meta                  # certificate_hint stays "heuristic"
```

---

## 5. Not tested (do not assume)

* Constrained `QuadraticProgram`s / `QuadraticProgramToQubo` penalties (deliberately avoided — the compiler owns
  penalties); `MinimumEigenOptimizer(converters=…, penalty=…)`.
* `QAOA(initial_point=…, mixer=…, initial_state=…, aggregation=…, callback=…)`, `transpiler_options=…`.
* `SamplerV2(options={"backend_options": …})` (e.g. `method="matrix_product_state"`, GPU, noise models);
  `SamplerV2.from_backend`; `EstimatorV2`.
* SPIN BQMs through any backend (the annealer accepts them and returns SPIN — guard on `vartype`).
* `ExactSolver` beyond n=18; annealer `beta_range`/`num_sweeps` tuning for constrained instances (audit S-4:
  2000 reads found a 20-var constrained optimum that 300 missed — not re-measured here).
* Anything on Python ≠ 3.10.8 or on other versions of the eight pinned packages.

---

## 6. GPU solver spike (2026-09-07) — torch/CUDA, qiskit-aer-gpu, dimod Ising, TabuSampler, QAOAAnsatz

Established by running the pinned libraries on the reference machine (Phase 0 of the GPU solver
work; SPEC § 7.2 backends `tabu`, `sb`, `qaoa` on GPU). `app/solvers/_gpu.py`, `sb.py`, `tabu.py`
and `_qaoa_kernel.py` are written against this section. Spike scripts: session scratch
(`spike0.py`, `spike1_tabu.py`, `spike2_qaoa.py`); the load-bearing facts are locked by
`tests/test_solvers.py` and `tests/test_gpu_lease.py`.

### 6.1 The machine and the torch build (item: GPU detection + torch install)

| Fact | Value | How read |
|---|---|---|
| GPU | **NVIDIA GeForce RTX 3050 Laptop GPU**, 4 GB (4 294 443 008 B total; ~3.4 GB free at idle), compute capability 8.6, 16 SMs, WDDM | `torch.cuda.get_device_properties(0)`, `nvidia-smi` |
| Driver | **592.82** (reports CUDA 13.1) | `nvidia-smi` |
| torch | **2.5.1+cu121**, `torch.version.cuda == "12.1"`, cuDNN 90100 — already installed on the 3.10.8 interpreter; `torch.cuda.is_available() == True` | `torch.__version__`, `torch.cuda.is_available()` |
| Install command (exact build) | `pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121` | `pip show torch`; pinned in requirements.txt |
| pytorch.org selector (checked 2026-09-07) | stable **2.14.0**; Windows+pip: `pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126` (also `cu130`, `cu132`); `pip index versions torch` on those indexes lists 2.14.0 for this interpreter | https://docs.pytorch.org/assets/quick-start-module.js |
| fp32 throughput | 10 × (4096×4096 @ 4096×4096) in 0.64 s ≈ 2.2 TFLOP/s | spike0 |
| complex64 / complex128 on CUDA | both allocate and compute | spike0 |

Signatures used (verbatim, torch 2.5.1): `torch.cuda.mem_get_info(device=None) -> Tuple[int, int]`
(free, total), `torch.manual_seed(seed) -> Generator`, `torch.cuda.manual_seed_all(seed: int) -> None`,
`torch.cuda.synchronize(device=None) -> None`, `torch.cuda.empty_cache() -> None`,
`torch.Generator(device="cuda").manual_seed(s)`; `torch.rand(n, generator=g, device=dev)` is
reproducible for the same seed (verified). `torch.searchsorted`, `torch.unique(return_counts=True)`,
in-place ops on `Tensor.select(dim, i)` views of complex tensors, and a complex `alpha` in
`Tensor.add_(other, alpha=-1j*s)` all work on CUDA (used by the QAOA kernel).

**Reproducibility:** same seed ⇒ identical samples and `optimal_point` on the same GPU model (verified
twice per backend). Not guaranteed across GPU models (different reduction orders) — documented in
QUANTUM_HONESTY.md and OPERATIONS.md. One qualification, the same one the annealer already carries:
when the **time budget binds**, the run's size is derived from a wall-clock pilot, so a heavily loaded
machine can size it differently. QAOA's evaluation cap is quantised (`EVAL_CAP_QUANTUM = 25`) so
ordinary jitter does not move it — below one whole quantum the step becomes COBYLA's own first
simplex (`2p+1`) instead, so that a budget affording, say, 20 of the seconds-long evaluations an
`n = 30` statevector costs plans those 20 rather than rounding down to zero and refusing a solve
that fits (2026-09-08, RTX PRO 6000: 2.4 s per evaluation at `n = 30`, 60 s budget) — and every
backend records what it actually used
(`maxiter_effective`, `num_steps`/`num_replicas`, `num_reads`/`num_restarts`) — so a capped run
reproduces exactly **from its own record**, which is the claim `deterministic_with_seed` makes.

### 6.2 qiskit-aer-gpu is Linux-only (item: confirm unavailability on Windows)

`python -m pip download qiskit-aer-gpu --no-deps --only-binary=:all:` and
`python -m pip index versions qiskit-aer-gpu` on this machine → **"No matching distribution found"**.
PyPI metadata (queried 2026-09-07): latest **0.15.1** (2024-09-13); every wheel of every release is
`manylinux_2_17_x86_64.manylinux2014_x86_64` (cp38–cp312); **no `win_amd64` wheel has ever been
published**. Therefore QAOA on the GPU is a purpose-built torch statevector kernel
(`app/solvers/_qaoa_kernel.py`) with Aer as the oracle — never `SamplerV2(options={"backend_options":
{"device": "GPU"}})`, which cannot load here.

### 6.3 dimod Ising conversion (item: signature)

```
BinaryQuadraticModel.to_ising(self) -> (linear: dict, quadratic: dict, offset: float)
BinaryQuadraticModel.change_vartype(self, vartype: Vartype, inplace: bool = True) -> BinaryQuadraticModel
```
Verified on a 3-variable BINARY model: `E_binary(x) == Σ h_i s_i + Σ J_ij s_i s_j + offset` with
`s = 2x − 1` on all 8 states (1e-12); `h` keys come back in `bqm.variables` order; **quadratic keys may
come back reversed** (`('b','a')` for a model built with `('a','b')`) — symmetrise by position, never
by key order. `to_ising()` leaves the BQM BINARY. The ancilla-spin augmentation used by `sb.py`
(`W_0i = −h_i`, `W_ij = −J_ij`, `E = −½ sᵀWs + offset`, global flip when `s_0 = −1`) is asserted
equal to `bqm.energy` on 200 random instances (n ≤ 12, 1 000 configurations) to 1e-9 in
`tests/test_solvers.py::test_sb_ising_form_matches_bqm_energy_on_200_random_instances`.

### 6.4 `dwave.samplers.TabuSampler` (item: signature) — dwave-samplers 1.8.0

```
TabuSampler().sample(bqm, initial_states=None, initial_states_generator='random',
                     num_reads: int | None = None, seed: int | None = None, tenure: int | None = None,
                     timeout: int = 20, num_restarts: int = 1000000, energy_threshold=None,
                     coefficient_z_first=None, coefficient_z_restart=None, lower_bound_z=None,
                     **kwargs) -> dimod.SampleSet
```
`parameters`: `coefficient_z_first, coefficient_z_restart, energy_threshold, initial_states,
initial_states_generator, lower_bound_z, num_reads, num_restarts, seed, tenure, timeout`;
`properties == {}`; `info == {}`; record dtype adds **`num_restarts`** (per read, restarts completed).

* **`timeout` is per read, in milliseconds, and it is the default bound** (20 ms): 4 reads at
  `timeout=100` took 0.41 s. Bounded that way, **seeded runs are NOT reproducible** (two default runs
  on a 3-variable model differed; the docstring says so: "results from the same seed may not be
  identical between runs due to finite clock resolution").
* **Bounded by `num_restarts` with a huge `timeout`, seeded runs are byte-identical**
  (`np.array_equal(ss.record, ss2.record)` at n = 6, 50, 200, 1000, 2000 for restarts 1/10/100).
  `tabu.py` therefore plans in restarts and uses `timeout` only as a deadline backstop; a read whose
  `record.num_restarts` is below the plan means the backstop fired → SOLVER_TIMEOUT.
* Cost model (this machine, random 10–50 % density): per read ≈ base(n) + restarts × per_restart(n):
  n=200 → 15 ms + 3 ms/restart; n=1000 → 0.17 s + 26 ms/restart; n=2000 → 0.45 s + 0.11 s/restart.
* `interrupt_function` is accepted through `**kwargs` and **ignored** (100 reads returned with a
  callback that always returns True) — do not rely on it: a read cannot be stopped part way, so the
  per-read `timeout` is the only lever, and the adapter caps it by the fair share of the remaining
  budget (`num_reads × backstop ≤ remaining`). SPIN models are accepted and returned as SPIN (guard
  on vartype). An **empty BQM does not raise**: `sample()` returns an empty `SampleSet` (0 rows), and
  `.first` on it is what raises `ValueError: SampleSet is empty` — the adapter never gets there,
  because it short-circuits `n == 0` to `trivial_result` before calling the sampler.
* `record.num_restarts` is the per-read count of restarts actually completed, and it drops below the
  requested `num_restarts` when the per-read `timeout` fires (verified: `num_reads=3,
  num_restarts=500, timeout=5 ms` → 3 rows, restarts `[0, 0, 0]`). `len(sampleset)` is always
  `num_reads` — dwave pre-allocates the rows — so a truncated run is detectable ONLY through
  `record.num_restarts`, which is what the adapter checks.
* Quality snapshot (not a benchmark): n=200 tabu 8×50 restarts and SA 100 reads found the same best;
  n=2000 SA (100 reads, 2.4 s) beat tabu (8 reads × 50 restarts, 47 s). The benchmark harness reports
  whatever it finds.

### 6.5 QAOAAnsatz parameter order and the Aer statevector reference (item: kernel oracle)

```
from qiskit.circuit.library import QAOAAnsatz          # QAOAAnsatz(cost_operator, reps=p)
from qiskit_aer import AerSimulator                    # AerSimulator(method="statevector")
circuit = transpile(ansatz.assign_parameters({...}), sim, optimization_level=1); circuit.save_statevector()
sv = np.asarray(sim.run(circuit).result().get_statevector())
```
* **`ansatz.parameters` is ordered `β[0..p−1]` then `γ[0..p−1]`** (the Unicode names sort that way);
  `parameter_bounds == [(0, 2π)]*p + [(None, None)]*p`. `optimal_point` / `initial_point` on the Aer
  path are therefore **betas first, then gammas** (the earlier "(gamma_0, gamma_1, beta_0, beta_1)"
  reading in the old test comment was wrong). `initial_point` is
  `np.random.default_rng(seed).uniform(lower, upper)` with `None → ±2π`
  (`qiskit_algorithms.utils.validate_initial_point`), which `_qaoa_kernel.initial_point` reproduces.
* With that order the torch kernel — little-endian E(z) (bit i of the flat index = variable/qubit i),
  cost layer `exp(−iγE)`, mixer `RX(2β)` per qubit — matches Aer's statevector probabilities to
  **1e-16** and `<E>` to **1e-6** (ring6, rand5, rand8; the states differ only by the global phase
  `exp(−iγ·offset)`). `qiskit.quantum_info.Statevector(bound).data` agrees with Aer to 5e-16.
  Precision floor of the **complex64** kernel: the float32 energy vector — on a raw penalized model
  with an energy range of 100, `<E>` agrees to 1.4e-5; on power-of-two normalized coefficients (what
  the compiler emits) to 2e-7. complex128 agrees to 1e-6 or better everywhere.
* Kernel cost on this GPU (reps=2, one `<E>` evaluation, complex64): n=20 → 15 ms, n=24 → 0.27 s,
  n=26 → 1.2 s; the energy vector build: 0.02 / 0.20 / 0.84 s. Memory: 2ⁿ × (8 + 4 + 8) B is the
  guard's estimate (statevector + E + one workspace copy); on this 4 GB card the guard admits
  **n ≤ 27 in complex64 and n ≤ 26 in complex128** (`settings.qaoa_max_vars_gpu = 30` is the cap,
  the guard is the binding limit here).
* Console note: the parameter names are non-ASCII; printing them on a cp1252 console raises
  `UnicodeEncodeError` — log them JSON-escaped (log_event does) or set `PYTHONIOENCODING=utf-8`.
* **scipy 1.15.3 COBYLA** (`scipy.optimize.minimize(..., method="COBYLA", options={"maxiter": m,
  "rhobeg": 1.0})`, what qiskit-algorithms' `COBYLA(maxiter=200)` wraps): `maxiter` is a cap on
  **function evaluations** (`maxiter=7` → exactly 7 calls, `status 2`, "Maximum number of function
  evaluations has been exceeded"); an unconstrained 4-parameter quadratic converged in 39 calls; the
  run is deterministic for the same start point. A `callback` raising `StopIteration` is **not** an
  early-exit mechanism for this COBYLA (the exception escapes `minimize`, with f2py's
  "capi_return is NULL / Call-back … failed" on stderr) — the GPU path therefore sizes `maxiter` to
  the budget after a timed pilot evaluation and keeps a deadline check in the objective only as a
  backstop.

### 6.6 Not tested in this spike

`torch.compile`; multi-GPU (`device_count() > 1`); torch versions other than 2.5.1+cu121 (the
selector's 2.14.0 was not installed); Aer's own GPU device options; TabuSampler `tenure`,
`energy_threshold` and the `coefficient_z_*` knobs (left at their defaults).
