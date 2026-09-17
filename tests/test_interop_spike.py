"""Phase 0 interop spike -- SPEC section 12-0 (MANDATORY), section 7.2, section 11 (test_solvers row).

Every assertion in this file was established by RUNNING the pinned third-party stack on the
project interpreter, never from memory of the library APIs.  ``app.solvers`` is deliberately
NOT imported (the adapters do not exist when this spike runs).  solvers-builder codes against
``docs/INTEROP_NOTES.md``, which records the same facts as prose plus copy-paste snippets.

One test per mandated item (all seeded, all offline, whole file well under 30 s):

  item 1  dimod.ExactSolver ground state + how to read a SampleSet
          (first / lowest / aggregate / record / data / truncate)
  item 2  dwave.samplers.SimulatedAnnealingSampler(seed=...) is byte-identical for a fixed seed
          and finds the golden optimum
  item 3  the QAOA chain: BQM -> QuadraticProgram (direct construction) ->
          MinimumEigenOptimizer(QAOA(qiskit_aer.primitives.SamplerV2, COBYLA(maxiter=200), reps=2,
          transpiler=<preset pass manager for AerSimulator>)), fully seeded, deterministic
          + two regression locks that pin the audit-S-1 failure modes (V1 Sampler -> TypeError,
            no transpile -> AerError "unknown instruction: QAOA")
  item 4  exact installed versions of the eight pinned libraries

Golden instance shared by all backend tests (the SPEC section 11 "6-node max-cut chain"):
max-cut on the 6-cycle, written as a BINARY BQM to *minimise*; optimum energy -6 at the two
alternating cuts 010101 / 101010.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import sys
import time

import dimod
import numpy as np
import pytest
from dwave.samplers import SimulatedAnnealingSampler
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.aererror import AerError
from qiskit_aer.primitives import SamplerV2
from qiskit_algorithms.minimum_eigensolvers import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_algorithms.utils import algorithm_globals
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer, OptimizationResultStatus

# --------------------------------------------------------------------------------------------
# Pinned versions (item 4).  Exact strings as reported by importlib.metadata on 2026-09-02.
# --------------------------------------------------------------------------------------------
PINNED_VERSIONS = {
    "dimod": "0.12.22",
    "dwave-samplers": "1.8.0",
    "qiskit": "1.4.6",
    "qiskit-aer": "0.17.2",
    "qiskit-optimization": "0.7.0",
    "qiskit-algorithms": "0.4.0",
    "numpy": "2.2.6",
    "scipy": "1.15.3",
}

# --------------------------------------------------------------------------------------------
# Golden instance
# --------------------------------------------------------------------------------------------
RING_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]
RING_OPT_ENERGY = -6.0
RING_OPT_CUTS = (
    {f"x{i}": i % 2 for i in range(6)},        # 010101
    {f"x{i}": (i + 1) % 2 for i in range(6)},  # 101010
)


def ring_maxcut_bqm() -> dimod.BinaryQuadraticModel:
    """max sum_(i,j) (x_i + x_j - 2 x_i x_j)  ==  min sum_(i,j) (-x_i - x_j + 2 x_i x_j)."""
    linear = {f"x{i}": 0.0 for i in range(6)}
    quadratic: dict[tuple[str, str], float] = {}
    for i, j in RING_EDGES:
        linear[f"x{i}"] -= 1.0
        linear[f"x{j}"] -= 1.0
        quadratic[(f"x{i}", f"x{j}")] = 2.0
    return dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.BINARY)


def as_bits(sample) -> dict[str, int]:
    """SampleSet values are numpy.int8 -- cast for equality checks and JSON."""
    return {str(k): int(v) for k, v in sample.items()}


def top_k_distinct(sampleset: dimod.SampleSet, k: int) -> list[tuple[dict[str, int], float, int]]:
    """The SolveResult.samples shape: <= k distinct samples, ascending energy, JSON-safe."""
    rows = []
    for datum in sampleset.aggregate().data(
        fields=["sample", "energy", "num_occurrences"], sorted_by="energy"
    ):
        rows.append((as_bits(datum.sample), float(datum.energy), int(datum.num_occurrences)))
        if len(rows) == k:
            break
    return rows


def bqm_to_quadratic_program(bqm: dimod.BinaryQuadraticModel) -> QuadraticProgram:
    """Direct construction -- no constraints, so the QuadraticProgramToQubo converter that
    MinimumEigenOptimizer applies internally is a verified no-op (no penalty math happens)."""
    assert bqm.vartype is dimod.BINARY
    qp = QuadraticProgram("bqm")
    for v in bqm.variables:
        qp.binary_var(name=str(v))
    qp.minimize(
        constant=float(bqm.offset),
        linear={str(v): float(b) for v, b in bqm.linear.items()},
        quadratic={(str(u), str(v)): float(b) for (u, v), b in bqm.quadratic.items()},
    )
    return qp


def run_qaoa(qp: QuadraticProgram, *, seed: int, shots: int = 1024, reps: int = 2, maxiter: int = 200):
    """THE working incantation on the pinned stack (see docs/INTEROP_NOTES.md, backend C)."""
    algorithm_globals.random_seed = seed                       # seeds the random initial point
    pass_manager = generate_preset_pass_manager(               # any object with .run(circuits)
        backend=AerSimulator(), optimization_level=1
    )
    sampler = SamplerV2(default_shots=shots, seed=seed)        # seed -> seed_simulator per run
    qaoa = QAOA(sampler, COBYLA(maxiter=maxiter), reps=reps, transpiler=pass_manager)
    result = MinimumEigenOptimizer(qaoa).solve(qp)
    return result, qaoa


def qaoa_fingerprint(result) -> tuple:
    mes = result.min_eigen_solver_result
    return (
        float(result.fval),
        tuple(int(v) for v in result.x),
        tuple(float(p) for p in mes.optimal_point),
        tuple((tuple(int(v) for v in s.x), float(s.fval), float(s.probability)) for s in result.samples),
    )


# --------------------------------------------------------------------------------------------
# item 1 -- dimod.ExactSolver + SampleSet reading API
# --------------------------------------------------------------------------------------------
def test_item1_exact_solver_ground_state_and_sampleset_api():
    # (a) 3-variable chain  min -a - b - c + 2ab + 2bc : unique ground state a=1,b=0,c=1 at -2
    bqm = dimod.BinaryQuadraticModel(
        {"a": -1.0, "b": -1.0, "c": -1.0}, {("a", "b"): 2.0, ("b", "c"): 2.0}, 0.0, dimod.BINARY
    )
    ss = dimod.ExactSolver().sample(bqm)
    assert isinstance(ss, dimod.SampleSet) and ss.vartype is dimod.BINARY
    assert len(ss) == 2**3                            # every assignment exactly once
    assert list(ss.variables) == ["a", "b", "c"]      # BQM insertion order
    assert ss.info == {}                              # ExactSolver reports nothing extra

    # .first -> Sample(sample=<dict>, energy=<np.float64>, num_occurrences=<np.int64>)
    first = ss.first
    assert isinstance(first.sample, dict)
    assert as_bits(first.sample) == {"a": 1, "b": 0, "c": 1}
    assert float(first.energy) == -2.0 and int(first.num_occurrences) == 1
    assert first.energy == ss.record.energy.min()     # .first is a minimum-energy row

    # .record: numpy structured array; RAW ORDER IS ENUMERATION ORDER, not energy order.
    assert ss.record.dtype.names == ("sample", "energy", "num_occurrences")
    assert ss.record.sample.shape == (8, 3) and ss.record.sample.dtype == np.int8
    assert [float(e) for e in ss.record.energy[:3]] == [0.0, -1.0, 0.0]   # 000, 100, 110 ...

    # Ascending views: .data(sorted_by="energy") (the default) and .truncate(n)
    energies = [float(d.energy) for d in ss.data(["energy"], sorted_by="energy")]
    assert energies == sorted(energies) == [-2.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0]
    top3 = ss.truncate(3)
    assert len(top3) == 3 and [float(e) for e in top3.record.energy] == [-2.0, -1.0, -1.0]
    # .samples(n, sorted_by="energy") -> indexable views, also ascending
    assert as_bits(ss.samples()[0]) == {"a": 1, "b": 0, "c": 1}

    # .lowest() -> only the rows within (rtol, atol) of the minimum energy
    lo = ss.lowest()
    assert len(lo) == 1 and float(lo.first.energy) == -2.0
    # .aggregate() merges identical rows (sums num_occurrences); a no-op here (all distinct)
    assert len(ss.aggregate()) == 8
    assert int(ss.aggregate().record.num_occurrences.sum()) == 8

    # recorded energy == bqm.energy(sample) for every row
    for d in ss.data(["sample", "energy"]):
        assert bqm.energy(d.sample) == pytest.approx(float(d.energy))

    # (b) golden 6-ring: two degenerate ground states at -6; distinct ground states =
    #     lowest().aggregate()  (lowest() alone is NOT deduplicated -- see item 2)
    rs = dimod.ExactSolver().sample(ring_maxcut_bqm())
    assert len(rs) == 64 and float(rs.first.energy) == RING_OPT_ENERGY
    ground = [as_bits(d.sample) for d in rs.lowest().aggregate().data(["sample"])]
    assert len(ground) == 2 and all(g in RING_OPT_CUTS for g in ground)

    # (c) the SolveResult.samples shape is JSON-safe and ascending
    rows = top_k_distinct(rs, 20)
    assert len(rows) == 20 and rows[0][1] == RING_OPT_ENERGY
    assert [r[1] for r in rows] == sorted(r[1] for r in rows)
    json.dumps(rows)


# --------------------------------------------------------------------------------------------
# item 2 -- SimulatedAnnealingSampler: seeded determinism + golden optimum
# --------------------------------------------------------------------------------------------
def test_item2_simulated_annealing_seeded_is_deterministic_and_finds_optimum():
    ring = ring_maxcut_bqm()
    sampler = SimulatedAnnealingSampler()
    assert "seed" in sampler.parameters and "num_reads" in sampler.parameters

    ss1 = sampler.sample(ring, num_reads=200, seed=42)
    ss2 = sampler.sample(ring, num_reads=200, seed=42)
    assert len(ss1) == 200                                  # num_reads is honoured
    assert np.array_equal(ss1.record, ss2.record)           # byte-identical for a fixed seed
    assert ss1.vartype is dimod.BINARY and list(ss1.variables) == [f"x{i}" for i in range(6)]

    # the seed is really used: a different seed gives a different sample array
    ss3 = sampler.sample(ring, num_reads=200, seed=43)
    assert not np.array_equal(ss1.record.sample, ss3.record.sample)

    # golden optimum found; both degenerate ground states present at this seed
    assert float(ss1.first.energy) == RING_OPT_ENERGY
    assert as_bits(ss1.first.sample) in RING_OPT_CUTS
    ground = [as_bits(d.sample) for d in ss1.lowest().aggregate().data(["sample"])]
    assert sorted(ground, key=lambda g: g["x0"]) == list(RING_OPT_CUTS)

    # SampleSet semantics that matter for the adapter:
    #   lowest()  keeps duplicates (one row per read that hit the minimum)
    #   aggregate() dedups and sums num_occurrences (== num_reads), but is NOT energy-sorted
    assert len(ss1.lowest()) > 2
    agg = ss1.aggregate()
    assert int(agg.record.num_occurrences.sum()) == 200
    assert 2 < len(agg) < 200

    # info carries the schedule and ns timings (for wall_ms / params_used)
    assert {"beta_range", "beta_schedule_type", "timing"} <= set(ss1.info)
    assert {"preprocessing_ns", "sampling_ns", "postprocessing_ns"} <= set(ss1.info["timing"])

    # top-20 distinct ascending -> JSON-safe SolveResult.samples rows
    rows = top_k_distinct(ss1, 20)
    assert len(rows) == 20 and rows[0][1] == RING_OPT_ENERGY
    assert [r[1] for r in rows] == sorted(r[1] for r in rows)
    assert len({tuple(sorted(r[0].items())) for r in rows}) == 20
    json.dumps(rows)


# --------------------------------------------------------------------------------------------
# item 3 -- the QAOA chain
# --------------------------------------------------------------------------------------------
def test_item3_qaoa_chain_samplerv2_with_explicit_transpile_is_seeded_and_finds_optimum():
    ring = ring_maxcut_bqm()
    qp = bqm_to_quadratic_program(ring)

    # direct construction preserves the objective exactly (all 64 assignments) ...
    names = [v.name for v in qp.variables]
    assert names == [f"x{i}" for i in range(6)]
    for k in range(64):
        x = [(k >> i) & 1 for i in range(6)]
        assert qp.objective.evaluate(x) == pytest.approx(ring.energy(dict(zip(names, x))))
    # ... and maps to a 6-qubit Ising operator plus a constant offset
    ising_op, ising_offset = qp.to_ising()
    assert ising_op.num_qubits == 6 and ising_offset == pytest.approx(-3.0)

    t0 = time.perf_counter()
    res, qaoa = run_qaoa(qp, seed=42)
    wall_s = time.perf_counter() - t0
    assert wall_s < 15.0                               # measured 0.54 s on the reference machine

    # no QUBO conversion needed (no penalty math): compatibility message is empty
    assert MinimumEigenOptimizer(qaoa).get_compatibility_msg(qp) == ""
    assert res.status is OptimizationResultStatus.SUCCESS
    assert float(res.fval) == RING_OPT_ENERGY
    assert res.x.dtype == np.float64                   # floats 0./1. -- cast with int()
    assert {n: int(v) for n, v in zip(res.variable_names, res.x)} in RING_OPT_CUTS
    assert res.variables_dict == {n: float(v) for n, v in zip(names, res.x)}

    # the transpile step happened: ansatz is basis gates, not an opaque "QAOA" instruction
    ops = set(qaoa.ansatz.count_ops())
    assert "QAOA" not in ops and {"rzz", "rx", "h", "measure"} <= ops
    assert qaoa.ansatz.num_parameters == 2 * 2         # reps=2 -> (gamma_0, gamma_1, beta_0, beta_1)

    # result.samples: SolutionSample(x, fval, probability, status), sorted by fval ascending
    fvals = [float(s.fval) for s in res.samples]
    assert fvals == sorted(fvals) and fvals[0] == RING_OPT_ENERGY
    for s in res.samples:
        assert qp.objective.evaluate(s.x) == pytest.approx(float(s.fval))

    # min_eigen_solver_result.eigenstate: {bitstring: counts/shots}; qiskit bitstrings are
    # little-endian (rightmost char = variable 0) -- reverse to get variable order.
    mes = res.min_eigen_solver_result
    eigenstate = mes.eigenstate
    assert isinstance(eigenstate, dict)
    assert sum(eigenstate.values()) == pytest.approx(1.0)
    assert all(abs(p * 1024 - round(p * 1024)) < 1e-9 for p in eigenstate.values())   # shots honoured
    assert mes.best_measurement["value"].real + ising_offset == pytest.approx(RING_OPT_ENERGY)
    assert mes.cost_function_evals <= 200 + 2         # COBYLA maxiter respected (+ final evals)

    # QUIRK (qiskit-optimization 0.7.0 x qiskit-algorithms 0.4.0): SolutionSample.probability is
    # the SQUARE of the sampling frequency, because _eigenvector_to_solutions squares dict values
    # (it assumes amplitudes) while SamplingVQE returns probabilities.  Consequences: the
    # probabilities do not sum to 1, and states with frequency < 1e-3 (single-shot states at
    # 1024 shots) are dropped by the 1e-6 threshold.  Occurrences must come from eigenstate.
    assert sum(s.probability for s in res.samples) < 0.5
    assert len(eigenstate) >= len(res.samples)
    for s in res.samples:
        bits = "".join(str(int(v)) for v in s.x)[::-1]
        assert bits in eigenstate
        assert float(s.probability) == pytest.approx(eigenstate[bits] ** 2)
    occurrences = {bits[::-1]: int(round(p * 1024)) for bits, p in eigenstate.items()}
    assert sum(occurrences.values()) == 1024
    best_bits = "".join(str(int(v)) for v in res.x)
    assert occurrences[best_bits] > 0
    rows = [({n: int(v) for n, v in zip(names, s.x)}, float(s.fval),
             int(round(math.sqrt(float(s.probability)) * 1024))) for s in res.samples[:20]]
    json.dumps(rows)

    # full determinism: algorithm_globals.random_seed + SamplerV2(seed=...) -> identical result
    res_again, _ = run_qaoa(qp, seed=42)
    assert qaoa_fingerprint(res_again) == qaoa_fingerprint(res)
    # and the seed matters
    res_other, _ = run_qaoa(qp, seed=7)
    assert not np.array_equal(res_other.min_eigen_solver_result.optimal_point, mes.optimal_point)


def test_item3_lock_v1_sampler_fails_with_pubs_typeerror():
    """Audit finding S-1: qiskit-algorithms 0.4 emits V2 pubs; the V1 Aer Sampler rejects them
    even when the transpile step is present.  Locked so nobody moves the adapter back to V1."""
    from qiskit_aer.primitives import Sampler as AerSamplerV1  # V1 -- must NOT be used

    qp = bqm_to_quadratic_program(ring_maxcut_bqm())
    algorithm_globals.random_seed = 42
    pass_manager = generate_preset_pass_manager(backend=AerSimulator(), optimization_level=1)
    qaoa = QAOA(AerSamplerV1(), COBYLA(maxiter=5), reps=1, transpiler=pass_manager)
    with pytest.raises(TypeError, match=r"Invalid circuits, expected Sequence\[QuantumCircuit\]"):
        MinimumEigenOptimizer(qaoa).solve(qp)


def test_item3_lock_no_transpile_fails_with_unknown_instruction_qaoa():
    """Audit finding S-1: without `transpiler=`, the QAOAAnsatz reaches Aer as an opaque
    "QAOA" instruction and the simulator refuses it."""
    qp = bqm_to_quadratic_program(ring_maxcut_bqm())
    algorithm_globals.random_seed = 42
    qaoa = QAOA(SamplerV2(default_shots=256, seed=42), COBYLA(maxiter=5), reps=1)  # no transpiler
    with pytest.raises(AerError, match="unknown instruction: QAOA"):
        MinimumEigenOptimizer(qaoa).solve(qp)


# --------------------------------------------------------------------------------------------
# item 4 -- pinned versions
# --------------------------------------------------------------------------------------------
def test_item4_installed_versions_are_the_pinned_ones():
    assert sys.version_info[:2] == (3, 10), sys.version
    installed = {pkg: importlib.metadata.version(pkg) for pkg in PINNED_VERSIONS}
    assert installed == PINNED_VERSIONS
