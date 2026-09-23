"""Who produced the answer, in words: the attribution layer of a result.

Every place that shows a result answers three questions with numbers: which
method produced the returned answer; what the QUBO path's own best answer was
(or that it found no feasible answer); how both compare with the exact
reference when one exists.  This module holds the readable method names those
answers use, and the two strings built from them:

* ``produced_by(...)`` -> ``solution.produced_by``, a readable method name such
  as ``"nearest-neighbour + 2-opt"``, ``"annealer"`` or ``"exact MILP (HiGHS)"``;
  ``solution.source`` still says which of the four paths it came from and
  ``solver.backend`` which backend ran;
* ``job_caveat(...)`` -> the caveat appended to every explanation: not on
  quantum hardware, the methods that actually ran in THIS job (never one that
  did not), and the method that produced the answer shown.

Standard library only, so the postprocess layer, the template renderers and the
explainer can all import it without an import cycle.
"""

from __future__ import annotations

from typing import Optional

SOURCE_SOLVER = "solver"
SOURCE_REPAIRED = "repaired_solver"
SOURCE_BASELINE = "classical_baseline"
SOURCE_REFERENCE = "exact_reference"

#: ``solution.produced_by`` when no method produced an answer at all (no solver
#: sample and no baseline candidate: the all-zero assignment is reported).
NO_METHOD = "no method (all-zero placeholder)"

#: Readable name of each solver backend: ``produced_by`` when the solver's own
#: answer is returned.
SOLVER_LABELS: dict[str, str] = {
    "exact": "exact QUBO enumeration",
    "annealer": "annealer",
    "tabu": "tabu search",
    "pt": "parallel tempering",
    "sb": "simulated bifurcation",
    "sqa": "simulated quantum annealing",
    "qaoa": "QAOA (simulated)",
}

#: The same backends as the subject of a sentence ("the best feasible answer
#: the annealer found").
SOLVER_NOUNS: dict[str, str] = {
    "exact": "the exact QUBO solver",
    "annealer": "the annealer",
    "tabu": "the tabu search solver",
    "pt": "the parallel tempering solver",
    "sb": "the simulated bifurcation solver",
    "sqa": "the simulated quantum annealing solver",
    "qaoa": "the QAOA solver",
}

#: What each backend is, for the caveat: the method and its class.
_SOLVER_METHODS: dict[str, str] = {
    "exact": "exhaustive enumeration of every QUBO state (the exact solver), a classical method",
    "annealer": "simulated annealing (the annealer), a classical heuristic",
    "tabu": "tabu search, a classical heuristic",
    "pt": "parallel tempering, a classical heuristic",
    "sb": "simulated bifurcation, a classical quantum-inspired heuristic",
    "sqa": "simulated quantum annealing, a classical path-integral Monte Carlo heuristic",
}

#: Readable name of each classical baseline method (``quality.baseline_method``).
BASELINE_LABELS: dict[str, str] = {
    "exhaustive": "exhaustive enumeration",
    "nearest_neighbour_2opt": "nearest-neighbour + 2-opt",
    "ratio_greedy": "ratio greedy",
    "greedy_local_flip": "greedy local flip",
    "score_greedy_swap": "score greedy swap",
    "earliest_feasible_greedy": "earliest-feasible greedy",
    "multi_start_local_search": "multi-start local search",
}

#: Readable name of each exact reference method (``quality.reference.method``).
REFERENCE_LABELS: dict[str, str] = {
    "exhaustive": "exhaustive enumeration",
    "knapsack_dp": "knapsack dynamic programming",
    "held_karp": "Held-Karp",
    "tsp_mtz_milp": "exact MILP (HiGHS, MTZ tour model)",
    "milp": "exact MILP (HiGHS)",
}

NO_QUANTUM_HARDWARE = "Computed on a classical computer, not on quantum hardware."
AUDIT_NOTE = "Solutions are audited for feasibility; optimality is certified only where marked."


def _text(value: object) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def solver_label(backend: object) -> str:
    """``"annealer"``, ``"tabu search"``, ...; ``"solver"`` when unknown."""
    name = _text(backend)
    if name is None:
        return "solver"
    return SOLVER_LABELS.get(name, name)


def solver_noun(backend: object) -> str:
    """``"the annealer"``, ``"the QAOA solver"``, ...; ``"the solver"`` when unknown."""
    name = _text(backend)
    if name is None:
        return "the solver"
    return SOLVER_NOUNS.get(name, f"the {name} solver")


def baseline_label(method: object) -> str:
    name = _text(method)
    if name is None:
        return "classical"
    return BASELINE_LABELS.get(name, name.replace("_", " "))


def reference_label(method: object) -> str:
    name = _text(method)
    if name is None:
        return "exact method"
    return REFERENCE_LABELS.get(name, name.replace("_", " "))


def produced_by(
    source: object,
    *,
    backend: object = None,
    baseline_method: object = None,
    reference_method: object = None,
) -> str:
    """``solution.produced_by``: the readable name of the method that produced
    the returned answer, read from where it came from (``solution.source``)."""
    if source == SOURCE_BASELINE:
        return baseline_label(baseline_method)
    if source == SOURCE_REFERENCE:
        return reference_label(reference_method)
    if source == SOURCE_REPAIRED:
        return f"{solver_label(backend)} + classical repair"
    return solver_label(backend)


def backend_of(backend: object, produced: object = None) -> Optional[str]:
    """The backend id: ``backend`` when given, else read back from a
    ``produced_by`` label ("annealer" -> annealer, "tabu search + classical
    repair" -> tabu), else None."""
    name = _text(backend)
    if name is not None:
        return name
    label = _text(produced)
    if label is None:
        return None
    label = label.removesuffix(" + classical repair")
    for key, value in SOLVER_LABELS.items():
        if value == label:
            return key
    return None


def producer_phrase(source: object, produced: object = None, *, backend: object = None) -> Optional[str]:
    """The producing method as the object of "was produced by ...", or None
    when the source is unknown.  ``produced`` is ``solution.produced_by``."""
    label = _text(produced)
    if label == NO_METHOD:
        return None
    if source == SOURCE_BASELINE:
        return f"the classical {label} baseline" if label else "the classical baseline"
    if source == SOURCE_REFERENCE:
        return f"the exact classical reference ({label})" if label else "the exact classical reference"
    if source == SOURCE_REPAIRED:
        return f"{solver_noun(backend_of(backend, produced))}, then repaired by QOPT's classical repair step"
    if source == SOURCE_SOLVER:
        return solver_noun(backend_of(backend, produced))
    return None


def _solver_ran(backend: object, device: object) -> Optional[str]:
    name = _text(backend)
    if name is None:
        return None
    gpu = _text(device) == "cuda"
    if name == "qaoa":
        where = "on a GPU statevector simulator" if gpu else "with Qiskit Aer on the CPU"
        return f"QAOA, a quantum algorithm, was simulated {where} against the compiled QUBO"
    what = _SOLVER_METHODS.get(name, f"the {name} solver")
    return f"{what}, ran on the {'GPU' if gpu else 'CPU'} against the compiled QUBO"


def job_caveat(
    *,
    backend: object = None,
    device: object = None,
    baseline_method: object = None,
    reference_method: object = None,
    source: object = None,
    produced: object = None,
) -> str:
    """The caveat appended to every explanation (SPEC section 3 stage 6).

    Always: not on quantum hardware, and the audit/certificate sentence.  Then
    only what this job actually ran -- the solver backend that sampled the QUBO
    (with its class: a classical heuristic, a classical quantum-inspired
    heuristic, a quantum algorithm simulated on a classical computer), the
    classical baseline and the exact reference that ran on the original model
    -- and the method that produced the answer shown.  A method that did not
    run is never named; an argument left as None names nothing."""
    parts = [NO_QUANTUM_HARDWARE]
    ran = _solver_ran(backend, device)
    classical = []
    if _text(baseline_method) is not None:
        classical.append(f"the classical {baseline_label(baseline_method)} baseline")
    if _text(reference_method) is not None:
        classical.append(f"the exact classical reference ({reference_label(reference_method)})")
    on_model = " and ".join(classical) + " ran on the original model" if classical else None
    if ran and on_model:
        parts.append(f"In this job, {ran}; {on_model}.")
    elif ran:
        parts.append(f"In this job, {ran}.")
    elif on_model:
        parts.append(f"In this job, {on_model}.")
    producer = producer_phrase(source, produced, backend=backend)
    if producer:
        parts.append(f"The answer shown was produced by {producer}.")
    elif _text(produced) == NO_METHOD:
        parts.append("No method produced an answer: the all-zero assignment is shown.")
    parts.append(AUDIT_NOTE)
    return " ".join(parts)


__all__ = [
    "AUDIT_NOTE",
    "BASELINE_LABELS",
    "NO_METHOD",
    "NO_QUANTUM_HARDWARE",
    "REFERENCE_LABELS",
    "SOLVER_LABELS",
    "SOLVER_NOUNS",
    "SOURCE_BASELINE",
    "SOURCE_REFERENCE",
    "SOURCE_REPAIRED",
    "SOURCE_SOLVER",
    "backend_of",
    "baseline_label",
    "job_caveat",
    "produced_by",
    "producer_phrase",
    "reference_label",
    "solver_label",
    "solver_noun",
]
