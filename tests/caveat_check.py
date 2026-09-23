"""An independent check of the caveat appended to every explanation.

The caveat is built for each job (``app.attribution.job_caveat``).  These
checks do not call that builder: they read what the job actually ran from the
result (or from what a test handed ``explain()``) and assert, in their own
terms, that the caveat

* is appended once, last, and equals ``explanation.caveat``;
* says the work ran on a classical computer, not on quantum hardware, and ends
  with the audit sentence;
* names the solver backend that ran, with its class, and no backend that did
  not run;
* names the exact classical reference only when one ran;
* names the method that produced the answer shown;
* makes no speed or advantage claim.
"""

from __future__ import annotations

from typing import Any, Optional

HEAD = "Computed on a classical computer, not on quantum hardware."
TAIL = "Solutions are audited for feasibility; optimality is certified only where marked."

#: How the caveat must name each backend that ran (method and class) ...
RAN = {
    "annealer": "simulated annealing (the annealer), a classical heuristic, ran on the CPU",
    "tabu": "tabu search, a classical heuristic, ran on the CPU",
    "exact": "exhaustive enumeration of every QUBO state (the exact solver), a classical method, ran on the CPU",
    "pt": "parallel tempering, a classical heuristic, ran on the ",
    "sb": "simulated bifurcation, a classical quantum-inspired heuristic, ran on the ",
    "sqa": "simulated quantum annealing, a classical path-integral Monte Carlo heuristic, ran on the ",
    "qaoa": "QAOA, a quantum algorithm, was simulated ",
}
#: ... and the words that must be absent when it did not run.
MARKERS = {
    "annealer": ("simulated annealing", "the annealer"),
    "tabu": ("tabu search",),
    "exact": ("every QUBO state", "exact QUBO solver"),
    "pt": ("parallel tempering",),
    "sb": ("simulated bifurcation",),
    "sqa": ("simulated quantum annealing", "path-integral"),
    "qaoa": ("QAOA", "Qiskit Aer", "statevector"),
}
#: The backend as the producer of the answer shown.
PRODUCER = {
    "annealer": "the annealer",
    "tabu": "the tabu search solver",
    "exact": "the exact QUBO solver",
    "pt": "the parallel tempering solver",
    "sb": "the simulated bifurcation solver",
    "sqa": "the simulated quantum annealing solver",
    "qaoa": "the QAOA solver",
}
FORBIDDEN = ("speedup", "speed-up", "advantage", "faster", "outperform", "beats")
#: ``solution.produced_by`` for the solver's own answer -> the backend.
SOLVER_LABELS = {
    "annealer": "annealer", "tabu search": "tabu", "exact QUBO enumeration": "exact", "parallel tempering": "pt",
    "simulated bifurcation": "sb", "simulated quantum annealing": "sqa", "QAOA (simulated)": "qaoa",
}


def caveat_of(text: str) -> str:
    """The last paragraph of an explanation: where the caveat always sits."""
    return text.rsplit("\n\n", 1)[-1]


def body_of(text: str) -> str:
    """The explanation without its caveat paragraph."""
    return text.rsplit("\n\n", 1)[0]


def check_caveat(
    text: str,
    caveat: str,
    *,
    backend: Optional[str] = None,
    device: Optional[str] = None,
    source: Optional[str] = None,
    produced_by: Optional[str] = None,
    baseline_ran: bool = False,
    reference_ran: bool = False,
) -> None:
    assert caveat and text.endswith("\n\n" + caveat), (text[-400:], caveat)
    assert text.count(caveat) == 1
    assert caveat.startswith(HEAD) and caveat.endswith(TAIL), caveat
    low = caveat.lower()
    assert not any(word in low for word in FORBIDDEN), caveat
    # what ran is said before the producer sentence; the producer may name the
    # backend whose answer is shown even when no solver block was handed in
    ran, _, producer = caveat.partition("The answer shown was produced by")
    for name, words in MARKERS.items():
        if name == backend:
            assert RAN[name] in ran, (name, caveat)
        else:
            assert not any(w in ran for w in words), (name, caveat)
    if source not in ("solver", "repaired_solver"):
        for name, words in MARKERS.items():
            assert name == backend or not any(w in producer for w in words), (name, caveat)
    if backend == "qaoa":
        assert ("GPU statevector simulator" if device == "cuda" else "Qiskit Aer on the CPU") in caveat, caveat
    elif backend in ("pt", "sb", "sqa"):
        assert f"ran on the {'GPU' if device == 'cuda' else 'CPU'} against the compiled QUBO" in caveat, caveat
    assert ("ran on the original model" in caveat) == (baseline_ran or reference_ran), caveat
    if baseline_ran:
        assert "the classical " in caveat and " baseline" in caveat, caveat
    elif source != "classical_baseline":
        assert "baseline" not in caveat, caveat
    if reference_ran:
        assert "the exact classical reference (" in caveat, caveat
    elif source != "exact_reference":
        assert "exact classical reference" not in caveat, caveat
    if source in ("solver", "repaired_solver"):
        name = backend or SOLVER_LABELS.get((produced_by or "").removesuffix(" + classical repair"))
        assert f"The answer shown was produced by {PRODUCER.get(name or '', 'the solver')}" in caveat, caveat
    elif source == "classical_baseline":
        who = f"the classical {produced_by} baseline" if produced_by else "the classical baseline"
        assert f"The answer shown was produced by {who}." in caveat, caveat
    elif source == "exact_reference":
        who = f"the exact classical reference ({produced_by})" if produced_by else "the exact classical reference"
        assert f"The answer shown was produced by {who}." in caveat, caveat
    else:
        assert "The answer shown was produced by" not in caveat, caveat


def check_result_caveat(result: dict[str, Any]) -> str:
    """Check a job result's caveat against what that job ran; returns it."""
    expl = result["explanation"]
    solver, sol, q = result["solver"], result["solution"], result["quality"]
    ref = q.get("reference") or {}
    check_caveat(
        expl["text"],
        expl["caveat"],
        backend=solver["backend"],
        device=solver.get("device"),
        source=sol.get("source"),
        produced_by=sol.get("produced_by"),
        baseline_ran=bool(q.get("baseline_method")),
        reference_ran=bool(ref.get("method")) and ref.get("status") != "skipped",
    )
    return expl["caveat"]


def check_outcome_caveat(
    outcome: Any,
    *,
    solution: Any = None,
    quality: Any = None,
    solver: Optional[dict[str, Any]] = None,
) -> str:
    """Check an ``explain()`` outcome's caveat against what the call was given."""
    sol = solution if isinstance(solution, dict) else {}
    q = quality if isinstance(quality, dict) else {}
    sv = solver or {}
    ref = q.get("reference") if isinstance(q.get("reference"), dict) else {}
    check_caveat(
        outcome.text,
        outcome.caveat,
        backend=sv.get("backend"),
        device=sv.get("device"),
        source=sol.get("source"),
        produced_by=sol.get("produced_by"),
        baseline_ran=bool(q.get("baseline_method")),
        reference_ran=bool(ref.get("method")) and ref.get("status") != "skipped",
    )
    return outcome.caveat
