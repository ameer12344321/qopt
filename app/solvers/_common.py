"""Private helpers shared by the six backends (exact, annealer, tabu, sb, sqa, qaoa).

Not part of the public seam (SPEC section 7.1): a hardware adapter is free to
ignore this module.  Everything here follows docs/INTEROP_NOTES.md section 2.2
(how to read a dimod SampleSet on the pinned stack) and the error rules of
SPEC section 5 (typed errors, customer-readable detail, never a stack trace).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import dimod

from app.errors import QoptError, SolverError, SolverTimeoutError
from app.solvers.base import SolveParams, SolveResult

#: SolveResult.samples carries at most this many distinct samples (SPEC section 3 stage 4).
TOP_K = 20

#: Seeds are reduced modulo this.  dwave-samplers and numpy's RandomState (behind
#: qiskit's algorithm_globals) accept exactly [0, 2**32 - 1]; -1 and 2**32 raise.
SEED_MODULUS = 2**32

#: Used when the caller passes seed=None so every backend stays reproducible.
#: The effective seed is always recorded in params_used["seed"].
DEFAULT_SEED = 42

#: One SolveResult.samples row: (bit_dict {qubit_name: 0|1}, energy, occurrences).
Row = tuple[dict[str, int], float, int]


def clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def effective_seed(params: SolveParams) -> int:
    seed = DEFAULT_SEED if params.seed is None else int(params.seed)
    return seed % SEED_MODULUS


def num_vars(bqm: dimod.BinaryQuadraticModel) -> int:
    return int(bqm.num_variables)


def require_binary(bqm: dimod.BinaryQuadraticModel, backend: str) -> None:
    """The annealer silently accepts SPIN models and returns SPIN samples; the
    compiler only ever emits BINARY, so anything else is an upstream bug."""
    if bqm.vartype is not dimod.BINARY:
        raise SolverError(
            "The compiled model is not in binary (0/1) form, so it cannot be solved as "
            "submitted. This is an internal error; please retry or contact support.",
            stage="solving",
            details={
                "backend": backend,
                "reason": f"expected a BINARY model, got vartype {bqm.vartype.name}",
            },
        )


def require_time_budget(backend: str, time_limit_s: float) -> float:
    """time_limit_s is the budget REMAINING for the solve stage (the pipeline
    subtracts what formulate/compile already used).  Nothing left -> timeout."""
    budget = float(time_limit_s)
    if budget <= 0:
        raise SolverTimeoutError(
            "No time budget remains for solving. Increase time_limit_s or reduce the "
            "problem size.",
            stage="solving",
            details={"backend": backend, "time_limit_s": budget},
        )
    return budget


def _reason(exc: BaseException) -> str:
    """One diagnostic line for details["reason"]: class name + first message line."""
    text = str(exc).strip()
    first = text.splitlines()[0].strip() if text else ""
    return f"{type(exc).__name__}: {first[:200]}" if first else type(exc).__name__


@contextmanager
def library_errors(backend: str, what: str) -> Iterator[None]:
    """Turn any third-party exception into SOLVER_ERROR with a customer-readable
    detail and no stack trace in the payload (SPEC section 5).  Typed QOPT
    errors raised inside (e.g. SOLVER_TIMEOUT) pass through untouched.  The
    original exception stays chained for server-side logs only."""
    try:
        yield
    except QoptError:
        raise
    except MemoryError as exc:
        raise SolverError(
            f"The {backend} solver ran out of memory during {what}. Reduce the problem "
            "size or use solver 'annealer'.",
            stage="solving",
            details={"backend": backend, "reason": "MemoryError"},
        ) from exc
    except Exception as exc:
        raise SolverError(
            f"The {backend} solver could not complete {what}. Retry, choose a different "
            "solver, or reduce the problem size.",
            stage="solving",
            details={"backend": backend, "reason": _reason(exc)},
        ) from exc


def bits_of(sample: Any) -> dict[str, int]:
    """SampleSet values are numpy.int8 and BQM labels may be ints: cast for JSON."""
    return {str(k): int(v) for k, v in sample.items()}


def rows_from_sampleset(
    sampleset: dimod.SampleSet, *, distinct: bool, top_k: int = TOP_K
) -> list[Row]:
    """At most top_k rows ascending by energy (INTEROP_NOTES 2.2 / 3.3).

    distinct=True aggregates identical reads first (annealer output repeats
    states; aggregate() merges them and sums num_occurrences).  ExactSolver rows
    are already distinct and aggregate() costs 1.4 s at 2**18 rows, so the exact
    backend passes distinct=False on an energy-truncated sampleset.
    """
    source = sampleset.aggregate() if distinct else sampleset
    rows: list[Row] = []
    for datum in source.data(["sample", "energy", "num_occurrences"], sorted_by="energy"):
        rows.append((bits_of(datum.sample), float(datum.energy), int(datum.num_occurrences)))
        if len(rows) == top_k:
            break
    return rows


def finalize_rows(rows: list[Row], top_k: int = TOP_K) -> list[Row]:
    """Ascending energy with an explicit tie-break on the bit pattern, so the
    returned order never depends on numpy's non-stable argsort tie order."""
    rows.sort(key=lambda r: (r[1], tuple(r[0].values())))
    return rows[:top_k]


def base_params_used(params: SolveParams, seed: Any, n: int) -> dict[str, Any]:
    """The params_used keys every backend records (JSON-serializable)."""
    return {
        "seed": seed,
        "time_limit_s": float(params.time_limit_s),
        "constrained": bool(params.constrained),
        "n_vars": n,
    }


def trivial_result(
    backend: str,
    bqm: dimod.BinaryQuadraticModel,
    params_used: dict[str, Any],
    certificate_hint: str,
) -> SolveResult:
    """A model with no variables has exactly one assignment, {}, at energy == offset.
    (ExactSolver raises 'SampleSet is empty' and QAOA cannot build a 0-qubit circuit.)"""
    energy = float(bqm.offset)
    return SolveResult(
        samples=[({}, energy, 1)],
        best_energy=energy,
        wall_ms=0,
        backend=backend,
        params_used=params_used,
        certificate_hint=certificate_hint,
    )
