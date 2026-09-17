"""SolverBackend ABC + SolveParams/SolveResult (SPEC sections 3 stage 4, 7.1, 7.2).

This is the pluggable seam a real-hardware adapter implements: a future
D-Wave Leap / IBM Runtime adapter is one file implementing three members plus
one registry entry in ``solvers/select.py``, and nothing else.

Taxonomy (SPEC section 7.2).  Every backend declares two class attributes:

* ``solver_class`` -- ``"classical"`` (exact, annealer, tabu; pt: parallel
  tempering, a classical Markov-chain heuristic that happens to run on the GPU),
  ``"quantum_inspired"`` (sb: simulated bifurcation, a classical heuristic
  derived from a quantum-adiabatic model; sqa: simulated quantum annealing, a
  classical path-integral Monte Carlo heuristic) or ``"quantum_simulated"`` (qaoa:
  a quantum circuit simulated classically).  None of them is quantum
  hardware; ``solver.mode`` is ``"simulated"`` on every result.
* ``device`` -- ``"cpu"`` or ``"cuda"``: the device the backend will actually
  use on THIS machine, resolved once at import from
  ``torch.cuda.is_available()`` (see ``solvers/_gpu.py``).  ``"cuda"`` only
  when a CUDA device is present; a GPU backend on a machine without one falls
  back to the CPU and says so in ``SolveResult.device`` and ``warnings``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import dimod

#: The three solver classes a backend may declare, plus the reserved value a
#: real-hardware adapter must declare (the catalog's hardware slot uses it).
SOLVER_CLASSES: tuple[str, ...] = ("classical", "quantum_inspired", "quantum_simulated", "quantum_hardware")
#: The devices a backend may declare.
DEVICES: tuple[str, ...] = ("cpu", "cuda")


@dataclass
class SolveParams:
    """Solver inputs (SPEC section 3 stage 4)."""

    seed: Optional[int] = None
    num_reads: Optional[int] = None
    shots: Optional[int] = None
    qaoa_reps: int = 2
    time_limit_s: float = 60.0
    # True when the compiled model carries penalized constraints (big-M landscapes
    # freeze single-flip moves): the annealer then sizes num_reads from the
    # constrained branch of SPEC section 7.2.  Set by the caller (pipeline).
    constrained: bool = False
    # --- GPU solver additions ------------------------------------------------
    # The job id, so the GPU lease can write its queue-wait line into the job log.
    job_id: Optional[str] = None
    # Simulated bifurcation: "discrete" (dSB, default) or "ballistic" (bSB);
    # the step count and step size (defaults from settings / the module).
    sb_variant: Optional[str] = None
    sb_num_steps: Optional[int] = None
    sb_dt: Optional[float] = None
    # Simulated quantum annealing (path-integral Monte Carlo): the number of
    # Trotter slices (even), the sweep count, the fixed inverse temperature and
    # the initial transverse field (defaults from settings / the module).
    sqa_trotter: Optional[int] = None
    sqa_num_sweeps: Optional[int] = None
    sqa_beta: Optional[float] = None
    sqa_gamma0: Optional[float] = None
    # Parallel tempering (replica exchange with parallel-trial moves): replicas
    # per temperature, temperatures in the ladder, sweeps (one flip per chain
    # each) and sweeps between exchange rounds (defaults from settings / the module).
    pt_replicas: Optional[int] = None
    pt_temps: Optional[int] = None
    pt_sweeps: Optional[int] = None
    pt_swap_interval: Optional[int] = None
    # QAOA statevector kernel amplitude dtype: "complex64" (default) or "complex128".
    qaoa_dtype: Optional[str] = None
    # Polled while a GPU backend waits for the GPU lease (the pipeline passes the
    # job's cancel check); True aborts the wait and the job ends as "cancelled".
    cancel_check: Optional[Callable[[], bool]] = field(default=None, repr=False, compare=False)


@dataclass
class SolveResult:
    """Solver outputs (SPEC section 3 stage 4).

    ``samples`` holds at most 20 distinct samples in ascending energy order,
    each as (bit_dict {qubit_name: 0|1}, energy, occurrences).

    ``device`` is the device the solve actually ran on; ``gpu_name`` and
    ``gpu_queue_wait_ms`` are set by the GPU backends (the wait for the
    exclusive GPU lease is measured separately from ``wall_ms``, whose clock
    starts when the lease is acquired).  ``warnings`` are customer-readable
    notes the pipeline surfaces in the result (e.g. a CPU fallback).
    """

    samples: list[tuple[dict[str, int], float, int]]
    best_energy: float
    wall_ms: int
    backend: str
    params_used: dict[str, Any] = field(default_factory=dict)
    certificate_hint: str = "heuristic"  # "optimal" | "heuristic"
    device: str = "cpu"  # "cpu" | "cuda"
    gpu_name: Optional[str] = None
    gpu_queue_wait_ms: Optional[int] = None
    warnings: list[str] = field(default_factory=list)


class SolverBackend(ABC):
    """Pluggable solver contract (SPEC section 7.1)."""

    name: str  # "exact" | "annealer" | "tabu" | "pt" | "sb" | "sqa" | "qaoa" | future "hardware_*"
    is_quantum_circuit: bool
    solver_class: str = "classical"  # one of SOLVER_CLASSES
    device: str = "cpu"  # one of DEVICES; resolved at import for GPU backends

    @abstractmethod
    def capabilities(self) -> dict[str, Any]:
        """{"max_vars": int, "deterministic_with_seed": bool}"""

    @abstractmethod
    def solve(
        self, bqm: dimod.BinaryQuadraticModel, params: SolveParams
    ) -> SolveResult:
        """Solve a BINARY-vartype BQM under the given params."""
