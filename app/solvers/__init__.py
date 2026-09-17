"""Solver backends package (SPEC section 7).

Re-exports the pluggable base contract, the seven backends (three solver
classes: classical exact/annealer/tabu/pt, quantum-inspired sb/sqa, quantum-simulated
qaoa), the GPU lease helpers and the selection policy.  Importing this package
is cheap apart from torch (loaded once for the GPU backends): qiskit is loaded
lazily on the first Aer QAOA solve (see qaoa.py), not at import time.
"""

from app.solvers._gpu import DEVICE_AT_IMPORT, GpuLeaseCancelled, cuda_available, gpu_lease
from app.solvers.annealer import AnnealerBackend
from app.solvers.base import DEVICES, SOLVER_CLASSES, SolveParams, SolveResult, SolverBackend
from app.solvers.exact import ExactBackend
from app.solvers.pt import PtBackend
from app.solvers.qaoa import QaoaBackend
from app.solvers.sb import SbBackend
from app.solvers.select import (
    SOLVER_CHOICES,
    SOLVERS,
    choose_solver,
    solver_catalog,
)
from app.solvers.sqa import SqaBackend
from app.solvers.tabu import TabuBackend

__all__ = [
    "DEVICES",
    "DEVICE_AT_IMPORT",
    "GpuLeaseCancelled",
    "SOLVER_CLASSES",
    "SolveParams",
    "SolveResult",
    "SolverBackend",
    "ExactBackend",
    "AnnealerBackend",
    "TabuBackend",
    "PtBackend",
    "SbBackend",
    "SqaBackend",
    "QaoaBackend",
    "SOLVERS",
    "SOLVER_CHOICES",
    "choose_solver",
    "cuda_available",
    "gpu_lease",
    "solver_catalog",
]
