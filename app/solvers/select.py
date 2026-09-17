"""Solver registry + the routing policy (SPEC sections 7.1, 7.3, 8.3).

Every solver in the registry is available to every caller: there are no plans,
no tiers and no per-tenant solver allow-list.  The only things that can refuse
a solve are real capacity limits and a capability that is not installed.

``choose_solver`` is one pure function of (n_vars, requested, max_vars) plus
the two GPU-routing inputs it is handed explicitly or reads from
settings/torch: it never reads the clock, never runs a backend and never
mutates anything.  Checks, in order:

  1. the name is one of SOLVER_CHOICES                      else 422 VALIDATION_ERROR
  2. 'hardware' resolves only if a real adapter is registered   else 403 (not installed)
  3. n is within QOPT_MAX_VARS (memory guard)               else 422 PROBLEM_TOO_LARGE_FOR_TIER
  4. 'auto': n <= exact cap -> exact, else annealer -- except that when the
     deployment opts in (settings.auto_gpu_sb, default False) AND a CUDA
     device exists AND n > settings.auto_gpu_sb_min_vars -> sb.  'auto' NEVER
     selects qaoa, in any configuration (audit S-2), and never selects sqa or
     pt either: like tabu they run only on an explicit request.
  5. n is within the backend's own cap                      else 422 PROBLEM_TOO_LARGE_FOR_TIER
                                                                  pointing to 'annealer'

Solver taxonomy served by GET /v1/solvers (SPEC section 7.2):

  name      solver_class       device   what it is
  exact     classical          cpu      dimod.ExactSolver, n <= 18, certificate optimal
  annealer  classical          cpu      dwave simulated annealing (a classical heuristic)
  tabu      classical          cpu      dwave TabuSampler: the designated classical baseline row
  pt        classical          cuda*    parallel tempering (replica exchange, parallel-trial moves) on the GPU (PyTorch)
  sb        quantum_inspired   cuda*    simulated bifurcation on the GPU (PyTorch)
  sqa       quantum_inspired   cuda*    simulated quantum annealing (path-integral Monte Carlo) on the GPU (PyTorch)
  qaoa      quantum_simulated  cuda*    QAOA statevector simulation on the GPU (Aer on CPU)
  (* "cpu" on a machine without a CUDA device; recorded on every result)
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from app.config import get_settings
from app.errors import ForbiddenTierError, ProblemTooLargeForTierError, ValidationApiError
from app.solvers._gpu import cuda_available
from app.solvers.annealer import AnnealerBackend
from app.solvers.base import SolverBackend
from app.solvers.exact import ExactBackend
from app.solvers.pt import PtBackend
from app.solvers.qaoa import QaoaBackend
from app.solvers.sb import SbBackend
from app.solvers.sqa import SqaBackend
from app.solvers.tabu import TabuBackend

AUTO = "auto"
HARDWARE = "hardware"

#: The explicit registry (SPEC section 7.1).  A real-hardware adapter is one
#: new file implementing SolverBackend plus one entry here under "hardware";
#: nothing else gates it, and it is then available to every caller.
SOLVERS: dict[str, SolverBackend] = {
    "exact": ExactBackend(),
    "annealer": AnnealerBackend(),
    "tabu": TabuBackend(),
    "pt": PtBackend(),
    "sb": SbBackend(),
    "sqa": SqaBackend(),
    "qaoa": QaoaBackend(),
}

#: Every value the API may accept in options.solver.
SOLVER_CHOICES: tuple[str, ...] = (AUTO, "exact", "annealer", "tabu", "pt", "sb", "sqa", "qaoa", HARDWARE)

#: Customer-facing framing (SPEC section 7.3 item 3 -- mandatory wording).
#: None of these sentences claims a speedup; the benchmark harness is the only
#: place where speed is reported, and always beside the tabu baseline.
DESCRIPTIONS: dict[str, str] = {
    "exact": (
        "Exhaustive enumeration (dimod ExactSolver): the certificate provider at small "
        "scale. Returns the true optimum with an 'optimal' certificate for models up to "
        "18 binary variables. Available to every API key."
    ),
    "annealer": (
        "Simulated annealing (dwave-samplers): a classical Metropolis heuristic and the "
        "CPU workhorse at any size. Seeded and reproducible; restarts are sized to the "
        "model and the time budget; heuristic certificate. Available to every API key."
    ),
    "tabu": (
        "Tabu search (dwave-samplers TabuSampler): a second, independent classical CPU "
        "heuristic and the designated baseline row that every GPU solver is measured "
        "against under an equal time budget (the benchmark tables show how it, the "
        "annealer and sb actually compare). Seeded and reproducible (bounded by "
        "restarts, not by the wall clock); heuristic certificate. Available to every API key."
    ),
    "pt": (
        "Parallel tempering (replica exchange Monte Carlo, Swendsen and Wang 1986; Hukushima "
        "and Nemoto 1996) with parallel-trial single-flip moves and cached local fields, "
        "batched over replicas x temperatures on the GPU with PyTorch/CUDA (CPU fallback with "
        "a warning when no CUDA device exists). A classical heuristic with no quantum lineage: "
        "the GPU only batches the chains, and no speed claim is made -- it is the GPU-classical "
        "row the GPU quantum-inspired solvers are compared against. Runs only on an explicit "
        "request (never chosen by 'auto'), alone on the GPU under an exclusive lease; seeded; "
        "the temperature ladder is derived from the model and every swap rate is recorded; "
        "heuristic certificate. Available to every API key."
    ),
    "sb": (
        "Simulated bifurcation (Goto et al., Sci. Adv. 2019/2021), discrete or ballistic, "
        "batched over parallel replicas on the GPU with PyTorch/CUDA (CPU fallback with a "
        "warning when no CUDA device exists). A classical quantum-inspired heuristic: no "
        "quantum hardware is involved and no speed claim is made. Runs alone on the GPU "
        "under an exclusive lease; seeded; heuristic certificate. Available to every API key."
    ),
    "sqa": (
        "Simulated quantum annealing (Martonak, Santoro and Tosatti, Phys. Rev. B 2002): "
        "path-integral Monte Carlo over Trotter slices of the transverse-field Ising model, "
        "the transverse field ramped down while the temperature stays fixed, batched over "
        "parallel replicas on the GPU with PyTorch/CUDA (CPU fallback with a warning when no "
        "CUDA device exists). A classical quantum-inspired heuristic: quantum tunnelling is "
        "modelled by the coupling between slices, no quantum hardware is involved and no "
        "speed claim is made. Runs only on an explicit request (never chosen by 'auto'), "
        "alone on the GPU under an exclusive lease; seeded; heuristic certificate. Available "
        "to every API key."
    ),
    "qaoa": (
        "QAOA statevector simulation: on the GPU through a purpose-built PyTorch kernel "
        "validated against Qiskit Aer (Qiskit Aer on the CPU when no CUDA device exists). "
        "Statevector simulation costs 2^n memory and is exponentially slower as the "
        "problem grows: it exists to validate the formulation and demonstrate "
        "quantum-algorithm readiness, not for speed. Runs only on an explicit request "
        "(never chosen by 'auto'), up to 24 binary variables on the CPU and 30 on the GPU, "
        "always subject to the GPU memory guard; heuristic certificate. Available to "
        "every API key."
    ),
}
HARDWARE_DESCRIPTION = (
    "Execution on real quantum hardware through a D-Wave Leap or IBM Runtime adapter. "
    "No adapter is installed on this deployment, so no caller can run on hardware; "
    "requesting it returns 403 rather than silently falling back to a simulator."
)


def auto_gpu_sb_applies(
    n: int,
    solvers: Mapping[str, SolverBackend],
    *,
    auto_gpu_sb: Optional[bool] = None,
    auto_gpu_sb_min_vars: Optional[int] = None,
    gpu_available: Optional[bool] = None,
) -> bool:
    """The opt-in GPU branch of the 'auto' policy (SPEC 7.3 item 2).  Every
    input can be handed in explicitly (tests); None reads settings / torch."""
    if "sb" not in solvers:
        return False
    settings = get_settings()
    enabled = bool(settings.auto_gpu_sb) if auto_gpu_sb is None else bool(auto_gpu_sb)
    if not enabled:
        return False
    min_vars = int(settings.auto_gpu_sb_min_vars if auto_gpu_sb_min_vars is None else auto_gpu_sb_min_vars)
    if n <= min_vars:
        return False
    gpu = cuda_available() if gpu_available is None else bool(gpu_available)
    if not gpu:
        return False
    cap = solvers["sb"].capabilities().get("max_vars")
    return cap is None or n <= int(cap)


def choose_solver(
    n_vars: int,
    requested: Optional[str],
    *,
    max_vars: Optional[int] = None,
    registry: Optional[Mapping[str, SolverBackend]] = None,
    auto_gpu_sb: Optional[bool] = None,
    auto_gpu_sb_min_vars: Optional[int] = None,
    gpu_available: Optional[bool] = None,
) -> SolverBackend:
    """SPEC section 7.3.  ``max_vars`` is the deployment memory guard and
    defaults to ``settings.max_vars``; ``registry`` defaults to SOLVERS
    (override for tests); the three GPU-routing keywords default to settings /
    torch (see ``auto_gpu_sb_applies``).

    ``max_vars`` is keyword-only on purpose: the pre-1.0 signature took a plan
    here positionally, so any un-migrated caller fails loudly instead of
    silently reinterpreting a tier name as a variable count.
    """
    solvers: Mapping[str, SolverBackend] = SOLVERS if registry is None else registry
    cap_vars = int(get_settings().max_vars if max_vars is None else max_vars)
    n = int(n_vars)
    if n < 0:
        raise ValidationApiError(
            f"n_vars must be a non-negative integer, got {n_vars!r}.",
            stage="solving",
            details={"n_vars": n_vars},
        )

    name = (requested or AUTO).strip().lower()
    known = (AUTO, HARDWARE, *solvers)
    if name not in known:
        raise ValidationApiError(
            f"Unknown solver {requested!r}. Choose one of: {', '.join(SOLVER_CHOICES)}.",
            stage="solving",
            details={"requested": requested, "choices": list(SOLVER_CHOICES)},
        )

    if name == HARDWARE and HARDWARE not in solvers:
        raise ForbiddenTierError(
            "Quantum hardware execution is not available: no hardware adapter is "
            "installed on this deployment, so there is nothing to run on. Every "
            "simulator and classical solver in GET /v1/solvers is open to you.",
            stage="solving",
            details={
                "requested": HARDWARE,
                "reason": "no_hardware_adapter_installed",
                "available_solvers": sorted(solvers),
            },
        )

    if n > cap_vars:
        raise ProblemTooLargeForTierError(
            f"This problem compiles to {n} binary variables, above this deployment's "
            f"limit of {cap_vars}. Reduce the problem size, or ask your operator to "
            f"raise QOPT_MAX_VARS if the machine has the memory for it.",
            stage="solving",
            details={
                "n_vars": n,
                "limit": cap_vars,
                "cap_kind": "deployment",
                "setting": "QOPT_MAX_VARS",
            },
        )

    if name == AUTO:
        # Exact while it is cheap and certifies the optimum; the annealer above that,
        # or simulated bifurcation on the GPU when the deployment opted in.
        # qaoa is explicit-request-only and is never an auto target.
        exact_cap = int(solvers["exact"].capabilities()["max_vars"])
        if n <= exact_cap:
            name = "exact"
        elif auto_gpu_sb_applies(
            n, solvers,
            auto_gpu_sb=auto_gpu_sb, auto_gpu_sb_min_vars=auto_gpu_sb_min_vars,
            gpu_available=gpu_available,
        ):
            name = "sb"
        else:
            name = "annealer"

    # Every registered backend is available to every caller: no allow-list here.
    backend = solvers[name]

    cap = backend.capabilities().get("max_vars")
    if cap is not None and n > int(cap):
        raise ProblemTooLargeForTierError(
            f"Solver '{name}' accepts at most {int(cap)} binary variables; this problem "
            f"has {n}. Use solver 'annealer' (or 'auto') for this size.",
            stage="solving",
            details={
                "n_vars": n,
                "limit": int(cap),
                "cap_kind": "backend",
                "backend": name,
                "suggested_solver": "annealer",
            },
        )
    return backend


def solver_catalog(
    *,
    registry: Optional[Mapping[str, SolverBackend]] = None,
) -> list[dict[str, Any]]:
    """Rows for GET /v1/solvers (served verbatim): every registered backend,
    each ``available_to_you: true`` because every solver is open to every
    caller, plus a 'hardware' row that is available only when a real adapter is
    registered.  Every row carries the taxonomy (solver_class) and the device
    the backend uses on this machine."""
    solvers: Mapping[str, SolverBackend] = SOLVERS if registry is None else registry
    rows: list[dict[str, Any]] = []
    for name, backend in solvers.items():
        caps = backend.capabilities()
        rows.append(
            {
                "name": name,
                "description": DESCRIPTIONS.get(name) or getattr(backend, "description", ""),
                "max_vars": caps.get("max_vars"),
                "is_quantum_circuit": bool(backend.is_quantum_circuit),
                "solver_class": str(getattr(backend, "solver_class", "classical")),
                "device": getattr(backend, "device", "cpu"),
                "available_to_you": True,
            }
        )
    if HARDWARE not in solvers:
        rows.append(
            {
                "name": HARDWARE,
                "description": HARDWARE_DESCRIPTION,
                "max_vars": None,
                "is_quantum_circuit": True,
                "solver_class": "quantum_hardware",
                "device": None,
                "available_to_you": False,
            }
        )
    return rows
