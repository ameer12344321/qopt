"""A purpose-built QAOA statevector kernel on torch (SPEC section 7.2, qaoa on GPU).

``qiskit-aer-gpu`` ships Linux-only wheels (INTEROP_NOTES section 6), so the GPU
path simulates the QAOA circuit with this kernel and keeps Qiskit Aer as the
oracle: ``tests/test_solvers.py`` builds the reference circuit with qiskit
(``QAOAAnsatz`` + Aer CPU statevector) and requires this kernel's output
probability vector and <E> to match it to 1e-5 for identical (gamma, beta).

What it exploits.  A QAOA layer for a diagonal cost Hamiltonian is

    |psi> <- prod_k RX(2 beta)_k . exp(-i gamma H_C) |psi>,   |psi_0> = |+>^n

so the cost layer is an elementwise multiply by exp(-i gamma E(z)) with the
2^n energy vector E precomputed once, and the mixer is one 2x2 contraction per
qubit on the (2,)*n view of the statevector.  The expectation is
sum |psi|^2 E; sampling draws ``shots`` indices from |psi|^2.

Conventions (verified against Aer in the spike, see INTEROP_NOTES section 6):

* little-endian: bit i of the flat index k is variable/qubit i (so E and the
  probability vector line up index-for-index with Aer's statevector);
* the phase exp(-i gamma E) uses the BQM energy INCLUDING its offset; Aer's
  circuit uses the Ising operator without the offset, which differs by a
  global phase only -- probabilities and <E> are identical;
* ``QAOAAnsatz.parameters`` is ordered beta[0..p-1] then gamma[0..p-1] (the
  Unicode names sort that way), and its bounds are (0, 2pi) for beta and
  unbounded for gamma.  ``initial_point`` reproduces qiskit-algorithms'
  ``validate_initial_point`` draw exactly, so the same seed gives the same
  starting point on the GPU and on the Aer path.

Memory: the statevector (8 B per amplitude in complex64, 16 B in complex128),
E (4 B per state in float32 / 8 B in float64) and at most one half-size
temporary in the mixer; the cost layer, the probabilities and the expectation
are chunked so no other 2^n temporary exists.  ``estimate_bytes`` is the
guard's (conservative) figure: 2^n x (amplitude + E + one workspace copy).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import dimod
import numpy as np

from app.solvers._gpu import torch

#: Elements per chunk for the cost layer, probabilities and sampling.
CHUNK = 1 << 20
#: Bytes the energy-vector build is allowed for its per-block scratch.  The block
#: holds an (rows, n) int64 shift result, its masked twin and the real-dtype cast,
#: plus the two matmul outputs -- all proportional to rows x n, NOT to 2^n.  The
#: build therefore uses rows = BUILD_WORKSPACE_BYTES // (n x 32) instead of a fixed
#: CHUNK, so its peak is bounded by this constant at every n (measured 332 MiB at
#: n=20 before this bound, against a 20 MiB whole-solve estimate).
BUILD_WORKSPACE_BYTES = 32 * 2**20
#: Bytes per row-element the build's scratch needs: two int64 (16) + the cast and
#: the two matmul results in float64 at worst (24), rounded up.
BUILD_BYTES_PER_ELEMENT = 48

DTYPES: dict[str, tuple[Any, Any, int, int]] = {
    # name -> (complex dtype, real dtype, bytes per amplitude, bytes per E entry)
    "complex64": (getattr(torch, "complex64", None), getattr(torch, "float32", None), 8, 4),
    "complex128": (getattr(torch, "complex128", None), getattr(torch, "float64", None), 16, 8),
}
DEFAULT_DTYPE = "complex64"


def dtype_pair(name: str) -> tuple[Any, Any]:
    cdtype, rdtype, _, _ = DTYPES[name]
    return cdtype, rdtype


def build_rows(n: int) -> int:
    """Rows per block of the energy-vector build: enough to keep the block's
    scratch inside BUILD_WORKSPACE_BYTES at any n, never more than CHUNK."""
    per_row = max(int(n), 1) * BUILD_BYTES_PER_ELEMENT
    return max(1, min(CHUNK, BUILD_WORKSPACE_BYTES // per_row))


def estimate_bytes(n: int, dtype: str = DEFAULT_DTYPE) -> int:
    """The peak device allocation of a solve: 2^n x (amplitude + E + one workspace
    copy) for the state itself, plus the bounded scratch of the energy-vector build
    (the build's temporaries scale with rows x n, not with 2^n, so they are a
    constant here rather than a term in 2^n)."""
    _, _, amp, e_bytes = DTYPES[dtype]
    state = (1 << int(n)) * (amp + e_bytes + amp)
    scratch = min(1 << int(n), build_rows(int(n))) * max(int(n), 1) * BUILD_BYTES_PER_ELEMENT
    return state + scratch


def max_affordable_n(free_bytes: int, dtype: str = DEFAULT_DTYPE, margin_bytes: int = 0) -> int:
    """Largest n whose estimate fits in free_bytes - margin_bytes (0 if none)."""
    n = 0
    while estimate_bytes(n + 1, dtype) <= int(free_bytes) - int(margin_bytes):
        n += 1
    return n


def initial_point(seed: int, reps: int) -> np.ndarray:
    """The qiskit-algorithms draw: uniform inside the ansatz bounds, beta in
    (0, 2pi) and gamma in (-2pi, 2pi) (unbounded -> +-2pi), from
    ``numpy.random.default_rng(seed)`` -- what ``algorithm_globals.random``
    is after ``algorithm_globals.random_seed = seed``.  Order: betas, gammas."""
    rng = np.random.default_rng(int(seed))
    lower = np.array([0.0] * reps + [-2 * np.pi] * reps)
    upper = np.array([2 * np.pi] * reps + [2 * np.pi] * reps)
    return np.asarray(rng.uniform(lower, upper), dtype=float)


def split_point(theta: Sequence[float], reps: int) -> tuple[list[float], list[float]]:
    """(gammas, betas) from a beta-first parameter vector."""
    theta = [float(t) for t in theta]
    return theta[reps:], theta[:reps]


# ---------------------------------------------------------------------------
# the energy vector
# ---------------------------------------------------------------------------


def bqm_arrays(bqm: dimod.BinaryQuadraticModel) -> tuple[list[Any], np.ndarray, np.ndarray, float]:
    """(variables, linear (n,), upper-triangular quadratic (n, n), offset) in
    ``list(bqm.variables)`` order, float64."""
    variables = list(bqm.variables)
    n = len(variables)
    pos = {v: i for i, v in enumerate(variables)}
    lin = np.zeros(n, dtype=np.float64)
    quad = np.zeros((n, n), dtype=np.float64)
    for v, b in bqm.linear.items():
        lin[pos[v]] = float(b)
    for (u, v), b in bqm.quadratic.items():  # keys may come back in either order
        i, j = pos[u], pos[v]
        quad[min(i, j), max(i, j)] += float(b)
    return variables, lin, quad, float(bqm.offset)


def energy_vector(bqm: dimod.BinaryQuadraticModel, *, device: Any, dtype: str = DEFAULT_DTYPE) -> Any:
    """E[k] = BQM energy of the assignment x_i = bit i of k, for all 2^n k,
    built in row-blocks (bits @ lin + rowwise bits Q bits).

    The block size is chosen from ``build_rows(n)`` rather than a fixed CHUNK:
    the scratch of one block is proportional to rows x n, so a fixed row count
    would make the build's peak grow with n and blow past the memory guard's
    figure (measured 332 MiB at n=20 against a 20 MiB estimate before this)."""
    _, rdtype = dtype_pair(dtype)
    variables, lin, quad, offset = bqm_arrays(bqm)
    n = len(variables)
    total = 1 << n
    lin_t = torch.as_tensor(lin, dtype=rdtype, device=device)
    quad_t = torch.as_tensor(quad, dtype=rdtype, device=device)
    shifts = torch.arange(n, device=device, dtype=torch.int64)
    out = torch.empty(total, dtype=rdtype, device=device)
    block = build_rows(n)
    for start in range(0, total, block):
        end = min(total, start + block)
        idx = torch.arange(start, end, device=device, dtype=torch.int64)
        bits = ((idx[:, None] >> shifts) & 1).to(rdtype)  # column i = x_i
        out[start:end] = offset + bits @ lin_t + ((bits @ quad_t) * bits).sum(1)
        del idx, bits
    return out


def bits_of_index(k: int, n: int) -> list[int]:
    return [(int(k) >> i) & 1 for i in range(n)]


# ---------------------------------------------------------------------------
# the layers
# ---------------------------------------------------------------------------


def plus_state(n: int, *, device: Any, dtype: str = DEFAULT_DTYPE, out: Any = None) -> Any:
    """|+>^n as a flat 2^n vector (filled in place when ``out`` is given)."""
    cdtype, _ = dtype_pair(dtype)
    total = 1 << n
    amp = 1.0 / math.sqrt(total)
    if out is None:
        return torch.full((total,), amp, dtype=cdtype, device=device)
    out.fill_(amp)
    return out


def apply_cost(psi: Any, energies: Any, gamma: float) -> None:
    """psi <- exp(-i gamma E) psi, in place, chunked."""
    total = psi.shape[0]
    for start in range(0, total, CHUNK):
        end = min(total, start + CHUNK)
        # the angle in float64 (E itself may be float32: 24-bit energies are the
        # precision floor of the complex64 kernel, measured ~1e-7 relative on
        # power-of-two normalized models, the shape the compiler emits)
        angle = energies[start:end].to(torch.float64) * (-float(gamma))
        phase = torch.polar(torch.ones_like(angle), angle).to(psi.dtype)
        psi[start:end] *= phase
        del angle, phase


def apply_mixer(psi: Any, n: int, beta: float) -> None:
    """psi <- prod_k RX(2 beta)_k psi, in place; one half-size temporary.

    RX(2b) = [[cos b, -i sin b], [-i sin b, cos b]] on axis k of the (2,)*n view."""
    c = float(math.cos(beta))
    s = float(math.sin(beta))
    view = psi.view((2,) * n)
    for k in range(n):
        a = view.select(k, 0)
        b = view.select(k, 1)
        tmp = b * (-1j * s)
        tmp.add_(a, alpha=c)  # new a = c*a - i s*b
        b.mul_(c).add_(a, alpha=-1j * s)  # new b = c*b - i s*a (old a)
        a.copy_(tmp)
        del tmp


def statevector(
    energies: Any,
    n: int,
    gammas: Sequence[float],
    betas: Sequence[float],
    *,
    dtype: str = DEFAULT_DTYPE,
    out: Any = None,
) -> Any:
    """The QAOA state for layer parameters (gammas[p], betas[p]); reuses ``out``."""
    psi = plus_state(n, device=energies.device, dtype=dtype, out=out)
    for gamma, beta in zip(gammas, betas):
        apply_cost(psi, energies, gamma)
        apply_mixer(psi, n, beta)
    return psi


def expectation(psi: Any, energies: Any) -> float:
    """<E> = sum |psi|^2 E, accumulated in float64, chunked."""
    total = psi.shape[0]
    acc = torch.zeros((), dtype=torch.float64, device=psi.device)
    for start in range(0, total, CHUNK):
        end = min(total, start + CHUNK)
        block = psi[start:end]
        prob = (block.real * block.real + block.imag * block.imag).to(torch.float64)
        acc += (prob * energies[start:end].to(torch.float64)).sum()
        del block, prob
    return float(acc)


def probabilities_chunks(psi: Any):
    """Yield (start, end, |psi[start:end]|^2 as float64) without a 2^n temporary."""
    total = psi.shape[0]
    for start in range(0, total, CHUNK):
        end = min(total, start + CHUNK)
        block = psi[start:end]
        yield start, end, (block.real * block.real + block.imag * block.imag).to(torch.float64)


def sample_counts(psi: Any, shots: int, generator: Any) -> dict[int, int]:
    """``shots`` draws from |psi|^2 -> {flat index: occurrences}, two-level:
    chunk sums first, then a float64 cumsum + searchsorted inside each drawn chunk
    (no 2^n cumsum, no 2^n bincount)."""
    device = psi.device
    sums = []
    for _start, _end, prob in probabilities_chunks(psi):
        sums.append(prob.sum())
    chunk_sums = torch.stack(sums)  # (n_chunks,)
    total_mass = float(chunk_sums.sum())
    u = torch.rand(int(shots), generator=generator, device=device, dtype=torch.float64) * total_mass
    chunk_cdf = torch.cumsum(chunk_sums, 0)
    chunk_cdf[-1] = max(total_mass, float(chunk_cdf[-1]))
    which = torch.searchsorted(chunk_cdf, u).clamp_(0, chunk_cdf.shape[0] - 1)
    counts: dict[int, int] = {}
    for c in torch.unique(which).tolist():
        c = int(c)
        start = c * CHUNK
        end = min(psi.shape[0], start + CHUNK)
        block = psi[start:end]
        prob = (block.real * block.real + block.imag * block.imag).to(torch.float64)
        cdf = torch.cumsum(prob, 0)
        base = float(chunk_cdf[c - 1]) if c > 0 else 0.0
        local_u = u[which == c] - base
        idx = torch.searchsorted(cdf, local_u).clamp_(0, cdf.shape[0] - 1)
        values, occ = torch.unique(idx, return_counts=True)
        for v, o in zip(values.tolist(), occ.tolist()):
            counts[start + int(v)] = counts.get(start + int(v), 0) + int(o)
        del block, prob, cdf, local_u, idx
    return counts


__all__ = [
    "CHUNK",
    "DEFAULT_DTYPE",
    "DTYPES",
    "apply_cost",
    "apply_mixer",
    "bits_of_index",
    "bqm_arrays",
    "dtype_pair",
    "energy_vector",
    "estimate_bytes",
    "expectation",
    "initial_point",
    "max_affordable_n",
    "plus_state",
    "sample_counts",
    "split_point",
    "statevector",
]
