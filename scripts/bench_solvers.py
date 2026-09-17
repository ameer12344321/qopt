"""Benchmark harness (SPEC section 7.2): one compiled QUBO -> every backend this machine
supports, seed 42, an EQUAL wall-clock budget per backend.

    python scripts/bench_solvers.py                      # sizes 12,18,24,30,100,500,2000; 60 s each
    python scripts/bench_solvers.py --sizes 12,18 --budget 20 --out docs/benchmarks

The instance at every size is a max-cut model on a seeded random graph (about 3 edges per
node, integer weights 1..10) built as IR and pushed through the real compiler, so every backend
sees the SAME compiled BQM the product would solve.  Per backend the report shows the best
energy, the gap to the exact optimum (n <= 18) or to the best energy any backend found, wall
time, device and the GPU queue wait.  A backend whose cap or memory guard refuses the size is
reported as refused, with its message.

Honesty rules baked in (docs/QUANTUM_HONESTY.md): the classical tabu baseline is printed beside
every GPU row (row order exact, annealer, pt, sb, sqa, tabu, qaoa puts tabu between the GPU
heuristic rows and qaoa); no speedup claim is made anywhere; if tabu beats pt, sb or sqa on some
size, the table says so.  pt is the GPU-CLASSICAL row (parallel tempering: classical class, GPU
device), so the table also compares each GPU quantum-inspired row (sb, sqa) with pt: same chip,
same budget, no quantum lineage -- the comparison that isolates the algorithm from the hardware.
If pt does not beat the annealer, or sb/sqa do not beat pt, the sentences say so.

Outputs: <out>/bench_solvers.csv and <out>/bench_solvers.md (plus statevector_memory.png when
matplotlib is installed; otherwise the memory table is rendered as text).
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import importlib.util
import json
import os
import platform
import random
import sys
import time
from typing import Any, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.compiler import compile_ir  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.errors import QoptError  # noqa: E402
from app.ir.model import (  # noqa: E402
    IR,
    DecodeSpec,
    LinearTerm,
    Objective,
    Provenance,
    QuadraticTerm,
    Variable,
)
from app.ir.validate import MAX_VARIABLES, validate_ir  # noqa: E402
from app.solvers import SOLVERS, SolveParams, choose_solver  # noqa: E402
from app.solvers import _gpu  # noqa: E402
from app.solvers import _qaoa_kernel as kernel  # noqa: E402

DEFAULT_SIZES = (12, 18, 24, 30, 100, 500, 2000)
DEFAULT_BUDGET_S = 60.0
DEFAULT_SEED = 42
#: tabu sits between the GPU heuristic rows and qaoa on purpose (never a GPU row
#: without it beside); pt, the GPU-classical row, leads the GPU rows
ROW_ORDER = ("exact", "annealer", "pt", "sb", "sqa", "tabu", "qaoa")
#: The GPU heuristic rows, in the order their honesty sentences are printed.
GPU_HEURISTIC_ROWS = ("pt", "sb", "sqa")
#: The GPU quantum-inspired rows, each compared with the GPU-classical row pt.
GPU_QUANTUM_INSPIRED_ROWS = ("sb", "sqa")
EXACT_CAP = 18
CSV_FIELDS = [
    "n", "backend", "solver_class", "device", "gpu_name", "status", "best_energy", "objective_cut",
    "reference_energy", "reference_kind", "gap", "gap_pct", "wall_ms", "gpu_queue_wait_ms",
    "budget_s", "seed", "params", "message",
]


# ---------------------------------------------------------------------------
# the instance: max-cut IR -> real compiler -> one BQM for every backend
# ---------------------------------------------------------------------------


def maxcut_ir(n: int, seed: int) -> IR:
    """A seeded random graph (about 3 edges per node, integer weights 1..10) as the
    same IR the maxcut template builds: maximize sum w (x_u + x_v - 2 x_u x_v)."""
    rng = random.Random(seed * 1000 + n)
    edges: dict[tuple[int, int], int] = {}
    target = max(n - 1, (3 * n) // 2)
    # a spanning path first so the graph is connected, then random extra edges
    for i in range(n - 1):
        edges[(i, i + 1)] = rng.randint(1, 10)
    while len(edges) < target:
        u, v = rng.randrange(n), rng.randrange(n)
        if u == v:
            continue
        key = (min(u, v), max(u, v))
        if key not in edges:
            edges[key] = rng.randint(1, 10)
    lin = [0] * n
    quad: dict[tuple[int, int], int] = {}
    for (u, v), w in edges.items():
        lin[u] += w
        lin[v] += w
        quad[(u, v)] = quad.get((u, v), 0) - 2 * w
    variables = [Variable(name=f"x_{i}", meaning=f"node n{i} is on side B") for i in range(n)]
    ir = IR(
        problem_type="maxcut",
        sense="maximize",
        variables=variables,
        objective=Objective(
            linear=[LinearTerm(var=f"x_{i}", coef=float(lin[i])) for i in range(n) if lin[i]],
            quadratic=[
                QuadraticTerm(var_a=f"x_{a}", var_b=f"x_{b}", coef=float(c))
                for (a, b), c in sorted(quad.items())
                if c
            ],
        ),
        constraints=[],
        decode_spec=DecodeSpec(
            shape="partition",
            labels={"nodes": [f"n{i}" for i in range(n)], "var_name": "x_{node_index}", "sides": {"0": "A", "1": "B"}},
        ),
        assumptions=["benchmark instance: seeded random graph, integer weights 1..10"],
        provenance=Provenance(source="template"),
    )
    return ir


class _LiftedVariableCap:
    """The IR semantic lint (app/ir/validate.py, MAX_VARIABLES = 256) guards the
    public LLM/generic formulation path and is re-run by the compiler.  It is not a
    compiler limit, so for the benchmark's larger sizes the harness lifts THAT ONE
    cap while validating and compiling; every other lint, the sense normalization,
    the penalty math, the normalization and the verification pass run unchanged.
    Stated in the report: those sizes could not be submitted via POST /v1/jobs."""

    def __enter__(self):
        import app.ir.validate as validate

        self._validate = validate
        self._old = validate.MAX_VARIABLES
        validate.MAX_VARIABLES = max(self._old, 10**7)
        return self

    def __exit__(self, *exc):
        self._validate.MAX_VARIABLES = self._old
        return False


def compile_instance(n: int, seed: int):
    ir = maxcut_ir(n, seed)
    t0 = time.perf_counter()
    with _LiftedVariableCap():
        ir = validate_ir(ir)
        compiled = compile_ir(ir, settings=get_settings(), max_vars=None)
    return compiled, int((time.perf_counter() - t0) * 1000)


# ---------------------------------------------------------------------------
# one backend, one size
# ---------------------------------------------------------------------------


def _params_summary(used: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "num_reads", "num_restarts", "num_replicas", "num_steps", "num_sweeps", "num_temps", "num_chains",
        "swap_interval", "swap_acceptance_mean", "polish_converged", "variant", "shots", "reps",
        "cost_function_evals", "kernel", "dtype", "budget_capped", "ms_per_read_estimate",
        "ms_per_step_estimate", "ms_per_sweep_estimate", "ms_per_evaluation", "memory_estimate_bytes",
        "states_enumerated",
    )
    return {k: used[k] for k in keys if k in used}


def run_backend(name: str, compiled: Any, *, budget_s: float, seed: int) -> dict[str, Any]:
    n = int(compiled.n_binary_vars)
    backend = SOLVERS[name]
    row: dict[str, Any] = {
        "n": n, "backend": name, "solver_class": backend.solver_class, "device": backend.device,
        "gpu_name": None, "status": "ok", "best_energy": None, "objective_cut": None,
        "wall_ms": None, "gpu_queue_wait_ms": None, "budget_s": budget_s, "seed": seed,
        "params": "", "message": "",
    }
    try:
        choose_solver(n, name)  # every backend that accepts a model this size
    except QoptError as exc:
        row.update({"status": f"refused:{exc.error_code}", "message": exc.detail})
        return row
    try:
        res = backend.solve(
            compiled.bqm,
            SolveParams(seed=seed, time_limit_s=budget_s, job_id=f"bench-{name}-{n}", constrained=False),
        )
    except QoptError as exc:
        row.update({"status": f"failed:{exc.error_code}", "message": exc.detail})
        wall = (exc.details or {}).get("wall_ms")
        if isinstance(wall, int):
            row["wall_ms"] = wall
        return row
    cut = -(float(res.best_energy) * float(compiled.norm_scale) + float(compiled.offset))
    row.update(
        {
            "device": res.device,
            "gpu_name": res.gpu_name,
            "best_energy": float(res.best_energy),
            "objective_cut": cut,
            "wall_ms": int(res.wall_ms),
            "gpu_queue_wait_ms": res.gpu_queue_wait_ms,
            "params": json.dumps(_params_summary(res.params_used), sort_keys=True),
            "message": "; ".join(res.warnings),
        }
    )
    return row


def bench_size(n: int, *, budget_s: float, seed: int, log) -> list[dict[str, Any]]:
    compiled, compile_ms = compile_instance(n, seed)
    assert int(compiled.n_binary_vars) == n, (compiled.n_binary_vars, n)
    log(f"n={n}: compiled in {compile_ms} ms ({len(compiled.bqm.quadratic)} couplings, norm_scale={compiled.norm_scale:g})")
    rows: list[dict[str, Any]] = []
    for name in ROW_ORDER:
        log(f"  {name:9s} ... ", end="")
        row = run_backend(name, compiled, budget_s=budget_s, seed=seed)
        rows.append(row)
        if row["status"] == "ok":
            log(f"energy {row['best_energy']:.6g} (cut {row['objective_cut']:.6g}) in {row['wall_ms']} ms on {row['device']}")
        else:
            log(f"{row['status']}: {row['message'][:110]}")
    # the reference: the exact optimum when exact ran, else the best energy any backend found
    exact = next((r for r in rows if r["backend"] == "exact" and r["status"] == "ok"), None)
    found = [r["best_energy"] for r in rows if r["status"] == "ok"]
    if exact is not None:
        reference, kind = float(exact["best_energy"]), "exact optimum"
    elif found:
        reference, kind = float(min(found)), "best found by any backend"
    else:
        reference, kind = None, "n/a"
    for r in rows:
        r["reference_energy"] = reference
        r["reference_kind"] = kind
        if r["status"] == "ok" and reference is not None:
            gap = float(r["best_energy"]) - reference
            r["gap"] = gap
            r["gap_pct"] = (100.0 * gap / abs(reference)) if abs(reference) > 1e-12 else None
        else:
            r["gap"] = None
            r["gap_pct"] = None
    return rows


# ---------------------------------------------------------------------------
# the statevector memory wall
# ---------------------------------------------------------------------------


def _human(num_bytes: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB"):
        if num_bytes < 1024 or unit == "PiB":
            return f"{num_bytes:.0f} {unit}" if unit == "B" else f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} PiB"


def memory_table(free_bytes: Optional[int], total_bytes: Optional[int]) -> list[dict[str, Any]]:
    rows = []
    for n in range(10, 41):
        amps64 = (1 << n) * 8
        amps128 = (1 << n) * 16
        guard = kernel.estimate_bytes(n, "complex64")
        fits = None
        if free_bytes is not None:
            fits = guard <= free_bytes - 128 * 2**20
        rows.append({"n": n, "statevector_c64": amps64, "statevector_c128": amps128, "guard_estimate_c64": guard, "fits_this_gpu": fits})
    return rows


def memory_text_chart(rows: list[dict[str, Any]]) -> str:
    lines = ["n    2^n x 8 B (complex64 statevector)   fits this GPU?", "---  ---------------------------------   --------------"]
    for r in rows:
        bar = "#" * max(1, (r["n"] - 9))
        fits = {True: "yes", False: "no", None: "n/a"}[r["fits_this_gpu"]]
        lines.append(f"{r['n']:<4d} {bar:<32s} {_human(r['statevector_c64']):>10s}   {fits}")
    return "\n".join(lines)


def memory_png(rows: list[dict[str, Any]], path: str, free_bytes: Optional[int], gpu: Optional[str]) -> bool:
    if importlib.util.find_spec("matplotlib") is None:
        return False
    import matplotlib  # noqa: E402

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    ns = [r["n"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(ns, [r["statevector_c64"] for r in rows], marker="o", label="statevector 2^n x 8 B (complex64)")
    ax.semilogy(ns, [r["guard_estimate_c64"] for r in rows], marker=".", label="memory guard estimate 2^n x 20 B")
    if free_bytes:
        ax.axhline(free_bytes, linestyle="--", label=f"free GPU memory ({_human(free_bytes)}; {gpu or 'GPU'})")
    ax.set_xlabel("n (binary variables = qubits)")
    ax.set_ylabel("bytes (log scale)")
    ax.set_title("QAOA statevector memory versus problem size: the scaling wall")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def _fmt(v: Any, digits: int = 6) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return str(v)


def render_markdown(
    all_rows: list[dict[str, Any]], *, sizes: list[int], budget_s: float, seed: int,
    env: dict[str, Any], mem_rows: list[dict[str, Any]], png_name: Optional[str],
) -> str:
    out: list[str] = []
    out.append("# Solver benchmark — one compiled QUBO, every backend, equal time budgets")
    out.append("")
    out.append(
        f"Generated {env['date']} by `scripts/bench_solvers.py` on {env['machine']} "
        f"(Python {env['python']}, torch {env['torch']}, GPU: {env['gpu'] or 'none'}, "
        f"free GPU memory at start: {env['gpu_free'] or 'n/a'}). Seed {seed}; "
        f"**{budget_s:g} s wall-clock budget per backend per size**; instance: max-cut on a seeded "
        "random graph (~3 edges per node, integer weights 1..10) built as IR and compiled by the "
        "real compiler, so every backend solved the **same compiled BQM**."
    )
    out.append("")
    out.append(
        "**Read this first.** These tables demonstrate that one QUBO is portable across classical "
        "(`exact`, `annealer`, `tabu` on the CPU; `pt` on the GPU), quantum-inspired (`sb`, `sqa`) and "
        "quantum-simulated (`qaoa`) backends and how each fares against the reference (the exact "
        "optimum where it exists, else the best energy any backend found) under the same budget, "
        "with the classical `tabu` and `annealer` rows beside every GPU row. They do **not** show, "
        "and QOPT does not claim, that quantum beats classical or that a GPU solver beats a CPU "
        "solver in general: `pt`, `sb`, `sqa` and `qaoa` are classical computations on a GPU. "
        "`pt` (parallel tempering) is the GPU-**classical** row: a classical Markov-chain heuristic "
        "with no quantum lineage, on the same chip and under the same budget as `sb` and `sqa`, so "
        "the `pt` vs `sb`/`sqa` sentences compare algorithms, not hardware. Each size ends with "
        "sentences per GPU heuristic row (`pt`, `sb`, `sqa`): against the best classical CPU row "
        "(whichever of `annealer`/`tabu` did better), then against the fixed `tabu` baseline row, "
        "and for `sb` and `sqa` against `pt`; where the CPU row or the classical GPU row wins, it "
        "says so. `gap` is the energy above the reference (0 = matched it); `objective_cut` is the "
        "cut weight decoded from the same energy. `mode` is `simulated` for every row "
        "(docs/QUANTUM_HONESTY.md)."
    )
    out.append("")
    big = [n for n in sizes if n > MAX_VARIABLES]
    if big:
        out.append(
            f"Sizes above {MAX_VARIABLES} variables ({', '.join(str(n) for n in big)}) exceed the IR "
            "semantic-lint cap of the public formulation path (`app/ir/validate.py`, `MAX_VARIABLES`); "
            "for those the harness lifts that one cap while validating and compiling — every other "
            "lint, the sense normalization, the penalty math, the normalization and the verification "
            "pass run unchanged — so they benchmark the solver layer on a genuinely compiler-built BQM "
            "that a customer could not submit through `POST /v1/jobs` today."
        )
        out.append("")
    for n in sizes:
        rows = [r for r in all_rows if r["n"] == n]
        if not rows:
            continue
        ref = rows[0]["reference_energy"]
        out.append(f"## n = {n} binary variables")
        out.append("")
        out.append(f"Reference: {_fmt(ref)} ({rows[0]['reference_kind']}).")
        out.append("")
        out.append("| backend | class | device | status | best energy | cut weight | gap | gap % | wall ms | GPU queue wait ms | sized to |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            sized = ""
            if r["params"]:
                p = json.loads(r["params"])
                bits = []
                for k in ("num_reads", "num_restarts", "num_replicas", "num_temps", "num_steps", "num_sweeps", "shots", "cost_function_evals", "kernel", "states_enumerated"):
                    if k in p:
                        bits.append(f"{k}={p[k]}")
                if p.get("budget_capped"):
                    bits.append("budget-capped")
                sized = ", ".join(bits)
            status = r["status"] if r["status"] == "ok" else f"{r['status']} — {r['message']}"
            out.append(
                f"| `{r['backend']}` | {r['solver_class']} | {r['device']} | {status} | {_fmt(r['best_energy'])} | "
                f"{_fmt(r['objective_cut'])} | {_fmt(r['gap'])} | {_fmt(r['gap_pct'], 3)} | {_fmt(r['wall_ms'])} | "
                f"{_fmt(r['gpu_queue_wait_ms'])} | {sized} |"
            )
        # the honesty sentences for the size: each GPU heuristic row (pt, sb, sqa) against
        # the BEST classical CPU row (annealer or tabu), then the fixed tabu baseline row,
        # then (sb, sqa) against the GPU-classical row pt
        ok = {r["backend"]: r for r in rows if r["status"] == "ok"}
        cpu_rows = [ok[k] for k in ("annealer", "tabu") if k in ok]
        for g in GPU_HEURISTIC_ROWS:
            if not (cpu_rows and g in ok):
                continue
            s = ok[g]
            best_cpu = min(cpu_rows, key=lambda r: r["best_energy"])
            if s["best_energy"] < best_cpu["best_energy"] - 1e-9:
                verdict = f"{g} found a lower energy than the best classical CPU row (`{best_cpu['backend']}`)"
            elif best_cpu["best_energy"] < s["best_energy"] - 1e-9:
                verdict = f"**the classical `{best_cpu['backend']}` beat {g} on this size** (lower energy)"
            else:
                verdict = f"{g} and the best classical CPU row (`{best_cpu['backend']}`) found the same best energy"
            out.append("")
            out.append(
                f"{g} vs classical CPU: {verdict}; wall {best_cpu['wall_ms']} ms (`{best_cpu['backend']}`) vs "
                f"{s['wall_ms']} ms (`{g}`) under the same {budget_s:g} s budget. No speedup claim follows from this."
            )
            if "tabu" in ok:
                t = ok["tabu"]
                if s["best_energy"] < t["best_energy"] - 1e-9:
                    tv = f"{g} found a lower energy than the tabu baseline row"
                elif t["best_energy"] < s["best_energy"] - 1e-9:
                    tv = f"**tabu beat {g} on this size** (lower energy)"
                else:
                    tv = f"tabu and {g} found the same best energy"
                out.append(f"tabu vs {g}: {tv}; wall {t['wall_ms']} ms vs {s['wall_ms']} ms.")
            if g in GPU_QUANTUM_INSPIRED_ROWS and "pt" in ok:
                c = ok["pt"]
                if s["best_energy"] < c["best_energy"] - 1e-9:
                    cv = f"{g} (quantum-inspired) found a lower energy than pt, the classical row on the same GPU"
                elif c["best_energy"] < s["best_energy"] - 1e-9:
                    cv = f"**the classical GPU row pt beat {g} on this size** (lower energy)"
                else:
                    cv = f"pt (classical) and {g} (quantum-inspired) found the same best energy on the same GPU"
                out.append(
                    f"pt vs {g}: {cv}; wall {c['wall_ms']} ms (`pt`) vs {s['wall_ms']} ms (`{g}`). "
                    "Same chip, same budget: this compares the algorithms, and still claims no speedup."
                )
        out.append("")
    out.append("## Statevector memory versus n — the scaling wall")
    out.append("")
    out.append(
        "QAOA statevector simulation stores 2ⁿ complex amplitudes (8 B each in complex64). The memory "
        "guard's estimate adds the energy vector and one workspace copy (2ⁿ × 20 B) and refuses any "
        "model that does not fit the free GPU memory, naming the GB figure and the largest n the card "
        "affords. The table is the reason QAOA is a readiness path and not a solver, on any device."
    )
    out.append("")
    if png_name:
        out.append(f"![statevector memory vs n]({png_name})")
        out.append("")
    out.append("| n | 2ⁿ × 8 B (complex64) | 2ⁿ × 16 B (complex128) | guard estimate 2ⁿ × 20 B | fits this GPU? |")
    out.append("|---|---|---|---|---|")
    for r in mem_rows:
        fits = {True: "yes", False: "no", None: "n/a"}[r["fits_this_gpu"]]
        out.append(f"| {r['n']} | {_human(r['statevector_c64'])} | {_human(r['statevector_c128'])} | {_human(r['guard_estimate_c64'])} | {fits} |")
    out.append("")
    out.append("```text")
    out.append(memory_text_chart(mem_rows))
    out.append("```")
    out.append("")
    out.append("## Environment")
    out.append("")
    for k, v in env.items():
        out.append(f"- {k}: {v}")
    out.append("")
    return "\n".join(out)


def environment() -> dict[str, Any]:
    info = _gpu.cuda_mem_info()
    return {
        "date": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "machine": f"{platform.node()} ({platform.system()} {platform.release()}, {platform.machine()})",
        "python": platform.python_version(),
        "torch": _gpu.TORCH_VERSION,
        "cuda_runtime": getattr(getattr(_gpu.torch, "version", None), "cuda", None) if _gpu.torch is not None else None,
        "gpu": _gpu.gpu_name(),
        "gpu_total": _human(info[1]) if info else None,
        "gpu_free": _human(info[0]) if info else None,
        "gpu_free_bytes": info[0] if info else None,
        "device_at_import": _gpu.DEVICE_AT_IMPORT,
        "qaoa_max_n_this_gpu_complex64": kernel.max_affordable_n(info[0], "complex64", 128 * 2**20) if info else None,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", default=",".join(str(s) for s in DEFAULT_SIZES))
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET_S, help="wall-clock budget per backend per size (s)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=os.path.join(ROOT, "docs", "benchmarks"))
    args = parser.parse_args(argv)
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    os.makedirs(args.out, exist_ok=True)

    def log(msg: str, end: str = "\n") -> None:
        print(msg, end=end, flush=True)

    env = environment()
    log(f"bench_solvers: sizes={sizes} budget={args.budget:g}s seed={args.seed} gpu={env['gpu']} torch={env['torch']}")
    all_rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for n in sizes:
        all_rows.extend(bench_size(n, budget_s=args.budget, seed=args.seed, log=log))
    log(f"total wall {time.perf_counter() - t_start:.1f} s")

    csv_path = os.path.join(args.out, "bench_solvers.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in all_rows:
            writer.writerow({k: r.get(k) for k in CSV_FIELDS})

    mem_rows = memory_table(env["gpu_free_bytes"], None)
    png_name: Optional[str] = "statevector_memory.png"
    if not memory_png(mem_rows, os.path.join(args.out, png_name), env["gpu_free_bytes"], env["gpu"]):
        png_name = None
    md = render_markdown(all_rows, sizes=sizes, budget_s=args.budget, seed=args.seed, env=env, mem_rows=mem_rows, png_name=png_name)
    md_path = os.path.join(args.out, "bench_solvers.md")
    with open(md_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(md)
    log(f"wrote {csv_path}\nwrote {md_path}" + (f"\nwrote {os.path.join(args.out, png_name)}" if png_name else "\n(matplotlib not installed: memory chart rendered as text)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
