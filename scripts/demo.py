"""httpx sales demo / smoke test (SPEC sections 2, 9, 12-5).

    python scripts/demo.py                       # boots QOPT in-process, no key needed
    python scripts/demo.py --base-url http://127.0.0.1:8000 --api-key qopt_sk_...

Submits one canned problem per template (bundled demo data, seed 42, offline
safe), polls each job, and prints the solution, the classical baseline, the
gap, the certificate and the exact classical reference.  Exit code 1 if any job fails.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import socket
import sys
import tempfile
import threading
import time
from typing import Any, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import httpx  # noqa: E402

SEED = 42
TIME_LIMIT_S = 30
POLL_S = 0.2
TERMINAL = ("succeeded", "failed", "cancelled")

#: ``problem_text`` is required alongside ``data`` (SPEC section 5) and must
#: state the direction; each sentence here matches its template's own sense,
#: so the pipeline's objective check passes.
OBJECTIVE_TEXT: dict[str, str] = {
    "tsp": "Minimize the total distance of a round trip that visits every city once.",
    "knapsack": "Maximize the total value of the items packed without exceeding the capacity.",
    "maxcut": "Maximize the total weight of the edges cut between the two groups.",
    "portfolio": "Maximize the risk-adjusted return of the selected assets.",
    "scheduling": "Minimize the number of conflicting task assignments across the slots.",
}


# ---------------------------------------------------------------------------
# in-process server
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class InProcessServer:
    """uvicorn in a daemon thread on a free port with a temporary DB."""

    def __init__(self) -> None:
        if sys.platform == "win32":
            policy = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
            if policy is not None:
                asyncio.set_event_loop_policy(policy())
        import uvicorn

        from app.config import Settings
        from app.main import create_app

        os.environ.pop("ANTHROPIC_API_KEY", None)  # the demo is offline by construction
        self.tmpdir = tempfile.mkdtemp(prefix="qopt-demo-")
        self.settings = Settings(
            _env_file=None,
            anthropic_api_key=None,
            db_path=os.path.join(self.tmpdir, "demo.db"),
            worker_concurrency=2,
            default_time_limit_s=TIME_LIMIT_S,
            log_level="WARNING",
        )
        self.app = create_app(self.settings)
        self.port = _free_port()
        config = uvicorn.Config(
            self.app, host="127.0.0.1", port=self.port, log_level="warning", loop="asyncio"
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, name="qopt-demo-server", daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "InProcessServer":
        self.thread.start()
        deadline = time.monotonic() + 30
        while not self.server.started:
            if not self.thread.is_alive():
                raise RuntimeError("the in-process server exited before starting")
            if time.monotonic() > deadline:
                raise RuntimeError("the in-process server did not start within 30 s")
            time.sleep(0.05)
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=60)

    @property
    def api_key(self) -> str:
        key = getattr(self.app.state, "demo_api_key", None)
        if not key:
            raise RuntimeError("the lifespan did not seed a demo tenant")
        return str(key)


# ---------------------------------------------------------------------------
# the demo
# ---------------------------------------------------------------------------


def _fmt(x: Any) -> str:
    if isinstance(x, bool) or x is None:
        return str(x)
    if isinstance(x, (int, float)):
        return f"{x:g}" if isinstance(x, int) or float(x).is_integer() else f"{x:.4g}"
    return str(x)


def _domain_line(problem_type: str, domain: dict[str, Any]) -> str:
    if problem_type == "tsp":
        return "tour: " + " -> ".join(map(str, domain.get("tour", [])))
    if problem_type == "knapsack":
        return "selected: " + ", ".join(map(str, domain.get("selected", [])))
    if problem_type == "maxcut":
        keys = [k for k in domain if isinstance(domain.get(k), list)]
        return "; ".join(f"{k}: {', '.join(map(str, domain[k]))}" for k in keys[:2]) or str(domain)
    if problem_type == "portfolio":
        keys = [k for k in domain if isinstance(domain.get(k), list)]
        return "; ".join(f"{k}: {', '.join(map(str, domain[k]))}" for k in keys[:1]) or str(domain)
    if problem_type == "scheduling":
        for key in ("assignment", "schedule", "assignments"):
            if isinstance(domain.get(key), dict):
                return key + ": " + ", ".join(f"{t}->{s}" for t, s in domain[key].items())
        return str(domain)
    return str(domain)


def run_demo(base_url: str, api_key: str) -> int:
    from app.templates.registry import TEMPLATE_IDS, get_demo_data

    headers = {"X-API-Key": api_key}
    failures = 0
    with httpx.Client(base_url=base_url, headers=headers, timeout=60.0) as client:
        health = client.get("/healthz").json()
        print(f"QOPT {health.get('version')} at {base_url} - mode: {health.get('mode')}")
        print()
        jobs: list[tuple[str, str]] = []
        for problem_type in TEMPLATE_IDS:
            payload = {
                "problem_type": problem_type,
                "problem_text": OBJECTIVE_TEXT[problem_type],
                "data": get_demo_data(problem_type),
                "options": {"seed": SEED, "time_limit_s": TIME_LIMIT_S, "llm": "offline"},
            }
            r = client.post("/v1/jobs", json=payload)
            if r.status_code != 202:
                print(f"[{problem_type}] submit failed: {r.status_code} {r.text}")
                failures += 1
                continue
            jobs.append((problem_type, r.json()["job_id"]))

        for problem_type, job_id in jobs:
            t0 = time.monotonic()
            status: dict[str, Any] = {}
            while True:
                status = client.get(f"/v1/jobs/{job_id}").json()
                if status.get("status") in TERMINAL:
                    break
                if time.monotonic() - t0 > 300:
                    print(f"[{problem_type}] timed out waiting for job {job_id}")
                    break
                time.sleep(POLL_S)
            result = client.get(f"/v1/jobs/{job_id}/result").json()
            print(f"== {problem_type}  (job {job_id[:8]}, {status.get('status')}, "
                  f"{time.monotonic() - t0:.1f}s)")
            if result.get("status") != "succeeded":
                failures += 1
                print(f"   FAILED: {result.get('error')}")
                print()
                continue
            sol, q, solver = result["solution"], result["quality"], result["solver"]
            print("   " + _domain_line(problem_type, sol.get("domain") or {}))
            print(f"   objective: {_fmt(result['objective_value'])}   feasible: {sol['feasible']}"
                  f"   source: {sol['source']}   produced by: {sol.get('produced_by') or '-'}")
            print(f"   solver: {solver['backend']} ({solver['n_binary_vars']} binary vars, "
                  f"{solver['wall_ms']} ms, mode {solver['mode']})")
            print(f"   baseline: {q.get('baseline_method')} = {_fmt(q.get('baseline_objective'))}"
                  f"   gap vs baseline: {_fmt(q.get('gap_vs_baseline'))}"
                  f"   certificate: {q.get('certificate')}")
            ref = q.get("reference") or {}
            gap = q.get("solver_gap_vs_exact_pct")
            print(f"   exact reference: {_fmt(ref.get('objective'))} ({ref.get('method') or '-'}, "
                  f"{ref.get('status')})   QUBO path: {_fmt(q.get('solver_objective'))}"
                  + (f" (+{gap:.2f}% worse)" if isinstance(gap, (int, float)) and gap > 0 else ""))
            if result.get("warnings"):
                print(f"   warnings: {len(result['warnings'])}")
            # each result's own caveat: the methods that ran in THAT job, and its producer
            print(f"   caveat: {(result.get('explanation') or {}).get('caveat') or '-'}")
            print()
    print(f"{len(jobs) - failures} of {len(jobs)} problems solved; none ran on quantum hardware "
          "(each caveat above names the methods that ran in its job).")
    return 1 if failures else 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="QOPT offline demo: one canned problem per template.")
    parser.add_argument("--base-url", default=None, help="running server (default: boot in-process)")
    parser.add_argument("--api-key", default=None, help="X-API-Key for --base-url")
    args = parser.parse_args(argv)
    if args.base_url:
        if not args.api_key:
            parser.error("--api-key is required with --base-url")
        return run_demo(args.base_url.rstrip("/"), args.api_key)
    with InProcessServer() as server:
        return run_demo(server.base_url, server.api_key)


if __name__ == "__main__":
    sys.exit(main())
