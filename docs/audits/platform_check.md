# QOPT platform & ship-gate check


> **Superseded on one point (2026-09-08): plans/tiers were removed.** This report is a dated
> record and its findings are kept verbatim. Since it was written, the tier table, `TierLimits`,
> `Settings.tier()`, `deps.tier_of()`, the `tenants.tier` column, `SolverBackend.tier_required`
> and the `tier_required` catalog field were deleted: every API key now gets every solver,
> template, the LLM path and the artifacts endpoint, and the only limits left are the
> deployment-wide guards in `docs/SPEC.md` § 8.3. Wherever this report verifies per-plan
> behaviour, read it as history, not as the current contract.

> **Latest re-check: 2026-09-07 - GPU solver release - verdict SHIP (12/12 PASS).** See the dated section
> at the end of this file (after Appendix B); the 2026-09-03 audit below is retained unchanged.

Agent: platform-checker · Machine: Windows 11 Home Single Language 10.0.26200 ·
Root: `C:\Users\MIMOS PROJECT\QOPT` (note the space — every command below quotes it) ·
Authoritative suite run: **2026-09-03T06:16:07Z** (check 6a; three runs are recorded because other
verifier agents are editing the suite while this audit runs, so the drift is shown rather than
smoothed over).  Product code changed under the audit once: defect P-1 was found and fixed at 06:15Z
and the fix re-verified here.

## Summary table

| # | Check | Result |
|---|---|---|
| 1 | Interpreter is 3.10.8 and the project interpreter | **PASS** |
| 2 | 3.10 syntax: compileall clean, no 3.11+ features | **PASS** |
| 3 | No new dependencies; requirements.txt pins == pip freeze | **PASS** |
| 4 | Windows safety: no ProcessPool/multiprocessing, no POSIX paths, loop policy, WAL + busy_timeout | **PASS** |
| 5 | Cold boot: demo key printed once, mode offline, /readyz 200, second boot silent | **PASS** |
| 6a | pytest -q offline, key scrubbed, no socket to api.anthropic.com | **FAIL** — 2 failed, 1658 passed in 126.6 s at 06:16:07Z. Both remaining failures are in verifier-owned suites under active authoring (an XPASS(strict) marker and a metering expectation); neither traces to product code. The one product defect found, P-1, was fixed during the audit and re-verified |
| 6b | python scripts\demo.py prints five solved problems with baselines and gaps | **PASS** |
| 7 | Restart safety: mid-run job re-queued with attempts+1 and completes; past-guard job fails INTERNAL | **PASS** |
| 8 | Path with space: ship gate from the project root and from another cwd via the absolute quoted path | **PASS** |
| — | docs/OPERATIONS.md (SPEC section 10 deliverable) | **NOT TESTED** — the file does not exist yet; docs-writer runs after this audit |

**P-1, the one product defect this audit found** (`app/errors.py` clobbering the RFC7807 `status` member on all three 409 responses), was **fixed and re-verified during the audit** — see check 6a. No product-code defect is outstanding.

---

## 1. Interpreter — PASS

```
$ python --version
Python 3.10.8

$ python -c "import sys; print(sys.executable)"
C:\Users\ameer\AppData\Local\Programs\Python\Python310\python.exe

$ where python
C:\Users\ameer\AppData\Local\Programs\Python\Python310\python.exe    <- first on PATH, the one used
C:\Users\ameer\AppData\Local\Microsoft\WindowsApps\python.exe
C:\Users\ameer\AppData\Local\Programs\Python\Python314\python.exe
```

3.10.8 exactly, as the SPEC header requires, and it is first on PATH. There is no venv: the project
runs against the user-level Python 3.10 install, which is where every pinned dependency lives
(confirmed in check 3, where each third-party module resolved into the site-packages of this same
interpreter). A 3.14 interpreter is also on the box and `py` resolves to it, so `python` must always
be used. `run.py:23-24` guards this at runtime, printing a warning to stderr when
`sys.version_info[:2] != (3, 10)`.

## 2. Python 3.10 syntax — PASS

```
$ python -m compileall -q app scripts tests run.py
(no output)
exit=0
```

Every module byte-compiles under 3.10.8, so nothing in the tree uses post-3.10 grammar.

3.11+ feature grep across `app/ scripts/ tests/ run.py`, one `grep -rnE` per pattern:

| Pattern | Hits |
|---|---|
| `typing.Self`, `from typing import ... Self` | none |
| `except*` (exception groups) | none |
| `tomllib` | none |
| `from typing import ... Required`, `NotRequired` | none |
| `asyncio.TaskGroup`, `TaskGroup` | none |
| `datetime.UTC`, `from datetime import ... UTC` | none |
| `StrEnum` | none |

Clean on all eight. Three false positives from a first, broader grep are recorded so a later reader
does not re-flag them: `UTC` occurs only in docstrings/messages and as `datetime.now(timezone.utc)`
(`app/store/db.py:28`, `app/store/jobs.py:402`) — the 3.10-correct spelling, not `datetime.UTC`;
`Self` occurs only inside the word "Self-loops" (`app/templates/maxcut.py:11`); `match` occurs only
as a regex-result variable (`app/llm/explainer.py:107,118`), never as a `match` statement. The one
`typing_extensions` import (`app/ir/model.py:21`) is `Annotated`, which is 3.10-native and comes
from a pinned distribution regardless.

## 3. No new dependencies — PASS

Top-level imports were collected by AST-walking every `.py` under `app/`, `scripts/`, `tests/` and
`run.py` (49 distinct roots), then mapped to distributions with `importlib.metadata`:

* **stdlib (37):** `__future__ abc argparse asyncio base64 concurrent contextlib contextvars copy
  csv dataclasses datetime fractions functools hashlib importlib io itertools json logging math os
  pathlib random re secrets socket sqlite3 subprocess sys tempfile threading time traceback types
  typing uuid`
* **project:** `app`
* **third-party (17), each present in `pip freeze` on this machine and each named by the SPEC
  header stack:** `anthropic fastapi starlette uvicorn pydantic pydantic_settings typing_extensions
  httpx numpy dimod dwave.samplers dwave.preprocessing qiskit qiskit_aer qiskit_algorithms
  qiskit_optimization pytest`

Each third-party module was imported and its `__file__` confirmed to sit under this interpreter
site-packages directory, so nothing resolves to a stray checkout. **No import needs anything outside
the installed stack, and this audit installed nothing.** `scipy` is not imported directly by
first-party code (it arrives transitively through the pinned stack) but is pinned all the same.

Mandated pin equality, `requirements.txt` vs `python -m pip freeze`:

```
fastapi                req=0.141.1   installed=0.141.1   OK
uvicorn                req=0.52.1    installed=0.52.1    OK
pydantic               req=2.11.7    installed=2.11.7    OK
pydantic-settings      req=2.10.1    installed=2.10.1    OK
anthropic              req=0.124.0   installed=0.124.0   OK
numpy                  req=2.2.6     installed=2.2.6     OK
scipy                  req=1.15.3    installed=1.15.3    OK
qiskit                 req=1.4.6     installed=1.4.6     OK
qiskit-aer             req=0.17.2    installed=0.17.2    OK
qiskit-optimization    req=0.7.0     installed=0.7.0     OK
qiskit-algorithms      req=0.4.0     installed=0.4.0     OK
dimod                  req=0.12.22   installed=0.12.22   OK
dwave-samplers         req=1.8.0     installed=1.8.0     OK
httpx                  req=0.28.1    installed=0.28.1    OK
pytest                 req=9.1.1     installed=9.1.1     OK
all mandated pins match: True
```

All 15 match exactly. Stronger: **all 47 pins in `requirements.txt`**, transitive ones included,
match `pip freeze` exactly (`mismatches: none`), and the versions agree with the SPEC header stack
(fastapi 0.141, pydantic 2.11, anthropic 0.124, numpy 2.2, scipy 1.15, qiskit 1.4.6, aer 0.17,
optimization 0.7, algorithms 0.4, dimod 0.12, dwave-samplers 1.8).

Recorded for reproducibility, not a defect: the environment is a large machine-wide install (about
260 distributions, appendix A) that also holds torch, pennylane, openjij, celery and more. QOPT
imports none of them, but a clean-room install from `requirements.txt` alone has therefore not been
proven by this audit — only that nothing QOPT imports is missing or version-mismatched here. There
is no `.env` in the root (only `.env.example`), so no ambient settings leaked into the runs below.

## 4. Windows safety — PASS

```
$ grep -rnE "ProcessPoolExecutor|multiprocessing" app --include=*.py
app/services/worker.py:7:* No ProcessPoolExecutor, no multiprocessing (Windows spawn/pickling risk).
```

The only hit is the docstring line asserting the ban; there is no executable use anywhere in `app/`.
The worker is `ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="qopt-pipeline")`
(`app/services/worker.py:59`) driven by asyncio consumer tasks, exactly as SPEC section 10 requires.

POSIX-path grep over `app scripts tests run.py` for quoted literals beginning `/tmp`, `/var`,
`/usr`, `/home`, `/etc` or `/opt`: **no hits.** Paths are composed with `os.path.join` and
`tempfile.mkdtemp` (`scripts/demo.py:60,64`); the default `db_path` is the relative `./qopt.db`
(`app/config.py:99`).

Asyncio policy — `run.py:14-22`, executed first in `main()`:

```python
def _windows_loop_policy() -> None:
    if sys.platform == "win32":
        policy = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
        if policy is not None:
            asyncio.set_event_loop_policy(policy())
```

This is the Windows-compatible policy the check asks for: Selector rather than the Proactor default,
getattr-guarded so it degrades to a no-op on non-Windows or on a future Python that drops the class,
and `uvicorn.run(..., loop="asyncio")` (`run.py:57`) stops uvicorn substituting its own loop.
`scripts/demo.py:50-53` applies the identical policy to its in-process server. Observed in practice:
all six server boots in checks 5 and 7 came up on the Selector loop with no policy warning.

SQLite, applied on every connection (`app/store/db.py:36-51`):

```python
conn = sqlite3.connect(resolve_db_path(db_path), timeout=BUSY_TIMEOUT_MS / 1000.0,
                       isolation_level=None, check_same_thread=False)
conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")   # BUSY_TIMEOUT_MS = 5000
conn.execute("PRAGMA journal_mode = WAL")
conn.execute("PRAGMA foreign_keys = ON")
conn.execute("PRAGMA synchronous = NORMAL")
```

WAL and a 5 s `busy_timeout` are both present, set at the C level (`timeout=`) and again by PRAGMA,
with a fresh connection per call so no connection crosses threads. Atomicity uses explicit
`BEGIN IMMEDIATE` (`claim_next`, `transition`, `cancel_if_queued`, `requeue_unfinished`, `migrate`).
The concurrency this buys was exercised for real in checks 5 and 7: three hard-killed servers plus
concurrent readers and writers against one DB file produced no `database is locked` error, and the
WAL sidecar files were reopened cleanly by each restart.

## 5. Cold boot — PASS

Scratch DB, no `ANTHROPIC_API_KEY` in the child environment (stripped, not merely empty),
`QOPT_ADMIN_KEY` set, port 8765. The server was launched exactly as shipped
(`python run.py`, cwd = project root) as a subprocess and hard-killed afterwards.

```
env: QOPT_DB_PATH=<scratch>\coldboot\qopt.db  QOPT_PORT=8765
     QOPT_ADMIN_KEY=platform-admin-secret     ANTHROPIC_API_KEY unset
$ python run.py                                     # boot 1, empty DB
QOPT starting: mode=offline db=...\coldboot\qopt.db host=127.0.0.1 port=8765 workers=2
INFO:     Started server process [15792]
INFO:     Waiting for application startup.
========================================================================
 QOPT demo tenant created: name=demo tier=pro
 X-API-Key: <redacted - printed in full on the console>
 This key is shown once. Store it now (rotate via the admin API).
========================================================================
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8765 (Press CTRL+C to quit)
```

* ready in **1.56 s**; occurrences of `X-API-Key:` in boot-1 output: **1** (exactly once).
* `GET /healthz` -> **200** `{"status":"ok","mode":"offline","version":"1.0.0"}` — offline mode with
  no key present, as SPEC section 9 requires.
* `GET /readyz` -> **200**
  `{"status":"ready","db":true,"solvers":["exact","annealer","qaoa"],"llm_available":false}`.

Second boot against the **same** DB file:

```
$ python run.py                                     # boot 2, same QOPT_DB_PATH
QOPT starting: mode=offline db=...\coldboot\qopt.db host=127.0.0.1 port=8765 workers=2
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8765 (Press CTRL+C to quit)
```

* ready in 1.06 s; occurrences of `X-API-Key:` in boot-2 output: **0** — the key is printed on an
  empty tenants table only (`app/main.py:93-107`), never again.
* `/healthz` still `mode: "offline"`.

Both servers were killed; port 8765 refused connections afterwards (verified). The printed key was
used as the API key for check 6b and never appears in the JSON log lines (`log_event` receives the
tenant id only), which matches the docstring contract in `app/main.py:8-9`.

## 6a. Ship gate — `pytest -q` offline — FAIL (no product defect outstanding)

Command (cwd = project root; key scrubbed, network poisoned):

```
$ export ANTHROPIC_API_KEY=""              # empty, and conftest scrubs it autouse as well
$ export HTTPS_PROXY=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9   # unreachable (discard port)
$ export NO_PROXY=127.0.0.1,localhost      # so localhost TestClient traffic is unaffected
$ python -m pytest -q -p no:cacheprovider
```

Additionally an audit hook (`sys.addaudithook` in a `sitecustomize.py` on `PYTHONPATH`, in the
scratch directory) logged **every** `socket.connect` to a non-loopback address for the whole run —
stronger evidence than the dead proxy alone, since it also catches a connection that ignores proxy
variables.

The suite was a moving target throughout this audit (other agents are authoring verifier files
right now), so every run is timestamped:

| Run | Started | Result | Wall |
|---|---|---|---|
| A (cwd = root) | 2026-09-03T06:05:59Z | 8 failed, 1649 passed, 1 xfailed | 88.5 s |
| B (cwd = scratch dir, absolute quoted path — check 8) | 06:07:53Z | 1 failed, 1656 passed, 1 xfailed | 121.2 s |
| **C (authoritative, cwd = root)** | **06:16:07Z** | **2 failed, 1658 passed** | **126.6 s** |

**No socket to api.anthropic.com in any run** — the non-loopback connect log is empty for all of
them. Collected tests grew from 1259 to 1660 during the audit as new suites landed.

**A product defect was found and fixed during the audit (P-1).** Runs A and B both failed
`test_api_e2e_offline.py::test_problem_status_member_is_the_http_status`, which reproduced in
isolation:

```
AssertionError: problem+json 'status' member is not the HTTP status:
  [(409, 'RESULT_NOT_READY', 'queued'), (409, 'JOB_NOT_CANCELLABLE', 'cancelled'),
   (409, 'RESULT_NOT_READY', 'cancelled')]
```

The cause was in product code: `app/errors.py` merged caller `details` **after** the reserved
members (`body.update(self.details)`), and the three 409 call sites passed the job status under the
reserved key (`details={"status": job["status"]}`, `app/api/routes_jobs.py:213,239,261`), so 409
bodies shipped `"status": "queued"` where RFC7807 section 3.1 and the SPEC section 5 sketch
(`"status": 422`) require the integer HTTP status. The API owner fixed it at 06:15Z: `problem_dict`
now seeds the body from `details` and writes the reserved members over it, backed by a
`RESERVED_MEMBERS` tuple, and the extension was renamed to `job_status`. Verified after the fix:
`tests/test_api_e2e_offline.py` is **64 passed** (06:15:27Z).

Remaining failures in run C, both in verifier-owned suites still being authored, neither traced to
product code:

| Test | Nature |
|---|---|
| `tests/test_honesty.py::test_h10_letter_adjacent_numbers_are_still_checked` | `XPASS(strict)` — a strict-xfail finding marker whose behaviour now passes. Test bookkeeping, not a product failure |
| `tests/test_auth_metering.py::test_usage_rollup_matches_inserted_events_exactly` | `variables_total` 56 vs an expected 41. The 41 is the sum the test inserts (16 + 25); the surplus is exactly **15**, the knapsack demo model size (see check 6b), i.e. consistent with an earlier job in the same fixture DB for the same tenant contributing a row — a test-isolation artifact rather than rollup arithmetic. `app/api/routes_meta.py:131-147` maps `num_variables -> variables_total` and sums it once. Adjudication belongs to that file's author; if instead the rollup is over-counting, it is a billing-accuracy bug and should be treated as blocking |

So the gate criterion in SPEC section 12-5 (`pytest -q` green) is **not met** at 06:16:07Z, but no
product-code defect remains identified: the one that existed has been fixed and re-verified.

## 6b. Ship gate — `scripts\demo.py` — PASS

Run against the booted server from check 5 (same DB, port 8765, no API key in the environment,
proxies still poisoned), using the demo key that boot 1 printed:

```
PS C:\Users\MIMOS PROJECT\QOPT> python scripts\demo.py --base-url http://127.0.0.1:8765 --api-key <demo key>
QOPT 1.0.0 at http://127.0.0.1:8765 - mode: offline

== tsp  (job 269124c3, succeeded, 2.7s)
   tour: Kuala Lumpur -> Melaka -> Johor Bahru -> Kuantan -> George Town -> Ipoh
   objective: 1570   feasible: True   source: solver
   solver: annealer (36 binary vars, 2606 ms, mode simulated)
   baseline: nearest_neighbour_2opt = 1570   gap vs baseline: 0   certificate: heuristic

== knapsack  (job 92cc4f8c, succeeded, 0.0s)
   selected: Electronic components, Frozen durian, Palm oil samples, Edible bird nest
   objective: 2080   feasible: True   source: solver
   solver: exact (15 binary vars, 33 ms, mode simulated)
   baseline: exhaustive = 2080   gap vs baseline: 0   certificate: optimal

== maxcut  (job f4df027d, succeeded, 0.0s)
   side_a: Gelang Patah, Senai, Tebrau, Kota Tinggi; side_b: Skudai, Kulai, Pasir Gudang, Ulu Tiram
   objective: 75   feasible: True   source: solver
   solver: exact (8 binary vars, 0 ms, mode simulated)
   baseline: exhaustive = 75   gap vs baseline: 0   certificate: optimal

== portfolio  (job 2ba1ceef, succeeded, 0.0s)
   holdings: Klang Valley REIT, Borneo Plantation Trust, Malaysian Government Bond Fund
   objective: 0.1396   feasible: True   source: solver
   solver: exact (8 binary vars, 0 ms, mode simulated)
   baseline: exhaustive = 0.1396   gap vs baseline: 0   certificate: optimal

== scheduling  (job 7d2ce6dd, succeeded, 0.0s)
   assignment: Container inspection->0, Customs documentation->1, Crane maintenance->1,
               Reefer plug-in->0, Yard restacking->2, Gate audit->0
   objective: 4   feasible: True   source: solver
   solver: exact (16 binary vars, 49 ms, mode simulated)
   baseline: exhaustive = 4   gap vs baseline: 0   certificate: optimal

5 of 5 problems solved; caveat: results were computed on classical simulation of quantum
algorithms / simulated annealing, not quantum hardware.
exit=0   elapsed=3 s
```

All five templates solved, each with a named baseline method, a baseline objective, a gap and a
certificate; every result feasible; the honesty caveat is printed. The four `exact` runs are proven
optimal against exhaustive baselines (gap 0); the tsp run matches its `nearest_neighbour_2opt`
baseline exactly and is correctly labelled `heuristic` rather than `optimal`. No non-loopback socket
connect was recorded during the demo.

## 7. Restart safety — PASS

Fresh scratch DB, port 8766, `QOPT_WORKER_CONCURRENCY=1` so that jobs behind the running one stay
`queued` (this is what makes the poison-guard distinction observable). Three identical large annealer
jobs were submitted: `problem_type: "tsp"`, **12 cities** (the 6-city demo matrix extended with six
more Malaysian stops, seeded), `options.time_limit_s: 30`, `solver: "annealer"`, `llm: "offline"` —
144 binary variables, well past the exact-solver cutoff. All three submits returned 202. The server
was killed with `TerminateProcess` (no graceful shutdown, no lifespan `finally`) while job A was
`solving`, then restarted on the same `QOPT_DB_PATH`. Job rows were read by opening the SQLite file
directly, not through the API.

**Mid-run kill and re-queue.** Directly after the kill (job A never got to write a terminal state):

```
id=34fe16d4  status=solving  stage=solving  attempts=0  started_at=...T01:21:01.038Z  finished_at=None
id=fb12b63e  status=queued   stage=None     attempts=0     <- never ran
id=5c6ea408  status=queued   stage=None     attempts=0     <- never ran
```

Immediately after the restart (values read from SQLite before the job finished):

```
id=34fe16d4  status=solving  stage=solving  attempts=1  started_at=...T01:21:02.365Z   <- attempts incremented, re-claimed
id=fb12b63e  status=queued   stage=None     attempts=0                                 <- untouched
id=5c6ea408  status=queued   stage=None     attempts=0                                 <- untouched
```

Job A was re-queued with `attempts` 0 -> 1, immediately re-claimed by the new worker and **completed
successfully 14.5 s later**: `GET /v1/jobs/{A}/result` -> 200, `status: succeeded`,
`objective_value: 2091.0`, `feasible: true`, `backend: annealer`, `n_binary_vars: 144`, final row
`status=succeeded stage=complete attempts=1`. The two never-started jobs kept `attempts=0`, which is
the SPEC section 10 requirement that a restart alone must not poison a job that never ran.

**Poison guard.** With the server stopped, job B was set directly in SQLite to
`status='queued', attempts=3` (past the `max_attempts=2` guard) and job C to
`status='queued', attempts=2` (the boundary, which must still run). On the next boot:

```
id=fb12b63e  status=failed  attempts=3  finished_at=...T01:21:18.434Z
  error_json={"error_code": "INTERNAL",
              "detail": "job restarted too many times (poison guard)", "stage": null}
id=5c6ea408  status=formulating  attempts=2       <- boundary job claimed and run, not failed
```

Through the API: `GET /v1/jobs/{B}` -> 200 `status: "failed"` with
`error: {"error_code": "INTERNAL", "detail": "job restarted too many times (poison guard)"}`, and
`GET /v1/jobs/{B}/result` -> 200 with the same failed-closure body (SPEC section 5 says a failed
result is a 200 closure, not an error response — correct). Job C, at exactly `attempts=2`, ran and
**succeeded** 12.9 s later, so the guard is `attempts > max_attempts` and not an off-by-one.

Three hard kills, three restarts, one DB file, no corruption and no `database is locked`. All
servers were stopped; port 8766 refused connections afterwards.

## 8. Path with a space — PASS

The root contains a space, so the ship gate was run twice: once with the cwd inside it, once from a
completely different cwd addressing the project by absolute quoted path, in two different shells.

**From the project root (PowerShell), literal SPEC section 12-5 commands:**

```
PS> Set-Location 'C:\Users\MIMOS PROJECT\QOPT'
PS> python -m pytest -q                          # run A, section 6a
PS> python scripts\demo.py --base-url http://127.0.0.1:8765 --api-key <key>
5 of 5 problems solved ... exit=0
```

**From another cwd (Git Bash, cwd = scratch directory), absolute quoted paths:**

```
$ cd "<scratch>"; pwd
/c/Users/ameer/AppData/Local/Temp/claude/.../scratchpad
$ python -m pytest -q -p no:cacheprovider "C:\Users\MIMOS PROJECT\QOPT\tests"
1 failed, 1656 passed, 1 xfailed in 121.18s          # run B; its single failure was P-1, since fixed
$ python "C:\Users\MIMOS PROJECT\QOPT\scripts\demo.py" --base-url http://127.0.0.1:8765 --api-key <key>
5 of 5 problems solved ... exit=0
```

No path-quoting failure of any kind: pytest collected all 1658 tests through the spaced absolute
path (`pythonpath = ["."]` in `pyproject.toml` plus the `sys.path` bootstrap at
`scripts/demo.py:23-25` both resolve correctly), the demo produced byte-equivalent results from both
cwds, and `run.py` resolved a `QOPT_DB_PATH` containing spaces in every boot. The only difference
between the two pytest runs is the transient verifier-suite churn described in check 6a, not
anything path-related. The demo results were identical from both cwds (same tours, objectives,
baselines, gaps and certificates; only job ids and solver wall_ms differ).

## Verdict

**Conditional ship — the platform is cleared; the gate is one green suite run away.** Every platform
check I own PASSes: interpreter 3.10.8, 3.10-only syntax, a closed dependency set with all 47 pins
matching `pip freeze`, Windows safety (no ProcessPool/multiprocessing, no POSIX paths, Selector loop
policy, WAL + 5 s busy_timeout), cold boot printing the demo key exactly once in offline mode,
restart re-queue with `attempts+1` plus a correct poison guard, the five-problem offline demo with
baselines and gaps, and both of those run identically from the spaced project root and from a
foreign cwd via absolute quoted paths, with zero network egress proven by an audit hook.

Strictly against SPEC section 12-5, which requires `pytest -q` green: **not met** at the
authoritative run (2026-09-03T06:16:07Z, 2 failed / 1658 passed). The one product defect this audit
found (P-1, `app/errors.py` clobbering the RFC7807 `status` on all three 409 responses) was fixed
and re-verified during the audit. The two remaining failures are in verifier-owned suites under
active authoring: one is an `XPASS(strict)` bookkeeping marker, the other a metering-rollup
expectation whose surplus matches a fixture-leaked job exactly.

**Ship once those two are adjudicated by their owners and one clean `pytest -q` comes back green;
re-run check 6a only — checks 1-5, 6b, 7 and 8 do not need repeating.** Two caveats stay on the
record and are not blockers: `docs/OPERATIONS.md` does not exist yet (SPEC section 10 deliverable,
NOT TESTED here), and the LLM path is unverified by construction, which SPEC section 11 already
routes to a separate live-key pre-GA gate.

---

## Appendix A — environment and `pip freeze` snapshot

```
OS            Windows 11 Home Single Language 10.0.26200
Python        3.10.8 (C:\Users\ameer\AppData\Local\Programs\Python\Python310\python.exe)
venv          none (machine-wide user install)
Project root  C:\Users\MIMOS PROJECT\QOPT
Shells used   PowerShell (no profile) and Git Bash
Captured      2026-09-03, during the runs above
```

Distributions QOPT actually depends on (the SPEC stack), from `python -m pip freeze`:

```
anthropic==0.124.0        dimod==0.12.22            dwave-preprocessing==0.6.11
dwave-samplers==1.8.0     fastapi==0.141.1          h11==0.16.0
httpcore==1.0.9           httpx==0.28.1             numpy==2.2.6
pydantic==2.11.7          pydantic-settings==2.10.1 pydantic_core==2.33.2
pytest==9.1.1             pytest-timeout==2.4.0     python-dotenv==1.1.1
qiskit==1.4.6             qiskit-aer==0.17.2        qiskit-algorithms==0.4.0
qiskit-optimization==0.7.0 rustworkx==0.16.0        scipy==1.15.3
starlette==1.6.0          symengine==0.13.0         sympy==1.13.1
typing_extensions==4.16.0 uvicorn==0.52.1
```

Full snapshot of the machine environment (about 260 distributions; QOPT imports none of the extras,
listed only so this audit is reproducible):

```
alembic==1.16.3
amqp==5.3.1
annotated-doc==0.0.5
annotated-types==0.7.0
anthropic==0.124.0
antlr4-python3-runtime==4.9.2
anyio==4.9.0
appdirs==1.4.4
argon2-cffi==25.1.0
argon2-cffi-bindings==21.2.0
arrow==1.3.0
asttokens==3.0.0
astunparse==1.6.3
async-lru==2.0.5
async-timeout==5.0.1
attrs==25.3.0
autograd==1.8.0
autoray==0.7.1
babel==2.17.0
beautifulsoup4==4.13.4
billiard==4.2.4
bleach==6.2.0
blinker==1.9.0
cachetools==6.1.0
celery==5.6.3
certifi==2025.6.15
cffi==2.1.0
charset-normalizer==3.4.2
click==8.2.1
click-didyoumean==0.3.1
click-plugins==1.1.1.2
click-repl==0.3.0
cloudpickle==3.1.1
cma==3.4.0
colorama==0.4.6
colorlog==6.9.0
comm==0.2.2
contourpy==1.3.2
cryptography==49.0.0
cycler==0.12.1
dacite==1.9.2
dask==2025.5.1
debugpy==1.8.14
decorator==5.2.1
defusedxml==0.7.1
diastatic-malt==2.15.2
dill==0.4.1
dimod==0.12.22
distro==1.9.0
docplex==2.32.264
docstring_parser==0.18.0
dwave-preprocessing==0.6.11
dwave-samplers==1.8.0
et_xmlfile==2.0.0
exceptiongroup==1.3.0
executing==2.2.0
fastapi==0.141.1
fastjsonschema==2.21.1
filelock==3.29.0
fire==0.7.0
Flask==3.1.3
fonttools==4.58.5
fqdn==1.5.1
fsspec==2025.5.1
gast==0.6.0
greenlet==3.2.3
h11==0.16.0
httpcore==1.0.9
httpx==0.28.1
ibm-cloud-sdk-core==3.26.0
ibm-platform-services==0.76.0
idna==3.10
importlib_metadata==8.7.0
iniconfig==2.3.0
ipykernel==6.29.5
ipython==8.37.0
isoduration==20.11.0
itsdangerous==2.2.0
jedi==0.19.2
jij-cimod==1.7.5
Jinja2==3.1.6
jiter==0.16.0
joblib==1.5.1
json5==0.12.0
jsonpointer==3.0.0
jsonschema==4.24.0
jsonschema-specifications==2025.4.1
jupyter-events==0.12.0
jupyter-lsp==2.2.5
jupyter_client==8.6.3
jupyter_core==5.8.1
jupyter_server==2.16.0
jupyter_server_terminals==0.5.3
jupyterlab==4.4.4
jupyterlab_pygments==0.3.0
jupyterlab_server==2.27.3
kiwisolver==1.4.8
kombu==5.6.2
lark-parser==0.12.0
llvmlite==0.44.0
locket==1.0.0
lxml==6.1.1
Mako==1.3.10
MarkupSafe==3.0.2
matplotlib==3.10.3
matplotlib-inline==0.1.7
mistune==3.1.3
mpmath==1.3.0
nbclient==0.10.2
nbconvert==7.16.6
nbformat==5.10.4
nest-asyncio==1.6.0
networkx==3.4.2
notebook==7.4.4
notebook_shim==0.2.4
numba==0.61.2
numpy==2.2.6
openai==2.46.0
openevolve==0.3.2
openjij==0.12.1
openpyxl==3.1.5
openqasm3==1.0.1
optuna==4.4.0
overrides==7.7.0
packaging==25.0
pandas==2.3.3
pandocfilters==1.5.1
parso==0.8.4
partd==1.4.2
PennyLane==0.41.1
PennyLane_Lightning==0.41.1
pillow==11.3.0
platformdirs==4.3.8
pluggy==1.6.0
prometheus_client==0.22.1
prompt_toolkit==3.0.51
psutil==5.9.8
psycopg2-binary==2.9.12
PuLP==3.3.2
pure_eval==0.2.3
pyarrow==25.0.1
pycparser==2.22
pydantic==2.11.7
pydantic-settings==2.10.1
pydantic_core==2.33.2
Pygments==2.19.2
PyJWT==2.13.0
pylatexenc==2.11
PyMySQL==1.2.0
pyparsing==3.2.3
pypdf==6.15.0
PySCIPOpt==6.2.1
pyspnego==0.12.1
pytest==9.1.1
pytest-timeout==2.4.0
python-dateutil==2.9.0.post0
python-docx==1.2.0
python-dotenv==1.1.1
python-json-logger==3.3.0
python-multipart==0.0.32
pytz==2026.2
pywin32==310
pywinpty==2.0.15
PyYAML==6.0.2
pyzmq==27.0.0
qibo==0.2.19
qiboedu @ git+https://github.com/qiboteam/qiboedu@4347387dff098630405fad1379b0504529c56c9a
qibojit==0.1.11
qiskit==1.4.6
qiskit-aer==0.17.2
qiskit-algorithms==0.4.0
qiskit-ibm-runtime==0.44.1
qiskit-optimization==0.7.0
-e git+https://github.com/ameer12344321/Quantum-AI-Optimization.git@ae2b0431fd86656414c6727cdfdbe54e1b629149#egg=qopt
quantum-blackbird==0.5.0
quantum-xir==0.2.2
redis==8.1.0
referencing==0.36.2
requests==2.32.4
requests_ntlm==1.3.0
rfc3339-validator==0.1.4
rfc3986-validator==0.1.1
rpds-py==0.26.0
ruff==0.16.2
rustworkx==0.16.0
scikit-learn==1.7.0
scipy==1.15.3
scipy-openblas32==0.3.30.0.1
Send2Trash==1.8.3
six==1.17.0
sniffio==1.3.1
soupsieve==2.7
SQLAlchemy==2.0.41
sspilib==0.5.0
stack-data==0.6.3
starlette==1.6.0
stevedore==5.8.0
StrawberryFields==0.23.0
symengine==0.13.0
sympy==1.13.1
tabulate==0.9.0
termcolor==3.1.0
terminado==0.18.1
thewalrus==0.22.0
threadpoolctl==3.6.0
tinycss2==1.4.0
toml==0.10.2
tomli==2.2.1
tomlkit==0.13.3
toolz==1.0.0
torch==2.5.1+cu121
tornado==6.5.1
tqdm==4.67.1
traitlets==5.14.3
types-python-dateutil==2.9.0.20250516
typing-inspection==0.4.3
typing_extensions==4.16.0
tzdata==2026.3
tzlocal==5.4.4
uri-template==1.3.0
urllib3==2.5.0
uvicorn==0.52.1
vine==5.1.0
wcwidth==0.2.13
webcolors==24.11.1
webencodings==0.5.1
websocket-client==1.8.0
websockets==16.1.1
Werkzeug==3.1.8
xanadu-cloud-client==0.3.2
xlsxwriter==3.2.9
zipp==3.23.0
```

## Appendix B — method notes and limits of this audit

* Servers were launched as real subprocesses (`python run.py`), never in-process, so the lifespan,
  the uvicorn startup path and the demo-key print were exercised as a customer would see them. Every
  server was hard-killed at the end of its check; no QOPT process or listener survives this audit
  (verified: no matching process, port 8765 and 8766 refuse connections).
* Network isolation was enforced three ways at once: `ANTHROPIC_API_KEY` emptied in the parent and
  stripped from server child environments, `HTTPS_PROXY`/`HTTP_PROXY` pointed at `127.0.0.1:9`
  (discard) with `NO_PROXY` covering localhost, and a `sys.addaudithook` audit hook logging every
  non-loopback `socket.connect`. That log is empty for every run in this report.
* All temporary artefacts (scratch DBs, server logs, harness scripts, the freeze snapshot) live in
  the agent scratch directory. `app/`, `scripts/` and `tests/` were read only; the only file this
  audit writes is this report.
* **Not tested / out of scope:** `docs/OPERATIONS.md` did not exist when this ran, so the SPEC
  section 10 requirement that it document the Postgres and external-queue growth path and the
  data-privacy note is unverified. The LLM path is likewise unverified by construction (offline, no
  key) — SPEC section 11 makes the live-key formulation-quality suite a separate pre-GA gate. A
  clean-room `pip install -r requirements.txt` into an empty environment was not performed
  (installing nothing was a constraint); check 3 proves version agreement on this machine, not that
  the pin list is self-sufficient elsewhere.
* The suite result is a moving target while other verifier agents edit `tests/`. Run C
  (2026-09-03T06:16:07Z) is the authoritative record; runs A and B are included precisely so the
  churn is visible rather than hidden. Product code also changed under the audit (the P-1 fix at
  06:15Z); checks 1-5, 6b, 7 and 8 were all executed against the pre-fix tree, and none of them
  touches the RFC7807 rendering path that changed, so they stand as recorded.


---

## 2026-09-07 - GPU solver release (platform and ship-gate re-check)

Agent: platform-checker | Machine: Windows 11 Home Single Language 10.0.26200, NVIDIA GeForce RTX 3050
Laptop GPU (4 GB), torch 2.5.1+cu121 | Root: `C:\Users\MIMOS PROJECT\QOPT` (the path has a space; every
command below quotes it) | Interpreter: `python` = Python 3.10.8 | Audit window: 2026-09-07 08:24Z-08:45Z.
`<scratch>` below stands for the agent scratch directory
`C:\Users\ameer\AppData\Local\Temp\claude\C--Users-MIMOS-PROJECT-QOPT\21287bdd-1bfa-4d18-a908-40fb9c566323\scratchpad`
(every temporary DB, log, harness script and the freeze snapshot lives there). `app/`, `scripts/` and
`tests/` were read only; nothing was installed; the only file this audit writes is this report. Every
server was a real `python run.py` subprocess, hard-killed at the end of its check; the last thing the
audit did was confirm no listener on 8765/8766 and no QOPT process survives. Other verifier agents were
running on the machine throughout, so wall-clock figures are slower than solo runs (noted where it matters).

**Verdict: SHIP** - all 12 checks PASS; no product defect found (two cosmetic observations, below).

### Summary table

| # | Check | Result |
|---|---|---|
| 1 | Interpreter is 3.10.8 and the project interpreter | **PASS** |
| 2 | 3.10 syntax: `compileall` clean, no 3.11+ features | **PASS** |
| 3 | No new dependencies; 16 named pins (incl. torch) == `pip freeze`; every import maps to stdlib or an installed distribution | **PASS** |
| 4 | Windows safety: no ProcessPool/multiprocessing, no POSIX paths, selector loop policy, WAL + busy_timeout, lease is `threading.Lock` | **PASS** |
| 5 | Cold boot: demo key printed exactly once, `mode: offline`, `/readyz` 200 listing exact/annealer/tabu/sb/qaoa, second boot silent | **PASS** |
| 6a | `python -m pytest -q` from the root, key scrubbed, proxy blackholed: **2188 passed in 263.27 s**, zero non-loopback sockets | **PASS** |
| 6b | `python scripts\demo.py` against the booted server: 5 of 5 solved with baselines and gaps | **PASS** |
| 7 | Restart safety: mid-run job re-queued with `attempts` 0->1 and completed; past-guard jobs fail `INTERNAL` | **PASS** |
| 8 | Path with space: pytest (2207 passed, 1 xfailed, 322 s) and demo (5/5) from a foreign cwd via the absolute quoted path | **PASS** |
| 9 | `GET /v1/solvers`: six rows with `solver_class` + `device`; sb/qaoa `cuda`, hardware `null` | **PASS** |
| 10 | Pro-tenant sb and qaoa jobs: `mode simulated`, `device cuda`, `exclusive_gpu true`, explanation ends with the extended caveat; tabu on `cpu` | **PASS** |
| 11 | Two GPU jobs back to back: second waited 545 ms; lease events never overlap | **PASS** |
| 12 | `bench_solvers.py --sizes 12,18 --budget 10`: csv + md written, tabu row beside sb and qaoa at both sizes | **PASS** |
| - | stevedore `Could not load 'ibm_backend' ... calc_final_ops` lines: site-packages noise (qiskit-ibm-runtime 0.44.1 vs qiskit 1.4.6); QOPT imports no stevedore and registers no plugins | confirmed |

### 1. Interpreter - PASS

```
> python --version
Python 3.10.8
> python -c "import sys; print(sys.executable)"
C:\Users\ameer\AppData\Local\Programs\Python\Python310\python.exe
> where python
C:\Users\ameer\AppData\Local\Programs\Python\Python310\python.exe     <- first on PATH, the one used
C:\Users\ameer\AppData\Local\Microsoft\WindowsApps\python.exe
C:\Users\ameer\AppData\Local\Programs\Python\Python314\python.exe     <- never used (the py launcher default)
```

### 2. Python 3.10 syntax - PASS

```
> python -m compileall -q app scripts tests run.py
rc=0
> grep -rnE "typing\.Self\b|from typing import[^#]*\bSelf\b|except\s*\*|\btomllib\b|typing\.Required\b|from typing import[^#]*\b(Required|NotRequired)\b|\bTaskGroup\b|datetime\.UTC\b|\bStrEnum\b" app scripts tests run.py --include=*.py
(no output) rc=1
```

A first, looser pattern (`\bRequired\b` anywhere) matched only the English word "Required." in three
docstrings/comments (`app/api/schemas.py:152`, `:159`, `app/templates/registry.py:94`) - not
`typing.Required`; the pattern above excludes them and finds nothing.

### 3. No new dependencies - PASS

Method (`<scratch>\imports_check.py`, `<scratch>\imports_resolve.py`): AST walk of all 96 `.py` files under
`app/`, `scripts/`, `tests/` plus `run.py`; every `import` / `from ... import` (module level and nested);
the first dotted component is classified as stdlib (`sys.stdlib_module_names`), local (`app`, `tests`,
`scripts`) or third-party, and third-party names are mapped to the owning distribution through the
installed metadata file lists (the Python 3.10 `packages_distributions()` only reads `top_level.txt`, which
misses anthropic, fastapi, httpx, numpy, pydantic, scipy, starlette, uvicorn and typing_extensions).
Freeze snapshot: `python -m pip freeze > <scratch>\pip_freeze.txt` (232 lines, Appendix C).

63 distinct top-level names: 45 stdlib, 2 local, 16 third-party - every third-party name resolves to an
installed distribution:

```
anthropic -> anthropic==0.124.0        dimod -> dimod==0.12.22              dwave -> dwave-samplers==1.8.0 (+ dwave-preprocessing==0.6.11)
fastapi -> fastapi==0.141.1            httpx -> httpx==0.28.1               numpy -> numpy==2.2.6
pydantic -> pydantic==2.11.7           pydantic_settings -> pydantic-settings==2.10.1
pytest -> pytest==9.1.1                qiskit -> qiskit==1.4.6              qiskit_aer -> qiskit-aer==0.17.2
qiskit_algorithms -> qiskit-algorithms==0.4.0   qiskit_optimization -> qiskit-optimization==0.7.0
scipy -> scipy==1.15.3                 starlette -> starlette==1.6.0        torch -> torch==2.5.1+cu121
typing_extensions -> typing_extensions==4.16.0  uvicorn -> uvicorn==0.52.1
matplotlib -> matplotlib==3.10.3  (OPTIONAL: scripts/bench_solvers.py:277 guards it with importlib.util.find_spec; not in requirements.txt, correctly)
PROBLEMS: none
```

`torch` is imported in exactly one place (`app/solvers/_gpu.py:54`, inside a function); sb and the qaoa
kernel reach it through the lease module.

Pins versus freeze (the 16 named packages):

```
package               requirements.txt    pip freeze          match
fastapi               0.141.1             0.141.1             yes
uvicorn               0.52.1              0.52.1              yes
pydantic              2.11.7              2.11.7              yes
pydantic-settings     2.10.1              2.10.1              yes
anthropic             0.124.0             0.124.0             yes
numpy                 2.2.6               2.2.6               yes
scipy                 1.15.3              1.15.3              yes
qiskit                1.4.6               1.4.6               yes
qiskit-aer            0.17.2              0.17.2              yes
qiskit-optimization   0.7.0               0.7.0               yes
qiskit-algorithms     0.4.0               0.4.0               yes
dimod                 0.12.22             0.12.22             yes
dwave-samplers        1.8.0               1.8.0               yes
httpx                 0.28.1              0.28.1              yes
pytest                9.1.1               9.1.1               yes
torch                 2.5.1+cu121         2.5.1+cu121         yes
ALL 16 PINS MATCH: True
other requirements.txt lines not matching freeze: none     (filelock, fsspec, Jinja2, MarkupSafe included)
```

`--extra-index-url https://download.pytorch.org/whl/cu121` is valid pip requirements syntax and is the
only non-pin line. `python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
-> `2.5.1+cu121 True NVIDIA GeForce RTX 3050 Laptop GPU`.

### 4. Windows safety - PASS

```
> grep -rnE "ProcessPoolExecutor|multiprocessing" app --include=*.py
app/services/worker.py:7:* No ProcessPoolExecutor, no multiprocessing (Windows spawn/pickling risk).   <- docstring only
> grep -rnE "['\"]/(tmp|var|etc|usr|home|opt|dev)(/|['\"])" app scripts tests run.py --include=*.py
(no output)
> grep -nE "threading|Lock\(" app/solvers/_gpu.py
app/solvers/_gpu.py:43:import threading
app/solvers/_gpu.py:121:_LOCK = threading.Lock()                                   <- the GPU lease
> grep -nE "journal_mode|busy_timeout" app/store/db.py
app/store/db.py:47:    conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")   (5 s, per the module docstring)
app/store/db.py:48:    conn.execute("PRAGMA journal_mode = WAL")
```

`run.py` calls `_windows_loop_policy()` first thing in `main()`: on `win32` it sets
`asyncio.WindowsSelectorEventLoopPolicy` before importing settings or uvicorn, and passes `loop="asyncio"`,
`workers=1` to `uvicorn.run`. Single process throughout; the worker is a `ThreadPoolExecutor`.

### 5. Cold boot - PASS

Harness `<scratch>\check5_boot.py`: fresh `QOPT_DB_PATH=<scratch>\boot\qopt_boot.db` (no pre-existing
file), `QOPT_ADMIN_KEY` set, `QOPT_PORT=8765`, `ANTHROPIC_API_KEY` removed from the child environment
(`"ANTHROPIC_API_KEY_in_child_env": false`), proxies blackholed; `python run.py` spawned as a subprocess
with stdout+stderr to `<scratch>\boot\boot1.log` / `boot2.log`.

```
boot 1 console (stevedore noise filtered):
QOPT starting: mode=offline db=<scratch>\boot\qopt_boot.db host=127.0.0.1 port=8765 workers=2
INFO:     Started server process [5632]
========================================================================
 QOPT demo tenant created: name=demo tier=pro
 X-API-Key: qopt_sk_Ixg0...                                       <- printed exactly once (regex count = 1)
 This key is shown once. Store it now (rotate via the admin API).
========================================================================
{"event":"demo_tenant_seeded", ... "tier":"pro"}
{"event":"startup_requeue", ... "requeued":0,"failed":0}
{"event":"worker_started", ... "concurrency":2}
INFO:     Application startup complete.

GET /healthz -> 200 {"status":"ok","mode":"offline","version":"1.0.0"}
GET /readyz  -> 200 {"status":"ready","db":true,"solvers":["exact","annealer","tabu","sb","qaoa"],"llm_available":false}
ready after 9.94 s (boot 1), 9.53 s (boot 2)

boot 2 (same DB): key prints = 0, the string "X-API-Key" does not appear at all; healthz 200 mode offline.
port 8765 closed after stop: True
```

### 6a. Ship gate - `python -m pytest -q` offline - PASS

```
> cd "C:\Users\MIMOS PROJECT\QOPT"
> ANTHROPIC_API_KEY="" HTTPS_PROXY=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 NO_PROXY=127.0.0.1,localhost \
  PYTHONPATH=<scratch>\hook QOPT_AUDIT_SOCKET_LOG=<scratch>\socket_audit_pytest_root.log PYTHONIOENCODING=utf-8 \
  python -m pytest -q
start 2026-09-07T08:32:07Z  end 08:36:42Z
2188 passed, 1 warning in 263.27s (0:04:23)          rc=0
warning: StarletteDeprecationWarning from fastapi/testclient.py (site-packages, not QOPT)
socket audit log: <no file: zero non-loopback socket.connect events>
grep -c "api.anthropic.com" pytest_root.txt -> 0
```

Network isolation was enforced three ways at once: the key set empty in the parent (the autouse conftest
fixture also deletes it), `HTTPS_PROXY`/`HTTP_PROXY` at `127.0.0.1:9` (discard) with `NO_PROXY` covering
loopback, and `<scratch>\hook\sitecustomize.py` on `PYTHONPATH` installing a `sys.addaudithook` that
appends every non-loopback `socket.connect` to the audit log (child `run.py` servers inherit it). The log
was never created in any run of this audit. No test skipped: the CUDA-gated tests ran on the RTX 3050.

Wall clock is 263 s against the ~130 s solo figure because other verifier agents shared the CPU/GPU; no
timing-dependent test failed, so no solo re-run was needed. **Suite churn under the audit:**
`tests/test_honesty.py` was modified by another verifier at 08:35:25Z, while this run was in progress
(collection had happened at 08:32). The post-edit tree collects 2208 IDs (+20, including one
`xfail(strict=True)` the honesty auditor keeps for its open LOW finding G7-1 about the `select.py` module
docstring); the check-8 run at 08:37Z executed that post-edit suite and is green (2207 passed, 1 xfailed).
No file under `app/` or `scripts/` changed during the audit (`find -newer` on the freeze snapshot: none).

### 6b. Ship gate - `python scripts\demo.py` against the booted server - PASS

Server: boot 3 on the check-5 DB (port 8765, offline, key scrubbed). Command, from the project root:
`python scripts\demo.py --base-url http://127.0.0.1:8765 --api-key <demo key from boot 1>` -> rc=0 in 7.8 s.

```
QOPT 1.0.0 at http://127.0.0.1:8765 - mode: offline

== tsp  (job 34a38818, succeeded, 4.4s)
   tour: Kuala Lumpur -> Melaka -> Johor Bahru -> Kuantan -> George Town -> Ipoh
   objective: 1570   feasible: True   source: solver
   solver: annealer (36 binary vars, 4086 ms, mode simulated)
   baseline: nearest_neighbour_2opt = 1570   gap vs baseline: 0   certificate: heuristic
== knapsack  (job 30b9d21f, succeeded, 0.0s)
   selected: Electronic components, Frozen durian, Palm oil samples, Edible bird nest
   objective: 2080   feasible: True   source: solver
   solver: exact (15 binary vars, 88 ms, mode simulated)
   baseline: exhaustive = 2080   gap vs baseline: 0   certificate: optimal
== maxcut  (job baa0d24b, succeeded, 0.0s)
   side_a: Gelang Patah, Senai, Tebrau, Kota Tinggi; side_b: Skudai, Kulai, Pasir Gudang, Ulu Tiram
   objective: 75   feasible: True   source: solver
   solver: exact (8 binary vars, 2 ms, mode simulated)
   baseline: exhaustive = 75   gap vs baseline: 0   certificate: optimal
== portfolio  (job 91e725d3, succeeded, 0.0s)
   holdings: Klang Valley REIT, Borneo Plantation Trust, Malaysian Government Bond Fund
   objective: 0.1396   feasible: True   source: solver
   solver: exact (8 binary vars, 3 ms, mode simulated)
   baseline: exhaustive = 0.1396   gap vs baseline: 0   certificate: optimal
== scheduling  (job 9e98cb8f, succeeded, 0.0s)
   assignment: Container inspection->0, Customs documentation->1, Crane maintenance->1, Reefer plug-in->0, Yard restacking->2, Gate audit->0
   objective: 4   feasible: True   source: solver
   solver: exact (16 binary vars, 162 ms, mode simulated)
   baseline: exhaustive = 4   gap vs baseline: 0   certificate: optimal

5 of 5 problems solved; caveat: results were computed on classical simulation of quantum algorithms and/or
classical heuristics (simulated annealing, tabu search, simulated bifurcation), not quantum hardware.
```

(each problem also printed `warnings: 1` - the standing "problem_text confirms the direction only" notice.)

### 7. Restart safety - PASS

Harness `<scratch>\check7_restart.py`: fresh DB `<scratch>\restart\qopt_restart.db`, port 8766,
`QOPT_WORKER_CONCURRENCY=1` (so jobs behind the running one stay `queued`, which makes the poison-guard
distinction observable). Three identical jobs: `problem_type: maxcut`, seeded random 60-node / 298-edge
graph (the template caps nodes at 64), `options: {solver: "annealer", time_limit_s: 30}`; all three
submits -> 202. The server was hard-killed (`TerminateProcess`, no lifespan `finally`) 0.15 s after
submit while job A was `solving`, then restarted on the same DB. Rows were read straight from SQLite.

```
-- after hard kill
   id=5b842db8 status=solving   stage=solving  attempts=0 started=...T08:29:26.878Z finished=None
   id=8c4e196b status=queued    stage=None     attempts=0                                        <- never ran
   id=ed37b70f status=queued    stage=None     attempts=0                                        <- never ran
-- right after restart            (r2.log: {"event":"startup_requeue","requeued":1,"failed":0})
   id=5b842db8 status=solving   stage=solving  attempts=1 started=...T08:29:36.507Z              <- re-queued, re-claimed
   id=8c4e196b status=queued    stage=None     attempts=0                                        <- untouched
   id=ed37b70f status=queued    stage=None     attempts=0                                        <- untouched
job A after restart: status=succeeded in 2.3s objective=2217.0 backend=annealer feasible=True n_vars=60
   id=5b842db8 status=succeeded stage=complete attempts=1 finished=...T08:29:39.028Z
```

Poison guard: with the server stopped, B was set to `status='queued', attempts=3` (already past
`max_attempts=2`) and C to `status='solving', attempts=2` (mid-run at the boundary, so the restart itself
re-queues it to 3). Next boot (r3.log `startup_requeue` ... `"failed":2`):

```
   id=8c4e196b status=failed attempts=3 err={"error_code": "INTERNAL", "detail": "job restarted too many times (poison guard)", "stage": null}
   id=ed37b70f status=failed attempts=3 err={"error_code": "INTERNAL", "detail": "job restarted too many times (poison guard)", "stage": null}
GET /v1/jobs/{B}        -> status=failed  error={"error_code": "INTERNAL", ...}
GET /v1/jobs/{B}/result -> 200 {"job_id": "8c4e196b-...", "status": "failed", "error": {"error_code": "INTERNAL", ...}}   (failed closure, per SPEC section 5)
port 8766 closed after stop: True
```

Three hard kills, three restarts, one DB file, no `database is locked`, no corruption.
Observation (cosmetic, log only): r3.log reads `"requeued":-1,"failed":2` - `requeue_unfinished` returns
`touched - failed` and `failed` includes the job it had just re-queued, so the logged count goes negative
when a re-queued job trips the guard. Behaviour is correct; only the log figure is off.

### 8. Path with a space - PASS

Ship gate from a foreign cwd (`<scratch>\othercwd`) with the absolute quoted path, same env as 6a:

```
> cd <scratch>\othercwd
> python -m pytest -q "C:\Users\MIMOS PROJECT\QOPT\tests"
rootdir: C:\Users\MIMOS PROJECT\QOPT     configfile: pyproject.toml
2207 passed, 1 xfailed, 1 warning in 322.27s (0:05:22)        rc=0     (08:37:08Z-08:42:39Z)
socket audit log: <no file>
> python "C:\Users\MIMOS PROJECT\QOPT\scripts\demo.py" --base-url http://127.0.0.1:8765 --api-key <demo key>
... 5 of 5 problems solved; caveat: ...                          rc=0 in 11.7 s (tsp 8.5 s under load; same tour 1570, same optima)
```

`--collect-only` from both cwds lists the identical 2208 test IDs (set difference empty both ways). The 6a
run from the root is the pre-edit suite (2188); see 6a for the churn note.

### 9. `GET /v1/solvers` - PASS

Booted server (boot 3), demo key (tier pro): `GET /v1/solvers` -> 200, six rows.

| name | solver_class | device | max_vars | tier_required | available_to_you |
|---|---|---|---|---|---|
| exact | classical | cpu | 18 | free | true |
| annealer | classical | cpu | 10000 | free | true |
| tabu | classical | cpu | 10000 | free | true |
| sb | quantum_inspired | **cuda** | 10000 | pro | true |
| qaoa | quantum_simulated | **cuda** | 30 | pro | true |
| hardware | quantum_hardware | **null** | null | enterprise | false |

Every description is claim-safe on read-through: tabu is "a second, independent classical CPU heuristic and
the designated baseline row" (never "strong"); sb "a classical quantum-inspired heuristic: no quantum
hardware is involved and no speed claim is made"; qaoa "exists to validate the formulation and demonstrate
quantum-algorithm readiness, not for speed ... never chosen by 'auto' ... up to 24 binary variables on the
CPU and 30 on the GPU".

### 10. Pro-tenant GPU and CPU jobs - PASS

`POST /v1/jobs` as the demo tenant (tier pro) with `problem_type: maxcut`, the 8-node demo instance
(`get_demo_data("maxcut")`), `problem_text: "Maximize the total weight of the edges cut between the two
groups."`, `options: {solver, seed: 7, time_limit_s: 20}`; polled to a terminal state; `GET .../result`:

| solver | status | solver.backend | solver.mode | solver_class | device | gpu_name | exclusive_gpu | gpu_queue_wait_ms | objective / baseline / gap | feasible |
|---|---|---|---|---|---|---|---|---|---|---|
| sb | succeeded (1.6 s) | sb | simulated | quantum_inspired | cuda | NVIDIA GeForce RTX 3050 Laptop GPU | true | 4 | 75 / 75 / 0 | true |
| qaoa | succeeded (4.0 s) | qaoa | simulated | quantum_simulated | cuda | NVIDIA GeForce RTX 3050 Laptop GPU | true | 4 | 75 / 75 / 0 | true |
| tabu | succeeded (1.9 s) | tabu | simulated | classical | cpu | null | false | null | 75 / 75 / 0 | true |

`explanation` is `{text, generated_by, caveat}`; for all three jobs `explanation.text` **ends with** the
extended caveat and `explanation.caveat` equals it:

```
... Computed via classical simulation of quantum algorithms (QAOA on a Qiskit Aer or GPU statevector
simulator) and/or classical heuristics (simulated annealing, tabu search, or simulated bifurcation, a
classical quantum-inspired heuristic) - not on quantum hardware. Solutions are audited for feasibility;
optimality is certified only where marked.
contains "simulated bifurcation": True   (sb, qaoa, tabu)
```

### 11. Two GPU jobs back to back - PASS

Two `sb` jobs on a seeded 60-node / 298-edge maxcut, `time_limit_s: 15`, submitted within the same
second (both 202) to the pool of 2, so they ran concurrently and contended for the lease:

```
A {"job":"26834513","status":"succeeded","device":"cuda","gpu_queue_wait_ms":8,  "wall_ms":705, "exclusive_gpu":true,"objective":2326.0,"baseline":2233.0}
B {"job":"4a4c0d83","status":"succeeded","device":"cuda","gpu_queue_wait_ms":545,"wall_ms":1006,"exclusive_gpu":true,"objective":2326.0,"baseline":2266.0}

server log (boot3.log), every gpu_lease event of this boot, in order:
08:31:21.941Z gpu_lease_acquired job=1fea35b6 backend=sb   wait_ms=4
08:31:23.270Z gpu_lease_released job=1fea35b6 backend=sb   held_ms=1331
08:31:25.476Z gpu_lease_acquired job=63e1387c backend=qaoa wait_ms=4
08:31:27.131Z gpu_lease_released job=63e1387c backend=qaoa held_ms=1656
08:31:29.971Z gpu_lease_acquired job=26834513 backend=sb   wait_ms=8        <- A
08:31:30.694Z gpu_lease_released job=26834513 backend=sb   held_ms=724
08:31:30.694Z gpu_lease_acquired job=4a4c0d83 backend=sb   wait_ms=545      <- B acquired in the same ms A released
08:31:31.727Z gpu_lease_released job=4a4c0d83 backend=sb   held_ms=1034
```

Second job `gpu_queue_wait_ms = 545 > 0` **and** the acquired/released pairs never overlap. Both criteria met.

### 12. `scripts/bench_solvers.py` - PASS

```
> cd "C:\Users\MIMOS PROJECT\QOPT"
> PYTHONIOENCODING=utf-8 python scripts/bench_solvers.py --sizes 12,18 --budget 10 --out "<scratch>\bench"
bench_solvers: sizes=[12, 18] budget=10s seed=42 gpu=NVIDIA GeForce RTX 3050 Laptop GPU torch=2.5.1+cu121
n=12: compiled in 34 ms (18 couplings, norm_scale=64)
  exact     ... energy -1.26562 (cut 81) in 13 ms on cpu
  annealer  ... energy -1.26562 (cut 81) in 148 ms on cpu
  sb        ... energy -1.26562 (cut 81) in 706 ms on cuda
  tabu      ... energy -1.26562 (cut 81) in 1274 ms on cpu
  qaoa      ... energy -1.26562 (cut 81) in 1845 ms on cuda
n=18: compiled in 10 ms (27 couplings, norm_scale=32)
  exact     ... energy -4.375 (cut 140) in 575 ms on cpu
  annealer  ... energy -4.375 (cut 140) in 236 ms on cpu
  sb        ... energy -4.375 (cut 140) in 423 ms on cuda
  tabu      ... energy -4.375 (cut 140) in 1158 ms on cpu
  qaoa      ... energy -4.375 (cut 140) in 7258 ms on cuda
total wall 14.7 s
wrote <scratch>\bench\bench_solvers.csv   wrote <scratch>\bench\bench_solvers.md   wrote <scratch>\bench\statevector_memory.png
rc=0, 26 s wall including imports
```

`bench_solvers.csv`: 10 rows (`n,backend,solver_class,device,gpu_name,status,best_energy,objective_cut,
reference_energy,reference_kind,gap,gap_pct,wall_ms,gpu_queue_wait_ms,budget_s,seed,params,message`); the
`tabu` row is present at n=12 and n=18 beside `sb` and `qaoa`, all `status=ok`, gap 0 against the exact
optimum. `bench_solvers.md` renders both tables with the `tabu` row and closes each size with the two
mandated sentences, e.g. "sb vs classical CPU: sb and the best classical CPU row (`annealer`) found the same
best energy; wall 148 ms (`annealer`) vs 706 ms (`sb`) under the same 10 s budget. No speedup claim follows
from this." / "tabu vs sb: tabu and sb found the same best energy; wall 1274 ms vs 706 ms." The PNG was
produced because matplotlib happens to be installed here (optional path, see check 3).

### Stevedore `ERROR` lines - not QOPT

`Could not load 'ibm_backend' ... calc_final_ops` (and siblings) appear on every qiskit import on this box.
Provenance: `qiskit-ibm-runtime 0.44.1` is installed alongside `qiskit 1.4.6` and registers
`qiskit.transpiler.translation` entry points (`ibm_backend`, `ibm_dynamic_circuits`, `ibm_fractional`,
`ibm_dynamic_and_fractional` -> `qiskit_ibm_runtime.transpiler.plugin`) that the stevedore-based plugin
discovery in qiskit cannot load against this qiskit. `grep -rn stevedore app scripts tests run.py` -> nothing;
`grep -rnEi "stevedore|entry_points|plugin" app` -> nothing. QOPT neither imports stevedore nor registers
plugins; the lines are pre-existing site-packages noise and are filtered from the excerpts above.

### Observations (none blocking)

* **O-1 (cosmetic, log only)** `startup_requeue` can log a negative `requeued` count (`"requeued":-1,"failed":2`)
  when a job the same boot has just re-queued trips the poison guard - `app/store/jobs.py:385` returns
  `touched - failed`. The jobs themselves are handled correctly (check 7).
* **O-2 (informational)** On the 8- and 60-node instances `sb` held the lease for 0.7-1.3 s against 15-20 s
  budgets with `budget_capped: false`: the pilot sizes the run to the configured `sb_num_steps=1000` x
  `sb_replicas=512` and only *caps* when the budget is short; it does not stretch to fill the budget. Stated
  here so a short `wall_ms` is not misread as budget sizing failing.
* **O-3 (environment)** The suite grew by 20 tests (`tests/test_honesty.py`, another verifier) during check
  6a; both the pre-edit and post-edit suites are green. Wall clock (263 s / 322 s) reflects the shared machine.

### Verdict

**SHIP** - 12 of 12 checks PASS; the Python 3.10.8 single-process Windows target holds with the GPU solvers;
the only findings are two cosmetic observations (O-1 log arithmetic, O-2 documentation nuance) and neither
touches customer-visible behaviour or the honesty contract.

### Method notes and limits (this re-check)

* Servers ran as real `python run.py` subprocesses on 8765 (checks 5, 6b, 8-demo, 9-11) and 8766 (check 7),
  never in-process, and were killed with `TerminateProcess`. Final state verified: no `LISTENING` socket on
  8765/8766, no `python` process running `run.py`, the harness or pytest.
* One harness bug of my own (a first check-7 script died on a 422 - the maxcut template caps `nodes` at 64 -
  after starting its server) left a server on 8766 for about a minute; it was found by `netstat` and killed
  (PID 14200), the harness was given an `atexit` kill guard, and every later run confirmed the port closed.
  No product behaviour is involved.
* Not tested here: the LLM path (offline by construction), a clean-room `pip install -r requirements.txt`
  (installing nothing was a constraint; check 3 proves version agreement on this machine, not that the pin
  list is self-sufficient elsewhere), GPU models other than this RTX 3050, and the CPU fallback of sb/qaoa
  on a CUDA-less machine (covered by the unit suite, not by a live boot).
* The demo tenant (seeded on the pro plan) was used as the pro tenant for checks 9-11.

### Appendix C - environment and `pip freeze` snapshot (2026-09-07, 232 lines)

Python 3.10.8 at `C:\Users\ameer\AppData\Local\Programs\Python\Python310\python.exe`; Windows 11 Home 10.0.26200;
NVIDIA GeForce RTX 3050 Laptop GPU (4 GB), `torch.cuda.is_available()` = True; no virtualenv.

```
alembic==1.16.3
amqp==5.3.1
annotated-doc==0.0.5
annotated-types==0.7.0
anthropic==0.124.0
antlr4-python3-runtime==4.9.2
anyio==4.9.0
appdirs==1.4.4
argon2-cffi==25.1.0
argon2-cffi-bindings==21.2.0
arrow==1.3.0
asttokens==3.0.0
astunparse==1.6.3
async-lru==2.0.5
async-timeout==5.0.1
attrs==25.3.0
autograd==1.8.0
autoray==0.7.1
babel==2.17.0
beautifulsoup4==4.13.4
billiard==4.2.4
bleach==6.2.0
blinker==1.9.0
cachetools==6.1.0
celery==5.6.3
certifi==2025.6.15
cffi==2.1.0
charset-normalizer==3.4.2
click==8.2.1
click-didyoumean==0.3.1
click-plugins==1.1.1.2
click-repl==0.3.0
cloudpickle==3.1.1
cma==3.4.0
colorama==0.4.6
colorlog==6.9.0
comm==0.2.2
contourpy==1.3.2
cryptography==49.0.0
cycler==0.12.1
dacite==1.9.2
dask==2025.5.1
debugpy==1.8.14
decorator==5.2.1
defusedxml==0.7.1
diastatic-malt==2.15.2
dill==0.4.1
dimod==0.12.22
distro==1.9.0
docplex==2.32.264
docstring_parser==0.18.0
dwave-preprocessing==0.6.11
dwave-samplers==1.8.0
et_xmlfile==2.0.0
exceptiongroup==1.3.0
executing==2.2.0
fastapi==0.141.1
fastjsonschema==2.21.1
filelock==3.29.0
fire==0.7.0
Flask==3.1.3
fonttools==4.58.5
fqdn==1.5.1
fsspec==2025.5.1
gast==0.6.0
greenlet==3.2.3
h11==0.16.0
httpcore==1.0.9
httpx==0.28.1
ibm-cloud-sdk-core==3.26.0
ibm-platform-services==0.76.0
idna==3.10
importlib_metadata==8.7.0
iniconfig==2.3.0
ipykernel==6.29.5
ipython==8.37.0
isoduration==20.11.0
itsdangerous==2.2.0
jedi==0.19.2
jij-cimod==1.7.5
Jinja2==3.1.6
jiter==0.16.0
joblib==1.5.1
json5==0.12.0
jsonpointer==3.0.0
jsonschema==4.24.0
jsonschema-specifications==2025.4.1
jupyter-events==0.12.0
jupyter-lsp==2.2.5
jupyter_client==8.6.3
jupyter_core==5.8.1
jupyter_server==2.16.0
jupyter_server_terminals==0.5.3
jupyterlab==4.4.4
jupyterlab_pygments==0.3.0
jupyterlab_server==2.27.3
kiwisolver==1.4.8
kombu==5.6.2
lark-parser==0.12.0
llvmlite==0.44.0
locket==1.0.0
lxml==6.1.1
Mako==1.3.10
MarkupSafe==3.0.2
matplotlib==3.10.3
matplotlib-inline==0.1.7
mistune==3.1.3
mpmath==1.3.0
nbclient==0.10.2
nbconvert==7.16.6
nbformat==5.10.4
nest-asyncio==1.6.0
networkx==3.4.2
notebook==7.4.4
notebook_shim==0.2.4
numba==0.61.2
numpy==2.2.6
openai==2.46.0
openevolve==0.3.2
openjij==0.12.1
openpyxl==3.1.5
openqasm3==1.0.1
optuna==4.4.0
overrides==7.7.0
packaging==25.0
pandas==2.3.3
pandocfilters==1.5.1
parso==0.8.4
partd==1.4.2
PennyLane==0.41.1
PennyLane_Lightning==0.41.1
pillow==11.3.0
platformdirs==4.3.8
pluggy==1.6.0
prometheus_client==0.22.1
prompt_toolkit==3.0.51
psutil==5.9.8
psycopg2-binary==2.9.12
PuLP==3.3.2
pure_eval==0.2.3
pyarrow==25.0.1
pycparser==2.22
pydantic==2.11.7
pydantic-settings==2.10.1
pydantic_core==2.33.2
Pygments==2.19.2
PyJWT==2.13.0
pylatexenc==2.11
PyMySQL==1.2.0
pyparsing==3.2.3
pypdf==6.15.0
PySCIPOpt==6.2.1
pyspnego==0.12.1
pytest==9.1.1
pytest-timeout==2.4.0
python-dateutil==2.9.0.post0
python-docx==1.2.0
python-dotenv==1.1.1
python-json-logger==3.3.0
python-multipart==0.0.32
pytz==2026.2
pywin32==310
pywinpty==2.0.15
PyYAML==6.0.2
pyzmq==27.0.0
qibo==0.2.19
qiboedu @ git+https://github.com/qiboteam/qiboedu@4347387dff098630405fad1379b0504529c56c9a
qibojit==0.1.11
qiskit==1.4.6
qiskit-aer==0.17.2
qiskit-algorithms==0.4.0
qiskit-ibm-runtime==0.44.1
qiskit-optimization==0.7.0
-e git+https://github.com/ameer12344321/Quantum-AI-Optimization.git@ae2b0431fd86656414c6727cdfdbe54e1b629149#egg=qopt
quantum-blackbird==0.5.0
quantum-xir==0.2.2
redis==8.1.0
referencing==0.36.2
requests==2.32.4
requests_ntlm==1.3.0
rfc3339-validator==0.1.4
rfc3986-validator==0.1.1
rpds-py==0.26.0
ruff==0.16.2
rustworkx==0.16.0
scikit-learn==1.7.0
scipy==1.15.3
scipy-openblas32==0.3.30.0.1
Send2Trash==1.8.3
six==1.17.0
sniffio==1.3.1
soupsieve==2.7
SQLAlchemy==2.0.41
sspilib==0.5.0
stack-data==0.6.3
starlette==1.6.0
stevedore==5.8.0
StrawberryFields==0.23.0
symengine==0.13.0
sympy==1.13.1
tabulate==0.9.0
termcolor==3.1.0
terminado==0.18.1
thewalrus==0.22.0
threadpoolctl==3.6.0
tinycss2==1.4.0
toml==0.10.2
tomli==2.2.1
tomlkit==0.13.3
toolz==1.0.0
torch==2.5.1+cu121
tornado==6.5.1
tqdm==4.67.1
traitlets==5.14.3
types-python-dateutil==2.9.0.20250516
typing-inspection==0.4.3
typing_extensions==4.16.0
tzdata==2026.3
tzlocal==5.4.4
uri-template==1.3.0
urllib3==2.5.0
uvicorn==0.52.1
vine==5.1.0
wcwidth==0.2.13
webcolors==24.11.1
webencodings==0.5.1
websocket-client==1.8.0
websockets==16.1.1
Werkzeug==3.1.8
xanadu-cloud-client==0.3.2
xlsxwriter==3.2.9
zipp==3.23.0
```
