# QOPT operations runbook

Everything you need to run QOPT in a pilot: configuration, service install, backup, invoicing,
observability, retention, data privacy, and the path off SQLite when the pilot outgrows it.

**Posture.** QOPT is a single process: one uvicorn worker, N asyncio consumers over a
`ThreadPoolExecutor`, one SQLite database in WAL mode. That is deliberate — it is honest for pilots
and on-prem installs of tens of concurrent jobs, and every seam needed to grow past it is named in
[Scaling](#scaling-and-the-swap-seams). There is no SLA before the Postgres migration.

---

## Configuration

All settings are environment variables, or a `.env` file next to `run.py`. Environment wins over the
file. The prefix is `QOPT_` for everything except `ANTHROPIC_API_KEY`. `.env.example` in the repo root
is the annotated template. The table below is verified against `app/config.py`.

### LLM

| Variable | Default | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | *(unset)* | Unset means **offline mode**: templates and the deterministic router only. `QOPT_ANTHROPIC_API_KEY` is accepted as an alias. |
| `QOPT_LLM_MODEL` | `claude-opus-5` | |
| `QOPT_LLM_MAX_TOKENS_FORMULATE` | `16000` | per formulation call |
| `QOPT_LLM_MAX_TOKENS_EXPLAIN` | `1500` | per explanation call |
| `QOPT_LLM_TIMEOUT_S` | `90` | client timeout; the SDK also retries twice on 429/5xx |
| `QOPT_LLM_FALLBACKS` | `true` | request Anthropic server-side fallbacks; any rejection silently falls back to the plain call |
| `QOPT_ASSIST_TIMEOUT_S` | `180` | per-request timeout of the language model's check (`options.assist`); the SDK retries apply too |
| `QOPT_FORMULATION_WORKERS` | `2` | threads running background dry runs (`POST /v1/formulations`) |
| `QOPT_FORMULATION_TTL_S` | `3600` | how long a finished background dry run is kept (in memory; a restart loses it) |
| `QOPT_ASSIST_SECRET` | *(unset)* | the key a check is signed with (`server_mac`) and verified with at `POST /v1/jobs`; unset, a random key is made once in `<QOPT_DATA_DIR>/assist_signing.key` (mode 0600) and kept |

`QOPT_LLM_MAX_TOKENS_FORMULATE` defaults to `16000` in `app/config.py` (raised from `8192`): a traced
formulation (FORMULATOR_V4) quotes every sentence and writes a restatement, so it runs longer. It is a
ceiling, not a target. The formulation call is made only by `POST /v1/formulate` for an uploaded
table under `problem_type: "auto"`, synchronously: the request stays open for one model call, two
with the repair round. Behind a proxy that cuts requests at 60 s (the VS Code dev tunnel does), a
slow call can time out at the proxy: send the same body to `POST /v1/formulations`, which runs the dry
run in the background and is polled with `GET /v1/formulations/{id}`, or call the server directly.

The language model's check (`options.assist` on a named template's dry run, ASSIST_V1) is one more
call of the same size, made the same way, with its own timeout (`QOPT_ASSIST_TIMEOUT_S`). The
console runs it through `POST /v1/formulations`, so the tunnel never sees it. The pre-release live
runs (earlier drafts of ASSIST_V1, a handful of checks, not a benchmark) took about 8 to 19 s per
check, and about 24 to 30 s when the repair round ran. Background dry runs live in the server's
memory: at most 2 per tenant run at once, a finished one is kept for `QOPT_FORMULATION_TTL_S` (and at
most 100 are held in all; past that the oldest finished one goes first), a failed one is never reused
by a resend, and a restart loses them (the client runs the check again; a check abandoned by a
restart is not metered).

Every check is signed with the server's key, and `POST /v1/jobs` refuses one that no longer matches
(`ASSIST_SIGNATURE`). With `QOPT_ASSIST_SECRET` unset, the key is made on first use in
`<QOPT_DATA_DIR>/assist_signing.key` (mode 0600, readable by the server's user only) and kept across
restarts, so an issued check stays confirmable. Two servers that confirm each other's checks need
the same `QOPT_ASSIST_SECRET`. Deleting the file or changing the secret refuses every check issued
before (the customer runs the check again); a running server reads the key once, so restart it
after rotating. A key file this server did not write that is empty or shorter than 32 bytes is
refused (every check fails with `INTERNAL` until it is deleted or the secret is set), never used.
Back the file up with the data directory; it is not needed to read old results.

### Storage

| Variable | Default | Notes |
|---|---|---|
| `QOPT_DB_PATH` | `./qopt.db` | SQLite file. **The directory must already exist** — `run.py` refuses to start otherwise. |

### Auth

| Variable | Default | Notes |
|---|---|---|
| `QOPT_ADMIN_KEY` | *(unset)* | Required to serve `/v1/admin/*`. Unset (or empty) means every admin route answers `401`. `run.py` prints a warning at boot. |

### Service limits

There are no plans, tiers or per-tenant feature flags. Every API key gets every solver, every
template, the LLM path, the artifacts endpoint and the dashboard. These four variables are the
operational guards that remain — deployment-wide, identical for every tenant, and yours to set:

| Variable | Default | Notes |
|---|---|---|
| `QOPT_MAX_VARS` | `10000` | Largest compiled QUBO the box accepts, and the ONLY limit on problem size — the templates carry none, and `GET /v1/templates` derives each one's advertised ceiling from this value, so raising it widens what the service accepts and what it advertises in one move. A memory guard: the compiler builds a dense-ish BQM, so raising it past what your RAM affords turns a `422` into an OOM. Above it: `422 PROBLEM_TOO_LARGE_FOR_TIER` with `cap_kind: "deployment"`. |
| `QOPT_MAX_DATA_BYTES` | `8388608` | Largest serialized `data` in a single request body. A memory guard on the upload, not on problem size: the body is read into memory, parsed to Python objects, then re-serialized for the size check and again for `request_json`. Measured on the reference stack, peak RSS runs about **12.5× the raw payload** and holds flat from 0.6 MB to 9 MB, so the 8 MB default costs roughly 100 MB per in-flight request — budget for that times your expected concurrency before raising it. Above it: `422 VALIDATION_ERROR` naming the cap. |
| `QOPT_MAX_TIME_LIMIT_S` | `300` | Ceiling for `options.time_limit_s`. A larger request is **clamped, not rejected**, and the result carries a warning. Lower it if long jobs are starving short ones on a busy worker pool. |
| `QOPT_RATE_PER_MINUTE` | `600` | Per-tenant token-bucket capacity, refilled at rate/60 per second. Above it: `429 RATE_LIMITED` with `Retry-After`. |
| `QOPT_JOBS_PER_DAY` | *(unset)* | Daily jobs per tenant, counted from UTC midnight. Unset means **unlimited**, which is the shipped default; set it only if you need a cap. Above it: `429 QUOTA_EXCEEDED`, no `Retry-After`. |

Lowering any of them narrows the service for **everyone at once** — there is no per-customer
exception to grant, and no upgrade to sell. Raise them back and everyone widens together.

Auth is a separate matter and is untouched by all of this: an unknown or revoked key is `401`, and a
tenant with `disabled = 1` is `403 FORBIDDEN_TIER` on every authenticated route. `disabled` is the
only per-tenant switch the service has; set it with `PATCH /v1/admin/tenants/{id}`.

> The wire codes `FORBIDDEN_TIER` and `PROBLEM_TOO_LARGE_FOR_TIER` keep their historical names so
> existing clients keep parsing; neither has anything to do with plans any more.

### Server and workers

| Variable | Default | Notes |
|---|---|---|
| `QOPT_HOST` | `127.0.0.1` | Loopback by default. Put a reverse proxy in front rather than binding `0.0.0.0`. |
| `QOPT_PORT` | `8000` | |
| `QOPT_WORKER_CONCURRENCY` | `2` | asyncio consumers and thread-pool size. Must be ≥ 1. |
| `QOPT_LOG_LEVEL` | `INFO` | Controls QOPT's own JSON event stream, and is passed to uvicorn separately. `WARNING` suppresses the INFO lifecycle events. See [Logs](#logs). |

### Solver and compiler

| Variable | Default | Notes |
|---|---|---|
| `QOPT_EXACT_MAX_VARS` | `18` | Above this the exact solver refuses and `auto` routes to the annealer. Enumeration is 2ⁿ — raising this is expensive fast. |
| `QOPT_QAOA_MAX_VARS` | `24` | Hard cap on the QAOA backend on the CPU (Qiskit Aer) path. |
| `QOPT_QAOA_MAX_VARS_GPU` | `30` | Cap on the QAOA backend on the GPU (torch statevector kernel). Always subject to the memory guard: a model whose 2ⁿ statevector does not fit the free GPU memory is refused with the GB figure and the largest n the card affords (a 4 GB card: n = 27). |
| `QOPT_AUTO_GPU_SB` | `false` | When `true`, `auto` routes models with more than `QOPT_AUTO_GPU_SB_MIN_VARS` variables to simulated bifurcation (`sb`) on the GPU — only on a CUDA machine. `auto` never selects `qaoa`, `pt` or `sqa` in any configuration. |
| `QOPT_AUTO_GPU_SB_MIN_VARS` | `200` | The size above which the opt-in above applies. |
| `QOPT_GPU_LEASE_MAX_WAIT_S` | `300` | How long a GPU solve waits for the exclusive GPU lease before failing with `SOLVER_TIMEOUT` ("GPU queue was full"). See [GPU solvers](#gpu-solvers-the-lease-the-queue-wait-the-no-gpu-fallback). |
| `QOPT_SB_VARIANT` | `discrete` | Simulated-bifurcation variant: `discrete` (dSB) or `ballistic` (bSB). Per-job override: `options.sb_variant`. |
| `QOPT_SB_NUM_STEPS` | `1000` | SB integration steps (per-job `options.sb_num_steps`); capped to the time budget. |
| `QOPT_SB_DT` | `0.25` | SB step size (per-job `options.sb_dt`). |
| `QOPT_SB_REPLICAS` | `512` | Parallel SB replicas (doubled on models with penalized constraints; per-job `options.num_reads`); capped to GPU memory and the time budget. |
| `QOPT_SQA_TROTTER` | `16` | Simulated-quantum-annealing Trotter slices (even; per-job `options.sqa_trotter`). |
| `QOPT_SQA_NUM_SWEEPS` | `200` | SQA Monte Carlo sweeps (per-job `options.sqa_num_sweeps`); capped to the time budget. |
| `QOPT_SQA_BETA` | `20.0` | SQA fixed inverse temperature, in units of the model's RMS local field (per-job `options.sqa_beta`). |
| `QOPT_SQA_GAMMA0` | `2.0` | SQA initial transverse field, same units, ramped linearly to 1 % of itself (per-job `options.sqa_gamma0`). |
| `QOPT_SQA_REPLICAS` | `256` | Parallel SQA replicas (doubled on models with penalized constraints; per-job `options.num_reads`); capped to GPU memory and the time budget. |
| `QOPT_PT_REPLICAS` | `16` | Parallel-tempering replicas per temperature (doubled on models with penalized constraints; per-job `options.pt_replicas` or `options.num_reads`); capped to GPU memory and the time budget. |
| `QOPT_PT_TEMPS` | `16` | Temperatures in the parallel-tempering ladder (per-job `options.pt_temps`). The ladder itself is derived from the model: geometric in β between ends set by two documented acceptance targets, recorded as `betas` in `solver.params`. |
| `QOPT_PT_SWEEPS` | `20000` | Parallel-tempering sweeps, one accepted flip per chain each (per-job `options.pt_sweeps`); capped to the time budget. |
| `QOPT_PT_SWAP_INTERVAL` | `10` | Sweeps between replica-exchange rounds (per-job `options.pt_swap_interval`). The measured swap acceptance of every adjacent pair is recorded in `solver.params.swap_acceptance_rate`. |
| `QOPT_PENALTY_ALPHA` | `1.0` | Penalty multiplier. **Validated ≥ 1**; the separation proof requires it, and a smaller value is rejected at startup. |
| `QOPT_DEFAULT_TIME_LIMIT_S` | `60` | Used when a request omits `options.time_limit_s`. Always further clamped by `QOPT_MAX_TIME_LIMIT_S`. |

### Compiler verification and integer scaling

These five are the `QUBO_CORRECTNESS.md` § 6 settings. Leave them alone unless you are debugging a
specific compile.

| Variable | Default | Notes |
|---|---|---|
| `QOPT_VERIFY_EXHAUSTIVE_MAX` | `16` | Models at or below this size are certified by exhaustive enumeration during compilation. There is also a hard internal memory ceiling of 22 qubits. |
| `QOPT_VERIFY_SAMPLES` | `128` | Seeded energy-identity probes per compile. |
| `QOPT_SNAP_MAX_DENOM` | `1000000` | Decimal-snapping denominator limit. |
| `QOPT_SLACK_MAX_BITS` | `32` | Slack-width ceiling per inequality. |
| `QOPT_INT_SCALE_CAP` | `1000000000` | Integer-scaling ceiling; past it a constraint compiles unscaled and uncertified, with a warning. |

### Exact classical reference

Every job also solves its model with an exact classical method before compiling (enumeration,
knapsack dynamic program, Held-Karp, or HiGHS through `scipy.optimize.milp`) and reports it in
`quality.reference`; see [`QUANTUM_HONESTY.md`](QUANTUM_HONESTY.md#the-exact-classical-reference).

| Variable | Default | Notes |
|---|---|---|
| `QOPT_REFERENCE_TIME_LIMIT_S` | `10` | Seconds the reference may spend per job, further capped at 25 % of the job's time limit and 25 % of the time left; the solver gets what remains. `0` switches the reference off: models past the 18-variable enumeration then report `heuristic` again. A reference stopped by this limit is not reproducible run to run, and the result says so in `warnings[]`. |
| `QOPT_REFERENCE_DP_MAX_CELLS` | `20000000` | Largest knapsack DP table (items × (integer-scaled capacity + 1)), one byte per cell; past it the knapsack goes to HiGHS. `0` disables the DP. |
| `QOPT_REFERENCE_HELD_KARP_MAX_CITIES` | `12` | Largest tour Held-Karp proves exactly (cost roughly doubles per city; 12 cities take about 10 ms here; at most 16). Past it HiGHS proves (`optimal_milp`) or bounds (`bounded`) the tour. `0` disables Held-Karp. |
| `QOPT_REFERENCE_MILP_MAX_COLUMNS` | `200000` | Largest HiGHS model (variables plus product and bit columns); past it the reference is `skipped` with the reason. `0` disables HiGHS. |

### Retention

| Variable | Default | Notes |
|---|---|---|
| `QOPT_RETENTION_DAYS` | `0` | `0` keeps jobs forever. Any `N > 0` runs a purge tick every 24 h deleting terminal jobs older than N days. `usage_events` are never purged. |

Thirty-two settings in total. A validation failure (for example `QOPT_PENALTY_ALPHA=0.5`, a
a `QOPT_MAX_VARS` below 1, a non-positive `QOPT_MAX_TIME_LIMIT_S`, or a
non-finite `QOPT_GPU_LEASE_MAX_WAIT_S`) makes
`run.py` exit `2` with `error: invalid settings: …` before the server binds a port.

---

## First run

```bat
cd "C:\Users\MIMOS PROJECT\QOPT"
python -m pip install -r requirements.txt
set QOPT_ADMIN_KEY=<a long random secret>
set QOPT_DB_PATH=D:\qopt\data\qopt.db
python run.py
```

On an empty database the lifespan runs the migrations, seeds a `demo` tenant, and prints its key
once to stdout:

```
QOPT starting: mode=offline db=D:\qopt\data\qopt.db host=127.0.0.1 port=8000 workers=2
========================================================================
 QOPT demo tenant created: name=demo
 X-API-Key: qopt_sk_H1RJcQEAIGwXoJzjxuVWsvDAUa5seD4ZOVwTgGPH7hM
 This key is shown once. Store it now (rotate via the admin API).
========================================================================
```

The key goes to the console only; it is deliberately kept out of the JSON log. If you lose it, rotate
it (`POST /v1/admin/tenants/{id}/rotate-key`) or create another tenant.

Onboard real tenants over the admin API, or offline from the box:

```bat
python scripts\create_tenant.py --name acme-logistics
```

The name is the only argument: there is no plan to pick, and the new tenant can use everything
immediately.

### Upgrading a database from a build that had plans

Schema migration **2** drops the `tenants.tier` column, which no longer has a reader. It runs
automatically on the next boot (or on any `db.migrate()` call), is idempotent, and touches nothing
else: every tenant row, API key, job and usage event survives, and the `disabled` flag is untouched.

There is nothing to decide and no downgrade to worry about — with the plan table gone, a stored
`free` or `pro` could only ever be a trap for a future reader, which is why it is removed rather than
left dangling. Take a backup first anyway — see [Backup and restore](#backup-and-restore) — then:

```bat
python run.py
```

The boot log's `startup` line confirms the database it opened. To check the column is gone:

```bat
python -c "from app.store import db; c=db.connect('./qopt.db'); print([r[1] for r in c.execute('PRAGMA table_info(tenants)')])"
REM ['id', 'name', 'disabled', 'created_at']
```

Verify:

```bat
curl http://127.0.0.1:8000/healthz     REM {"status":"ok","mode":"offline","version":"1.0.0"}
curl http://127.0.0.1:8000/readyz      REM 200 when the DB and solver registry are up
python scripts\demo.py                 REM five solved problems, no network needed
```

---

## Running as a Windows service

`run.py` is a plain foreground process. Wrap it with a service supervisor; there are three sane
options.

### NSSM (simplest)

```bat
nssm install QOPT "C:\Users\ameer\AppData\Local\Programs\Python\Python310\python.exe" "run.py"
nssm set QOPT AppDirectory "C:\Users\MIMOS PROJECT\QOPT"
nssm set QOPT AppEnvironmentExtra QOPT_DB_PATH=D:\qopt\data\qopt.db QOPT_ADMIN_KEY=<secret> QOPT_HOST=127.0.0.1 QOPT_PORT=8000
nssm set QOPT AppStdout D:\qopt\logs\qopt.out.log
nssm set QOPT AppStderr D:\qopt\logs\qopt.err.log
nssm set QOPT AppRotateFiles 1
nssm set QOPT Start SERVICE_AUTO_START
nssm start QOPT
```

### Task Scheduler (no extra software)

Create a task that runs `python run.py` with **Start in** set to the quoted project directory,
trigger *At startup*, "Run whether user is logged on or not", and *Restart on failure* configured.
Set the environment in a wrapper `.bat` rather than in the task definition.

### Notes that apply to any supervisor

- **Quote the path.** `C:\Users\MIMOS PROJECT\QOPT` contains a space; every unquoted invocation of it
  will fail in a confusing way.
- Run under a dedicated low-privilege account that owns the database directory. It needs write access
  to the `.db` file *and* its directory (WAL creates `-wal` and `-shm` siblings).
- Keep `QOPT_HOST=127.0.0.1` and terminate TLS at IIS or nginx in front. QOPT speaks plain HTTP and
  does not implement TLS.
- **Restart safety is built in.** On boot, jobs that were mid-run when the process died are re-queued
  with `attempts += 1`; jobs still `queued` are left untouched (a restart must not poison a job that
  never ran); any queued job whose `attempts` exceeds 2 is failed `INTERNAL` as a poison guard. A
  restart during a solve is safe — worst case the customer's job runs again.
- Shutdown is graceful: consumers stop claiming, in-flight jobs get up to 30 s to finish.
- One process only. Do not run two instances against the same database file: the claim-next update is
  atomic so they would not corrupt each other, but the in-process rate limiter and metrics counters
  are per-process, so limits would effectively double.

---

## Backup and restore

The database is SQLite in **WAL** mode (`journal_mode=WAL`, `synchronous=NORMAL`, `busy_timeout=5000`).
WAL means there are up to three files — `qopt.db`, `qopt.db-wal`, `qopt.db-shm` — and **copying only
the `.db` file while the server is running gives you a corrupt or stale backup.**

Use SQLite's own online backup, which is consistent against a live writer:

```bat
sqlite3 "D:\qopt\data\qopt.db" ".backup 'D:\qopt\backups\qopt-2026-09-03.db'"
```

Or from Python, with no extra tooling:

```python
import sqlite3, datetime
src = sqlite3.connect(r"D:\qopt\data\qopt.db")
dst = sqlite3.connect(rf"D:\qopt\backups\qopt-{datetime.date.today()}.db")
with dst:
    src.backup(dst)        # consistent snapshot, safe while the server is running
dst.close(); src.close()
```

Schedule that daily and keep 30 days. Restore is a file copy back into place **with the service
stopped**; delete any stray `-wal` and `-shm` files from the restore target first.

A cold copy (service stopped) of all three files is also valid. If you must copy hot without
`.backup`, run `PRAGMA wal_checkpoint(TRUNCATE)` first and accept that anything written after the
checkpoint is lost.

**Verify a restore before you need it:** point a scratch instance at the copy
(`set QOPT_DB_PATH=…\qopt-restored.db`), boot it, and confirm `GET /readyz` and
`GET /v1/admin/tenants`. A backup you have never restored is a hypothesis.

What the file contains: tenants, hashed API keys, every job's request and result JSON (including the
problem text customers sent), usage events, and the schema version. Treat it as customer data —
encrypt the backup volume; QOPT does not encrypt at rest.

---

## Metering and invoicing

`services/metering.py::record()` is the single write path for every billing number. Nine metrics:

| Metric | Unit | Written |
|---|---|---|
| `llm_input_tokens` | tokens | per LLM call, both stages, **including on jobs that later fail** |
| `llm_output_tokens` | tokens | as above |
| `solver_wall_ms` | ms | per solve |
| `baseline_wall_ms` | ms | per baseline computation |
| `num_variables` | count | compiled binary variables per job |
| `num_reads` | count | annealer restarts / tabu reads / simulated-bifurcation replicas actually used |
| `shots` | count | QAOA shots (both execution paths) |
| `job_succeeded` | count | 1 per successful job |
| `job_failed` | count | 1 per failed job |

Failed jobs bill the work that ran — most importantly the LLM tokens spent before the failure. That
is intentional; the cost was incurred.

### Monthly export

```bat
curl -H "X-Admin-Key: %QOPT_ADMIN_KEY%" ^
  "http://127.0.0.1:8000/v1/admin/usage?from=2026-08-01&to=2026-08-31&format=csv" ^
  -o D:\qopt\billing\usage-2026-08.csv
```

Columns: `tenant_id,date,metric,qty`. One row per tenant × day × metric. Pivot on `metric`, sum
`qty`, and price it:

| Line item | Metric | Typical basis |
|---|---|---|
| Platform fee | — | per tenant, from `GET /v1/admin/tenants` |
| LLM usage | `llm_input_tokens` + `llm_output_tokens` | your Anthropic cost plus margin |
| Compute | `solver_wall_ms` + `baseline_wall_ms` | per solver-hour |
| Volume | `job_succeeded` (+ `job_failed` if you charge for it) | per job |
| Scale | `num_variables` | if you price by problem size |

Customers can self-serve the same numbers, scoped to themselves, at
`GET /v1/usage?from=…&to=…&format=csv` — give them that link when they query an invoice; the columns
are the seven roll-up metrics rather than the raw nine.

There is no payments integration by design. The export is the input to whatever you already invoice
with.

Reconciliation: `usage_events` rows are append-only and survive the retention purge, so the export
stays correct even after the jobs themselves have been deleted. Cross-check the monthly total against
`qopt_jobs_total` on `/metrics` — a large divergence means the process restarted (the metrics counters
are in-process and reset; the database is the ledger, always).

---

## Observability

### Logs

QOPT writes single-line JSON to stdout. `create_app()` attaches one handler to the `qopt` logger with
a bare `%(message)s` formatter, so **every line is one complete JSON object with no prefix** and is
parseable verbatim by a scraper. `propagate` is off, so uvicorn's own handler cannot double the lines,
and the handler is idempotent — building several apps in one process still yields one line per event.
Uvicorn's own access and error logs are untouched and remain in their usual format.

**`QOPT_LOG_LEVEL` controls this stream** (it is also passed to uvicorn separately by `run.py`).
`INFO`, the default, gives the full lifecycle; `WARNING` suppresses the INFO event stream entirely and
leaves only problems.

Captured from a cold boot with `QOPT_LOG_LEVEL=INFO` on an empty database, plus one knapsack job —
18 JSON lines, 0 unparseable, no duplicates:

```json
{"ts": "2026-09-03T06:50:37.161Z", "level": "INFO", "event": "startup", "request_id": null, "tenant_id": null, "job_id": null, "stage": null, "ms": null, "version": "1.0.0", "mode": "offline", "db_path": "…\loginfo.db", "worker_concurrency": 2}
{"ts": "2026-09-03T06:50:37.161Z", "level": "INFO", "event": "worker_started", "request_id": null, "tenant_id": null, "job_id": null, "stage": null, "ms": null, "concurrency": 2, "retention_days": 0}
{"ts": "2026-09-03T06:50:51.546Z", "level": "INFO", "event": "job_submitted", "request_id": "31a59c55-c0f3-425e-9078-041eacc9b5d7", "tenant_id": "6f354d891e8a488cb326221c5d56ea58", "job_id": "07eb2df6-4362-4acd-be0f-5c0269cfd54c", "stage": null, "ms": null, "problem_type": "knapsack"}
{"ts": "2026-09-03T06:50:51.556Z", "level": "INFO", "event": "job_started", "request_id": null, "tenant_id": "6f354d891e8a488cb326221c5d56ea58", "job_id": "07eb2df6-4362-4acd-be0f-5c0269cfd54c", "stage": "formulating", "ms": null, "attempts": 0}
{"ts": "2026-09-03T06:50:51.733Z", "level": "INFO", "event": "solver_chosen", "request_id": null, "tenant_id": "6f354d891e8a488cb326221c5d56ea58", "job_id": "07eb2df6-4362-4acd-be0f-5c0269cfd54c", "stage": "solving", "ms": null, "backend": "exact", "n_binary_vars": 15, "constrained": true}
{"ts": "2026-09-03T06:50:51.887Z", "level": "INFO", "event": "solved", "request_id": null, "tenant_id": "6f354d891e8a488cb326221c5d56ea58", "job_id": "07eb2df6-4362-4acd-be0f-5c0269cfd54c", "stage": "solving", "ms": null, "backend": "exact", "wall_ms": 123, "best_energy": -0.9361529350280762}
{"ts": "2026-09-03T06:50:51.908Z", "level": "INFO", "event": "stage_done", "request_id": null, "tenant_id": "6f354d891e8a488cb326221c5d56ea58", "job_id": "07eb2df6-4362-4acd-be0f-5c0269cfd54c", "stage": "solving", "ms": 154.151}
{"ts": "2026-09-03T06:50:52.004Z", "level": "INFO", "event": "job_succeeded", "request_id": null, "tenant_id": "6f354d891e8a488cb326221c5d56ea58", "job_id": "07eb2df6-4362-4acd-be0f-5c0269cfd54c", "stage": "explaining", "ms": 448.087}
```

Every line carries `ts`, `level`, `event`, `request_id`, `tenant_id`, `job_id`, `stage` and `ms`, plus
event-specific fields. The full event vocabulary from that boot, in order:

```
startup · startup_requeue · demo_tenant_seeded · worker_started        (lifespan)
job_submitted                                                          (API thread)
job_started · formulation_route · formulated · compiled · solver_chosen ·
solved · postprocessed · explained · job_succeeded,
interleaved with a stage_done line carrying that stage's `ms`
                                                                       (worker thread)
```

plus, on the problem paths, `job_failed`, `request_error`, `unhandled_error`,
`retention_purge` / `retention_purge_error`, `worker_claim_error`, `worker_stopped`,
`tenant_created`, `tenant_patched`, `tenant_key_rotated` and `metering_bad_qty`.

**Correlate worker lines by `job_id`, API lines by `request_id`.** `request_id` is populated only on
lines emitted on an HTTP request thread — in the capture above, `job_submitted` alone of the eighteen
(and, on the error paths, `request_error` and `unhandled_error`). Everything from `job_started` to
`job_succeeded` runs on a worker thread outside any request, and lifespan events run before there is
one, so both carry `"request_id": null` by design. The chain a customer cares about is therefore:
their `X-Request-Id` → the `job_submitted` line → its `job_id` → every subsequent line for that job.

At `QOPT_LOG_LEVEL=WARNING`, verified on a second cold boot running the same job plus one
unauthenticated request, the entire INFO stream is gone and the file contains exactly one JSON line:

```json
{"ts": "2026-09-03T06:51:36.854Z", "level": "WARNING", "event": "request_error", "request_id": "6d501764-3aa7-416a-a2cd-531a06481cc6", "tenant_id": null, "job_id": null, "stage": null, "ms": null, "error_code": "UNAUTHORIZED", "status": 401, "detail": "Missing X-API-Key header.", "path": "/v1/jobs"}
```

That is the right setting for a test run and the wrong one for production: use `INFO` on any
deployment you intend to support, and ship stdout to your collector. The lines are already JSON — do
not re-wrap them.

**What is never logged:** API keys (including the demo key), the admin key, and customer problem text.
`job_submitted` logs ids and `problem_type` only. Verified on the `INFO` capture above: no `qopt_sk_`
and no admin key appears in any of the eighteen JSON lines — the demo key occurs exactly once in the
whole of stdout, in the first-boot banner, which is not a log line. A 500 logs its traceback
server-side and returns an opaque body with no stack trace, no file path and no SQL. Do not add
logging that breaks this.

**Support triage.** Every response carries `X-Request-Id`, and the same value appears as `request_id`
on the API-thread log lines for that request. When a customer reports a problem, ask for the request
id and grep for it; if it was a submit, take the `job_id` off the `job_submitted` line and grep again
to get the whole pipeline. For a job, `GET /v1/jobs/{id}` gives per-stage timings that show where the
time went, and
`GET /v1/jobs/{id}/artifacts` (pro and up) gives the compiled model, the penalty weights and the
compiler's verification block.

### Metrics

`GET /metrics` serves Prometheus text (no auth). Five series:

| Series | Type | Labels |
|---|---|---|
| `qopt_jobs_total` | counter | `status` = succeeded \| failed \| cancelled |
| `qopt_queue_depth` | gauge | — |
| `qopt_llm_tokens_total` | counter | `direction` = input \| output |
| `qopt_solver_ms_total` | counter | `backend` = exact \| annealer \| tabu \| pt \| sb \| sqa \| qaoa |
| `qopt_http_requests_total` | counter | `code` |

A series appears only once it has been incremented at least once — on an offline deployment
`qopt_llm_tokens_total` is simply absent, and so is `qopt_solver_ms_total{backend="qaoa"}` until
someone runs QAOA. Configure your alerts to tolerate an absent series.

All counters are **in-process** and reset on restart. Use `increase()` / `rate()`, never absolute
values, and treat the database as the ledger of record.

Worth alerting on: `qopt_queue_depth` sustained above `QOPT_WORKER_CONCURRENCY` (jobs are backing up);
`rate(qopt_jobs_total{status="failed"})` rising; `qopt_http_requests_total{code="429"}` rising (a
tenant is hitting a limit — decide whether to raise it); `/readyz` non-200.

Scrape config:

```yaml
scrape_configs:
  - job_name: qopt
    static_configs: [{targets: ["127.0.0.1:8000"]}]
    metrics_path: /metrics
```

`/metrics`, `/healthz`, `/readyz`, `/docs` and `/openapi.json` are unauthenticated. Keep them
reachable only from the proxy and your monitoring network.

---

## Retention

`QOPT_RETENTION_DAYS` defaults to `0`, which keeps everything forever. Set it to a real number for any
deployment holding customer data.

With `N > 0`, a worker tick every 24 h (and once at startup) deletes **terminal** jobs — `succeeded`,
`failed`, `cancelled` — older than N days, along with their stored request JSON, IR, artifacts and
result. Queued and running jobs are never touched. `usage_events` are **never** purged, so billing
history survives the deletion of the jobs it refers to.

```
QOPT_RETENTION_DAYS=90
```

Choose N against two facts: the request and result JSON contain the customer's problem data, and once
purged a job's result is unrecoverable — customers who need long-term records must store the result
themselves. Announce the value in your terms of service; a change takes effect at the next tick.

The purge is logged as `retention_purge` with the row count (an `INFO` event, so see the logging
caveat above).

---

## Data privacy

**In LLM mode, your customers' problem text is sent to Anthropic.** When `ANTHROPIC_API_KEY` is set
(and the request did not ask for `"llm": "offline"`), the formulation call transmits the submitted
`problem_text` with a summary of the uploaded table (below) to the Anthropic API, and the explanation
call transmits the `problem_text` and the result payload: the decoded solution, the objective, the
KPIs, the quality block, any violations, the solver backend and device that ran, and an attribution
summary of who produced the answer (copies of those same numbers). Handle that in your privacy notice and your customer contracts before
you enable a key.

**A traced formulation also sends a summary of the uploaded table.** When `POST /v1/formulate` reads
an uploaded table under `problem_type: "auto"` (FORMULATOR_V4), the formulation call sends the
`problem_text` and, from the table: each column's name and type with its blank count (up to 200
columns), the row count, the first 5 rows (cells cut at 80 characters), a second file's row count and
up to 12 of its column names if one came, the distinct values of every text column (at most 200 per
column and, apart from values the text itself mentions, 2 000 in total), and the minimum and maximum
of each numeric column (a numeric ID column — whole, distinct numbers under a name such as `id`,
`code` or `sku` — is listed like a text column). Nothing else from the table is sent by that call.
`options.llm: "offline"` refuses it (`NO_LLM_AVAILABLE`) instead of sending anything. Confirming the
trace (`POST /v1/jobs` with `confirmed_trace`) makes no formulation call, and a job whose `data` is a
JSON object never reaches the formulation model.

**The language model's check also sends a brief of the customer's data.** When a dry run asks for
it (`options.assist`, ASSIST_V1), the check call sends the `problem_text` and, from the data of the
template the customer chose: its figures (capacity; budget_k and risk_aversion; n_slots), up to 200
rows with their names and per-row attributes (an item's weight and value, an asset's expected
return, a task's allowed slots), the size and the range of variances of a covariance matrix, a TSP
distance matrix in full up to 20 cities (else its size and range), up to 400 edges or conflict
pairs, and for a custom model its sense, its yes/no variables' names and meanings, its bounded
integer variables' names, meanings and bounds, up to 200 objective terms with the counts of linear
and quadratic terms and the constant, and up to 100 constraints (20 terms each); up to 200 row names
are listed again as the index, the ones the text mentions first. Nothing else from the data is sent
by that call. `options.llm: "offline"`
refuses it (`NO_LLM_AVAILABLE`) instead of sending anything, and confirming the check
(`POST /v1/jobs` with `confirmed_assist`) makes no model call.

**The bundled console has a language-model switch.** It starts on, in the header, and is kept per
browser: while it is on, every Preview is such a check and every solve sends its result for the
explanation, and a line under the header says so. Switched off, the console sends
`options.llm: "offline"` on every request and nothing leaves the machine through it.

**For sensitive data, run offline.** Leave `ANTHROPIC_API_KEY` unset — `GET /healthz` will report
`"mode": "offline"` — and nothing leaves the machine. `anthropic` is imported lazily and only from
`app/llm/client.py`, so with no key there is no client and no network call at all. The full pipeline,
all five templates, the compiler, the solvers, the feasibility audit, the baseline and the
deterministic explanations work identically offline; only the formulation engine and the check are
unavailable: an uploaded table under `problem_type: "auto"`, or a dry run with `options.assist`, is
refused with `NO_LLM_AVAILABLE` (name the template and map its columns, or drop the option), while a
trace or a check confirmed earlier still solves.

Per-request control without turning the key off: send `"options": {"llm": "offline"}`. There is no
per-tenant LLM switch any more — the plan flag that used to provide one is gone, so if a customer
must never reach Anthropic, either run a deployment without a key for them or make the offline option
part of your integration. Either way, the **fast path** (`problem_type` + `data`) never uses the
LLM to build the model; with a key it calls it for the explanation unless the request sends
`options.llm: "offline"` or `options.explain: false`, and for a check only when it sends
`options.assist`.

**At rest, problem data is not encrypted.** `jobs.request_json`, `ir_json`, `artifacts_json` and
`result_json` are stored as plaintext JSON in the SQLite file. Protect it with filesystem and volume
encryption (BitLocker), restrict the directory to the service account, encrypt your backups, and set
`QOPT_RETENTION_DAYS`.

**Credentials.** API keys are stored sha256-hashed and shown exactly once; a lost key is rotated, not
recovered. Rotation revokes the old key in the same transaction, so it starts failing with `401`
immediately — coordinate with the customer before rotating. The admin key is a single shared secret
compared in constant time; keep it out of source control and rotate it by restarting with a new value.

### Enterprise roadmap — what is deliberately not shipped

Security is **pilot-grade by design**, and an independent security review found zero critical and zero
major findings against that scope. State the following plainly to any prospect asking for an
enterprise security review, rather than implying it is present:

- **No SSO** — no OIDC, no SAML, no directory integration.
- **No per-user identity** inside a tenant: one API key represents the whole tenant, so there is no
  RBAC and no per-user audit trail. Actions are attributable to a tenant, not a person.
- **A single admin secret** (`QOPT_ADMIN_KEY`) for all administrative operations. No second
  credential, no admin key rotation flow, no approval workflow.
- **No encryption at rest** for problem data or results (see above).
- **No TLS in the application** — expected at the reverse proxy.
- **Rate-limit state is in-process** and resets on restart.

These are on the enterprise roadmap and land with the Postgres migration below, not before. The
compensating controls that *do* exist today are: hashed rotatable keys, tenant scoping enforced at the
repository layer (a foreign tenant's job is indistinguishable from a missing one), constant-time admin
comparison, input size caps, per-tenant rate limits and daily quotas, opaque error bodies with no
stack traces, and retention.

---

## Scaling and the swap seams

**Today's ceiling:** one process, one SQLite file, `QOPT_WORKER_CONCURRENCY` concurrent jobs. Tens of
concurrent jobs is the honest number. SQLite in WAL mode handles many readers and one writer; the
binding constraint in practice is CPU in the solver threads, not the database.

**Symptoms that you have outgrown it:** `qopt_queue_depth` sustained above your worker concurrency;
`database is locked` in the logs (the busy timeout is 5 s); solver wall times rising while the
problems stay the same size; or a customer asking for an availability SLA.

**First, the cheap moves.** Raise `QOPT_WORKER_CONCURRENCY` toward the core count (the annealer, Aer
and numpy release the GIL in C extensions, so threads genuinely parallelise); put the database on a
local SSD, never a network share; lower `QOPT_MAX_TIME_LIMIT_S` if long jobs are starving short
ones; move the machine's cores up before you move its architecture.

**Then, the migration.** It was designed for from the first commit, and it is two seams:

### Seam 1 — the repository layer

`app/store/` is the only module that speaks SQL. `jobs.py`, `tenants.py` and `usage.py` expose
function-level operations (`insert_job`, `get_job`, `list_jobs`, `claim_next`, `transition`,
`append_event`, `rollup`, …) and **every read takes `tenant_id` as a parameter** — scoping is
structural, not a convention a new backend could forget. Nothing above `store/` composes SQL. A
Postgres port is a reimplementation of those functions plus the same versioned migration list; the
API, the pipeline, the worker and the templates do not change.

Take with you: the tenant-scoped signatures, the keyset pagination on `(created_at, id)`, and the
opaque base64 cursor.

### Seam 2 — claim-next

The worker does not hold a queue in memory. It claims with an atomic
`BEGIN IMMEDIATE; UPDATE jobs SET status='formulating' … WHERE status='queued' …`, so exactly one
claimer wins a job — already the semantics a multi-process deployment needs. Two ways forward:

- **Postgres only:** replace the claim with `SELECT … FOR UPDATE SKIP LOCKED` and run N processes
  against one database. No queue product, no code above the store layer changes.
- **External queue** (Redis, RabbitMQ, SQS): publish on submit (the worker's `notify()` call site is
  the hook), consume in the worker loop, and keep the database claim as the idempotency guard so a
  redelivered message cannot run twice.

The startup re-queue of mid-run jobs and the `attempts > 2` poison guard already handle a consumer
dying mid-job. Keep both.

### What else changes when you go multi-process

| Concern | Today | After |
|---|---|---|
| Rate limit and quota | in-process token bucket + a jobs-table count | move the bucket to Redis, or accept per-process limits and divide `QOPT_RATE_PER_MINUTE` by the process count |
| `/metrics` | in-process counters, one endpoint | scrape every instance and aggregate, or push to a shared collector |
| Demo-tenant seeding | first empty-DB boot | keep it to one bootstrap step; it is idempotent (it only seeds when the tenants table is empty) but a shared bootstrap is cleaner |
| Retention purge | every process ticks it | run it as a single scheduled job |
| Solver capacity | threads in one process | this is the real reason to scale out: solve time is CPU-bound |

### Real quantum hardware

The `hardware` slot in `GET /v1/solvers` is the same kind of seam. A D-Wave Leap or IBM Runtime
adapter is one file implementing `SolverBackend` (`name`, `is_quantum_circuit`,
`solver_class` — declare the reserved value `quantum_hardware` — and `device`, `capabilities()`,
`solve()`) plus one entry in the `SOLVERS` dict in `app/solvers/select.py`. Nothing else gates it: the
moment it is registered it is available to every tenant. Until then `hardware` resolves to a `403`
saying no adapter is installed, and `mode` on every result stays `"simulated"`. Read
[`QUANTUM_HONESTY.md`](QUANTUM_HONESTY.md) before promising a date.

---

## GPU solvers: the lease, the queue wait, the no-GPU fallback

Four backends use the GPU when the machine has one: `pt` (parallel tempering, PyTorch/CUDA — a plain
classical heuristic, `solver_class: classical`, that runs on the GPU only because its replicas ×
temperatures are batched), `sb` (simulated bifurcation, PyTorch/CUDA), `sqa` (simulated quantum
annealing, PyTorch/CUDA, one CUDA graph per Monte Carlo sweep) and `qaoa` (a torch statevector kernel;
`qiskit-aer-gpu` is Linux-only and is not used). All four are classical computation — see
[`QUANTUM_HONESTY.md`](QUANTUM_HONESTY.md). All four contend for **one** lease. What an operator needs
to know:

**Requirements.** An NVIDIA GPU with a driver that supports CUDA 12.1 and the pinned torch build
(`torch==2.5.1+cu121`, install command in `requirements.txt`). Check with:

```bat
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

`GET /v1/solvers` shows what the process resolved at start-up: every row carries `device` (`cpu` or
`cuda`) and `solver_class`. The reference machine is a 4 GB RTX 3050 Laptop GPU (driver 592.82).

**One GPU method at a time.** Every GPU solve runs under a process-wide lease
(`app/solvers/_gpu.py`): two GPU jobs — any pair of `pt`, `sb`, `sqa`, `qaoa`, the same backend twice
included — never overlap on the device. Four backends now queue on that one lease: a deployment that
offers `pt` beside `sb` and `sqa` should expect longer queue waits per GPU job, not more GPU
throughput, and size the worker pool accordingly (next paragraph).
CPU backends (`exact`, `annealer`, `tabu`) and the classical baseline are not gated by it. On release
the lease clears the failed solve's traceback frames if there was one, drops its tensors, synchronizes
the device and calls `torch.cuda.empty_cache()`, so the next method starts on a clean card whether the
previous one succeeded or failed.

**A waiting GPU job holds its worker slot.** The lease is taken inside the solve, on one of the
`QOPT_WORKER_CONCURRENCY` pool threads, so a job queued for the GPU occupies that thread for as long
as it waits (up to `QOPT_GPU_LEASE_MAX_WAIT_S`). With the default pool of 2 and two GPU jobs in
flight — one running, one queued — no slot is left for CPU jobs until a GPU job finishes. If GPU
jobs are common on your deployment, size the pool as *CPU concurrency + expected queued GPU jobs*
(e.g. `QOPT_WORKER_CONCURRENCY=3`), keep `QOPT_AUTO_GPU_SB=false` so only explicit requests reach
the GPU, or lower the wait cap. A waiting job is cancellable: the wait polls the job's cancel flag
every 0.25 s and a cancelled job ends as `cancelled` at once. The lock is unordered (a plain
`threading.Lock`, no FIFO guarantee); with a pool of 2 there is at most one waiter, so the wait cap
bounds it. A graceful shutdown waits for in-flight solves, including a job still queued for the GPU,
up to the same cap — cancel queued GPU jobs first if you need a fast stop.

**The queue wait is measured, reported and not charged.** The solver's `time_limit_s` clock starts
when the lease is *acquired*. The time a job spent waiting for the lease is reported per job as
`solver.gpu_queue_wait_ms` (also in `solver.params`) and logged as `gpu_lease_acquired` with
`wait_ms`; the stages after the solve keep the budget share they would have had. A wait above
`QOPT_GPU_LEASE_MAX_WAIT_S` (300 s) fails the job at the `solving` stage with `SOLVER_TIMEOUT` and a
customer-readable detail ("The GPU queue was full …"), pointing at the CPU solvers. If you see that in
the logs, GPU demand exceeds one card: lower GPU use (`QOPT_AUTO_GPU_SB=false`, steer customers to
`tabu`/`annealer`) or add a second process on a second card.

**No GPU, no surprise.** On a machine without a CUDA device, or if `torch.cuda.is_available()` is
false at solve time, `pt`, `sb` and `sqa` run on the CPU (torch) and `qaoa` on Qiskit Aer (CPU). Each such result
records `solver.device: "cpu"` and appends a warning to `warnings[]` — never a silent fallback and
never a fake `"cuda"`. `exclusive_gpu` is `true` only for solves that actually ran under the lease
on the card. The torch CPU fallbacks of `pt`, `sb` and `sqa` still run under the same lease (two torch
CPU runs would oversubscribe every core and make the budget pilot meaningless), so on a CPU-only deployment
`gpu_queue_wait_ms` measures that queue and the wait-cap message says "shared torch solver slot";
`qaoa`'s Aer fallback takes no lease.

**Memory.** QAOA needs 2ⁿ amplitudes: the guard estimates `2ⁿ × (8 + 4 + 8)` bytes (complex64) against
`torch.cuda.mem_get_info()` before allocating and refuses with `PROBLEM_TOO_LARGE_FOR_TIER` naming the
GB figure and the largest n the card affords (n = 27 on 4 GB). SB needs the (n+1)² coupling matrix
(400 MB at n = 10 000) plus a few floats per replica; replicas are cut to fit before anything is
allocated. `pt` needs the same (n+1)² matrix plus 16 floats per spin per chain (chains = replicas ×
temperatures; 64 B × 10 001 × 16 chains ≈ 10 MB for the one-replica floor at n = 10 000); the guard
runs before the first tensor, refuses with `PROBLEM_TOO_LARGE_FOR_TIER` naming the largest n the card
affords when even the floor does not fit, and otherwise cuts the replicas (`memory_capped` in
`solver.params`). Other processes on the same GPU (a desktop compositor, a browser) shrink the free figure.

**Reproducibility.** Same seed, same GPU model, same torch build → identical samples; the torch version
and the device name are recorded in `solver.params`. Across GPU models bit-identical results are not
promised.

**Benchmarks.** `python scripts/bench_solvers.py` runs one compiled QUBO through every backend the
machine supports under an equal time budget and writes `docs/benchmarks/bench_solvers.{csv,md}`, with
the classical `tabu` row beside every GPU row and the GPU-classical `pt` row compared against `sb` and
`sqa` on the same card. Re-run it after a driver, torch or GPU change and
commit the tables.

### The GPU watchdog: checking and repairing the CUDA connection

`app/services/gpu_watchdog.py` runs inside the server and checks the GPU every
`QOPT_GPU_WATCHDOG_INTERVAL_S` (60 s). torch keeps CUDA state **per process**, so once a process
loses the GPU (it booted before the WSL GPU bridge was up, or a Windows driver reset or a sticky
kernel error broke the CUDA context) that process never gets it back. The watchdog repairs it in
this order:

1. **Probe** a 256×256 matmul on the device and compare it with the CPU answer. The probe takes the
   GPU lock without waiting: if a solve holds the lock, that tick is skipped. It is bounded by
   `QOPT_GPU_WATCHDOG_PROBE_TIMEOUT_S`.
2. **Soft repair** after a CUDA error: `gc.collect`, `empty_cache`, `ipc_collect`, then probe
   again. Status `recovered` if that fixed it.
3. **Fresh-process probe:** a new interpreter runs the same check.
   * If it **works**, this process is broken (`needs_restart`). Once no job is running and the
     lease is free, the watchdog stops the worker and `os.execv`s the same command line. The PID,
     environment (including `QOPT_ADMIN_KEY`) and cwd stay the same, and mid-run jobs are re-queued
     at startup. The restart runs at most once per `QOPT_GPU_WATCHDOG_RESTART_COOLDOWN_S` (900 s).
     If a job is stuck in the dead context, the watchdog restarts anyway after
     `QOPT_GPU_WATCHDOG_RESTART_MAX_DEFER_S` (900 s).
   * If it **fails** too, the driver or WSL is down (`gpu_unreachable`), and the app cannot repair
     that. GPU solvers fall back to the CPU with their warning. The fresh probe is retried with
     backoff (doubling up to 30 min), and a success triggers the restart above.

Where to look:

* `GET /healthz/gpu` (no auth): status, probe latency, free/total device memory, last error and
  the last 20 repairs. It returns 200 when healthy and 503 otherwise, so an uptime checker can
  alert on it.
* `POST /v1/admin/gpu/check` (admin key): run a check now, including the fresh-process probe.
* Metrics `qopt_gpu_healthy`, `qopt_gpu_watchdog_consecutive_failures` and
  `qopt_gpu_watchdog_repairs_total{action,ok}`.
* Log events `gpu_watchdog_probe_failed`, `gpu_watchdog_repair`, `gpu_watchdog_process_broken`,
  `gpu_watchdog_gpu_unreachable`, `gpu_watchdog_restart_deferred` and
  `gpu_watchdog_restarting`.

Set `QOPT_GPU_WATCHDOG_SELF_RESTART=false` to keep the diagnosis but restart by hand, or set
`QOPT_GPU_WATCHDOG_ENABLED=false` to turn the watchdog off. The self-restart assumes a
single-process `uvicorn`/`run.py` launch. Under `--reload` or `--workers N`, turn it off and let the
supervisor restart the server.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| GPU jobs run on the CPU with the "No CUDA device" warning, or fail at `solving` with a CUDA error | the process lost its CUDA context, or the driver/WSL GPU bridge is down | check `GET /healthz/gpu`: `needs_restart` repairs itself when the box is idle. For `gpu_unreachable`, run `/mnt/c/Windows/System32/nvidia-smi.exe`, and if that fails too, run `wsl --shutdown` from Windows |
| A job fails at `solving` with `SOLVER_TIMEOUT` "The GPU queue was full" | more GPU jobs than one card can serialize inside `QOPT_GPU_LEASE_MAX_WAIT_S` | lower GPU demand (`QOPT_AUTO_GPU_SB=false`, point customers at `tabu`/`annealer`), raise the wait cap, or add a card |
| `sb`/`qaoa` results say `"device": "cpu"` with a "No CUDA device" warning | torch cannot see a GPU (no card, driver too old for CUDA 12.1, or a CPU-only torch build) | run the torch check above; reinstall torch from the CUDA index in `requirements.txt` |
| `qaoa` fails with `PROBLEM_TOO_LARGE_FOR_TIER` naming a GB figure | the 2ⁿ statevector does not fit the free GPU memory | the message states the largest n this card affords; use `sb`, `tabu` or `annealer` above it |
| `error: directory for QOPT_DB_PATH does not exist` | the parent directory is missing | create it; QOPT will not |
| `warning: QOPT_ADMIN_KEY is not set` and every admin route `401`s | no admin key | set `QOPT_ADMIN_KEY` and restart |
| Jobs sit in `queued` | no worker running, or the pool is saturated | check for `worker_started`; check `qopt_queue_depth`; raise `QOPT_WORKER_CONCURRENCY` |
| `/readyz` `503` with `"reason": "OperationalError"` | database unreachable, locked or the file was removed | check the path, the permissions and the disk |
| Everything `401`s after a rotation | the old key was revoked in the same transaction | issue the new key to the customer; there is no grace period |
| A tenant sees `429 QUOTA_EXCEEDED` | you set `QOPT_JOBS_PER_DAY` | it resets at UTC midnight; raise or unset the variable to lift it for everyone |
| Results carry `"time_limit_s … clamped to 300"` | the request asked for more than `QOPT_MAX_TIME_LIMIT_S` | expected; raise the variable or lower the request |
| `certificate` is `heuristic` where you expected `optimal` | no exact reference certified or bounded the answer: `quality.reference.status` / `.reason` say why (skipped for budget or size, error, a time limit with no bound), or the answer is infeasible | read `quality.reference.reason`; give the job more `time_limit_s` (the reference gets 25 % of it) or raise `QOPT_REFERENCE_TIME_LIMIT_S`; see `QUANTUM_HONESTY.md` — this is honesty, not a bug |
| `500 INTERNAL` with an opaque body | by design — no traces on the wire | take the `X-Request-Id` from the response and grep the server log for the `unhandled_error` line |
| Logs show only warnings and errors | `QOPT_LOG_LEVEL` is set to `WARNING` (or higher) | set `QOPT_LOG_LEVEL=INFO` and restart; see [Logs](#logs) |
