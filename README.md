# QOPT — a quantum-optimization backend with an LLM front door

QOPT turns your dataset plus a one-sentence objective into an audited, explained optimization answer,
over a multi-tenant REST API.

```
your dataset + a one-sentence objective (or a model you build yourself)
   -> a template builds a strictly-validated optimization model (IR) from your data; for an uploaded
      table an LLM route (Claude) can draft a traced model you confirm before anything is solved -
      that route exists but has NOT been validated: its QA suite (qa/formulation_suite) has not been run
   -> a deterministic compiler lowers the model to a QUBO with provable penalty weights
   -> a pluggable solver layer runs it (exact enumeration, simulated annealing or tabu on the CPU;
      parallel tempering, simulated bifurcation or simulated quantum annealing on the GPU; QAOA on a simulator)
   -> the answer is decoded back into your domain, re-checked against your ORIGINAL constraints,
      repaired if needed, and compared with a quick classical baseline and an exact classical
      reference; the best is returned, and the result says which method produced it
   -> and narrated into a recommendation your operations team can read.
```

Everything runs as async jobs behind `/v1`, with hashed API keys, per-tenant metering, and a
transparency endpoint that hands a skeptical buyer the exact model that was solved. **There are no
plans or tiers**: every API key gets every solver, every template, the LLM path, the artifacts
endpoint and the dashboard. The only limits are deployment-wide operational guards the operator
sets — see [Service limits](#service-limits) and `docs/SPEC.md` section 8.3.

## Who it is for

| Vertical | Templates | What you get |
|---|---|---|
| Logistics / delivery | `tsp`, `scheduling` | shortest closed routes, shift and slot assignment |
| Finance / asset management | `portfolio` | k-of-n selection balancing return against risk, auditable formulation |
| Manufacturing / procurement | `knapsack`, `scheduling` | load and packing decisions, job-to-machine assignment |
| Network / energy | `maxcut` | two-way partitioning, segmentation, load splitting |
| Anything else | `generic` | your own quadratic model over binary and bounded-integer variables, or an LLM-formulated one |

See [`docs/TEMPLATES.md`](docs/TEMPLATES.md) for each template's data schema, an example prompt and a
real captured result.

## Why it is a product and not a demo

- **Trust is the feature.** Every answer carries a feasibility audit against your original
  constraints, a classical baseline it was compared with, the exact classical reference the job
  attempted on the same model (`quality.reference.status` says when it was skipped or stopped at its
  time limit), a `certificate` (`optimal`, `optimal_milp`, `bounded` or `heuristic`), the full model
  that was solved, and a seeded run (it repeats under the same seed unless the time limit cut the
  solver's reads short; the reads actually run are in `solver.params`). If the classical baseline or
  the exact reference beats the solver's own answer, you get the better answer, and the result says
  which method produced it (`solution.produced_by`), what the solver's own answer was
  (`quality.solver_objective`) and by how much it lost.
  The audit re-checks *the constraints you stated* — a `generic` model may decide a bounded quantity
  per entity (`{"lower": 14, "upper": 19, "bits": 3}`) and the audit reports the total as an amount,
  not as the bit pattern the QUBO was built from.
- **Multi-tenant from the first commit.** Rotatable sha256-hashed API keys, tenant-scoped queries at
  the repository layer, cross-tenant reads that 404 like a missing job.
- **Billing-grade metering** through a single write path, with `GET /v1/usage` for customers and a
  cross-tenant CSV export for invoicing.
- **A dry run before you pay.** `POST /v1/formulate` returns the model and a compile preview with no
  solve and no charge for solver time.
- **Demoable with no network.** With no `ANTHROPIC_API_KEY` set, the identical pipeline runs
  end-to-end on deterministic offline formulation for all five templates.

## 5-minute Windows quickstart

The project path contains a space — always quote it.

```bat
cd "C:\Users\MIMOS PROJECT\QOPT"
python -m pip install -r requirements.txt
set QOPT_ADMIN_KEY=change-me-to-a-long-random-secret
python run.py
```

`python run.py` is the entry point (Python 3.10 on Windows; use `python`, not `py`). On the first
boot against an empty database it seeds a `demo` tenant and prints its key once (the database path
and port on the first line echo your settings):

```
QOPT starting: mode=offline db=./qopt.db host=127.0.0.1 port=8000 workers=2
INFO:     Started server process [10156]
INFO:     Waiting for application startup.
========================================================================
 QOPT demo tenant created: name=demo
 X-API-Key: qopt_sk_H1RJcQEAIGwXoJzjxuVWsvDAUa5seD4ZOVwTgGPH7hM
 This key is shown once. Store it now (rotate via the admin API).
========================================================================
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Copy that key. It is printed to standard output exactly once and is never written to the structured
log; if you redirect standard output to a file, that file holds it.

### Solve something

`scripts/demo.py` boots its own in-process server and solves one canned problem per template with no
key and no network:

```bat
python scripts\demo.py
```

Real output from that script (in-process server, offline mode; captured 2026-09-24, abridged):

```
QOPT 1.0.0 at http://127.0.0.1:58339 - mode: offline

== tsp  (job b4cfe3e2, succeeded, 1.9s)
   tour: Kuala Lumpur -> Melaka -> Johor Bahru -> Kuantan -> George Town -> Ipoh
   objective: 1570   feasible: True   source: solver   produced by: annealer
   solver: annealer (36 binary vars, 1802 ms, mode simulated)
   baseline: nearest_neighbour_2opt = 1570   gap vs baseline: 0   certificate: optimal
   exact reference: 1570 (held_karp, proven_optimal)   QUBO path: 1570
   warnings: 1
   caveat: Computed on a classical computer, not on quantum hardware. In this job, simulated annealing
   (the annealer), a classical heuristic, ran on the CPU against the compiled QUBO; the classical
   nearest-neighbour + 2-opt baseline and the exact classical reference (Held-Karp) ran on the
   original model. The answer shown was produced by the annealer. Solutions are audited for
   feasibility; optimality is certified only where marked.
...
5 of 5 problems solved; none ran on quantum hardware (each caveat above names the methods that ran in its job).
```

### Your first call

With the server running and your demo key in hand (httpx is already a dependency):

```python
import time, httpx

KEY = "qopt_sk_H1RJcQEAIGwXoJzjxuVWsvDAUa5seD4ZOVwTgGPH7hM"   # the key printed on first boot
c = httpx.Client(base_url="http://127.0.0.1:8000", headers={"X-API-Key": KEY}, timeout=60)

job = c.post("/v1/jobs", json={
    "problem_type": "knapsack",
    # both halves are required: the sentence says WHAT to optimize and in which
    # direction, the dataset supplies the numbers it is optimized over
    "problem_text": "Maximise the total value loaded into the van without exceeding its capacity.",
    "data": {
        "items": [
            {"name": "Electronic components", "weight": 25, "value": 650},
            {"name": "Frozen durian",         "weight": 35, "value": 550},
            {"name": "Palm oil samples",      "weight": 30, "value": 400},
            {"name": "Batik textiles",        "weight": 40, "value": 300},
            {"name": "Rubber gloves",         "weight": 20, "value": 250},
            {"name": "Herbal supplements",    "weight": 15, "value": 200},
            {"name": "Edible bird nest",      "weight": 10, "value": 480},
            {"name": "Pewter giftware",       "weight": 22, "value": 310},
        ],
        "capacity": 100,
    },
    "options": {"seed": 42, "time_limit_s": 30},
}).json()                                   # 202 {"job_id": ..., "status": "queued", "links": {...}}

while c.get(f"/v1/jobs/{job['job_id']}").json()["status"] not in ("succeeded", "failed", "cancelled"):
    time.sleep(0.25)

result = c.get(f"/v1/jobs/{job['job_id']}/result").json()
print(result["solution"]["domain"]["selected"])   # ['Electronic components', 'Frozen durian',
                                                  #  'Palm oil samples', 'Edible bird nest']
print(result["objective_value"], result["quality"]["certificate"])   # 2080.0 optimal
```

The same thing with curl:

```bat
curl -X POST http://127.0.0.1:8000/v1/jobs ^
  -H "X-API-Key: qopt_sk_..." -H "Content-Type: application/json" ^
  -d "{\"problem_type\":\"knapsack\",\"problem_text\":\"Maximise the total value loaded.\",\"data\":{\"items\":[{\"name\":\"Edible bird nest\",\"weight\":10,\"value\":480}],\"capacity\":100},\"options\":{\"seed\":42}}"

curl -H "X-API-Key: qopt_sk_..." http://127.0.0.1:8000/v1/jobs/<job_id>/result
```

Every job needs **both** a complete dataset and a sentence stating the optimization direction; the
exact shape for each problem type, and what file to upload, are in
[`docs/DATASET_FORMAT.md`](docs/DATASET_FORMAT.md).

Every endpoint, every error code and full captured payloads are in [`docs/API.md`](docs/API.md).
Interactive OpenAPI is served at `/docs`, and the raw document at `/openapi.json`.

## Dashboard

The backend serves a self-contained testing dashboard at **`http://127.0.0.1:8000/dashboard`** (`/`
redirects there). It is one static HTML file (`app/dashboard/index.html`, no build step, no CDN, no
frameworks) that talks to the same `/v1` routes from the same origin. It ships with a built-in key for
this deployment's console tenant, visible in the page source, so anyone who can load the page can use
that tenant; a key you paste in instead is kept in the browser's `localStorage`. A **language-model
switch** in its header (on by default, kept per browser, shown unavailable on a server without a key)
decides `options.llm` on every request: off sends `"offline"` everywhere, so nothing reaches the
model; on, each Preview is the language model's check of the objective sentence against the data
(`options.assist`, run in the background through `POST /v1/formulations` so a tunnel's 60 s cut
never sees it), which lists where the text and the data disagree in both directions and the rules
it added from the text, and says in the server's own words what the model optimises and what
already carries each sentence; each Solve confirms exactly that check (it is signed, and re-checked
with no model call) — asking "Solve anyway?" first when it found a mismatch — and has Claude write
the explanation. A line under the header says what
is sent to Anthropic while it is on.

What it covers: connection test and the access card (`/healthz`, `/readyz`, `/v1/solvers`,
`/v1/usage`); the template catalog with a validated data editor and client-side CSV/JSON upload with
per-template column mapping; a **generic model builder** (binary variables, bounded-integer
variables with their bounds read from dataset columns, quadratic objective, the five
constraint families with quick-add patterns such as "at most k of", "if A then B", "capacity
Σ wᵢxᵢ ≤ C", a live lint mirroring `app/ir/validate.py`, and one-click "customise a template model"
from a dry run); the compile preview with the penalty report and a **"QUBO checked against the model"
/ "QUBO check incomplete"** badge (it checks the compile, not your problem text or any answer); solve
with a stage timeline, the domain-shaped answer, who produced it and the solver's own answer with its
gap, quality, the feasibility audit and the caveat; artifacts; a per-session **Solver comparison**
that charts each run's own solver answer against the exact reference and the classical baseline and
says where each returned answer came from; the jobs list; usage with a CSV download; and
request/result export plus "copy as curl".
`tests/test_dashboard.py` pins the page's embedded lint rules to the server's constants.

**Sessions.** The rail on the left keeps several workspaces side by side, the way a chat app keeps
conversations. Each session owns its template and data, objective sentence, generic model, solve
options, uploaded tables and last job; `+ New` starts one, clicking a row switches to it, and
`Rename` / `Duplicate` / the row's `x` manage them (`n` new, `[` / `]` previous / next). Sessions
live in that browser's `localStorage` and never reach the server - they are not tenant state, and
the API key is shared by all of them, so every session bills the same tenant. Deleting a session
removes only the local workspace: jobs already submitted stay on the server and in the jobs list.
Results are kept in memory for the life of the page; after a reload a session re-fetches its job
from `/v1/jobs/{id}`. An upload larger than 400 KB stays in memory rather than in `localStorage`.

## Submitting from another machine

Everything is computed on the box running the server. Other people reach it two
ways, both authenticated with the same `X-API-Key` and scoped to the same
tenant:

* **REST** — upload a dataset in chunks (`POST /v1/datasets` → `PUT
  .../content?offset=N` → `POST .../complete`), then submit a job that
  references it with `data_ref`. **The upload has no size limit**: bytes stream
  straight to disk (in a one-off measurement on this machine, not a committed
  benchmark, a 705 MB CSV cost 14 MiB of RSS to receive and 4.4 s to profile
  all 12 million of its rows). The *model* built from it is still bounded by
  `QOPT_MAX_VARS`, and that refusal names itself.
* **MCP** — `POST /mcp`, JSON-RPC 2.0, for Claude and other agent clients.
  Every tool wraps a `/v1` route.

The dashboard does this for you: drop a file bigger than the inline request cap
and it is uploaded in chunks with a progress readout, mapped on the server, and
submitted by reference.

Read [docs/REMOTE_ACCESS.md](docs/REMOTE_ACCESS.md) before exposing the port —
an API key is a bearer token, so a tunnel or a TLS reverse proxy belongs in
front of it, not a bare `0.0.0.0` bind.

## Offline mode versus LLM mode

QOPT has one pipeline and two ways to reach it. `GET /healthz` reports which mode the deployment is
in (`{"status":"ok","mode":"offline","version":"1.0.0"}`).

| | Offline mode | LLM mode |
|---|---|---|
| Trigger | no `ANTHROPIC_API_KEY`, or `options.llm: "offline"` | key configured **and** `options.llm != "offline"` |
| Formulation | none from text: the dataset's shape picks the template, its values are used verbatim, and the sentence only sets the direction, which is checked against the model; text without data is refused with `422 VALIDATION_ERROR` | for an uploaded table under `auto`: one forced strict tool call traces every sentence of your request to a requirement, binds the template's fields to your columns and turns extra rules into side constraints; code checks it against your text and the table (one repair round), and you confirm its restatement before anything is solved (`POST /v1/formulate`, then `POST /v1/jobs` with `confirmed_trace`). For a template you name, on request (`options.assist`): the model reads your sentence against your data in both directions, reports every disagreement and adds the rules it can (knapsack, portfolio, generic) for you to confirm (`confirmed_assist`, with `acknowledge_mismatches` to solve anyway). **Not yet validated:** the formulation QA suite (`qa/formulation_suite`) has not been run, and the check has had only a handful of live runs |
| Data matching no template | `422 VALIDATION_ERROR` at submit; no job is created | `POST /v1/formulate` asks a question (`status: "needs_answer"`) or, after the repair round, answers `422 FORMULATION_INVALID`; nothing is queued until you confirm |
| Explanations | each template's deterministic renderer | Claude prose, with every number in it checked against the machine payload and a check that it names the method that produced the answer (and, when a classical method's answer replaced the solver's, gives the solver's own answer); on any miss the prose is discarded and the deterministic renderer is used instead |
| Compiler, solvers, feasibility audit, baseline, certificate | identical | identical |
| Your problem text leaves the machine | never | yes — for a traced formulation with a summary of the uploaded table (column names and types, the row count, five sample rows, the distinct values of its text and ID-like columns, each numeric column's range), for a check (`options.assist`) with a capped brief of your data (its figures and up to 200 rows), and for an explanation with the result payload; see the privacy note in [`docs/OPERATIONS.md`](docs/OPERATIONS.md) |

**The fast path needs no LLM to formulate.** Sending `problem_type` plus `data` skips formulation
entirely and spends no formulation tokens; with a model key configured the explanation still calls
Claude unless you send `options.llm: "offline"` or `options.explain: false`. It is the recommended
production integration — the free-text front door is the on-ramp, not the contract.

## Service limits

There are no plans, tiers or per-tenant feature flags. **Every API key gets every feature**: all seven
solvers, all five templates, the LLM path when a key is configured, `GET /v1/jobs/{id}/artifacts`,
the generic model builder and the dashboard. Nothing about what a request may do depends on who sent
it.

What is left is four operational guards. They protect the box from a single runaway request, they are
identical for every tenant, and the operator sets them:

| Setting | Default | What it guards |
|---|---|---|
| `QOPT_MAX_VARS` | 10 000 | Largest compiled QUBO accepted (memory), and **the only size limit on a template model** — no template carries a size cap of its own. A hand-built `generic` model is also capped at 256 variables, 512 constraints and 20 000 quadratic terms. Above it: `422 PROBLEM_TOO_LARGE_FOR_TIER` with `cap_kind: "deployment"`. |
| `QOPT_MAX_DATA_BYTES` | 8 MB | Largest serialized `data` in one request. A guard on the request **body**, not on problem size: the body is read into memory, parsed, then re-serialized twice (roughly 12.5× the raw payload in RSS in a one-off measurement, not a committed benchmark). Above it: `422 VALIDATION_ERROR`. |
| `QOPT_MAX_TIME_LIMIT_S` | 300 | Ceiling for `options.time_limit_s`. A larger value is **clamped, not rejected**, and the result carries `"time_limit_s 999 exceeds this deployment's cap of 300 s; clamped to 300"`. |
| `QOPT_RATE_PER_MINUTE` | 600 | Per-tenant token bucket. Above it: `429 RATE_LIMITED` with `Retry-After`. |
| `QOPT_JOBS_PER_DAY` | unset (unlimited) | Daily jobs per tenant. Set it only if you need one; above it: `429 QUOTA_EXCEEDED`. |

Two further limits are properties of the solvers themselves, not of any policy: `exact` enumerates at
most 18 binary variables and `qaoa` simulates at most 24 (CPU) or 30 (GPU), always subject to the GPU
free-memory guard. Both refuse with `cap_kind: "backend"` or `"gpu_memory"` and name `annealer` as the
alternative.

The `hardware` slot is the pluggable seam for a real D-Wave Leap or IBM Runtime adapter. No adapter is
installed here, so `GET /v1/solvers` lists it `available_to_you: false` and requesting it returns a
`403` — because there is nothing to run on, not because of a plan. Install an adapter and it turns on
for everyone at once.

The one per-tenant switch that remains is `disabled`, set through
`PATCH /v1/admin/tenants/{id}`; a disabled tenant gets `403` on every authenticated route.

> The wire codes `FORBIDDEN_TIER` and `PROBLEM_TOO_LARGE_FOR_TIER` keep their historical names so
> clients written against the frozen error table keep working. Neither has anything to do with plans
> any more.

## What "quantum" means here — read this before you quote us

QOPT runs **classical** solvers — heuristics on a CPU or a GPU, and exact classical methods — and, on
request, one quantum **algorithm** (QAOA) on a **classical simulator**. There is no quantum hardware in
this deployment, and QOPT makes no claim of a quantum speedup. Every explanation ends with a
server-appended caveat, built for that job, that cannot be removed by the model or by a client: it
says the job ran on a classical computer, not on quantum hardware, names only the methods that
actually ran in it, and names the method that produced the answer shown. For example:

> *"Computed on a classical computer, not on quantum hardware. In this job, simulated annealing (the
> annealer), a classical heuristic, ran on the CPU against the compiled QUBO; the classical
> nearest-neighbour + 2-opt baseline and the exact classical reference (Held-Karp) ran on the
> original model. The answer shown was produced by the classical nearest-neighbour + 2-opt baseline.
> Solutions are audited for feasibility; optimality is certified only where marked."*

QAOA is offered as **quantum-algorithm readiness validation**, explicit-request-only, capped at 24
binary variables on the CPU and 30 on the GPU, and is never chosen by `auto`. On the committed max-cut
benchmark (`docs/benchmarks/bench_solvers.md`) it was slower than the annealer at every size it ran
and found a worse cut at 24 and 30 variables (1.0 % and 1.4 % short of the optimum).

The solvers, as `GET /v1/solvers` labels them (`solver_class` names the algorithm's lineage, `device`
the chip it runs on here; the two are independent):

| Backend | `solver_class` | `device` | What it is | Chosen by `auto`? |
|---|---|---|---|---|
| `exact` | classical | cpu | `dimod.ExactSolver`, enumerates every state, n ≤ 18; its answer is certified by the independent enumeration of the original model (rule (b)), which always runs at that size | yes, n ≤ 18 |
| `annealer` | classical | cpu | `dwave-samplers` simulated annealing; the CPU workhorse | yes, n > 18 |
| `tabu` | classical | cpu | `dwave-samplers` tabu search; the designated benchmark baseline row | no |
| `pt` | classical | cuda | parallel tempering (replica exchange, parallel-trial moves), batched on the GPU; the GPU-**classical** row, no quantum lineage | no |
| `sb` | quantum_inspired | cuda | simulated bifurcation (Goto et al.), batched on the GPU | only with `QOPT_AUTO_GPU_SB` |
| `sqa` | quantum_inspired | cuda | simulated quantum annealing (path-integral Monte Carlo), batched on the GPU | no |
| `qaoa` | quantum_simulated | cuda | QAOA statevector simulation (torch kernel on the GPU, Qiskit Aer on the CPU) | never |
| `hardware` | quantum_hardware | — | the slot for a real adapter; none installed, `403` | never |

`device` reads `cpu` on a machine without a CUDA card and every such result says so. `pt` exists so
that the GPU quantum-inspired rows are benchmarked against a classical algorithm on the **same** GPU
under the same budget, not only against CPU rows; `docs/benchmarks/bench_solvers.md` reports what
that comparison shows on max-cut instances: `pt` tied `sb` and `sqa` up to 100 variables and lost to
both at 500 and 2 000. The full position, including what
`certificate` and `gap_vs_baseline` do and do not mean, is in
[**`docs/QUANTUM_HONESTY.md`**](docs/QUANTUM_HONESTY.md). Read it before putting QOPT in a deck.

## Documentation

| Document | For |
|---|---|
| [`docs/API.md`](docs/API.md) | the frozen REST contract: every endpoint, auth, captured payloads, the error table, polling guidance |
| [`docs/REMOTE_ACCESS.md`](docs/REMOTE_ACCESS.md) | submitting from another machine: the unlimited chunked dataset upload, server-side column mapping, the MCP endpoint, and how to expose the box safely |
| [`docs/TEMPLATES.md`](docs/TEMPLATES.md) | the five verticals: business framing, JSON Schema, example prompt, real result, limits |
| [`docs/ADDING_A_TEMPLATE.md`](docs/ADDING_A_TEMPLATE.md) | one page: how to add a sixth vertical |
| [`docs/OPERATIONS.md`](docs/OPERATIONS.md) | runbook: settings, Windows service, backup, invoicing, logs, retention, privacy, scaling |
| [`docs/QUANTUM_HONESTY.md`](docs/QUANTUM_HONESTY.md) | what quantum means here, and what we do not claim |
| [`docs/SPEC.md`](docs/SPEC.md) · [`docs/QUBO_CORRECTNESS.md`](docs/QUBO_CORRECTNESS.md) | internal specification and the normative compiler-correctness document |

## Known limits

- SQLite and a single process cap throughput (an unmeasured estimate: tens of concurrent jobs). Fine for pilots and on-prem;
  the Postgres and external-queue swap seams are documented in `docs/OPERATIONS.md`. No SLA before
  that migration.
- TSP costs n² binary variables (the one-hot encoding), so `QOPT_MAX_VARS` caps it at √10 000 = 100
  stops by default — and a real routing problem wants a dedicated solver long before that. Larger
  routing asks need decomposition, which is roadmap.
- **What `optimal` means, and where it stops.** Every job also runs an exact classical reference on
  its model. `optimal` is an exact-arithmetic proof: enumeration up to 18 variables, and above that the
  knapsack dynamic program or Held-Karp on an unmodified template model (a 24-item knapsack or a
  12-city tour is certified in milliseconds). `optimal_milp` is HiGHS's floating-point proof,
  `bounded` a proven gap when HiGHS runs out of time (it can be loose), and `heuristic` means nothing
  certified or bounded the answer. `gap_vs_baseline: 0.0` still means only "scored the same as the
  classical baseline", not "optimal". The feasibility audit, by contrast, runs on every answer at every
  size. See [`docs/QUANTUM_HONESTY.md`](docs/QUANTUM_HONESTY.md).
- Some templates model a business rule as a weighted objective penalty rather than a hard constraint —
  `scheduling` conflict pairs are soft — so `solution.feasible: true` means "the model's hard
  constraints hold", not "every rule you stated holds". Each such case is called out in
  [`docs/TEMPLATES.md`](docs/TEMPLATES.md).
- Free-text formulation by an LLM can produce a model that is valid but semantically wrong. This is
  mitigated by requirement-traced formulation (every sentence quoted and given a status, the
  template's fields bound to your own columns so tested code builds the math, server-side checks
  against your text and table, a restatement you confirm before anything is solved, and every
  requirement left out disclosed on the result), the strict schema, the repair round, the
  feasibility audit and the dry-run endpoint — but it is a residual risk we state rather than hide,
  and the LLM route has not been validated: its QA suite (`qa/formulation_suite`) has not been run.
  Templates are the supported product; `generic` is best-effort.
- Security is pilot-grade by design: a single admin secret, no per-user identity, problem data stored
  in plaintext at rest. Key rotation and retention exist; SSO, RBAC and encryption at rest are a
  stated roadmap, not shipped. See `docs/OPERATIONS.md`.
