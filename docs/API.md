# QOPT REST API — the integration contract

**Version 1.0.0 · base path `/v1` · JSON only.**

This is the frozen, human-written contract you integrate against. FastAPI also serves a generated
OpenAPI document at `/openapi.json` and an interactive UI at `/docs`; where the two disagree, this
document is the contract. The generated document declares only the framework's own `200`/`202`/`422`
responses per operation — the full status and error vocabulary is the table in
[§ Errors](#errors) below.

The payloads in this document were captured from a running server (offline mode, scratch SQLite) on
2026-09-03 (`python run.py`, `QOPT_PORT=8765`), except the job request and result examples, the
failed-job closure and Appendices A and B, which were re-captured on 2026-09-24 against the current
code (a server on port 8022), and [an uploaded table under `auto`](#an-uploaded-table-under-auto-formulate-confirm-solve),
captured in-process through the test client with a fake model client where a model answer was
needed. Ids, keys and timestamps are the real ones from those sessions; treat them as illustrative, not
as live credentials. Examples marked "abridged" leave out parts with `…`; the 2026-09-03 captures
predate fields the contract has gained since (the re-captured examples show them).

---

## Contents

- [Auth](#auth) · [Service limits](#service-limits) ·
  [Request ids](#request-ids) · [Errors](#errors) · [Polling](#polling)
- Jobs: [submit](#post-v1jobs) · [status](#get-v1jobsjob_id) · [result](#get-v1jobsjob_idresult) ·
  [artifacts](#get-v1jobsjob_idartifacts) · [list](#get-v1jobs) · [cancel](#delete-v1jobsjob_id)
- [Dry run: `POST /v1/formulate`](#post-v1formulate) ·
  [an uploaded table under `auto`: formulate, confirm, solve](#an-uploaded-table-under-auto-formulate-confirm-solve) ·
  [the language model's check: `options.assist`](#the-language-models-check-optionsassist-check-confirm-solve) ·
  [in the background: `POST /v1/formulations`](#in-the-background-post-v1formulations)
- Catalog and account: [templates](#get-v1templates) · [solvers](#get-v1solvers) · [usage](#get-v1usage)
- Health and ops: [`/healthz`](#get-healthz) · [`/readyz`](#get-readyz) · [`/metrics`](#get-metrics)
- [Admin](#admin) · [Versioning](#versioning)

---

## Auth

Every `/v1` route requires a tenant API key:

```
X-API-Key: qopt_sk_H1RJcQEAIGwXoJzjxuVWsvDAUa5seD4ZOVwTgGPH7hM
```

Keys are `qopt_sk_` + 43 url-safe characters, stored sha256-hashed, and shown exactly once — at
tenant creation, at key rotation, and (for the seeded `demo` tenant) once on the console at first
boot. A revoked key is `401`. A disabled tenant is `403 FORBIDDEN_TIER`.

### Service limits

**There are no plans or tiers.** Every API key gets every feature: all seven solvers, all five
templates, the generic model builder, the LLM path when the deployment has a key, the artifacts
endpoint and the dashboard. Nothing about what a request may do depends on who sent it, so there is
no plan field on any request or response and nothing to upgrade.

What remains is four operational guards. They exist to stop one request exhausting the machine, they
are identical for every tenant, and the operator sets them:

| Setting | Default | Guards | On breach |
|---|---|---|---|
| `QOPT_MAX_VARS` | 10 000 | largest compiled QUBO (memory); **the only size limit on a template model** — templates carry none; a `generic` model is also capped at 256 variables, 512 constraints and 20 000 quadratic terms | `422 PROBLEM_TOO_LARGE_FOR_TIER`, `cap_kind: "deployment"` |
| `QOPT_MAX_DATA_BYTES` | 8 MB | serialized `data` in one request body (memory: peak RSS ≈ 12.5× the payload in a one-off measurement) | `422 VALIDATION_ERROR` naming the cap |
| `QOPT_MAX_TIME_LIMIT_S` | 300 | ceiling for `options.time_limit_s` | **clamped, not rejected**, with a `warnings[]` entry on the result |
| `QOPT_RATE_PER_MINUTE` | 600 | per-tenant token bucket | `429 RATE_LIMITED` + `Retry-After` |
| `QOPT_JOBS_PER_DAY` | unset = unlimited | daily jobs per tenant | `429 QUOTA_EXCEEDED` (no `Retry-After`) |

Two more limits belong to the solvers themselves rather than to any policy: `exact` enumerates at most
18 binary variables, and `qaoa` simulates at most 24 (CPU) or 30 (GPU) subject to the GPU free-memory
guard. They refuse with `cap_kind: "backend"` or `"gpu_memory"` and name `annealer` instead.

The `hardware` slot is the one thing no caller can have: no adapter is installed here, so
`GET /v1/solvers` lists it `available_to_you: false` and requesting it is a `403`. That is a missing
capability, not a plan; installing an adapter turns it on for everyone at once.

Authentication is unaffected by any of this: a missing, unknown or revoked key is still `401`, a
disabled tenant is still `403 FORBIDDEN_TIER`, and the solution certificate is still earned by an
independent proof (the enumeration or the exact reference), never by a solver's own hint and never
granted.

> **Legacy wire codes.** `FORBIDDEN_TIER` and `PROBLEM_TOO_LARGE_FOR_TIER` keep their historical
> names so clients written against the frozen error table keep parsing. `FORBIDDEN_TIER` now means
> only "the tenant is disabled" or "that capability is not installed here";
> `PROBLEM_TOO_LARGE_FOR_TIER` means "this model is bigger than a real capacity limit". Neither
> carries `tier` or `upgrade_to` any more.

Admin routes (`/v1/admin/*`) use a separate header instead:

```
X-Admin-Key: <QOPT_ADMIN_KEY>
```

compared in constant time. If `QOPT_ADMIN_KEY` is unset, the admin routes answer `401` for everyone.

`GET /healthz`, `GET /readyz`, `GET /metrics`, `/docs` and `/openapi.json` need no auth.
So do `GET /dashboard` and `GET /` (a redirect to it): they are outside `/v1` and serve the bundled
testing UI (`app/dashboard/index.html`), which then calls the `/v1` routes with a built-in key for this
deployment's console tenant (visible in the page source, so anyone who can load the page can use that
tenant) or with a key you paste in.

Missing key:

```http
GET /v1/jobs
```
```http
HTTP/1.1 401 Unauthorized
content-type: application/problem+json
x-request-id: 54bf651b-7876-4d7b-9475-69d96095c8ed

{
  "type": "https://qopt.dev/errors/UNAUTHORIZED",
  "title": "Missing or invalid API key",
  "status": 401,
  "detail": "Missing X-API-Key header.",
  "error_code": "UNAUTHORIZED",
  "stage": null,
  "request_id": "54bf651b-7876-4d7b-9475-69d96095c8ed"
}
```

## Request ids

Every response carries `X-Request-Id`, including unhandled `500`s. Send your own to correlate with
your logs:

```http
GET /healthz
X-Request-Id: docs-capture-001
```
```http
HTTP/1.1 200 OK
x-request-id: docs-capture-001
```

An inbound id is first cut to its first 128 characters, then honoured **only** when what remains
matches `^[A-Za-z0-9._-]{1,128}$`. Anything else — spaces, control characters, non-ASCII — is discarded
and the server mints a fresh uuid4 instead:

```http
GET /healthz
X-Request-Id: bad id with spaces!
```
```http
HTTP/1.1 200 OK
x-request-id: 090d15ce-fdd9-4aa6-8a12-875b84764807
```

The id also appears as `request_id` in every RFC7807 error body and in the server's JSON log lines.
Quote it in support requests.

## Errors

Errors are RFC7807 `application/problem+json`:

```jsonc
{"type": "https://qopt.dev/errors/<ERROR_CODE>",
 "title": "short human title",
 "status": 422,                       // the integer HTTP status (RFC7807 §3.1)
 "detail": "customer-readable message",
 "error_code": "VALIDATION_ERROR",    // the stable code to branch on
 "stage": "formulating",              // pipeline stage, or null
 "request_id": "…",
 "errors": [ … ]                      // validator list, when applicable
}
```

Branch on `error_code`, never on `title` or `detail` — those are prose and may be reworded. Some
errors add extension members (`job_status`, `cap_kind`, `setting`, `supported`, `template_id`,
`tenant_id`, `rate_per_minute`, `job_id`, `dataset_id`, `next`, `llm_available`,
`blocking_questions`); an extension can never overwrite one of the seven reserved members above.

| `error_code` | HTTP | When |
|---|---|---|
| `UNAUTHORIZED` | 401 | missing, unknown or revoked `X-API-Key`; missing or wrong `X-Admin-Key` |
| `FORBIDDEN_TIER` | 403 | the tenant is disabled, or the capability is not installed on this deployment (the `hardware` slot with no adapter). Never a plan — the name is historical |
| `JOB_NOT_FOUND` | 404 | unknown job id — **and** another tenant's job, which is indistinguishable |
| `FORMULATION_NOT_FOUND` | 404 | `GET /v1/formulations/{id}` for an id that is unknown, another tenant's, expired (`QOPT_FORMULATION_TTL_S` after it finished) or lost when the server restarted — run the check again |
| `RESULT_NOT_READY` | 409 | `/result` or `/artifacts` on a job that is not ready |
| `JOB_NOT_CANCELLABLE` | 409 | `DELETE` on a job that is no longer `queued` |
| `VALIDATION_ERROR` | 422 | request body, query or path failed validation |
| `FORMULATION_INVALID` | 422 | the formulation failed the schema or the semantic lint; or, for an uploaded table under `auto`, failed the server-side checks again after the one repair round, or a `confirmed_trace` no longer matches its text and table (paths prefixed `confirmed_trace.`); or the language model's check (`options.assist`) failed the checks again after the one repair round, or a `confirmed_assist` no longer matches its prompt version, template, text or data (paths prefixed `confirmed_assist.`) (carries `errors[]`) |
| `NO_LLM_AVAILABLE` | 422 | `POST /v1/formulate` on an uploaded table under `problem_type: "auto"`, or with `options.assist`, when the server has no `ANTHROPIC_API_KEY` or the request sent `options.llm: "offline"`: reading a table, or checking your text against your data, takes the language model. Name the template and map the columns yourself (`problem_type` + `data_ref.mapping`), or drop `options.assist`, to go without it. |
| `DATASET_INVALID` | 422 | `data` was recognised by shape but fails that template's schema (carries `errors[]` with exact field paths) |
| `OBJECTIVE_MISMATCH` | 422 | the direction stated in `problem_text` is the opposite of the model's; nothing is queued or billed |
| `CONFIRMATION_REQUIRED` | 422 | `POST /v1/jobs` with an uploaded table under `auto` and no `confirmed_trace`: formulate it first and confirm the restatement. Extension members `dataset_id`, `next` (`"POST /v1/formulate"`) and `llm_available` |
| `FORMULATION_NEEDS_ANSWER` | 422 | a `confirmed_trace` still has a blocking question open; `blocking_questions` lists them. Answer them in `problem_text` and formulate again |
| `MISMATCH_NOT_ACKNOWLEDGED` | 422 | `POST /v1/jobs` with a `confirmed_assist` whose check found places where your text and your data do not match, sent without `acknowledge_mismatches: true`; `mismatches` lists them. Show them to whoever asked; solving anyway solves the data's model plus the rules added |
| `PROBLEM_TOO_LARGE_FOR_TIER` | 422 | binary variables exceed `QOPT_MAX_VARS` — estimated from the dataset at submit (`details.estimated: true`) and recomputed exactly after compile — (`cap_kind: "deployment"`), a backend's own cap (`"backend"`), or the free GPU memory (`"gpu_memory"` — qaoa: the 2ⁿ statevector, the detail names the GiB figure and the largest n the card affords; sb: the (n+1)² coupling matrix; pt: the coupling matrix plus the floor state of one replica per temperature, naming the largest n the card affords). Never a plan — the name is historical |
| `RATE_LIMITED` | 429 | per-minute token bucket exhausted (sends `Retry-After`) |
| `QUOTA_EXCEEDED` | 429 | daily job quota exhausted (no `Retry-After`) |
| `FORMULATION_LLM_ERROR` | 503 | Anthropic unavailable or refused; retryable, or send `problem_type` + `data` |
| `COMPILE_ERROR` | 500 | the model could not be lowered to a verified QUBO. `details.reason` names the case: `INFEASIBLE_CONSTRAINT` (a constraint no assignment can satisfy — the rhs is outside the reachable range of its left-hand side), `UNREACHABLE_EQUALITY` (the rhs is inside the range but off the lattice the integer coefficients generate, e.g. `5b₁+4b₂+2b₃ = 3`; the detail names the nearest attainable values on either side, and nothing was solved), or `COMPILE_VERIFY_FAILED` (an internal invariant; contact support). The first two are data problems you can fix; the model is never sent to a solver in any of them. |
| `SOLVER_ERROR` | 500 | the solver backend failed |
| `SOLVER_TIMEOUT` | 500 | the solve exceeded the time budget |
| `INTERNAL` | 500 | anything else; the body is always opaque, never a stack trace |

Two further codes exist outside the table above, emitted by the framework layer for requests that
never reach a handler. They are documented here because they are customer-visible:

| `error_code` | HTTP | When |
|---|---|---|
| `NOT_FOUND` | 404 | the path matches no route |
| `METHOD_NOT_ALLOWED` | 405 | the path exists but not for that method |

```http
GET /v1/nope
```
```http
HTTP/1.1 404 Not Found
content-type: application/problem+json

{"type": "https://qopt.dev/errors/NOT_FOUND", "title": "Not Found", "status": 404,
 "detail": "Not Found", "error_code": "NOT_FOUND", "stage": null,
 "request_id": "20ff850c-1fb4-4b9f-b6da-358754d49ddd"}
```

```http
PUT /healthz
```
```http
HTTP/1.1 405 Method Not Allowed
content-type: application/problem+json

{"type": "https://qopt.dev/errors/METHOD_NOT_ALLOWED", "title": "Method Not Allowed", "status": 405,
 "detail": "Method Not Allowed", "error_code": "METHOD_NOT_ALLOWED", "stage": null,
 "request_id": "82e69f20-83b6-4690-928c-c3fdefdb157e"}
```

Note two places where a client might expect a `404` and gets a `422 VALIDATION_ERROR` instead,
because the code table has no generic not-found: an **unknown template id** on
`GET /v1/templates/{id}` (see below), and an **unknown tenant id** on the admin `PATCH` and
`rotate-key` routes.

### Validation errors carry a machine-readable list

```http
POST /v1/jobs
X-API-Key: qopt_sk_…
Content-Type: application/json

{"problem_type": "knapsack", "data": {"items": [], "capacity": 0}}
```
```http
HTTP/1.1 422 Unprocessable Entity
content-type: application/problem+json

{
  "template_id": "knapsack",
  "type": "https://qopt.dev/errors/VALIDATION_ERROR",
  "title": "Request validation failed",
  "status": 422,
  "detail": "data does not match the knapsack data schema",
  "error_code": "VALIDATION_ERROR",
  "stage": null,
  "request_id": "3bdaa207-9548-4a13-8854-5ef26f75de00",
  "errors": [
    {"code": "SCHEMA_ERROR", "path": "items",
     "message": "List should have at least 1 item after validation, not 0 (too_short)"},
    {"code": "SCHEMA_ERROR", "path": "capacity",
     "message": "Input should be greater than 0 (greater_than)"}
  ]
}
```

The same `[{code, path, message}]` list shape is used by the IR semantic lint, so a
`FORMULATION_INVALID` from `POST /v1/formulate` and a submit-time `VALIDATION_ERROR` are parsed the
same way.

### Rate limiting

```http
HTTP/1.1 429 Too Many Requests
retry-after: 2
content-type: application/problem+json

{"rate_per_minute": 600,
 "type": "https://qopt.dev/errors/RATE_LIMITED", "title": "Too many requests", "status": 429,
 "detail": "Rate limit of 600 requests/minute exceeded; retry in 2 s.",
 "error_code": "RATE_LIMITED", "stage": null,
 "request_id": "f4b2893d-bf74-44b9-acf3-e972d472aeb5"}
```

Honour `Retry-After` (seconds). `QUOTA_EXCEEDED` is also a `429` but has **no** `Retry-After` — the
daily quota resets at UTC midnight, so back off until then rather than retrying.

The bucket is 600 req/min by default and there is no daily quota unless the operator sets
`QOPT_JOBS_PER_DAY`, so most integrations never see either code — but handle both anyway: the limiter
itself is always on, and the numbers are the operator's to lower.

## Polling

`POST /v1/jobs` is asynchronous and returns `202` immediately. The recommended loop:

1. `POST /v1/jobs` → keep `job_id` (and `links.self` / `links.result`).
2. Poll `GET /v1/jobs/{job_id}` at **250 ms or slower**. Nothing is gained by polling faster: the
   worker wakes on submit and the poll fallback interval inside the server is itself 250 ms. For jobs
   with a long `time_limit_s`, back off to 1 s after the first few seconds.
3. Stop when `status` is one of the three terminal values: `succeeded`, `failed`, `cancelled`.
4. `GET /v1/jobs/{job_id}/result`.

Do **not** poll `/result` in the loop — before a terminal status it answers `409 RESULT_NOT_READY`,
which counts against your rate limit like any other request. Poll the status endpoint, which also
gives you per-stage progress and timings.

Job statuses, in order:

```
queued → formulating → compiling → solving → postprocessing → explaining → succeeded
                                        ↘ failed (from any stage)
queued → cancelled (via DELETE)
```

---

## Jobs

### `POST /v1/jobs`

Submit an optimization job. Auth: `X-API-Key`. → `202`.

```jsonc
{
  "problem_text": "…",                 // free text; ≤ 20 000 chars
  "problem_type": "auto",              // auto | tsp | knapsack | portfolio | maxcut | scheduling | generic
  "data": null,                        // template data (§ TEMPLATES.md) or a generic model; ≤ QOPT_MAX_DATA_BYTES (8 MB) serialized
  "options": {
    "solver": "auto",                  // auto | exact | annealer | tabu | pt | sb | sqa | qaoa | hardware
    "seed": null,                      // int; set it for reproducible runs
    "time_limit_s": null,              // default 60; clamped to QOPT_MAX_TIME_LIMIT_S, with a result warning
    "num_reads": null,                 // annealer restarts / tabu reads / sb or sqa replicas / pt replicas per temperature; default sized to the model and budget
    "shots": null,                     // qaoa shots; default 1024, max 1 000 000
    "qaoa_reps": 2,                    // 1..20
    "qaoa_dtype": null,                // complex64 (default) | complex128 — the GPU statevector kernel's amplitude dtype
    "sb_variant": null,                // discrete (default) | ballistic — simulated bifurcation variant
    "sb_num_steps": null,              // 100..1000000; default 1000, capped to the time budget
    "sb_dt": null,                     // (0, 2]; default 0.25
    "sqa_trotter": null,               // even, 2..256; default 16 — simulated-quantum-annealing Trotter slices
    "sqa_num_sweeps": null,            // 10..100000; default 200, capped to the time budget
    "sqa_beta": null,                  // (0, 1000]; default 20 — fixed inverse temperature, in units of the model's RMS local field
    "sqa_gamma0": null,                // (0, 100]; default 2 — initial transverse field (same units), ramped linearly to 1% of itself
    "pt_replicas": null,               // 1..4096; default 16 (32 on models with penalized constraints) — parallel-tempering replicas per temperature, capped to GPU memory and the time budget
    "pt_temps": null,                  // 2..256; default 16 — temperatures in the geometric ladder (derived from the model, recorded as betas)
    "pt_sweeps": null,                 // 100..10000000; default 20000 — sweeps (one accepted flip per chain each), capped to the time budget
    "pt_swap_interval": null,          // 1..100000; default 10 — sweeps between replica-exchange rounds
    "explain": true,
    "llm": "auto"                      // auto | offline
  }
}
```

You must send **both** `data` and `problem_text`. Neither is optional, and neither is inferred:

- **`data`** is the complete dataset to optimize, already in the format of the problem type it is
  submitted under (see [DATASET_FORMAT.md](DATASET_FORMAT.md)). A non-object, an empty object, or one
  missing that shape's required top-level keys is a `422`. Under `problem_type: "auto"` the dataset's
  own shape selects the template — the five shapes are pairwise distinct — so a payload matching none
  of them is a `422`. That routing is deterministic with or without an API key: the formulation model
  reads uploaded tables (see [below](#an-uploaded-table-under-auto-formulate-confirm-solve)), never a
  data object.
- **`problem_text`** must state an optimization **direction**: `minimize`/`minimise`,
  `maximize`/`maximise`, or a superlative (`shortest`, `cheapest`, `lowest`, `highest`, `largest`).
  Bahasa Melayu is recognised (`minimumkan`, `kurangkan`, `maksimumkan`, `tingkatkan`, `terpendek`,
  `tertinggi`). The nouns *maximum* and *minimum* deliberately do **not** count — in this domain they
  introduce a limit, not a goal. Text with no direction, or with both stated equally, is a `422`.

Unknown option names are a `422`, never silently ignored.

The direction is read deterministically (no LLM, identical online and offline) and checked against the
model that gets built. A contradiction is **`422 OBJECTIVE_MISMATCH`** and nothing is queued or billed:

| `problem_type` | optimizes |
|---|---|
| `tsp` | minimize |
| `knapsack` | maximize |
| `maxcut` | maximize |
| `portfolio` | maximize |
| `scheduling` | minimize |
| `generic` | your payload's own `sense` |

**The fast path** — a named `problem_type` plus `data` — skips LLM formulation entirely, spends no
formulation tokens, works in every mode, and is the recommended production integration. With a model
key configured the explanation still calls Claude unless you send `options.llm: "offline"` or
`options.explain: false`. Checking the text against the data with the language model is opt-in
(`options.assist` on the dry run, [below](#the-language-models-check-optionsassist-check-confirm-solve)).

> **The prose sets the direction; the dataset sets everything else.** On the structured routes (a named
> `problem_type`, `generic`, or `auto` with a data object, which its own keys route) the model is
> built **entirely from `data`**. The text is read for its direction and for nothing else, so a
> requirement stated only in prose ("and never load the textiles",
> "prefer the morning slots") is **absent from the model**, and `quality.certificate` refers only to the
> model shown in `formulation.ir`.
>
> The response says so rather than leaving you to discover it: the warning below appears in
> `result.warnings` on `GET /v1/jobs/{id}/result`, and in the top-level `warnings` of
> `POST /v1/formulate`. Captured verbatim:
>
> ```json
> "warnings": [
>   "The model was built from the supplied data; problem_text was used only to confirm the optimization direction. Any additional requirement stated only in prose - an exclusion, a preference, an extra limit - is NOT in the model, and quality.certificate refers only to the model shown in formulation.ir. Encode such requirements in the dataset, or submit problem_type 'generic' with your own constraints."
> ]
> ```
>
> **To get such a requirement into the model, encode it in the dataset, or send `problem_type:
> "generic"` with your own `constraints`.** Or upload the table and state the rule in words under
> `auto`: that route reads every sentence and carries no such warning, because it lists each
> requirement it left out by name instead
> ([below](#an-uploaded-table-under-auto-formulate-confirm-solve)). Or keep your template and data
> and ask the language model to check your words against them (`options.assist`,
> [below](#the-language-models-check-optionsassist-check-confirm-solve)): it says where the text and
> the data disagree, in both directions, and adds the rules it can to the model you confirm.

Captured request and response (2026-09-24):

```http
POST /v1/jobs
X-API-Key: qopt_sk_…
Content-Type: application/json

{"problem_type":"knapsack",
 "problem_text":"Maximise the total value loaded into the van without exceeding its capacity.",
 "data":{"items":[{"name":"Electronic components","weight":25,"value":650},
                  {"name":"Frozen durian","weight":35,"value":550},
                  {"name":"Palm oil samples","weight":30,"value":400},
                  {"name":"Batik textiles","weight":40,"value":300},
                  {"name":"Rubber gloves","weight":20,"value":250},
                  {"name":"Herbal supplements","weight":15,"value":200},
                  {"name":"Edible bird nest","weight":10,"value":480},
                  {"name":"Pewter giftware","weight":22,"value":310}],
         "capacity":100},
 "options":{"seed":42,"time_limit_s":30,"llm":"offline"}}
```
```http
HTTP/1.1 202 Accepted
content-type: application/json
x-request-id: 651f017b-1349-4766-a337-e47b445cf34f

{
  "job_id": "3633d544-08d7-48c5-a06f-7ef12dd7e5c5",
  "status": "queued",
  "links": {
    "self": "/v1/jobs/3633d544-08d7-48c5-a06f-7ef12dd7e5c5",
    "result": "/v1/jobs/3633d544-08d7-48c5-a06f-7ef12dd7e5c5/result"
  }
}
```

Submitting a model of your own uses `problem_type: "generic"` and a `data` body that is a full
formulation (`kind`, `sense`, `variables`, `objective`, `constraints`, `decode_spec`, `assumptions`).
A captured example, with the result it produced, is in [Appendix A](#appendix-a--a-generic-model).

### `GET /v1/jobs/{job_id}`

Job status and per-stage timings. Auth: `X-API-Key`. → `200`.

Mid-flight:

```http
HTTP/1.1 200 OK

{
  "job_id": "ff27d053-39b1-4515-a68a-c6163a498e01",
  "status": "formulating",
  "stages": [
    {"name": "submit",         "status": "done",    "ms": null},
    {"name": "formulating",    "status": "running", "ms": null},
    {"name": "compiling",      "status": "pending", "ms": null},
    {"name": "solving",        "status": "pending", "ms": null},
    {"name": "postprocessing", "status": "pending", "ms": null},
    {"name": "explaining",     "status": "pending", "ms": null},
    {"name": "complete",       "status": "pending", "ms": null}
  ],
  "created_at": "2026-09-03T06:22:58.120Z",
  "started_at": "2026-09-03T06:22:58.136Z",
  "finished_at": null,
  "error": null
}
```

Finished:

```http
HTTP/1.1 200 OK

{
  "job_id": "ff27d053-39b1-4515-a68a-c6163a498e01",
  "status": "succeeded",
  "stages": [
    {"name": "submit",         "status": "done", "ms": null},
    {"name": "formulating",    "status": "done", "ms": 4.332099999373895},
    {"name": "compiling",      "status": "done", "ms": 80.61180000004242},
    {"name": "solving",        "status": "done", "ms": 156.43339999951422},
    {"name": "postprocessing", "status": "done", "ms": 23.533399998996174},
    {"name": "explaining",     "status": "done", "ms": 13.606200000140234},
    {"name": "complete",       "status": "done", "ms": null}
  ],
  "created_at":  "2026-09-03T06:22:58.120Z",
  "started_at":  "2026-09-03T06:22:58.136Z",
  "finished_at": "2026-09-03T06:22:58.502Z",
  "error": null
}
```

- `stages[].name` is one of the seven pipeline stage names above (note `submit` and `complete`, which
  are stage headings, not job statuses).
- `stages[].status` is one of `pending`, `running`, `done`, `failed`, `skipped`.
- `ms` is wall time for that stage, or `null` where nothing has elapsed (`submit`, `complete`, and any
  stage not yet reached).
- `error` is `null` unless the job failed, in which case it is `{error_code, detail, stage}`.

### `GET /v1/jobs/{job_id}/result`

Auth: `X-API-Key`. Three outcomes.

**Succeeded → `200`** with the full result object. Captured (knapsack, `seed: 42`, offline,
2026-09-24; the formulation's `ir` and the constraint `checks` are abridged):

```jsonc
{
  "job_id": "3633d544-08d7-48c5-a06f-7ef12dd7e5c5",
  "status": "succeeded",

  "solution": {
    "domain": {                             // template-shaped; see TEMPLATES.md per template
      "selected": ["Electronic components", "Frozen durian", "Palm oil samples", "Edible bird nest"],
      "selected_indices": [0, 1, 2, 6],
      "total_value": 2080.0,
      "total_weight": 100.0,
      "capacity": 100.0,
      "within_capacity": true
    },
    "assignments": {                        // IR-level 0/1, for your own re-audit
      "x_0": 1, "x_1": 1, "x_2": 1, "x_3": 0,
      "x_4": 0, "x_5": 0, "x_6": 1, "x_7": 0
    },
    "source": "solver",                     // solver | repaired_solver | classical_baseline | exact_reference
    "produced_by": "exact QUBO enumeration",  // the method that produced this answer, in words
    "feasible": true,
    "violations": [],                       // rows: {label, type, lhs, rhs, slack}
    "checks": [ /* every original constraint with the lhs the answer achieves, in your units */ ],
    "repair_applied": false,
    "repair_log": []
  },

  "objective_value": 2080.0,                // TRUE objective from your model, in YOUR sense

  "kpis": {
    "total_value": 2080.0, "total_weight": 100.0, "capacity": 100.0,
    "remaining_capacity": 0.0, "capacity_used_pct": 100.0,
    "n_selected": 4, "n_items": 8, "within_capacity": true,
    "baseline_comparison": {
      "baseline_objective": 2080.0, "solution_objective": 2080.0, "improvement_pct": 0.0
    }
  },

  "quality": {
    "certificate": "optimal",               // optimal | optimal_milp | bounded | heuristic
    "baseline_method": "exhaustive",
    "baseline_objective": 2080.0,
    "baseline_wall_ms": 0,
    "gap_vs_baseline": 0.0,                 // positive = we beat the baseline, in both senses
    "gap_vs_baseline_pct": 0.0,             // present when |baseline_objective| > 1e-9
    "optimal_objective": 2080.0,            // null unless optimality was proven in exact arithmetic
    "baseline_feasible": true,
    "solver_feasible": true,
    "reference": {                          // the exact classical reference, solved from the same model
      "method": "exhaustive",               // exhaustive | knapsack_dp | held_karp | tsp_mtz_milp | milp
      "status": "proven_optimal",           // proven_optimal | time_limit | infeasible | skipped | error
      "objective": 2080.0,                  // its answer, in your sense
      "bound": 2080.0,                      // the best any solution can reach
      "time_s": 0.0003,
      "reason": null                        // why, when it did not prove optimality
    },
    "gap_vs_exact": 0.0,                    // positive = the returned answer is worse than the reference
    "gap_vs_exact_pct": 0.0,
    "optimality_gap_bound": 0.0,            // positive = at most this far from the best possible
    "optimality_gap_bound_pct": 0.0,
    "solver_objective": 2080.0,             // the QUBO path's own best feasible answer, before any swap-in
    "solver_gap_vs_exact": 0.0,             // positive = the QUBO path fell short of the reference
    "solver_gap_vs_exact_pct": 0.0,
    "solver_gap_vs_baseline": 0.0,          // positive = the QUBO path fell short of the baseline
    "solver_gap_vs_baseline_pct": 0.0
  },

  "explanation": {
    "text": "Load 4 of the 8 candidate items: Electronic components, Frozen durian, Palm oil samples and Edible bird nest. The selection is worth 2080 and weighs 100 against a capacity of 100. That uses 100% of the capacity, leaving 0 spare. The answer shown was produced by the exact QUBO solver. This result passed the feasibility audit and is certified optimal for the stated model: no better solution exists under these constraints. The classical baseline scored 2080, the same as the answer shown. The exact classical reference (exhaustive enumeration) scored 2080: the answer shown scored the same. The certified optimal objective value is 2080.\n\nComputed on a classical computer, not on quantum hardware. In this job, exhaustive enumeration of every QUBO state (the exact solver), a classical method, ran on the CPU against the compiled QUBO; the classical exhaustive enumeration baseline and the exact classical reference (exhaustive enumeration) ran on the original model. The answer shown was produced by the exact QUBO solver. Solutions are audited for feasibility; optimality is certified only where marked.",
    "generated_by": "template",             // template | claude
    "caveat": "Computed on a classical computer, not on quantum hardware. In this job, exhaustive enumeration of every QUBO state (the exact solver), a classical method, ran on the CPU against the compiled QUBO; the classical exhaustive enumeration baseline and the exact classical reference (exhaustive enumeration) ran on the original model. The answer shown was produced by the exact QUBO solver. Solutions are audited for feasibility; optimality is certified only where marked."
  },

  "formulation": {
    "ir": { /* the full canonical model that was solved — see /artifacts for the same object */ },
    "assumptions": [
      "each item is taken whole or not at all (no fractional loading)",
      "a single capacity limit applies to the total weight"
    ],
    "source": "template",                   // llm | template | offline
    "prompt_version": null                  // "FORMULATOR_V4" on a confirmed trace, which also adds "trace" and "review"
  },

  "solver": {
    "backend": "exact",
    "solver_class": "classical",            // classical | quantum_inspired | quantum_simulated
    "device": "cpu",                        // cpu | cuda — the device the solve actually ran on
    "gpu_name": null,                       // the card, for GPU solves ("NVIDIA GeForce RTX 3050 Laptop GPU")
    "gpu_queue_wait_ms": null,              // GPU solves: time spent waiting for the exclusive GPU lease (not charged to the budget)
    "exclusive_gpu": false,                 // true when the solve ran alone on the GPU under the lease
    "n_binary_vars": 15,
    "params": {"seed": 42, "time_limit_s": 29.956483831978403, "constrained": true,
               "n_vars": 15, "seed_used": false, "states_enumerated": 32768},
    "best_energy": -0.9361529350280762,     // internal QUBO energy — provenance only, not your objective
    "wall_ms": 14,                          // GPU solves: the clock starts when the lease is acquired
    "mode": "simulated"                     // always "simulated" on this deployment, GPU included
  },

  "usage": {"llm_input_tokens": 0, "llm_output_tokens": 0, "solver_wall_ms": 14},

  "warnings": ["The model was built from the supplied data; problem_text was used only to confirm the optimization direction. Any additional requirement stated only in prose - an exclusion, a preference, an extra limit - is NOT in the model, and quality.certificate refers only to the model shown in formulation.ir. Encode such requirements in the dataset, or submit problem_type 'generic' with your own constraints."]
}
```

Reading the result:

- **`objective_value` is your number.** It is recomputed from your original model and reported in
  your original sense (a `maximize` problem reports a positive value you can quote directly). It is
  never the QUBO energy. `solver.best_energy` is internal; ignore it unless you are debugging.
- **`solution.feasible` is judged against your original constraints**, not against the compiled
  penalty terms. If it is `false`, `violations[]` lists exactly what is broken and the explanation
  opens with a server-authored notice saying so. The job still `succeeded` — a flagged answer is more
  useful than no answer, but it is not a solution.
- **`quality.certificate`** says what was proven: `"optimal"` — an exact-arithmetic proof (the
  compiler's separation certificate with the exact solver, or an exact method on your original model:
  enumeration up to 18 variables, the knapsack dynamic program or Held-Karp above that on an unmodified
  template model); `"optimal_milp"` — the HiGHS mixed-integer solver proved it, a floating-point proof;
  `"bounded"` — the exact reference ran out of time but proved `optimality_gap_bound`; `"heuristic"` —
  nothing certified or bounded the answer. A solver backend's own opinion is never passed through. See
  [the certification envelope](QUANTUM_HONESTY.md#the-certification-envelope--read-this-before-pricing-on-it).
- **`quality.reference`** is the exact classical reference QOPT attempts from the same model on every
  job (`method`, `status`, `objective`, `bound`, `time_s`, `reason`; `status: "skipped"` with a `reason`
  when the budget, the size or a setting ruled it out). `gap_vs_exact`, `optimality_gap_bound`,
  `solver_gap_vs_exact` and `solver_gap_vs_baseline` are **positive when worse**, 0 when equal — the
  opposite orientation to `gap_vs_baseline`. `solver_objective` is the QUBO path's own best feasible
  answer, kept visible even when a classical answer is returned. A reference stopped by its time limit can differ on a rerun; the
  result's `warnings[]` says so. See
  [`QUANTUM_HONESTY.md`](QUANTUM_HONESTY.md#the-exact-classical-reference).
- **`quality.gap_vs_baseline: 0.0` means "scored the same as the classical baseline", not "optimal".** Read it
  together with `quality.baseline_method`: with `exhaustive` a zero gap does mean the optimum was
  found (and `certificate` will say so); with any heuristic method — `ratio_greedy`,
  `nearest_neighbour_2opt`, `greedy_local_flip`, `score_greedy_swap`, `earliest_feasible_greedy`, or
  `multi_start_local_search` for a `generic` model, each followed by a local search within
  min(2 s, 20 % of the time left) — it means only that the answer and the heuristic scored the same
  (the answer may be the heuristic's own: `solution.produced_by` says).
  `certificate` is the optimality claim; the gap is not — read `optimality_gap_bound` for a bound.
  See [`QUANTUM_HONESTY.md`](QUANTUM_HONESTY.md#gap_vs_baseline-00-does-not-mean-optimal).
- **`solution.feasible` covers the model's hard constraints only.** Some templates model a business
  rule as a weighted objective penalty rather than a constraint — notably `scheduling`, whose
  conflict pairs are soft — so a `feasible: true`, `certificate: "optimal"` answer can still break a
  rule you stated. Check the template's own KPI (for `scheduling`, `kpis.conflicts == 0`); see
  [`TEMPLATES.md`](TEMPLATES.md#scheduling).
- **`solution.source`** tells you where the answer came from and **`solution.produced_by`** names the
  method in words (`"annealer"`, `"nearest-neighbour + 2-opt"`, `"exact MILP (HiGHS)"`, …).
  `classical_baseline` means the classical baseline was feasible and strictly better (or the solver
  sample failed the audit), so we returned it instead; `exact_reference` means the exact classical
  reference was, and its answer is returned while `quality.solver_objective` keeps the QUBO path's
  own. The explanation says which method produced the answer, the solver's own answer and how much
  worse it was, and the caveat at its end names only the methods that ran in the job.
- `solver.params` echoes what was actually used, including diagnostics the backend added.
- **`formulation.trace` and `formulation.review`** appear only on a job solved from a
  `confirmed_trace` ([an uploaded table under `auto`](#an-uploaded-table-under-auto-formulate-confirm-solve)):
  the trace exactly as you confirmed it and the review you confirmed it against. A `generic` model
  built that way also names the chosen rows in `solution.domain.selected_labels`.
- **`formulation.assist` and `formulation.review`** appear only on a job solved from a
  `confirmed_assist` ([the language model's check](#the-language-models-check-optionsassist-check-confirm-solve)):
  the check exactly as you confirmed it, and its review with `acknowledged: true` when its
  mismatches were acknowledged. `formulation.source` is `"llm"` (with `prompt_version: "ASSIST_V1"`)
  only when the check added rules; otherwise the model is the template's own and the source is
  `"template"`.
- `warnings[]` is deduplicated and always worth logging — it carries the time-limit clamp, the
  ignored-`problem_text` notice, baseline and exact-reference swap-ins, every compiler caveat and, on a confirmed trace,
  one `not in the model (…)` line per requirement the model does not carry; on a confirmed check, one
  line per mismatch (a disagreement, a requirement not in the model, a data fact your text does not
  state, a question about one of them), and one saying the mismatches were acknowledged.

**Failed → `200`** with a closure body (not an error response — the request succeeded; the job did
not). Captured 2026-09-24 from the knapsack request above with `options.solver: "hardware"`:

```http
HTTP/1.1 200 OK

{
  "job_id": "ed7ab89f-f8e8-43d9-b78a-1d5169dd4ef2",
  "status": "failed",
  "error": {
    "error_code": "FORBIDDEN_TIER",
    "detail": "Quantum hardware execution is not available: no hardware adapter is installed on this deployment, so there is nothing to run on. Every simulator and classical solver in GET /v1/solvers is open to you.",
    "stage": "solving"
  }
}
```

**Anything else (`queued`, any running stage, or `cancelled`) → `409 RESULT_NOT_READY`.** The job's
own status travels as the **`job_status`** extension member, because `status` is reserved by RFC7807
for the integer HTTP status code:

```http
HTTP/1.1 409 Conflict
content-type: application/problem+json

{
  "job_status": "formulating",
  "type": "https://qopt.dev/errors/RESULT_NOT_READY",
  "title": "Result not ready",
  "status": 409,
  "detail": "Job ff27d053-39b1-4515-a68a-c6163a498e01 is formulating; poll GET /v1/jobs/ff27d053-39b1-4515-a68a-c6163a498e01 until it reaches a terminal status.",
  "error_code": "RESULT_NOT_READY",
  "stage": "formulating",
  "request_id": "a6e15ce9-5c5d-432f-9b2b-63d48d5c5520"
}
```

A cancelled job answers the same way, with `"job_status": "cancelled"` and `"stage": null`.

### `GET /v1/jobs/{job_id}/artifacts`

The transparency and debugging surface: the model, the compiled QUBO's shape, the penalty weights,
the compiler's verification block, the variable map and the raw top samples. Auth: `X-API-Key`.
Open to every key — checking our arithmetic is not a paid extra. → `200`.

```jsonc
{
  "job_id": "ff27d053-39b1-4515-a68a-c6163a498e01",

  "ir": { /* the canonical model, identical to result.formulation.ir */ },

  "qubo": {
    "n_binary_vars": 15,        // IR variables + slack bits: what QOPT_MAX_VARS counts
    "n_ir_vars": 8,
    "n_slack_bits": 7,
    "n_terms": 120, "n_linear": 15, "n_quadratic": 105, "density": 1.0,
    "max_abs_coef": 20102700.0,
    "dynamic_range": 1600.0238777459408,   // warns above 1e6
    "norm_scale": 33554432.0,              // power of two; energy × norm_scale is the unnormalized scale
    "offset": 31410000.0,
    "warnings": []
  },

  "penalty_report": [
    {"constraint": "capacity", "type": "linear_le", "M": 3141.0, "method": "bound",
     "scale_d": 1, "separation_certified": true, "margin": 1.0, "slack_bits": 7}
  ],

  "verification": {
    "energy_identity_checks": 128,
    "exhaustive": true,
    "witness_checked": true,
    "separation_certified": true,       // see the note below — this is the strict, model-level flag
    "constraints_certified": true,      // the plain AND over per-constraint certificates
    "float_resolution_ok": true,
    "float_resolution_basis": "exhaustive",
    "objective_granularity": 1.0,
    "optimality_tolerance": 2.229712358126079e-05,
    "float_cast_bound": 0.0,
    "energy_identity_tolerance": 1.1148561790630396e-05,
    "granularity": [{"constraint": "capacity", "scale_d": 1, "snapped": false, "scaled": true}],
    "ground_state_optimal": true,
    "feasible_exists": true,
    "witness_source": "caller"
  },

  "variable_map": {
    "ir_var_names": ["x_0", …, "x_7"],
    "slack_groups": [
      {"label": "capacity",
       "bit_names": ["__slack_capacity_0", …, "__slack_capacity_6"],
       "integer_weights": [1, 2, 4, 8, 16, 32, 37],   // last weight closes the range: no invalid codewords
       "scale_d": 1, "upper": 100}
    ],
    "qubit_names": ["x_0", …, "__slack_capacity_6"]
  },

  "samples_top": [ /* the distinct samples the backend returned, ascending energy */ ]
}
```

`verification.separation_certified` at the **model** level is stricter than the per-constraint flags
in `penalty_report`: it is true only when every constraint is certified **and** the float artifact was
proven able to resolve the objective (`float_resolution_ok is True`) **and** the model was not proven
infeasible. The plain AND over the per-constraint flags is the separate key
`constraints_certified`. The model-level flag is what gates rule (a) of `certificate: "optimal"` (the
compiled model's own proof), so such a model cannot be certified by the compile — that is deliberate:
the system will not claim an optimality it cannot prove from it. The independent enumeration and the
exact reference work on your original model and can still certify or bound the answer. Float representation noise does not count: a coefficient sent as `4.2700000000000005` is read
as 4.27 (every float is re-read at the 15 significant digits binary64 carries faithfully before
snapping is judged). When a coefficient genuinely carries more decimals than the snapping grid, the
`float precision` warning names it — its path in `formulation.ir`, the variable or pair, the value
sent and the decimal places it needs — and says plainly that the cause is coefficient precision, not
the size of the model.

This endpoint used to be a paid extra. It is not any more: hiding our own arithmetic behind a paywall
is the opposite of what it is for. The only `403` you can get here is a disabled tenant, and another
tenant's `job_id` is a `404` (indistinguishable from a missing one), never a `403`.

A job that never reached the compile stage has no artifacts and answers `409`, again with
`job_status`:

```http
HTTP/1.1 409 Conflict

{"job_status": "failed",
 "type": "https://qopt.dev/errors/RESULT_NOT_READY", "title": "Result not ready", "status": 409,
 "detail": "No artifacts are available for job 531b2d16-1677-450c-86fa-2759439e3c05 yet (status failed).",
 "error_code": "RESULT_NOT_READY", "stage": "formulating",
 "request_id": "7ff6075d-df26-4775-8312-152f23dac1be"}
```

### `GET /v1/jobs`

List your jobs, newest first. Auth: `X-API-Key`. → `200`.

Query: `status` (one of the nine job statuses; anything else is `422`), `limit` (1–100, default 20;
outside the range is `422`), `cursor` (opaque; pass back `next_cursor`). A malformed cursor is not an
error — the listing simply starts from the top.

```http
GET /v1/jobs?limit=3
```
```http
HTTP/1.1 200 OK

{
  "jobs": [
    {"job_id": "531b2d16-1677-450c-86fa-2759439e3c05", "status": "failed",
     "problem_type": "auto",     "created_at": "2026-09-03T06:22:58.799Z",
     "finished_at": "2026-09-03T06:22:58.841Z"},
    {"job_id": "9f9261b3-9da4-4404-b250-d45175a79d66", "status": "cancelled",
     "problem_type": "tsp",      "created_at": "2026-09-03T06:22:58.763Z",
     "finished_at": "2026-09-03T06:22:58.815Z"},
    {"job_id": "ff27d053-39b1-4515-a68a-c6163a498e01", "status": "succeeded",
     "problem_type": "knapsack", "created_at": "2026-09-03T06:22:58.120Z",
     "finished_at": "2026-09-03T06:22:58.502Z"}
  ],
  "next_cursor": null
}
```

`next_cursor` is `null` on the last page. The listing is tenant-scoped by construction: a forged
cursor cannot reach another tenant's rows.

### `DELETE /v1/jobs/{job_id}`

Cancel. Auth: `X-API-Key`. Atomically cancels a job that is still `queued`:

```http
HTTP/1.1 200 OK

{"job_id": "98544473-a879-4ba2-bf20-bfd37b10cad4", "status": "cancelled"}
```

A cancelled job's status shows `submit: done` and every pipeline stage `skipped`. Anything already
past `queued` is `409 JOB_NOT_CANCELLABLE`, with the job's state in `job_status`:

```http
HTTP/1.1 409 Conflict

{"job_status": "succeeded",
 "type": "https://qopt.dev/errors/JOB_NOT_CANCELLABLE", "title": "Job can no longer be cancelled",
 "status": 409,
 "detail": "Job ff27d053-39b1-4515-a68a-c6163a498e01 is succeeded and can no longer be cancelled.",
 "error_code": "JOB_NOT_CANCELLABLE", "stage": "complete",
 "request_id": "7458b6c3-8496-4322-9e06-4993b7eb3071"}
```

For a job that is already **running**, the `409` is still returned but a cancellation flag is set:
the pipeline aborts between stages. The `detail` says so. Cancellation of a running job is
best-effort, not a guarantee.

---

## Datasets (remote intake)

The path a machine that is not the server uses. `POST /v1/jobs` carries the
dataset inline, capped by `QOPT_MAX_DATA_BYTES` (8 MB) because the body is
parsed and re-serialized in memory. These routes do not use that field: bytes
are streamed to disk a buffer at a time, so **an upload has no size limit**
(`QOPT_MAX_UPLOAD_BYTES` defaults to `0`, meaning the volume's free space is
the only bound). The *model* built from it is still bounded by `QOPT_MAX_VARS`,
which is a different limit and is refused by name.

Chunking is also what makes this work behind a reverse proxy with an idle
timeout: no single request has to outlive one chunk.

Full walkthrough, including the column-mapping tables per template and the
guards that refuse a mapping rather than repairing it:
[REMOTE_ACCESS.md](REMOTE_ACCESS.md).

```
POST   /v1/datasets                        open a session      -> dataset_id
PUT    /v1/datasets/{id}/content?offset=N  stream a chunk      (repeat)
POST   /v1/datasets/{id}/complete          profile it          -> status "ready"
POST   /v1/datasets/{id}/preview-mapping   dry-run a mapping   (queues nothing)
GET    /v1/datasets                        list yours
GET    /v1/datasets/{id}                   metadata + column profile
DELETE /v1/datasets/{id}                   remove row and blob
POST   /v1/datasets/upload?filename=x.csv  one-shot create+stream+complete
```

### `PUT /v1/datasets/{id}/content` → `200`

Body is raw bytes (`application/octet-stream`), appended at `?offset=N`.
Idempotent and resumable:

| Situation | Response |
|---|---|
| `offset == received` | append — the normal case |
| `offset < received` | already landed; accepted, size unchanged |
| `offset > received` | `409 UPLOAD_OFFSET_MISMATCH` with `expected_offset` |

Every ack carries `next_offset`, and so does `GET /v1/datasets/{id}` while a
dataset is uploading, so a client that lost its place can ask where to resume.

### `POST /v1/jobs` with `data_ref`

`data` and `data_ref` are mutually exclusive; exactly one is required.

```json
{
  "problem_text": "maximize total profit without exceeding the capacity",
  "problem_type": "knapsack",
  "data_ref": {
    "dataset_id": "8bd67199…",
    "mapping": {"name": "item", "weight": "kg", "value": "profit"},
    "options": {"capacity": 500},
    "secondary_dataset_id": null
  }
}
```

With a `mapping`, `problem_type` must be named: `auto` routes on a data object's
top-level keys and a CSV has none. Assumptions the mapping made ride out on the
finished job as `dataset mapping: …` warnings.

The other way in is to describe the table in words: `problem_type: "auto"` and a
`data_ref` with no `mapping` or `options`. That route needs a model key and a
confirmation — `POST /v1/formulate` first, then this call with its trace as
`confirmed_trace` — and without the confirmation the job is
`422 CONFIRMATION_REQUIRED`. See
[an uploaded table under `auto`](#an-uploaded-table-under-auto-formulate-confirm-solve).

`POST /v1/formulate` accepts `data_ref` on the same terms.

### Error codes

| Code | HTTP | Means |
|---|---|---|
| `DATASET_NOT_FOUND` | 404 | no such dataset *for this tenant* |
| `DATASET_NOT_READY` | 409 | upload incomplete; `next_offset` says where to resume |
| `UPLOAD_OFFSET_MISMATCH` | 409 | a chunk was lost; `expected_offset` says where to resume |
| `UPLOAD_TOO_LARGE` | 413 | past `QOPT_MAX_UPLOAD_BYTES` (unset by default) |
| `DATASET_INVALID` | 422 | unreadable file, or a mapping that cannot be satisfied |

## MCP (`POST /mcp`)

JSON-RPC 2.0, same `X-API-Key`, same tenant scope — every tool wraps a `/v1`
route. Tools: `qopt_list_templates`, `qopt_upload_dataset`,
`qopt_list_datasets`, `qopt_get_dataset`, `qopt_preview_mapping`,
`qopt_formulate` (`POST /v1/formulate`, `options.assist` included), `qopt_submit_job` (takes
`confirmed_trace`, `confirmed_assist` and `acknowledge_mismatches`), `qopt_job_status`,
`qopt_job_result`. `qopt_formulate` and
`qopt_submit_job` arguments that do not form a valid request come back as a tool
error with `VALIDATION_ERROR` and the `errors[]` list. Disable with
`QOPT_MCP_ENABLED=false`. See
[REMOTE_ACCESS.md](REMOTE_ACCESS.md).

## `POST /v1/formulate`

The synchronous dry run: formulate, validate and compile-preview, with **no solve**. This is the
pre-sales trust feature — inspect the exact model before paying for solver time. Auth: `X-API-Key`.
→ `200`. Metered as LLM tokens only.

Body: `{problem_text, problem_type?, data? | data_ref?, options: {llm, assist}}` — same input rules as
`POST /v1/jobs`, including the ignored-`problem_text` rule: sending prose alongside `problem_type` +
`data` is accepted, the prose does not shape the model, and the same warning is returned in the
top-level `warnings` array of this response. An uploaded table under `problem_type: "auto"` is the
exception: it is read from your words, and the response adds three keys — see
[below](#an-uploaded-table-under-auto-formulate-confirm-solve). So is `options.assist: true`: your
template and data are checked against your words by the language model, and the response adds
`status`, `assist` and `review` — see [below](#the-language-models-check-optionsassist-check-confirm-solve).

```http
POST /v1/formulate
Content-Type: application/json

{"problem_type": "maxcut",
 "data": {"nodes": ["Gelang Patah", "Skudai", "Senai", "Kulai", "Tebrau",
                    "Pasir Gudang", "Ulu Tiram", "Kota Tinggi"],
          "edges": [{"u": "Gelang Patah", "v": "Skudai", "weight": 12}, …]},
 "options": {"llm": "offline"}}
```
```jsonc
HTTP/1.1 200 OK

{
  "formulation": {"kind": "maxcut", "data": { /* the normalized data that was used */ }},
  "ir": {
    "ir_version": "1.1",
    "problem_type": "maxcut",
    "sense": "minimize",              // normalized internally …
    "original_sense": "maximize",     // … your sense is kept and used for all reporting
    "variables": [{"name": "x_0", "meaning": "node Gelang Patah is on side B"}, …],
    "objective": {"linear": [{"var": "x_0", "coef": -15.0}, …],
                  "quadratic": [{"var_a": "x_0", "var_b": "x_1", "coef": 24.0}, …],
                  "constant": -0.0},
    "constraints": [],
    "decode_spec": {"shape": "partition", "labels": { … }},
    "assumptions": ["edges are undirected; a cut edge counts its weight once",
                    "self-loops cannot be cut and are ignored",
                    "group sizes are not constrained"],
    "provenance": {"source": "template", "prompt_version": null}
  },
  "assumptions": ["edges are undirected; a cut edge counts its weight once", …],
  "warnings": [],
  "compile_preview": {
    "n_binary_vars": 8,
    "penalty_report": [],
    "verification": {"energy_identity_checks": 128, "exhaustive": true, "witness_checked": true,
                     "separation_certified": true, "constraints_certified": true,
                     "float_resolution_ok": true, "float_resolution_basis": "exhaustive",
                     "objective_granularity": 1.0,
                     "optimality_tolerance": 3.963052108701959e-12,
                     "float_cast_bound": 0.0,
                     "energy_identity_tolerance": 1.9815260543509794e-12,
                     "granularity": [], "ground_state_optimal": true,
                     "feasible_exists": true, "witness_source": "canonical"}
  },
  "usage": {"llm_input_tokens": 0, "llm_output_tokens": 0}
}
```

Two things to check here before you spend money on a solve: `ir` is the exact model that will be
solved (read `variables[].meaning` and `assumptions[]` — that is where a misunderstanding shows up),
and `compile_preview.n_binary_vars` is the number `QOPT_MAX_VARS` is measured against.

Errors use the same codes; `FORMULATION_INVALID` carries the `errors[]` list.

### An uploaded table under `auto`: formulate, confirm, solve

With a model key configured, a table does not have to be mapped by hand. Upload it
([Datasets](#datasets-remote-intake)), send `problem_type: "auto"` and a `data_ref` with **no**
`mapping` or `options`, and say what you want in your own words — English, Malay or a mix. Nothing is
solved until you have read what the formulation engine made of those words and sent it back.

**Step 1 — formulate.** The model reads your text and a summary of the table (column names and
types, the row count, the first five rows, the distinct values of the text and ID-like columns, and
each numeric column's range — see [the privacy note](OPERATIONS.md#data-privacy)), and never types a number from it: code builds the
model from the columns it binds. It turns every sentence into a requirement with a verbatim quote,
binds the template's fields to your columns, turns every extra rule into a side constraint, asks when
something is missing, and writes a restatement. Code then checks the answer against your text and the
whole table — quotes copied exactly, every name naming exactly one row, every figure inside its own
quote, every sentence covered — and gives the model one chance to repair it.

This example comes from the test harness (`tests/test_traced_api.py`), not a live model: its fake
model client answers with the formulation prompt's own worked example, and the weights and values
in `cargo.csv` are the harness's. The uploaded table:

```csv
item,weight_kg,value_rm
marine spare parts,30,400
frozen prawns,35,550
palm kernel samples,25,300
batik textiles,40,650
rubber gloves,20,250
```
```http
POST /v1/formulate
Content-Type: application/json

{"problem_text": "Van ni boleh bawa 90 kg lagi. Pilih barang untuk maksimumkan jumlah nilai. Udang beku dan alat ganti marin tak boleh dibawa bersama.",
 "data_ref": {"dataset_id": "b88d7e3c47ac448aa658818b362bcfe1"}}
```
```jsonc
HTTP/1.1 200 OK

{
  "status": "ready",                            // "needs_answer" while a blocking question is open
  "trace": {                                    // send this back unchanged as confirmed_trace
    "language": "ms",
    "direction": {"sense": "maximize", "quote": "maksimumkan jumlah nilai"},
    "base": {"kind": "knapsack", "bindings": {
      "name": {"column": "item"}, "weight": {"column": "weight_kg"}, "value": {"column": "value_rm"},
      "capacity": {"value": 90.0, "quote": "boleh bawa 90 kg lagi"}}},
    "side_constraints": [{"id": "C1", "pattern": "not_together", "requirement_id": "R3",
      "mentions": [{"quote": "Udang beku", "entity": "frozen prawns"},
                   {"quote": "alat ganti marin", "entity": "marine spare parts"}],
      "group": null, "k": null, "coef_column": null, "rhs": null, "value": null}],
    "requirements": [
      {"id": "R1", "quote": "Van ni boleh bawa 90 kg lagi", "kind": "hard",
       "status": "modelled", "model_refs": ["base.capacity"], "reason": null},
      …],                                       // R2 objective -> "objective", R3 hard -> "C1"
    "assumptions": ["Setiap barang dibawa sepenuhnya atau ditinggalkan."],
    "open_questions": [],
    "restatement": "Pilih barang untuk dimuatkan ke dalam van supaya jumlah nilai (value_rm) paling tinggi. Jumlah berat (weight_kg) tidak boleh melebihi 90 kg. Frozen prawns (udang beku) dan marine spare parts (alat ganti marin) tidak boleh dipilih bersama. Andaian: setiap barang dibawa sepenuhnya atau ditinggalkan.",
    "prompt_version": "FORMULATOR_V4"
  },
  "review": {                                   // built by code, from the trace and the table
    "status": "ready",
    "base": {"kind": "knapsack", "columns": {"name": "item", "weight": "weight_kg", "value": "value_rm"},
             "figures": {"capacity": {"value": 90.0, "quote": "boleh bawa 90 kg lagi"}}},
    "entity_mappings": [{"constraint_id": "C1", "quote": "Udang beku", "entity": "frozen prawns",
                         "column": "item", "row": 3, "variable": "x_1", "translated": true}, …],
    "constraints": [{"id": "C1", "requirement_id": "R3", "pattern": "not_together",
                     "meaning": "at most one row of S is chosen (no two of them together); S has at least two rows",
                     "ir_label": "C1_not_together", "n_rows": 2,
                     "rows": ["frozen prawns", "marine spare parts"], "always_satisfied": false}],
    "modelled": [{"requirement_id": "R1", "kind": "hard", "quote": "Van ni boleh bawa 90 kg lagi",
                  "model_refs": ["base.capacity"]}, …],
    "not_modelled": [], "questions": [], "blocking_questions": [], "notes": [],
    "mapping_assumptions": ["each row is one indivisible item"],
    "dataset": {"dataset_id": "b88d7e3c47ac448aa658818b362bcfe1", "filename": "cargo.csv", "sha256": "bc9fab4b…", …},
    …
  },
  "formulation": {"kind": "knapsack", "data": {…}},
  "ir": {… "constraints": [{"label": "capacity", …, "rhs": 90.0},
                           {"label": "C1_not_together", "type": "linear_le", …, "rhs": 1.0}], …},
  "assumptions": [ … ],
  "warnings": ["dataset mapping: each row is one indivisible item"],
  "compile_preview": {"n_binary_vars": 13, …},
  "usage": {"llm_input_tokens": …, "llm_output_tokens": …}
}
```

What to read before you confirm:

- **`trace.restatement`** is the text you are confirming, in your language. It has to state every
  figure the model uses and name every row a rule is about as the dataset names it — `frozen prawns
  (udang beku)` — so a wrong figure or a wrong row shows up there.
- **`review.entity_mappings`** says which row each of your phrases was mapped to (`row` counts the
  header as row 1); `translated: true` means your words and the row's name differ.
- **`review.modelled`** lists what carries each rule the model does carry (`model_refs`): a hard
  rule is carried by its own side constraint (`C1`) or by a limit quoted from its own sentence
  (`base.capacity`), never by the objective alone — the server refuses that.
- **`review.not_modelled`** lists every requirement that is not in the model, with its reason, and
  `review.questions` what the engine asked. While a question is **blocking**, `status` is
  `"needs_answer"` and the response has only `status`, `trace`, `review`, `assumptions`, `warnings`
  and `usage` — no `formulation`, `ir` or `compile_preview`. Answer in `problem_text` and formulate
  again.

**Step 2 — confirm and solve.** Send the same `problem_text` and `data_ref` to `POST /v1/jobs`, with
the `trace` exactly as it came back:

```json
{"problem_text": "Van ni boleh bawa 90 kg lagi. Pilih barang untuk maksimumkan jumlah nilai. Udang beku dan alat ganti marin tak boleh dibawa bersama.",
 "data_ref": {"dataset_id": "b88d7e3c47ac448aa658818b362bcfe1"},
 "confirmed_trace": { … the trace from step 1, unchanged … }}
```

→ `202`, like any job. The server re-runs every check against the same text and table without
calling the formulation model — so this step works with no key — and lowers the trace the way step 1
did, so the job solves the model you previewed. The result's `formulation` block adds `trace` and `review`,
with `"source": "llm"` and `"prompt_version": "FORMULATOR_V4"`. A `confirmed_trace` is accepted only with
a `data_ref` to the uploaded table it was formulated against (anything else is `422
VALIDATION_ERROR`). On both steps, each requirement the model does not carry (every kind but
background `context`) is a line in `warnings[]` (from the harness):

```json
"not in the model (soft requirement R4): \"Lebih baik bawa sarung tangan getah\" - a preference without a weight"
```

| Situation | Response |
|---|---|
| step 1 with no key on the server, or `options.llm: "offline"` | `422 NO_LLM_AVAILABLE` |
| step 1 with `data_ref.mapping` or `options`, or a `problem_text` containing `<problem_text>`, `<dataset_profile>`, `<entity_index>` or `<templates>` | `422 VALIDATION_ERROR`, before any model call |
| step 1: the answer fails the checks after the one repair round | `422 FORMULATION_INVALID` with `errors[]`; the tokens are billed |
| step 2 without `confirmed_trace` | `422 CONFIRMATION_REQUIRED` |
| step 2 with `confirmed_trace` under another `problem_type`, with `data`, or with `data_ref.mapping`/`options`; a trace that does not match its schema, or one over 256 KB | `422 VALIDATION_ERROR` |
| step 2 with an edited trace, other text, another table, or a trace from another prompt version | `422 FORMULATION_INVALID`, `errors[].path` prefixed `confirmed_trace.` (`TRACE_VERSION` for the version) |
| step 2 while a blocking question is open | `422 FORMULATION_NEEDS_ANSWER` with `blocking_questions` |

Step 1 is synchronous: the request stays open for the model call — two with the repair round — and
the client timeout per call is `QOPT_LLM_TIMEOUT_S` (90 s). A proxy that cuts requests at 60 s can
time out first: send the same body to [`POST /v1/formulations`](#in-the-background-post-v1formulations)
instead, which runs it in the background.

Captured refusals from a server with no key — step 1, then step 2 without a confirmation:

```http
HTTP/1.1 422 Unprocessable Entity

{"supported_types": ["tsp", "knapsack", "maxcut", "portfolio", "scheduling"],
 "type": "https://qopt.dev/errors/NO_LLM_AVAILABLE",
 "title": "No LLM available for free-text formulation", "status": 422,
 "detail": "A table submitted with problem_type 'auto' is read by the formulation engine, and no language model is available here (no ANTHROPIC_API_KEY is configured). Name the template (problem_type) and map the columns yourself (data_ref.mapping) to formulate without it.",
 "error_code": "NO_LLM_AVAILABLE", "stage": "formulating",
 "request_id": "0343803d-1848-4802-8bbd-5c11cab26f37"}
```
```http
HTTP/1.1 422 Unprocessable Entity

{"dataset_id": "341777ce257a4dc38e7ebc136dedcec1", "next": "POST /v1/formulate", "llm_available": false,
 "type": "https://qopt.dev/errors/CONFIRMATION_REQUIRED",
 "title": "The formulation must be confirmed before it is solved", "status": 422,
 "detail": "problem_type 'auto' cannot route an uploaded table on its own: a table becomes a model only through the formulation engine, and its restatement has to be confirmed before anything is solved. POST /v1/formulate with this problem_text and data_ref, check the restatement and review it returns, then send its trace back here as confirmed_trace. Or name the template (problem_type) and map the columns yourself (data_ref.mapping).",
 "error_code": "CONFIRMATION_REQUIRED", "stage": null,
 "request_id": "8ab22ab7-8090-41cf-bda3-606dc807fe95"}
```

### The language model's check (`options.assist`): check, confirm, solve

For a named `problem_type` (or `generic`) with your own `data` or mapped `data_ref`: instead of
reading `problem_text` for its direction only, the language model reads it against your data, in
both directions, and nothing is solved until you confirm what it found. Your template and your data
stay exactly as they are: the check never picks another template, never changes a figure, and never
sets a penalty weight — the rules it adds become ordinary constraints whose penalties the compiler
proves like every other.

1. **Check.** `POST /v1/formulate` (or, behind a proxy that cuts long requests,
   [`POST /v1/formulations`](#in-the-background-post-v1formulations)) with `options.assist: true`.
   One model call (two with the repair round); the answer is checked by the server against your
   text and your data before you see it. The response adds:
   - `status` — `"ready"` when your text and your data agree, `"mismatch"` when something must be
     acknowledged before solving: your text and your data disagree, your text asks for something the
     model does not do, your data sets a limit or rule your text does not state, or a question about
     one of those is open;
   - `assist` — the check to confirm: every sentence of your text as a requirement with its status
     (`in_model` · `added` · `conflicts_with_data` · `missing_from_data` · `not_added` ·
     `needs_answer`), the rules added (`side_constraints`), the findings about your data
     (`data_findings`: `not_in_text` or `contradicts_text`, each pointing at a field and a row — the
     model never types a value from your data), questions and a restatement, stamped by the server
     with what it was made against and signed with the server's key (`server_mac`, an HMAC-SHA256
     over everything else):
   ```json
   {
    "prompt_version": "ASSIST_V1",
    "kind": "knapsack",
    "data_sha256": "900c03a1b48916e14987d9f48c2aeb55e0dc588f0610a04fc1427010aa2f9e20",
    "text_sha256": "876ee9a0073b683f8a303a5336a5ff6da7eb561e0956496895902494219493fe",
    "server_mac": "dd4beb2f4b2a7c9f4118468b7c426b7a20b0a37beda4f35fe44879c42114022f"
   }
   ```
   - `review` — built by code, not by the model, for a person to read before solving: the values from
     your data are read by the server, `optimises` says in the server's words what the model
     optimises, and each sentence already in the model lists what carries it (`carried_by`, with the
     data's value) — compare them with your own words. Each finding (`data_vs_text`) and question has
     `mismatch`: `true` for one to acknowledge, `false` for a note that needs no decision (the rows'
     own numbers, which the template reads whatever the text says, or a question about a rule the
     model carries);
   - the model with the rules added, in `ir` and `compile_preview` (`formulation` is your template's
     data, or your custom model, as you sent it).
2. **Confirm and solve.** `POST /v1/jobs` with the same `problem_type`, `problem_text` and
   `data`/`data_ref`, the `assist` object unchanged as `confirmed_assist`, and — when `status` was
   `"mismatch"` and the person who asked has seen the mismatches and chosen to solve anyway —
   `"acknowledge_mismatches": true`. No model call: the check is re-run against exactly the data that
   will be solved, so a confirmation works on a server without a key, and a changed text, dataset,
   template or prompt version is refused — as is a check changed after it was issued, even a
   consistent change: its signature no longer matches. Servers that confirm each other's checks
   share one `QOPT_ASSIST_SECRET` ([OPERATIONS.md](OPERATIONS.md)).

What the rules can be depends on the template: knapsack and portfolio take `not_together`,
`include`, `exclude`, `requires`, `at_least_k`, `at_most_k`, `exactly_k`, `at_least_one`,
`linear_le` and `linear_ge` (over `weight`/`value`, or `expected_return`); a `generic` model takes
the eight selection rules over its yes/no variables; tsp, maxcut and scheduling take none yet — a
rule your text asks for there comes back `not_added` with its reason, and the check still compares
your text with your data both ways.

Captured from the test harness with a faked model (not a live model) — the knapsack template's own
example data, and the text `"Choose items to load to maximise the total value. The truck can carry
120 kg. Do not load the frozen durian, and load at most 3 items. Delivery is on Monday."`:

```jsonc
// POST /v1/formulate  {"problem_type": "knapsack", "problem_text": "…", "data": {…}, "options": {"assist": true}}
// → 200; "status": "mismatch"; "ir" and "compile_preview" carry the constraints
//   capacity, C1_exclude and C2_at_most_k (15 binary variables); the review:
{
 "prompt_version": "ASSIST_V1",
 "kind": "knapsack",
 "status": "mismatch",
 "optimises": {
  "direction": "maximize",
  "what": "the total value of the items taken"
 },
 "data": {
  "sha256": "900c03a1b48916e14987d9f48c2aeb55e0dc588f0610a04fc1427010aa2f9e20",
  "source": "inline"
 },
 "added": [
  {
   "id": "C1",
   "requirement_id": "R3",
   "quote": "Do not load the frozen durian",
   "pattern": "exclude",
   "meaning": "no row of S is chosen",
   "ir_label": "C1_exclude",
   "n_rows": 1,
   "rows": [
    "Frozen durian"
   ],
   "k": null,
   "rhs": null,
   "coef_column": null,
   "always_satisfied": false
  },
  {
   "id": "C2",
   "requirement_id": "R4",
   "quote": "load at most 3 items",
   "pattern": "at_most_k",
   "meaning": "at most k rows of S are chosen",
   "ir_label": "C2_at_most_k",
   "n_rows": 6,
   "rows": [
    "Electronic components",
    "Frozen durian",
    "Palm oil samples",
    "Textiles",
    "Rubber gloves",
    "Herbal supplements"
   ],
   "k": 3,
   "rhs": null,
   "coef_column": null,
   "always_satisfied": false
  }
 ],
 "entity_mappings": [
  {
   "constraint_id": "C1",
   "quote": "frozen durian",
   "entity": "Frozen durian",
   "variable": "x_1",
   "translated": false
  }
 ],
 "in_model": [
  {
   "requirement_id": "R1",
   "kind": "objective",
   "quote": "Choose items to load to maximise the total value",
   "model_refs": [
    "objective"
   ],
   "carried_by": [
    {
     "ref": "objective",
     "what": "the objective: the total value of the items taken"
    }
   ]
  }
 ],
 "text_vs_data": [
  {
   "requirement_id": "R2",
   "kind": "hard",
   "status": "conflicts_with_data",
   "quote": "The truck can carry 120 kg",
   "reason": "The text says 120 kg; the data's capacity is 100.",
   "data": [
    {
     "field": "capacity",
     "entity": null,
     "value": 100.0
    }
   ]
  }
 ],
 "data_vs_text": [
  {
   "id": "D1",
   "issue": "contradicts_text",
   "field": "capacity",
   "entity": null,
   "value": 100.0,
   "fact": "the capacity",
   "requirement_id": "R2",
   "note": "The text says the truck carries 120 kg, but the data's capacity is 100.",
   "mismatch": true
  }
 ],
 "not_added": [],
 "background": [
  {
   "requirement_id": "R5",
   "kind": "context",
   "quote": "Delivery is on Monday.",
   "reason": "Background; it states no rule."
  }
 ],
 "questions": [
  {
   "id": "Q1",
   "requirement_id": "R2",
   "question": "Which capacity is right: 120 kg, as the text says, or 100, as the data says?",
   "mismatch": true
  }
 ],
 "restatement": "Choose items to load so that their total value is as large as possible. The data limits the total weight to 100, but the text says the truck carries 120 kg; if you solve anyway, the model keeps the data's 100. Frozen durian is never loaded, and at most 3 items are loaded. Delivery on Monday is background and changes nothing.",
 "notes": [],
 "mismatch_count": 1
}
```

Its warnings take the place of the structured routes' scope notice:

```json
[
 "the text and the data disagree (hard requirement R2): \"The truck can carry 120 kg\" - The text says 120 kg; the data's capacity is 100; the data holds capacity = 100; the model uses the data",
 "open question Q1 for R2: Which capacity is right: 120 kg, as the text says, or 100, as the data says?"
]
```

Sending it to `POST /v1/jobs` without the acknowledgement:

```http
HTTP/1.1 422 Unprocessable Entity

{
 "mismatches": [
  {
   "kind": "data_finding",
   "id": "D1",
   "issue": "contradicts_text",
   "field": "capacity",
   "entity": null,
   "note": "The text says the truck carries 120 kg, but the data's capacity is 100."
  },
  {
   "kind": "requirement",
   "id": "R2",
   "status": "conflicts_with_data",
   "quote": "The truck can carry 120 kg",
   "reason": "The text says 120 kg; the data's capacity is 100."
  },
  {
   "kind": "question",
   "id": "Q1",
   "requirement_id": "R2",
   "question": "Which capacity is right: 120 kg, as the text says, or 100, as the data says?"
  }
 ],
 "type": "https://qopt.dev/errors/MISMATCH_NOT_ACKNOWLEDGED",
 "title": "The text and the data do not match",
 "status": 422,
 "detail": "The check found 1 thing(s) where the text and the data do not match, and they were not acknowledged. Show them to the customer; to solve anyway, send acknowledge_mismatches: true (the model then uses the data, plus the rules added).",
 "error_code": "MISMATCH_NOT_ACKNOWLEDGED",
 "stage": "formulating",
 "request_id": "46ff329d-1cc8-4c15-9448-945bbb24bdca"
}
```

With `"acknowledge_mismatches": true` the job solves the data's model (capacity 100) plus the two
rules, and the result's `formulation.review.acknowledged` is `true`.

| Case | Answer |
|---|---|
| `options.assist` with `problem_type: "auto"`, or a `problem_text` containing an input tag (`<problem_text>`, `<template>`, `<data_brief>`, `<entity_index>`, `<catalogue>`, …) | `422 VALIDATION_ERROR`, before any model call |
| no key on the server, or `options.llm: "offline"` | `422 NO_LLM_AVAILABLE`, before any model call |
| the answer fails the checks after the one repair round | `422 FORMULATION_INVALID` with `errors[]`; the tokens are billed |
| `confirmed_assist` with `problem_type: "auto"` or with `confirmed_trace`; `acknowledge_mismatches` without `confirmed_assist`; a check over 256 KB | `422 VALIDATION_ERROR` |
| a `confirmed_assist` from another prompt version, for another template, with other text or other data, or edited so that a check fails | `422 FORMULATION_INVALID`, `errors[].path` prefixed `confirmed_assist.` (`ASSIST_VERSION`, `ASSIST_KIND`, `ASSIST_TEXT_CHANGED`, `ASSIST_DATA_CHANGED`, or the check's own code) |
| a `confirmed_assist` changed after it was issued in a way every check accepts, or issued by a server with another key | `422 FORMULATION_INVALID` with `ASSIST_SIGNATURE` at `confirmed_assist.server_mac` |
| a check with mismatches, not acknowledged | `422 MISMATCH_NOT_ACKNOWLEDGED` with `mismatches` |

What the check sends to Anthropic is listed in [OPERATIONS.md](OPERATIONS.md) (Data privacy).

### In the background: `POST /v1/formulations`

The same body as `POST /v1/formulate`, the same dry run, run in the background — for a client behind
a proxy that cuts requests (a dev tunnel answers 504 after 60 s, and a dry run that calls the
language model can take longer). Auth: `X-API-Key`.

**`POST /v1/formulations` → `202`**, with a `Location` header:

```json
{"formulation_id": "6f6d6cc742de48fda1c946497a0618ad", "status": "running", "links": {"self": "/v1/formulations/6f6d6cc742de48fda1c946497a0618ad"}, "deduplicated": false}
```

The same body from the same account while its check is running, or within 120 s of it finishing
successfully, returns that check with `"deduplicated": true` (and its `status`, `"done"` once it has
finished), so resending a POST that a proxy dropped is safe. A failed check is not reused: sending the
same body again runs the check again. Refusals that need no work come back at once
(`422 VALIDATION_ERROR`, `422 NO_LLM_AVAILABLE` — for `options.assist`, and for a table under
`auto`), and at most 2 checks run per account at a time (`429 RATE_LIMITED` with `Retry-After`).

**`GET /v1/formulations/{formulation_id}` → `200`** — poll it:

```json
{"formulation_id": "6f6d6cc742de48fda1c946497a0618ad", "status": "running", "created_at": "2026-09-24T06:43:53Z"}
```
```jsonc
{"formulation_id": "6f6d6cc742de48fda1c946497a0618ad", "status": "done", "created_at": "2026-09-24T06:43:53Z", "finished_at": "2026-09-24T06:43:57Z", "result": { … exactly the body POST /v1/formulate returns … }}
```

A failed check comes back with `"status": "failed"` and `"error"`: the problem+json body the
synchronous route would have returned, with the POST's request id. Checks are kept in the server's
memory, for your account only, for `QOPT_FORMULATION_TTL_S` (3600 s) after they finish, and are lost
when the server restarts; the server holds at most 100 checks across all accounts, and past that the
oldest finished one goes first, before its time is up. An unknown, expired, evicted or lost id — or
another account's — is `404 FORMULATION_NOT_FOUND`; run the check again.

---

## Catalog and account

### `GET /v1/templates`

The self-serve onboarding surface. Auth: `X-API-Key`. → `200`, an array of:

```jsonc
{"id": "knapsack",
 "title": "Load selection (0/1 knapsack)",
 "description": "Choose which items, shipments or projects to take so that total value is maximised without exceeding a single capacity limit (weight, volume, budget). One binary variable per item plus the capacity constraint's slack bits, bounded by the deployment's QOPT_MAX_VARS.",
 "industries": ["logistics", "procurement", "manufacturing", "capital budgeting"],
 "data_schema": { /* JSON Schema for the `data` field — see TEMPLATES.md */ },
 "example_text": "A courier van leaving Port Klang has 100 kg of spare capacity. …",
 "example_request": { /* a ready-to-POST body */ },
 "limits": {"min_items": 1, "max_items": 10000, "binaries": "one per item, plus capacity slack bits",
            "sized_by": "QOPT_MAX_VARS", "max_vars": 10000}}
```

### `GET /v1/templates/{template_id}`

One template. → `200` with the same object. An unknown id is a **`422`**, not a `404`, and the body
names every supported id:

```http
GET /v1/templates/does_not_exist
```
```http
HTTP/1.1 422 Unprocessable Entity

{"template_id": "does_not_exist",
 "supported": ["tsp", "knapsack", "maxcut", "portfolio", "scheduling"],
 "type": "https://qopt.dev/errors/VALIDATION_ERROR", "title": "Request validation failed",
 "status": 422,
 "detail": "unknown problem_type 'does_not_exist'; supported templates: tsp, knapsack, maxcut, portfolio, scheduling",
 "error_code": "VALIDATION_ERROR", "stage": "formulating",
 "request_id": "bbaeabdd-4b0a-4fed-b142-6279183db061"}
```

### `GET /v1/solvers`

What you can run. Auth: `X-API-Key`. → `200`. The same rows for every key, because every solver is
open to every key. Each row carries the solver's class (`classical` | `quantum_inspired` |
`quantum_simulated`) and the `device` it will actually use on this deployment (`cpu` | `cuda`; `null`
for the hardware slot). Captured on a machine with a CUDA device:

```json
[
  {"name": "exact",
   "description": "Exhaustive enumeration (dimod ExactSolver): the certificate provider at small scale. Returns the true optimum with an 'optimal' certificate for models up to 18 binary variables. Available to every API key.",
   "max_vars": 18, "is_quantum_circuit": false, "solver_class": "classical", "device": "cpu", "available_to_you": true},
  {"name": "annealer",
   "description": "Simulated annealing (dwave-samplers): a classical Metropolis heuristic and the CPU workhorse at any size. Seeded and reproducible; restarts are sized to the model and the time budget; heuristic certificate. Available to every API key.",
   "max_vars": 10000, "is_quantum_circuit": false, "solver_class": "classical", "device": "cpu", "available_to_you": true},
  {"name": "tabu",
   "description": "Tabu search (dwave-samplers TabuSampler): a second, independent classical CPU heuristic and the designated baseline row that every GPU solver is measured against under an equal time budget (the benchmark tables show how it, the annealer and sb actually compare). Seeded and reproducible (bounded by restarts, not by the wall clock); heuristic certificate. Available to every API key.",
   "max_vars": 10000, "is_quantum_circuit": false, "solver_class": "classical", "device": "cpu", "available_to_you": true},
  {"name": "pt",
   "description": "Parallel tempering (replica exchange Monte Carlo, Swendsen and Wang 1986; Hukushima and Nemoto 1996) with parallel-trial single-flip moves and cached local fields, batched over replicas x temperatures on the GPU with PyTorch/CUDA (CPU fallback with a warning when no CUDA device exists). A classical heuristic with no quantum lineage: the GPU only batches the chains, and no speed claim is made -- it is the GPU-classical row the GPU quantum-inspired solvers are compared against. Runs only on an explicit request (never chosen by 'auto'), alone on the GPU under an exclusive lease; seeded; the temperature ladder is derived from the model and every swap rate is recorded; heuristic certificate. Available to every API key.",
   "max_vars": 10000, "is_quantum_circuit": false, "solver_class": "classical", "device": "cuda", "available_to_you": true},
  {"name": "sb",
   "description": "Simulated bifurcation (Goto et al., Sci. Adv. 2019/2021), discrete or ballistic, batched over parallel replicas on the GPU with PyTorch/CUDA (CPU fallback with a warning when no CUDA device exists). A classical quantum-inspired heuristic: no quantum hardware is involved and no speed claim is made. Runs alone on the GPU under an exclusive lease; seeded; heuristic certificate. Available to every API key.",
   "max_vars": 10000, "is_quantum_circuit": false, "solver_class": "quantum_inspired", "device": "cuda", "available_to_you": true},
  {"name": "sqa",
   "description": "Simulated quantum annealing (Martonak, Santoro and Tosatti, Phys. Rev. B 2002): path-integral Monte Carlo over Trotter slices of the transverse-field Ising model, the transverse field ramped down while the temperature stays fixed, batched over parallel replicas on the GPU with PyTorch/CUDA (CPU fallback with a warning when no CUDA device exists). A classical quantum-inspired heuristic: quantum tunnelling is modelled by the coupling between slices, no quantum hardware is involved and no speed claim is made. Runs only on an explicit request (never chosen by 'auto'), alone on the GPU under an exclusive lease; seeded; heuristic certificate. Available to every API key.",
   "max_vars": 10000, "is_quantum_circuit": false, "solver_class": "quantum_inspired", "device": "cuda", "available_to_you": true},
  {"name": "qaoa",
   "description": "QAOA statevector simulation: on the GPU through a purpose-built PyTorch kernel validated against Qiskit Aer (Qiskit Aer on the CPU when no CUDA device exists). Statevector simulation costs 2^n memory and is exponentially slower as the problem grows: it exists to validate the formulation and demonstrate quantum-algorithm readiness, not for speed. Runs only on an explicit request (never chosen by 'auto'), up to 24 binary variables on the CPU and 30 on the GPU, always subject to the GPU memory guard; heuristic certificate. Available to every API key.",
   "max_vars": 30, "is_quantum_circuit": true, "solver_class": "quantum_simulated", "device": "cuda", "available_to_you": true},
  {"name": "hardware",
   "description": "Execution on real quantum hardware through a D-Wave Leap or IBM Runtime adapter. No adapter is installed on this deployment, so no caller can run on hardware; requesting it returns 403 rather than silently falling back to a simulator.",
   "max_vars": null, "is_quantum_circuit": true, "solver_class": "quantum_hardware", "device": null, "available_to_you": false}
]
```

`available_to_you` is `true` on every registered backend and survives only because clients parse it;
the single `false` is the uninstalled `hardware` slot. There is no `tier_required` field — it was
removed with the plans.

On a deployment without a CUDA device the `pt`, `sb`, `sqa` and `qaoa` rows say `"device": "cpu"` and
`qaoa`'s `max_vars` is 24; requesting them still works (torch on the CPU / Qiskit Aer) and every such
result records `solver.device: "cpu"` plus a warning.

`solver_class` and `device` are independent axes: the class names the algorithm's lineage, the device
names the chip. `pt` (parallel tempering) is `classical` **and** `cuda` — the GPU-classical row — so
the benchmark tables can compare the GPU quantum-inspired rows (`sb`, `sqa`) with a classical algorithm
on the same GPU under the same budget.

Routing when `options.solver` is `"auto"`: `n ≤ 18` → `exact`; `n > 18` → `annealer`, unless the
operator has opted in (`QOPT_AUTO_GPU_SB=true`, default off) and the machine has a CUDA device and
`n > 200` → `sb`. **`auto` never selects `qaoa`, in any configuration**, and never selects `pt` or `sqa`
either (they run only by name) — see
[`QUANTUM_HONESTY.md`](QUANTUM_HONESTY.md). Now that `qaoa` is reachable by every key, that rule is
the only thing keeping an unsuspecting request off an exponential simulator: you get it when you ask
for it by name, never by accident.

GPU solves run **one at a time** under an exclusive lease. The result reports the wait in
`solver.gpu_queue_wait_ms`; the solver's clock only starts once it holds the GPU, so the wait is not
charged to your time budget. A wait above the operator's cap (default 300 s) fails the job at the
`solving` stage with `SOLVER_TIMEOUT` and the detail *"The GPU queue was full …"*. A QAOA model whose
2ⁿ statevector does not fit the free GPU memory fails with `PROBLEM_TOO_LARGE_FOR_TIER`, the detail
naming the GB needed and the largest n this GPU affords.

Requesting `hardware` is accepted at submit time (`202`) and fails the job at the `solving` stage, so
read it from the result closure. It is the only solver name that can be refused for a reason other
than size:

```json
{"job_id": "d6a7d18c-e895-4fad-9f99-4a7567b30029", "status": "failed",
 "error": {"error_code": "FORBIDDEN_TIER",
           "detail": "Quantum hardware execution is not available: no hardware adapter is installed on this deployment, so there is nothing to run on. Every simulator and classical solver in GET /v1/solvers is open to you.",
           "stage": "solving"}}
```

### `GET /v1/usage`

Your metered usage. Auth: `X-API-Key`. → `200`.

Query: `from` and `to` (`YYYY-MM-DD`; default is the last 30 days), `format` (`json` or `csv`;
anything else is `422`).

```http
GET /v1/usage
```
```json
{
  "tenant_id": "7f774969b5674fb3916d6a7246ea70d1",
  "period": {"from": "2026-08-05", "to": "2026-09-03"},
  "metrics": {"jobs_submitted": 3, "jobs_succeeded": 1, "jobs_failed": 1,
              "llm_input_tokens": 0, "llm_output_tokens": 0,
              "solver_wall_ms": 128, "variables_total": 15},
  "daily": [
    {"jobs_submitted": 3, "jobs_succeeded": 1, "jobs_failed": 1,
     "llm_input_tokens": 0, "llm_output_tokens": 0,
     "solver_wall_ms": 128, "variables_total": 15, "date": "2026-09-03"}
  ]
}
```

```http
GET /v1/usage?format=csv
```
```
content-type: text/csv; charset=utf-8

date,jobs_submitted,jobs_succeeded,jobs_failed,llm_input_tokens,llm_output_tokens,solver_wall_ms,variables_total
2026-09-03,3,1,1,0,0,128,15
```

Failed jobs still bill the work that ran (notably LLM tokens spent before the failure).

---

## Health and ops

No auth on any of these three. Keep them behind your reverse proxy in an exposed deployment.

### `GET /healthz`

```json
{"status": "ok", "mode": "offline", "version": "1.0.0"}
```

`mode` is `"llm"` when an Anthropic key is configured, `"offline"` otherwise.

### `GET /readyz`

`200` when the database is reachable and the solver registry loaded; `503` (as problem+json)
otherwise. LLM availability is reported but is **not** a readiness dependency.

```json
{"status": "ready", "db": true, "solvers": ["exact", "annealer", "tabu", "pt", "sb", "sqa", "qaoa"], "llm_available": false}
```

### `GET /metrics`

Minimal Prometheus text (`text/plain; version=0.0.4`). Captured after a session of traffic:

```
# HELP qopt_http_requests_total HTTP responses by status code
# TYPE qopt_http_requests_total counter
qopt_http_requests_total{code="200"} 192
qopt_http_requests_total{code="202"} 25
qopt_http_requests_total{code="429"} 47
# HELP qopt_jobs_total Jobs by terminal status
# TYPE qopt_jobs_total counter
qopt_jobs_total{status="cancelled"} 1
qopt_jobs_total{status="failed"} 4
qopt_jobs_total{status="succeeded"} 19
# HELP qopt_solver_ms_total Solver wall ms by backend
# TYPE qopt_solver_ms_total counter
qopt_solver_ms_total{backend="annealer"} 68723
qopt_solver_ms_total{backend="exact"} 598
qopt_solver_ms_total{backend="qaoa"} 3098
# HELP qopt_queue_depth Queued jobs waiting for a worker
# TYPE qopt_queue_depth gauge
qopt_queue_depth 0
```

The vocabulary is `qopt_jobs_total{status}`, `qopt_queue_depth`, `qopt_llm_tokens_total{direction}`,
`qopt_solver_ms_total{backend}`, `qopt_http_requests_total{code}`. A series appears only once it has
been incremented at least once — `qopt_llm_tokens_total` is absent on an offline deployment, which is
correct and not a fault. Counters are in-process and reset on restart.

---

## Admin

All admin routes take `X-Admin-Key: <QOPT_ADMIN_KEY>` and no API key. With `QOPT_ADMIN_KEY` unset,
every one of them answers `401`. There is no bootstrap-over-HTTP path: the first tenant comes from the
first-boot demo seed or from `python scripts\create_tenant.py`.

### `POST /v1/admin/tenants` → `201`

```http
POST /v1/admin/tenants
X-Admin-Key: docs-scratch-admin-key
Content-Type: application/json

{"name": "acme-logistics"}
```
```json
{
  "tenant_id": "e2677a005bd0482f832eb5e1b6678c35",
  "api_key": "qopt_sk_d2joqH1n5zNg0t75hY2phyAtId2sJOxS0iGWfeJqGCE",
  "name": "acme-logistics"
}
```

**`api_key` is shown exactly once.** Only its sha256 is stored; it cannot be recovered.

The name is the only input: there is no plan to choose, and the new tenant can use every feature
immediately. The request body is closed, so sending a `tier` field is a `422`.

### `GET /v1/admin/tenants` → `200`

No key material is ever returned.

```json
[
  {"id": "7f774969b5674fb3916d6a7246ea70d1", "name": "demo",
   "disabled": false, "created_at": "2026-09-03T06:21:55.485Z"},
  {"id": "e2677a005bd0482f832eb5e1b6678c35", "name": "acme-logistics",
   "disabled": false, "created_at": "2026-09-03T06:22:59.213Z"}
]
```

### `PATCH /v1/admin/tenants/{tenant_id}` → `200`

Body `{disabled}`. It is the only per-tenant switch there is — every enabled tenant gets every
feature, so there is nothing else to patch. An empty body is a `422`.

```http
PATCH /v1/admin/tenants/e2677a005bd0482f832eb5e1b6678c35
{"disabled": true}
```
```json
{"id": "e2677a005bd0482f832eb5e1b6678c35", "name": "acme-logistics",
 "disabled": true, "created_at": "2026-09-03T06:22:59.213Z"}
```

It takes effect immediately: a disabled tenant is rejected with `403 FORBIDDEN_TIER` on every
authenticated route. Setting it back to `false` restores everything at once.

An unknown `tenant_id` is a **`422 VALIDATION_ERROR`**, not a `404`:

```json
{"tenant_id": "not-a-tenant",
 "type": "https://qopt.dev/errors/VALIDATION_ERROR", "title": "Request validation failed",
 "status": 422, "detail": "unknown tenant_id 'not-a-tenant'",
 "error_code": "VALIDATION_ERROR", "stage": null,
 "request_id": "f951f6b2-2de7-45ba-ab41-ae32238f18e3"}
```

### `POST /v1/admin/tenants/{tenant_id}/rotate-key` → `200`

```json
{"tenant_id": "e2677a005bd0482f832eb5e1b6678c35",
 "api_key": "qopt_sk_Rvn4iezdX_0VNV3_KJ-zM4FkfRmRwdWtbbzRUR0F1mM"}
```

The old key is revoked in the same transaction and starts returning `401` immediately. Shown once.
Unknown tenant → `422`, as above.

### `GET /v1/admin/usage` → `200`

The billing export: every tenant, every day, every metric. Query `from`, `to`, `format=json|csv`.

```json
[
  {"tenant_id": "7f774969b5674fb3916d6a7246ea70d1", "date": "2026-09-03",
   "metric": "baseline_wall_ms", "qty": 0.0},
  {"tenant_id": "7f774969b5674fb3916d6a7246ea70d1", "date": "2026-09-03",
   "metric": "job_failed", "qty": 1.0},
  {"tenant_id": "7f774969b5674fb3916d6a7246ea70d1", "date": "2026-09-03",
   "metric": "job_succeeded", "qty": 1.0},
  {"tenant_id": "7f774969b5674fb3916d6a7246ea70d1", "date": "2026-09-03",
   "metric": "num_variables", "qty": 15.0},
  {"tenant_id": "7f774969b5674fb3916d6a7246ea70d1", "date": "2026-09-03",
   "metric": "solver_wall_ms", "qty": 128.0}
]
```

CSV columns: `tenant_id,date,metric,qty`. The nine metrics are `llm_input_tokens`,
`llm_output_tokens`, `solver_wall_ms`, `baseline_wall_ms`, `num_variables`, `num_reads` (annealer
restarts, tabu reads or simulated-bifurcation replicas actually used), `shots`, `job_succeeded`,
`job_failed`. See [`OPERATIONS.md`](OPERATIONS.md) for turning this into an invoice.

---

## Versioning

- The base path is `/v1`. **Breaking changes ship under `/v2`**, never in place.
- Additive changes — new optional request fields, new response keys, new `warnings[]` strings, new
  values in `solver.params` and in the `verification` block — can land within `/v1`. Parse
  defensively: ignore keys you do not know.
- The model carries its own `ir_version` (currently `"1.1"` — v1.1 added the optional
  `integer_variables` list), versioned independently of the HTTP API.
- On the LLM path, `formulation.prompt_version` (currently `"FORMULATOR_V4"`) records which prompt
  produced the model, so a formulation can be traced to its prompt and diffed after a prompt
  revision (a model's answer is not deterministic; the confirmed trace is what replays exactly). A
  `confirmed_trace` is accepted only under the prompt version that produced it: after a revision,
  formulate again (`FORMULATION_INVALID`, issue code `TRACE_VERSION`). The language model's check
  carries its own version (`assist.prompt_version`, currently `"ASSIST_V1"`), and a
  `confirmed_assist` is likewise accepted only under it (`ASSIST_VERSION`).
- `error_code` values are stable. Titles and `detail` prose are not — never match on them.
- This document is the contract. `/openapi.json` is generated and is a convenience, not the source of
  truth; in particular it does not enumerate the `401`/`403`/`404`/`409`/`429`/`5xx` responses that
  the table above defines.

---

## Appendix A — a generic model

`problem_type: "generic"` lets you send your own binary quadratic model instead of using a template.
Captured request (2026-09-24):

```json
{
  "problem_type": "generic",
  "problem_text": "Maximise the weekly value of the production lines we run within the crew budget.",
  "data": {
    "kind": "generic",
    "sense": "maximize",
    "variables": [
      {"name": "run_line_a", "meaning": "run production line A this week"},
      {"name": "run_line_b", "meaning": "run production line B this week"},
      {"name": "run_line_c", "meaning": "run production line C this week"}
    ],
    "objective": {
      "linear": [{"var": "run_line_a", "coef": 40.0},
                 {"var": "run_line_b", "coef": 30.0},
                 {"var": "run_line_c", "coef": 25.0}],
      "quadratic": [{"var_a": "run_line_a", "var_b": "run_line_b", "coef": -12.0}],
      "constant": 0.0
    },
    "constraints": [
      {"label": "crew_budget", "type": "linear_le",
       "terms": [{"var": "run_line_a", "coef": 3.0},
                 {"var": "run_line_b", "coef": 2.0},
                 {"var": "run_line_c", "coef": 2.0}],
       "group": null, "rhs": 4.0, "k": null, "penalty_hint": null}
    ],
    "decode_spec": {"shape": "selection"},
    "assumptions": ["shared crew capacity of 4 shift-units per week"]
  },
  "options": {"seed": 42, "llm": "offline", "time_limit_s": 30}
}
```

Captured result (abridged: the explanation, formulation, usage and solver params are left out):

```json
{
  "status": "succeeded",
  "solution": {"domain": {"selected": ["run_line_b", "run_line_c"], "assignments": {"run_line_a": 0, "run_line_b": 1, "run_line_c": 1}},
               "assignments": {"run_line_a": 0, "run_line_b": 1, "run_line_c": 1},
               "source": "solver", "produced_by": "exact QUBO enumeration", "feasible": true,
               "violations": [], "checks": [{"label": "crew_budget", "type": "linear_le", "relation": "<=", "lhs": 4.0, "rhs": 4.0, "slack": 0.0, "satisfied": true}],
               "repair_applied": false, "repair_log": []},
  "objective_value": 55.0,
  "kpis": {"objective_value": 55.0, "n_selected": 2, "n_variables": 3, "baseline_comparison": {"baseline_objective": 55.0, "solution_objective": 55.0, "improvement_pct": 0.0}},
  "quality": {"certificate": "optimal", "baseline_method": "exhaustive",
              "baseline_objective": 55.0, "baseline_wall_ms": 0, "gap_vs_baseline": 0.0,
              "gap_vs_baseline_pct": 0.0, "optimal_objective": 55.0, "baseline_feasible": true,
              "solver_feasible": true,
              "reference": {"method": "exhaustive", "status": "proven_optimal", "objective": 55.0, "bound": 55.0, "time_s": 0.0002, "reason": null},
              "gap_vs_exact": 0.0, "gap_vs_exact_pct": 0.0, "optimality_gap_bound": 0.0,
              "optimality_gap_bound_pct": 0.0, "solver_objective": 55.0, "solver_gap_vs_exact": 0.0,
              "solver_gap_vs_exact_pct": 0.0, "solver_gap_vs_baseline": 0.0, "solver_gap_vs_baseline_pct": 0.0},
  "solver": {"backend": "exact", "solver_class": "classical", "device": "cpu", "gpu_name": null, "gpu_queue_wait_ms": null, "exclusive_gpu": false, "n_binary_vars": 6, "best_energy": -0.87060546875, "wall_ms": 0, "mode": "simulated"},
  "warnings": ["The model was built from the supplied data; problem_text was used only to confirm the optimization direction. …"]
}
```

Model rules: the objective is at most quadratic; constraint types are
`linear_eq`, `linear_le`, `linear_ge` (with `terms` + `rhs`), `one_hot` (with `group`) and
`exactly_k` (with `group` + `k`); every constraint object carries all seven keys with `null` for the
ones its type does not use; variable names match `^[A-Za-z][A-Za-z0-9_]{0,63}$`; caps are 256
variables, 512 constraints and 20 000 quadratic terms. Violations come back as
`FORMULATION_INVALID` (422) with the `errors[]` list.

### Bounded integer variables

Beside the binary `variables`, a `generic` model may declare **bounded integers** — a quantity to be
decided per entity, within a range you supply:

```json
"integer_variables": [
  {"name": "x1", "meaning": "amount decided for entity x1", "lower": 14.0, "upper": 19.0, "bits": 1}
]
```

Each one is fixed-point encoded on `bits` binary variables:

```
x1 = lower + (upper − lower) / (2^bits − 1) · Σ_j 2^j b_j
```

- **The bounds are enforced by the encoding, never by a penalty.** Every bitstring decodes to a value
  inside `[lower, upper]`, and both ends are reachable. `compile_preview.penalty_report` carries one
  row per bounded integer with `M: 0.0`, `method: "encoding"` and a `note` saying exactly this —
  do not add a constraint of your own to restate a bound.
- **Resolution.** `verification.integer_variables` reports
  `resolution = (upper − lower) / (2^bits − 1)` and the number of reachable amounts (`levels`). When
  the resolution exceeds 1 the entry is flagged `coarse` and a `warnings[]` line names the gap: the
  amounts between grid points cannot be chosen, so the discrete optimum may miss the continuous one.
  Each extra bit doubles the reachable amounts and costs one compiled binary variable.
- **Size.** `len(variables) + Σ bits` must be ≤ 256, and the compiled total (those plus slack bits)
  is what `QOPT_MAX_VARS` counts — a 52-row dataset at `bits: 4` is 208 compiled
  variables.
- **Where they may appear.** Objective `linear`, objective `quadratic` (including a self-pair
  `{"var_a": "x1", "var_b": "x1"}`, which is a genuine square `x1²`, not `x1`) and constraint
  `terms`. **Not** in a `one_hot` / `exactly_k` `group` — cardinality over a quantity has no reading,
  and it is rejected as `INTEGER_VAR_IN_GROUP`.
- **What comes back.** `solution.domain.amounts` holds the decided quantity per variable,
  `solution.assignments` reports amounts rather than bits, and `solution.checks` lists every original
  constraint with the left-hand side the answer achieves **in your units** — a total of `56.0`, not a
  bit pattern. The feasibility audit, the reported objective and the classical baseline all work on
  those decoded amounts, which is the point: the model that is re-checked is the one you wrote.

An equality over these amounts can be unattainable even when its right-hand side sits inside the
achievable range, because the reachable set is the lattice the step sizes generate. That is caught
before anything is solved — see `UNREACHABLE_EQUALITY` in the error table.

Two things to know about `generic`. Its `formulation.source` is reported as `"template"` even though
you authored the model — the provenance vocabulary has no value for "the customer supplied it". And
`generic` is labelled best-effort: the templates are the supported product, and they carry the
domain decoders, KPIs and repair heuristics that `generic` cannot have.

## Appendix B — an infeasible model still answers

A model whose constraints contradict each other does not fail. It **succeeds**, flagged, with the
violations listed and a server-authored notice at the head of the explanation. Captured 2026-09-24 from
a `generic` model that maximizes `x1 + x2` subject to both `x1 + x2 ≥ 2` (`at_least_two`) and
`x1 + x2 ≤ 1` (`at_most_one`), seed 42 (abridged: the solver block, explanation and formulation are
left out, and seven more repair attempts of the same shape):

```json
{
  "status": "succeeded",
  "objective_value": 1.0,
  "solution": {
    "assignments": {"x1": 0, "x2": 1},
    "source": "solver",
    "produced_by": "exact QUBO enumeration",
    "feasible": false,
    "violations": [{"label": "at_least_two", "type": "linear_ge",
                    "lhs": 1.0, "rhs": 2.0, "slack": 1.0}],
    "repair_applied": false,
    "repair_log": [{"action": "repair_attempt", "sample": 0, "success": false, "violations_before": 1, "violations_after": 1, "message": "sample 0: repair rejected (1 -> 1 violation(s))"}, …]
  },
  "quality": {"certificate": "heuristic", "baseline_method": "exhaustive",
              "baseline_objective": null, "baseline_wall_ms": 0, "gap_vs_baseline": null,
              "gap_vs_baseline_pct": null, "optimal_objective": null, "baseline_feasible": false,
              "solver_feasible": false,
              "reference": {"method": "exhaustive", "status": "infeasible", "objective": null, "bound": null, "time_s": 0.0002, "reason": "exhaustive enumeration found no assignment that satisfies every constraint"},
              "gap_vs_exact": null, "gap_vs_exact_pct": null, "optimality_gap_bound": null,
              "optimality_gap_bound_pct": null, "solver_objective": null, "solver_gap_vs_exact": null,
              "solver_gap_vs_exact_pct": null, "solver_gap_vs_baseline": null,
              "solver_gap_vs_baseline_pct": null},
  "warnings": [
    "The model was built from the supplied data; problem_text was used only to confirm the optimization direction. …",
    "no assignment satisfies every constraint (proven by exhaustive enumeration of the model); every solution will be flagged infeasible.",
    "no solver sample passed the feasibility audit and none could be repaired; the least-violating sample is returned with 1 violation(s)",
    "exhaustive enumeration of the original model found no assignment that satisfies every constraint: the stated constraints are contradictory",
    "the returned answer violates 1 constraint(s); see solution.violations"
  ]
}
```

The explanation begins:

> *Note: this answer violates 1 constraint(s) — see `violations[]`. It is the least-violating
> candidate found, returned so you have a starting point, not a feasible solution.*

**Always check `solution.feasible` before acting on an answer.** A `200` and a `succeeded` status mean
the pipeline ran, not that your constraints are satisfiable.
