# Remote access: submitting work to this machine from another one

Everything QOPT computes — formulation, QUBO compilation, the solvers, the GPU
— runs on **one box**. This document is about the other half: how someone on a
different laptop gets their objective and their dataset *onto* that box, and
their answer back.

There are two doors, and they are the same room:

| Door | For | Auth |
|---|---|---|
| **REST** `/v1/*` | the bundled dashboard, curl, any HTTP client | `X-API-Key` |
| **MCP** `POST /mcp` | Claude and other agent clients | `X-API-Key` |

Every MCP tool wraps a `/v1` route. There is no capability on one that is
missing from the other, and no second set of credentials.

---

## 1. The problem this solves

`POST /v1/jobs` carries the dataset inline, in the request body, capped by
`QOPT_MAX_DATA_BYTES` (8 MB by default). That cap is not arbitrary: the body is
read into memory, parsed to Python objects and re-serialized, which costs about
12.5× the raw payload in peak RSS. Raising it does not scale — it just moves
where the box runs out of memory.

The dataset upload path does not use that field at all. Bytes are streamed to
disk a buffer at a time and never assembled in memory:

> Measured on this machine: a **705 MB / 12,000,000-row CSV** uploaded in 2.1 s,
> during which the server's RSS moved from 569 MiB to 583 MiB — **14 MiB for a
> 705 MB file**. Profiling all 12 million rows took a further 4.4 s at the same
> flat memory.

So the honest summary is:

* **the upload has no size limit** — `QOPT_MAX_UPLOAD_BYTES` defaults to `0`,
  meaning the volume's free space is the only bound;
* **the model built from it does** — it has to fit in RAM to be compiled, and
  `QOPT_MAX_VARS` (10,000 binary variables) is the real ceiling.

Those are different limits and the API keeps them apart. Uploading a 40 GB file
will work. Asking for a 40-GB-sized *model* will be refused, by name, before a
job is queued.

---

## 2. The upload protocol

    POST   /v1/datasets                       open a session      -> dataset_id
    PUT    /v1/datasets/{id}/content?offset=N stream a chunk      (repeat)
    POST   /v1/datasets/{id}/complete         profile it          -> status "ready"
    POST   /v1/jobs  {"data_ref": {...}}      solve it

### Why chunks

Two reasons, both practical:

1. **Memory.** The `PUT` body is consumed from the ASGI stream in 4 MB pieces,
   each handed to a worker thread. Peak cost is one buffer, whatever the file.
2. **Timeouts.** A VS Code dev tunnel hangs up every request after 60 s and the
   limit is not configurable. An upload made of 8 MB requests never has a single
   request long enough to hit it. A one-shot upload of a large file would die
   halfway; a chunked one cannot. The same holds for a dry run that calls the
   language model (an uploaded table under `auto`, or `options.assist`): send it
   to `POST /v1/formulations`, which answers at once and runs it in the
   background, and poll `GET /v1/formulations/{id}` (see [API.md](API.md)).

### Resuming

The protocol is offset-addressed and idempotent, so a dropped connection costs
one round trip rather than the file:

| Situation | Response |
|---|---|
| `offset == received` | append — the normal case |
| `offset < received` | that range already landed; accepted, size unchanged |
| `offset > received` | `409 UPLOAD_OFFSET_MISMATCH`, with `expected_offset` |

Every ack carries `next_offset`. `GET /v1/datasets/{id}` carries it too while a
dataset is still uploading, so a client that lost its place can simply ask.

### Formats

| Format | Streams? | Size limit |
|---|---|---|
| `.csv`, `.tsv` | yes, fully | none |
| `.ndjson`, `.jsonl` | yes, fully | none |
| `.json` | **no** — a JSON document has to be parsed whole | `QOPT_MAX_JSON_OBJECT_BYTES`, 256 MB |

If you have a very large JSON file, re-export it as CSV or NDJSON. The refusal
says exactly this rather than pretending the limit is elsewhere.

Delimiters are sniffed (`,` `;` tab `|`); encoding is UTF-8 with a cp1252
fallback, and the one actually used is recorded in the profile so nothing is
silently mojibaked.

---

## 3. Mapping columns to a template

`POST /v1/datasets/{id}/complete` returns a **profile**: column names, which
columns are numeric, the row count, and a preview window. None of it grows with
the file — which is how a browser on another continent maps a 40 GB CSV without
downloading a byte of it.

You then say which column means what:

```jsonc
{
  "dataset_id": "8bd67199…",
  "mapping": {"name": "item", "weight": "kg", "value": "profit"},
  "options": {"capacity": 500},
  "secondary_dataset_id": null   // portfolio covariance / scheduling conflicts
}
```

| Template | `mapping` | `options` | second file |
|---|---|---|---|
| `knapsack` | `name`, `weight`, `value` | `capacity` | — |
| `maxcut` | `u`, `v`, `weight?` | — | — |
| `tsp` | `layout: "matrix"` | — | — |
| `tsp` | `layout: "long"`, `from`, `to`, `distance` | `symmetrise` | — |
| `portfolio` | `name`, `expected_return` | `budget_k`, `risk_aversion` | covariance matrix |
| `scheduling` | `task`, `allowed_slots` | `n_slots` | conflicts (`task_a,task_b`) |

With a mapping, `problem_type` must be named: `auto` routes on a *data
object's* top-level keys and a CSV has none. With a model key there is a second
way: send `auto` and the `data_ref` with no `mapping`, describe the problem in
words, and the formulation engine binds the columns itself. It needs a
confirmation first — `POST /v1/formulate` returns a restatement and a `trace`,
and the job carries that trace back as `confirmed_trace`; without it the job is
`422 CONFIRMATION_REQUIRED`. See
[API.md](API.md#an-uploaded-table-under-auto-formulate-confirm-solve).

### Two rules the mapping keeps

**Nothing is invented.** A mapping that cannot be right is refused, not
repaired:

* `from` and `to` pointing at one column — every row would be a trip from a
  place to itself;
* a table with no pair structure read as an edge list — one row per *entity*
  is not a routing dataset, and reading it as one would demand *n*(*n*−1) pairs
  it does not contain;
* a non-square distance matrix; a covariance file that does not match the asset
  count; a non-numeric cell in a numeric column (never read as zero).

**Every judgement call is reported.** Symmetrising a half-given distance matrix,
inferring nodes from an edge list, reading an unlabelled covariance grid — each
comes back in `assumptions`, and rides out on the finished job as a
`dataset mapping: …` warning. A model built on a silent guess is not an answer
anyone can act on.

### Dry-run it first

`POST /v1/datasets/{id}/preview-mapping` builds the model from **every row**,
reports its real binary-variable count and its assumptions, and queues nothing:

```json
{"valid": true, "n_binary_vars": 9000, "max_vars": 10000,
 "assumptions": ["each row is one indivisible item"], "data_bytes": 452641}
```

`POST /v1/formulate` with a `data_ref` goes one step further and returns the
compiled QUBO preview.

---

## 4. Submitting

```bash
curl -X POST http://HOST:8000/v1/jobs -H "X-API-Key: $KEY" \
  -H 'Content-Type: application/json' -d '{
    "problem_text": "maximize total profit without exceeding the capacity",
    "problem_type": "knapsack",
    "data_ref": {
      "dataset_id": "8bd67199…",
      "mapping": {"name": "item", "weight": "kg", "value": "profit"},
      "options": {"capacity": 500}
    },
    "options": {"solver": "auto", "seed": 7}
  }'
```

`data` and `data_ref` are mutually exclusive; exactly one is required.

The job row stores the **reference**, not the dataset. The built model is
written to `QOPT_DATA_DIR/jobs/<job_id>.json` and loaded by the worker that
compiles it — because a mapping can legitimately produce something far larger
than any request body (a 10,000-asset portfolio carries a 10⁸-entry covariance
matrix), and a SQLite `TEXT` column is the wrong home for that.

Polling, results, artifacts and cancellation are unchanged.

---

## 5. The dashboard

`GET /dashboard` needs no configuration for any of this. A file under
`QOPT_MAX_DATA_BYTES` is still parsed in the browser, exactly as before. A
larger one is uploaded in chunks with a progress readout, and from then on:

* the row count shown is the one the **server** counted over the whole file,
  and the table underneath is labelled as the preview window it is;
* **Build data on the server** replaces the local build button. This matters:
  the local button maps `ds.rows`, which for an uploaded dataset holds only the
  preview — mapping those would quietly build a model from 20 rows of a
  12-million-row file. The local button is therefore never put in the DOM for a
  server-side dataset, so it cannot fire;
* the request the drawer shows (and its `curl`) carries `data_ref`.

Editing the data object by hand supersedes the reference; whichever the user
touched last is what gets submitted.

---

## 6. MCP

`POST /mcp` speaks JSON-RPC 2.0 (Streamable HTTP), authenticated with the same
`X-API-Key` header. Tools:

| Tool | Wraps |
|---|---|
| `qopt_list_templates` | the template registry + `max_vars` |
| `qopt_upload_dataset` | create + chunked PUT + complete |
| `qopt_list_datasets` / `qopt_get_dataset` | `GET /v1/datasets[/{id}]` |
| `qopt_preview_mapping` | `POST /v1/datasets/{id}/preview-mapping` |
| `qopt_formulate` | `POST /v1/formulate` — with `auto` and an unmapped table, returns the restatement and the `trace` to confirm |
| `qopt_submit_job` | `POST /v1/jobs` — takes `confirmed_trace`, the trace `qopt_formulate` returned, unchanged |
| `qopt_job_status` / `qopt_job_result` | `GET /v1/jobs/{id}[/result]` |

Tool *execution* failures come back as a normal result with `isError: true` and
the problem detail as text, so a model can read the reason and fix its call.
`qopt_formulate` and `qopt_submit_job` arguments that do not form a valid
request come back that way too, as `VALIDATION_ERROR` with the `errors` list.
Only protocol faults (unknown method, malformed body) are JSON-RPC `error`
objects.

MCP carries bytes base64-encoded, which costs a third more on the wire. For a
dataset of any real size, point the agent at the REST chunked upload instead.

Set `QOPT_MCP_ENABLED=false` to serve REST only.

---

## 7. Exposing the box

The server binds `127.0.0.1` by default, which serves nobody but this machine.
Pick one:

| Option | Command | Notes |
|---|---|---|
| **Dev tunnel** (in use here) | `code tunnel --name <box>`, forward 8000 | HTTPS and auth for free. Hard 60 s per-request limit — which the chunked upload is built for. |
| **LAN** | `QOPT_HOST=0.0.0.0` | Plain HTTP: every API key crosses the network in the clear. Trusted networks only. |
| **Reverse proxy** | nginx/Caddy with TLS in front of `127.0.0.1:8000` | The right answer for anything durable. Raise `client_max_body_size` and `proxy_read_timeout`. |

Whichever you choose:

* an **API key is a bearer token**. Give each remote user their own via
  `POST /v1/admin/tenants`; revoke one without touching the others.
* datasets are **tenant-scoped at the repository layer** — another tenant's
  dataset is indistinguishable from a missing one (404), on every route.
* set `QOPT_CORS_ORIGINS` **only** if you serve the dashboard from a different
  origin than the API. Same-origin — the bundled dashboard — needs nothing, and
  the middleware is not even installed when the list is empty.

---

## 8. Operating it

Datasets are files on disk under `QOPT_DATA_DIR`:

    qopt_data/
      datasets/<aa>/<dataset_id>.bin      uploaded blobs, sharded by id prefix
      jobs/<aa>/<job_id>.json             models built from a data_ref

* **Unfinished uploads** are reclaimed after `QOPT_UPLOAD_SESSION_TTL_H` (48 h),
  at startup and by the worker's daily tick. **Ready datasets are never purged
  automatically** — they are the customer's data; `DELETE /v1/datasets/{id}`
  removes the row and the blob together.
* **Disk is the real budget.** With `QOPT_MAX_UPLOAD_BYTES=0` a tenant can fill
  the volume. Set a cap, or watch the mount.
* **Back up `QOPT_DATA_DIR` with `qopt.db`.** A job whose materialized model has
  been deleted fails with a readable reason rather than a crash, but it does
  fail.

### Error codes added by this path

| Code | HTTP | Means |
|---|---|---|
| `DATASET_NOT_FOUND` | 404 | no such dataset *for this tenant* |
| `DATASET_NOT_READY` | 409 | upload not completed; `next_offset` says where to resume |
| `UPLOAD_OFFSET_MISMATCH` | 409 | a chunk was lost; `expected_offset` says where to resume |
| `UPLOAD_TOO_LARGE` | 413 | past `QOPT_MAX_UPLOAD_BYTES` (unset by default) |
| `DATASET_INVALID` | 422 | unreadable file, or a mapping that cannot be satisfied |
