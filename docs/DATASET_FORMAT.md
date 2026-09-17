# Dataset format — what you send QOPT

Every job needs **two** things, and neither is optional:

| Input | What it is | Why it is required |
|---|---|---|
| `data` | The **complete dataset** you want optimized, already in the format below | The model is built from these numbers verbatim. Nothing is invented, extrapolated or substituted, so a missing row is a missing row — not a guess. |
| `problem_text` | One or two sentences saying **what to optimize and in which direction** | The direction is checked against the model that gets built. A dataset alone does not say whether you want the cheapest route or the most valuable load. |

A request missing either one is rejected with `422` before anything is queued.

> **Earlier behaviour, now removed.** QOPT used to accept prose on its own and
> fill the gaps from bundled demo data or regex-extracted numbers. It no longer
> does. An answer computed from demo numbers is not an answer about your
> business, and this service will not produce one.

---

## The file to upload

**Upload one JSON file per problem, matching the template schema below.**

That is the recommendation, and the reason is narrow: JSON is the only common
format that carries a whole dataset — the tables *and* the scalars that go with
them (`capacity`, `budget_k`, `n_slots`, `risk_aversion`) — in one file, with
no ambiguity about which column meant what. It is also exactly what the API
accepts, so there is no conversion step between the file you approve and the
model that gets solved, and a validation error can point at the precise field
(`data.items[3].weight`) rather than "row 4 looks wrong".

```
knapsack_2026_03_van_load.json      <- one problem, one file
```

**CSV is supported as the human intake, not as the whole dataset.** Most real
data leaves an ERP or a spreadsheet as a table, and the dashboard
(`GET /dashboard`) will parse a `.csv` in the browser and map its columns into
the shape below. What a CSV cannot carry is the scalars and the second table,
so you supply those in the form beside the upload. Use CSV when a person is
preparing the job by hand; use JSON when a system is submitting it.

If you have `.xlsx`, export the sheet to CSV (UTF-8, one header row, no merged
cells, no totals row) before uploading it.

---

## The objective sentence

`problem_text` must contain a word that states a direction. These are read
deterministically — no LLM is involved in this check, so it behaves identically
whether or not an API key is configured.

| Direction | English | Bahasa Melayu |
|---|---|---|
| minimize | minimize / minimise, shortest, cheapest, fastest, lowest, smallest, least, reduce, decrease | minimumkan, kurangkan, mengurangkan, jimatkan, terpendek, termurah, terendah, paling murah |
| maximize | maximize / maximise, highest, largest, biggest, greatest, increase, boost | maksimumkan, tingkatkan, meningkatkan, tertinggi, terbanyak, terbesar, paling tinggi |

Two things to know:

- **"maximum" and "minimum" do not count.** In this domain they almost always
  introduce a *limit* ("maximum load 20 kg"), not a goal, so they are ignored
  on purpose. Write "maximise the value" rather than "get the maximum value".
- **State one direction.** "Minimise cost and maximise coverage" is rejected as
  ambiguous rather than resolved by guessing. Pick the objective; express the
  other side as a constraint in the dataset.

The direction must also match the problem type you submit it under, or you get
`422 OBJECTIVE_MISMATCH` and nothing is queued:

| Problem type | Optimizes |
|---|---|
| `tsp` | minimize |
| `knapsack` | maximize |
| `maxcut` | maximize |
| `portfolio` | maximize |
| `scheduling` | minimize |
| `generic` | whatever your payload's `sense` says |

---

## The five dataset shapes

Each shape is identified by its top-level keys, and the five are pairwise
distinct — so a correctly formatted dataset names its own problem type, and
`problem_type: "auto"` can route it with no LLM and no guessing.

### `tsp` — shortest round trip · minimize

Required keys: `cities`, `distance_matrix`. At least 3 cities. The matrix must
be square, match `len(cities)`, and hold finite values `>= 0`. A tour costs n²
binary variables, so the ceiling is √`QOPT_MAX_VARS` — 100 stops by default.

```json
{
  "cities": ["Kuala Lumpur", "Ipoh", "George Town", "Kuantan", "Melaka", "Johor Bahru"],
  "distance_matrix": [
    [0, 200, 355, 260, 145, 350],
    [200, 0, 160, 380, 340, 545],
    [355, 160, 0, 520, 495, 700],
    [260, 380, 520, 0, 300, 330],
    [145, 340, 495, 300, 0, 215],
    [350, 545, 700, 330, 215, 0]
  ]
}
```

`problem_text`: *"Minimise the total distance of a round trip visiting every branch once."*

**As CSV** — a labelled square matrix, first column and header row being the
city names, in the same order:

```csv
,Kuala Lumpur,Ipoh,George Town,Kuantan,Melaka,Johor Bahru
Kuala Lumpur,0,200,355,260,145,350
Ipoh,200,0,160,380,340,545
...
```

### `knapsack` — best load under a limit · maximize

Required keys: `items`, `capacity`. At least 1 item; `weight > 0`,
`value >= 0`, `capacity > 0`. One binary variable per item plus the capacity
constraint's slack bits, bounded by `QOPT_MAX_VARS`.

```json
{
  "items": [
    {"name": "Electronic components", "weight": 25, "value": 650},
    {"name": "Frozen durian",         "weight": 35, "value": 550},
    {"name": "Edible bird nest",      "weight": 10, "value": 480}
  ],
  "capacity": 100
}
```

`problem_text`: *"Maximise the total value loaded without exceeding the van capacity."*

**As CSV** — `items` is the table; `capacity` is entered separately:

```csv
name,weight,value
Electronic components,25,650
Frozen durian,35,550
Edible bird nest,10,480
```

### `maxcut` — two-way split · maximize

Required keys: `nodes`, `edges`. At least 2 nodes, names unique; every edge
`u`/`v` must name a listed node; `weight` defaults to `1.0`. One binary variable
per node, so the ceiling is `QOPT_MAX_VARS` — 10 000 nodes by default.

```json
{
  "nodes": ["Gelang Patah", "Skudai", "Senai", "Kulai"],
  "edges": [
    {"u": "Gelang Patah", "v": "Skudai", "weight": 12},
    {"u": "Skudai",       "v": "Senai",  "weight": 9},
    {"u": "Senai",        "v": "Kulai",  "weight": 11}
  ]
}
```

`problem_text`: *"Maximise the total weight of the links cut between the two groups."*

**As CSV** — the edge list; node names are taken from the columns:

```csv
u,v,weight
Gelang Patah,Skudai,12
Skudai,Senai,9
Senai,Kulai,11
```

### `portfolio` — pick k of n · maximize

Required keys: `assets`, `covariance`, `budget_k` (optional `risk_aversion`,
default `0.5`). At least 2 assets; `covariance` square and matching
`len(assets)`; `1 <= budget_k < n_assets`; `risk_aversion >= 0`. One binary
variable per asset, bounded by `QOPT_MAX_VARS`.

```json
{
  "assets": [
    {"name": "Malayan Banking Fund",   "expected_return": 0.08},
    {"name": "Klang Valley REIT",      "expected_return": 0.06},
    {"name": "Penang Tech Growth Fund","expected_return": 0.14}
  ],
  "covariance": [
    [0.0400, 0.0122, 0.0262],
    [0.0122, 0.0196, 0.0162],
    [0.0262, 0.0162, 0.0625]
  ],
  "budget_k": 2,
  "risk_aversion": 0.5
}
```

`problem_text`: *"Maximise the risk-adjusted return of the funds we hold."*

**As CSV** — two files: one `name,expected_return` table and one labelled
covariance matrix; `budget_k` and `risk_aversion` are entered separately.

### `scheduling` — tasks into slots · minimize

Required keys: `tasks`, `n_slots` (optional `conflicts`). At least 1 task; task
names unique; every `allowed_slots` entry in `[0, n_slots)`; each conflict a
`[task_a, task_b]` pair naming known tasks. One binary variable per **allowed**
(task, slot) pair — not per `tasks x n_slots` cell — bounded by `QOPT_MAX_VARS`,
so a task allowed 2 of 500 slots costs 2.

```json
{
  "tasks": [
    {"name": "Container inspection",   "allowed_slots": [0, 1, 2, 3]},
    {"name": "Customs documentation",  "allowed_slots": [0, 1]},
    {"name": "Crane maintenance",      "allowed_slots": [1, 2, 3]}
  ],
  "n_slots": 4,
  "conflicts": [
    ["Container inspection", "Crane maintenance"]
  ]
}
```

`problem_text`: *"Minimise the number of clashing assignments across the four slots."*

**As CSV** — one `name,allowed_slots` table (slots separated by spaces or
semicolons) plus a `task_a,task_b` conflicts table; `n_slots` entered
separately.

### `generic` — your own model

When no template fits, send `problem_type: "generic"` and put a full quadratic
model in `data`: `sense`, `variables`, `objective`, `constraints`,
`decode_spec`. This is the only route where a requirement stated in prose can
be turned into an actual constraint — because you encode it yourself. See
[TEMPLATES.md](TEMPLATES.md) and [API.md](API.md) for the schema.

**One row per entity, with a quantity to decide.** A dataset shaped

```
site,lower_bound,upper_bound
Site 01,14,19
Site 02,24,28
```

is not a routing or a selection problem — each row needs an *amount*, not a
yes/no. Declare one **bounded integer** per row in `integer_variables`:

```json
"integer_variables": [
  {"name": "Site_01", "meaning": "units allocated to Site 01",
   "lower": 14, "upper": 19, "bits": 3}
]
```

`bits` sets how finely the range is divided: the reachable amounts are
`lower + (upper − lower)/(2^bits − 1) · t` for `t = 0 … 2^bits − 1`, so 3 bits
give 8 amounts across the range. The bounds are enforced by that encoding and
never by a penalty, and the result reports the decided amounts (and the
left-hand side of every constraint) in your own units. Each bit costs one
compiled binary variable against `QOPT_MAX_VARS`.

The dashboard builds this for you: **Generic model builder → "Variables from
dataset…" → kind "bounded integer"**, picking the two bound columns.

An equality over such amounts can be unattainable even inside the achievable
range — with steps of 5, 4 and 2 on a base of 50 the reachable totals are
50, 52, 54, 55, 56, 57, 59, 61, so a required total of 53 is impossible. That
is caught before the solve, as `COMPILE_ERROR` with
`details.reason: "UNREACHABLE_EQUALITY"`, naming the nearest totals you *can*
hit.

---

## A complete request

```json
{
  "problem_type": "knapsack",
  "problem_text": "Maximise the total value loaded into the van without exceeding its 100 kg capacity.",
  "data": {
    "items": [
      {"name": "Electronic components", "weight": 25, "value": 650},
      {"name": "Frozen durian",         "weight": 35, "value": 550},
      {"name": "Edible bird nest",      "weight": 10, "value": 480}
    ],
    "capacity": 100
  },
  "options": {"seed": 42, "time_limit_s": 10}
}
```

Check the model before paying for a solve — `POST /v1/formulate` runs the same
formulation, validation and compile preview with no solver, and fails for the
same reasons a job would.

---

## What gets rejected, and why

| Error | HTTP | Cause |
|---|---|---|
| `VALIDATION_ERROR` | 422 | `data` or `problem_text` missing; `data` not an object; wrong or missing top-level keys; no direction in the text; both directions stated |
| `DATASET_INVALID` | 422 | The dataset was recognised by shape but fails that template's schema (negative weight, non-square matrix, unknown node in an edge). The `errors` list gives the exact field paths. |
| `OBJECTIVE_MISMATCH` | 422 | The direction in `problem_text` is the opposite of the model's. Nothing is queued and nothing is billed. |
| `PROBLEM_TOO_LARGE_FOR_TIER` | 422 | The dataset needs more binary variables than `QOPT_MAX_VARS` (10 000 by default). Not a plan — the wire code's name is historical. The message names the count and the limit. |

There is exactly one limit on how large a dataset may be, `QOPT_MAX_VARS`, and
one on how large the request body may be, `QOPT_MAX_DATA_BYTES` (8 MB). The
templates carry no size ceilings of their own; the per-template rules listed
above are structural, and a dataset that satisfies them is accepted at any size
the deployment can compile. A dataset that exceeds the limit is refused, never
sampled down to fit.

`OBJECTIVE_MISMATCH` is deliberately not a warning. Solving the opposite of the
question and labelling the result "optimal" is the one failure this service is
built to rule out.

---

## Before you upload — checklist

- [ ] One problem per file.
- [ ] Every row you want considered is present. QOPT will not fill gaps.
- [ ] Numbers are numbers, not strings (`25`, not `"25 kg"`). Units go in your
      head or the sentence, never in the value.
- [ ] Names are unique within their list.
- [ ] Matrices are square and in the same order as their label list.
- [ ] The scalars are there: `capacity` / `budget_k` / `n_slots`.
- [ ] `problem_text` states one direction, and it is the direction that problem
      type optimizes.
- [ ] UTF-8. If it came from Excel, it was exported, not renamed.
