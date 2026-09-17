---
name: qopt-intake
description: "Prepare anything for a QOPT job by hand, with no tooling: write the `problem_text` objective sentence using the exact direction words QOPT accepts, and reshape the user's dataset into one of the five `data` shapes (tsp, knapsack, maxcut, portfolio, scheduling) so the JSON can be uploaded straight to POST /v1/jobs or the dashboard without a 422. Use whenever a CSV, Excel sheet, table or pasted numbers are headed for QOPT; when the user says 'buat objective', 'generate problem_text', 'tukar dataset ni untuk qopt', 'sediakan data untuk upload', 'siapkan request qopt', 'kenapa job aku kena reject', 'ayat objektif', 'convert this spreadsheet for the optimizer'; or when a job came back VALIDATION_ERROR, DATASET_INVALID, OBJECTIVE_MISMATCH or PROBLEM_TOO_LARGE_FOR_TIER. Works in English and Bahasa Melayu."
---

# QOPT intake — write the objective, reshape the data

You are preparing a job for QOPT. Every job needs **two** things and the API
rejects the request with `422` before queuing anything if either is missing:

| | What it is |
|---|---|
| `problem_text` | one sentence saying **what to optimize and in which direction** |
| `data` | the **complete** dataset, already in one of the five shapes below |

Your deliverable is **one JSON file per problem**, written to disk, that the
user can upload without touching it.

Do the whole job by reading and writing — there is no script to run here. Every
rule, word list and limit you need is on this page; you do not need to open the
repository docs.

---

## The two rules

**1. Values never change.** Every number you write into `data` is the user's own
number, copied exactly. Never sum, average, round, rescale, convert units,
impute a blank, or fill a gap from an example. QOPT computes from these numbers
verbatim and certifies the answer — a silently "cleaned" value poisons the
result and nothing downstream can tell it apart from a real one. If a cell
cannot be copied without deciding what it means (`25 kg`, `1,250`, `NA`), stop
and ask the user. Reshaping is allowed; re-valuing is not.

**2. One direction, and it must be the shape's own direction.** QOPT reads the
direction out of your sentence with a fixed word list (no AI involved on their
side), then compares it against the model built from the data. Opposite
directions is `422 OBJECTIVE_MISMATCH` — nothing is queued and nothing is
billed. Getting this pair right is the single most important thing on this page.

---

## Step 1 — Settle the shape from the problem, not the columns

Ask what decision the user actually wants made. Map it to exactly one shape.
The shape decides the model, so choosing it from whichever columns happen to
exist gives a tidy dataset for the wrong question.

| Shape | The decision being made | Direction it optimizes | Size limits |
|---|---|---|---|
| `tsp` | what order to visit stops in | **minimize** | ≥ 3 cities; n² variables, so ≤ 100 stops |
| `knapsack` | which items to take, under one limit | **maximize** | ≥ 1 item |
| `maxcut` | how to split things into two groups | **maximize** | ≥ 2 nodes |
| `portfolio` | which k of n to hold | **maximize** | ≥ 2 assets, `1 ≤ k < n` |
| `scheduling` | which slot each task goes into | **minimize** | ≥ 1 task |

The right-hand column is **structural**, not a size cap. There is one size
limit, `QOPT_MAX_VARS` (10 000 compiled binary variables by default), and the
templates carry none of their own — a 250-node `maxcut` is an ordinary request.
The figures shown are what that one limit works out to per template.

**If each row needs an *amount* rather than a yes/no** (`site, lower_bound,
upper_bound`), none of the five fit. That is a `generic` model with bounded
integer variables — tell the user, and point them at the dashboard's
**Generic model builder → Variables from dataset → bounded integer**. Do not
force it into a template.

If it fits no shape at all, say so and stop. There is no partial credit here.

---

## Step 2 — Write the objective sentence

### The words QOPT actually reads

Only these score. The highest total wins; an exact tie is rejected as
ambiguous. Imperative verbs are strongest, then superlatives, then soft verbs.

| Direction | English | Bahasa Melayu |
|---|---|---|
| **minimize** | minimize, minimise, shortest, cheapest, fastest, quickest, lowest, smallest, least, reduce, decrease, "as short/cheap/low/small/fast as possible" | minimumkan, kurangkan, mengurangkan, jimatkan, terpendek, termurah, terendah, tersingkat, paling murah, paling rendah, paling pendek |
| **maximize** | maximize, maximise, highest, largest, biggest, greatest, increase, boost, "as high/large/big/many/much as possible" | maksimumkan, tingkatkan, meningkatkan, banyakkan, tertinggi, terbanyak, terbesar, paling tinggi, paling banyak |

### Two traps that cause most rejections

- **"maximum" and "minimum" score nothing at all.** Neither do bare "max" and
  "min". In this domain they introduce a *limit* ("maximum load 20 kg"), not a
  goal, so they are ignored on purpose. Write *"maximise the value"*, never
  *"get the maximum value"*.
- **State one direction only.** *"Minimise cost and maximise coverage"* is
  rejected as ambiguous rather than resolved by guessing. Pick the objective;
  the other side belongs in the data as a constraint.

### Ready sentences, per shape

Use the user's own noun for the quantity wherever you can — a sentence they
recognize is a sentence they can approve — but keep the direction word.

| Shape | English | Bahasa Melayu |
|---|---|---|
| `tsp` | Minimise the total **distance** of a round trip that visits every stop exactly once. | Minimumkan jumlah **jarak** bagi perjalanan pusingan yang melawat setiap lokasi sekali sahaja. |
| `knapsack` | Maximise the total **value** loaded without exceeding the capacity limit. | Maksimumkan jumlah **nilai** yang dimuatkan tanpa melebihi had kapasiti. |
| `maxcut` | Maximise the total **weight** of the links cut between the two groups. | Maksimumkan jumlah **berat** bagi hubungan yang terputus antara dua kumpulan. |
| `portfolio` | Maximise the risk-adjusted **return** of the selected holdings. | Maksimumkan **pulangan** terlaras risiko bagi pegangan yang dipilih. |
| `scheduling` | Minimise the number of clashing **assignments** across the available slots. | Minimumkan bilangan **tugasan** yang bertindih merentas slot yang ada. |

### Check your own sentence before moving on

1. Does it contain **at least one** word from the table above? If not → `422`.
2. Does it contain words from **both** rows? If yes → ambiguous → `422`.
3. Is the direction the **same** as the shape's direction in Step 1? If not →
   `OBJECTIVE_MISMATCH`. Either fix the sentence, or you picked the wrong shape.
4. Did you accidentally rely on "maximum"/"minimum"? Those score zero — rewrite.

Keep it to one or two sentences, under 20 000 characters. Units and context go
here, never inside the numbers.

---

## Step 3 — Reshape the dataset

Read whatever the user has (CSV, Excel export, pasted table, JSON) and rebuild
it in the shape's exact structure. Copy names as-is. Copy numbers as-is —
**as JSON numbers, never strings**: `25`, not `"25"` and not `"25 kg"`.

### `tsp` — keys `cities`, `distance_matrix`

Matrix must be square, the same length and the same order as `cities`, with
finite entries `≥ 0`. The diagonal is normally `0`.

```json
{
  "cities": ["Kuala Lumpur", "Ipoh", "George Town", "Kuantan"],
  "distance_matrix": [
    [0, 200, 355, 260],
    [200, 0, 160, 380],
    [355, 160, 0, 520],
    [260, 380, 520, 0]
  ]
}
```

*From a spreadsheet:* a labelled square block — first row and first column
carry the same names in the same order. Take `cities` from those labels and
the numbers from the inner block. If only one of the two label sets exists,
confirm the order with the user rather than assuming it.

### `knapsack` — keys `items`, `capacity`

Each item needs `name`, `weight > 0`, `value ≥ 0`. `capacity > 0`.

```json
{
  "items": [
    {"name": "Electronic components", "weight": 25, "value": 650},
    {"name": "Frozen durian", "weight": 35, "value": 550}
  ],
  "capacity": 100
}
```

*From a spreadsheet:* one row per item. Map the columns and **show the user the
mapping before you commit to it** — a table with `cost` mapped into `value` is
perfectly valid JSON and answers the wrong question, and no check anywhere
catches it. Common headers: `nama/name/item`, `berat/weight/kg`,
`nilai/value/harga/untung`.

### `maxcut` — keys `nodes`, `edges`

At least 2 nodes, unique names; every edge's `u` and `v` must appear in `nodes`;
`weight` is optional and defaults to `1.0`.

```json
{
  "nodes": ["Gelang Patah", "Skudai", "Senai", "Kulai"],
  "edges": [
    {"u": "Gelang Patah", "v": "Skudai", "weight": 12},
    {"u": "Skudai", "v": "Senai", "weight": 9},
    {"u": "Senai", "v": "Kulai", "weight": 11}
  ]
}
```

*From a spreadsheet:* an edge list (`dari,ke,berat` / `from,to,weight`). If the
user has no separate node list, build `nodes` as the unique names appearing in
the edges — and tell them, because any node that appears in no edge will be
missing from the model.

### `portfolio` — keys `assets`, `covariance`, `budget_k` (+ optional `risk_aversion`)

At least 2 assets; covariance square and in the **same order** as `assets`;
`1 ≤ budget_k < number of assets`; `risk_aversion ≥ 0`, default `0.5`.

```json
{
  "assets": [
    {"name": "Malayan Banking Fund", "expected_return": 0.08},
    {"name": "Klang Valley REIT", "expected_return": 0.06},
    {"name": "Penang Tech Growth Fund", "expected_return": 0.14}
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

*From a spreadsheet:* usually two blocks — a `name, expected_return` table and
a labelled covariance matrix. If the matrix labels match the asset names but in
a different order, reorder the matrix rows **and** columns together to match the
asset order, and say that you did. Labels that do not match at all: stop and ask.

### `scheduling` — keys `tasks`, `n_slots` (+ optional `conflicts`)

Task names unique; every `allowed_slots` entry in `[0, n_slots)` — **slots are
zero-based**; each conflict a `[task_a, task_b]` pair naming known tasks;
One variable per **allowed** (task, slot) pair — not per tasks × `n_slots`
cell — so restricting `allowed_slots` shrinks the model.

```json
{
  "tasks": [
    {"name": "Container inspection", "allowed_slots": [0, 1, 2, 3]},
    {"name": "Customs documentation", "allowed_slots": [0, 1]},
    {"name": "Crane maintenance", "allowed_slots": [1, 2, 3]}
  ],
  "n_slots": 4,
  "conflicts": [["Container inspection", "Crane maintenance"]]
}
```

*From a spreadsheet:* a task table plus a conflicts table. A slot cell written
`"0 1 2 3"` or `"0;1;2"` becomes the array `[0, 1, 2, 3]`. If the user's slots
start at 1, subtract one and **tell them you did** — that is a re-indexing, not
a value change, but they must know.

### The scalars a table cannot carry — ask for them

No CSV holds these. If the user has not said, ask before building; do not
invent a value and do not borrow one from an example.

| Shape | Must ask for |
|---|---|
| `knapsack` | `capacity` |
| `portfolio` | `budget_k` (how many to hold), optionally `risk_aversion` |
| `scheduling` | `n_slots` (how many slots exist) |

### Value hygiene — copy or refuse

| In the source | What to do |
|---|---|
| `25`, `-3.5`, `0.0400`, `1e-3` | copy as a JSON number |
| `"25"` (quoted number) | write it unquoted |
| `25 kg`, `RM 1,200`, `18h`, `12%` | **stop and ask** — strip the unit only with the user's explicit yes; the unit belongs in `problem_text` |
| `1,250` or `0,04` | **stop and ask** — a comma is either a thousands separator or a decimal point, and which one changes the value |
| empty, `NA`, `n/a`, `-` | **stop and ask** — QOPT fills no gaps; the user supplies the value or drops the row |
| duplicate names | **stop** — names must be unique within their list |
| a totals row, a summary row, an average row | drop it and say so — it is not an entity to decide about |

---

## Step 4 — Assemble the file

One problem, one file. Give it a name that says what it is:
`knapsack_2026_03_van_load.json`.

```json
{
  "problem_type": "knapsack",
  "problem_text": "Maximise the total value loaded into the van without exceeding its 100 kg capacity.",
  "data": {
    "items": [
      {"name": "Electronic components", "weight": 25, "value": 650},
      {"name": "Frozen durian", "weight": 35, "value": 550}
    ],
    "capacity": 100
  },
  "options": {"seed": 42, "time_limit_s": 10}
}
```

- `problem_type` — name the shape explicitly. `"auto"` also works when the
  dataset's top-level keys already identify it, but naming it gives a clearer
  error when something is off.
- `options` is optional. `seed` makes the run reproducible; `time_limit_s` is
  clamped to the deployment cap (`QOPT_MAX_TIME_LIMIT_S`, 300 s by default), not rejected.
- Save as **UTF-8**, serialized `data` under **8 MB** (`QOPT_MAX_DATA_BYTES`
  — a cap on the request body, not on how big the problem may be).

Write the file to disk with the Write tool — the user should be able to upload
it without editing anything.

---

## Step 5 — Check it yourself before handing it over

Walk this list explicitly; it is the same ground the API covers.

- [ ] `problem_text` is present and states **exactly one** direction from the
      Step 2 word list.
- [ ] That direction **equals** the shape's direction (tsp/scheduling minimize,
      knapsack/maxcut/portfolio maximize).
- [ ] `data` carries exactly the required top-level keys for that shape:
      `tsp {cities, distance_matrix}` · `knapsack {items, capacity}` ·
      `maxcut {nodes, edges}` · `portfolio {assets, covariance, budget_k}` ·
      `scheduling {tasks, n_slots}`.
- [ ] Every count is inside the shape's limits (Step 1 table).
- [ ] Every number is a JSON number, not a string, with no unit and no
      thousands separator.
- [ ] Names are unique; matrices are square and in the same order as their
      label list; every edge/conflict names a known node/task; every slot is
      inside `[0, n_slots)`.
- [ ] The scalars are present.
- [ ] Every row the user wants considered is there. Nothing was invented,
      averaged or filled in.
- [ ] The problem fits the deployment's cap on compiled binary variables
      (`QOPT_MAX_VARS`, **10 000** by default — the same number for every
      customer; there are no plans):

| Shape | Roughly how many binary variables |
|---|---|
| `tsp` | n² (12 cities → 144; 100 stops → 10 000, the whole default budget) |
| `knapsack` | n items + a few extra bits for the capacity constraint |
| `maxcut` | n nodes |
| `portfolio` | n assets |
| `scheduling` | one per (task, **allowed** slot) pair — narrowing `allowed_slots` shrinks the model |

If it is over the cap, say so before they submit, and offer the honest options:
fewer entities, narrower `allowed_slots`, or asking the operator to raise
`QOPT_MAX_VARS` if the machine has the memory. There is no plan to upgrade to.

---

## Step 6 — Hand it over

```bash
curl -sS -X POST http://localhost:8000/v1/jobs \
  -H "Authorization: Bearer $QOPT_API_KEY" -H "Content-Type: application/json" \
  --data-binary @knapsack_2026_03_van_load.json
```

Or open `GET /dashboard`, paste the `data` object into the **Data editor** and
the sentence into **Objective**, and press **Dry run (formulate)** first — that
runs the same formulation, validation and compile preview with no solver and no
charge, and fails for exactly the reasons a real job would.

---

## What gets rejected, and why

| Error | HTTP | Cause |
|---|---|---|
| `VALIDATION_ERROR` | 422 | `data` or `problem_text` missing; `data` not an object; wrong or missing top-level keys; no direction in the text; both directions stated |
| `DATASET_INVALID` | 422 | shape recognised but the schema fails — negative weight, non-square matrix, unknown node in an edge, slot out of range. The `errors` list names the exact field path. |
| `OBJECTIVE_MISMATCH` | 422 | the sentence's direction is the opposite of the model's. Nothing queued, nothing billed. |
| `FORMULATION_INVALID` | 422 | the model exceeds a structural cap (256 variables) |
| `PROBLEM_TOO_LARGE_FOR_TIER` | 422 | compiles to more binary variables than the plan allows |

`OBJECTIVE_MISMATCH` is deliberately not a warning. Solving the opposite of the
question and labelling the answer "optimal" is the one failure this service
exists to rule out.

---

## Report back like this

In the user's own language, tell them: the shape you chose and why; which
source column became which field; every scalar you used and where its value
came from; the objective sentence and the direction word it turns on; every
decision you made on your own (nodes derived from the edge list, a dropped
totals row, re-indexed slots, a reordered covariance matrix); anything you
refused to touch and why; and the estimated variable count against the
deployment cap.

## Refuse, don't improvise

Stop and ask — never patch around it — when the problem fits none of the five
shapes; when a cell carries a unit, a thousands separator or an ambiguous
comma; when a required cell is blank; when a scalar was never supplied; when
names collide; when the matrix order is unclear; or when the objective and the
shape disagree.

A request rejected honestly costs one message. A request that sails through
with cost sitting in the `value` column costs a confident, certified answer to
a question nobody asked — and there is no check further down the pipeline that
can tell the difference.
