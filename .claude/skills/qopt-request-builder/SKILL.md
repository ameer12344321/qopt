---
name: qopt-request-builder
description: "Turn a customer's dataset plus their question into a complete QOPT job request - the `problem_text` objective sentence and the `data` object for one of the five templates (tsp, knapsack, maxcut, portfolio, scheduling) - then prove offline that POST /v1/jobs would accept it. Use whenever a CSV/XLSX/JSON dataset is headed for this QOPT API, when a request came back 422 (VALIDATION_ERROR, DATASET_INVALID, OBJECTIVE_MISMATCH, PROBLEM_TOO_LARGE_FOR_TIER), or when the user says things like 'buat request qopt', 'tukar dataset ni ke format qopt', 'generate objective / problem_text', 'sediakan data untuk solve', 'convert my spreadsheet for the optimizer', 'my job was rejected', 'ayat objektif untuk knapsack'. NOT for writing new templates, changing the compiler, or general data cleaning."
---

# QOPT Request Builder

Every QOPT job needs two things and neither is optional (`docs/DATASET_FORMAT.md`):

| | |
|---|---|
| `data` | the complete dataset, already in one of the five template shapes |
| `problem_text` | one sentence saying **what to optimize and in which direction** |

This skill produces both from whatever the customer actually has - a spreadsheet
export, an edge list, a distance matrix - and then proves the pair would be
accepted, offline, before anyone pays for a solve.

Run everything from the repository root (`C:\Users\MIMOS PROJECT\QOPT`) with
plain `python` (3.10.8, no venv). `--help` lists every flag:

```bash
python ".claude/skills/qopt-request-builder/scripts/qopt_build_request.py" --help
```

## The two rules

**1. Cells move, values never change.** Every number in the emitted request is
the source cell's own literal, carried through verbatim - `0.0400` stays
`0.0400`. Nothing is summed, averaged, imputed, rounded, rescaled or
unit-converted. A cell that cannot be copied without deciding what it means
(`"25 kg"`, `"1,250"`) stops the build and is reported. This is not fussiness:
the whole service is built on computing from the customer's numbers, and a
silently cleaned value poisons every certified result downstream.

**2. The direction is never guessed.** `problem_text` must state exactly one
direction, and it must be the direction that problem type optimizes, or the
API returns `422 OBJECTIVE_MISMATCH` and queues nothing. So the sentence is
always checked with the server's own reader before anything is written.

## Division of labour

| Problem | Where it goes |
|---|---|
| Dataset needs the **shape** and the **objective sentence** for this REST API | **this skill** |
| The file itself is unreadable - non-UTF-8, `;` delimiter, BOM, stray header rows | fix the export first; this skill refuses to guess an encoding |
| Adding a **new template** to the server | `docs/ADDING_A_TEMPLATE.md` |
| Hand-writing a `generic` quadratic model | `docs/TEMPLATES.md`, the dashboard's Generic model builder |

The sibling skills `qopt-dataset-converter` / `qopt-dataset-formatter` target a
*different* QOPT intake (`qopt_open_session`, 2-D long CSV). Their container
hygiene advice is universal; their shape rules are not this API's. When the
target is `POST /v1/jobs`, use this skill.

## Workflow

### 0. Settle the shape from the problem, not from the columns

Ask what decision the customer wants made, and map it to exactly one of five
shapes. The shape decides the model - picking it from whichever columns happen
to be present produces a tidy dataset for the wrong question.

| Shape | The decision | Optimizes | Needs |
|---|---|---|---|
| `tsp` | what order to visit stops in | minimize | `cities` (>= 3), `distance_matrix` |
| `knapsack` | which items to take | maximize | `items` (>= 1), `capacity` |
| `maxcut` | how to split into two groups | maximize | `nodes` (>= 2), `edges` |
| `portfolio` | which k of n to hold | maximize | `assets` (>= 2), `covariance`, `budget_k` |
| `scheduling` | which slot each task goes in | minimize | `tasks` (>= 1), `n_slots` |

The counts above are structural minimums. There is no per-template maximum:
size is bounded by `QOPT_MAX_VARS` (10 000 compiled binary variables by
default) applied to what the dataset compiles to - n for maxcut/knapsack/
portfolio, n^2 for tsp, one per allowed (task, slot) pair for scheduling.

If the rows each need an *amount* rather than a yes/no, none of the five fit -
that is a `generic` model with bounded integer variables. Say so and point at
`docs/DATASET_FORMAT.md`; do not force it into a template.

### 1. Inspect

```bash
python ".claude/skills/qopt-request-builder/scripts/qopt_build_request.py" inspect van.csv
```

Reports columns, per-column kind, blanks, whether the file also reads as a
square matrix, and which shapes the columns could serve. Treat the MATCHES
lines as candidates, not as the answer - step 0 already settled the shape.

### 2. Write the objective sentence

```bash
... objective --type knapsack --lang ms --subject "nilai kargo"
... objective --type tsp --text "Cari laluan termurah untuk lori kami"
```

With `--text` it checks the customer's own sentence; without, it composes one
and checks that. Either way the check runs `app.ir.sense.read_sense` - the same
deterministic reader the API uses - and then compares against the template's
direction. Prefer the customer's own words with `--subject`; a sentence they
recognize is a sentence they can approve.

Two traps worth stating to the user when they hit them:

- **"maximum" and "minimum" score nothing.** In this domain they introduce a
  limit ("maximum load 20 kg"), not a goal. Write "maximise the value".
- **One direction only.** "Minimise cost and maximise coverage" is rejected as
  ambiguous. Pick the objective; the other side becomes a constraint in the data.

### 3. Build

```bash
# knapsack: one table + the scalar a table cannot carry
... build --type knapsack --in van.csv --set capacity=100 -o van_request.json

# tsp: a labelled square matrix (first row and column are the city names)
... build --type tsp --in jarak.csv -o route_request.json

# maxcut: an edge list; nodes are derived from it
... build --type maxcut --in edges.csv --map edge_weight=trafik -o cut_request.json

# portfolio: assets table + covariance matrix + k
... build --type portfolio --in assets.csv --in2 cov.csv --set budget_k=2

# scheduling: tasks table + conflicts table + slot count
... build --type scheduling --in tasks.csv --in2 conflicts.csv --set n_slots=4
```

Column names are auto-detected in English and Bahasa Melayu (`berat`, `nilai`,
`jarak`, `pulangan`, `dari`/`ke`...); `--map field=COLUMN` overrides any guess.
**Show the user the mapping before you accept it** - a confident wrong mapping
is the one failure that survives every check downstream, because a request with
cost in the `value` column is perfectly valid and answers the wrong question.

`build` writes the request and a `<out>.audit.json` recording, for every value,
which file/row/column it came from. Scalars given with `--set` are flagged as
exactly that: typed by the operator, present in no file.

### 4. Prove nothing changed

```bash
... verify van_request.json
```

Re-reads the request and the sources cold and resolves every audit entry
against the file - table cells by row and column, matrix cells by position,
derived node lists re-derived from the edge table. The audit never carries the
value it is proving, so an audit that agreed with a bad build cannot pass.
Quote the PASS lines to the user. If it fails, deliver nothing.

### 5. Prove the server would accept it

```bash
... check van_request.json
```

This imports the running code - `JobSubmit`, the template data model,
`read_sense`, `compile_ir` - and runs the real thing: submit-time contract,
dataset schema, direction agreement with the built model, compile preview,
binary-variable count against `QOPT_MAX_VARS`. It covers the same ground as
`POST /v1/formulate`, with no key, no network and no server. It does not solve.

A `FAIL` line names the HTTP error the customer would have seen
(`VALIDATION_ERROR`, `DATASET_INVALID`, `OBJECTIVE_MISMATCH`,
`PROBLEM_TOO_LARGE_FOR_TIER`, `FORMULATION_INVALID`, `COMPILE_ERROR`) with the
field path. Fix and re-run; never hand over a request that has not passed both
`verify` and `check`.

### 6. Hand over

```bash
curl -sS -X POST http://localhost:8000/v1/jobs \
  -H "Authorization: Bearer $QOPT_API_KEY" -H "Content-Type: application/json" \
  --data-binary @van_request.json
```

Or open `GET /dashboard`, paste the `data` object into the Data editor and the
sentence into Objective, and press **Dry run (formulate)** first.

## Reporting back

In the user's own language, state: the shape chosen and why; the column mapping
(source column to target field); every scalar you supplied and where its value
came from; the objective sentence and the direction the reader found in it;
every decision the build made on its own (derived node lists, defaulted
weights, omitted `risk_aversion`, reordered covariance); the `verify` and
`check` PASS lines verbatim; and the compiled variable count against
`QOPT_MAX_VARS`.

## Refuse, don't improvise

Stop and report - do not patch around it - when the problem fits none of the
five shapes; when a cell carries a unit, a thousands separator or a decimal
comma; when a required cell is blank; when a scalar the shape needs was never
supplied; when the objective and the shape disagree; or when the customer's
sentence states both directions. A request rejected honestly costs one message.
A request that passes with the wrong column in `value` costs a confident answer
to a question nobody asked, and no check further down the pipeline can tell the
difference.

`references/shapes_and_mapping.md` has the per-shape CSV recipes, the full
column-alias list, the direction vocabulary in both languages, the objective
phrasing bank, and the rejection table.
