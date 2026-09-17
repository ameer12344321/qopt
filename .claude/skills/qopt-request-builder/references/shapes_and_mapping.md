# Shapes, mapping and phrasing

Reference for `qopt_build_request.py`. The authority for all of it is the
running code - `app/ir/model.py` (schemas), `app/templates/registry.py`
(signatures and senses), `app/ir/sense.py` (direction), `app/api/schemas.py`
(submit contract). When this file and the code disagree, the code is right and
this file is stale.

---

## 1. The five shapes

### `tsp` - shortest round trip · **minimize**

Keys `cities`, `distance_matrix`. At least 3 cities (n^2 variables, so 100 at
the default QOPT_MAX_VARS). Matrix square, same order as
`cities`, entries finite and `>= 0`.

**Source layout** - one labelled square matrix, the first column and the header
row carrying the same names in the same order:

```csv
,Kuala Lumpur,Ipoh,George Town,Kuantan
Kuala Lumpur,0,200,355,260
Ipoh,200,0,160,380
George Town,355,160,0,520
Kuantan,260,380,520,0
```

```bash
build --type tsp --in jarak.csv
```

An unlabelled square block works too, with the names in a second file:
`--in2 bandar.csv` (one name per row, matrix order).

### `knapsack` - best load under a limit · **maximize**

Keys `items` (`name`, `weight > 0`, `value >= 0`), `capacity > 0`. At least 1
item; one variable per item plus capacity slack bits, bounded by QOPT_MAX_VARS.

```csv
nama,berat,nilai
Komponen elektronik,25,650
Durian beku,35,550
```

```bash
build --type knapsack --in van.csv --set capacity=100
```

`capacity` is a scalar - no CSV can carry it, so `--set` is mandatory.

### `maxcut` - two-way split · **maximize**

Keys `nodes`, `edges` (`u`, `v`, optional `weight`, default `1.0`). At least 2
nodes, one variable each, bounded by QOPT_MAX_VARS (10 000 by default);
every `u`/`v` must name a node.

```csv
dari,ke,berat
Gelang Patah,Skudai,12
Skudai,Senai,9
```

```bash
build --type maxcut --in edges.csv
```

Without `--in2`, `nodes` is derived from the edge table in order of first
appearance - state that to the user, because an isolated node that appears in
no edge will be missing. Supply the full list with `--in2 nodes.csv` when one
exists.

### `portfolio` - pick k of n · **maximize**

Keys `assets` (`name`, `expected_return`), `covariance`, `budget_k`, optional
`risk_aversion` (default `0.5`). At least 2 assets, one variable each, bounded
by QOPT_MAX_VARS; covariance square; `1 <= k < n`.

```csv
nama,pulangan            |   ,Maybank Fund,Klang REIT,Penang Tech
Maybank Fund,0.08        |   Maybank Fund,0.0400,0.0122,0.0262
Klang REIT,0.06          |   Klang REIT,0.0122,0.0196,0.0162
```

```bash
build --type portfolio --in assets.csv --in2 cov.csv --set budget_k=2 --set risk_aversion=0.5
```

If the covariance labels match the asset names but sit in a different order,
the rows and columns are reordered to the asset order and the reorder is
reported. Labels that do not match at all are a refusal, not a guess.

### `scheduling` - tasks into slots · **minimize**

Keys `tasks` (`name`, `allowed_slots`), `n_slots > 0`, optional `conflicts`.
At least 1 task; names unique; every slot in `[0, n_slots)`. One variable per
**allowed** (task, slot) pair, bounded by QOPT_MAX_VARS.

```csv
nama,slot                        |   task_a,task_b
"Pemeriksaan kontena","0 1 2 3"  |   Pemeriksaan kontena,Penyelenggaraan kren
"Dokumentasi kastam","0 1"       |
```

```bash
build --type scheduling --in tasks.csv --in2 conflicts.csv --set n_slots=4
```

Slots may be separated by spaces, semicolons, pipes or slashes. Commas work
only inside a quoted CSV field. With no slot column every task is given every
slot, and that is reported.

---

## 2. Column aliases

`--map field=COLUMN` always wins. Auto-detection matches a normalized header
(lowercased, non-alphanumerics to `_`) exactly, as a prefix or as a suffix;
only aliases of four characters or more also match as a substring, so `u` never
silently claims `nama`.

| Field | Recognised headers |
|---|---|
| `name` | name, nama, item, label, id, task, tugas, asset, aset, node, nod, city, bandar, description, keterangan, produk, product |
| `weight` | weight, berat, kg, mass, jisim, cost, kos, size, saiz, volume, isipadu, load, muatan |
| `value` | value, nilai, profit, untung, revenue, hasil, price, harga, benefit, manfaat, score, skor |
| `u` | u, from, source, dari, asal, node_a, a, left, task_a |
| `v` | v, to, target, ke, destination, tujuan, node_b, b, right, task_b |
| `edge_weight` | weight, berat, capacity, kapasiti, flow, aliran, cost, kos, strength, kekuatan, traffic, trafik, volume |
| `expected_return` | expected_return, return, pulangan, jangkaan_pulangan, er, mean_return, yield, hasil, returns |
| `allowed_slots` | allowed_slots, slots, slot, masa, available_slots, slot_dibenarkan, windows, periods |

`weight` and `value` overlap deliberately - `cost` and `hasil` can be either,
depending on the question. Confirm the mapping with the user rather than
trusting the guess.

---

## 3. Values: what is copied, what is refused

| Cell | Result |
|---|---|
| `25`, `-3.5`, `0.0400`, `1e-3` | copied verbatim into the JSON |
| `+25`, `007`, `.5`, `25.` | respelled to JSON's spelling, same value, reported |
| `25 kg`, `RM 1200`, `18h`, `12%` | **refused** - units belong in `problem_text` |
| `1,250` | **refused** - thousands separator or decimal point changes the value |
| `0,04` | **refused** - same ambiguity |
| empty, `NA`, `-`, `n/a` | **refused** - QOPT fills no gaps |
| non-UTF-8 file | **refused** - re-export as UTF-8; a wrong guess renames every entity |

---

## 4. The direction vocabulary

Read deterministically by `app/ir/sense.py` - no LLM, identical online and
offline. Imperative verbs score 3, superlatives 2, softer verbs 1; the higher
total wins; an exact tie is ambiguous and rejected.

| | English | Bahasa Melayu |
|---|---|---|
| minimize | minimize/minimise (3), shortest, cheapest, fastest, quickest, lowest, smallest, least (2), reduce, decrease, cut down/back (1) | minimumkan, kurangkan, mengurangkan, jimatkan (3), terpendek, termurah, terendah, tersingkat, paling murah/rendah/pendek (2) |
| maximize | maximize/maximise (3), highest, largest, biggest, greatest (2), increase, boost (1) | maksimumkan, tingkatkan, meningkatkan, banyakkan (3), tertinggi, terbanyak, terbesar, paling tinggi/banyak (2) |

Scoring nothing, on purpose: **maximum, minimum, max, min** - in this domain
they introduce a limit, not a goal.

Also recognised: "as short/cheap/low/small/fast as possible", "as
high/large/big/many/much as possible".

## 5. Objective phrasing bank

Each carries exactly one direction, and it is the direction that template
optimizes. `--subject` replaces the quantity with the customer's own word.

| Shape | English | Bahasa Melayu |
|---|---|---|
| `tsp` | Minimise the total **distance** of a round trip that visits every stop exactly once. | Minimumkan jumlah **jarak** bagi perjalanan pusingan yang melawat setiap lokasi sekali sahaja. |
| `knapsack` | Maximise the total **value** loaded without exceeding the capacity limit. | Maksimumkan jumlah **nilai** yang dimuatkan tanpa melebihi had kapasiti. |
| `maxcut` | Maximise the total **weight** of the links cut between the two groups. | Maksimumkan jumlah **berat** bagi hubungan yang terputus antara dua kumpulan. |
| `portfolio` | Maximise the risk-adjusted **return** of the selected holdings. | Maksimumkan **pulangan** terlaras risiko bagi pegangan yang dipilih. |
| `scheduling` | Minimise the number of clashing **assignments** across the available slots. | Minimumkan bilangan **tugasan** yang bertindih merentas slot yang ada. |

---

## 6. What gets rejected, and by which check

| Error | HTTP | Cause | Caught by |
|---|---|---|---|
| `VALIDATION_ERROR` | 422 | `data` or `problem_text` missing; `data` not an object; wrong top-level keys; no direction; both directions | `check` (JobSubmit) |
| `DATASET_INVALID` | 422 | recognised shape, failing schema - negative weight, non-square matrix, unknown node in an edge | `check` (template data model) |
| `OBJECTIVE_MISMATCH` | 422 | the sentence's direction is the opposite of the model's | `objective`, `build`, `check` |
| `FORMULATION_INVALID` | 422 | the built model breaks a structural cap (e.g. 400 variables against the 256 IR cap) | `check` (formulate) |
| `PROBLEM_TOO_LARGE_FOR_TIER` | 422 | compiles to more binary variables than `QOPT_MAX_VARS` (not a plan - the name is historical) | `check --max-vars` |
| `COMPILE_ERROR` | 422 | e.g. `UNREACHABLE_EQUALITY` on a generic model | `check` (compile) |

Cap on compiled binary variables: `QOPT_MAX_VARS`, **10 000** by default. It is
deployment-wide — there are no plans, so it is the same number for every
customer, and only the operator can change it.

## 7. Limits at a glance

| Shape | Count limits | Compiled binaries (roughly) |
|---|---|---|
| `tsp` | >= 3 cities | n² |
| `knapsack` | >= 1 item | n + slack bits for the capacity constraint |
| `maxcut` | >= 2 nodes | n |
| `portfolio` | >= 2 assets, `1 <= k < n` | n |
| `scheduling` | >= 1 task | one per (task, **allowed** slot) pair - restricting `allowed_slots` shrinks the model |

The middle column is structural. The only size limit is `QOPT_MAX_VARS`
(10 000 by default) applied to the right-hand column; no template has a cap of
its own, and the 256-variable IR cap applies to hand-built `generic` models
only, never to a template.

`problem_text` <= 20 000 characters; serialized `data` <= 8 MB
(`QOPT_MAX_DATA_BYTES`) - a cap on the request body, not on the problem size.
