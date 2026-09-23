# QOPT templates — the five supported verticals

A **template** packages one business problem: a validated data schema, a deterministic model builder,
a domain decoder, KPI math, a classical baseline, a repair strategy, and a plain-language renderer.
Templates are the supported product. `generic` (send your own binary quadratic model) is best-effort
and has none of the domain machinery below.

Using a template is the **fast path**: send `problem_type` plus `data` and the LLM is skipped
entirely — zero tokens, available to every API key, identical in offline and LLM mode. That is the
recommended production integration.

```http
POST /v1/jobs
X-API-Key: qopt_sk_…
{"problem_type": "knapsack", "data": { … }, "options": {"seed": 42, "time_limit_s": 30}}
```

The catalog is live at `GET /v1/templates` and `GET /v1/templates/{id}`; every schema below is the
`data_schema` those endpoints serve, pasted verbatim. Every sample result below was captured from a
real run of `scripts/demo.py` against a running server in **offline mode with `seed: 42`**, using each
template's bundled demo dataset (the demo output and the explanations were re-captured on 2026-09-24;
result-body excerpts are abridged). Run it yourself:

```bat
cd "C:\Users\MIMOS PROJECT\QOPT"
python scripts\demo.py
```

Two captures appear per template below: the console line `scripts/demo.py` printed, and the result
body fetched from `GET /v1/jobs/{id}/result`. They are **two runs of the same instance**, so
`wall_ms` differs between them — solver wall time depends on the machine and the load, while the
answer, the objective and the certificate do not. Everything else in the two blocks agrees.

| Template | Business question | Binary variables | Structural rules | Size ceiling |
|---|---|---|---|---|
| [`tsp`](#tsp) | shortest closed route over my stops | n² (n stops) | cities ≥ 3 | n² ≤ `QOPT_MAX_VARS` (→ 100 stops at the default) |
| [`knapsack`](#knapsack) | which items fit and are worth most | n items + slack bits | items ≥ 1, weight > 0, capacity > 0 | n + slack ≤ `QOPT_MAX_VARS` |
| [`maxcut`](#maxcut) | best two-way split of my network | n nodes | nodes ≥ 2, unique, edges name listed nodes | n ≤ `QOPT_MAX_VARS` |
| [`portfolio`](#portfolio) | best k of n holdings, return vs risk | n assets | assets ≥ 2, 1 ≤ k < n, covariance square | n ≤ `QOPT_MAX_VARS` |
| [`scheduling`](#scheduling) | which task goes in which slot | one per **allowed** (task, slot) pair | tasks ≥ 1, slots in [0, n_slots), conflicts name listed tasks | pairs ≤ `QOPT_MAX_VARS` |

**There is one size limit, and it is `QOPT_MAX_VARS` (10 000 by default).** Templates carry no
ceiling of their own. They used to — 12 stops, 64 items, 64 nodes, 32 assets, 400 task-slot pairs —
and those numbers were smaller than the box could solve and drifted from it: a deployment
configured for 10 000 variables still refused a 250-node network. The structural rules above are a
different thing entirely and are unchanged: they are what makes a dataset mean something, not a
statement about how much of it there may be.

Note that `QOPT_MAX_VARS` counts **compiled** binary variables, which include the slack bits an
inequality needs. The 8-item knapsack below compiles to 15, not 8. Check the real number with
`POST /v1/formulate` before you commit to a dataset size — and note that a request too large for
the deployment is refused with `422 PROBLEM_TOO_LARGE_FOR_TIER` naming that limit. Nothing is
sampled, truncated or silently reduced to make it fit.

`GET /v1/templates` reports each template's ceiling in its `limits` block, derived from the
deployment's own `QOPT_MAX_VARS` rather than stored, so the advertised number is always the
enforced one.

---

## `tsp`

**Shortest delivery route (travelling salesman)**
*Industries: logistics, last-mile delivery, field service, waste collection.*

Find the shortest closed route that visits every listed location exactly once and returns to the
start, from a distance, time or cost matrix. The matrix does not have to be kilometres: minutes,
tolls or fuel cost all work, and the objective is reported in whatever unit you supplied.

**Where it earns its keep:** a daily van run over 8–12 drops where the dispatcher is currently
sequencing by hand or by postcode. **Where it does not:** large routing problems — the one-hot
encoding is n² binary variables, so 12 stops is 144 and 100 stops is 10 000, the whole default
budget. The refusal above √`QOPT_MAX_VARS` is honest, but a dedicated routing solver is the right
tool well before that.

### `data` schema

```json
{
  "additionalProperties": false,
  "description": "{cities: [str], distance_matrix: [[number>=0]]} square; n >= 3. ...",
  "properties": {
    "cities": {
      "items": {"type": "string"},
      "minItems": 3,
      "title": "Cities", "type": "array"
    },
    "distance_matrix": {
      "items": {"items": {"type": "number"}, "type": "array"},
      "title": "Distance Matrix", "type": "array"
    }
  },
  "required": ["cities", "distance_matrix"],
  "title": "TspData",
  "type": "object"
}
```

`distance_matrix` must be square and match the length of `cities`. Row `i`, column `j` is the cost of
going from `cities[i]` to `cities[j]`.

### Example request text

> Our delivery van starts in Kuala Lumpur and must visit Seremban, Melaka, Johor Bahru and Kuantan
> exactly once each before returning to Kuala Lumpur. Road distances in km: Kuala Lumpur-Seremban 65,
> Kuala Lumpur-Melaka 145, Kuala Lumpur-Johor Bahru 350, Kuala Lumpur-Kuantan 260, Seremban-Melaka 85,
> Seremban-Johor Bahru 290, Seremban-Kuantan 245, Melaka-Johor Bahru 215, Melaka-Kuantan 300,
> Johor Bahru-Kuantan 330. Find the shortest round trip.

### Sample result

Six Malaysian cities, `seed: 42`, offline. `python scripts\demo.py` printed:

```
== tsp  (job dbb2dfb0, succeeded, 1.8s)
   tour: Kuala Lumpur -> Melaka -> Johor Bahru -> Kuantan -> George Town -> Ipoh
   objective: 1570   feasible: True   source: solver   produced by: annealer
   solver: annealer (36 binary vars, 1809 ms, mode simulated)
   baseline: nearest_neighbour_2opt = 1570   gap vs baseline: 0   certificate: optimal
   exact reference: 1570 (held_karp, proven_optimal)   QUBO path: 1570
   warnings: 1
   caveat: Computed on a classical computer, not on quantum hardware. In this job, simulated annealing (the annealer), a classical heuristic, ran on the CPU against the compiled QUBO; the classical nearest-neighbour + 2-opt baseline and the exact classical reference (Held-Karp) ran on the original model. The answer shown was produced by the annealer. Solutions are audited for feasibility; optimality is certified only where marked.
```

From the result body:

```json
{
  "solution": {"domain": {
    "tour": ["Kuala Lumpur", "Melaka", "Johor Bahru", "Kuantan", "George Town", "Ipoh"],
    "tour_indices": [0, 4, 5, 3, 2, 1],
    "legs": [{"from": "Kuala Lumpur", "to": "Melaka",      "distance": 145.0},
             {"from": "Melaka",       "to": "Johor Bahru", "distance": 215.0},
             {"from": "Johor Bahru",  "to": "Kuantan",     "distance": 330.0},
             {"from": "Kuantan",      "to": "George Town", "distance": 520.0},
             {"from": "George Town",  "to": "Ipoh",        "distance": 160.0},
             {"from": "Ipoh",         "to": "Kuala Lumpur","distance": 200.0}],
    "total_distance": 1570.0, "closed_tour": true,
    "start_city": "Kuala Lumpur", "valid_permutation": true},
    "feasible": true, "source": "solver", "produced_by": "annealer", "violations": []},
  "objective_value": 1570.0,
  "kpis": {"total_distance": 1570.0, "n_cities": 6, "longest_leg": 520.0,
           "shortest_leg": 145.0, "average_leg": 261.666667, "valid_tour": true,
           "baseline_comparison": {"baseline_objective": 1570.0, "solution_objective": 1570.0,
                                   "improvement_pct": 0.0}},
  "quality": {"certificate": "optimal", "baseline_method": "nearest_neighbour_2opt",
              "baseline_objective": 1570.0, "baseline_wall_ms": 1, "gap_vs_baseline": 0.0,
              "gap_vs_baseline_pct": 0.0, "optimal_objective": 1570.0, "baseline_feasible": true,
              "solver_feasible": true,
              "reference": {"method": "held_karp", "status": "proven_optimal", "objective": 1570.0,
                            "bound": 1570.0, "time_s": 0.0008, "reason": null},
              "gap_vs_exact": 0.0, "gap_vs_exact_pct": 0.0, "optimality_gap_bound": 0.0,
              "optimality_gap_bound_pct": 0.0, "solver_objective": 1570.0,
              "solver_gap_vs_exact": 0.0, "solver_gap_vs_exact_pct": 0.0},
  "solver": {"backend": "annealer", "n_binary_vars": 36, "wall_ms": 1711, "mode": "simulated"}
}
```

Explanation text, as returned:

> Recommended route: Kuala Lumpur -> Melaka -> Johor Bahru -> Kuantan -> George Town -> Ipoh -> Kuala
> Lumpur. The closed tour visits 6 locations with a total distance of 1570 in the units of the distance
> matrix. The longest single leg is 520 and the average leg is 261.67. The answer shown was produced by
> the annealer. This result passed the feasibility audit and is certified optimal for the stated model:
> no better solution exists under these constraints. The classical baseline scored 1570, the same as
> the answer shown. The exact classical reference (Held-Karp) scored 1570: the answer shown scored the
> same. The certified optimal objective value is 1570.
>
> (re-captured 2026-09-24; the caveat that follows it names the annealer, the nearest-neighbour + 2-opt
> baseline and Held-Karp, the methods that ran in this job)

`certificate: "optimal"` here comes from the exact classical reference, not from the solver: 36 binary
variables is above the 18-variable enumeration threshold, but Held-Karp solved this six-city model in
under a millisecond and proved 1570 is the shortest closed tour, and the annealer's own answer reached
it (`solver_objective: 1570.0`, `solver_gap_vs_exact: 0.0`). Before the exact reference existed, the
same result said `heuristic`.

### Limits and behaviour

| | |
|---|---|
| Size | cities ≥ 3; compiles to n² binary variables (12 stops → 144), so the ceiling is √`QOPT_MAX_VARS` — 100 stops at the default 10 000 |
| Baseline | `nearest_neighbour_2opt` |
| Sense | minimize |
| Decode shape | `permutation` — the tour, its legs and a `valid_permutation` flag |
| Repair | greedy completion of a partial or broken permutation |
| Typical routing | `auto` sends anything above 3 cities to the annealer (n² > 18 from 5 cities up) |

---

## `knapsack`

**Load selection (0/1 knapsack)**
*Industries: logistics, procurement, manufacturing, capital budgeting.*

Choose which items, shipments or projects to take so that total value is maximised without exceeding
a single capacity limit — weight, volume, budget, or crew-hours. Each item is taken whole or not at
all.

**Where it earns its keep:** the last load decision on a departing vehicle, or a capital-budgeting
shortlist under one hard constraint. **Where it does not:** multiple simultaneous capacities (weight
*and* volume *and* budget) — model that as `generic` with one `linear_le` per resource.

### `data` schema

```json
{
  "$defs": {
    "KnapsackItem": {
      "additionalProperties": false,
      "properties": {
        "name":   {"title": "Name", "type": "string"},
        "weight": {"exclusiveMinimum": 0, "title": "Weight", "type": "number"},
        "value":  {"minimum": 0, "title": "Value", "type": "number"}
      },
      "required": ["name", "weight", "value"],
      "title": "KnapsackItem", "type": "object"
    }
  },
  "additionalProperties": false,
  "description": "{items: [{name, weight>0, value>=0}], capacity>0}; items >= 1.",
  "properties": {
    "items":    {"items": {"$ref": "#/$defs/KnapsackItem"},
                 "minItems": 1, "title": "Items", "type": "array"},
    "capacity": {"exclusiveMinimum": 0, "title": "Capacity", "type": "number"}
  },
  "required": ["items", "capacity"],
  "title": "KnapsackData", "type": "object"
}
```

### Example request text

> A courier van leaving Port Klang has 100 kg of spare capacity. Candidate shipments (weight, value):
> electronic components 25 kg worth RM 650, frozen durian 35 kg worth RM 550, palm oil samples 30 kg
> worth RM 400, textiles 40 kg worth RM 300, rubber gloves 20 kg worth RM 250, herbal supplements
> 15 kg worth RM 200. Which shipments should be loaded to maximise the total value carried?

### Sample result

Eight shipments against 100 kg, `seed: 42`, offline:

```
== knapsack  (job e4a4acde, succeeded, 0.0s)
   selected: Electronic components, Frozen durian, Palm oil samples, Edible bird nest
   objective: 2080   feasible: True   source: solver   produced by: exact QUBO enumeration
   solver: exact (15 binary vars, 14 ms, mode simulated)
   baseline: exhaustive = 2080   gap vs baseline: 0   certificate: optimal
   exact reference: 2080 (exhaustive, proven_optimal)   QUBO path: 2080
   warnings: 1
   caveat: Computed on a classical computer, not on quantum hardware. In this job, exhaustive enumeration of every QUBO state (the exact solver), a classical method, ran on the CPU against the compiled QUBO; the classical exhaustive enumeration baseline and the exact classical reference (exhaustive enumeration) ran on the original model. The answer shown was produced by the exact QUBO solver. Solutions are audited for feasibility; optimality is certified only where marked.
```

```json
{
  "solution": {"domain": {
    "selected": ["Electronic components", "Frozen durian", "Palm oil samples", "Edible bird nest"],
    "selected_indices": [0, 1, 2, 6],
    "total_value": 2080.0, "total_weight": 100.0, "capacity": 100.0, "within_capacity": true},
    "assignments": {"x_0": 1, "x_1": 1, "x_2": 1, "x_3": 0,
                    "x_4": 0, "x_5": 0, "x_6": 1, "x_7": 0},
    "feasible": true, "source": "solver", "violations": []},
  "objective_value": 2080.0,
  "kpis": {"total_value": 2080.0, "total_weight": 100.0, "capacity": 100.0,
           "remaining_capacity": 0.0, "capacity_used_pct": 100.0,
           "n_selected": 4, "n_items": 8, "within_capacity": true,
           "baseline_comparison": {"baseline_objective": 2080.0, "solution_objective": 2080.0,
                                   "improvement_pct": 0.0}},
  "quality": {"certificate": "optimal", "baseline_method": "exhaustive",
              "baseline_objective": 2080.0, "baseline_wall_ms": 0, "gap_vs_baseline": 0.0,
              "gap_vs_baseline_pct": 0.0, "optimal_objective": 2080.0, "baseline_feasible": true,
              "solver_feasible": true,
              "reference": {"method": "exhaustive", "status": "proven_optimal", "objective": 2080.0,
                            "bound": 2080.0, "time_s": 0.0004, "reason": null},
              "gap_vs_exact": 0.0, "gap_vs_exact_pct": 0.0, "optimality_gap_bound": 0.0,
              "optimality_gap_bound_pct": 0.0, "solver_objective": 2080.0,
              "solver_gap_vs_exact": 0.0, "solver_gap_vs_exact_pct": 0.0},
  "solver": {"backend": "exact", "n_binary_vars": 15, "wall_ms": 13, "mode": "simulated"}
}
```

> Load 4 of the 8 candidate items: Electronic components, Frozen durian, Palm oil samples and Edible
> bird nest. The selection is worth 2080 and weighs 100 against a capacity of 100. That uses 100% of
> the capacity, leaving 0 spare. The answer shown was produced by the exact QUBO solver. This result
> passed the feasibility audit and is certified optimal for the stated model: no better solution exists
> under these constraints. […] The certified optimal objective value is 2080.

Note the 8 items compiling to **15** binary variables: 8 item decisions plus 7 slack bits encoding the
capacity inequality. This one is `certificate: "optimal"` because an independent enumeration of the
original model confirmed it.

### Limits and behaviour

| | |
|---|---|
| Size | items ≥ 1; compiles to n + slack bits (≈ log₂ of the capacity range), bounded by `QOPT_MAX_VARS` |
| Baseline | `ratio_greedy` (value-per-weight), or `exhaustive` at small sizes |
| Sense | maximize (reported positive, in your sense) |
| Decode shape | `selection` — names, indices, totals, capacity headroom |
| Repair | drop the worst value-per-weight items until the capacity holds |

---

## `maxcut`

**Two-way network partition (max-cut)**
*Industries: network engineering, energy grids, telecoms, data centres.*

Split the nodes of a weighted network into two groups so that the total weight of the links running
*between* the groups is as large as possible: segmentation, redundancy planning, failure-domain
splitting, load separation.

**Where it earns its keep:** deciding which of two availability zones each service or substation
belongs in, when you want the heavy links to cross the boundary (or, negate the weights, when you
want them not to). **Note:** group sizes are not constrained — if you need balanced halves, use
`generic` with an `exactly_k` constraint.

This is also the cleanest QAOA showcase: it is unconstrained, so it compiles to a QUBO with no penalty
terms at all.

### `data` schema

```json
{
  "$defs": {
    "MaxCutEdge": {
      "additionalProperties": false,
      "properties": {
        "u":      {"title": "U", "type": "string"},
        "v":      {"title": "V", "type": "string"},
        "weight": {"default": 1.0, "title": "Weight", "type": "number"}
      },
      "required": ["u", "v"],
      "title": "MaxCutEdge", "type": "object"
    }
  },
  "additionalProperties": false,
  "description": "{nodes: [str], edges: [{u, v, weight}]} with u,v in nodes; nodes >= 2. ...",
  "properties": {
    "nodes": {"items": {"type": "string"},
              "minItems": 2, "title": "Nodes", "type": "array"},
    "edges": {"items": {"$ref": "#/$defs/MaxCutEdge"}, "title": "Edges", "type": "array"}
  },
  "required": ["nodes", "edges"],
  "title": "MaxCutData", "type": "object"
}
```

`u` and `v` must both appear in `nodes`. `weight` defaults to `1.0`, so an unweighted graph can omit
it. Edges are undirected and each cut edge counts once; self-loops are ignored.

### Example request text

> Split our five data centres — Cyberjaya, Bangsar, Shah Alam, Putrajaya and Klang — into two groups
> so that the total capacity of links running between the two groups is as large as possible. Link
> capacities in Gbps: Cyberjaya-Bangsar 10, Cyberjaya-Putrajaya 8, Bangsar-Shah Alam 6,
> Shah Alam-Klang 7, Putrajaya-Klang 5, Bangsar-Putrajaya 4, Cyberjaya-Shah Alam 3.

### Sample result

Eight Johor network sites, 13 links, `seed: 42`, offline:

```
== maxcut  (job de855da6, succeeded, 0.0s)
   side_a: Gelang Patah, Senai, Tebrau, Kota Tinggi; side_b: Skudai, Kulai, Pasir Gudang, Ulu Tiram
   objective: 75   feasible: True   source: solver   produced by: exact QUBO enumeration
   solver: exact (8 binary vars, 0 ms, mode simulated)
   baseline: exhaustive = 75   gap vs baseline: 0   certificate: optimal
   exact reference: 75 (exhaustive, proven_optimal)   QUBO path: 75
   warnings: 1
   caveat: Computed on a classical computer, not on quantum hardware. In this job, exhaustive enumeration of every QUBO state (the exact solver), a classical method, ran on the CPU against the compiled QUBO; the classical exhaustive enumeration baseline and the exact classical reference (exhaustive enumeration) ran on the original model. The answer shown was produced by the exact QUBO solver. Solutions are audited for feasibility; optimality is certified only where marked.
```

```json
{
  "solution": {"domain": {
    "side_a": ["Gelang Patah", "Senai", "Tebrau", "Kota Tinggi"],
    "side_b": ["Skudai", "Kulai", "Pasir Gudang", "Ulu Tiram"],
    "side": {"Gelang Patah": "A", "Skudai": "B", "Senai": "A", "Kulai": "B",
             "Tebrau": "A", "Pasir Gudang": "B", "Ulu Tiram": "B", "Kota Tinggi": "A"},
    "cut_edges": [["Gelang Patah", "Skudai", 12.0], ["Skudai", "Senai", 9.0],
                  ["Senai", "Kulai", 11.0], ["Skudai", "Tebrau", 7.0],
                  ["Tebrau", "Pasir Gudang", 10.0], ["Tebrau", "Ulu Tiram", 6.0],
                  ["Ulu Tiram", "Kota Tinggi", 8.0], ["Pasir Gudang", "Kota Tinggi", 5.0],
                  ["Kulai", "Kota Tinggi", 7.0]],
    "cut_weight": 75.0, "n_cut_edges": 9},
    "feasible": true, "source": "solver", "violations": []},
  "objective_value": 75.0,
  "kpis": {"cut_weight": 75.0, "total_edge_weight": 97.0, "cut_weight_pct": 77.32,
           "n_cut_edges": 9, "n_edges": 13, "n_nodes": 8,
           "side_a_size": 4, "side_b_size": 4,
           "baseline_comparison": {"baseline_objective": 75.0, "solution_objective": 75.0,
                                   "improvement_pct": 0.0}},
  "quality": {"certificate": "optimal", "baseline_method": "exhaustive",
              "baseline_objective": 75.0, "baseline_wall_ms": 0, "gap_vs_baseline": 0.0,
              "gap_vs_baseline_pct": 0.0, "optimal_objective": 75.0, "baseline_feasible": true,
              "solver_feasible": true,
              "reference": {"method": "exhaustive", "status": "proven_optimal", "objective": 75.0,
                            "bound": 75.0, "time_s": 0.0002, "reason": null},
              "gap_vs_exact": 0.0, "gap_vs_exact_pct": 0.0, "optimality_gap_bound": 0.0,
              "optimality_gap_bound_pct": 0.0, "solver_objective": 75.0,
              "solver_gap_vs_exact": 0.0, "solver_gap_vs_exact_pct": 0.0},
  "solver": {"backend": "exact", "n_binary_vars": 8, "wall_ms": 0, "mode": "simulated"}
}
```

> Recommended split - group A: Gelang Patah, Senai, Tebrau and Kota Tinggi; group B: Skudai, Kulai,
> Pasir Gudang and Ulu Tiram. The split separates 9 of the 13 links, with a combined cut weight of 75.
> That is 77.32% of the total link weight of 97. The answer shown was produced by the exact QUBO
> solver. This result passed the feasibility audit and is certified optimal for the stated model […]

The identical instance run with `"options": {"solver": "qaoa"}` on a pro key also returned
`objective_value: 75.0` and `certificate: "optimal"` — in 3098 ms of solver time against the exact
solver's 1 ms. That is the readiness path doing what it is for; see
[`QUANTUM_HONESTY.md`](QUANTUM_HONESTY.md).

### Limits and behaviour

| | |
|---|---|
| Size | nodes ≥ 2; one binary variable per node, no slack (unconstrained), so the ceiling is `QOPT_MAX_VARS` — 10 000 nodes at the default |
| Baseline | `greedy_local_flip`, or `exhaustive` at small sizes |
| Sense | maximize |
| Decode shape | `partition` — both sides, the per-node map, the cut edges |
| Repair | not needed: every assignment is feasible |
| QAOA | eligible up to 24 nodes on the CPU path and 30 on the GPU (memory-guarded; 27 on a 4 GB card), pro and up, by explicit request only |

---

## `portfolio`

**Portfolio selection (k of n, return vs risk)**
*Industries: asset management, pension funds, treasury, insurance.*

Pick exactly k of n assets to maximise expected return minus a risk-aversion-weighted portfolio
variance — Markowitz selection with a hard cardinality budget. The output is a holdings list, an
expected return, a variance and a risk-adjusted score, plus the exact model behind them, which is
what a compliance reviewer will ask for.

**Where it earns its keep:** a mandate that says "hold exactly 5 of these 20" and needs the choice
justified. **Where it does not:** continuous weights — this template answers *which* assets, not *how
much* of each.

### `data` schema

```json
{
  "$defs": {
    "PortfolioAsset": {
      "additionalProperties": false,
      "properties": {
        "name":            {"title": "Name", "type": "string"},
        "expected_return": {"title": "Expected Return", "type": "number"}
      },
      "required": ["name", "expected_return"],
      "title": "PortfolioAsset", "type": "object"
    }
  },
  "additionalProperties": false,
  "description": "{assets, covariance square, budget_k, risk_aversion>=0}; n>=2, 1<=k<n. ...",
  "properties": {
    "assets":        {"items": {"$ref": "#/$defs/PortfolioAsset"},
                      "minItems": 2, "title": "Assets", "type": "array"},
    "covariance":    {"items": {"items": {"type": "number"}, "type": "array"},
                      "title": "Covariance", "type": "array"},
    "budget_k":      {"minimum": 1, "title": "Budget K", "type": "integer"},
    "risk_aversion": {"default": 0.5, "minimum": 0, "title": "Risk Aversion", "type": "number"}
  },
  "required": ["assets", "covariance", "budget_k"],
  "title": "PortfolioData", "type": "object"
}
```

`covariance` is a square matrix matching `assets` in length; the diagonal holds each asset's variance.
`budget_k` must satisfy `1 ≤ k < n`. `risk_aversion` defaults to `0.5`; the objective is
`Σ return − risk_aversion · variance`.

### Example request text

> Pick exactly 2 of these 4 funds for the pension mandate. Expected annual returns: Malayan Banking
> Fund 0.08, Klang Valley REIT 0.06, Borneo Plantation Trust 0.11, Penang Tech Growth Fund 0.14.
> Return variances are 0.04, 0.02, 0.09 and 0.16 respectively; covariances: Banking-REIT 0.01,
> Banking-Plantation 0.02, Banking-Tech 0.03, REIT-Plantation 0.005, REIT-Tech 0.01,
> Plantation-Tech 0.05. Use a risk aversion of 0.5.

### Sample result

Eight funds, `budget_k: 3`, `risk_aversion: 0.5`, `seed: 42`, offline:

```
== portfolio  (job 11646611, succeeded, 0.0s)
   holdings: Klang Valley REIT, Borneo Plantation Trust, Malaysian Government Bond Fund
   objective: 0.1396   feasible: True   source: solver   produced by: exact QUBO enumeration
   solver: exact (8 binary vars, 0 ms, mode simulated)
   baseline: exhaustive = 0.1396   gap vs baseline: 0   certificate: optimal
   exact reference: 0.1396 (exhaustive, proven_optimal)   QUBO path: 0.1396
   warnings: 1
   caveat: Computed on a classical computer, not on quantum hardware. In this job, exhaustive enumeration of every QUBO state (the exact solver), a classical method, ran on the CPU against the compiled QUBO; the classical exhaustive enumeration baseline and the exact classical reference (exhaustive enumeration) ran on the original model. The answer shown was produced by the exact QUBO solver. Solutions are audited for feasibility; optimality is certified only where marked.
```

```json
{
  "solution": {"domain": {
    "holdings": ["Klang Valley REIT", "Borneo Plantation Trust", "Malaysian Government Bond Fund"],
    "selected_indices": [1, 2, 6], "n_selected": 3,
    "expected_return": 0.21, "variance": 0.14090000000000003,
    "risk_std": 0.3753664875824692, "risk_adjusted_score": 0.13954999999999998,
    "meets_budget": true},
    "feasible": true, "source": "solver", "violations": []},
  "objective_value": 0.13955,
  "kpis": {"expected_return": 0.21, "portfolio_variance": 0.1409, "portfolio_risk": 0.375366,
           "risk_adjusted_score": 0.13955, "risk_aversion": 0.5,
           "n_selected": 3, "budget_k": 3, "n_assets": 8, "meets_budget": true,
           "baseline_comparison": {"baseline_objective": 0.13955, "solution_objective": 0.13955,
                                   "improvement_pct": 0.0}},
  "quality": {"certificate": "optimal", "baseline_method": "exhaustive",
              "baseline_objective": 0.13955, "baseline_wall_ms": 0, "gap_vs_baseline": 0.0,
              "gap_vs_baseline_pct": 0.0, "optimal_objective": 0.13955, "baseline_feasible": true,
              "solver_feasible": true,
              "reference": {"method": "exhaustive", "status": "proven_optimal", "objective": 0.13955,
                            "bound": 0.13955, "time_s": 0.0005, "reason": null},
              "gap_vs_exact": 0.0, "gap_vs_exact_pct": 0.0, "optimality_gap_bound": 0.0,
              "optimality_gap_bound_pct": 0.0, "solver_objective": 0.13955,
              "solver_gap_vs_exact": 0.0, "solver_gap_vs_exact_pct": 0.0},
  "solver": {"backend": "exact", "n_binary_vars": 8, "wall_ms": 0, "mode": "simulated"}
}
```

> Recommended holdings (3 of 8 assets): Klang Valley REIT, Borneo Plantation Trust and Malaysian
> Government Bond Fund. Expected return 0.21 with portfolio variance 0.14 (standard deviation 0.38).
> At a risk aversion of 0.50 the risk-adjusted score is 0.14. The answer shown was produced by the
> exact QUBO solver. This result passed the feasibility audit and is certified optimal for the stated
> model […]

This is a **maximize** problem, and `objective_value: 0.13955` is positive and in your sense —
internally the model is normalized to minimize and every reported number is re-negated at the
reporting boundary, so `gap_vs_baseline > 0` still means "we beat the baseline".

### Limits and behaviour

| | |
|---|---|
| Size | assets ≥ 2, 1 ≤ `budget_k` < n; one binary variable per asset, bounded by `QOPT_MAX_VARS` |
| Baseline | `score_greedy_swap`, or `exhaustive` at small sizes |
| Sense | maximize |
| Decode shape | `selection` — holdings, return, variance, risk-adjusted score |
| Repair | flip the cheapest bits toward exactly k holdings |
| Known stressor | badly scaled covariances stretch the coefficient dynamic range; above 1e6 the result carries a precision warning and the compiled model's own certification (rule (a)) may lapse; the exact classical reference can still certify or bound the result |

---

## `scheduling`

**Task-to-slot assignment (shifts, machines, rooms, time windows)**
*Industries: manufacturing, logistics, workforce planning, education.*

Assign every task to exactly one of its allowed slots, avoiding putting conflicting tasks in the same
slot and preferring earlier slots. Slots are whatever you say they are: shifts, machines, bays, rooms
or time windows.

**Where it earns its keep:** a shift or bay roster where each job has an eligibility list and some
pairs should not coincide. **Where it does not:** durations, precedence chains or setup times — this
is assignment, not sequencing.

> ### Conflicts are soft, and this changes how you read the result
>
> **Only "every task gets exactly one of its allowed slots" is a hard constraint.** Conflict pairs are
> **not** constraints: they are penalty terms in the objective, weighted
> `W = n_tasks · (n_slots − 1) + 1` — heavy enough that one realised conflict always costs more than
> any earliness gain, so the model minimises conflicts first and earliness second. But a schedule that
> breaks a conflict is still a *valid point of the model*.
>
> The consequence, captured from a running server (re-captured 2026-09-24). Two tasks, both
> restricted to slot 0, declared in conflict — an over-constrained request with no conflict-free
> answer:
>
> ```json
> {"solution": {"feasible": true, "violations": [],
>               "domain": {"conflicts": [{"task_a": "t1", "task_b": "t2", "slot": 0}]}},
>  "objective_value": 1.0,
>  "kpis": {"conflicts": 1},
>  "quality": {"certificate": "optimal"},
>  "warnings": ["The model was built from the supplied data; problem_text was used only to confirm the optimization direction. …"]}
> ```
>
> `feasible: true`, `violations: []`, `certificate: "optimal"` and no warning about the conflict — for
> a schedule that breaks the rule you stated. Nothing is misreported: the answer *is* the optimal point
> of the model, and the model penalises conflicts rather than forbidding them. But
> `solution.feasible` and `quality.certificate` — the two fields the rest of this product uses as
> trust signals — **do not tell you whether your conflicts were honoured**.
>
> **What to check instead: `kpis.conflicts`.** It is the number of conflicting pairs sharing a slot,
> and it must be `0` for a schedule you can actually run. `solution.domain.conflicts` lists each
> offending pair with its slot. The explanation says so in its first sentence — the run above opened
> with *"This schedule breaks 1 stated rule(s): 1 pair(s) of tasks that must not share a slot are in
> the same slot."* and went on *"No schedule found within the allowed slots avoids every conflict.
> Conflicts are modelled as penalties rather than hard constraints, so the feasibility audit does not
> count them; see the conflicts list."* — and the dashboard's feasibility badge reads
> **"Feasible, but 1 conflict"** in the warning colour.
>
> ```python
> assert result["solution"]["feasible"]        # every task placed in an allowed slot
> assert result["kpis"]["conflicts"] == 0      # ... and no conflict pair shares one
> ```
>
> **Why it is built this way:** an over-constrained roster returns the least-conflicting schedule
> instead of failing the job, which is usually what a planner wants at 6 a.m. If you need conflicts
> enforced as hard constraints — a failed job rather than a compromised schedule — model the problem
> as `generic` with an explicit `linear_le` per conflicting pair and slot.
>
> The same softness explains the objective: `objective_value` is
> `W · (conflicts realised) + (sum of assigned slot indices)`, so it equals the slot-index sum **only
> when `kpis.conflicts` is 0**. `objective // W` is the conflict count.

### `data` schema

```json
{
  "$defs": {
    "SchedulingTask": {
      "additionalProperties": false,
      "properties": {
        "name":          {"title": "Name", "type": "string"},
        "allowed_slots": {"items": {"type": "integer"}, "minItems": 1,
                          "title": "Allowed Slots", "type": "array"}
      },
      "required": ["name", "allowed_slots"],
      "title": "SchedulingTask", "type": "object"
    }
  },
  "additionalProperties": false,
  "description": "{tasks: [{name, allowed_slots}], n_slots>0, conflicts}; tasks >= 1. ...",
  "properties": {
    "tasks":     {"items": {"$ref": "#/$defs/SchedulingTask"},
                  "minItems": 1, "title": "Tasks", "type": "array"},
    "n_slots":   {"exclusiveMinimum": 0, "title": "N Slots", "type": "integer"},
    "conflicts": {"items": {"items": {"type": "string"}, "type": "array"},
                  "title": "Conflicts", "type": "array"}
  },
  "required": ["tasks", "n_slots"],
  "title": "SchedulingData", "type": "object"
}
```

Slots are zero-indexed integers in `[0, n_slots)`. `conflicts` is an optional list of
`[task_name, task_name]` pairs that **should** not land in the same slot — a strong preference the
model pays a heavy penalty to honour, not a hard constraint (see the box above).

### Example request text

> Assign four warehouse activities to 3 morning slots (slot 0, slot 1 and slot 2). Forklift
> certification can run in slot 0, 1 or 2; the warehouse stocktake in slot 0 or 1; cold room
> maintenance in slot 1 or 2; the safety briefing must be in slot 0. The stocktake cannot share a slot
> with the safety briefing, and forklift certification cannot share a slot with the stocktake.

### Sample result

Six port activities, 4 slots, 5 conflict pairs, `seed: 42`, offline:

```
== scheduling  (job 3f0ad59b, succeeded, 0.0s)
   assignment: Container inspection->0, Customs documentation->1, Crane maintenance->1, Reefer plug-in->0, Yard restacking->2, Gate audit->0
   objective: 4   feasible: True   source: solver   produced by: exact QUBO enumeration
   solver: exact (16 binary vars, 25 ms, mode simulated)
   baseline: exhaustive = 4   gap vs baseline: 0   certificate: optimal
   exact reference: 4 (exhaustive, proven_optimal)   QUBO path: 4
   warnings: 1
   caveat: Computed on a classical computer, not on quantum hardware. In this job, exhaustive enumeration of every QUBO state (the exact solver), a classical method, ran on the CPU against the compiled QUBO; the classical exhaustive enumeration baseline and the exact classical reference (exhaustive enumeration) ran on the original model. The answer shown was produced by the exact QUBO solver. Solutions are audited for feasibility; optimality is certified only where marked.
```

```json
{
  "solution": {"domain": {
    "assignment": {"Container inspection": 0, "Customs documentation": 1, "Crane maintenance": 1,
                   "Reefer plug-in": 0, "Yard restacking": 2, "Gate audit": 0},
    "slots": [{"slot": 0, "tasks": ["Container inspection", "Reefer plug-in", "Gate audit"]},
              {"slot": 1, "tasks": ["Customs documentation", "Crane maintenance"]},
              {"slot": 2, "tasks": ["Yard restacking"]}],
    "conflicts": [], "n_conflicts": 0, "unassigned": [], "valid_assignment": true},
    "feasible": true, "source": "solver", "violations": []},
  "objective_value": 4.0,
  "kpis": {"conflicts": 0, "n_tasks": 6, "n_slots": 4, "slots_used": 3,
           "slot_indices_used": [0, 1, 2], "latest_slot_index": 2, "slot_index_sum": 4,
           "max_tasks_in_a_slot": 3, "n_unassigned": 0, "valid_assignment": true,
           "baseline_comparison": {"baseline_objective": 4.0, "solution_objective": 4.0,
                                   "improvement_pct": 0.0}},
  "quality": {"certificate": "optimal", "baseline_method": "exhaustive",
              "baseline_objective": 4.0, "baseline_wall_ms": 4, "gap_vs_baseline": 0.0,
              "gap_vs_baseline_pct": 0.0, "optimal_objective": 4.0, "baseline_feasible": true,
              "solver_feasible": true,
              "reference": {"method": "exhaustive", "status": "proven_optimal", "objective": 4.0,
                            "bound": 4.0, "time_s": 0.0096, "reason": null},
              "gap_vs_exact": 0.0, "gap_vs_exact_pct": 0.0, "optimality_gap_bound": 0.0,
              "optimality_gap_bound_pct": 0.0, "solver_objective": 4.0,
              "solver_gap_vs_exact": 0.0, "solver_gap_vs_exact_pct": 0.0},
  "solver": {"backend": "exact", "n_binary_vars": 16, "wall_ms": 25, "mode": "simulated"}
}
```

> Recommended schedule - slot 0: Container inspection, Reefer plug-in and Gate audit; slot 1: Customs
> documentation and Crane maintenance; slot 2: Yard restacking. All 6 tasks are placed within their
> allowed slots, using 3 of the 4 available slots. No conflicting tasks share a slot. The latest slot
> in use is slot 2 and the sum of assigned slot indices (earlier is better) is 4. The answer shown was
> produced by the exact QUBO solver. This result passed the feasibility audit and is certified optimal
> for the stated model […]

The objective, 4, is the sum of assigned slot indices — earlier is better — and it equals the
slot-index sum here only because `kpis.conflicts` is `0`; the renderer says so explicitly ("No
conflicting tasks share a slot"), which is the sentence to look for. Six tasks over 4 slots
compiles to 16 binary variables, not 24, because each task only gets a variable for the slots it is
actually allowed in.

### Limits and behaviour

| | |
|---|---|
| Size | one binary variable per **allowed** (task, slot) pair — not per task × slot cell — bounded by `QOPT_MAX_VARS`; a task allowed 2 of 500 slots costs 2 |
| Baseline | `earliest_feasible_greedy`, or `exhaustive` at small sizes |
| Sense | minimize `W · conflicts + sum of assigned slot indices`, `W = n_tasks · (n_slots − 1) + 1` — the slot-index sum alone only when `kpis.conflicts` is 0 |
| Decode shape | `assignment` — task→slot map, slot→tasks grid, conflict list, unassigned list |
| Repair | one-hot repair per task: keep the best single slot |
| Hard constraints | one per task ("exactly one allowed slot"). **Conflicts are soft** — check `kpis.conflicts`, not `solution.feasible` |

---

## When no template fits

Use `problem_type: "generic"` and send a full binary quadratic model — variables, an objective of at
most degree two, and constraints of type `linear_eq`, `linear_le`, `linear_ge`, `one_hot` or
`exactly_k`. A complete captured request and result is in
[Appendix A of `API.md`](API.md#appendix-a--a-generic-model). Caps are 256 variables, 512 constraints
and 20 000 quadratic terms.

`generic` gets the same compiler, the same feasibility audit against your original constraints, the
same classical baseline and the same certificate rules. What it does not get is a domain decoder,
domain KPIs, a domain baseline heuristic or a domain-aware repair strategy — you get variable names
and numbers back, not a tour or a roster. That is why templates are the supported product.

If you keep sending the same shape of `generic` model, that shape wants to be a template:
see [`ADDING_A_TEMPLATE.md`](ADDING_A_TEMPLATE.md).
