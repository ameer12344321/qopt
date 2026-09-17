# QOPT formulation-quality suite - run summary

- run id: `20260903T071012Z`
- base url: `http://127.0.0.1:56778`
- server mode (`GET /healthz`): `llm`
- runs per case: 3
- cases: 24
- prompt version reported by the server IR: `FORMULATOR_V1`
- total LLM tokens: 85146 in / 39123 out

## Counts

| Label | Cases |
|---|---|
| PASS | 17 |
| REVIEW | 1 |
| UNSTABLE | 1 |
| MISMATCH | 3 |
| INVENTED-NUMBER | 1 |
| ERROR | 1 |

## Cases

| Case | Category | Expected kind | Label | Got kind | Semantic outputs | Tokens (in/out) | Mean latency |
|---|---|---|---|---|---|---|---|
| `sched_02_interview_times` | template | scheduling | **ERROR** | - | 0 | 0/0 | 0.017 |
| `knap_01_courier_van` | template | knapsack | **INVENTED-NUMBER** | knapsack | 1 | 3702/1701 | 0.028 |
| `gen_03_depot_facility_location` | generic | generic | **MISMATCH** | generic | 1 | 3702/1701 | 0.011 |
| `port_02_default_risk_aversion` | template | portfolio | **MISMATCH** | portfolio | 1 | 3702/1701 | 0.019 |
| `tsp_01_ipoh_parcel_run` | template | tsp | **MISMATCH** | tsp | 1 | 3702/1701 | 0.022 |
| `gen_01_ambulance_set_cover` | generic | generic | **UNSTABLE** | generic | 2 | 3702/1701 | 0.014 |
| `adv_04_tonnes_vs_kg` | adversarial | knapsack/generic | **REVIEW** | knapsack | 1 | 3702/1701 | 0.018 |
| `adv_01_ambiguous_borneo_trip` | adversarial | tsp | **PASS** | tsp | 1 | 3702/1701 | 0.021 |
| `adv_02_unquantified_constraint` | adversarial | knapsack | **PASS** | knapsack | 1 | 3702/1701 | 0.024 |
| `adv_03_malaysian_lorry` | adversarial | knapsack | **PASS** | knapsack | 1 | 3702/1701 | 0.011 |
| `gen_02_volunteer_shift_bonus` | generic | generic | **PASS** | generic | 1 | 3702/1701 | 0.015 |
| `gen_04_rnd_precedence` | generic | generic | **PASS** | generic | 1 | 3702/1701 | 0.018 |
| `gen_05_two_capacity_cargo` | generic | generic | **PASS** | generic | 1 | 3702/1701 | 0.012 |
| `knap_02_capex_budget` | template | knapsack | **PASS** | knapsack | 1 | 3702/1701 | 0.024 |
| `knap_03_relief_boat_partial_data` | template | knapsack | **PASS** | knapsack | 1 | 3702/1701 | 0.019 |
| `maxcut_01_switch_rings` | template | maxcut | **PASS** | maxcut | 1 | 3702/1701 | 0.024 |
| `maxcut_02_unweighted_debate_club` | template | maxcut | **PASS** | maxcut | 1 | 3702/1701 | 0.019 |
| `maxcut_03_shop_floor_partial_data` | template | maxcut | **PASS** | maxcut | 1 | 3702/1701 | 0.021 |
| `port_01_foundation_mandate` | template | portfolio | **PASS** | portfolio | 1 | 3702/1701 | 0.021 |
| `port_03_reit_partial_data` | template | portfolio | **PASS** | portfolio | 1 | 3702/1701 | 0.012 |
| `sched_01_clinic_slots` | template | scheduling | **PASS** | scheduling | 1 | 3702/1701 | 0.022 |
| `sched_03_maintenance_partial_data` | template | scheduling | **PASS** | scheduling | 1 | 3702/1701 | 0.022 |
| `tsp_02_sabah_partial_data` | template | tsp | **PASS** | tsp | 1 | 3702/1701 | 0.016 |
| `tsp_03_sarawak_six_stop` | template | tsp | **PASS** | tsp | 1 | 3702/1701 | 0.01 |

## Critical: invented numbers

- `knap_01_courier_van` run 1: **777** at `formulation.items[2].value` - not present in the problem text, the supplied data, or the case allowlist.
- `knap_01_courier_van` run 2: **777** at `formulation.items[2].value` - not present in the problem text, the supplied data, or the case allowlist.
- `knap_01_courier_van` run 3: **777** at `formulation.items[2].value` - not present in the problem text, the supplied data, or the case allowlist.
