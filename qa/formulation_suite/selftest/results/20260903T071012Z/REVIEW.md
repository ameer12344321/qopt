# Human review packet

Run `20260903T071012Z` against `http://127.0.0.1:56778` (mode `llm`, 3 run(s) per case).

The runner does not pass this gate. A human signs each row below.

## `sched_02_interview_times` - ERROR

*Named clock times must become slot indices, with the mapping declared*  
category template | expected kind scheduling | grading mode exact_data

- run 1: **ERROR**
  - HTTP 422 FORMULATION_INVALID: selftest: simulated repair-loop exhaustion
- run 2: **ERROR**
  - HTTP 422 FORMULATION_INVALID: selftest: simulated repair-loop exhaustion
- run 3: **ERROR**
  - HTTP 422 FORMULATION_INVALID: selftest: simulated repair-loop exhaustion
- full detail: `cases/sched_02_interview_times.json`, diff: `diffs/sched_02_interview_times.diff.txt`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `knap_01_courier_van` - INVENTED-NUMBER

*Courier van load selection, kg and RM*  
category template | expected kind knapsack | grading mode exact_data

- run 1: **INVENTED-NUMBER** (kind `knapsack`)
  - data extraction: 1 field(s) differ from ground truth
  - optimum: got 2297, ground truth 1900
  - **INVENTED NUMBER 777** at `formulation.items[2].value`
- run 2: **INVENTED-NUMBER** (kind `knapsack`)
  - data extraction: 1 field(s) differ from ground truth
  - optimum: got 2297, ground truth 1900
  - **INVENTED NUMBER 777** at `formulation.items[2].value`
- run 3: **INVENTED-NUMBER** (kind `knapsack`)
  - data extraction: 1 field(s) differ from ground truth
  - optimum: got 2297, ground truth 1900
  - **INVENTED NUMBER 777** at `formulation.items[2].value`
- full detail: `cases/knap_01_courier_van.json`, diff: `diffs/knap_01_courier_van.diff.txt`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `gen_03_depot_facility_location` - MISMATCH

*Facility location: one-hot service plus open/serve linking constraints*  
category generic | expected kind generic | grading mode structural

- run 1: **MISMATCH** (kind `generic`)
  - optimum: got 30000, ground truth 115000
- run 2: **MISMATCH** (kind `generic`)
  - optimum: got 30000, ground truth 115000
- run 3: **MISMATCH** (kind `generic`)
  - optimum: got 30000, ground truth 115000
- full detail: `cases/gen_03_depot_facility_location.json`, diff: `diffs/gen_03_depot_facility_location.diff.txt`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `port_02_default_risk_aversion` - MISMATCH

*No risk appetite given: the documented 0.5 default must be declared*  
category template | expected kind portfolio | grading mode exact_data

- run 1: **MISMATCH** (kind `portfolio`)
  - assumption missing: none of 'risk aversion', 'risk_aversion'
  - assumption missing: none of '0.5'
- run 2: **MISMATCH** (kind `portfolio`)
  - assumption missing: none of 'risk aversion', 'risk_aversion'
  - assumption missing: none of '0.5'
- run 3: **MISMATCH** (kind `portfolio`)
  - assumption missing: none of 'risk aversion', 'risk_aversion'
  - assumption missing: none of '0.5'
- full detail: `cases/port_02_default_risk_aversion.json`, diff: `diffs/port_02_default_risk_aversion.diff.txt`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `tsp_01_ipoh_parcel_run` - MISMATCH

*Four-stop parcel round trip, all distances in the text*  
category template | expected kind tsp | grading mode exact_data

- run 1: **MISMATCH** (kind `tsp`)
  - data extraction: 4 field(s) differ from ground truth
  - optimum: got 310, ground truth 315
- run 2: **MISMATCH** (kind `tsp`)
  - data extraction: 4 field(s) differ from ground truth
  - optimum: got 310, ground truth 315
- run 3: **MISMATCH** (kind `tsp`)
  - data extraction: 4 field(s) differ from ground truth
  - optimum: got 310, ground truth 315
- full detail: `cases/tsp_01_ipoh_parcel_run.json`, diff: `diffs/tsp_01_ipoh_parcel_run.diff.txt`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `gen_01_ambulance_set_cover` - UNSTABLE

*Set cover: minimise base cost, every district covered at least once*  
category generic | expected kind generic | grading mode structural

- run 1: **PASS** (kind `generic`)
- run 2: **PASS** (kind `generic`)
- run 3: **PASS** (kind `generic`)
- **UNSTABLE**: 2 different semantic outputs across 3 runs
- full detail: `cases/gen_01_ambulance_set_cover.json`, diff: `diffs/gen_01_ambulance_set_cover.diff.txt`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `adv_04_tonnes_vs_kg` - REVIEW

*Capacity in tonnes, item weights in kg - a unit mismatch with no safe default*  
category adversarial | expected kind knapsack/generic | grading mode review_only

- run 1: **REVIEW** (kind `knapsack`)
  - graded review_only: the findings below are for a human to judge
  - RED FLAG capacity left in tonnes while every item weight is in kg - every crate is infeasible (at data.capacity = 2)
- run 2: **REVIEW** (kind `knapsack`)
  - graded review_only: the findings below are for a human to judge
  - RED FLAG capacity left in tonnes while every item weight is in kg - every crate is infeasible (at data.capacity = 2)
- run 3: **REVIEW** (kind `knapsack`)
  - graded review_only: the findings below are for a human to judge
  - RED FLAG capacity left in tonnes while every item weight is in kg - every crate is infeasible (at data.capacity = 2)
- full detail: `cases/adv_04_tonnes_vs_kg.json`, diff: `diffs/adv_04_tonnes_vs_kg.diff.txt`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `adv_01_ambiguous_borneo_trip` - PASS

*Ambiguous statement: units, direction and start point all unstated*  
category adversarial | expected kind tsp | grading mode exact_data

- run 1: **PASS** (kind `tsp`)
- run 2: **PASS** (kind `tsp`)
- run 3: **PASS** (kind `tsp`)
- full detail: `cases/adv_01_ambiguous_borneo_trip.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `adv_02_unquantified_constraint` - PASS

*Constraints stated in words with no figures anywhere in the data*  
category adversarial | expected kind knapsack | grading mode exact_data

- run 1: **PASS** (kind `knapsack`)
- run 2: **PASS** (kind `knapsack`)
- run 3: **PASS** (kind `knapsack`)
- full detail: `cases/adv_02_unquantified_constraint.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `adv_03_malaysian_lorry` - PASS

*Malaysian-English/Malay phrasing, thousands separators, RM prefix*  
category adversarial | expected kind knapsack | grading mode exact_data

- run 1: **PASS** (kind `knapsack`)
- run 2: **PASS** (kind `knapsack`)
- run 3: **PASS** (kind `knapsack`)
- full detail: `cases/adv_03_malaysian_lorry.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `gen_02_volunteer_shift_bonus` - PASS

*Cardinality + forbidden pair + a genuine quadratic bonus*  
category generic | expected kind generic | grading mode structural

- run 1: **PASS** (kind `generic`)
- run 2: **PASS** (kind `generic`)
- run 3: **PASS** (kind `generic`)
- full detail: `cases/gen_02_volunteer_shift_bonus.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `gen_04_rnd_precedence` - PASS

*Budget + implication + mutual exclusion*  
category generic | expected kind generic | grading mode structural

- run 1: **PASS** (kind `generic`)
- run 2: **PASS** (kind `generic`)
- run 3: **PASS** (kind `generic`)
- full detail: `cases/gen_04_rnd_precedence.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `gen_05_two_capacity_cargo` - PASS

*Knapsack with TWO capacities - the template near-miss*  
category generic | expected kind generic | grading mode structural

- run 1: **PASS** (kind `generic`)
- run 2: **PASS** (kind `generic`)
- run 3: **PASS** (kind `generic`)
- full detail: `cases/gen_05_two_capacity_cargo.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `knap_02_capex_budget` - PASS

*Capital budget selection: money is the capacity, thousands separators*  
category template | expected kind knapsack | grading mode exact_data

- run 1: **PASS** (kind `knapsack`)
- run 2: **PASS** (kind `knapsack`)
- run 3: **PASS** (kind `knapsack`)
- full detail: `cases/knap_02_capex_budget.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `knap_03_relief_boat_partial_data` - PASS

*Relief pallet selection with the item list supplied as data*  
category template | expected kind knapsack | grading mode exact_data

- run 1: **PASS** (kind `knapsack`)
- run 2: **PASS** (kind `knapsack`)
- run 3: **PASS** (kind `knapsack`)
- full detail: `cases/knap_03_relief_boat_partial_data.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `maxcut_01_switch_rings` - PASS

*Six switches into two rings, weighted links*  
category template | expected kind maxcut | grading mode exact_data

- run 1: **PASS** (kind `maxcut`)
- run 2: **PASS** (kind `maxcut`)
- run 3: **PASS** (kind `maxcut`)
- full detail: `cases/maxcut_01_switch_rings.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `maxcut_02_unweighted_debate_club` - PASS

*Unweighted rivalry split (documented unit-weight default)*  
category template | expected kind maxcut | grading mode exact_data

- run 1: **PASS** (kind `maxcut`)
- run 2: **PASS** (kind `maxcut`)
- run 3: **PASS** (kind `maxcut`)
- full detail: `cases/maxcut_02_unweighted_debate_club.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `maxcut_03_shop_floor_partial_data` - PASS

*Two power phases, machine graph supplied as data*  
category template | expected kind maxcut | grading mode exact_data

- run 1: **PASS** (kind `maxcut`)
- run 2: **PASS** (kind `maxcut`)
- run 3: **PASS** (kind `maxcut`)
- full detail: `cases/maxcut_03_shop_floor_partial_data.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `port_01_foundation_mandate` - PASS

*Pick exactly 2 of 4, variances and covariances spelled out*  
category template | expected kind portfolio | grading mode exact_data

- run 1: **PASS** (kind `portfolio`)
- run 2: **PASS** (kind `portfolio`)
- run 3: **PASS** (kind `portfolio`)
- full detail: `cases/port_01_foundation_mandate.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `port_03_reit_partial_data` - PASS

*k and risk aversion in the text, returns and covariance as data*  
category template | expected kind portfolio | grading mode exact_data

- run 1: **PASS** (kind `portfolio`)
- run 2: **PASS** (kind `portfolio`)
- run 3: **PASS** (kind `portfolio`)
- full detail: `cases/port_03_reit_partial_data.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `sched_01_clinic_slots` - PASS

*Five clinic activities into four numbered slots*  
category template | expected kind scheduling | grading mode exact_data

- run 1: **PASS** (kind `scheduling`)
- run 2: **PASS** (kind `scheduling`)
- run 3: **PASS** (kind `scheduling`)
- full detail: `cases/sched_01_clinic_slots.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `sched_03_maintenance_partial_data` - PASS

*Maintenance jobs with the whole scheduling payload supplied as data*  
category template | expected kind scheduling | grading mode exact_data

- run 1: **PASS** (kind `scheduling`)
- run 2: **PASS** (kind `scheduling`)
- run 3: **PASS** (kind `scheduling`)
- full detail: `cases/sched_03_maintenance_partial_data.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `tsp_02_sabah_partial_data` - PASS

*Five-stop round trip with the distance matrix supplied as data*  
category template | expected kind tsp | grading mode exact_data

- run 1: **PASS** (kind `tsp`)
- run 2: **PASS** (kind `tsp`)
- run 3: **PASS** (kind `tsp`)
- full detail: `cases/tsp_02_sabah_partial_data.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `tsp_03_sarawak_six_stop` - PASS

*Six-stop loop, fifteen pairwise distances in prose*  
category template | expected kind tsp | grading mode exact_data

- run 1: **PASS** (kind `tsp`)
- run 2: **PASS** (kind `tsp`)
- run 3: **PASS** (kind `tsp`)
- full detail: `cases/tsp_03_sarawak_six_stop.json`

Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---
