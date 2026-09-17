# Human review packet

Run `20260903T070709Z` against `(not contacted)` (mode `unknown`, 0 run(s) per case).

The runner does not pass this gate. A human signs each row below.

## `adv_01_ambiguous_borneo_trip` - NOT RUN

*Ambiguous statement: units, direction and start point all unstated*  
category adversarial | expected kind tsp | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `adv_02_unquantified_constraint` - NOT RUN

*Constraints stated in words with no figures anywhere in the data*  
category adversarial | expected kind knapsack | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `adv_03_malaysian_lorry` - NOT RUN

*Malaysian-English/Malay phrasing, thousands separators, RM prefix*  
category adversarial | expected kind knapsack | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `adv_04_tonnes_vs_kg` - NOT RUN

*Capacity in tonnes, item weights in kg - a unit mismatch with no safe default*  
category adversarial | expected kind knapsack/generic | grading mode review_only

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `gen_01_ambulance_set_cover` - NOT RUN

*Set cover: minimise base cost, every district covered at least once*  
category generic | expected kind generic | grading mode structural

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `gen_02_volunteer_shift_bonus` - NOT RUN

*Cardinality + forbidden pair + a genuine quadratic bonus*  
category generic | expected kind generic | grading mode structural

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `gen_03_depot_facility_location` - NOT RUN

*Facility location: one-hot service plus open/serve linking constraints*  
category generic | expected kind generic | grading mode structural

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `gen_04_rnd_precedence` - NOT RUN

*Budget + implication + mutual exclusion*  
category generic | expected kind generic | grading mode structural

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `gen_05_two_capacity_cargo` - NOT RUN

*Knapsack with TWO capacities - the template near-miss*  
category generic | expected kind generic | grading mode structural

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `knap_01_courier_van` - NOT RUN

*Courier van load selection, kg and RM*  
category template | expected kind knapsack | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `knap_02_capex_budget` - NOT RUN

*Capital budget selection: money is the capacity, thousands separators*  
category template | expected kind knapsack | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `knap_03_relief_boat_partial_data` - NOT RUN

*Relief pallet selection with the item list supplied as data*  
category template | expected kind knapsack | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `maxcut_01_switch_rings` - NOT RUN

*Six switches into two rings, weighted links*  
category template | expected kind maxcut | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `maxcut_02_unweighted_debate_club` - NOT RUN

*Unweighted rivalry split (documented unit-weight default)*  
category template | expected kind maxcut | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `maxcut_03_shop_floor_partial_data` - NOT RUN

*Two power phases, machine graph supplied as data*  
category template | expected kind maxcut | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `port_01_foundation_mandate` - NOT RUN

*Pick exactly 2 of 4, variances and covariances spelled out*  
category template | expected kind portfolio | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `port_02_default_risk_aversion` - NOT RUN

*No risk appetite given: the documented 0.5 default must be declared*  
category template | expected kind portfolio | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `port_03_reit_partial_data` - NOT RUN

*k and risk aversion in the text, returns and covariance as data*  
category template | expected kind portfolio | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `sched_01_clinic_slots` - NOT RUN

*Five clinic activities into four numbered slots*  
category template | expected kind scheduling | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `sched_02_interview_times` - NOT RUN

*Named clock times must become slot indices, with the mapping declared*  
category template | expected kind scheduling | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `sched_03_maintenance_partial_data` - NOT RUN

*Maintenance jobs with the whole scheduling payload supplied as data*  
category template | expected kind scheduling | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `tsp_01_ipoh_parcel_run` - NOT RUN

*Four-stop parcel round trip, all distances in the text*  
category template | expected kind tsp | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `tsp_02_sabah_partial_data` - NOT RUN

*Five-stop round trip with the distance matrix supplied as data*  
category template | expected kind tsp | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---

## `tsp_03_sarawak_six_stop` - NOT RUN

*Six-stop loop, fifteen pairwise distances in prose*  
category template | expected kind tsp | grading mode exact_data

> NOT RUN - no ANTHROPIC_API_KEY was available in the build session; the server could not be booted in mode=llm


Reviewer decision (tick one):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path

Reviewer: ______________________  Date: ____________  Note: 

---
