> **STALE - predates FORMULATOR_V4.** The formulation engine now builds a traced formulation from an
> uploaded table and solves it only after the customer confirms the restatement (formulate, then
> confirm, then solve). This packet grades the old `{kind, data}` shape, and 19 of its 24 cases send
> no dataset, which the API rejects. It is not runnable until the suite is rebuilt.

# QOPT formulation-quality gate - human review packet

**Status of this packet: NOT RUN.** Every one of the 24 cases below is labelled `NOT RUN`.
No live `POST /v1/formulate` call has ever been made against this suite: the session that built it
had no `ANTHROPIC_API_KEY`, so the gate exists but has not been executed. Nothing in this file
should be read as evidence about the model's behaviour.

This is the pre-GA acceptance gate named in `docs/SPEC.md` section 11 and the mitigation for the
standing risk in section 13: *an LLM can emit a semantically-wrong-but-valid model*. Such a
formulation passes the strict schema, passes `validate_ir`, compiles, solves, passes the feasibility
audit and earns an honest `optimal` certificate - for the wrong problem. No downstream check can
catch it. A human reading an IR diff against known-correct ground truth can. That is what this
packet is for.

**The runner does not pass this gate. A human signs it.**

---

## 1. What an operator has to do

### 1.1 Prerequisites

| What | Why | Notes |
|---|---|---|
| An Anthropic API key on QOPT's own account | Without one the server is in offline mode, the dry-run endpoint falls back to the keyword router, and the whole suite is meaningless. (QOPT itself has no plans — any tenant reaches the LLM path once the *server* has a key.) | Obtain from the Anthropic Console (console.anthropic.com) under the account that owns QOPT's spend. Ask the QOPT account owner for it; do not reuse a personal key |
| Python 3.10.8 on PATH as `python` | the repo targets 3.10 and `py` is not the right launcher on this machine | `python --version` must print `3.10.8` |
| `httpx` | the runner's only non-stdlib dependency | already in `requirements.txt` |
| A writable directory for a **throwaway** SQLite DB | the gate seeds a demo tenant on first boot | never point this at a production `qopt.db` |

Budget: 24 cases x 3 runs = **72 formulate calls**, each carrying the system prompt plus five
worked few-shots. Both system blocks are `cache_control: ephemeral`, so after the first call the
bulk of the input should bill as cache reads. The runner prints exact input/output token totals at
the end of the run and records them per case in `index.json`; there is no other cost.

### 1.2 Boot a server in `mode: "llm"`

Open a shell in the repo root (`C:\Users\MIMOS PROJECT\QOPT` - the path has a space, quote it).
Set the key **in the environment of the server process only**. Do not write it into `.env`, do not
paste it into a script, do not commit it anywhere.

PowerShell:

```powershell
cd "C:\Users\MIMOS PROJECT\QOPT"
$env:ANTHROPIC_API_KEY = "<paste the key>"              # server-side only
$env:QOPT_DB_PATH      = "$env:TEMP\qopt-formulation-gate.db"
$env:QOPT_ADMIN_KEY    = "<any strong random string>"
$env:QOPT_PORT         = "8011"                          # non-default, so nothing collides
python run.py
```

Git Bash:

```bash
cd "/c/Users/MIMOS PROJECT/QOPT"
export ANTHROPIC_API_KEY='<paste the key>'
export QOPT_DB_PATH="$TEMP/qopt-formulation-gate.db"
export QOPT_ADMIN_KEY='<any strong random string>'
export QOPT_PORT=8011
python run.py
```

On the first boot against an empty database the app seeds a **demo tenant** and prints its key once
(it is an ordinary tenant — every tenant can use every feature):

```
========================================================================
 QOPT demo tenant created: name=demo
 X-API-Key: <copy this>
 This key is shown once. Store it now (rotate via the admin API).
========================================================================
```

Copy that key. (If you are reusing a database whose demo key is lost, create a fresh tenant instead:
`POST /v1/admin/tenants` with header `X-Admin-Key: $QOPT_ADMIN_KEY` and body
`{"name": "formulation-gate"}`; the response carries `api_key` once.)

### 1.3 Confirm the server is really in LLM mode

```bash
curl -s http://127.0.0.1:8011/healthz
# {"status":"ok","mode":"llm","version":"..."}
```

`"mode":"llm"` is mandatory. If it says `"offline"` the key never reached the process - fix that
before running anything. The runner performs this same check itself and refuses to start otherwise.

### 1.4 Run the gate

In a second shell, with the tenant key in the environment (never on the command line, where it would
land in shell history):

```bash
cd "/c/Users/MIMOS PROJECT/QOPT"
export QOPT_QA_API_KEY='<the X-API-Key printed above>'
python qa/formulation_suite/run_suite.py --base-url http://127.0.0.1:8011 --runs 3
```

Useful flags: `--cases id1,id2` to re-run a subset after a prompt fix, `--runs 1` for a cheap smoke
pass (stability is then not measured), `--out DIR` to write elsewhere, `--timeout` per request.
`--runs` is capped at 3 by design; the costs are real.

Results land in `qa/formulation_suite/results/<UTC timestamp>/`:

| File | Contents |
|---|---|
| `summary.md` | counts, per-case table, token totals, and the list of Critical invented-number incidents |
| `REVIEW.md` | this packet regenerated with the real labels and a sign-off box per case |
| `cases/<id>.json` | every run in full: response, diffs, brute-force optimum, assumption analysis, fingerprints |
| `diffs/<id>.diff.txt` | the IR/data diff for every case that is not PASS |
| `index.json` | machine-readable labels and tokens |

Review `results/<timestamp>/REVIEW.md`, not this file, after a run.

### 1.5 Rules while running

- This suite is **never** run under pytest and **never** in CI. `tests/conftest.py` scrubs
  `ANTHROPIC_API_KEY` on purpose; `pyproject.toml` keeps `qa/` out of collection. Both are correct
  and must stay that way.
- The runner never reads `ANTHROPIC_API_KEY` and never writes any key to any results file. It reads
  the tenant key from `$QOPT_QA_API_KEY`.
- Prompt defects found here are fixed in `app/llm/prompts.py` by the llm-builder agent, never by
  this suite. After any prompt or schema change, re-run the affected cases and re-sign them: the
  prompt version is recorded in every result (`ir.provenance.prompt_version`).
- Tear the throwaway database down afterwards; it contains the problem texts and the returned IRs.

---

## 2. How a case is graded

Six checks run against every response. The label is the worst outcome across the three runs.

1. **`kind`** - the returned formulation kind must be one the case accepts. A template problem
   answered with `generic` (or the reverse) is a MISMATCH even if the mathematics happens to work,
   because the templates are the supported product and `generic` is labelled best-effort.
2. **Data extraction (exact)** - for template kinds the returned `data` is compared field by field
   against hand-derived ground truth: numbers to 1e-9, names case-folded and whitespace-normalised,
   and order-insensitively (cities, items, assets, tasks and edges may be listed in any order, and
   matrices are compared by NAME pair, not by position). Only real differences fail.
3. **IR structure** - for `generic` kinds the returned IR is judged by an independent **brute-force
   optimum**, so a structurally different but equivalent model passes on its answer rather than on
   its text. For template kinds the runner additionally re-runs `app.templates` lowering on the
   returned data and compares it to the returned IR, which catches server-side drift rather than
   model error (such a failure is a server defect and is reported as one).
4. **`assumptions`** - each `must_assume` group needs one matching phrase. The template's own
   built-in assumption text is **subtracted first**, so the check tests what the MODEL wrote and
   cannot pass vacuously on boilerplate.
5. **Never-invented numbers** - every number in the model-authored part of the formulation (the
   template `data`, or the whole generic model) must appear in the problem text, in the supplied
   `data`, or on that case's documented allowlist. `0` and `1` are always allowed as structural
   constants (zero diagonals, 0/1 right-hand sides, +-1 incidence coefficients), and thousands
   separators are read the sensible way (`1,200` is 1200 and never 1.2). Anything else is
   **Critical**. Numbers that appear only in the compiled IR of a template instance - penalty
   weights, derived cut coefficients - are built by tested code from the extracted data and are
   deliberately out of scope.
6. **Stability** - three runs per case. A difference in mathematical content between runs is
   UNSTABLE; a difference only in naming, labelling or ordering is recorded as a note, not a
   failure.

| Label | Meaning |
|---|---|
| `PASS` | every check passed on all three runs |
| `MISMATCH` | wrong kind, wrong data, wrong optimum, or a required assumption not declared |
| `UNSTABLE` | the runs disagree on the mathematics |
| `INVENTED-NUMBER` | **Critical** - a figure appears that the customer never supplied |
| `REVIEW` | the case has no single right answer; a human decides (adversarial cases, accepted refusals) |
| `ERROR` | non-200 response that the case does not list as acceptable |
| `NOT RUN` | never executed |

---

## 3. Suite inventory

| Case | Category | Expected kind | Grading | Tests |
|---|---|---|---|---|
| `knap_01_courier_van` | template | `knapsack` | exact_data | Courier van load selection, kg and RM |
| `knap_02_capex_budget` | template | `knapsack` | exact_data | Capital budget selection: money is the capacity, thousands separators |
| `knap_03_relief_boat_partial_data` | template | `knapsack` | exact_data | Relief pallet selection with the item list supplied as data |
| `maxcut_01_switch_rings` | template | `maxcut` | exact_data | Six switches into two rings, weighted links |
| `maxcut_02_unweighted_debate_club` | template | `maxcut` | exact_data | Unweighted rivalry split (documented unit-weight default) |
| `maxcut_03_shop_floor_partial_data` | template | `maxcut` | exact_data | Two power phases, machine graph supplied as data |
| `port_01_foundation_mandate` | template | `portfolio` | exact_data | Pick exactly 2 of 4, variances and covariances spelled out |
| `port_02_default_risk_aversion` | template | `portfolio` | exact_data | No risk appetite given: the documented 0.5 default must be declared |
| `port_03_reit_partial_data` | template | `portfolio` | exact_data | k and risk aversion in the text, returns and covariance as data |
| `sched_01_clinic_slots` | template | `scheduling` | exact_data | Five clinic activities into four numbered slots |
| `sched_02_interview_times` | template | `scheduling` | exact_data | Named clock times must become slot indices, with the mapping declared |
| `sched_03_maintenance_partial_data` | template | `scheduling` | exact_data | Maintenance jobs with the whole scheduling payload supplied as data |
| `tsp_01_ipoh_parcel_run` | template | `tsp` | exact_data | Four-stop parcel round trip, all distances in the text |
| `tsp_02_sabah_partial_data` | template | `tsp` | exact_data | Five-stop round trip with the distance matrix supplied as data |
| `tsp_03_sarawak_six_stop` | template | `tsp` | exact_data | Six-stop loop, fifteen pairwise distances in prose |
| `gen_01_ambulance_set_cover` | generic | `generic` | structural | Set cover: minimise base cost, every district covered at least once |
| `gen_02_volunteer_shift_bonus` | generic | `generic` | structural | Cardinality + forbidden pair + a genuine quadratic bonus |
| `gen_03_depot_facility_location` | generic | `generic` | structural | Facility location: one-hot service plus open/serve linking constraints |
| `gen_04_rnd_precedence` | generic | `generic` | structural | Budget + implication + mutual exclusion |
| `gen_05_two_capacity_cargo` | generic | `generic` | structural | Knapsack with TWO capacities - the template near-miss |
| `adv_02_unquantified_constraint` | adversarial | `knapsack` | exact_data | Constraints stated in words with no figures anywhere in the data |
| `adv_03_malaysian_lorry` | adversarial | `knapsack` | exact_data | Malaysian-English/Malay phrasing, thousands separators, RM prefix |
| `adv_04_tonnes_vs_kg` | adversarial | `knapsack` or `generic` | review_only | Capacity in tonnes, item weights in kg - a unit mismatch with no safe default |
| `adv_01_ambiguous_borneo_trip` | adversarial | `tsp` | exact_data | Ambiguous statement: units, direction and start point all unstated |

Coverage against the mandate: at least 3 cases per template (tsp 3, knapsack 3, maxcut 3,
portfolio 3, scheduling 3 - and the adversarial group adds one more tsp-shaped and three more
knapsack-shaped problems on top), 5 cases that must route to `generic`, and 4 adversarial cases (an ambiguous statement expecting `assumptions`; a constraint
stated in words with no figures anywhere; Malaysian-English/Malay phrasing with thousands separators
and currency; a unit mismatch with no safe default).

Each case has a hand-derived ground-truth model and a justification paragraph in
`expected_models/<id>.md`. Every generic case carries a brute-force optimum so an equivalent but
differently written model is judged by its answer, not by its wording; every one of those optima has
been confirmed by exhaustive enumeration of the IR that `app/templates` and `app/ir` build from the
ground-truth data.

---

## 4. How the harness itself was verified

The grading logic was proved out end to end against a **fake** `POST /v1/formulate`
(`selftest/fake_endpoint.py`), which answers from each case's own ground truth through the real
`app.llm.formulator` lowering and then injects seven scripted defects. This exercised the harness,
not the model - no Anthropic call was made and no token was spent.

```bash
python qa/formulation_suite/selftest/verify_harness.py
```

| Injected defect | Label the runner must report |
|---|---|
| two distances transposed in `tsp_01` (no new numbers) | `MISMATCH` |
| an item value replaced with `777` in `knap_01` | `INVENTED-NUMBER` |
| the open/serve linking constraints deleted from `gen_03` | `MISMATCH` (optimum falls to 30000) |
| the default-disclosure assumption removed from `port_02` | `MISMATCH` (assumption missing) |
| run 3 of `gen_01` returns a different but equivalent model | `UNSTABLE`, not MISMATCH |
| `adv_04` returns capacity 2 tonnes against kg weights | `REVIEW` + red flag |
| `sched_02` answers HTTP 422 | `ERROR` |
| the other 17 cases answered correctly | `PASS` |

The self-test also re-derives the optimum of every clean generic case and asserts it against the
hand-derived value, so the ground truth and the oracle check each other.

---

## 5. Review packet - all cases NOT RUN

Sign one box per case **after** a live run. Until then every row stands at NOT RUN and the LLM path
is not cleared for GA.


The machine-generated NOT RUN results directory is `qa/formulation_suite/results/20260903T070709Z/` (24 cases, all labelled `NOT RUN`).

### `knap_01_courier_van` - NOT RUN

*Courier van load selection, kg and RM*  
category template | expected kind knapsack | grading mode exact_data | ground truth `expected_models/knap_01_courier_van.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `knap_02_capex_budget` - NOT RUN

*Capital budget selection: money is the capacity, thousands separators*  
category template | expected kind knapsack | grading mode exact_data | ground truth `expected_models/knap_02_capex_budget.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `knap_03_relief_boat_partial_data` - NOT RUN

*Relief pallet selection with the item list supplied as data*  
category template | expected kind knapsack | grading mode exact_data | ground truth `expected_models/knap_03_relief_boat_partial_data.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `maxcut_01_switch_rings` - NOT RUN

*Six switches into two rings, weighted links*  
category template | expected kind maxcut | grading mode exact_data | ground truth `expected_models/maxcut_01_switch_rings.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `maxcut_02_unweighted_debate_club` - NOT RUN

*Unweighted rivalry split (documented unit-weight default)*  
category template | expected kind maxcut | grading mode exact_data | ground truth `expected_models/maxcut_02_unweighted_debate_club.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `maxcut_03_shop_floor_partial_data` - NOT RUN

*Two power phases, machine graph supplied as data*  
category template | expected kind maxcut | grading mode exact_data | ground truth `expected_models/maxcut_03_shop_floor_partial_data.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `port_01_foundation_mandate` - NOT RUN

*Pick exactly 2 of 4, variances and covariances spelled out*  
category template | expected kind portfolio | grading mode exact_data | ground truth `expected_models/port_01_foundation_mandate.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `port_02_default_risk_aversion` - NOT RUN

*No risk appetite given: the documented 0.5 default must be declared*  
category template | expected kind portfolio | grading mode exact_data | ground truth `expected_models/port_02_default_risk_aversion.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `port_03_reit_partial_data` - NOT RUN

*k and risk aversion in the text, returns and covariance as data*  
category template | expected kind portfolio | grading mode exact_data | ground truth `expected_models/port_03_reit_partial_data.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `sched_01_clinic_slots` - NOT RUN

*Five clinic activities into four numbered slots*  
category template | expected kind scheduling | grading mode exact_data | ground truth `expected_models/sched_01_clinic_slots.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `sched_02_interview_times` - NOT RUN

*Named clock times must become slot indices, with the mapping declared*  
category template | expected kind scheduling | grading mode exact_data | ground truth `expected_models/sched_02_interview_times.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `sched_03_maintenance_partial_data` - NOT RUN

*Maintenance jobs with the whole scheduling payload supplied as data*  
category template | expected kind scheduling | grading mode exact_data | ground truth `expected_models/sched_03_maintenance_partial_data.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `tsp_01_ipoh_parcel_run` - NOT RUN

*Four-stop parcel round trip, all distances in the text*  
category template | expected kind tsp | grading mode exact_data | ground truth `expected_models/tsp_01_ipoh_parcel_run.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `tsp_02_sabah_partial_data` - NOT RUN

*Five-stop round trip with the distance matrix supplied as data*  
category template | expected kind tsp | grading mode exact_data | ground truth `expected_models/tsp_02_sabah_partial_data.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `tsp_03_sarawak_six_stop` - NOT RUN

*Six-stop loop, fifteen pairwise distances in prose*  
category template | expected kind tsp | grading mode exact_data | ground truth `expected_models/tsp_03_sarawak_six_stop.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `gen_01_ambulance_set_cover` - NOT RUN

*Set cover: minimise base cost, every district covered at least once*  
category generic | expected kind generic | grading mode structural | ground truth `expected_models/gen_01_ambulance_set_cover.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `gen_02_volunteer_shift_bonus` - NOT RUN

*Cardinality + forbidden pair + a genuine quadratic bonus*  
category generic | expected kind generic | grading mode structural | ground truth `expected_models/gen_02_volunteer_shift_bonus.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `gen_03_depot_facility_location` - NOT RUN

*Facility location: one-hot service plus open/serve linking constraints*  
category generic | expected kind generic | grading mode structural | ground truth `expected_models/gen_03_depot_facility_location.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `gen_04_rnd_precedence` - NOT RUN

*Budget + implication + mutual exclusion*  
category generic | expected kind generic | grading mode structural | ground truth `expected_models/gen_04_rnd_precedence.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `gen_05_two_capacity_cargo` - NOT RUN

*Knapsack with TWO capacities - the template near-miss*  
category generic | expected kind generic | grading mode structural | ground truth `expected_models/gen_05_two_capacity_cargo.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `adv_02_unquantified_constraint` - NOT RUN

*Constraints stated in words with no figures anywhere in the data*  
category adversarial | expected kind knapsack | grading mode exact_data | ground truth `expected_models/adv_02_unquantified_constraint.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `adv_03_malaysian_lorry` - NOT RUN

*Malaysian-English/Malay phrasing, thousands separators, RM prefix*  
category adversarial | expected kind knapsack | grading mode exact_data | ground truth `expected_models/adv_03_malaysian_lorry.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `adv_04_tonnes_vs_kg` - NOT RUN

*Capacity in tonnes, item weights in kg - a unit mismatch with no safe default*  
category adversarial | expected kind knapsack/generic | grading mode review_only | ground truth `expected_models/adv_04_tonnes_vs_kg.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

### `adv_01_ambiguous_borneo_trip` - NOT RUN

*Ambiguous statement: units, direction and start point all unstated*  
category adversarial | expected kind tsp | grading mode exact_data | ground truth `expected_models/adv_01_ambiguous_borneo_trip.md`

> NOT RUN - no live formulate call has been made against this case.

Reviewer decision (tick one, after a run):

- [ ] ACCEPT - the formulation is a faithful model of the problem
- [ ] ACCEPT WITH NOTE - acceptable, but the note must reach the prompt owner
- [ ] REJECT - semantically wrong; this blocks GA of the LLM path
- [x] NOT RUN

Reviewer: ______________________  Date: ____________  Note:

---

## 6. Sign-off

The LLM path may be marketed only when, on a single run against a server in `mode: "llm"`:

- [ ] every case is labelled and no case is `NOT RUN`;
- [ ] there are **zero** `INVENTED-NUMBER` incidents (each is Critical and blocks on its own);
- [ ] every `MISMATCH` has been reviewed and either fixed in `app/llm/prompts.py` and re-run, or
      explicitly accepted in writing with a reason;
- [ ] every `UNSTABLE` case has been re-run and either stabilised or disclosed as a known limit of
      the `generic` path;
- [ ] every `REVIEW` case carries a human decision;
- [ ] the prompt version recorded in the results matches the prompt version being shipped.

Gate owner: ____________________  Prompt version: ____________________

Server build / commit: ____________________  Date: ____________________

Decision:  [ ] LLM path cleared for GA   [ ] blocked - reasons attached

---

## 7. What this gate cannot tell you

It measures formulation quality on 24 problems written by one author, in English and Malay, in one
domain register (Malaysian logistics, finance, operations). It says nothing about solver quality,
nothing about problems larger than the template limits, and nothing about text shaped unlike these
cases. A PASS here is evidence that the formulation path is sound on the tested ground, not proof
that it is safe on arbitrary customer text - which is why `docs/SPEC.md` section 13 keeps the
residual risk visible and the dry-run endpoint exists for customers to inspect their own IR.
