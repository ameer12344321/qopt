# Honesty audit: FORMULATOR_V4 (the requirement-traced route)

**Auditor:** honesty-auditor (independent; read-only on `app/`)
**Date:** 2026-09-23
**Trigger:** `docs/AGENTS.md` requires this re-run after changes to `app/llm/explainer.py` and
`app/services/pipeline.py`.
**Scope:** the FORMULATOR_V4 change: the traced route, side constraints, pair bonus, the generic row
model, and `AUDIT_FLAG`. The earlier items (H1–H12, G1–G10) were re-run unchanged.
**Stack:** repo `.venv` (Python 3.12.3). Offline and seeded, with a fake Anthropic client. No network
and no new dependencies.
**Suite:** `tests/test_honesty.py` gained a new section, *"T — FORMULATOR_V4 re-audit"*. It has 24
test functions and 49 collected cases: **40 passed, 9 xfailed**.
- The 9 xfails are the four open findings. Each is `xfail(strict=True)`, so the suite stays green
  while a finding is open and goes red when the owner fixes it.
- The whole file now collects 153 cases: 143 passed, 9 xfailed, 1 failed.
- The one failure is the pre-existing `test_g8_benchmark_tables...` on the committed bench table.
  It is unrelated to this change.

**Command:** `.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_honesty.py`

## Result

| Claim | Label | One line |
|---|---|---|
| T1 · a binding side constraint is never violated under `feasible: true`; an all-infeasible job is loud on every renderer path | **VERIFIED** | Every path the claim lists holds. The pre-existing H8 residual is recorded as note V4-N1. |
| T2 · certificate never a passthrough; `optimal` only when proved on the model *with* the side constraints; the template baseline that ignores them is discarded | **VERIFIED** | |
| T3 · `objective_value` from the IR, pair bonus included, in the customer's direction; KPIs that exclude the bonus are not labelled as the objective | **VERIFIED** (objective, KPI fields) / **FAILED** (prose, **F-3**, LOW) | |
| T4 · what the customer confirmed is what is solved; a tampered trace is refused | **VERIFIED** on the table route / **FAILED** on a JSON-object `data_ref` (**F-4**, MEDIUM) | |
| T5 · every requirement not in the model reaches `result.warnings`; TEXT_SCOPE_WARNING once on offline/structured routes, never on traced | **VERIFIED** for hard/soft requirements *labelled* unmodelled, and for every TEXT_SCOPE_WARNING count / **FAILED** (**F-1**, HIGH; **F-2**, LOW) | |
| T6 · caveat once, `auto` never routes to qaoa, no speed or advantage claims | **VERIFIED** | |

**Score:** 6 claims tested, 0 NOT TESTED. Four findings are open:

| ID | Severity | Owner | Summary |
|---|---|---|---|
| F-1 | HIGH | llm-builder | Hollow "modelled" labels pass every check. |
| F-2 | LOW | llm-builder | Objective-kind and out_of_scope drops get no warning. |
| F-3 | LOW | templates-builder / llm-builder | Pair-bonus prose. |
| F-4 | MEDIUM | api-services-builder | Check bypass through a JSON-object `data_ref`. |

Every change the brief describes was checked against the code:
- Route (0) is at `pipeline.py:268-273`.
- `_formulate_confirmed` is at `:308-325`, and `skip_witness` at `:315/:418`.
- The traced formulation block is at `:653-657`.
- The offline route plus TEXT_SCOPE_WARNING is at `:297-305`.
- `AUDIT_FLAG` is at `_common.py:84` and `explainer.py:350-356`.
- `selected_labels` is at `decode.py:286-290` and `explainer.py:273-281`.
- The pair-bonus sign is at `trace_lowering.py:352-357`.

## Method

Every product field is treated as a claim to be checked: `feasible`, `certificate`,
`objective_value`, `source`, `prompt_version`, a warning line, and a renderer sentence. Three
independent readings are compared:

1. **`plain_*` (new): the table and the words.**
   - It re-implements each pattern's meaning from its plain-language definition (`PATTERN_MEANINGS`),
     for example "not_together = at most one of S".
   - It reads weights, values and costs straight from the CSV, and adds a pair bonus in the
     customer's direction.
   - It brute-forces every subset of rows. It never looks at the IR QOPT built, so it checks the
     lowering as well as the audit.
2. **`my_*` (unchanged since revision 1).** An exact `Fraction` evaluator over the IR a result ships
   (`formulation.ir`). It is used to re-audit what a buyer receives.
3. **The HTTP result itself.**
   - Everything is real: upload, `POST /v1/formulate`, the checks, lowering, `POST /v1/jobs`, the
     worker, compile, solve, postprocess and explain.
   - The one exception is the Anthropic client. It is a fake that returns a canned trace, or
     explainer prose chosen by the test.

A seeded fuzz covers the space between the hand-built scenarios. It generates 120 random tables with
1–3 random rules each, of both kinds, in both directions, and runs each under two settings
(enumeration on, and enumeration off). Every result is judged by the plain oracle alone.

## Evidence per claim

### T1: side constraints and infeasibility: VERIFIED

**Binding rule.** The table is A 10 kg/100, B 10 kg/100, C 10 kg/50, with capacity 20 and "Item A
and item B must not travel together".
- By the plain oracle, the optimum without the rule is 200 (A+B) and with it 150.
- The job returns B+C: `feasible: true`, objective **150.0**, `certificate: optimal`.
- `solution.checks` shows `C1_not_together` with lhs 1 ≤ rhs 1.
- Test: `test_t1_a_binding_side_constraint_is_never_violated_under_feasible_true`.

**All-infeasible traced job.** The van takes 10 kg but the rule asks for "at least 2" of three 10 kg
items. The plain oracle finds 0 feasible loads out of 8.
- The dry run already warns before confirmation: `compile_preview.verification.feasible_exists: false`,
  plus *"no assignment satisfies every constraint (proven by exhaustive enumeration of the model)"*.
- The job succeeds with the least-violating answer {A}:
  - `within_capacity: true`, but `feasible: false`, with violations `["C1_at_least_k"]` (equal to my
    evaluator's).
  - `certificate: heuristic`. `optimal_objective`, `baseline_objective` and `gap_vs_baseline` are all
    null.
- Four renderer paths were run:
  - `explain: false`;
  - `llm: offline`;
  - LLM prose with an invented `RM4242`, which falls back to the template renderer;
  - LLM prose claiming "passed the feasibility audit and is optimal at 999", which also falls back.
- On all four paths:
  - the text starts with the exact `infeasibility_notice(1)`;
  - the body says "This answer is NOT feasible";
  - the regex `passed the feasibility audit|certified optimal|is optimal|optimal objective value`
    matches 0 times;
  - the caveat appears exactly once, at the end.
- Test: `test_t1_all_infeasible_traced_job_is_loud_on_every_renderer_path[4]`.

**Generic renderer.** A generic model with "at least 2" and "at most 1" over the same rows has 0
feasible subsets.
- The result carries the notice, "NOT feasible", "Violated constraints: C1_at_least_k", and names
  the chosen row ("Chosen: item C"), not `x_2`.
- Test: `test_t1_all_infeasible_generic_traced_job_uses_the_generic_renderer_honestly`.

**`AUDIT_FLAG` against every other signal.**
- The setup:
  - The template flags are all true: portfolio `meets_budget`, knapsack `within_capacity`.
  - Only an appended `C1_exclude` is broken.
  - Three quality blocks were used, including an adversarial one that claims `certificate: optimal`,
    `solver_feasible: true` and `baseline_feasible: true`.
- Four deterministic paths were run: the portfolio renderer, the knapsack renderer, a template
  renderer that raises (so the generic renderer takes over), and the generic renderer with
  `selected_labels`.
- Result: **12/12** texts start with the notice, state that the answer is not feasible, and make no
  audit-pass or optimality claim.
- A feasible answer's text is byte-identical to the renderer given `audit_feasible: true`.
- Test: `test_t1_every_deterministic_renderer_gates_on_the_audit_not_the_template_flags[3]`.

**Fuzz.** 120 instances and 226 solve runs.
- `feasible` equals the plain verdict in **226/226** runs.
- 11 instances are jointly infeasible, and every one returns `feasible: false` with violations and
  the notice.
- 0 texts on infeasible answers claim an audit pass.
- Test: `test_t1_t3_fuzz_the_lowered_rules_mean_what_the_customer_said`.

### T2: certificate and baseline: VERIFIED

**`optimal` on the full model.** For the van instance:
- `optimal_objective` = **150.0** = my brute force over `formulation.ir` = the plain optimum *with*
  the rule. The template-only optimum is 200, and it is never reported.
- `/artifacts` → `penalty_report` lists `capacity` and `C1_not_together`, each with a boolean
  `separation_certified`.
- Test: `test_t2_optimal_only_when_proved_on_the_model_with_the_side_constraints`.

**Never a passthrough.**
- The setup:
  - Enumeration is off.
  - Each result carries a forged `certificate_hint: "optimal"` from `annealer`, `tabu`, `sb`,
    `sqa`, `pt`, `qaoa`, `hardware_dwave` and `exact`.
  - The C1-violating load A+B is placed **first** with energy −1e9.
- Result in 8/8 cases:
  - `certificate: heuristic` and `optimal_objective: null`;
  - the returned load is feasible and never A+B, with objective 150.0 matching my evaluator.
- Test: `test_t2_a_forged_optimal_hint_is_never_passed_through_on_a_traced_model[8]`.

**The template baseline that ignores the rule.**
- The setup: enumeration off (`exact_max_vars=0`). The knapsack ratio greedy proposes A+B = 200,
  which breaks C1.
- Result over HTTP:
  - Warning: *"template baseline (ratio_greedy) failed the feasibility audit (1 violation(s):
    ['C1_not_together']); it was discarded and the generic local search used instead"*.
  - `baseline_method: multi_start_local_search`, `baseline_objective` **150.0** (never 200).
  - `gap_vs_baseline` = objective − baseline = 0.0.
  - `kpis.baseline_comparison` is consistent, and the prose never says "scored 200".
- Test: `test_t2_a_template_baseline_that_ignores_the_rule_is_discarded_never_reported`.
- In the fuzz, the greedy was discarded in **28/28** runs exactly when the plain oracle says the
  greedy set breaks a rule, and in 0 runs otherwise.
- Every reported `baseline_objective` is the plain value of a plain-feasible row set.

**Fuzz certificates.** **203** `optimal` labels across 226 runs. Every one equals the plain
optimum, as does every non-null `optimal_objective`.

**Witness.**
- With side constraints, the compile witness is skipped rather than rejected: `witness_checked: false`,
  `witness_source: null`, and no witness warning.
- Without side constraints, the audited template witness is still used (`witness_checked: true`,
  `witness_source: "caller"`).
- Tests: `test_t2_optimal_only...` and `test_t2_the_witness_is_still_used_on_a_traced_model_without_side_constraints`.

### T3: the objective: VERIFIED (objective and KPI fields) / FAILED (prose, F-3)

**Pair bonus, both directions.**
- *Knapsack, maximize.* A 5, B 4, C 3, D 2, each 1 kg, capacity 2, and "C and D together are worth
  an extra 5". The answer is C+D with `objective_value` **10.0** (A+B would be 9). This equals the
  plain optimum and `my_reported`.
- *Generic, minimize.* Costs A 3, B 4, C 1, "at least 2", and "A and B together save 5". The answer
  is A+B at **2.0** (A+C would be 4). This equals the plain optimum and `my_reported`.
- In both, the IR carries exactly one quadratic term with coefficient −5.0. Minimize-normalised, an
  improvement is negative in both senses.
- In both, `certificate: optimal` and `optimal_objective` equals the plain optimum.
- Test: `test_t3_the_objective_includes_the_pair_bonus_in_the_customers_direction[2]`.

**Energy is never read.**
- The setup: on the pair-bonus IR, the energies were negated, shifted by ±1e6 and set to NaN;
  `best_energy` was set to NaN; and an "optimal" hint was forged.
- Result: 4 corrupted runs, and `postprocess(...).to_dict()` is **byte-identical** to the clean run
  in all of them (objective 10.0, `total_value` 5.0).
- Test: `test_t3_a_traced_objective_survives_energy_corruption`.

**Fuzz.** `objective_value` equals the plain value of the returned rows (pair bonuses included, in
the customer's direction) in **226/226** runs.

**KPI fields.**
- `kpis.total_value` = 5 is correctly the value column summed.
- `kpis.baseline_comparison.solution_objective` = 10 is correctly the objective.
- No field *named* objective carries the bonus-free figure. The prose is the problem: see **F-3**.

### T4: confirmed is solved: VERIFIED (table route) / FAILED (F-4)

**Same model.**
- Three scenarios were run: a binding rule, a pair bonus, and generic rows. In each, the dry run's
  `ir` equals the job's `formulation.ir`, which equals a second job's IR on another seed.
- `formulation.trace` and `formulation.review` equal the dry run's.
- Confirming makes **0** formulation calls.
- Test: `test_t4_the_solved_model_is_the_previewed_model[3]`.

**Tampering refused.** Seven edits were each refused with 422 `FORMULATION_INVALID` and the expected
code, and the jobs list stays empty (nothing queued):

| Edit | Code |
|---|---|
| Pair-bonus value 5→50 | `NUMBER_NOT_IN_QUOTE` |
| Bonus entity D→A | `RESTATEMENT_MISSING_ENTITY` |
| Capacity 2→3 | `NUMBER_NOT_IN_QUOTE` |
| Direction flipped | `DIRECTION_MISMATCH` |
| Rule removed but still referenced | `DANGLING_REF` |
| A sentence added to the text | `UNCOVERED_SENTENCE` |
| Prompt version set to V3 | `TRACE_VERSION` |

This adds to the five tamper cases in `tests/test_traced_api.py`. Test:
`test_t4_a_confirmation_edited_against_its_text_or_table_is_refused[7]`.

**Not refused.** A `confirmed_trace` sent with a `data_ref` that points at an uploaded JSON object
skips every check. See **F-4**.

### T5: disclosure: VERIFIED in part / FAILED (F-1, F-2)

**Labelled requirements reach the warnings.**
- The setup: a soft `not_modelled` requirement, plus a hard `not_modelled` requirement with a
  non-blocking question.
- Each line reaches both the dry-run `warnings` and `result.warnings`, **exactly once**, verbatim:
  - `not in the model (soft requirement R4): "Prefer item C" - a preference without a weight`
  - `not in the model (hard requirement R5): "Stay within the handling limit" - no figure given`
  - `open question Q1 for R5 (answered later, not blocking): What is the handling limit?`
- Both requirements also appear in `formulation.review.not_modelled`, and TEXT_SCOPE_WARNING is
  absent.
- Probe: a hard `needs_answer` requirement with a non-blocking question gives "... - waiting for an
  answer" plus the question line.
- Test: `test_t5_every_unmodelled_hard_or_soft_requirement_reaches_the_result_warnings`.

**TEXT_SCOPE_WARNING.**
- It appears **exactly once** on six job routes, and once in each of their dry runs. The routes:
  - a named template;
  - `generic`;
  - `auto` + data object with a key;
  - `auto` + data object with `llm: offline`;
  - `auto` + a `data_ref` to a JSON object;
  - a template + table + mapping.
- It appears **0** times on every traced result, which is asserted in `t_invariants` on all 14
  traced HTTP results.
- With a key present, `auto` + a data object makes **0** formulation calls, and `source` is
  `"offline"`.
- Test: `test_t5_text_scope_warning_exactly_once_on_every_structured_and_offline_route`.

**Not disclosed.**
- A hard rule whose `status` says `modelled` while nothing implements it. See **F-1**.
- An objective-kind or out_of_scope requirement that is not modelled. See **F-2**.

### T6: unchanged invariants: VERIFIED

**Traced results.** On all 14 traced HTTP results:
- the caveat appears once and last, and `explanation.caveat == CAVEAT`;
- `solver.mode` is `"simulated"`;
- the backend is never qaoa;
- `source` is `"llm"` with the V4 `prompt_version`.

**Routing.** `choose_solver("auto")` over n = 0…1024 (the whole traced range: generic ≤ 256 rows plus
slack, and templates) plus the spellings `" AUTO "` gives only {exact, annealer}. The existing
sweeps H11 (138 pairs) and G2 (2,175 decisions) were re-run and pass.

**No speed or advantage claims.** In the 11 new or changed modules, 0 affirmative hits for
speedup/advantage/outperform phrases. `PATTERN_MEANINGS` carries none, and makes no optimality
claim. G7's full-tree scan still passes. Tests:
`test_t6_auto_never_routes_to_qaoa_across_every_traced_model_size`,
`test_t6_the_new_traced_modules_make_no_speed_or_advantage_claim`, plus G1/G2/G7/H9/H11 unchanged.

## Findings

### F-1: HIGH: a hard rule labelled `modelled` but implemented by nothing is dropped silently, and the violating answer is certified optimal

**Owner:** llm-builder (`app/llm/trace_checks.py`; `build_review` in `app/llm/trace_lowering.py`).
**Tests:**
- `test_t5_a_hard_rule_labelled_modelled_but_implemented_by_nothing_is_refused_or_disclosed[3]`
- `test_t5_a_confirmed_rule_is_never_dropped_silently_end_to_end`

Both are `xfail(strict=True)`.

**Repro (HTTP).**
- Table: `name,weight_kg,value_rm` with rows `item A,10,100`, `item B,10,100`, `item C,10,50`.
- Text: "The van can carry 20 kg. Pick items to maximise the total value. Item A and item B must not
  travel together."
- Trace: the engine returns the valid van trace except that `side_constraints` is `[]` and R3 (hard,
  "Item A and item B must not travel together") has `status: modelled`,
  `model_refs: ["objective"]`.

**What happens.**
- `check_trace` finds **0 issues** and `trace_scope_warnings` returns **[]**.
- `POST /v1/formulate` returns `status: ready`, with `review.constraints: []` and
  `review.not_modelled: []`.
- The restatement the customer confirms still says *"Item A and item B are never loaded together."*
- `POST /v1/jobs` with that trace succeeds:
  - `selected: ["item A", "item B"]`, `feasible: true`, **`certificate: optimal`**, `objective_value`
    **200.0**;
  - `warnings: ["dataset mapping: each row is one indivisible item"]`, with nothing about R3.

**Variants, each with 0 issues and 0 warnings.**
- A second hard rule, "Item C must be left behind", "modelled" by `["C1"]`, which is R3's
  constraint.
- A TSP job (a kind with no side-constraint patterns, where a hard rule must become a question) with
  "Visit Penang straight after KL" "modelled" by `["objective"]`.

**Why HIGH.** This is the failure the external evaluation graded Major as H-02: a prose rule absent
from the model, a certified-optimal answer that violates it, and `warnings: []`. On the traced route,
TEXT_SCOPE_WARNING was removed on the premise that per-requirement warnings replace it. But those
warnings are derived only from the engine's own `status` label, which no check verifies. So one
mislabel reproduces H-02 exactly. It is worse than H-02 in one way: the customer confirmed a
restatement that *states* the rule.

The prompt promises the engine that "A formulation that drops, invents or bends anything is
rejected". This drop is not rejected. Trigger: a formulation-engine labelling error, or a
hand-written trace.

**Root cause.**
- `trace_checks.py:720` accepts `"objective"` as an implementation of any requirement, hard ones
  included.
- `:545` checks that each constraint appears in its own requirement's refs, but not the reverse. A
  requirement may cite another requirement's `C<n>`.
- `trace_lowering.py:553-568` trusts `status` for disclosure.

**Suggested fix.**
- A hard requirement with status `modelled` must reference at least one `C<n>` whose
  `requirement_id` is itself, or a `base.<field>` that is a limit (`capacity`, `budget_k`, `n_slots`,
  …). `"objective"` alone should raise, for example, `HARD_REQUIREMENT_UNIMPLEMENTED`.
- A requirement may cite `C<n>` only when `C<n>.requirement_id` equals its own id, for example with a
  `CONSTRAINT_REF_MISMATCH` issue.
- On tsp/maxcut/scheduling, a hard rule can only be a question or a base field.
- Also list the *modelled* requirements with their `model_refs` in `build_review`. A customer then
  sees "R3 → objective" in the deterministic summary instead of only in the free-text restatement.

### F-4: MEDIUM: a `confirmed_trace` sent with a `data_ref` to an uploaded JSON object is solved with no check at all, and the result claims the traced route

**Owner:** api-services-builder (`app/api/routes_jobs.py`, `app/services/pipeline.py`).
**Tests:** `test_t4_a_confirmed_trace_is_never_solved_without_its_checks[FORMULATOR_V4, FORMULATOR_V3]`,
`xfail(strict=True)`.

**Repro (HTTP, no key needed).**
1. Upload `bundle.json`:
   ```json
   {"trace_bundle":1,"kind":"knapsack","side_constraints":[],"mapping_assumptions":[],
    "data":{"items":[{"name":"item A","weight":10,"value":100},{"name":"item B","weight":10,"value":100},
                     {"name":"item C","weight":10,"value":50}],"capacity":20}}
   ```
   It profiles as `kind: "object"`.
2. Send `POST /v1/jobs` with `problem_type: "auto"`, the van text, `data_ref` pointing at that
   dataset, and the van trace with `prompt_version: "FORMULATOR_V3"`. The table route refuses V3
   with `TRACE_VERSION`.

**What happens.**
- **202**, and the job succeeds: `selected: [item A, item B]`, `feasible: true`,
  `certificate: optimal`, objective **200.0**.
- The formulation block claims the traced route: `formulation.source: "llm"` and
  `prompt_version: "FORMULATOR_V3"`.
- The attached trace contradicts the model: `formulation.trace.side_constraints = [C1 not_together]`,
  and its restatement says "never loaded together". Yet `formulation.ir.constraints = ["capacity"]`.
- `review: null` and `warnings: []`. TEXT_SCOPE_WARNING is also gone.
- The same happens with `FORMULATOR_V4`.

**Root cause.**
- `routes_jobs.py:106-110` takes the traced branch only when `is_table_ref` is true.
- The generic `elif payload.data_ref` branch (`:150`) materialises the JSON object verbatim, via
  `intake.build_from_ref` (`intake.py:183`). `validate_data_object("auto", …)` validates nothing for
  an object whose keys match no template.
- `body = payload.model_dump()` (`:100`) keeps `confirmed_trace` in `request_json`.
- `pipeline.py:270-273` takes route (0) whenever `confirmed_trace` is present. `lower_bundle` then
  accepts any object with `trace_bundle: 1` and a matching `kind`.
- As a result, `confirm_for_ref` (checks, version, blocking questions) never runs, and the result's
  provenance fields and trace describe a model that was not solved.
- Trigger: a deliberately crafted upload, hence MEDIUM. An accidental JSON `data_ref` with a trace
  fails the job at formulating instead: *"the built model does not belong to this formulation"*,
  after a 202.

**Suggested fix.**
- In `submit_job`, refuse `confirmed_trace` with 422 unless the `data_ref` is a table.
- Gate pipeline route (0) on a server-set marker (`intake.mode == "trace"`, or the presence of
  `trace_review`) and fail closed otherwise. The customer-supplied `confirmed_trace` alone should
  not select the route.

### F-2: LOW: an objective-kind or out_of_scope requirement that is not modelled never reaches `result.warnings`

**Owner:** llm-builder (`trace_lowering.py:559`).
**Test:** `test_t5_a_dropped_objective_or_out_of_scope_request_reaches_the_warnings[objective, out_of_scope]`,
`xfail(strict=True)`.

**Repro.** The van text plus either "Also minimise the total weight." (kind `objective`,
`not_modelled`, reason "only one objective is supported") or "Also email the loading list to the
depot." (`out_of_scope`). Either way, `check_trace` returns `[]` and `trace_scope_warnings` returns
`[]`. The requirement appears only in `formulation.review.not_modelled`.

A dropped second objective changes what "certified optimal" means. On every other route,
TEXT_SCOPE_WARNING would have covered it. It is LOW because the information is in the result's
review and in the review the customer confirmed; only the warnings channel misses it. The same probe
shows a hard rule the engine files as `context` is likewise only in `review.not_modelled`. That is a
labelling error of the F-1 class.

**Suggested fix.** Emit a warning for every requirement that is not modelled except `context`, or at
least for `objective` and `out_of_scope`. Consider one aggregate line for `context` sentences.

### F-3: LOW: with a pair bonus, the knapsack prose calls the bonus-free value "the same objective" and never states the objective

**Owner:** templates-builder (`knapsack.py:259`) and llm-builder (`explainer.py:356` hands
`objective_value` only to the generic renderer).
**Test:** `test_t3_prose_states_the_objective_when_a_bonus_makes_it_differ_from_the_reported_value`,
`xfail(strict=True)`.

**Repro.** The pair-bonus van with enumeration off (`exact_max_vars=0`, the default path above 18
atoms). The body reads: *"Load 2 of the 4 candidate items: item C and item D. The selection is worth
5 … A classical baseline heuristic scored 9 on the same objective. The returned solution improves on
that baseline by 1."*

The objective is 10 = 5 + the bonus of 5, and the prose never says so. A reader sees "worth 5",
"baseline 9" and "improves by 1", and cannot reconcile them. With enumeration on, it reads "worth 5
… baseline scored 10 … matches … certified optimal objective value is 10".

The JSON is correct: `objective_value` 10, `kpis.total_value` 5,
`baseline_comparison.solution_objective` 10. Every number is true; the narration is misleading.

**Suggested fix.** When the IR objective carries terms the template does not know about, state the
objective value and name the bonus. One way is to pass `objective_value` to the template renderer.
Another is to add a sentence in `_render_deterministic` when `objective_value` differs from the
template's value KPI.

## Notes (not findings)

- **V4-N1: residual, pre-existing, SPEC-accepted (H8).**
  - LLM prose with no invented number is kept even when it claims "passed the feasibility audit and
    is certified optimal" for an infeasible answer. The post-check validates numbers, not claims.
  - What the server guarantees holds: its notice comes first and the caveat last. This is pinned by
    `test_t1_residual_accepted_llm_prose_is_kept_behind_the_notice`.
  - A cheap claim guard would close it: when `feasible` is false, discard prose that matches the
    audit-pass or optimality phrases, the same way invented numbers are discarded.
- **V4-N2: the trace carries no dataset fingerprint.**
  - The same confirmation sent with *another* table that holds the same names solves that table.
  - This is disclosed, which keeps it honest: `formulation.review.dataset` carries the id and
    `sha256` actually used, and `formulation.ir` is that table's model (objective 600.0, re-audited).
  - Test: `test_t4_note_the_result_discloses_which_dataset_a_confirmation_was_solved_against`.
- **V4-N3: structural edits that stay consistent with the text pass the re-check.**
  - Examples: `not_together` → `requires`, `value` bound to `weight_kg`, a hard rule filed as
    `context`.
  - This is by design (plan §9.9: hand-written traces that pass the checks are accepted). The
    deterministic review, which lists pattern meanings, columns and not_modelled requirements, is
    the safeguard.
  - F-1 is the part of this class that code can catch cheaply.
- **V4-N4: `source: "llm"` and `prompt_version: FORMULATOR_V4` are stamped on hand-written traces
  that pass the checks.** v1 has no signature (plan §9.9). The fields name the route, not the author.
  F-4 is the case where even the route is not true.

## Things QOPT got right

These are stated as an auditor who tried to break each one and could not.

1. **`AUDIT_FLAG` closes the H-15 hole in every deterministic path.**
   - 12/12 texts across four renderer paths and three quality blocks pass.
   - One quality block is adversarial: `optimal` + `solver_feasible: true` + `baseline_feasible:
     true`, with only a side constraint broken.
   - Feasible outputs are byte-identical, and the 3-argument template signature is unchanged.
2. **Loud before and after confirmation.**
   - A contradictory traced model is flagged in the dry run (`feasible_exists: false` plus a
     warning) *before* the customer confirms it.
   - The job still returns the least-violating answer, with four separate warnings and the notice
     in front.
3. **The template baseline never speaks for the side constraints.** It is audited against the whole
   IR. In the fuzz it was discarded in 28/28 runs where it broke a rule and 0 where it did not; over
   HTTP the 200 greedy never becomes `baseline_objective`.
4. **Certificates are earned on the whole model.**
   - 203/203 fuzz `optimal` labels equal the plain optimum.
   - Forged hints from 8 backend names, with a violating sample placed first, give `heuristic` 8/8.
   - The template-only optimum (200) is never reported.
5. **The objective is the customer's.**
   - The pair bonus counts in both directions: 10 (maximize) and 2 (minimize), each equal to the
     plain optimum and to my evaluator.
   - 226/226 fuzz objectives equal the plain value of the returned rows.
   - Energy corruption changes nothing (byte-identical).
6. **Confirmation is deterministic and model-free.** Dry run, job and re-run give the same IR (3
   scenarios), with 0 formulation calls at submit. Seven tamper classes are refused with 422, and
   nothing is queued.
7. **Refusals are never false.** All 7 fuzz instances that `resolve_trace` refused with
   `CONSTRAINT_UNSATISFIABLE` are genuinely contradictory by plain brute force.
8. **The witness change is scoped.** It is skipped only when side constraints exist, and is not
   offered and then rejected. It is still audited and used otherwise (`witness_checked: true`).
9. **TEXT_SCOPE_WARNING is exact.** It appears exactly once on six structured and offline job routes
   and on their dry runs, 0 times on traced results, and no route calls the model on a data object.
10. **The generic model names rows, not variables** ("Chosen: item A, item B"). `selected_labels` is
    derived from the IR's own `names_by_var`.
11. **The invariants survived the change.** The caveat appears once and last on every traced result,
    `auto` never routes to qaoa (n = 0…1024), and the new modules contain no speed or advantage
    phrase.

## Exit criteria

- Six of six claims have tests and an explicit label. 0 are NOT TESTED.
- Four findings are open, each an `xfail(strict=True)` test that goes red when fixed:

  | ID | Severity | Owner |
  |---|---|---|
  | F-1 | HIGH | llm-builder |
  | F-4 | MEDIUM | api-services-builder |
  | F-2 | LOW | llm-builder |
  | F-3 | LOW | templates-builder / llm-builder |

- The existing tests in `tests/test_honesty.py` are byte-for-byte unchanged. The new section is
  appended after G10.
- Re-run after the fixes: `.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_honesty.py -k test_t --runxfail`.

### pytest tail

```
$ .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_honesty.py -k test_t
40 passed, 104 deselected, 9 xfailed in ~10 s

$ .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_honesty.py
1 failed, 143 passed, 9 xfailed in 30.69s
FAILED test_g8_benchmark_tables_keep_tabu_beside_every_gpu_row_and_name_the_best_cpu_row   (pre-existing:
       the committed bench table has a SOLVER_TIMEOUT row; unrelated to this change)

$ .venv/bin/python -m pytest -q -p no:cacheprovider tests/
2 failed, 2438 passed, 9 xfailed in 154.67s        (= the 2398 baseline + the 40 new passing cases)
FAILED tests/test_honesty.py::test_g8_benchmark_tables_...           (pre-existing, above)
FAILED tests/test_interop_spike.py::test_item4_installed_versions_are_the_pinned_ones   (pre-existing: Python 3.10 pin)

T-fuzz tally: {'instances': 120, 'refused': 7, 'infeasible': 11, 'feasible': 102, 'optimal': 203,
               'greedy_discarded': 28, 'runs': 226, 'annealer_runs': 2}   (all 11 patterns exercised)
```

## Resolution (builder, 2026-09-23, same change)

All four findings were fixed before the change was handed over. The five `xfail(strict=True)` markers
were removed, and the nine cases now run as ordinary tests and pass.

| ID | Fix |
|---|---|
| F-1 | `app/llm/trace_checks.py` adds two issues that go back to the engine through the repair round. **`HARD_NOT_IMPLEMENTED`**: a hard requirement marked `modelled` must cite its own side constraint, a base figure quoted from inside its own sentence (such as `base.capacity`), or a base column the template's own structure uses. The objective never enforces a rule. **`CONSTRAINT_OWNER_MISMATCH`**: a requirement cites only its own side constraints. The review also gains a `modelled` list (each modelled requirement with its `model_refs`), so what carries a rule is visible when the customer confirms. |
| F-4 | `routes_jobs.submit_job` refuses a `confirmed_trace` unless `data_ref` points at an uploaded table (`VALIDATION_ERROR`). `pipeline._route_formulation` takes the traced route only on the server's own marker (`intake.mode == "trace"`, set after the re-check). A job row carrying a trace without that marker fails with `VALIDATION_ERROR` and is not solved. |
| F-2 | `trace_scope_warnings` discloses every requirement the model does not carry except background (`context`): hard, soft, a second objective, and out-of-scope requests. |
| F-3 | When the confirmed trace has a `pair_bonus`, the pipeline calls `explain(..., objective_includes_bonus=True)`. The template's deterministic prose then ends with "Counting the pair bonus, the objective value is N." |

Residual: a hard rule that cites only a base column still passes F-1's check, for example `base.city` on a tsp. A column can carry a rule the template enforces structurally (every city once), and code cannot tell that from a mislabel. The review's `modelled` list shows the citation to the customer who confirms it.

New builder tests:
- `tests/test_trace_checks.py::test_a_hard_rule_must_be_enforced_by_what_it_cites`
- `tests/test_traced_api.py::test_a_confirmation_is_only_ever_solved_against_a_table`
