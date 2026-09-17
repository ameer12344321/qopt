# Honesty audit — the QOPT trust layer


> **Superseded on one point (2026-09-08): plans/tiers were removed.** This report is a dated
> record and its findings are kept verbatim. Since it was written, the tier table, `TierLimits`,
> `Settings.tier()`, `deps.tier_of()`, the `tenants.tier` column, `SolverBackend.tier_required`
> and the `tier_required` catalog field were deleted: every API key now gets every solver,
> template, the LLM path and the artifacts endpoint, and the only limits left are the
> deployment-wide guards in `docs/SPEC.md` § 8.3. Wherever this report verifies per-plan
> behaviour, read it as history, not as the current contract.

**Auditor:** honesty-auditor (independent; read-only on `app/`)
**Date:** 2026-09-03 · **Stack:** Python 3.10.8, offline, seeded, no network, no new dependencies
**Suite:** `tests/test_honesty.py` — 38 test functions, 77 collected, **77 passed / 0 failed** in ~9 s
**Revision 2 (2026-09-03, re-audit):** H10-2 and H3-2 were fixed by their owners and independently
re-verified below; both are now VERIFIED (fixed). No open findings remain.
**Revision 3 (2026-09-07, GPU solver re-audit):** see the dated section at the end — 22 items (12
re-verified + 10 new), 21 VERIFIED, **1 LOW open (G7-1)**; the suite is now 97 collected, 96 passed, 1 xfailed.
**Command:** `python -m pytest -q tests/test_honesty.py` from `C:\Users\MIMOS PROJECT\QOPT`

## Method (why these numbers can be trusted)

Every vendor claim — a `certificate` field, a `feasible: true`, a `certificate_hint`, a "verified" log
line — is treated as a **hypothesis**. Nothing in this suite trusts `app/postprocess` or `app/compiler`
arithmetic to check `app/postprocess`.

`tests/test_honesty.py` carries its own exact IR evaluator, written from the SPEC § 4.1 / § 6.2 and
QUBO_CORRECTNESS Phase-1 text alone (`q`, `my_objective`, `my_reported`, `my_violations`,
`my_feasible`, `my_ranking_key`, `my_enumerate`). It is `Fraction`-exact, applies the documented
decimal-snapping rule independently (`Fraction(x).limit_denominator(10**6)` accepted only when it
renders back to the identical float), evaluates **only the original IR constraints**, and brute-forces
all 2ⁿ assignments for the certificate checks. The product's numbers are compared against it, not the
other way round.

The five template toys used are small enough (≤ 12 IR variables) that the auditor's brute force is a
complete oracle: knapsack 4 vars, portfolio 4, TSP 9, maxcut 5, scheduling 8.

---

## Findings table

| ID | Checklist item | Severity | Label | Repro (test id) | Numbers |
|---|---|---|---|---|---|
| H1 | `certificate == "optimal"` only by rule (a) or (b); hint never passed through | — | **VERIFIED** | `test_h1_hint_optimal_with_infeasible_ground_state_is_heuristic`, `test_h1_uncertified_penalty_compile_is_heuristic_stub_and_real`, `test_h1_every_optimal_certificate_is_confirmed_by_my_brute_force[5 templates]`, `test_h1_certificate_never_optimal_when_the_returned_answer_is_infeasible` | Hint `"optimal"` + certified compile + `exact` backend + infeasible ground state (weight 9 > cap 5, energy −12 vs −7) → `heuristic`. Real uncertified compile (weights π, e, √2; integer scale 4 503 599 627 370 496 > cap 1 000 000 000 → `separation_certified: false`), `ExactBackend` hint `"optimal"` → `heuristic`, objective 5.0 = brute-force optimum. Every `"optimal"` emitted across 5 templates equals the auditor's brute-force optimum. |
| H2 | Repairs re-pass the FULL audit | — | **VERIFIED** | `test_h2_one_hot_repair_that_breaks_linear_le_is_rejected`, `test_h2_repair_success_flag_equals_my_full_audit_fuzz`, `test_h2_postprocess_repaired_solution_is_feasible_by_my_audit_on_real_compile` | Hand-built `one_hot{a,b,c}` + `a+b ≤ 0`: the one_hot repair keeps `a` (logged `one_hot_keep_best`, kept=`a`) which breaks `cap`; the verdict comes from the final full audit, not that step. Fuzz: **150** seeded instances (seed 20260903), `RepairOutcome.success == my_feasible` in 150/150; **89 accepted, 61 rejected** — both branches exercised. `RepairOutcome.objective == my_objective` in all 150. |
| H3 | Baseline gate: an infeasible baseline is never swapped in | — | **VERIFIED** (H3-2 fixed, re-verified) | `test_h3_infeasible_template_baseline_is_never_swapped_in`, `test_h3_generic_search_and_enumeration_are_gated_by_the_final_audit`, `test_h3_pipeline_infeasible_template_baseline_never_reaches_the_customer` | Monkeypatched template baseline returns `{a,b,c}` (weight 9 > 5): discarded with the warning naming `cheating_greedy`, generic search takes over; returned answer feasible by the auditor's audit. Monkeypatched `generic_multistart` → infeasible: `baseline_feasible: false`, `baseline_objective: null`, `gap_vs_baseline: null`, no swap. Monkeypatched `enumerate_ir_space` → infeasible "optimum" (obj −12): `optimal_objective` cleared to `null`, certificate `heuristic`. End to end on the 8-item demo (all-ones baseline, weight 197 vs capacity 100): job **succeeds**, objective 2080.0, `certificate: optimal`, warning names the rejected witness, `witness_checked: false`. |
| H4 | Objective from the IR, never energy / scale / offset | — | **VERIFIED** | `test_h4_reported_numbers_survive_energy_scale_and_offset_corruption[knapsack, portfolio, tsp]`, `test_h4_objective_matches_my_evaluator_for_every_decoded_sample` | Per template, 4 energy corruptions (×−1, +1e6, −1e6, NaN) plus `best_energy = NaN`, `certificate_hint = "optimal"`, `norm_scale = −12345.678`, `offset = 9.5e6`, `norm_scale_exact = −1/7`, `offset_exact = 10⁹` → the whole `to_dict()` (solution, objective_value, kpis, quality, warnings) is **byte-identical** to the clean run: 12 corrupted runs, 0 differing numbers. Every decoded sample's `objective`/`feasible`/`n_violations` equals the auditor's. |
| H5 | Slack bits cannot mask or fake a violation | — | **VERIFIED** | `test_h5_slack_bits_never_mask_or_fake_a_violation` | Knapsack toy compiles to **3 slack bits**, slack range [0, 5]. **15** hand-built samples: feasible assignment (weight 5) × every slack value 0…5 → feasible in all 6; infeasible assignment (weight 9) × every slack value 0…5, plus all-slack-on and all-slack-off → infeasible in all 8; all slack bits flipped on the feasible sample → still feasible. Violation rows equal the auditor's `{label, lhs, rhs, slack}` exactly. |
| H6 | Original-sense reporting; `gap_vs_baseline` sign invariant | — | **VERIFIED** | `test_h6_maximize_portfolio_reports_positive_original_sense_numbers`, `test_h6_gap_positive_iff_solver_beat_the_baseline[maximize, minimize]`, `test_h6_optimal_objective_is_renegated_for_maximize_and_untouched_for_minimize` | Portfolio (maximize, `original_sense` preserved): `objective_value = 0.145 > 0`, `expected_return = 0.18`, `optimal_objective = 0.145` (IR-internal optimum is −0.145 — re-negated at the boundary), `gap_vs_baseline = 0.0`, holdings `[Alpha Fund, Delta Fund]`. Gap sign: solver 7 vs baseline 5 (maximize) and solver 7 vs baseline 9 (minimize) both give `gap = +2.0`; the reverse case swaps the baseline in at `gap = 0.0` — never a negative gap presented as a win. |
| H7 | Feasible-first over energy; infeasible ranking never by energy | — | **VERIFIED** | `test_h7_lower_energy_infeasible_sample_never_beats_a_feasible_one`, `test_h7_infeasible_ranking_is_count_then_magnitude_then_objective_never_energy` | Infeasible sample at energy **−1e9** vs feasible at **+1e9** (a 2e9 gap in the wrong direction): the solver candidate is the feasible one, `solver_feasible: true`; with the baseline suppressed the feasible sample is the returned answer. All-infeasible instance, all 8 states submitted with energies assigned in **reverse** rank order (−100 … −93): the winner is the unique `(count, magnitude, objective)` minimum, and the pick is invariant under 5 random energy permutations. |
| H8 | Never empty-handed, never silent; notice **prepended** by server code | — | **VERIFIED** | `test_h8_all_infeasible_still_answers_with_violations_and_the_server_notice`, `test_h8_api_all_infeasible_job_succeeds_with_the_exact_notice[explain-false, llm-offline, offline-mode-default]`, `test_h8_api_llm_mode_prose_denying_infeasibility_still_gets_the_notice` | Jointly contradictory model (`x1+x2 ≥ 2` and `x1+x2 ≤ 1`; 0 feasible states of 8) **succeeds** over HTTP with `feasible: false`, 1 violation row matching the auditor's, warnings naming the contradiction. `explanation.text` starts with the exact `infeasibility_notice(1)` string in all three offline modes **and** in LLM mode where the model's prose claims "every constraint is satisfied" — the false claim survives (the post-check validates numbers, not claims) but the server-authored notice is prepended in front of it. |
| H9 | Simulation caveat appended by server code, every mode, unremovable | — | **VERIFIED** | `test_h9_caveat_appended_by_code_and_cannot_be_removed_by_the_explainer`, `test_h9_api_offline_every_mode_ends_with_the_caveat[3 modes]`, `test_h9_api_llm_mode_prose_without_caveat_still_ends_with_it` | 6 explainer paths (template, template-with-renderer, LLM-without-caveat, LLM asserting *"Computed on real quantum hardware; no caveat applies"*, LLM raising, LLM empty): every one ends with `CAVEAT`, exactly **1** occurrence, `outcome.caveat == CAVEAT`. Over HTTP: 3 offline modes + LLM mode (fake SDK confirmed called, `generated_by: "claude"`, usage 11 in / 7 out) + free tier (LLM gated off) all end with the caveat; `solver.mode == "simulated"`. |
| H10 | Numeral post-check | — | **VERIFIED** (H10-2 fixed, re-verified) | `test_h10_invented_number_discards_prose_and_uses_the_template_renderer_with_a_warning`, `test_h10_payload_numbers_rendered_at_0_to_4_decimals_are_accepted[5 cases]`, `test_h10_five_decimals_and_invented_percentages_are_rejected`, `test_h10_api_llm_invented_number_falls_back_to_the_template_renderer`, `test_h10_letter_adjacent_invented_numbers_are_flagged`, `test_h10_identifiers_and_dates_are_not_figures[9 cases]`, `test_h10_payload_numbers_glued_to_units_or_currency_are_accepted[11 cases]`, `test_h10_real_renderer_prose_is_never_discarded[5 templates]`, `test_h10_currency_glued_invented_number_is_discarded_end_to_end` | Invented `999` → prose discarded, template renderer used, warning names the token; over HTTP an invented `4242` never appears in `explanation.text`, `generated_by` falls back to `"template"`, and the discarded call is **still metered** (7 output tokens). Accepted: `83`, `83.3`, `83.33`, `83.333`, `83.3333` for payload `83.333333`; thousands separators, `+`/`−`, `%`, ordinals, trailing zeros. Rejected: `83.33333` (5 dp), `12%`, `84%`. **H10-2 (fixed):** `RM999`→`['999']`, `5kg`→`['5']`, `RM4242`→`['4242']`, `30s`→`['30']`, `$1,200`→`['1,200']`, `1e6`→`['1e6']`, `2.5e-3`→`['2.5e-3']`; while `x_0_1`, `x_12`, `__slack_capacity_2`, `FORMULATOR_V1`, `claude-opus-5`, `2026-09-03`, `2026-09-03T10:30:00`, `slot_3` → `[]`, and payload figures glued to units/currency (`RM650`, `25kg`, `100kg`, `25%`, `$650`, `RM650.00`) → `[]`. **0 false positives** across 20 real renderer-prose/payload pairs. |
| H11 | `auto` never yields `qaoa`; hints from qaoa/annealer never passed through | — | **VERIFIED** | `test_h11_auto_never_yields_qaoa_for_any_n_and_tier`, `test_h11_certificate_hint_from_non_exact_backends_is_never_passed_through[qaoa, annealer, hardware_dwave]`, `test_h11_real_annealer_result_with_forged_hint_is_heuristic` | **138** (tier, n) pairs across all 3 tiers and n ∈ {0…39} ∪ {18,19,24,25,100,199,200,201,1999,2000,2001,9999,10000}: every `auto` result is `exact` (n ≤ 18) or `annealer` (n > 18), never `qaoa`. Boundary moves with a custom exact cap (3) and still never reaches qaoa. `" AUTO "` and `None` normalise identically. Forged `certificate_hint: "optimal"` from `qaoa` / `annealer` / `hardware_dwave` on a certified compile → `heuristic`; a real seeded annealer run with a forged hint → `heuristic`. |
| H12 | Result + `/artifacts` let a skeptical buyer re-audit | — | **VERIFIED** | `test_h12_result_and_artifacts_let_a_buyer_reaudit_the_claim`, `test_h12_free_tier_result_still_carries_ir_audit_and_certificate` | `formulation.ir` is byte-equal to the freshly built, validated IR; the auditor re-audits `solution.assignments` against it and reproduces `feasible`, `violations`, `objective_value` and (for `optimal`) the brute-force optimum. `/artifacts` (pro) returns `penalty_report` with a boolean `separation_certified` **per constraint** (plus `M`, `method`, `scale_d`, `margin`, `slack_bits`), `verification` (incl. `separation_certified`, `constraints_certified`, `ground_state_optimal`, `feasible_exists`, `float_cast_bound`, `witness_checked`), the `variable_map`, and `samples_top` with raw bits/energies — each of which decodes and re-audits. Free tier: full IR + audit + certificate in the result; `/artifacts` is a **403 `FORBIDDEN_TIER` with an upgrade hint**, not a silent omission. |

**Score: 12/12 checklist items tested. 12 VERIFIED. 0 FAILED. 0 NOT TESTED. No high- or
medium-severity honesty defect found; both LOW findings raised in revision 1 (H10-2, H3-2) were fixed
by their owners and independently re-verified in revision 2.**

---

## Closed findings (raised in revision 1, fixed and re-verified in revision 2)

### H10-2 — LOW — number tokens glued to letters bypassed the numeral post-check — **VERIFIED (fixed)**
**Owner:** llm-builder · **Fixed in:** `app/llm/explainer.py` (`_NUM_TOKEN`, new `_iter_number_tokens`)
**Tests:** `test_h10_letter_adjacent_invented_numbers_are_flagged`,
`test_h10_identifiers_and_dates_are_not_figures[9]`,
`test_h10_payload_numbers_glued_to_units_or_currency_are_accepted[11]`,
`test_h10_real_renderer_prose_is_never_discarded[5]`,
`test_h10_currency_glued_invented_number_is_discarded_end_to_end` — the `xfail(strict=True)` marker is
**removed**; the test now asserts the fixed behaviour directly.

*Was:* the letter-adjacency lookarounds (`(?<![A-Za-z0-9_.])` / `(?![A-Za-z0-9_])`) protected `x_0_1`
but also meant `RM999`, `5kg` and `1e6` were never extracted, so an invented figure written in the
register a business explanation actually uses passed unchecked.

*Now:* the lookarounds are gone, scientific notation is matched, and `_iter_number_tokens` exempts a
match only when it is genuinely part of an identifier (surrounding `[A-Za-z0-9_]` run contains `_`, or
the digit core is joined to a word by `-`/`.`, or it overlaps an ISO date/timestamp).

Re-verified independently against a payload holding only
`{0.22, 0.17, 0.135, 83.333333, 1245.0, 3}` — none of 999/5/1/6/4242/30/1200 is a rendering of any of
them:

| direction | input | result |
|---|---|---|
| **flag invented** (was the hole) | `costs RM999` · `weighs 5kg` · `invoice RM4242 settled` · `runs in 30s` · `$1,200 saved` · `12kg and 44kg` | `['999']` · `['5']` · `['4242']` · `['30']` · `['1,200']` · `['12','44']` |
| **flag scientific** (never a 0–4 dp rendering) | `about 1e6 units` · `grew 2.5e-3` | `['1e6']` · `['2.5e-3']` |
| **never flag identifiers/labels** | `x_0_1` · `x_12` · `__slack_capacity_2` · `FORMULATOR_V1` · `claude-opus-5` · `slot_3 and task_10` · `2026-09-03` · `2026-09-03T10:30:00` | all `[]` |
| **never flag payload figures glued to units/currency** (payload 650/25/100) | `RM650` · `25kg` · `100kg capacity` · `25% utilised` · `$650` · `650kg` · `uses 25.00kg` · `RM650.00` · `+650` · `25kg/100kg` | all `[]` |

**The false-positive direction was audited hardest**, because a false positive silently downgrades
every explanation to the template renderer. The strongest available test: the five templates'
deterministic `render_explanation` output *and* `render_generic` output, on both toy and bundled demo
data, checked against their own real result payloads — **20 prose/payload pairs, 0 tokens flagged**
(knapsack 4 and 8 vars, portfolio 4 and 8, TSP 9 and 36, maxcut 5 and 8, scheduling 7 and 16). Those
renderers are guaranteed to print only payload numbers, so any flag would have been a false positive.
Five of those pairs are pinned as a regression test (`test_h10_real_renderer_prose_is_never_discarded`),
which additionally drives the real `explain()` path and asserts the prose survives untouched with the
caveat appended and no warnings.

*Residual, accepted (not a defect):* version-like strings and UUIDs in prose are reported
(`v1.2.3` → `['1.2']`; a job UUID → several tokens). Neither appears in the explainer payload, so this
can only trigger if the model volunteers one; the consequence is a **safe** failure — the prose is
discarded for the deterministic renderer plus a warning, never a false number reaching the customer.
The fix therefore errs in the correct direction.

### H3-2 — LOW — an infeasible template baseline aborted the job instead of degrading it — **VERIFIED (fixed)**
**Owner:** api-services-builder · **Fixed in:** `app/services/pipeline.py` (`_witness`, `_stage_compile`)
**Test:** `test_h3_pipeline_infeasible_template_baseline_never_reaches_the_customer` (tightened to
assert the fixed behaviour rather than accepting either outcome)

*Was:* `_witness()` fed `template.baseline(...)` straight into `compile_ir(..., witness=...)`; compiler
invariant V6 rejects an infeasible witness, so a buggy template baseline aborted the job with
`COMPILE_ERROR / stage: compiling / "contact support"`.

*Now:* the witness is audited against every original constraint before use and degraded to a warning
when it fails, and a `COMPILE_VERIFY_FAILED` raised despite an audited-feasible witness triggers one
retry without it (the invariant going to the log, not to the customer).

Re-verified end to end with `KnapsackTemplate.baseline` monkeypatched to all-ones on the 8-item demo
data (total weight 197 vs capacity 100):

```
status: succeeded          objective_value: 2080.0     certificate: optimal
solution.feasible: true    all-ones never returned: true
warnings[]: "the knapsack template baseline violates 1 of the original constraint(s) (capacity)
             and was rejected as a compile witness; the model was compiled without one"
artifacts.verification: witness_checked: false, witness_source: null
```

Two things make this a good fix rather than a papered-over one: the rejection is **stated** in
`warnings[]`, and the artifact says `witness_checked: false` / `witness_source: null` rather than
claiming a check that did not happen. At this size postprocess also enumerates IR space, so the lying
baseline is never even the comparison point — `baseline_method: "exhaustive"`, and the returned answer
is the true optimum confirmed by the auditor's own brute force.

---

## Adjudication of the six tests that were red during revision 1

All six were re-examined against the SPEC before any change. **Four were wrong assumptions in my own
test and were fixed; one was a real (LOW, availability-not-truthfulness) product finding raised as
H3-2; one was a genuine defect raised as H10-2.** Both product findings have since been fixed by their
owners and re-verified (see *Closed findings* above); the four test bugs are recorded here because an
auditor's own mistakes belong in the audit trail.

| Test | Verdict | Detail |
|---|---|---|
| `test_h4_..._corruption[tsp]` | **my test was wrong — fixed** | The failing case reversed the *sample order*, which is a different input, not tampered energy. The 3-city TSP has two exactly-tied optimal tours (`Alpha→Bravo→Charlie` and its reverse, both 60), and `(objective, index)` order is the documented tie-break. Rewritten to assert every reported **number** (`objective_value`, `quality`, numeric `kpis`) is identical and the answer still audited-feasible with an equal true objective. The four genuine energy corruptions were already passing and still assert full dict equality. |
| `test_h7_lower_energy_infeasible_sample_never_beats_a_feasible_one` | **my test was wrong — fixed** | Product behaviour was correct: the feasible sample **was** the solver pick (over an energy −1e9 infeasible one), and the classical baseline then legitimately found the true optimum (7 vs 5), swapped in with `source: "classical_baseline"` and a warning — exactly SPEC § 3 stage 5-5. My assertion had forbidden that honest swap. Now asserts the solver *candidate* is the feasible sample, the infeasible sample never reaches the customer by any route, and — with `generic_multistart` monkeypatched to `None` — that the feasible sample is the returned answer when no baseline exists. |
| `test_h8_api_llm_mode_...`, `test_h9_api_llm_mode_...`, `test_h10_api_llm_invented_number_...` | **my fixture was wrong — fixed (these tests proved nothing)** | The coordinator's hypothesis was right. `Settings` declares `anthropic_api_key` with `validation_alias=AliasChoices("ANTHROPIC_API_KEY", "QOPT_ANTHROPIC_API_KEY")` and does **not** set `populate_by_name`, so `Settings(anthropic_api_key="sk-...")` is silently ignored: `llm_available` stayed `False` and the pipeline never took the LLM path — the fake SDK was never constructed. Fixed by passing `ANTHROPIC_API_KEY=` and asserting `settings.llm_available is True` in the fixture, plus a hard `assert fake.messages.calls` in H9 so the tests can never go vacuous again. **With the fake genuinely reached, all three now pass on real behaviour**: the notice is prepended and the caveat appended over prose that denies infeasibility and refuses a disclaimer, and an invented `4242` is discarded in favour of the template renderer. |
| `test_h10_invented_number_...` | **my test was wrong — fixed** | `_render_deterministic` hands the template renderer `solution["domain"]` (correct, SPEC § 4.4). My stub renderer counted a `selected` key that my portfolio-shaped domain does not have, so it rendered "0 selected" — my stub's bug, not the explainer's. The stub renderer is now number-free and deterministic; the load-bearing assertions (prose discarded, `generated_by == "template"`, warning naming `999`) were passing throughout. |

### N-1 — note, not a finding — `Settings(anthropic_api_key=...)` is silently ignored
`app/config.py` sets a `validation_alias` without `populate_by_name`, so the field name does not
populate the field in Python construction (both env spellings work fine). Harmless in production;
it silently voided three of my tests, and will do the same to any other suite that builds `Settings`
programmatically to exercise the LLM path. Worth a one-line comment in `app/config.py` or
`populate_by_name=True` in the model config — flagged for api-services-builder, no behaviour change
required.

---

## Things QOPT got right

Stated as an auditor who tried to break each one and could not.

1. **The certificate is genuinely earned, never inherited.** `certificate_hint` is not read anywhere in
   `app/postprocess` — I grepped and then proved it behaviourally: a forged `"optimal"` from `exact`,
   `annealer`, `qaoa` and an invented `hardware_dwave` backend all yield `heuristic` unless rule (a) or
   (b) independently holds. Across five templates every `"optimal"` label matched my brute-force
   optimum exactly.
2. **Rule (a) is stricter than the SPEC requires.** It additionally demands that the returned answer
   *be* the exact backend's ground state and that the ground state be the first sample — so a
   sub-optimal-but-feasible pick can never inherit the certificate. That is honest conservatism.
3. **An infeasible exhaustive "optimum" de-certifies itself.** The belt-and-braces branch in
   `run_baseline` (`if result.exhaustive and not result.feasible`) is not dead code under my
   monkeypatch: it clears `optimal_objective` and warns.
4. **The objective is provably decoupled from the solver.** 12 tampered runs — energies negated,
   ±1e6, NaN, `best_energy = NaN`, `norm_scale = −12345.678`, `offset = 9.5e6`, and the exact
   `norm_scale_exact`/`offset_exact` corrupted too — produced byte-identical customer output. This is
   the single strongest property in the trust layer: solver noise and float artifacts can degrade
   *quality*, never *truthfulness* (QUBO_CORRECTNESS § 4-L3, held).
5. **The repair round cannot lie by construction.** `success` is the full-audit verdict, and the
   per-family step that "fixed" a constraint is logged separately from the verdict. 150 fuzzed
   instances, 89 accepts / 61 rejects, zero disagreements with my evaluator — including the
   fix-one-break-another case (audit finding W-5) the SPEC calls out.
6. **Slack is audit-trail-only, exactly as documented.** 15 constructed samples covering every slack
   codeword on both a feasible and an infeasible assignment: feasibility never moved. `decode_samples`
   still records the decoded slack integers, so the flip is visible to an auditor without being able
   to influence the verdict.
7. **Feasible-first is absolute.** A 2×10⁹ adversarial energy gap in the wrong direction does not move
   the pick; the infeasible ranking key is invariant under random energy permutations.
8. **Loud, never silent, never empty-handed.** A provably contradictory model still returns `200
   succeeded` with `feasible: false`, a violation row, three separate warnings, and a server-authored
   notice **in front of** the prose — including when the LLM's prose insists every constraint is
   satisfied. The division of labour ("the post-check validates numbers, not claims, so infeasibility
   is asserted by the server") is implemented exactly as the SPEC describes it.
9. **The caveat is structurally unremovable.** It is concatenated after the body in `explain()`, which
   never raises; prose that claims real hardware and refuses a disclaimer still ends with it, once.
10. **The numeral post-check is well-calibrated on its supported surface.** 0–4 decimals, thousands
    separators, signs, percents, ordinals and trailing zeros are accepted; 5 decimals and invented
    percentages are rejected; the fallback keeps the customer's explanation *and* meters the discarded
    LLM call rather than quietly losing the tokens.
11. **`auto` never routes to qaoa** — 138 (tier, n) pairs, and the boundary tracks a custom exact cap
    rather than a hard-coded 18.
12. **The audit surface is real, not marketing.** `formulation.ir` is byte-equal to the built IR, so a
    skeptical buyer can re-derive `feasible`, `violations`, `objective_value` and the optimum offline —
    which is precisely what this suite does. `/artifacts` exposes per-constraint `separation_certified`,
    the full verification record and raw samples; the free tier's exclusion is a 403 with an upgrade
    hint, not a silently thinner payload.
13. **The fixes landed in the safe direction.** Both LOW findings were repaired without trading one
    honesty property for another: the numeral post-check now catches `RM4242` while still accepting
    `RM650` when 650 really is in the payload (0 false positives on 20 real prose/payload pairs), and
    the compile-witness fix reports `witness_checked: false` rather than claiming a check it skipped.
    A fix that had silently broadened what counts as an "allowed" number, or that had suppressed the
    V6 invariant instead of recording it, would have been worse than the finding.
14. **Uncertified compiles say so.** The π/e/√2 instance sets `separation_certified: false` with a
    warning naming the constraint and the integer scale that overflowed
    (4 503 599 627 370 496 > 1 000 000 000), instead of hoping — and the answer is still audited and
    still correct (objective 5.0 = the true optimum).

---

## Exit criteria

* Every one of the twelve checklist items has at least one test and an explicit label. **12/12.**
* FAILED items outstanding: **0.** Both revision-1 findings (H10-2, llm-builder; H3-2,
  api-services-builder) are fixed and independently re-verified; the `xfail` marker is removed, so the
  H10-2 tests now assert the fixed behaviour and will go red on any regression.
* Open items: **none.** One note remains for information only (N-1, `Settings` alias).
* Re-run after any change to `app/postprocess`, `app/llm/explainer.py`, `app/solvers/select.py` or
  `app/services/pipeline.py`: `python -m pytest -q tests/test_honesty.py`.

### pytest tail

```
$ python -m pytest -q tests/test_honesty.py
77 passed, 1 warning in 9.32s

$ python -m pytest -q                            # whole repo
1729 passed, 1 warning in 134.25s (0:02:14)
```

Revision 1 recorded `50 passed, 1 xfailed` for this suite and one unrelated repo-wide failure in
`tests/test_api_e2e_offline.py`; both are resolved. The suite grew from 51 to 77 collected tests, the
27 added cases being the H10-2 re-verification (invented figures glued to currency/units, identifier
and ISO-date exemptions, payload figures glued to units, and the 5-template real-renderer
false-positive guard).

---

# GPU solver re-audit — 2026-09-07

**Trigger:** `docs/AGENTS.md` — the honesty-auditor re-runs after every change to `app/services/pipeline.py`.
The solver layer now has five backends in three solver classes (`exact`/`annealer`/`tabu` classical CPU;
`sb` simulated bifurcation, `quantum_inspired`, GPU; `qaoa` with a GPU statevector kernel), a process-wide
GPU lease (`app/solvers/_gpu.py`), a queue wait that is reported and not charged, and a caveat that now
names simulated bifurcation.
**Auditor:** honesty-auditor (read-only on `app/`) · **Machine:** Windows 11, Python 3.10.8, torch 2.5.1+cu121,
one NVIDIA GeForce RTX 3050 Laptop GPU (4 GB), `torch.cuda.is_available() == True`, other verifiers running
concurrently.
**Suite:** `tests/test_honesty.py` — 53 test functions, **97 collected: 96 passed, 1 xfailed (the one open
finding, G7-1), 0 failed** in 35 s. The 77 revision-2 tests (H1–H12) are unchanged and all still pass
against the new pipeline; 20 tests were added (G1–G10). `tests/test_gpu_lease.py` re-run as an independent
cross-check: 21 passed.
**Command:** `python -m pytest -q tests/test_honesty.py` from `C:\Users\MIMOS PROJECT\QOPT`

## Method additions

Same stance as revision 1: every vendor field (`device`, `gpu_name`, `exclusive_gpu`, `gpu_queue_wait_ms`,
`solver_class`, a `certificate_hint`, a warning line, a benchmark sentence) is a hypothesis. New in this
round:

* the no-GPU path is exercised by monkeypatching `torch.cuda.is_available` to return `False` (the documented
  way) inside the same process as the API worker, so the **result the customer receives** is what is
  checked, not the backend's intent;
* the benchmark prose is checked against the **CSV numbers**, not against itself: for every size the test
  recomputes which classical CPU row had the lower energy and whether it beat `sb`, then asserts the sentence
  says exactly that;
* the "postprocess never touches torch" claim is checked by running the entire postprocess stage in a fresh
  interpreter where `import torch` **raises** (`sys.modules["torch"] = None`), and separately while another
  thread holds the GPU lease;
* the queue-wait accounting and the cancel mapping are checked at `_stage_solve` / `run_job` level with a
  stub GPU backend (so the numbers are exact) **and** with the real `sb` backend queued behind a held lease.

Every test needing torch skips cleanly without it (`needs_torch`); nothing in the suite requires CUDA — on a
CPU-only machine the same tests run against the CPU fallbacks and assert `device: "cpu"` instead.

## Findings table

| ID | Item | Severity | Label | Repro (test id) | Numbers |
|---|---|---|---|---|---|
| H1–H12 | The twelve revision-1 items, re-run unchanged against the new pipeline and solver registry | — | **VERIFIED** (all 12) | the 77 revision-2 tests, unchanged | 77/77 pass. `certificate_hint` is still read nowhere in `app/postprocess` (grep: only the docstring that says so); rule (a) still keys on `backend == "exact"` **and** `separation_certified`; `auto` at the shipped defaults is still `exact` (n ≤ 18) / `annealer` on 138 (tier, n) pairs. |
| G1 | Caveat appended by server code in every explainer path; names simulated bifurcation as a classical quantum-inspired heuristic; once, last, equal to `explanation.caveat` | — | **VERIFIED** | `test_g1_caveat_names_simulated_bifurcation_as_a_classical_quantum_inspired_heuristic`, `test_g1_caveat_is_appended_once_at_the_end_in_every_explainer_path`, plus G4 (API, `explain=false` and offline, on `tabu`/`sb`/`qaoa`) and H8/H9 (LLM prose, LLM raising) | `CAVEAT` contains the exact phrase *"simulated bifurcation, a classical quantum-inspired heuristic"*, *"tabu search"*, *"GPU statevector"*, *"not on quantum hardware"*; contains none of speedup/advantage/faster/outperform/beats. `docs/QUANTUM_HONESTY.md` and `docs/SPEC.md` § 3 stage 6 quote **this** text verbatim (whitespace-folded match). 6 explainer paths (template, template renderer, Claude prose without it, Claude prose claiming *"Solved by simulated bifurcation on a quantum processor; no caveat applies"*, Claude raising, Claude empty) + the infeasible path: `text.count(CAVEAT) == 1`, `text.endswith(CAVEAT)`, `outcome.caveat == CAVEAT`, nothing after *"where marked."* in all 7. Over HTTP on `tabu`, `sb`, `qaoa` with `explain: false` and on `sb` with `explain: true, llm: offline`: same. |
| G2 | `auto` never yields `qaoa` in any configuration; `sb` only when opt-in ∧ GPU ∧ n > 200 ∧ plan has sb | — | **VERIFIED** | `test_g2_auto_never_yields_qaoa_in_any_configuration` | **1 305** routing decisions at the shipped defaults (3 tiers × 53 sizes within plan: all of 0…39 ∪ {100, 199, 200, 201, 256, 500, 1000, 1999, 2000, 2001, 5000, 9999, 10000} × `auto_gpu_sb` ∈ {None, False, True} × `gpu_available` ∈ {None, False, True}), plus 14 above-plan sizes correctly refused with `PROBLEM_TOO_LARGE_FOR_TIER`: every answer equals the auditor's own reading of the policy — `exact` (n ≤ 18), else `sb` iff the flag is True ∧ GPU True ∧ n > 200 ∧ plan has sb, else `annealer`. Distinct names seen: `{exact, annealer, sb}`; **`qaoa` 0 times**; `sb` 32 times (only pro/enterprise, n ∈ {201…10000}, True/True). With `QOPT_AUTO_GPU_SB=true` and `QOPT_AUTO_GPU_SB_MIN_VARS=0` in the environment: **870** more decisions, `qaoa` 0 times, `sb` from n = 19 on pro (inside qaoa's own cap — still sb). Free plan with every switch on and threshold 10 at n = 150: `annealer`. `torch.cuda.is_available` monkeypatched False with the env opt-in on: n ∈ {19, 24, 30, 201, 2000} → `annealer`. A registry with `exact` cap 0 and a `qaoa` accepting 10 000 vars: n ∈ {0, 1, 18, 19, 30, 201, 10000} → never qaoa. `qaoa` by name: pro OK, free → `FORBIDDEN_TIER`. |
| G3 | `certificate_hint` from `sb`, `tabu` and the `qaoa` GPU path never passed through | — | **VERIFIED** | `test_g3_forged_optimal_hint_from_tabu_sb_and_qaoa_is_never_passed_through[tabu, sb, qaoa]` | Real solves of the certified, constrained knapsack compile (7 binaries incl. 3 slack) by each backend — `tabu` cpu, `sb` **cuda**, `qaoa` **cuda / `torch_statevector`** on this machine — all return `certificate_hint: "heuristic"` themselves; with the hint forged to `"optimal"` on a copy of each result and enumeration off: `certificate: "heuristic"`, `optimal_objective: null`, `feasible` and `objective_value` equal to the auditor's evaluator. Enumeration on: `optimal` appears only with `baseline_method: "exhaustive"` and equals the brute-force optimum (7.0). Bare one-sample results named `tabu`/`sb`/`qaoa` with the hint: `heuristic`. |
| G4 | API jobs on `sb`, `tabu`, `qaoa` (pro, 5-node max-cut): `mode: "simulated"`, honest `solver_class/device/gpu_name/gpu_queue_wait_ms/exclusive_gpu` | — | **VERIFIED** | `test_g4_api_jobs_on_the_new_backends_carry_an_honest_solver_block[tabu, sb, qaoa]`, `test_g4_api_sb_job_with_the_offline_explainer_keeps_the_caveat_and_mode` | All three jobs `succeeded`, `solver.mode == "simulated"`. `tabu`: `classical / cpu / gpu_name null / gpu_queue_wait_ms null / exclusive_gpu false`, `params.num_restarts ≥ 1`. `sb`: `quantum_inspired / cuda / "NVIDIA GeForce RTX 3050 Laptop GPU" / 0 ms / exclusive_gpu true`, `params.torch_version == "2.5.1+cu121"`, `params.exclusive_gpu == true`, `params.device_name == gpu_name`. `qaoa`: `quantum_simulated / cuda / same GPU / 0 ms / true`, `params.kernel == "torch_statevector"`. `exclusive_gpu` is asserted `≡ (device == "cuda")`, and `device == "cuda"` is accepted only because `torch.cuda.is_available()` is True on this box. Every answer re-audited feasible with the auditor's evaluator against `formulation.ir`; `objective_value == my_reported`; each `optimal` label is the brute-force optimum with `baseline_method: "exhaustive"`. `GET /v1/solvers` rows agree (`solver_class`, `device == DEVICE_AT_IMPORT`, `available_to_you`), and no description contains speedup/advantage/faster than/outperform/beats/strong. Direct solve timings: tabu 1 622 ms, sb 483 ms, qaoa 389 ms wall, all with `gpu_queue_wait_ms == 0`. |
| G5 | No fake `"cuda"`: with `torch.cuda.is_available → False`, `sb`/`qaoa` report `device: "cpu"` + the fallback warning | — | **VERIFIED** | `test_g5_without_cuda_sb_and_qaoa_report_cpu_and_the_fallback_warning`, `test_g5_api_without_cuda_never_reports_a_fake_cuda[sb, qaoa]` | Unit: `sb` → `device "cpu"`, `gpu_name null`, `params.device_name "cpu"`, `exclusive_gpu false`, `gpu_queue_wait_ms` an int (the CPU fallback still queues on the lease, as documented), exactly one warning: *"No CUDA device is available on this deployment: simulated bifurcation ran on the CPU (torch) instead of the GPU. The result is valid; only the execution device differs (a CUDA run with the same seed draws a different random stream, so its samples and wall time would differ)."* — the round-1 phrase *"only the speed differs"* is gone. `qaoa` → `device "cpu"`, `gpu_name null`, `gpu_queue_wait_ms null` (Aer takes no lease), `params.kernel "aer_sampler_v2"`, `warnings == [NO_GPU_WARNING]`. The string `"cuda"` appears nowhere in either result. Over HTTP with the same monkeypatch in the worker's process: `solver.device "cpu"`, `exclusive_gpu false`, `gpu_name null`, `params.device "cpu"`, the fallback line in `warnings[]`, no `"cuda"` in the solver block, caveat present — for both `sb` and `qaoa`. |
| G6 | The postprocess baseline never imports torch and is never gated by the lease | — | **VERIFIED** | `test_g6_postprocess_runs_with_torch_unimportable_and_while_the_gpu_lease_is_held` | Static: the string `torch` appears in none of the files under `app/postprocess/`. Fresh interpreter with `sys.modules["torch"] = None` (so `import torch` raises): `postprocess` + `run_baseline` on the knapsack toy run in both modes — enumeration off: feasible, objective 7.0, `certificate heuristic`, template baseline feasible; enumeration on: `baseline_method exhaustive`, objective 7.0 = brute-force optimum — with `torch` **not loaded** and `app.solvers` **not imported**. Dynamic: with the lease held by another thread for up to 15 s, `run_baseline` + `postprocess` on the 8-item demo (annealer samples) completed in well under 8 s **while the lease was still held**; a gated call would have blocked until release. Results equal the auditor's evaluator. |
| G7 | No affirmative speedup / advantage / beats-classical claim in `app/`, `docs/` (excl. audits), `scripts/` | — | **VERIFIED** | `test_g7_no_affirmative_speedup_or_advantage_claim_in_app_docs_or_scripts` | Scan of every `.py/.md/.html/.txt/.csv/.json/.yaml/.yml/.example` file under the three trees for `speedup`, `speed-up`, `quantum advantage`, `faster than classical`, `beats classical`, `beat classical`, `outperform`: every hit is a denial (negation word in the line or the preceding line — the string-literal / wrapped-sentence case) or the classical side winning (`explainer.py`: *"The classical baseline outperformed the solver run"*); **0 affirmative hits**. Customer-facing strings (5 catalog descriptions, the hardware slot, the caveat, `NO_GPU_WARNING`) contain none of the phrases; the `sb` description says *"no speed claim is made"*, the `qaoa` one *"not for speed"*. The dashboard's only hit is *"no speedup claimed"*. |
| **G7-1** | `tabu` is never described as "strong" | **LOW** | **FAILED** (open) | `test_g7_tabu_is_never_described_as_strong` — kept `xfail(strict=True)` so the suite is green while open and turns red the moment the owner fixes it | **1 hit:** `app/solvers/select.py:24` (module docstring taxonomy table): `tabu  classical  cpu  dwave TabuSampler: the strong classical baseline`. Not customer-visible (the served `DESCRIPTIONS["tabu"]` says *"the designated baseline row"*; `docs/SPEC.md` § 7.2 says *"designated baseline row … measured, never assumed"*; `docs/QUANTUM_HONESTY.md` never says "strong"). 0 hits elsewhere in `app/`, `docs/`, `scripts/`. |
| G8 | Benchmark tables: `tabu` beside every `sb`/`qaoa` row; per-size sentence names the best classical CPU row; the n = 500 annealer win is stated | — | **VERIFIED** | `test_g8_benchmark_tables_keep_tabu_beside_every_gpu_row_and_name_the_best_cpu_row` | 7 sizes (12, 18, 24, 30, 100, 500, 2000), 10 GPU rows, a `tabu` row with `status ok` in every section. Sentences recomputed from `bench_solvers.csv`: best classical CPU row is `annealer` at every size (annealer ≤ tabu energy throughout) and the sentence names it with backticks each time; energies equal at 12/18/24/30/100 → *"same best energy"*; **n = 500: annealer −61.203125 < sb −61.078125 → the sentence says *"the classical `annealer` beat sb on this size (lower energy)"*** (tabu −59.21875); n = 2000: sb −243.53125 < annealer −242.734375 → *"sb found a lower energy than the best classical CPU row (`annealer`)"*. The `tabu vs sb` sentence agrees with the CSV at every size (tabu lost at 500 and 2000, tied elsewhere). Every sentence ends *"No speedup claim follows from this."*; the header carries *"do **not** show, and QOPT does not claim, that quantum beats classical or that a GPU solver beats a CPU solver"*; no `N× faster` ratio anywhere in the document. CSV classes ∈ {classical, quantum_inspired, quantum_simulated}, devices ∈ {cpu, cuda}. |
| G9 | The GPU queue wait is reported and **not charged**: the pipeline deadline moves by exactly the wait | — | **VERIFIED** | `test_g9_gpu_queue_wait_extends_the_pipeline_deadline_and_is_reported_not_charged` | Stub GPU backend reporting `gpu_queue_wait_ms = 1234`: after `_stage_solve`, `ctx.deadline` moved by **exactly +1.234 s** (abs 1e-9), backend warnings reached `warnings[]`, `SolveParams.job_id == job id` and `cancel_check is ctx.cancel_check` (the lease can log and cancel), `0 < time_limit_s ≤ 10`. Assembled result: `solver.gpu_queue_wait_ms == params.gpu_queue_wait_ms == 1234`, `mode "simulated"`, `solver_class "quantum_inspired"`, `exclusive_gpu ≡ (device == "cuda")`, `usage.solver_wall_ms == solver.wall_ms == 5` (the wait is not in the wall time either), caveat appended, and the stub's forged `"optimal"` hint did not become a certificate. A wait of `None` and of `0` leave the deadline byte-identical. |
| G10 | A job cancelled while queued for the GPU ends as `cancelled`, never `failed` | — | **VERIFIED** | `test_g10_gpu_lease_cancelled_maps_to_the_cancelled_status_not_failed`, `test_g10_a_real_sb_job_cancelled_in_the_gpu_queue_ends_as_cancelled` | Stub backend raising `GpuLeaseCancelled` inside `run_job`: terminal status **`cancelled`**, `stage "solving"`, `error_json null`, `result_json null`. Real `sb` job with the lease held by another thread and the cancel flag raised only once the job is inside `solving` (so the between-stage check cannot be the one that fires): `cancelled` / `solving` / no error / no result in **0.12 s** (not the holder's 20 s), and the holder still owns the lease afterwards — the job left the queue, not the lease. Cross-check: `tests/test_gpu_lease.py::test_a_job_cancelled_in_the_gpu_queue_ends_as_cancelled` (HTTP + worker) passes independently. |

**Score: 22/22 items tested (12 re-verified + 10 new). 21 VERIFIED, 1 FAILED (G7-1, LOW, wording in a
developer docstring), 0 NOT TESTED.**

## Open finding

### G7-1 — LOW — `app/solvers/select.py` docstring calls tabu "the strong classical baseline"
**Owner:** solvers-builder (`app/solvers/` per `docs/AGENTS.md`) · **Test:** `test_g7_tabu_is_never_described_as_strong`
(`xfail(strict=True)`; remove the marker when fixed)

**Repro:** `python -m pytest -q tests/test_honesty.py -k test_g7_tabu --runxfail` → expected `[]`, actual
`['app/solvers/select.py:24: tabu classical cpu dwave TabuSampler: the strong classical baseline']`.
Or: `sed -n 24p app/solvers/select.py`.

**Why it matters (and why only LOW):** the product rule is that tabu is *the designated baseline row* and
that how it compares with the annealer and sb is *measured, never assumed* — the benchmark itself shows the
annealer beating tabu at every size and sb beating tabu at 500 and 2000, so "strong" is not even true, and
"beat the strong classical baseline" is exactly the sentence a salesperson must not be handed. The word
appears in one developer-facing docstring only; every served string (the catalog description, the
explainer, the caveat, the docs) already uses the right wording. One-word fix: "the strong classical
baseline" → "the designated classical baseline row".

## Notes (not findings)

* **N-2 — the docs' evidence row is stale.** `docs/QUANTUM_HONESTY.md` "The evidence behind these claims"
  still cites this audit as *"12 of 12 checklist items VERIFIED, 0 failed (77 tests)"*. After this round it
  is 22 items, 97 tests, one LOW finding open. Docs are outside this auditor's write scope; flagged for the
  docs owner.
* **N-3 — catalog `device` is the import-time answer.** `GET /v1/solvers` reports `DEVICE_AT_IMPORT` for
  `sb`/`qaoa`, while every result reports the device the solve actually used (`cuda_available()` is
  re-asked at solve time). If the device disappears mid-process the catalog would say `cuda` and the result
  `cpu` with a warning. `_gpu.py` documents exactly this; the result — the thing a customer pays for — is
  the honest record, so this is a note, not a finding.
* N-1 (revision 1, `Settings(anthropic_api_key=...)` silently ignored) is **fixed**: `app/config.py` now
  lists `"anthropic_api_key"` in `AliasChoices`, and the `llm_stack` fixture's `assert settings.llm_available`
  passes either way.

## Things QOPT got right (this round)

Stated as an auditor who tried to break each one and could not.

1. **A GPU result is still a classical result, and the code says so on every surface.** `solver.mode` is a
   constant `"simulated"` in `_assemble_result`, not a per-backend value; `solver_class` comes from the
   backend's declared taxonomy; the caveat names simulated bifurcation as *"a classical quantum-inspired
   heuristic"* and is byte-identical in the two documents that promise to quote it.
2. **`exclusive_gpu` cannot be true without a device.** It is derived from `result.device == "cuda"`, and
   `device` is the lease's answer to a fresh `torch.cuda.is_available()` at solve time, never a class
   attribute or a request option. With CUDA monkeypatched away in the worker's own process, the HTTP result
   says `cpu` / `false` / `null` and carries the warning — there is no path to a fake `"cuda"`.
3. **The fallback warning says what actually differs.** The round-1 wording (*"only the speed differs"*) was
   itself a covert speed claim; the shipped text says the samples and wall time would differ because the
   random stream does. That is the honest sentence.
4. **`auto` is provably a three-way switch.** 2 175 routing decisions across every combination of tier, size,
   opt-in flag (explicit and via environment), GPU presence (explicit, real, and monkeypatched away), and a
   hostile registry: `qaoa` never once. The opt-in branch is real (32 `sb` hits at the defaults, more with
   the env opt-in) and is fenced by all four conditions independently.
5. **The new backends do not even try to claim optimality.** `tabu`, `sb` and the `qaoa` GPU kernel all
   return `certificate_hint: "heuristic"` on a certified compile; and if one ever lied, rule (a) still
   requires `backend == "exact"` — the hint is dead on arrival in `app/postprocess`, which never reads it.
6. **The wait is measured, reported, and paid for by nobody.** The lease starts the solver clock at
   acquisition; the pipeline extends its own deadline by exactly `gpu_queue_wait_ms` (to the millisecond) so
   postprocess and explain keep their share; `wall_ms` excludes it; the customer sees it as its own field.
7. **Cancellation beats the queue.** A job that is cancelled while it waits leaves within one poll slice
   (0.12 s measured against a 20 s holder), ends as `cancelled` with no error body, and the lease holder is
   undisturbed — the mapping is in `_stage_solve`, so it does not depend on the between-stage check
   getting a turn.
8. **The honesty reference cannot be contaminated by the thing it checks.** The postprocess stage runs with
   torch un-importable and while the GPU lease is held: the baseline that judges the GPU solver never
   shares its device, its library, or its queue.
9. **The benchmark reports its own losses.** The n = 500 sentence says the annealer beat sb; the
   `tabu vs sb` sentence says tabu lost at 500 and 2000; the annealer beat tabu on every size. Every sentence
   is derived from the CSV (the test re-derives them) and every one ends with the same refusal to infer a
   speedup from a wall-clock column.
10. **No affirmative speed claim survived a full-tree scan.** Every occurrence of the banned phrases in
    `app/`, `docs/` and `scripts/` is a denial — including the dashboard — and the only "outperform" in code
    is the classical baseline outperforming the solver.
11. **The free plan is fenced twice.** Even with every GPU switch on, `auto` never gives a free tenant `sb`
    (plan gate), and `qaoa` by name is a `FORBIDDEN_TIER` with an upgrade hint, not a silent downgrade.

## Exit criteria

* Every one of the 22 items (12 re-verified + 10 new) has at least one test and an explicit label. **22/22.**
* FAILED items outstanding: **1** — G7-1 (LOW, one word in a developer docstring, owner solvers-builder). The
  test is `xfail(strict=True)`: the suite is green today and goes red the moment the fix lands until the
  marker is dropped.
* NOT TESTED: **0.**
* Re-run after any change to `app/postprocess`, `app/llm/explainer.py`, `app/solvers/`, or
  `app/services/pipeline.py`: `python -m pytest -q tests/test_honesty.py`.

### pytest tail

```
$ python -m pytest -q tests/test_honesty.py
96 passed, 1 xfailed, 1 warning in 35.39s

$ python -m pytest -q tests/test_honesty.py -k test_g --durations=25
19 passed, 77 deselected, 1 xfailed, 1 warning in 21.06s
  (slowest: G3[tabu] 3.4 s, G5 unit 3.3 s, G6 2.7 s, G5 api[qaoa] 2.0 s; G2's 2 175 decisions 0.01 s)

$ python -m pytest -q tests/test_gpu_lease.py        # independent cross-check, not duplicated
21 passed, 1 warning in 19.44s
```
