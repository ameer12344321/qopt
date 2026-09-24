# Honesty audit: ASSIST_V1 (the assisted route)

**Auditor:** honesty-auditor (independent; read-only on `app/`)
**Date:** 2026-09-24
**Scope:** branch `console-llm-assist`, commits `69f3581..e6fc983` (Assist C0–C6):
`options.assist` on `POST /v1/formulate`, `confirmed_assist` + `acknowledge_mismatches` on
`POST /v1/jobs` (REST and MCP), pipeline route (0b), and `app/llm/assist*.py`,
`app/services/assist.py`.
**Stack:** `/home/quantum-user/Ameer/.venv` (Python 3.12.3). Offline and seeded. The language model is
a fake (`tests/llm_fakes.RoutingMessages`) that answers `emit_assist` with a check chosen by each
test. Everything else is real: checks, lowering, compile, solve, postprocess, explain.
**Suite:** `tests/test_honesty_assist.py` (new file). **89 passed, 16 xfailed.** Each xfail is
`xfail(strict=True)` and stands for one open finding, so the suite stays green while a finding is
open and goes red when it is fixed.

**Code states.** The builder kept working in the same worktree during the audit. They committed
`9ddc09d` (C5b), `d796ffa` (C7), `897a2aa` (C8) and `d963776` (C8b), and left uncommitted edits to
`app/llm/assist_{brief,checks,engine,prompts}.py` and `app/services/{assist,formulations}.py`. The
file gives **identical verdicts on all three states:**

| State | How it was run | Result |
|---|---|---|
| `e6fc983` (the audited commit) | `git archive` export into the session scratchpad | 89 passed, 16 xfailed |
| `d963776` (committed HEAD) | same | 89 passed, 16 xfailed |
| worktree (HEAD + uncommitted edits) | in place | 89 passed, 16 xfailed |

Line numbers for `app/` files are at `e6fc983`. Test line numbers (`:NNN`) refer to
`tests/test_honesty_assist.py` as delivered.

**Method.** Each field the route returns is treated as a claim, and every number is re-derived two
independent ways:

- `ev_*` is an exact `Fraction` evaluator over the IR a result ships (`formulation.ir`, as plain
  JSON). Its arithmetic uses nothing from `app/compiler` or `app/postprocess`.
- `plain_*` reads the customer's data and each rule's plain meaning, and brute-forces every subset.
  It never looks at the IR QOPT built, so it checks the lowering as well.

A seeded HTTP fuzz covers the space between the hand-built cases: 24 random knapsacks, 1–3 random
rules each, real solver or forced wrong answer, enumeration on and off. Every run is judged by the
plain oracle.

## Result

| # | Claim | Label | Evidence (`tests/test_honesty_assist.py`) |
|---|---|---|---|
| A1 | The model never sets a penalty weight: every added constraint has `penalty_hint` None and its weight comes from the compiler's proof | **VERIFIED** | `test_a1_no_tool_or_confirmation_field_can_carry_a_penalty_weight` :508, `test_a1_every_added_rule_is_compiled_with_the_compilers_proven_weight[5]` :526, `test_a1_over_http_the_artifacts_show_the_proof_for_every_added_rule` :554, `test_a1_a_confirmation_carrying_a_weight_is_refused_before_anything_is_queued` :572 |
| A2 | A confirmation is solved exactly as previewed, and only as previewed | **VERIFIED** for every listed tamper made as a single edit, and for text, data (inline and `data_ref`), template, version and the server marker / **FAILED** for coordinated edits (**AF-5**, MEDIUM) | :588, :613, :665, :687, :726, :742, :765, :777, :787; AF-5: `test_a2_a_coordinated_edit_of_the_confirmation_is_refused[3]` :836, note :845 |
| A3 | Mismatch acknowledgement is enforced server-side (REST and MCP) and recorded; a ready check needs none and records none | **VERIFIED** for the check as sent / **FAILED** in part: a mismatch check can be edited into a "ready" one and solved unacknowledged (**AF-2**, client side) | :878, :897, :919 (x2), :929; AF-2: `test_a3_af2_a_mismatch_check_cannot_be_edited_into_a_ready_one` :1188 |
| A4 | The data → text direction cannot be skipped: a missing data fact is refused, a false conflict is refused, a hard rule `in_model` must cite an enforcing field | **FAILED**. The literal sub-checks hold (7 facts, 4 whole-model figures, 7 wrong citations), but **AF-1** (HIGH), **AF-2** (MEDIUM), **AF-3** (LOW) and **AF-7** (MEDIUM) get past them | :979 [7], :1006 [4], :1031 [7]; AF-1 :1080 [3], :1108, :1123; AF-2 :1155; AF-3 :1255; AF-7 :1217 |
| A5 | Values shown about the data come from the server (`resolve_pointer`); prose numbers are limited to the text and the brief | **VERIFIED** for the review, the check and the four prose fields / **FAILED** in part: the result's warning lines carry the model's figures for the data (**AF-4**, LOW) | :1302 [3], :1326, :1335 [4]; AF-4 :1354, :1367 |
| A6 | Default routes unchanged; the assisted route never emits TEXT_SCOPE_WARNING and emits one warning per disagreement, gap and question | **VERIFIED** | :1396, :1418, :1465, :1507 [4]; plus a one-off byte comparison against the parent commit (below) |
| A7 | With added rules, the answer respects them even when the baseline or the exact reference replaced the solver's answer; caveat and attribution rules still hold | **VERIFIED** | :1530 [5], :1551, :1569 [3], :1582, :1593, fuzz :1683 |
| A8 | `formulation.source` is `"llm"` with `ASSIST_V1` only when rules were added, `"template"` otherwise | **VERIFIED** | `test_a8_source_and_prompt_version_name_the_llm_only_when_it_added_a_rule[7]` :1829 |

**Findings.** Seven are open. AF-1 through AF-5 and AF-7 are in the audited code. AF-6 is older
code that the assisted route reaches.

| ID | Severity | Owner | Summary |
|---|---|---|---|
| AF-1 | HIGH | llm-builder | A hard rule passes as `in_model` by citing an enforcing field that does not enforce it. The rule is dropped, and the answer that breaks it is certified optimal with no warning. |
| AF-2 | MEDIUM | llm-builder | The objective sentence can "account for" the capacity fact. A contradicting sentence filed as `context` then vanishes: status `ready`, no warning, no acknowledgement. A client can use the same edit to skip the acknowledgement. |
| AF-5 | MEDIUM | llm-builder + api-services-builder | The stamp is a checksum, not a signature. A coordinated edit of the confirmation is solved even though it was never previewed. |
| AF-6 | MEDIUM (pre-existing) | unassigned: `app/ir/` and `app/dashboard/` are not in `docs/AGENTS.md`'s map | The direction reader scores the "least" of "at least" as a minimize word. Two bounds outweigh one "maximise", so a maximise request is accepted against a minimize model and its minimum is certified optimal. |
| AF-7 | MEDIUM | llm-builder | "Maximise the total weight" passes as the knapsack's value objective. Nothing in the server's own words says what is optimised. |
| AF-4 | LOW | llm-builder | Warning lines carry the model's words for data values, not the server's. |
| AF-3 | LOW | llm-builder | `FALSE_CONFLICT` is only checked on whole-model figures, not on a row's. |

**Every proposed fix was tested before this report.** The fixes for AF-1, AF-2, AF-3, AF-4, AF-6
and AF-7 (the diffs below, plus AF-6's mirror in `app/dashboard/index.html`) were applied to a
scratch export of `d963776`, never to the worktree. The full suite then gave: **2760 passed, 4
xfailed, 14 failed**. The 14 failures break down as:

- the 12 targeted xfails, now reported as `[XPASS(strict)]`;
- the 2 pre-existing failures.

No other test changed outcome. The 4 remaining xfails are AF-5 (x3) and AF-1's per-row residual.

---

## Evidence per claim

### A1 — the model never sets a weight: VERIFIED

- **No field can carry a weight.** Neither schema has a property name containing `penalt`, `hint`,
  `multiplier`, `lagrange`, `strength` or `lambda`. That covers the `emit_assist` input schema (what
  the model fills) and `ConfirmedAssist` (what the client sends back).
- **Smuggled weights are refused.**
  - A `penalty_hint` added to a side constraint is a `SCHEMA_ERROR` in `parse_assist` (the models
    forbid extra fields).
  - Over HTTP it is a 422 `VALIDATION_ERROR`, and nothing is queued.
- **The weights come from the compiler.** Lowered and compiled in 5 scenarios (knapsack K1, the
  prompt's example, portfolio P1, generic G1, and G1 with the customer's own `penalty_hint=1000` on
  `budget`):
  - every added constraint has `penalty_hint` None;
  - its penalty report shows `method: "bound"` and `separation_certified: true`;
  - its weight is the single objective-range bound that every other un-hinted constraint also gets;
  - the customer's own hinted constraint keeps `method: "hint"`, and the added rule never inherits
    it.
- **Over HTTP** (the example job), `/artifacts` → `penalty_report` shows `C1_exclude` and
  `C2_at_most_k` at `M 2351.0`, `bound`, certified, the same `M` as `capacity`. The preview's report
  equals the job's, entry for entry.

### A2 — solved as previewed: VERIFIED (single edits) / FAILED (coordinated edits, AF-5)

**The same model, with no check call.** Five scenarios were run (rules, no rule, mismatch,
portfolio, generic), each twice (seed 7 and seed 11). In every one:

- `formulation.ir == preview.ir` as whole JSON, not only the labels;
- `formulation.assist == preview.assist`;
- `formulation.review` equals the preview's review plus `acknowledged`.

Across all 10 jobs, run with `llm: offline`, the fake model was called **0** times. With the
explainer on, it was called again only without tools, so no check call was made.

**Refused, with nothing queued and no model call.**

| Change | Code |
|---|---|
| Requirement quote edited | `QUOTE_NOT_VERBATIM` |
| Mention quote edited | `QUOTE_NOT_VERBATIM` |
| Entity edited (restatement unchanged) | `RESTATEMENT_MISSING_ENTITY` |
| Rule removed but still cited | `DANGLING_REF` |
| Requirement removed | `UNCOVERED_SENTENCE` |
| Sentence relabelled `context` but kept `in_model` | `STATUS_INVALID` |
| Rule on a row that does not exist | `ENTITY_UNKNOWN` |
| `k` edited | `NUMBER_NOT_IN_QUOTE` |
| Findings removed | `CONFLICT_WITHOUT_FINDING` |
| Finding moved to another field | `DATA_ENTITY_UNKNOWN` at `e6fc983`; `DATA_FACT_UNACCOUNTED` with the uncommitted brief edit |
| Finding names another requirement | `FINDING_REQUIREMENT_INVALID` |
| Conflict relabelled `in_model` | `BASE_FIGURE_MISMATCH` |
| Question removed from a `needs_answer` | `STATUS_INVALID` |
| Text: one word changed, one sentence added, a line break where a space was | `ASSIST_TEXT_CHANGED` |
| Data: capacity, one row's value, row order, one more row | `ASSIST_DATA_CHANGED` |
| Data changed through a `data_ref` (a CSV with one value changed) | `ASSIST_DATA_CHANGED` |
| Another text's hash | `ASSIST_TEXT_CHANGED` |
| `ASSIST_V0` / `ASSIST_V2` / `FORMULATOR_V4` | `ASSIST_VERSION` |
| Another template: portfolio, generic | `ASSIST_KIND` |
| Malformed stamp (`data_sha256` not hex, empty version, kind `auto`) | 422 `VALIDATION_ERROR` |

Every error path starts with `confirmed_assist.`.

**Not a change, correctly.** Line endings, a no-break space, outer whitespace, and `20` written as
`20.0`: the same IR is solved.

**The server marker.**

- Four job rows carry `confirmed_assist` without the marker: no `intake`, `{}`, `mode: "trace"`,
  `mode: "ASSIST"`. All four fail with `VALIDATION_ERROR`.
- A marked row whose data is not the server's bundle fails with `FORMULATION_INVALID`
  (`ASSIST_BUNDLE`).
- The client cannot set `intake`, `data_file`, `assist_review` or `assist_warnings` (422). MCP
  copies only the fields it knows, and the job solves the previewed IR.

**AF-5.** Three coordinated edits are accepted (202) and solved:

1. entity plus restatement;
2. `exclude` → `include`;
3. data plus recomputed public hashes.

The result stays self-consistent: `formulation.assist`, `review.added` and the IR are the edited
ones, re-audited, and differ from the preview. See the note test at :845.

### A3 — acknowledgement: VERIFIED for the check as sent / FAILED in part (AF-2)

- **REST.** Without `acknowledge_mismatches`, or with it set `false`, the request gets 422
  `MISMATCH_NOT_ACKNOWLEDGED`. It lists `D1`, `R2` and `Q1`, and nothing is queued. With it set
  `true`: `review.acknowledged: true` and exactly one "acknowledged before solving" warning.
- **MCP.** `qopt_formulate` with `options.assist` returns the mismatch check. `qopt_submit_job`
  without the flag gives `isError` with `MISMATCH_NOT_ACKNOWLEDGED`. With the flag, the result
  records the same acknowledgement.
- **Ready check.** It is accepted with the flag absent or `true`. `acknowledged` is `false` and no
  acknowledgement line appears.
- **Each kind of mismatch alone requires the flag.** Tested kinds:
  - a rule the template cannot take (tsp "Start at Melaka");
  - a `needs_answer` with its question;
  - a data fact the text does not state.

**AF-2 (client side).** A client can edit the example's mismatch check into a ready one: it files
R2 as `context`, cites `base.capacity` from R1, and drops D1 and Q1. The server accepts it with
**202 and no acknowledgement**.

### A4 — data → text: FAILED (AF-1, AF-2, AF-3, AF-7)

**What holds.**

- An answer that omits a mandatory fact gets `DATA_FACT_UNACCOUNTED`, and naming the fact in a
  finding clears it. Tested facts: knapsack `capacity`, portfolio `budget_k` and `risk_aversion`,
  scheduling `n_slots`, `allowed_slots` and `conflicts`, and generic `constraint:budget`.
- A "conflict" whose figures all equal the data's gets `FALSE_CONFLICT`. Tested fields: `capacity`,
  `budget_k`, `risk_aversion`, `n_slots`.
- A hard rule `in_model` that cites a non-enforcing reference gets `HARD_IN_MODEL_NOT_ENFORCED`.
  Tested references: `objective`, `base.items`, `base.weight`, scheduling `base.conflicts`, tsp
  `base.distance_matrix`, maxcut `base.edges`, generic `base.variables`.

**What does not.** AF-1 (hard rules cited to an unrelated limit), AF-2 (a hidden contradiction),
AF-3 (a false per-row conflict) and AF-7 (a different objective). Details under Findings.

### A5 — server values: VERIFIED / FAILED in part (AF-4)

- **Review values are the server's.** Ten pointers across knapsack, portfolio and scheduling were
  tested. In each, the model's note misstates the value with a number that *is* in the brief. Every
  `review.data_vs_text[].value` still equals my own reading of the data.
  - Examples: `capacity` 100.0; the Textiles' `weight` 40.0; the Frozen durian's `value` 550.0;
    `budget_k` 2; Klang Valley REIT's `expected_return` 0.06; Penang Tech's variance 0.16;
    `n_slots` 3; Safety briefing's `allowed_slots` [0].
- **A finding cannot carry a value.** A `value` key inside a finding is a `SCHEMA_ERROR`. The check
  a client holds has only `{field, entity}`.
- **Prose numbers are bounded.** "9999" is refused in the restatement, a reason, a note and a
  question (`NUMBER_UNSUPPORTED` / `RESTATEMENT_NUMBER_UNSUPPORTED`). Numbers from the text or the
  brief, and ids such as R2, D1 and Q1, pass.
- **AF-4.** The result's warnings are the one persistent disclosure, and they carry the model's
  figures for the data.

### A6 — default routes and disclosure: VERIFIED

**In the suite.** For each template and generic, without `options.assist`:

- the dry-run body is **byte-identical** across two apps (with and without a key) and three option
  variants (absent, `assist: false`, `llm: auto`);
- its key set is exactly the six plain keys;
- TEXT_SCOPE_WARNING appears exactly once;
- `usage` is zero, and the fake model received **0** calls.

Jobs without a confirmation:

- carry TEXT_SCOPE_WARNING exactly once;
- have `formulation` keys exactly `{ir, assumptions, source, prompt_version}` with source
  `template`;
- have a valid caveat;
- made 0 model calls.

**One-off comparison against the parent commit `43b8a46`.** Both trees were exported with
`git archive` and sent the same 7 requests (5 templates, generic, and `auto` + data object):

- **7/7 dry-run bodies byte-identical.**
- **7/7 job results identical** except wall-clock fields (`solver.params.time_limit_s`,
  `timing_ns`, `ms_per_read_estimate`).
- The OpenAPI `FormulateResponse` only gained the optional `assist` property and the `mismatch`
  status value.

**Assisted disclosure.** A check carrying every status was confirmed with acknowledgement: two
conflicts (a whole-model figure and a row's figure), `missing_from_data`, soft/hard/out_of_scope
and **objective-kind** `not_added`, `needs_answer`, `context`, a `not_in_text` finding and two
questions. In both the dry run and the result:

- each of the 11 expected lines appears **exactly once**;
- nothing else speaks for the check;
- background stays in `review.background`, and TEXT_SCOPE_WARNING is absent;
- the result adds exactly one acknowledgement line.

TEXT_SCOPE_WARNING is also absent from the dry run and the result for knapsack, portfolio, generic
and tsp assisted checks.

### A7 — added rules respected whoever answers: VERIFIED

**K1.** Items A 10 kg/100, B 10/90, C 10/50, D 10/20; capacity 20; "Do not load item A". The plain
optimum is 190 (A+B) without the rule and **140** with it. Five configurations were run. "Forced"
means the solver's answer was replaced by A+B, with energy −1e9 and a forged `optimal` hint.

- enumeration on, real solver;
- enumeration on, forced;
- enumeration off, forced (MILP reference; the ratio greedy's A+B is discarded);
- no MILP, forced (local search);
- no reference at all, real solver.

In every one:

- the returned load excludes item A and is feasible by both my evaluator and the plain oracle;
- `objective_value` equals the plain value;
- `baseline_objective` ≤ 140 and `solver_objective` ≤ 140, so the 190 is never reported;
- `source` is never `solver` when the solver's answer was wrong;
- the caveat passes `tests/caveat_check.py`, and the banned attribution phrases are absent.

**Other scenarios.**

- **DP forced onto the assisted IR.** `_template_kind` was patched to send the assisted IR to the
  knapsack DP, which reads only the template's data. Its answer is re-checked against the full IR
  and never returned; the returned load excludes item A.
- **Portfolio P1** ("Do not hold the Borneo Plantation Trust", which the greedy picks), under 3
  settings: BPT is never held, and the answer is feasible.
- **Generic G1**, with the forced answer alpha+beta: the result is alpha+gamma = **8.0**, the
  optimum under the rule.
- **Contradictory confirmed model** (capacity 20 with "at least 3 items" of 10 kg): the preview's
  `verification.feasible_exists` is `false`. The job returns `feasible: false` with violations,
  certificate `heuristic`, and the explanation starts with `infeasibility_notice(n)`.

**Fuzz** (seed 20260924): `{instances: 24, refused: 1, runs: 92, infeasible: 16, optimal: 76,
not_solver: 10}`.

- `feasible` matched the plain verdict in 92/92 runs, and every answer was feasible whenever a
  feasible subset existed.
- Every `optimal` certificate (76) equals the plain optimum.
- No `baseline_objective` exceeds the rules' optimum.
- `preview.ir` equals `job.ir` in every run.
- The one refusal is genuinely impossible by brute force.

An exploratory 40-instance run gave 156/156 consistent runs.

### A8 — provenance: VERIFIED

Seven scenarios were run:

- with rules: knapsack, the example, portfolio, generic;
- without rules: ready knapsack, the tsp not_added rule, ready generic.

In all seven, the dry run's `ir.provenance`, the result's `formulation.source` / `prompt_version`
and `formulation.ir.provenance`, and the job row's `prompt_version` are:

- `llm` / `ASSIST_V1` exactly when an added rule exists;
- `template` / None otherwise.

The check itself is always stamped `ASSIST_V1`.

---

## Findings

### AF-1: HIGH — a hard rule "in the model" by citing an enforcing field that does not enforce it

**Tests:**
- `test_a4_af1_a_hard_rule_is_never_in_the_model_by_citing_an_unrelated_limit[knapsack capacity,
  scheduling conflicts + n_slots, portfolio budget_k]`
- `test_a4_af1_end_to_end_the_customers_rule_is_never_silently_broken`
- residual: `test_a4_af1_residual_a_slot_rule_the_data_does_not_hold_is_not_in_the_model`

All are `xfail(strict=True)`. Evidence while open: `test_a4_af1_evidence_the_hollow_label_passes_every_check_today`.

**Repro (HTTP).**
- Data: K1.
- Text: "Choose items to load to maximise the total value. The truck can carry 20 kg. Never load item
  A and item B together."
- Check: R3 (hard) `in_model`, with `model_refs: ["base.capacity"]`.

**What happens.**
- `check_assist` returns 0 issues, the status is **ready**, and there is no mismatch to acknowledge.
- The job returns `selected {item A, item B}`, `feasible: true`, **`certificate: optimal`**,
  objective 190, and **`warnings: []`**.
- The rule-respecting optimum is 150 (A+C).

**Variants, each with 0 issues.**
- Scheduling: "Warehouse stocktake and Safety briefing must never share a slot" cites
  `["base.conflicts", "base.n_slots"]`. The penalised-only field is padded with an unrelated
  enforcing one, which defeats "never scheduling conflicts".
- Portfolio: "Never hold the Borneo Plantation Trust" cites `base.budget_k`.

**Root cause.** `app/llm/assist_checks.py:176` (`_AssistChecker.check_in_model`) sets
`enforced = True` for *any* reference in `ctx.enforcing`, whatever the sentence says. This is the
F-1 class that V4 closed with `HARD_NOT_IMPLEMENTED` ("a base figure quoted from inside its own
sentence"). ASSIST_V1 re-opens it: the figure lives in the data, and no substitute test was added.

**Minimal fix** (`app/llm/assist_checks.py`, `_AssistChecker.check_in_model`, plus a helper; tested
as above). A whole-model limit (`SCALAR_FIELDS`: capacity, budget_k, n_slots) carries a hard rule
only when the rule's sentence states a figure (`check_base_figure` already compares it), or names
no row:

```diff
-            if ref in self.ctx.enforcing:
+            if ref in self.ctx.enforcing and self._carries(r, ref):
                 enforced = True
...
+    def _carries(self, r: Any, ref: str) -> bool:
+        if ref[len("base."):] not in SCALAR_FIELDS[self.kind] or numbers_in(r.quote):
+            return True
+        folded = r.quote.casefold()
+        return not any(re.search(r"(?<!\w)" + re.escape(n.casefold()) + r"(?!\w)", folded)
+                       for n in self.ctx.names if n)
```

**Residual this does not close** (kept as its own xfail). A per-row enforcing field is still
accepted for a rule the data does not hold: "Forklift certification must not run in slot 2" cites
`base.allowed_slots`, while the data allows slots [0, 1, 2]. This is the same residual V4 accepted
for base columns. The review's `in_model` list shows the citation to the customer.

### AF-2: MEDIUM — a contradiction hidden behind a `context` label; a client can skip the acknowledgement the same way

**Tests:** `test_a4_af2_a_text_figure_that_contradicts_the_data_is_never_hidden` and
`test_a3_af2_a_mismatch_check_cannot_be_edited_into_a_ready_one` (both xfail). Evidence:
`test_a4_af2_evidence_end_to_end_ready_and_solved_on_the_datas_figure_without_a_word`.

**Repro.**
- Data: the template's example (capacity 100).
- Text: "Choose items to load to maximise the total value. The truck can carry 120 kg."
- Check: R1 (objective) `in_model` citing `["objective", "base.capacity"]`; R2 filed as `context`
  / `not_added` ("Background about the truck.").

**What happens.**
- 0 issues, 0 warnings, status **ready**, `mismatch_count` 0.
- The job solves on capacity 100, with no line mentioning 120 or the capacity.
- TEXT_SCOPE_WARNING is also absent.

This is exactly what `MismatchNotAcknowledgedError` exists to prevent ("silently settle the
disagreement in the data's favour").

**Client side.** The same three edits turn the example's `mismatch` check into a ready one, and
`POST /v1/jobs` accepts it with **202 and no acknowledgement**.

**Why the model can reach it.** The repair message for `DATA_FACT_UNACCOUNTED` itself suggests
"cite it (base.capacity) from an in_model requirement". Adding it to R1's refs is the cheapest way
to pass.

**Root cause.** `app/llm/assist_checks.py:338` (`check_data_facts`) counts a citation from *any*
`in_model` requirement, the objective sentence included.

**Minimal fix** (`app/llm/assist_checks.py`, `_AssistChecker.check_data_facts`; tested as above).
A fact the model enforces is accounted for only by a hard requirement. Non-enforcing facts
(`risk_aversion`, `conflicts`) may still be cited by the objective sentence.

```diff
-        cited = {ref for r in self.c.requirements if r.status == "in_model" for ref in r.model_refs}
+        cited = {ref for r in self.c.requirements if r.status == "in_model" for ref in r.model_refs
+                 if r.kind == "hard" or ref not in self.ctx.enforcing}
```

With this fix, a `context` label still hides a sentence. But the capacity fact then needs a finding
or a hard citation, and the figure check turns 120 against 100 into a conflict. So the disagreement
surfaces and needs acknowledgement.

### AF-5: MEDIUM — the stamp is a checksum, not a signature

**Tests:** `test_a2_a_coordinated_edit_of_the_confirmation_is_refused[entity + restatement,
exclude -> include, data + recomputed hash]` (xfail). Self-consistency:
`test_a2_note_what_a_coordinated_edit_solves_is_what_the_result_says[3]`, which passes.

**What happens.** Each edit keeps the check consistent with the text and data it is sent with, so
`confirm_assist` accepts it and the job solves a model the customer never previewed:

- exclude item B instead of item A;
- include instead of exclude;
- capacity 30, with the public `sha256` recomputed.

The result does describe what it solved: `formulation.assist`, `review.added` and the IR are the
edited ones. This is the V4-N3/N4 design ("v1 has no signature"). Here, though, it contradicts the
route's stated claim "solved exactly as previewed and only as previewed". A plausible trigger is an
MCP agent that "tidies" the check before passing it back.

**Minimal fix.**
- `app/llm/assist.py`, `stamp`: add `server_mac` = HMAC-SHA256 over `canonical_json` of the stamped
  check, with a server secret. This is a new setting, e.g. `QOPT_ASSIST_SECRET`.
- `ConfirmedAssist`: add the field.
- `app/services/assist.py`, `confirm_assist`: verify it first with `hmac.compare_digest`, and raise
  `FormulationInvalidError` code `ASSIST_SIGNATURE`.

Trade-off: a check then confirms only on servers that share the secret. `test_confirming_needs_no_key`
builds two apps in one process, so it would need one shared secret.

### AF-6: MEDIUM (pre-existing, reachable through the assisted route) — "at least" read as a minimize direction

**Tests:** `test_af6_a_maximise_request_with_two_at_least_bounds_is_read_as_maximise` and
`test_af6_a_maximise_request_is_never_solved_as_a_minimisation` (xfail). Evidence:
`test_af6_evidence_what_the_misread_request_solves`.

**How it misreads.** `app/ir/sense.py:48` scores `\bleast\b` as a superlative worth 2, including
inside the bound "at least k". Two bounds (4) outweigh one "maximise" (3), so
`read_sense("Choose items to load to maximise the total value. Load at least 2 items. Load at least one of item A and item B.")`
returns **`minimize`**.

**Consequences.**
- **False refusal.** On a knapsack, that text is refused with OBJECTIVE_MISMATCH and a false
  explanation ("asks to minimize (least)"). The ASSIST_V1 prompt's own phrase guide recommends
  "at least k" and "at least one of".
- **False acceptance.**
  - Model: GENERIC with `sense: minimize`.
  - Text: "Maximise the value. Stay within the budget. Fund at least 2 projects. Fund at least one
    of alpha and beta."
  - The dry run returns 200 `ready`. The job returns objective **7.0** (the minimum) with
    `certificate: optimal`, but the text asked for the maximum, **9**.
  - Every route shares this direction check.

**Minimal fix.**
- `app/ir/sense.py`, `_MINIMIZE_PATTERNS`: change `\bleast\b` to `(?<!\bat )\bleast\b`. This is a
  fixed-width lookbehind, so "the least cost" still scores.
- Mirror the literal in `SENSE_PATTERNS` in `app/dashboard/index.html`. It is pinned by
  `tests/test_dashboard.py::test_dashboard_sense_patterns_match_the_server_reader`, which fails
  until the mirror is done.
- **Preserve CRLF**: `sense.py` has CRLF line terminators, and rewriting it with pathlib normalises
  them.

### AF-7: MEDIUM — an objective sentence that asks for another objective passes

**Tests:** `test_a4_af7_a_different_objective_is_flagged_or_the_review_states_the_real_one` (xfail).
Evidence: `test_a4_af7_evidence_the_value_is_maximised_under_a_restatement_that_says_weight`.

**Repro.**
- Data: the example (capacity 100).
- Text: "Choose items to load to maximise the total weight. The truck can carry 100 kg."
- Check: R1 (objective) `in_model` citing `["objective"]`. The restatement the customer confirms
  says "maximise their total weight".

**What happens.**
- Status **ready**.
- The job returns a **95 kg** load worth 1650, `certificate: optimal`. A 100 kg load exists.
- No warning mentions the weight or the objective.

Before this route, TEXT_SCOPE_WARNING said the text was only used for the direction. On the assisted
route the label is trusted, and **no field in the server's own words says what the model
optimises**. The review's server-written fields are `prompt_version`, `kind`, `status`, `data` and
`mismatch_count`.

**Minimal fix** (`app/llm/assist_lowering.py`, `build_assist_review`; tested as above). Add a
server-written line, so the customer can compare it with their own sentence:

```diff
+        "optimises": {"direction": template_sense(ctx.kind, ctx.data), "what": ctx.info.summary},
```

`ctx.info.summary` for knapsack is "a subset of items with the largest total value, within one
capacity".

An optional stronger guard (not tested) goes in `check_in_model`: flag an objective requirement
whose quote names a template attribute that the objective does not sum, for example "weight" on
knapsack.

### AF-4: LOW — warning lines carry the model's words for data values

**Tests:** `test_a5_af4_the_disagreement_warning_carries_the_servers_value` and
`test_a5_af4_a_row_finding_warning_carries_the_servers_value` (xfail).

**Repro.**
- The example check's R2 reason is changed to "…the data's capacity is 40". The number 40 is in
  the brief (the Textiles' weight), so the prose check allows it.
- The result warning becomes: `the text and the data disagree (hard requirement R2): "The truck can
  carry 120 kg" - The text says 120 kg; the data's capacity is 40; the model uses the data`.
- The server's 100 appears only in `formulation.review.text_vs_data[0].data[0].value`.
- Similarly, a `not_in_text` finding on the Textiles' weight yields `the data sets weight of
  'Textiles', which the text does not state: The Textiles weigh 25.` The data says 40.

**Root cause.** `app/llm/assist_lowering.py:322` (the conflict line takes only the model's
`reason`) and `:336` (it shows `= value` only for `SCALAR_FIELDS`).

**Minimal fix** (`app/llm/assist_lowering.py`, `assist_scope_warnings`; tested as above).
- Append `; the data holds <field>[ of '<entity>'] = <resolve_pointer value>` for each
  `contradicts_text` finding of the requirement.
- Show `= value` for every numeric resolved value, not only whole-model figures.

### AF-3: LOW — FALSE_CONFLICT only on whole-model figures

**Test:** `test_a4_af3_a_per_row_conflict_whose_figure_equals_the_datas_is_refused` (xfail).

**Repro.** "The item C weighs 10 kg" is filed as `conflicts_with_data`, with a finding
`{weight, item C}` whose data value is 10. The check accepts it with 0 issues, and the result warns
"the text and the data disagree" about a figure they agree on.

**Root cause.** `app/llm/assist_checks.py:228` (`check_conflict`) skips every field outside
`SCALAR_FIELDS`.

**Minimal fix** (`_AssistChecker.check_conflict`; tested as above). For a finding on a per-row
attribute (`self.info.attributes`) with an entity, compare against
`as_fraction(resolve_pointer(self.ctx, field, entity))` with the same `stated <= {wanted, abs(wanted)}`
rule.

---

## Notes (not findings)

- **N-1: rendering and prompt changes without a version bump.**
  - C5b (`9ddc09d`) changed what the brief renders (whole numbers) and the prompt's worked example.
  - The uncommitted edits at the final run change the ASSIST_V1 procedure text (steps 4 and 6) and
    `resolve_pointer`.
  - `ASSIST_PROMPT_VERSION` stayed `ASSIST_V1`, although `assist_brief.py` says "A change to what is
    rendered is a prompt-version change".
  - No check outcome changes, because numbers compare as `Fraction`s, and no V1 check exists outside
    this branch.
  - Decide before merge: bump the version, or relax the rule for unreleased versions.
- **N-2: two counts of "mismatches".**
  - At `d963776`, `review.mismatch_count` counts topics (1 for the example).
  - The acknowledgement warning still said "solved with 3 mismatch(es)".
  - The uncommitted edit to `app/services/assist.py` aligns both on topics.
- **N-3: defence in depth only.** `pipeline._formulate_assisted` (`app/services/pipeline.py:368`)
  does not cross-check the materialised bundle against the confirmed check: neither `bundle.kind`
  vs `check.kind` vs `problem_type`, nor `bundle.data_sha256` vs `check.data_sha256`. V4's
  `lower_bundle` checks the kind. No REST or MCP path reaches this; see the marker tests.
- **N-4: the restatement is model prose.** It may state a data figure wrongly, as long as the number
  appears somewhere in the brief. This is by design for prose. AF-4's fix covers the warnings, the
  only other persistent disclosure.
- **N-5: generic models.**
  - Mandatory facts cover only the first 100 constraints shown (`CONSTRAINTS_SHOWN`).
  - One blanket `{constraints, null}` finding accounts for all of them at once.
- **N-6: C7 (`POST /v1/formulations`)** runs the same `run_dry_run`, and confirmations still go only
  through `POST /v1/jobs`. It was not otherwise audited.

## Things QOPT got right

These held up against every attempt to break them.

1. **No weight can come from the model or the client.**
   - The schemas have no weight field, and extra fields are refused.
   - Every added rule is compiled at the compiler's own proven bound (`method: bound`,
     `separation_certified: true`), the same `M` as the template's constraints.
   - A customer's own hint is never inherited.
2. **Confirmation is deterministic and model-free.**
   - `preview.ir == job.ir` as whole JSON across 5 scenarios × 2 seeds, 3 more (a `data_ref`,
     re-encoded text and data, MCP) and 92 fuzz runs.
   - The fake model got 0 calls when confirming.
3. **Tampering is refused precisely.**
   - 13 single-field tamper classes, 15 text, data, hash, version, template and stamp changes, and
     a changed `data_ref` are refused with the exact code under `confirmed_assist.*`.
   - Nothing is queued, and the model is not called.
   - Harmless re-encodings (CRLF, NBSP, `20.0`) are not mistaken for changes.
4. **The server marker cannot be forged through the API.**
   - Four unmarked rows and one marked row with foreign data all fail.
   - `intake`, `data_file` and `assist_*` cannot be sent, and MCP ignores unknown arguments.
5. **The acknowledgement is server-side on REST and MCP.** It is recorded
   (`review.acknowledged` plus exactly one line), and a ready check records none.
6. **Data values in the review are the server's.** Ten of ten pointers held, even against a model
   that misstates them with brief numbers. Prose numbers are bounded in all four prose fields.
7. **Default routes are untouched.**
   - Byte-identical to the parent commit.
   - Byte-identical with or without a key.
   - TEXT_SCOPE_WARNING exactly once, and no model call.
8. **The assisted disclosure is exact.** Eleven kinds of lines each appear once, the objective-kind
   drop included (V4's F-2 lesson kept). Background is silent, and TEXT_SCOPE_WARNING is never
   emitted.
9. **Added rules bind whoever answers.**
   - Forced wrong solver answers, a discarded greedy baseline, the MILP reference, local search, no
     reference, and even the knapsack DP forced onto the assisted IR: none ever returned a
     rule-breaking answer.
   - 76/76 fuzz `optimal` labels equal the plain optimum.
   - A contradictory model is loud before and after confirmation.
10. **Provenance is exact.** It says `llm` / `ASSIST_V1` exactly when a rule was added, in the IR,
    the result and the job row.
11. **Refusals as impossible are never false.** The fuzz's refused instance has no feasible subset.

## Exit criteria

All eight claims have tests and a label; none are NOT TESTED. Seven findings are open, each pinned
by `xfail(strict=True)`:

| ID | Severity | Tests |
|---|---|---|
| AF-1 | HIGH | 4, plus 1 residual |
| AF-2 | MEDIUM | 2 |
| AF-5 | MEDIUM | 3 |
| AF-6 | MEDIUM | 2 |
| AF-7 | MEDIUM | 1 |
| AF-4 | LOW | 2 |
| AF-3 | LOW | 1 |

Re-run after the fixes:

```
/home/quantum-user/Ameer/.venv/bin/python -m pytest -q -p no:randomly tests/test_honesty_assist.py --runxfail
```

Drop each marker once its test passes.

### pytest tail (worktree, HEAD `d963776` + the builder's uncommitted edits)

```
$ cd /home/quantum-user/Ameer-assist && /home/quantum-user/Ameer/.venv/bin/python -m pytest -q -p no:randomly tests/test_honesty_assist.py
89 passed, 16 xfailed, 1 warning in 35.77s
A7 fuzz tally (-s): {'instances': 24, 'refused': 1, 'runs': 92, 'infeasible': 16, 'optimal': 76, 'not_solver': 10}

$ cd /home/quantum-user/Ameer-assist && /home/quantum-user/Ameer/.venv/bin/python -m pytest -q -p no:randomly
FAILED tests/test_honesty.py::test_g8_benchmark_tables_keep_tabu_beside_every_gpu_row_and_name_the_best_cpu_row
FAILED tests/test_interop_spike.py::test_item4_installed_versions_are_the_pinned_ones
2 failed, 2762 passed, 16 xfailed, 1 warning in 217.81s (0:03:37)
```

The two failures are the known pre-existing ones (the committed bench table's SOLVER_TIMEOUT row,
and the Python 3.10 pin). The 16 xfails are this audit's open findings.

### Status at hand-off (after the runs above)

The builder started fixing AF-6 in the worktree, uncommitted. `app/ir/sense.py` now blanks bound
phrases ("at least 3", "paling sedikit 3") before scoring, and the dashboard's `SENSE_PATTERNS`,
`tests/test_sense.py` and `tests/test_dashboard.py` were updated with it.

- Both AF-6 tests now report `[XPASS(strict)]`: `89 passed, 14 xfailed, 2 failed` for
  `tests/test_honesty_assist.py`. That is the intended signal. Drop the two `xfail` markers on
  `test_af6_*` when this fix is committed.
- **Line endings:** that edit converted `app/ir/sense.py` from CRLF to LF, so the whole file shows
  in the diff. Restore CRLF before committing, unless the change of line endings is intended.

## Resolution (the builder, 2026-09-24, branch `console-llm-assist`)

Every finding is fixed; its tests pass with the `xfail` markers dropped (the evidence tests return
early). Where the fix differs from the minimal one proposed above, this says why.

| ID | Fix | Differs from the proposal |
|---|---|---|
| AF-1 | `check_in_model` counts an enforcing field only when it can carry the sentence (`cannot_carry`): a whole-model figure (capacity, budget_k, n_slots, a custom constraint) not for a sentence about particular rows that states no figure; the template's structure (every city, task or node) not for some of its rows; allowed slots only when the data keeps the tasks named to the slots stated, or out of all of them; a custom constraint only for its own variables or with its figure. Numbers inside row names ("Crate 77") are not stated figures. | Wider: the structure and the custom constraints are covered too, and the `allowed_slots` residual is closed for sentences that enumerate slots (its test passes). A slot rule whose opposite reading the data happens to hold, or phrased relatively ("after slot 1"), is still not caught; the review states what carries every in_model sentence, in the server's words, with the data's value. |
| AF-2 | A whole-model figure is accounted for only by a sentence that states that same figure; any other enforced fact only by a hard requirement it carries. | Stricter: "within the truck's capacity" (a hard sentence with no figure) no longer accounts for the capacity either, so the 120-kg sentence cannot be hidden behind it. The cost is a flag (the customer is shown the data's figure) where the text names a limit without its figure. |
| AF-3 | `FALSE_CONFLICT` also compares a row's own weight, value or expected return. | — |
| AF-4 | A disagreement line adds `the data holds <field> = <server value>`; a finding line shows the server's value for numbers and short lists, and for a field-wide fact names the fact in the server's words. Whole numbers print as written (100, not 100.0). | A bare count (`items: 6`) is not shown, so the finding lines' prefixes are unchanged. |
| AF-5 | `server_mac`: HMAC-SHA256 over the canonical stamped check with the server's key (`QOPT_ASSIST_SECRET`, else a random key kept in `data_dir/assist_signing.key`, mode 0600); `ASSIST_SIGNATURE` at `confirmed_assist.server_mac`. | Verified after the re-check rather than first, so an edit that breaks a check is still named by what it breaks (the A2 tamper tests pin those codes); a self-consistent edit is refused by the signature. |
| AF-6 | Bound phrases ("at least", "at most", "paling sedikit" / "paling banyak" before a number) are blanked before the direction is scored; the console's reader is generated from the same patterns and a node test compares the two readers sentence by sentence. | Blanking rather than a look-behind: it also covers "at the least", several spaces, and the Malay bounds, and it keeps "the least cost" a superlative. |
| AF-7 | `review.optimises` (direction and what the objective adds up, in the server's words); the prompt and catalogue say what each template's objective adds up and that another objective is `not_added`; the console shows the line. | The optional code guard (an objective sentence naming an attribute the objective does not sum) was not added: the server's line is shown beside the customer's sentence instead. |

Also from the QA re-run, not a finding here: every tsp check now accounts for the closed route (the
route comes back to the city it starts from), cited only from a sentence that says so, else named in
a finding. Three of this suite's tsp answers gained that finding.

N-1 (version): ASSIST_V1 was never deployed, so it is settled as V1 rather than bumped;
`ASSIST_PROMPT_VERSION`'s comment now says a deployed version is bumped by any later change.

