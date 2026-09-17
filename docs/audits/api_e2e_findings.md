# API / tenancy / store audit — findings


> **Superseded on one point (2026-09-08): plans/tiers were removed.** This report is a dated
> record and its findings are kept verbatim. Since it was written, the tier table, `TierLimits`,
> `Settings.tier()`, `deps.tier_of()`, the `tenants.tier` column, `SolverBackend.tier_required`
> and the `tier_required` catalog field were deleted: every API key now gets every solver,
> template, the LLM path and the artifacts endpoint, and the only limits left are the
> deployment-wide guards in `docs/SPEC.md` § 8.3. Wherever this report verifies per-plan
> behaviour, read it as history, not as the current contract.

**Auditor:** api-e2e-tester (independent; read-only on `app/`)
**Scope:** SPEC § 3 stages 1 & 7, § 5 (every endpoint), § 8, § 9, § 10, § 11 rows
`test_api_e2e_offline`, `test_auth_metering`, `test_store`.
**Suites:** `tests/test_api_e2e_offline.py`, `tests/test_auth_metering.py`, `tests/test_store.py`
**Mode:** offline (conftest scrubs `ANTHROPIC_API_KEY`), seeded, tmp SQLite per test.
**Run:** `python -m pytest -q tests/test_api_e2e_offline.py tests/test_auth_metering.py tests/test_store.py`
**Result:** 105 tests — **all pass**. Finding A-1 was fixed by api-services-builder and
re-verified here; finding A-3 (raised by platform-checker) was a defect in this suite's own
fixture and is fixed. No open defects.

---

## 1. Findings

| ID | Severity | Label | Area | Repro | Expected vs actual |
|---|---|---|---|---|---|
| A-1 | medium | **VERIFIED (fixed)** | `app/errors.py` `QoptError.problem_dict` | `pytest tests/test_api_e2e_offline.py::test_problem_status_member_is_the_http_status` | **Expected** RFC7807 § 3.1 and the SPEC § 5 example body (`"status": 422`): the `status` member is the HTTP status code as an **integer**. **Actual** the three job 409s serve the *job* status string: `GET /v1/jobs/{id}/result` while queued gives `"status": "queued"`; `GET /v1/jobs/{id}/artifacts` before compile gives `"status": "queued"`; `DELETE /v1/jobs/{id}` on a terminal job gives `"status": "cancelled"` / `"succeeded"`. Every other error class (401/403/404/422/429/500/framework 404/405) is correct. **Fixed:** `problem_dict` now merges `details` first and writes the reserved members over it, and the three 409s carry the job status as `job_status`. Re-run 2026-09-03: `test_problem_status_member_is_the_http_status` passes. |
| A-3 | **none (test defect)** | **VERIFIED (fixed in this suite)** | `tests/test_auth_metering.py::test_usage_rollup_matches_inserted_events_exactly` | Was: pass alone, fail in a full-suite run with `variables_total` 56 vs 41 | **Not a billing defect — the metering path is correct.** The test used the live-worker `client` fixture while inserting two runnable jobs at the repository layer; the worker claimed and genuinely ran them, each writing a legitimate `num_variables = 15` (the knapsack demo model size) on top of the 16 + 25 the test wrote by hand. Purely a timing race: 41 when the assertion beat the worker, 56 with one job finished, 71 with both. **Fixed** by moving the test to `paused_client` (worker never claims) and adding a row-exact, `job_id`-scoped precondition. See § 4 for the proof. |
| A-2 | info | VERIFIED (documented divergence) | `routes_formulate` vs `routes_jobs` | `test_formulate_dry_run_invalid_data_is_422_with_validator_list` | The same invalid template `data` yields **`FORMULATION_INVALID`** (error path `data.items[0].weight`) on `POST /v1/formulate` and **`VALIDATION_ERROR`** (error path `items[0].weight`) on `POST /v1/jobs`. Both are 422 carrying the validator list and both are SPEC-legal (§ 5 dry run: "`FORMULATION_INVALID` carries the validator list"; § 5 submit performs request validation). Recorded so `docs/API.md` documents both codes rather than one. Not a defect — no fix requested. |

### A-1 — root cause and required fix (owner: api-services-builder)

`QoptError.problem_dict` ends with:

```python
if self.details:
    body.update(self.details)
```

`routes_jobs.py` attaches `details={"status": job_status}` to `ResultNotReadyError`
(twice) and to `JobNotCancellableError`, so a caller-supplied extension overwrites a
**reserved** RFC7807 member. SPEC § 5 does ask these 409s to carry the job status
(`409 RESULT_NOT_READY {status}`), so the fix belongs in the renderer, not the routes:

* merge `details` **first**, then set `type` / `title` / `status` / `detail` /
  `error_code` / `stage` / `request_id` (reserved keys always win); **or**
* expose the job status under a non-reserved name (`job_status`) and update SPEC § 5
  and `docs/API.md` to match.

Blast radius: a standard RFC7807 client that branches on `body["status"]` mis-reads a
409, and the member changes type between error classes. The test asserts across all
nine error classes at once, so one fix closes it.

---

## 2. SPEC § 5 endpoint coverage

| Endpoint | Label | Pinned by |
|---|---|---|
| `POST /v1/jobs` → 202 | VERIFIED | `test_fast_path_lifecycle[×5]`, `test_offline_text_lifecycle[×5]`; the `submit()` helper asserts `{job_id, status:"queued", links}` and a uuid4 id |
| `GET /v1/jobs/{id}` → 200 | VERIFIED | `test_fast_path_lifecycle`, `test_result_409_while_queued_and_running` (7 stage rows, `status ∈ {pending,running,done,failed,skipped}`, per-stage `ms`, `created_at`/`started_at`/`finished_at`, `error`) |
| `GET /v1/jobs/{id}/result` → 200 succeeded | VERIFIED | `test_fast_path_lifecycle` via `assert_succeeded_result` (full § 4.4 key set) |
| `GET /v1/jobs/{id}/result` → 200 failed closure | VERIFIED | `test_failed_job_returns_200_closure`, `test_unroutable_text_fails_with_no_llm_available` |
| `GET /v1/jobs/{id}/result` → 409 `RESULT_NOT_READY` | VERIFIED (A-1 fixed) | `test_result_409_while_queued_and_running`, `test_delete_cancels_a_queued_job` |
| `GET /v1/jobs?status=&limit=&cursor=` → 200 | VERIFIED | `test_list_jobs_pagination_with_opaque_cursor`, `test_list_jobs_limit_above_100_is_422`, `test_list_jobs_status_filter`, `test_list_jobs_garbage_cursor_does_not_error` |
| `DELETE /v1/jobs/{id}` → 200 / 409 | VERIFIED (A-1 fixed) | `test_delete_cancels_a_queued_job`, `test_delete_is_409_once_running`, `test_delete_is_409_once_finished`, `test_delete_unknown_job_is_404` |
| `GET /v1/jobs/{id}/artifacts` → 200 pro+ / 403 free | VERIFIED (409 body A-1 fixed) | `test_artifacts_403_on_free`, `test_artifacts_200_on_paid_tiers[pro,enterprise]`, `test_artifacts_before_compile_is_409` |
| `POST /v1/formulate` → 200 | VERIFIED | `test_formulate_dry_run_returns_ir_and_penalty_report_without_a_job[×5]`, `test_formulate_dry_run_offline_text_matches_job_ir` |
| `POST /v1/formulate` → 422 | VERIFIED | `test_unroutable_text_dry_run_is_422`, `test_formulate_dry_run_invalid_data_is_422_with_validator_list`, `test_formulate_dry_run_generic_invalid_model_is_422_formulation_invalid` |
| `GET /v1/templates` | VERIFIED | `test_templates_catalog_shape` (all 8 fields, JSON Schema present, every `example_request` re-submitted through the dry run) |
| `GET /v1/templates/{id}` | VERIFIED | `test_templates_catalog_shape` (single row equals the list row; unknown id → 422) |
| `GET /v1/solvers` | VERIFIED | `test_solvers_catalog_available_to_you_by_tier[free,pro,enterprise]` |
| `GET /v1/usage?from&to&format` | VERIFIED | `test_usage_rollup_matches_inserted_events_exactly`, `test_usage_csv_columns_match_json`, `test_usage_is_tenant_scoped`, `test_completed_job_usage_matches_per_job_usage_block` |
| `GET /healthz` | VERIFIED | `test_healthz_offline` (`mode: "offline"`, version) |
| `GET /readyz` | VERIFIED | `test_readyz_200`, `test_readyz_503_when_db_unreachable` |
| `GET /metrics` | VERIFIED | `test_metrics_exposes_qopt_counters` (`qopt_jobs_total`, `qopt_queue_depth`, `qopt_http_requests_total`, `qopt_solver_ms_total`) |
| `POST /v1/admin/tenants` → 201 | VERIFIED | `test_admin_create_list_patch_tenant` (key shown once, usable immediately) |
| `GET /v1/admin/tenants` | VERIFIED | `test_admin_create_list_patch_tenant` (no key material in any row) |
| `PATCH /v1/admin/tenants/{id}` | VERIFIED | `test_admin_create_list_patch_tenant`, `test_disabled_tenant_is_403`, `test_rotate_or_patch_unknown_tenant_is_422` |
| `POST /v1/admin/tenants/{id}/rotate-key` | VERIFIED | `test_rotate_key_revokes_old_immediately_and_shows_new_once` |
| `GET /v1/admin/usage?from&to&format` | VERIFIED | `test_admin_usage_export_spans_tenants` (JSON + CSV, multi-tenant, date window) |
| `GET /docs`, `GET /openapi.json` | VERIFIED | `test_health_routes_need_no_auth` |
| Framework 404 / 405 | VERIFIED | `test_every_error_is_problem_json_with_request_id` (`NOT_FOUND`, `METHOD_NOT_ALLOWED` rendered as problem+json) |

## 3. Mandate item coverage

| Mandate item | Label | Test |
|---|---|---|
| 401 on missing key | VERIFIED | `test_missing_key_is_401` |
| 401 on unknown key | VERIFIED | `test_unknown_key_is_401` |
| 401 on revoked key | VERIFIED | `test_revoked_key_is_401`, `test_rotate_key_revokes_old_immediately_and_shows_new_once` |
| 403 on disabled tenant | VERIFIED | `test_disabled_tenant_is_403` (403 `FORBIDDEN_TIER`; re-enable restores access) |
| submit → poll → result, 5 templates, fast path | VERIFIED | `test_fast_path_lifecycle[tsp,knapsack,maxcut,portfolio,scheduling]` |
| submit → poll → result, 5 templates, offline `problem_text` | VERIFIED | `test_offline_text_lifecycle[×5]` (each routes to its template, demo-data assumption present) |
| offline formulation byte-identical | VERIFIED | `test_offline_formulation_is_byte_identical` |
| `POST /v1/formulate` returns IR + `compile_preview.penalty_report`, creates no job | VERIFIED | `test_formulate_dry_run_returns_ir_and_penalty_report_without_a_job` (empty job list **and** empty repository listing) |
| dry-run IR equals the IR the job produces | VERIFIED | `test_formulate_dry_run_offline_text_matches_job_ir` |
| artifacts 403 free / 200 pro with `ir, qubo, penalty_report, variable_map, samples_top` | VERIFIED | `test_artifacts_403_on_free`, `test_artifacts_200_on_paid_tiers` (also the 6 `qubo` sub-fields; `ir` equals the result IR) |
| `DELETE` cancels queued (200) | VERIFIED | `test_delete_cancels_a_queued_job` |
| `DELETE` 409 once running / finished | VERIFIED | `test_delete_is_409_once_running` (also asserts `cancel_requested`), `test_delete_is_409_once_finished` |
| `GET /v1/jobs` pagination with an opaque cursor | VERIFIED | `test_list_jobs_pagination_with_opaque_cursor` (3 pages of 2, newest-first, no duplicates, cursor is not a job id) |
| `limit > 100` rejected | VERIFIED | `test_list_jobs_limit_above_100_is_422` (101 → 422, 0 → 422, 100 → 200) |
| result 409 `RESULT_NOT_READY` while running | VERIFIED (A-1 fixed) | `test_result_409_while_queued_and_running` |
| failed job → 200 `{status:"failed", error}` | VERIFIED | `test_failed_job_returns_200_closure` (`COMPILE_ERROR` at `compiling`; not problem+json; no traceback) |
| RFC7807 body shape on every error | VERIFIED (A-1 fixed) | `test_problem_status_member_is_the_http_status`; the other members are verified by `test_every_error_is_problem_json_with_request_id` over 13 error paths |
| `application/problem+json` on every error | VERIFIED | `assert_problem` guards every error assertion in both API suites |
| validator list on validation errors | VERIFIED | `test_validation_error_carries_validator_list` |
| no stack traces in responses | VERIFIED | `test_internal_error_is_opaque_problem_json`; `assert_problem` greps every error body |
| inbound `X-Request-Id` echoed, else uuid4 | VERIFIED | `test_inbound_request_id_is_echoed_else_uuid4` (success, error and 202 paths; body `request_id` equals the header) |
| `problem_text` over 20 000 chars → 422 | VERIFIED | `test_problem_text_over_20000_chars_is_422` (jobs + formulate; exactly 20 000 accepted) |
| `data` over 512 KB → 422 | VERIFIED | `test_data_over_512kb_is_422` |
| unroutable text offline → 422 `NO_LLM_AVAILABLE` naming the five types | VERIFIED | `test_unroutable_text_dry_run_is_422` (422 + `supported_types`), `test_unroutable_text_fails_with_no_llm_available` (job-failure path) |
| `/healthz` mode `offline` | VERIFIED | `test_healthz_offline` |
| `/readyz` 200 | VERIFIED | `test_readyz_200` (plus the 503 path) |
| `/metrics` contains `qopt_jobs_total` | VERIFIED | `test_metrics_exposes_qopt_counters` |
| `/v1/templates` and `/v1/solvers` shapes incl. `available_to_you` by tier | VERIFIED | `test_templates_catalog_shape`, `test_solvers_catalog_available_to_you_by_tier` (hardware "contact sales", never `available_to_you`) |
| `time_limit_s` above the tier cap handled as SPEC states | VERIFIED | `test_time_limit_above_tier_cap_is_clamped_with_warning[free 30, pro 120]` — clamped, job succeeds, warning names the cap; `test_time_limit_zero_or_negative_is_422` |
| every result carries the caveat | VERIFIED | `assert_succeeded_result` on every lifecycle test; `test_caveat_is_persisted_in_result_json` asserts against the persisted `result_json` |
| tenant A cannot read tenant B's job (404, not 403) | VERIFIED | `test_tenant_a_cannot_read_tenant_b_job` (status/result/artifacts/delete), `test_foreign_job_looks_exactly_like_a_missing_one` (bodies identical) |
| rate limit → 429 with `Retry-After` | VERIFIED | `test_free_tier_rate_limit_429_with_retry_after` (exactly 30 allowed, then 429), `test_rate_limit_applies_to_submit_too` |
| jobs/day quota → 429 `QUOTA_EXCEEDED` | VERIFIED | `test_daily_quota_429_quota_exceeded`, `test_quota_counts_the_24th_and_25th_job`, `test_enterprise_quota_is_unlimited` |
| rotate-key: old key 401 immediately, new key works, shown once | VERIFIED | `test_rotate_key_revokes_old_immediately_and_shows_new_once` (also: DB stores only sha256, old row gets `revoked_at`, double rotation) |
| admin routes refuse without `X-Admin-Key` | VERIFIED | `test_admin_routes_refuse_without_admin_key[5 routes × 4 header variants]`, `test_admin_key_prefix_or_case_variant_is_rejected`, `test_admin_disabled_when_no_admin_key_configured` |
| `/v1/usage` rollup math matches inserted `usage_events` exactly, CSV columns | VERIFIED (A-3 fixed) | `test_usage_rollup_matches_inserted_events_exactly` (12 events, exact totals), `test_usage_csv_columns_match_json` |
| failed jobs still bill LLM and solver metrics | VERIFIED | `test_failed_job_bills_solver_metrics` (fails at `explaining`; `solver_wall_ms` + `num_variables` + `job_failed` present), `test_failed_formulation_bills_llm_tokens`, `test_dry_run_failure_bills_llm_tokens` |
| admin export spans tenants | VERIFIED | `test_admin_usage_export_spans_tenants` |
| migrations idempotent (run twice) | VERIFIED | `test_migrations_are_idempotent` (same version, one row per version, data survives, § 8.1 columns + indexes + WAL), `test_schema_version_zero_before_migration` |
| `claim_next` race — exactly one winner | VERIFIED | `test_claim_next_two_threads_exactly_one_wins` (barrier-synchronised), `test_claim_next_many_threads_many_jobs_no_double_claim` (8 threads / 6 jobs), `test_claim_next_is_fifo_by_created_at` |
| `requeue_unfinished` increments attempts mid-run, leaves queued untouched, fails at `attempts > 2` | VERIFIED | `test_requeue_unfinished_semantics`, `test_requeue_poison_guard_boundary` |
| restart re-queue through a second lifespan | VERIFIED | `test_restart_requeues_midrun_job_through_lifespan` (second `create_app(settings)` on the same DB finishes the mid-run job with `attempts == 1`; the never-claimed job keeps `attempts == 0`; demo tenant seeded once) |
| `purge_terminal_older_than` keeps `usage_events` | VERIFIED | `test_purge_keeps_usage_events` (2 old terminal jobs purged; non-terminal and fresh kept; all 6 usage rows kept; rollup still complete; `days <= 0` is a no-op) |
| tenant-scoped reads at the repository layer | VERIFIED | `test_repository_reads_are_tenant_scoped` (`get_job`, `list_jobs`, `cancel_if_queued`, `count_jobs_since`, `rollup`), `test_key_lookup_only_by_hash_and_only_active` |

### Additional checks beyond the mandate (all VERIFIED)

`test_free_tier_forced_offline_even_with_llm_option` · `test_qaoa_on_free_tier_fails_job_with_forbidden_tier`
· `test_explicit_exact_solver_yields_optimal_certificate` · `test_template_limits_enforced_at_submit`
· `test_internal_error_is_opaque_problem_json` · `test_transition_accumulates_stage_timings_and_stamps`
· `test_cancel_if_queued_sets_flag_on_running_jobs` · `test_insert_job_requires_existing_tenant`
· `test_metering_rejects_unknown_metric_and_bad_qty` · `test_list_jobs_keyset_pagination_at_repository_layer`.

### NOT TESTED (out of scope for these suites, with the reason)

| Item | Reason |
|---|---|
| LLM formulation / explanation path (`FORMULATION_LLM_ERROR` 503, token metering from a real call) | No key, by design (§ 11 "all offline"). Owned by `test_formulator.py` with a faked client, and by the pre-GA live suite (§ 11, audit finding W-2). |
| `hardware` backend behaviour | No adapter registered on this deployment; only the catalog row (`available_to_you: false`, "contact sales") is pinned. |
| `SOLVER_TIMEOUT` under a real overrun | Needs a solve slower than the budget; at the tiny instance sizes these suites use it cannot be provoked in seconds. Owned by `test_solvers.py`. |
| Retention worker tick (`PURGE_INTERVAL_S` = 24 h) | The daily loop is not exercised; `purge_terminal_older_than` is tested directly instead. |
| Multi-process claim contention | Single-process by design (§ 10, "No ProcessPoolExecutor"); the thread race is the tested seam. |
| Result correctness / honesty invariants (certificate, sense, repair audits) | Owned by `test_honesty.py` and `test_postprocess.py`; these suites assert shape and presence only. |

---

## 4. Metering over-count question — settled (A-3)

Raised by platform-checker in `docs/audits/platform_check.md`: `variables_total` 56 vs an
expected 41 in a full-suite run, passing in isolation. **Verdict: this suite's fixture was
wrong; `app/services/metering.py` and `app/api/routes_meta.py` are correct. Nothing to route
to api-services-builder.**

### Root cause, with numbers

The test wrote 12 `usage_events` rows by hand — including `num_variables` 16 for `j1` and 25
for `j2`, so 41 — but created those two jobs with `jobs_repo.insert_job(..., request=knapsack_payload())`
**while holding the live-worker `client` fixture**. Both rows land in the queue as ordinary
`queued` jobs with a valid knapsack request, so the worker claims them and runs them for real.
Each completed run legitimately meters the compiled model size, `num_variables = 15`:

| Observed at | `variables_total` | job statuses | explanation |
|---|---|---|---|
| assertion beats the worker (isolated run) | 41 | `queued`, `queued` | 16 + 25, the hand-written rows only |
| one job completed (loaded suite) | **56** | `succeeded`, `queued` | 41 + 15 — exactly platform-checker's number |
| both completed | 71 | `succeeded`, `succeeded` | 41 + 15 + 15 |

The surplus is the worker doing its job on rows the test should never have made runnable. It
is a race on machine load, which is why it reproduced under a full suite and not alone.

### Proof that the metering path does not double-count

One job submitted over HTTP and run to completion, rows grouped by metric for that `job_id`:

| metric | rows | sum |
|---|---|---|
| `num_variables` | 1 | 15.0 |
| `solver_wall_ms` | 1 | 30.0 |
| `baseline_wall_ms` | 1 | 0.0 |
| `job_succeeded` | 1 | 1.0 |

`num_variables` is written exactly once, and 15.0 equals the result's
`solver.n_binary_vars`. `test_completed_job_usage_matches_per_job_usage_block` now asserts
this permanently: it fails if any metric is written more than once for a single job, and pins
the billed variable count to the compiled model size.

### What changed in the suite

* `test_usage_rollup_matches_inserted_events_exactly` now uses `paused_client` /
  `paused_tenants`, so the jobs stay `queued` and the rollup is pure arithmetic over rows the
  test controls. It additionally asserts, before reading `/v1/usage`, that the tenant's
  `usage_events` table holds exactly the 12 `(job_id, metric, qty)` triples written and that
  both jobs are still `queued` — so no other row can enter the sum, whatever else the suite is
  doing. Order-independent by construction.
* `test_completed_job_usage_matches_per_job_usage_block` gained the `job_id`-scoped
  one-row-per-metric guard described above — a real double-count regression would now fail
  here loudly rather than as a flaky arithmetic mismatch.

The three quota tests already used `paused_client`; an audit of both API suites found no other
test that inserts runnable jobs against a live worker.

---

## 5. Test-harness notes

`tests/conftest.py` was extended **additively only** — nothing above the marker
comment was changed. Added:

* `make_tenants(settings)` — the `tenants` fixture body as a plain function, so a
  test that builds its own client can create the same three tenants;
* `paused_client` — a `TestClient` whose worker never claims, by monkeypatching
  `app.store.jobs.claim_next` to return `None`. Jobs stay `queued` deterministically,
  which is what makes the cancel-queued, `RESULT_NOT_READY`, quota and pagination
  tests fast and race-free. The pipeline itself is untouched;
* `paused_tenants` — `tenants` for that client.

Any test that inserts jobs at the repository layer must use `paused_client`, never `client`:
the `client` fixture runs a real worker that will claim and execute those rows and meter them
(finding A-3).

Timing discipline: no test waits on a real solve for more than a few seconds
(slowest is 2.9 s, the 5-city TSP lifecycle). Free-tier keys are used only where the
30 req/min bucket is itself the subject; every polling loop runs on pro or enterprise.
