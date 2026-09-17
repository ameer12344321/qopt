# QOPT SPEC conformance audit


> **Superseded on one point (2026-09-08): plans/tiers were removed.** This report is a dated
> record and its findings are kept verbatim. Since it was written, the tier table, `TierLimits`,
> `Settings.tier()`, `deps.tier_of()`, the `tenants.tier` column, `SolverBackend.tier_required`
> and the `tier_required` catalog field were deleted: every API key now gets every solver,
> template, the LLM path and the artifacts endpoint, and the only limits left are the
> deployment-wide guards in `docs/SPEC.md` § 8.3. Wherever this report verifies per-plan
> behaviour, read it as history, not as the current contract.

Reviewer: spec-conformance-reviewer. Date: 2026-09-03.
Authority: `docs/SPEC.md` v1.1; `docs/QUBO_CORRECTNESS.md` (QC) wins on compiler conflicts (SPEC § 6.1 preamble).
Method: each SPEC row quoted, code cited as `path:line`, literal strings grepped (metric names, error codes, settings names, offline keywords); the app's OpenAPI exported from `app.main.create_app()` and diffed against § 5; the live `emit_formulation` tool schema dumped and walked for closure. Read-only; scratch DB written outside the repo (no `./qopt.db` created).

Verdicts: CONFORMS / DRIFT / MISSING. "DRIFT — recommend SPEC amendment" means the code is defensible or better than the text, but the text does not say what the code does.

---

## 1. File tree (§ 2)

| SPEC line | Code | Verdict | Difference |
|---|---|---|---|
| `run.py … uvicorn.run(app), Windows-safe defaults, env sanity checks` | `run.py:14-59` | CONFORMS | |
| `requirements.txt  Pinned to the installed stack exactly; nothing new` | `requirements.txt` | DRIFT | adds `pytest-timeout==2.4.0` (not in the § preamble stack); consumed by `pyproject.toml:11` `timeout = 600`. Test-only. |
| `pyproject.toml … [tool.pytest.ini_options] (testpaths=tests, asyncio settings)` | `pyproject.toml:7-15` | CONFORMS | no asyncio settings (no pytest-asyncio in the pinned stack) |
| `.env.example  Every QOPT_* setting + ANTHROPIC_API_KEY with comments` | `.env.example` | CONFORMS | all 22 § 8.5 names present |
| `README.md  Product pitch, 5-minute Windows quickstart, offline vs LLM mode, tier table` | — | MISSING | file absent |
| `app/__init__.py  Package marker, __version__ = "1.0.0"` | `app/__init__.py:3` | CONFORMS | |
| `config.py  Settings + lru_cached get_settings(); all tunables (§ 8.5)` | `app/config.py:76-138` | CONFORMS | tier table co-located (`config.py:42-73`), as § 8.3 requires |
| `errors.py  QoptError hierarchy … RFC7807 rendering helper` | `app/errors.py:22-209` | CONFORMS | |
| `security.py  qopt_sk_ + token_urlsafe(32), sha256, constant-time verify` | `app/security.py:13-37` | CONFORMS | |
| `observability.py  X-Request-Id middleware, JSON log helper, counters + /metrics renderer` | `app/observability.py:39-196` | CONFORMS | |
| `ir/__init__.py  Re-exports IR public names` | `app/ir/__init__.py:3-79` | CONFORMS | |
| `ir/model.py  canonical IR + Formulation union; model_json_schema() feeds the strict tool — one schema, one truth` | `app/ir/model.py:83-351` | DRIFT | the schema is post-processed a second time in `app/llm/formulator.py:115-208` before it reaches the tool, so `ir/model.py` is not the last word on the wire schema (detail in checklist 8) |
| `ir/validate.py  semantic lint … machine-readable error list` | `app/ir/validate.py:52-338` | CONFORMS | |
| `store/__init__.py  Re-exports repositories` | `app/store/__init__.py:3-6` | CONFORMS | |
| `store/db.py  connection-per-call, WAL, busy_timeout=5000, versioned inline DDL migration runner` | `app/store/db.py:20-154` | CONFORMS | |
| `store/tenants.py  create, lookup-by-key-hash, rotate, set tier/disabled` | `app/store/tenants.py:27-169` | CONFORMS | |
| `store/jobs.py  insert, atomic claim-next, transitions with timings, artifacts/result JSON, tenant-scoped reads, cursor pagination, cancel-if-queued, requeue-unfinished, purge-older-than` | `app/store/jobs.py:48,88,125,196-223,229,268,314,351,393` | CONFORMS | every listed operation present |
| `store/usage.py  usage_events append + rollup queries` | `app/store/usage.py:18,52,83` | CONFORMS | |
| `templates/__init__.py  Package marker; re-exports base ABC` | `app/templates/__init__.py:8-32` | CONFORMS | also re-exports registry + the five classes (additive) |
| `templates/base.py  ProblemTemplate ABC (§ 4.6)` | `app/templates/base.py:20-70` | CONFORMS | |
| `templates/registry.py  Explicit dict REGISTRY + get_template(); no module scanning` | `app/templates/registry.py:20-56` | CONFORMS | adds `get_demo_data` (§ 9 needs it) |
| `templates/{tsp,knapsack,maxcut,portfolio,scheduling}.py` with the stated baselines | `tsp.py:52` `nearest_neighbour_2opt`, `knapsack.py:45` `ratio_greedy`, `maxcut.py:51` `greedy_local_flip`, `portfolio.py:51` `score_greedy_swap`, `scheduling.py:70` `earliest_feasible_greedy` | CONFORMS | |
| (absent from the tree) | `app/templates/_common.py` | DRIFT — recommend SPEC amendment | undocumented private helper module (`coerce_data`, renderer number policy) |
| `compiler/__init__.py  Re-exports compile_ir, CompiledModel` | `app/compiler/__init__.py:12-41` | CONFORMS | |
| `compiler/encodings.py`, `penalties.py`, `compile.py` | `app/compiler/*.py` | CONFORMS | responsibilities match the tree lines |
| `solvers/__init__.py  Package marker; re-exports base ABC` | `app/solvers/__init__.py:8-32` | CONFORMS | additive re-exports |
| `solvers/base.py  ABC + SolveParams/SolveResult` | `app/solvers/base.py:17-64` | CONFORMS | field drift recorded in checklist 5 |
| `solvers/exact.py`, `annealer.py`, `qaoa.py`, `select.py` | `exact.py:37`, `annealer.py:71`, `qaoa.py:107`, `select.py:33-229` | CONFORMS | |
| (absent from the tree) | `app/solvers/_common.py` | DRIFT — recommend SPEC amendment | undocumented private helper (TOP_K, seed reduction, SampleSet reading, library-error wrapping) |
| `postprocess/__init__.py  Re-exports postprocess entry point` | `app/postprocess/__init__.py:136` | CONFORMS | the orchestrator itself lives in `__init__.py` rather than a leaf module — the entry point is where the tree says |
| `postprocess/{decode,feasibility,repair,baseline}.py` | present, responsibilities match | CONFORMS | |
| `llm/client.py  ONLY module importing anthropic` | `app/llm/client.py:76` (grep across `app/`: sole import) | CONFORMS | |
| `llm/{prompts,formulator,explainer,offline}.py` | present | CONFORMS | |
| `api/{deps,schemas,routes_jobs,routes_formulate,routes_templates,routes_meta,routes_admin}.py` | present; endpoint sets match the tree lines | CONFORMS | |
| `services/{pipeline,worker,metering}.py` | present | CONFORMS | |
| `app/main.py  factory: lifespan (migrate, seed+print demo key, re-queue, start workers), routers, RFC7807 handlers, request-id wiring` | `app/main.py:115-205` | CONFORMS | |
| `scripts/create_tenant.py`, `scripts/demo.py` | `scripts/create_tenant.py:21-36`, `scripts/demo.py:136-205` | CONFORMS | |
| `tests/conftest.py  tmp SQLite, offline forced, key scrubbed, TestClient with lifespan, seeded tenants, submit_and_wait` | `tests/conftest.py:35-124` | CONFORMS | |
| `tests/test_store.py  Migration runner, claim-next atomicity, tenant scoping at the repository layer, requeue/purge behavior` | `tests/test_store.py` (15 tests, 395 lines) | CONFORMS | |
| `tests/test_api_e2e_offline.py  Full HTTP lifecycle offline: 401/403, submit->poll->result per template, dry-run formulate, artifacts gating, cancel, pagination, RFC7807 shape, request-id echo` | `tests/test_api_e2e_offline.py` (48 tests, 815 lines) | CONFORMS | |
| `tests/test_auth_metering.py  Tenant isolation (A cannot read B, 404), quota/rate-limit rejections, key rotation (old key dies), usage rollup math incl. CSV` | `tests/test_auth_metering.py` (22 tests, 463 lines) | CONFORMS | |
| (absent from the tree) `tests/test_smoke.py`, `test_interop_spike.py`, `test_compiler_{fuzz,metamorphic,differential}.py`, `test_honesty.py`, `test_request_id.py`, `test_pipeline_resilience.py` | present | CONFORMS | the spike is mandated by § 12-0 and the three compiler suites by QC § 5; the other four are additive suites covering § 1 honesty requirements, the § 5 request-id contract and § 10 crash containment |
| `docs/API.md` | — | MISSING | |
| `docs/TEMPLATES.md` | — | MISSING | |
| `docs/ADDING_A_TEMPLATE.md` | — | MISSING | |
| `docs/OPERATIONS.md` | — | MISSING | |
| `docs/QUANTUM_HONESTY.md` | — | MISSING | |
| (absent from the tree) `docs/AGENTS.md`, `docs/INTEROP_NOTES.md`, `.claude/agents/*` | present | DRIFT — recommend SPEC amendment | build-process artefacts, not product surface |

## 2. State machine (§ 3)

| SPEC line | Code | Verdict | Difference |
|---|---|---|---|
| `queued → formulating → compiling → solving → postprocessing → explaining → succeeded` | `app/services/pipeline.py:54-60` (`PIPELINE_STAGES`), `:518-533`; `app/api/schemas.py:33-36` lists exactly `queued, formulating, compiling, solving, postprocessing, explaining, succeeded, failed, cancelled` | CONFORMS | status vocabulary is the nine SPEC names, string for string |
| `↘ failed (any stage, with {error_code, stage})` | `pipeline.py:546-553`: `set_error({"error_code","detail","stage"})` then `transition(status="failed")` | CONFORMS | |
| `queued → cancelled (via DELETE)` | `app/store/jobs.py:314-348` (`cancel_if_queued`, atomic `BEGIN IMMEDIATE`); `app/api/routes_jobs.py:253` | CONFORMS | running jobs get `cancel_requested=1` and abort between stages (`pipeline.py:485-493`), which § 5's DELETE row explicitly allows |
| `persisted; every transition stamps wall-ms into stage_timings` | `jobs.py:161-165` accumulates into `stage_timings_json[stage_name]`; called from `pipeline.py:485-500` (`_advance`), `:530-533` (succeeded), `:550-552` (failed) | CONFORMS | the claim transition `queued→formulating` stamps `started_at` only (`jobs.py:105-109`) — correct, no stage has elapsed yet |
| `GET /v1/jobs/{id} … stages: [{name, status, ms}]` (§ 5) against the § 3 stage headings | `routes_jobs.py:126-167` + `pipeline.py:63` `STATUS_STAGES = ("submit",) + PIPELINE_STAGES + ("complete",)` → `submit, formulating, compiling, solving, postprocessing, explaining, complete` | CONFORMS | These are the § 3 stage headings (Stage 1 SUBMIT … Stage 7 COMPLETE), not status values, and § 5 does not enumerate the `name` field. Not a drift. |
| (unspecified) per-row `status` vocabulary | `schemas.py:112` `pending\|running\|done\|failed\|skipped` | DRIFT — recommend SPEC amendment | § 5 names the field but never its values; clients polling stage rows have no contract |

## 3. Formulation routing order (§ 3 stage 2)

| SPEC line | Code | Verdict | Difference |
|---|---|---|---|
| `Route chosen deterministically, in this order` | `pipeline.py:150-199` (`_route_formulation`), mirrored for the dry run in `app/api/routes_formulate.py:29-49` | CONFORMS | both routers apply the same order |
| `1. Fast path: problem_type names a template AND data supplied → template.data_model validates data → template.build_ir(data)` | `pipeline.py:160-162` → `app/llm/formulator.py:302-325`; data also validated at submit time (`routes_jobs.py:34-48`) so a bad payload is a 422, not a failed job | CONFORMS | |
| (not in SPEC) | `pipeline.py:165-183`: `problem_type == "generic"` + `data` is parsed as a `GenericFormulation` and lowered without any LLM | DRIFT — recommend SPEC amendment | an extra zero-token branch ahead of the LLM path; `formulation.source` is recorded as `"template"` for a customer-authored generic model (`pipeline.py:176`), stretching the `llm\|template\|offline` vocabulary of § 4.1/§ 4.4 |
| `2. LLM path: problem_text present AND key configured AND tier allows LLM AND options.llm != "offline"` | `pipeline.py:192-195`; identical predicate at `routes_formulate.py:47` | CONFORMS | conjunction and order exact |
| `→ one messages.create (§ 4.3) with a single forced strict tool emit_formulation` | `formulator.py:408-424`; `app/llm/client.py:254-256` sets `tool_choice={"type":"tool","name":…}` | CONFORMS | |
| `The LLM prefers emitting a template instance … falls back to kind: "generic" only when no template fits` | `app/llm/prompts.py:31` (system rules), `formulator.py:61-66` (tool description) | CONFORMS | |
| `Validation: pydantic parse → ir/validate.py semantic lint. On failure, ONE repair round-trip … second failure → failed with FORMULATION_INVALID` | `formulator.py:76` `MAX_REPAIR_ROUNDS = 1`; `:429-457`; `:436-446` raises `FormulationInvalidError` carrying the issue list | CONFORMS | |
| `3. Offline path: no key / offline forced → keyword router → template formulator with regex data extraction, else bundled demo data (assumption "demo data used") … unroutable text → failed with NO_LLM_AVAILABLE listing supported offline types and the template+data alternative` | `pipeline.py:198-199`; `app/llm/offline.py:319-340`, `:27` (`"demo data used (offline mode)"`), `:97-106` | CONFORMS | assumption string matches § 9's wording exactly |
| `Template instances are lowered to IR via template.build_ir(data); generic instances ARE an IR after normalization` | `formulator.py:271-294` (`lower_formulation`), `app/ir/model.py:285-303` (`to_ir`) then `validate_ir` | CONFORMS | |
| `The validated IR (+ formulation_source, prompt_version) is persisted on the job` | `pipeline.py:220-222` (`set_ir`, `set_prompt_version`); source travels inside `ir.provenance` (`model.py:78-80`) and is echoed at `pipeline.py:410` | CONFORMS | |

## 4. CompiledModel, penalty_report, verification (§ 3 stage 3; QC § 2 Phase 8)

| SPEC / QC line | Code | Verdict | Difference |
|---|---|---|---|
| `compiler.compile_ir(ir, tier_caps)` | `app/compiler/compile.py:1048-1054` `compile_ir(ir, *, settings=None, max_vars=None, witness=None)` | CONFORMS | `max_vars` is the tier cap; `witness` feeds QC V6 |
| `"bqm": dimod.BinaryQuadraticModel  # BINARY vartype; the QUBO (normalized)` | `compile.py:256`, built at `:505-512` with `vartype=dimod.BINARY` | CONFORMS | |
| `"variable_map": VariableMap  # invertible` | `compile.py:257`; `app/compiler/encodings.py:187-306` | CONFORMS | |
| `"penalty_report": [{"constraint": label, "type": t, "M": float, "method": "bound\|hint"}]` | `compile.py:1031-1046` emits `constraint, type, M, method, scale_d, separation_certified, margin, slack_bits` | CONFORMS (QC Phase 8 / V5 extension) | QC V5 mandates `{M, method, scale_d, separation_certified, margin}`; `slack_bits` is one further additive key, and `method` also takes `"vacuous"` (QC Phase 3.4, `app/compiler/penalties.py:455`). SPEC § 3's four-key line should be amended to the QC shape. |
| `"n_binary_vars": int` · `"norm_scale": float` · `"offset": float` · `"warnings": [...]` | `compile.py:259-262` | CONFORMS | warning text matches § 6.1-6 (`penalties.py:525`) |
| (not in SPEC) `verification, offset_exact, norm_scale_exact, snap_max_denom, constraint_forms, exact_polynomial` | `compile.py:263-268` | DRIFT — recommend SPEC amendment | `verification` is mandated by QC Phase 8; the other four are internal exact-arithmetic carriers and are never serialized (`to_summary_dict` `compile.py:288-313`) |
| QC Phase 8 `"verification": {energy_identity_checks, exhaustive, witness_checked, separation_certified, float_cast_bound, granularity[{constraint, scale_d, snapped}]}` | `compile.py:994-1023` | DRIFT — recommend QC amendment | all six QC keys present; nine additive keys (`constraints_certified, float_resolution_ok, float_resolution_basis, objective_granularity, optimality_tolerance, energy_identity_tolerance, ground_state_optimal, feasible_exists, witness_source`) and `granularity` rows carry an extra `scaled` flag |
| QC Phase 8 `"separation_certified": true,  // AND over constraints` | `compile.py:1006-1008` `bool(all_certified and resolution_ok is True and feasible_exists is not False)`; the plain AND-over-constraints value is kept under the new key `constraints_certified` (`:1002`) | DRIFT — recommend QC amendment | The documented field name now carries a **stricter** meaning, with two extra conditions beyond the AND over constraints: the float artifact must be *proven* able to resolve the objective (`resolution_ok is True` — unknown resolution no longer licenses it), and the model must not be *proven* infeasible (`feasible_exists is not False`, since T3 is conditional on a feasible point existing; undetermined feasibility above the exhaustive size stays non-blocking). Customer effect: models whose objective is not decimal-snappable and that are above `verify_exhaustive_max` can no longer reach `quality.certificate == "optimal"` through § 3 stage 5 rule (a) — `app/postprocess/__init__.py:313` reads exactly this flag. Strictly safer (never claims optimality it cannot prove) and a warning explains it (`compile.py:959-968`), but QC's stated semantics for the field no longer hold; QC Phase 8 should define both keys. |
| QC Phase 8 `"float_cast_bound": 3.1e-13,  // ε_total · norm_scale, objective units` | `compile.py:1009` `_render_up(fm.eps_total_norm * fm.norm_scale)`; helper `compile.py:316-321` nudges to the next float up when the exact value would be under-reported | CONFORMS | same quantity, rendered so the printed float is itself a valid upper bound; `optimality_tolerance` (`:1008`) and `energy_identity_tolerance` (`:1010`) use the same rule and `objective_granularity` (`:1007`) rounds down. Conservative rendering of documented bounds. |
| QC Phase 8 `surfaced through /v1/formulate compile-preview and /v1/jobs/{id}/artifacts` | `app/api/routes_formulate.py:108-112`; `pipeline.py:270-278`; schemas `app/api/schemas.py:181,210` | CONFORMS | |
| QC V6 `feasible witness ... assert its un-scaled energy equals its IR objective` (a witness that violates the original constraints is a hard `COMPILE_VERIFY_FAILED`) | `compile.py:917-954`; the caller now pre-audits the witness and passes it on only when feasible, degrading a buggy template baseline to a warning instead of aborting the job (`app/services/pipeline.py:245-262`) | CONFORMS | closes the gap against § 3 stage 5, where the same bad baseline is discarded with a warning one stage later; the compiler-side invariant is unchanged |
| § 6.1-7 `Any failure → COMPILE_ERROR (COMPILE_VERIFY_FAILED) — never emit unverified math` | `compile.py:353-365` (`details.reason = "COMPILE_VERIFY_FAILED"`, customer message "contact support and quote your request id"); raised from V1 `:778-786`, V2 `:799`, V3 `:822`, V4 `:871,:915`, V6 `:923-953` | CONFORMS | rendering changes do not touch the gate; V5 remains a certificate, not a gate (QC Phase 7) |

## 5. SolveParams / SolveResult (§ 3 stage 4)

| SPEC line | Code | Verdict | Difference |
|---|---|---|---|
| `SolveParams = {"seed": int\|None, "num_reads": int\|None, "shots": int\|None, "qaoa_reps": int, "time_limit_s": float}` | `app/solvers/base.py:17-29` | DRIFT — recommend SPEC amendment | extra field `constrained: bool = False` (`base.py:29`), set by the pipeline from the penalty report (`pipeline.py:294-303`). It is the switch that selects the § 7.2 constrained `num_reads` formula, so the SPEC contract for a hardware-adapter author is incomplete without it. |
| `SolveResult = {"samples": [(bit_dict {qubit_name: 0\|1}, energy, occurrences)]  # ≤ 20 distinct, ascending energy` | `base.py:32-45`; `app/solvers/_common.py:20` `TOP_K = 20`, `:133-137` sorts ascending with an explicit bit-pattern tie-break and truncates | CONFORMS | |
| `"best_energy", "wall_ms", "backend", "params_used", "certificate_hint": "optimal"\|"heuristic"` | `base.py:40-45`; `exact.py:92` (`"optimal"`), `annealer.py:210` / `qaoa.py:215` (`"heuristic"`) | CONFORMS | |
| `select.choose_solver(n_binary_vars, options.solver, tier) → backend.solve(bqm, params)` | `pipeline.py:292` then `:305` | CONFORMS | |

## 6. Result object (§ 4.4)

| SPEC key | Code | Verdict | Difference |
|---|---|---|---|
| `"job_id": "…", "status": "succeeded"` | `app/services/pipeline.py:396-397` | CONFORMS | |
| `"solution": {domain, assignments, source, feasible, violations, repair_applied, repair_log}` | `app/postprocess/__init__.py:346-354` | CONFORMS | all seven keys, no others |
| `"source": "solver\|repaired_solver\|classical_baseline"` | `app/postprocess/__init__.py:55-57` (`SOURCE_SOLVER="solver"`, `SOURCE_REPAIRED="repaired_solver"`, `SOURCE_BASELINE="classical_baseline"`) | CONFORMS | |
| `"violations": []` rows `{label, type, lhs, rhs, slack}` (§ 6.2) | `app/postprocess/feasibility.py:68-76` | CONFORMS | exactly these five keys, floats |
| `"objective_value"  # TRUE IR objective in the ORIGINAL sense, never penalized energy` | `app/postprocess/__init__.py:318-319`; recomputed from the IR at `decode.py:140-142`; energy is provenance only (`decode.py:128`) | CONFORMS | |
| `"kpis": {…, "baseline_comparison": {…, "improvement_pct"}}` | `app/postprocess/__init__.py:331-335` → `{baseline_objective, solution_objective, improvement_pct}` | CONFORMS | SPEC's example uses a template-named key (`baseline_total_distance`); the code uses generic names. Recommend SPEC amendment to the generic shape. |
| `"quality": {"certificate", "baseline_method", "baseline_objective", "gap_vs_baseline", "optimal_objective"}` | `app/postprocess/__init__.py:336-345` | DRIFT — recommend SPEC amendment | three extra customer-visible keys: `gap_vs_baseline_pct`, `baseline_feasible`, `solver_feasible`. `gap_vs_baseline_pct` is the "relative form included when \|baseline_objective\| > 1e-9" that § 3 stage 5 promises but never names; the other two are new. |
| `"explanation": {"text", "generated_by": "claude\|template", "caveat"}` | `pipeline.py:402-406`; `app/llm/explainer.py:47` (`Literal["claude","template"]`), set at `:303,325,337` | CONFORMS | |
| § 3 stage 6 `a numeral post-check extracts every number token from the prose and verifies membership in the machine payload (rendered at 0-4 decimal precisions); on any miss discard and use the template renderer, add a warning` | `app/llm/explainer.py:56-72` (the token regex now also matches letter-adjacent figures — currency prefixes `RM999`, unit suffixes `5kg`, scientific notation `1e6` — with real identifiers such as `x_0_1`, `FORMULATOR_V1`, `claude-opus-5` and ISO dates exempted afterwards); check and fallback at `:111-122`, `:316-325` | CONFORMS | earlier revisions skipped letter-adjacent figures, which is the register a business explanation actually uses; "every number token" now holds literally |
| caveat text (§ 3 stage 6 block quote) | `explainer.py:29-33` | CONFORMS | verbatim, appended server-side at `:343`, never LLM-authored |
| infeasible-case prepended notice (§ 3 stage 6) | `explainer.py:36-41`, prepended at `:340-341` | CONFORMS | verbatim |
| `"formulation": {"ir", "assumptions", "source": "llm\|template\|offline", "prompt_version": "FORMULATOR_V1\|null"}` | `pipeline.py:407-412`; `app/llm/prompts.py:23` `PROMPT_VERSION = "FORMULATOR_V1"` | CONFORMS | see checklist 3 for the `"template"` labelling of customer-authored generic models |
| `"solver": {"backend", "n_binary_vars", "params", "best_energy", "wall_ms", "mode": "simulated"}` | `pipeline.py:413-420`; `pipeline.py:65` `SOLVER_MODE = "simulated"` | CONFORMS | `params` carries the whole `params_used` dict (seed/num_reads plus backend diagnostics), which the SPEC's `{...}` allows |
| `"usage": {"llm_input_tokens", "llm_output_tokens", "solver_wall_ms"}` | `pipeline.py:421-425` | CONFORMS | exactly three keys |
| `"warnings": []` | `pipeline.py:426` (deduped, `:430-436`) | CONFORMS | |
| Sense of report (H-4): `objective_value`, `kpis`, `quality.baseline_objective`, `gap_vs_baseline`, `optimal_objective` in the ORIGINAL sense; gap invariant "positive = beat the baseline" in both senses | `app/postprocess/__init__.py:91-94` (`_report_sign`), `:318-327`; maximize golden pinned by `tests/test_postprocess.py:574-592` | CONFORMS | |

## 7. IR contract (§ 4.1)

| SPEC line | Code | Verdict | Difference |
|---|---|---|---|
| top-level keys `ir_version, problem_type, sense, original_sense, variables, objective, constraints, decode_spec, assumptions, provenance` | `app/ir/model.py:83-101` | CONFORMS | field for field |
| `Constraint types: linear_eq, linear_le, linear_ge (use terms+rhs), one_hot (use group), exactly_k (use group+k)` | `model.py:25,63-70`; per-type presence enforced at `app/ir/validate.py:160-278` | CONFORMS | |
| `name pattern ^[A-Za-z][A-Za-z0-9_]{0,63}$` | `model.py:23` `NAME_PATTERN`, applied at `model.py:42` and re-checked in lint (`validate.py:60-67`) | CONFORMS | |
| `≤ 256 vars, ≤ 512 constraints, ≤ 20 000 quadratic terms` | `validate.py:21-23` (`MAX_VARIABLES=256`, `MAX_CONSTRAINTS=512`, `MAX_QUADRATIC_TERMS=20000`), enforced `:74-98`; mirrored in the union at `model.py:279,281` | CONFORMS | pinned by `tests/test_ir_validate.py:482` |
| lint: `every referenced var declared; no NaN/inf; finite rhs; per-type field presence; ≥1 objective term or constraint; duplicate names rejected` | `validate.py:28-38` (codes), `:100-302` | CONFORMS | extra codes `DUPLICATE_GROUP_MEMBER` (mandated by QC Phase 1), `DUPLICATE_LABEL`, `INVALID_NAME` |
| `sense normalization to minimize` with `original_sense` kept | `validate.py:305-325` | CONFORMS | |
| `Errors return as a machine-readable list [{code, path, message}] reused verbatim by the API (422) and the LLM repair loop` | produced `validate.py:41-42`; raised into `errors` at `:333-337`; rendered verbatim into the RFC7807 body at `app/errors.py:54-55`; fed verbatim to the model at `app/llm/formulator.py:435,455` and `:351-370` | CONFORMS | same list object on both paths |
| `tier max_vars enforced after compile` | `app/compiler/compile.py:1103-1109` (after slack synthesis, before penalties); second gate in `app/solvers/select.py:132-149` | CONFORMS | |

## 8. Tool schema (§ 4.2)

Live dump of `build_emit_formulation_tool()` on the project interpreter: `name=emit_formulation`, `strict=True`; root `{"type":"object","properties":{"formulation":…},"required":["formulation"],"additionalProperties":false,"$defs":{…21 defs…}}`; `formulation.anyOf` = six `$ref` branches (`TspFormulation, KnapsackFormulation, MaxCutFormulation, PortfolioFormulation, SchedulingFormulation, GenericFormulation`). A recursive walk of every node found **no** object lacking `additionalProperties: false` or `required`.

| SPEC line | Code | Verdict | Difference |
|---|---|---|---|
| `Generated by Formulation.model_json_schema() from a discriminated pydantic union (discriminator: "kind") — the SAME models validate the response` | `app/ir/model.py:306-351`; response validated by the same models at `app/llm/formulator.py:245-260` | CONFORMS | raw schema confirmed to carry `oneOf` + `discriminator` |
| `Declared with strict: true (requires additionalProperties: false and required throughout)` | `formulator.py:203-208` (`"strict": True`); closure applied at `:159-165`, root at `:195-202`; walk clean | CONFORMS | |
| `"input_schema": {"oneOf": [ …branches… ]}` — the union at the root | `formulator.py:189-208` wraps the union under a root object property `formulation`, and `:137-147` rewrites `oneOf → anyOf` and drops `discriminator` | DRIFT — recommend SPEC amendment | The SDK's `ToolParam.input_schema` typed form requires a root `type: "object"`, and `anyOf` is the supported combinator. `parse_formulation` accepts both the wrapped and the bare payload (`formulator.py:249-251`), so validation is unaffected. § 4.2's "conceptual shape" should be restated as the wrapped/`anyOf` form. |
| branch shape `{"type":"object","additionalProperties":false,"required":["kind","data","assumptions"],"properties":{"kind":{"const":"tsp"},"data":{…},"assumptions":{…}}}` | dump: each template def has exactly `required: [kind, data, assumptions]`, `additionalProperties: false`; `const` rendered as a one-value `enum` (`formulator.py:151-154`) | CONFORMS | `const → enum` is an equivalent restatement |
| generic branch `required ["kind","sense","variables","objective","constraints","decode_spec","assumptions"]` | dump: `GenericFormulation.required` is exactly that list | CONFORMS | |
| `"constraints" … items required ["label","type","terms","group","rhs","k","penalty_hint"]` | dump: `Constraint.required` is exactly that list | CONFORMS | |
| `"decode_spec" … "shape": {"enum": ["selection","partition","generic"]}` | dump: `GenericDecodeSpec.properties.shape.enum == ["selection","partition","generic"]` | CONFORMS | |
| `"type": {"enum": ["linear_eq","linear_le","linear_ge","one_hot","exactly_k"]}` | dump: `Constraint.properties.type.enum` == those five | CONFORMS | |
| numeric/length keywords on the wire: `"maxItems": 256 / 512 / 20`, `"pattern": "^[A-Za-z][A-Za-z0-9_]{0,63}$"`, `"minimum": 0`, `"exclusiveMinimum": 0`, `"minItems": 1` | `formulator.py:167-186` keeps `minItems ∈ {0,1}` and supported string formats but folds `maxItems`, `pattern`, `minimum`, `exclusiveMinimum`, `maximum`, `multipleOf`, `minLength`, `maxLength` into the node `description` — dump shows `"description": "{maxItems: 256}"` on `variables` and `"{pattern: ^[A-Za-z][A-Za-z0-9_]{0,63}$}"` on `Variable.name` | DRIFT — recommend SPEC amendment | These bounds are no longer grammar-enforced by the API; the model is only *asked* to respect them in prose. They are still enforced by pydantic when the response is validated (`model.py:42,279,281`; `Constraint.k ge=0`, `penalty_hint gt=0` at `model.py:69-70`), and a violation becomes a `SCHEMA_ERROR` that drives the one repair round (`formulator.py:228-242`). Mirrors the SDK's own `transform_schema` policy, but § 4.2 depicts a stricter wire contract than ships. |

## 9. LLM call (§ 4.3)

| SPEC line | Code | Verdict | Difference |
|---|---|---|---|
| `One client.messages.create(model, max_tokens=settings.llm_max_tokens_formulate (8192), system=[...], messages=[{"role":"user",…}], tools=[EMIT_FORMULATION_TOOL], tool_choice={"type":"tool","name":"emit_formulation"})` | `app/llm/client.py:220-256`; `formulator.py:417-424` passes `settings.llm_max_tokens_formulate`; default `app/config.py:93` = 8192; model from `config.py:92` (`claude-opus-5`) via `client.py:192-194` | CONFORMS | |
| `No temperature/top_p — sampling params are removed on Opus 5. Thinking is adaptive by default; omit the thinking param.` | `client.py:220-233` builds the only kwargs dict; grep across `app/llm/`: `temperature`, `top_p`, `top_k`, `thinking` appear solely in comments (`client.py:30-31,226-227`) | CONFORMS | pinned by `tests/test_formulator.py:394` (`SAMPLING_PARAMS` absent from both calls) |
| `System prompt (FORMULATOR_SYSTEM_V1, static text first with cache_control: {"type":"ephemeral"} on the static block)` | `app/llm/prompts.py:25` `CACHE_CONTROL = {"type": "ephemeral"}`, applied to both system blocks at `:91-96` | CONFORMS | second breakpoint on the few-shot block is additive and documented in the module docstring |
| `… one worked few-shot (example_text → example_formulation) per registered template, pulled automatically from the registry` | `prompts.py:71-88` iterates `TEMPLATE_IDS` in registry order | CONFORMS | pinned by `tests/test_formulator.py:284-295` |
| `guard stop_reason == "refusal" (surface FORMULATION_LLM_ERROR, retryable) before reading content` | `client.py:302-314`, called before content is read at `:258` and `:298` | CONFORMS | |
| `server-side fallbacks via the beta channel (betas=["server-side-fallback-2026-07-01"], fallbacks="default") with runtime feature-detection — any SDK/API rejection falls back to the plain call (settings.llm_fallbacks, default on)` | `client.py:58-59,316-358`; `TypeError` → plain call, `BadRequestError` → plain call; `config.py:96` default `True` | CONFORMS | |
| `Retries: SDK default max_retries=2 on 429/5xx; typed exception chain (RateLimitError → APIStatusError → APIConnectionError) mapped to customer-readable errors … never a hung job` | `client.py:213-216` (constructs `Anthropic(api_key, timeout=llm_timeout_s)` without overriding `max_retries`, i.e. the SDK default 2); chain at `:380-420` in exactly that order | CONFORMS | timeout from `config.py:95` (90 s) |
| `Repair loop: on validation failure append the assistant tool_use turn + a user tool_result (is_error: true) containing the error list; max 1 repair round` | `formulator.py:351-370` (`is_error: True`, JSON body carrying `errors`), appended at `:451-457`; `:76` `MAX_REPAIR_ROUNDS = 1` | CONFORMS | pinned by `tests/test_formulator.py:377-446` (exactly two calls) |
| `Explainer call: plain text, max_tokens=settings.llm_max_tokens_explain (1500), same model` | `app/llm/explainer.py:310-315` (no `tools`); `config.py:94` = 1500 | CONFORMS | |
| `Token usage from response.usage metered on every call, both stages` | `client.py:107-116` (input = `input_tokens + cache_creation_input_tokens + cache_read_input_tokens`); metered at `pipeline.py:213,227-237` (formulate, including the failure path `:206-211`) and `:379` (explain); dry run at `app/api/routes_formulate.py:52-61` | CONFORMS | |

## 10. REST (§ 5)

OpenAPI export from `app.main.create_app().openapi()` — 19 operations:
`GET /healthz`, `GET /readyz`, `GET /metrics`, `POST /v1/jobs`, `GET /v1/jobs`, `GET /v1/jobs/{job_id}`, `DELETE /v1/jobs/{job_id}`, `GET /v1/jobs/{job_id}/result`, `GET /v1/jobs/{job_id}/artifacts`, `POST /v1/formulate`, `GET /v1/templates`, `GET /v1/templates/{template_id}`, `GET /v1/solvers`, `GET /v1/usage`, `POST /v1/admin/tenants`, `GET /v1/admin/tenants`, `PATCH /v1/admin/tenants/{tenant_id}`, `POST /v1/admin/tenants/{tenant_id}/rotate-key`, `GET /v1/admin/usage`.
Diff against § 5: **exactly the specified set — no undocumented route, no missing route.**

| SPEC line | Code | Verdict | Difference |
|---|---|---|---|
| `Auth: X-API-Key on every /v1 route except health/meta; admin routes use X-Admin-Key` | `app/api/deps.py:82-99` (require_tenant), `:102-114` (require_admin); every /v1 handler depends on rate_limit which depends on require_tenant; admin router-level dependency `app/api/routes_admin.py:23` | CONFORMS | health/readyz/metrics unauthenticated (`routes_meta.py:35,47,67`) |
| `Every response carries X-Request-Id (inbound honored, else uuid4)` | `app/observability.py:24-80`: an inbound id is bounded to 128 chars and restricted to `[A-Za-z0-9._-]` (`sanitize_request_id`, `:36-47`), anything else mints a fresh uuid4 — CR/LF can no longer split a response header or bloat every log line; middleware installed outermost at `app/main.py:206`, and `ProblemGuardMiddleware` (`:204`) renders unhandled 500s one layer down while the id is still bound, with `main.py:243-253` recovering it from request state as a fallback | CONFORMS | strengthened: the id now survives into unhandled-500 responses and their log lines (§ 5 "every response", § 10 log fields); pinned by `tests/test_request_id.py` and `tests/test_api_e2e_offline.py:595-608` |
| `Errors are RFC7807 application/problem+json` with `{type, title, status, detail, error_code, stage, request_id, errors}` | `app/errors.py:43-70` — `details` extensions are merged FIRST and the seven reserved members (`RESERVED_MEMBERS`, `errors.py:44-46`) are then written over them, so an extension can never clobber `status` (RFC7807 §3.1: the integer HTTP status code); media type `errors.py:19` and `main.py:77-78` | CONFORMS | strengthened: the merge order now guarantees `status` is always the HTTP status integer, pinned by `tests/test_api_e2e_offline.py:529` |
| `UNAUTHORIZED 401` | `errors.py:64-67` | CONFORMS | |
| `FORBIDDEN_TIER 403 (with upgrade hint)` | `errors.py:70-73`; hints at `app/solvers/select.py:166-176`, `app/api/routes_jobs.py:228-232` | CONFORMS | |
| `JOB_NOT_FOUND 404 (also foreign tenant's job)` | `errors.py:79-82`; `routes_jobs.py:118-123` (tenant-scoped read returns None to 404) | CONFORMS | |
| `RESULT_NOT_READY 409` and `JOB_NOT_CANCELLABLE 409` | `errors.py:85-94` | CONFORMS | |
| `VALIDATION_ERROR 422`, `FORMULATION_INVALID 422`, `NO_LLM_AVAILABLE 422`, `PROBLEM_TOO_LARGE_FOR_TIER 422` | `errors.py:100-121` | CONFORMS | |
| `RATE_LIMITED 429 (+Retry-After)` and `QUOTA_EXCEEDED 429` | `errors.py:127-140`; header at `main.py:159` | CONFORMS | |
| `FORMULATION_LLM_ERROR 503` | `errors.py:146-149` | CONFORMS | |
| `COMPILE_ERROR, SOLVER_ERROR, SOLVER_TIMEOUT, INTERNAL 500 (no stack traces ever)` | `errors.py:152-173`; opaque INTERNAL `main.py:189-196`, `app/services/pipeline.py:543,563-566`; library errors sanitized `app/solvers/_common.py:83-106` | CONFORMS | |
| (not in the § 5 table) framework 404/405 | `main.py:44` maps 404 to NOT_FOUND and 405 to METHOD_NOT_ALLOWED, rendered as problem+json at `:175-187` | DRIFT — recommend SPEC amendment | two customer-visible error_code values outside the § 5 table |
| `POST /v1/jobs -> 202 {job_id, status:"queued", links:{self,result}}` | `app/api/routes_jobs.py:57-83`, links `:30-31` | CONFORMS | |
| request defaults `problem_type "auto"`, `solver "auto"`, `time_limit_s 60`, `qaoa_reps 2`, `explain true`, `llm "auto"` | `app/api/schemas.py:76-91` | CONFORMS | `time_limit_s` defaults to None and resolves to `settings.default_time_limit_s` (60) at `pipeline.py:464-471` |
| `"time_limit_s": 60, // default 60, tier-capped` | `pipeline.py:472-478` clamps values above `tier.max_time_limit_s` and appends a warning to the result; documented at `schemas.py:10-11` | CONFORMS | "tier-capped" is satisfied by clamping; the SPEC does not say clamp-vs-reject. Recommend it state "clamped, with a result warning" explicitly. |
| `Requires problem_text or (problem_type + data). problem_text <= 20 000 chars; data <= 512 KB.` | `schemas.py:24-25` (`MAX_PROBLEM_TEXT_CHARS = 20_000`, `MAX_DATA_BYTES = 512 * 1024`), enforced `:48-69,88` | CONFORMS | |
| `GET /v1/jobs/{id} -> 200 {job_id, status, stages, created_at, started_at, finished_at, error}` | `routes_jobs.py:170-183`; `schemas.py:116-129` | CONFORMS | |
| `GET .../result` 200 result when succeeded; 200 failed-closure; `409 RESULT_NOT_READY {status}` otherwise | `routes_jobs.py:195-216`: 409 body carries the job status as the extension **`job_status`**, not `status` (`:214-215`); same on the artifacts 409 (`:241`) and the DELETE 409 `JOB_NOT_CANCELLABLE` (`:263`) | DRIFT — recommend SPEC amendment | Deliberate divergence from the literal § 5 shape in favour of RFC7807 §3.1 correctness: `status` is reserved for the integer HTTP status code, so the job status could not also live there. Customer-visible rename on all three 409s — **`docs/API.md` must document `job_status`** and § 5 should be amended. The "otherwise" rule itself (queued/running/cancelled all 409) is unchanged and conforms. |
| `GET /v1/jobs?status=&limit=20&cursor= -> tenant-scoped, newest-first, {jobs:[...], next_cursor} (opaque cursor; limit <= 100)` | `routes_jobs.py:86-115` (Query `ge=1, le=100`, above cap is 422); `app/store/jobs.py:268-308` keyset on (created_at, id) DESC with base64 cursor | CONFORMS | row shape `{job_id,status,problem_type,created_at,finished_at}` matches |
| `DELETE /v1/jobs/{id}` cancels if queued to 200 `{status:"cancelled"}`, else 409 JOB_NOT_CANCELLABLE | `routes_jobs.py:248-262` | CONFORMS | body also echoes `job_id` |
| `GET .../artifacts -> 200 (pro/enterprise; else 403) {ir, qubo:{n_binary_vars,n_terms,density,max_abs_coef,dynamic_range,norm_scale}, penalty_report, variable_map, samples_top}` | `routes_jobs.py:222-245`; assembled `pipeline.py:268-278`; qubo summary `app/compiler/compile.py:288-313` | CONFORMS | adds `verification` (required by QC Phase 8) and qubo extras `n_ir_vars, n_slack_bits, n_linear, n_quadratic, offset, warnings`; before the compile stage the endpoint answers 409 RESULT_NOT_READY (unspecified in § 5) |
| `POST /v1/formulate -> 200 {formulation, ir, assumptions, warnings, compile_preview:{n_binary_vars, penalty_report}, usage}` metered as LLM-only | `app/api/routes_formulate.py:74-117`; metering with `job_id=None` at `:52-61` | CONFORMS | `compile_preview.verification` added (QC Phase 8) |
| `GET /v1/templates -> [{id,title,description,industries,data_schema,example_text,example_request,limits}]` and single by id | `app/api/routes_templates.py:20-47`; `schemas.py:232-240` | CONFORMS | |
| unknown template id | `routes_templates.py:47` to `app/templates/registry.py:41-51`: 422 VALIDATION_ERROR listing supported ids | CONFORMS | the § 5 table has no generic not-found code (only JOB_NOT_FOUND), so 422 is inside the table; recommend the SPEC state the intended code |
| `GET /v1/solvers -> [{name, description, max_vars, is_quantum_circuit, tier_required, available_to_you}]`, hardware "contact sales" when unregistered | `app/api/routes_meta.py:77-80`; `app/solvers/select.py:195-229`, wording `:60-63` | CONFORMS | |
| `GET /v1/usage?from&to&format=json|csv -> {tenant_id, period, metrics{...}, daily[...]}` | `routes_meta.py:149-195`; metric keys `schemas.py:252-270` | CONFORMS | format constrained by a json/csv pattern at `routes_meta.py:188` |
| `GET /healthz -> {status:"ok", mode, version}` | `routes_meta.py:35-38` | CONFORMS | |
| `GET /readyz -> DB + solver registry + LLM flag; 503 otherwise` | `routes_meta.py:41-64` (503 body is problem+json) | CONFORMS | |
| `GET /metrics` names `qopt_jobs_total{status}`, `qopt_queue_depth`, `qopt_llm_tokens_total{direction}`, `qopt_solver_ms_total{backend}`, `qopt_http_requests_total{code}` | `routes_meta.py:67-69`; emitters grepped at `pipeline.py:535,538,560`; `main.py:125`; `pipeline.py:234,237` and `routes_formulate.py:60`; `pipeline.py:312`; `main.py:66` | CONFORMS | all five names verbatim |
| `POST /v1/admin/tenants {name, tier} -> 201 {tenant_id, api_key (shown once), tier}` | `app/api/routes_admin.py:35-50` | CONFORMS | also returns `name` |
| `GET /v1/admin/tenants -> list (no key material)` | `routes_admin.py:53-56`; `app/store/tenants.py:17-24` exposes no hash | CONFORMS | |
| `PATCH /v1/admin/tenants/{id} {tier?, disabled?} -> 200` | `routes_admin.py:59-67`; `schemas.py:328-336` requires at least one field | CONFORMS | unknown tenant is 422 VALIDATION_ERROR (`routes_admin.py:28-32`), same in-table reasoning as unknown template ids; recommend the SPEC decide 404 vs 422 |
| `POST /v1/admin/tenants/{id}/rotate-key -> 200 {api_key}; old key revoked immediately` | `routes_admin.py:70-82`; `tenants.py:110-142` revokes and inserts inside one BEGIN IMMEDIATE | CONFORMS | unknown tenant is 422, as above |
| `GET /v1/admin/usage?from&to&format -> all-tenant rollup` | `routes_admin.py:94-111`; `app/store/usage.py:83-111` | CONFORMS | |
| `OpenAPI auto-served at /docs + /openapi.json` | FastAPI defaults (`main.py:140-146`, no docs_url override) | CONFORMS | |

## 11. Compiler rules (§ 6.1) and validation rules (§ 6.2)

| SPEC / QC line | Code | Verdict | Difference |
|---|---|---|---|
| 6.1-1 `IR binaries map 1:1 to qubits via VariableMap (invertible; property-tested round-trip)` | `app/compiler/encodings.py:187-306`; tests `tests/test_encodings.py:151-240` | CONFORMS | |
| 6.1-2 `linear_ge -> negated linear_le; one_hot/exactly_k -> unit-coefficient equalities` | `app/compiler/penalties.py:292-307` | CONFORMS | |
| QC Phase 1 `Convert every objective coefficient ... to Fraction(float_value) (exact)` (decimal snapping is Phase 3, constraints only) | `penalties.py:101-127` snaps objective coefficients too via `snap_fraction`; postprocess applies the identical rule (`app/postprocess/decode.py:57-73`) | DRIFT — recommend QC amendment | one coefficient semantics on both sides is self-consistent (a float denotes the snapped rational everywhere), but QC restricts snapping to constraints. Customer effect bounded by one ulp on `objective_value` for decimal data. |
| QC 3.3 `find the smallest integer d such that d*a_i and d*b are all integers` vs QC 3.4 `linear_eq with non-integer B after scaling -> INFEASIBLE_CONSTRAINT` | `penalties.py:313-315` derives `d` by lcm over the coefficient denominators only, then applies 3.4 at `:329-341` | DRIFT — recommend QC amendment | QC 3.3 and 3.4 are mutually inconsistent as written: if `d` absorbed the rhs denominator, `B` could never be non-integer and 3.4 would be unreachable. The code implements the only reading under which both rules have effect. |
| 6.1-2 `If d, any scaled integer > int_scale_cap ... the constraint compiles unscaled with separation_certified: false plus a warning naming the penalty_hint escape hatch` | `penalties.py:316-324` sets the unscaled reason, `:344-347` falls back to d = 1 on raw rationals, `:466-485` clears certification and emits the hint warning | CONFORMS | |
| 6.1-2 `... or the implied slack width > slack_max_bits, the constraint compiles unscaled` | `penalties.py:386-391` keeps the integer scaling and caps the slack range at 2^slack_max_bits - 1 with a capped flag; `:486-496` clears certification with a warning naming QOPT_SLACK_MAX_BITS | DRIFT — recommend SPEC/QC amendment | Reverting to d = 1 cannot shrink the slack width when the data is already integral, so the documented remedy is not implementable for the case that triggers it. The cap is the workable equivalent, is flagged rather than silent, and the answer is still audited against the original constraint. |
| 6.1-2 `Unsatisfiable equalities / impossible linear_le bounds -> COMPILE_ERROR (INFEASIBLE_CONSTRAINT); vacuous linear_le emits no penalty (still audited in postprocess)` | `penalties.py:329-341` (non-integer scaled eq rhs), `:356-368` (eq outside the lhs range), `:375-384` (min_lhs above B), each with the numbers in the error details (`:273-281`); vacuous at `:369-373`; still audited by `app/postprocess/feasibility.py:39-65` | CONFORMS | |
| 6.1-3 slack weights `1, 2, 4, ..., 2^(m-1), U-(2^m-1)` so every bitstring decodes in range, verified per instance | `encodings.py:31-44` closed form, `:93-112` invariant check, re-asserted per compile at `compile.py:788-799` | CONFORMS | |
| 6.1-4 `Penalty terms are applied to the scaled form` | `compile.py:407-422` expands the squared deviation in exact arithmetic per distinct M | CONFORMS | |
| 6.1-5 `UB = sum max(0,c), LB = sum min(0,c) over objective linear+quadratic (constant excluded) -> M_c = alpha*(UB-LB+1)`, alpha >= 1 enforced | `penalties.py:124-127`, `:434-436`, `:448`; `compile.py:1081-1087`; settings validator `app/config.py:113` | CONFORMS | |
| 6.1-5 `penalty_hint overrides as M_c = hint * d^2 (method: "hint"); a hint below the certified minimum flips separation_certified to false with a warning (never an error)` | `penalties.py:459-464`, `:497-507` (the warning quotes the minimum certifying value) | CONFORMS | pinned by `tests/test_penalties.py:349-383` |
| 6.1-6 `dynamic_range = max|coef| / min nonzero |coef|; warn above 1e6` | `penalties.py:29,515-526`; wired at `compile.py:1122-1124` | CONFORMS | warning string matches the § 3 example verbatim |
| 6.1-6 `norm_scale is the power of two at or above max|coef|`; constant terms tracked in `offset` (exact) | `compile.py:441-502`; offset kept as an exact Fraction (`:1167-1169`) | CONFORMS | pinned by `tests/test_compiler_golden.py:51` |
| 6.1-7 `Verification pass (always on, before any solver): structure + slack invariants + energy identity on seeded probes + exhaustive certification when N <= verify_exhaustive_max + separation certificates + feasible-witness check` | `compile.py:750-1023`, invoked unconditionally at `:1152-1156`; V1 `:775-786`, V2 `:788-799`, V3 `:814-830`, V4 `:832-915`, V5 `:1001-1019`, V6 `:917-954` | CONFORMS | `verify_exhaustive_max` honored, with an extra hard memory ceiling of 22 qubits (`compile.py:64`, `:836`) |
| 6.1-7 `Any failure -> COMPILE_ERROR (COMPILE_VERIFY_FAILED) — never emit unverified math` | `compile.py:353-365` | CONFORMS | the recent rounding and flag changes weaken no gate |
| QC Phase 6 `Assert the float image still separates` | `compile.py:1135-1142`: a constraint whose exact margin is not above twice the float tolerance is decertified (`separation_certified` set to false) and named in one consolidated warning (`:969-992`), rather than failing the compile | DRIFT — recommend QC amendment | more lenient than "assert"; consistent with QC L2 (certified or explicitly uncertified) and never silent. The customer sees `certificate: "heuristic"` instead of a 500. |
| QC V4 `confirm with exact arithmetic that it decodes to a feasible IR-optimal assignment` | `compile.py:869-871` raises only when every constraint is certified; an uncertified instance degrades to a warning (`:893-904`); a model with no feasible assignment at all warns and records `feasible_exists: false` (`:906-915`) instead of erroring | DRIFT — recommend SPEC/QC amendment | neither document covers a provably infeasible model. The job then succeeds with `feasible: false`, `violations[]` and the server-side notice, which is the § 3 stage 5-4 contract (loud, never silent). |
| QC Phase 8 model-level `separation_certified` (cross-reference checklist 4) | `compile.py:1006-1008` | DRIFT — recommend QC amendment | now `all_constraints_certified AND float_resolution_ok is True AND feasible_exists is not False`; QC defines the field as the AND over constraints only, and that value now lives under `constraints_certified` (`:1009`). Strictly safer on all three counts, but it changes which models can reach `certificate: "optimal"`. |
| 6.1-8 `Output dimod.BinaryQuadraticModel (BINARY). No custom QUBO container, no reliance on QuadraticProgramToQubo for penalty math` | `compile.py:505-512`; grep across the tree: `QuadraticProgramToQubo` appears only in `tests/test_compiler_differential.py` (test-only, as QC § 5 intends) | CONFORMS | |
| 6.1-9 `Tier gate: n_binary_vars > tier.max_vars -> PROBLEM_TOO_LARGE_FOR_TIER with the exact cap` | `compile.py:1103-1110` (details carry `n_binary_vars` and `max_vars`); second gate at `app/solvers/select.py:132-149` | CONFORMS | |
| 6.2 `Feasibility is judged only against the original IR constraints (violations report label, lhs, rhs, slack). Reported objective_value is the true IR objective.` | `app/postprocess/feasibility.py:27-118`; objective recomputed from the IR at `app/postprocess/decode.py:140-142` | CONFORMS | slack is decoded for the audit trail only (`decode.py:173`), pinned by `tests/test_postprocess.py:683-708` |
| 6.2 repair families: one_hot keep-best, exactly_k cheapest flips, linear_le ratio drop, permutation completion, template repair_hint, every action logged | `app/postprocess/repair.py:71-137`, `:140-193`, `:239-285`, `:332-351`; log entries `:56-63` | CONFORMS | |
| 6.2 `Every repaired assignment is re-audited against ALL original constraints before being labeled feasible` | `repair.py:362-363` (success taken from a full audit) plus the explicit log line `:364-378`; the caller re-audits at `app/postprocess/__init__.py:215` | CONFORMS | a repair that fixes one_hot but breaks linear_le is rejected (`tests/test_postprocess.py`) |
| 6.2 `No penalty-escalation re-solve loop` | no re-solve path exists in `app/postprocess/` or `app/services/pipeline.py`; repair passes bounded at `repair.py:315` | CONFORMS | |
| 6.2 certificate rule: optimal only by (a) or (b); `backend certificate_hint is never passed through` | `app/postprocess/__init__.py:298-315`; grep confirms `certificate_hint` is never read in postprocess | CONFORMS | rule (a) additionally demands that the returned answer be the exact-backend ground state and that the model-level `verification.separation_certified` hold — never looser than the SPEC |
| 6.2 `the classical baseline swaps in whenever it is feasibly better, itself gated by the same audit` | `app/postprocess/baseline.py:345-350` (same audit as every sample); swap-in at `app/postprocess/__init__.py:253-274` | CONFORMS | |
| § 3 stage 5-3 `top-K (K=10)` | `repair.py:44` | CONFORMS | |
| § 3 stage 5-4 ranking by `(violation_count, sum normalized violation magnitude, objective)` and NOT penalized energy | `app/postprocess/decode.py:134-137`, used at `app/postprocess/__init__.py:226` | CONFORMS | |
| § 3 stage 5-5 `IR-space enumeration when n <= exact_max_vars, else template baseline + steepest-descent local search under min(2s, 20% of budget)`; generic problems use multi-start local search | `baseline.py:280-298`, `:300-333` (budget is min of 2.0 and 20% of the remaining budget), `:222-253` | CONFORMS | |

## 12. Solvers (§ 7)

| SPEC line | Code | Verdict | Difference |
|---|---|---|---|
| `SolverBackend ABC: name, tier_required, is_quantum_circuit, capabilities() -> {max_vars, deterministic_with_seed}, solve(bqm, params)` | `app/solvers/base.py:48-64` | CONFORMS | three members exactly as the § 7.1 sketch |
| `Registry: explicit dict in solvers/select.py` | `app/solvers/select.py:33-37` | CONFORMS | |
| `exact (dimod.ExactSolver): n <= settings.exact_max_vars (18); true optimum, certificate_hint="optimal"; free tier included` | `app/solvers/exact.py:46-50` (reads the setting at call time), `:58-71` (refusal names the cap and points at annealer), `:92`; `tier_required = "free"` `:39`; default 18 at `app/config.py:110` | CONFORMS | |
| `annealer: num_reads = options.num_reads or clamp(100 + 10n, 200, 2000) for unconstrained; clamp(2000 + 100n, 2000, 10000) for models with penalized constraints` | `app/solvers/annealer.py:86-90` implements both formulas verbatim; the constrained flag comes from the penalty report at `app/services/pipeline.py:294-303` | CONFORMS | |
| `... always capped by the remaining time budget; seeded; top-20 distinct samples forwarded` | `annealer.py:143-163` (pilot-measured per-read cost, 80% budget safety), `:166-172` (seeded, interrupt at the deadline), `:188` with `_common.py:114-137` (aggregate, top 20) | CONFORMS | explicit `num_reads` is additionally clamped to at most 100000 (`annealer.py:117`), an unspecified sanity ceiling |
| `no practical size cap` | `annealer.py:64` caps at 10000 = the enterprise `max_vars` | CONFORMS | deployment ceiling equal to the largest plan; never binds before the tier gate |
| `qaoa: BQM -> QuadraticProgram (direct construction) -> MinimumEigenOptimizer(QAOA(...)) using qiskit_aer.primitives.SamplerV2 plus an explicit transpile step` | `app/solvers/qaoa.py:92-104` (direct construction), `:171-178` (SamplerV2, preset pass manager against AerSimulator, MinimumEigenOptimizer) | CONFORMS | both audit S-1 failure modes locked by `tests/test_interop_spike.py` |
| `shots or 1024, fully seeded (seed_simulator, algorithm_globals.random_seed), optimizer=COBYLA(maxiter=200), reps=options.qaoa_reps or 2` | `qaoa.py:57-59` (constants), `:143-144`, `:170-176` | CONFORMS | process-global seed serialized under a module lock (`qaoa.py:62,169`) |
| `Hard cap qaoa_max_vars (24) — refuses larger with a clean pointer to annealer` | `qaoa.py:116-120` (setting read at call time), `:129-141`; default 24 at `app/config.py:111` | CONFORMS | pinned by `tests/test_solvers.py:532-544` |
| `Explicit-request-only ... never chosen by auto` | `select.py:151-155` (auto picks exact or annealer only) | CONFORMS | pinned by the selector matrix `tests/test_solvers.py:585-599` |
| `7.3-1 Explicit options.solver wins when the tier allows it and n is within its cap (else 403/422 with upgrade hint)` | `select.py:157-191` (403 FORBIDDEN_TIER with `upgrade_to` and the available list; 422 PROBLEM_TOO_LARGE_FOR_TIER with the backend cap and a suggested solver) | CONFORMS | |
| `7.3-2 auto: n <= 18 -> exact; n > 18 -> annealer` | `select.py:151-155` (threshold read from the exact backend capability, i.e. `exact_max_vars`) | CONFORMS | |
| `hardware resolves only if a real adapter is registered ("contact sales" otherwise)` | `select.py:118-130` (403 with `contact: "sales"`), catalog row `select.py:218-228` with `available_to_you: false` | CONFORMS | |
| `7.3-3 Docs framing (mandatory): QAOA = readiness tier; annealing = quantum-inspired workhorse; exact = certificate provider` | `select.py:43-63` (`DESCRIPTIONS`, served verbatim by `GET /v1/solvers`) | CONFORMS | product docs carrying the same framing (`docs/QUANTUM_HONESTY.md`) are MISSING — see checklist 1 |
| `overrun -> SOLVER_TIMEOUT` (§ 10) | `annealer.py:150-186`, `qaoa.py:201-208`, `_common.py:62-73` | CONFORMS | |

## 13. DB schema (§ 8.1), auth (§ 8.2), tiers (§ 8.3), metrics (§ 8.4), settings (§ 8.5)

| SPEC line | Code | Verdict | Difference |
|---|---|---|---|
| `tenants(id TEXT pk, name, tier, disabled INT, created_at)` | `app/store/db.py:61-67` | CONFORMS | |
| `api_keys(id TEXT pk, tenant_id FK, key_hash TEXT UNIQUE, created_at, revoked_at NULL)` | `db.py:70-76` | CONFORMS | |
| `jobs(id TEXT pk uuid4, tenant_id FK, status, stage, problem_type, request_json, ir_json, artifacts_json, result_json, error_json, stage_timings_json, prompt_version, seed, attempts INT DEFAULT 0, cancel_requested INT DEFAULT 0, created_at, started_at, finished_at)` | `db.py:79-99`; uuid4 at `app/store/jobs.py:58` | CONFORMS | column for column |
| `indexes: (tenant_id, created_at), (status)` | `db.py:100-102` | CONFORMS | |
| `usage_events(id INTEGER pk, tenant_id, job_id, metric TEXT, qty REAL, created_at)` | `db.py:104-112` | CONFORMS | extra index `idx_usage_tenant_created` (`:113-114`) |
| `schema_migrations(version INT pk, applied_at)`; WAL; migration runner with versioned inline DDL | `db.py:126-131`, WAL at `:48`, runner `:120-154` (idempotent, one BEGIN IMMEDIATE per version) | CONFORMS | `busy_timeout=5000` at `db.py:20,47` |
| `Keys qopt_sk_<token_urlsafe(32)>, stored sha256-hashed, shown exactly once at create/rotate; lookup by hash; revoked keys 401` | `app/security.py:13-23`; `app/store/tenants.py:27-62` (create), `:110-142` (rotate), `:65-82` (lookup joins on revoked_at IS NULL); 401 at `app/api/deps.py:90-92` | CONFORMS | |
| `Tenant disabled -> 403` | `deps.py:93-97` (FORBIDDEN_TIER) | CONFORMS | |
| `Admin: X-Admin-Key vs settings.admin_key via secrets.compare_digest` | `deps.py:102-114`; `security.py:35-37` | CONFORMS | an unset admin key disables the admin routes entirely (401), consistent with "required to serve admin routes" |
| `Rate limiting: in-process per-tenant token bucket (per-minute rate + burst by tier) -> 429 + Retry-After` | `deps.py:36-71` (capacity = plan rate/min, refill rate/60 per second, monotonic clock), `:117-131`; header at `app/main.py:159` | CONFORMS | |
| `Quota: jobs/day counted from the jobs table -> 429 QUOTA_EXCEEDED` | `deps.py:139-152`; `app/store/jobs.py:428-440`; UTC midnight boundary `deps.py:134-136` | CONFORMS | |
| `Every repository read is tenant-scoped by construction; tests assert cross-tenant 404` | `jobs.py:229-249`, `:268-293`; route `app/api/routes_jobs.py:118-123` | CONFORMS | the asserting test file (`test_auth_metering.py`) is MISSING — checklist 15 |
| Tier table, value by value: LLM formulation/explanation `— / yes / yes` | `app/config.py:46,56,66` (`llm_allowed` False/True/True) | CONFORMS | |
| Solvers `exact, annealer / + qaoa / + hardware slot` | `config.py:47,57,67` | CONFORMS | tuples exactly as written |
| Max compiled binary vars `200 / 2 000 / 10 000` | `config.py:48,58,68` | CONFORMS | |
| Jobs/day `25 / 500 / unlimited` | `config.py:49,59,69` (`None` = unlimited, honored at `deps.py:144`) | CONFORMS | |
| Rate `30 / 120 / 600 req/min` | `config.py:50,60,70` | CONFORMS | |
| Artifacts endpoint `— / yes / yes` | `config.py:51,61,71`; gate `routes_jobs.py:226-232` | CONFORMS | |
| Max time_limit_s `30 / 120 / 300` | `config.py:52,62,72` | CONFORMS | |
| `Demo tenant seeded on first empty-DB startup: name demo, tier pro, key printed once` | `app/main.py:41-42` (`DEMO_TENANT_NAME="demo"`, `DEMO_TENANT_TIER="pro"`), `:93-107` (only when the tenants table is empty; printed to stdout, never logged) | CONFORMS | |
| `metering.record(tenant_id, job_id, metric, qty) is the ONLY write path` | `app/services/metering.py:44-81`; grep across `app/`: `append_event(` is called only at `metering.py:70` | CONFORMS | unknown metric names raise ValueError (`metering.py:57-58`) |
| Metric names `llm_input_tokens, llm_output_tokens, solver_wall_ms, baseline_wall_ms, num_variables, num_reads, shots, job_succeeded, job_failed` | `metering.py:20-41`, string for string; written at `pipeline.py:233,236` (tokens), `:280` (num_variables), `:309-311` (solver_wall_ms, num_reads, shots), `:341` (baseline_wall_ms), `:534` (job_succeeded), `:554` (job_failed) | CONFORMS | all nine names present and all nine are actually written |
| `Written per stage (so failed jobs bill their LLM usage)` | `pipeline.py:206-211` meters the tokens carried on the raised error before re-raising | CONFORMS | |
| `Retention: when settings.retention_days > 0, a daily worker tick purges terminal jobs older than N days (usage_events are kept for billing)` | `app/services/worker.py:67-68,171-193` (24 h interval `:31`); `jobs.py:393-413` deletes only terminal jobs and never touches usage_events | CONFORMS | |
| `/metrics` names (§ 5) | grepped emitters, all five verbatim | CONFORMS | see checklist 10 |
| Settings, name by name with defaults: `ANTHROPIC_API_KEY` optional; `QOPT_LLM_MODEL=claude-opus-5`; `QOPT_LLM_MAX_TOKENS_FORMULATE=8192`; `QOPT_LLM_MAX_TOKENS_EXPLAIN=1500`; `QOPT_LLM_TIMEOUT_S=90`; `QOPT_LLM_FALLBACKS=true`; `QOPT_DB_PATH=./qopt.db`; `QOPT_ADMIN_KEY`; `QOPT_HOST=127.0.0.1`; `QOPT_PORT=8000`; `QOPT_WORKER_CONCURRENCY=2`; `QOPT_EXACT_MAX_VARS=18`; `QOPT_QAOA_MAX_VARS=24`; `QOPT_PENALTY_ALPHA=1.0` (validated >= 1); `QOPT_DEFAULT_TIME_LIMIT_S=60`; `QOPT_VERIFY_EXHAUSTIVE_MAX=16`; `QOPT_VERIFY_SAMPLES=128`; `QOPT_SNAP_MAX_DENOM=1000000`; `QOPT_SLACK_MAX_BITS=32`; `QOPT_INT_SCALE_CAP=1000000000`; `QOPT_RETENTION_DAYS=0`; `QOPT_LOG_LEVEL=INFO` | `app/config.py:79-125`: `env_prefix="QOPT_"` (`:80`), `AliasChoices("ANTHROPIC_API_KEY", ...)` (`:88-91`), then `:92,93,94,95,96,99,102,105,106,107,110,111,113,114,117,118,119,120,121,124,125` | CONFORMS | 22 of 22 names and defaults match, including `int_scale_cap = 10**9`; extra accepted alias `QOPT_ANTHROPIC_API_KEY` |

## 14. Offline mode (§ 9) and workers (§ 10)

| SPEC line | Code | Verdict | Difference |
|---|---|---|---|
| `Trigger: key unset, or options.llm == "offline", or tier lacks LLM` | `app/services/pipeline.py:192` (the negation of the LLM predicate), `app/api/routes_formulate.py:47` | CONFORMS | |
| `Fast path unchanged (problem_type + data never needs the LLM in any mode)` | `pipeline.py:160-162` runs before any mode check | CONFORMS | |
| keyword table `route|cities|travel|visit -> tsp` | `app/llm/offline.py:34-41`: `routes?|routing`, `cities|city`, `travel...`, `visit...` (plus `tsp`, `travelling salesman`) | CONFORMS | |
| `knapsack|pack|capacity|weight -> knapsack` | `offline.py:44-50`: `knapsacks?`, `pack...`, `capacit(y|ies)`, `weigh...` | CONFORMS | |
| `cut|partition|two groups -> maxcut` | `offline.py:53-59`: `max-cut`, `cuts?|cutting`, `partition...`, `two groups` | CONFORMS | |
| `portfolio|invest|asset|risk -> portfolio` | `offline.py:62-68` | CONFORMS | |
| `schedule|shift|slot|assign -> scheduling` | `offline.py:71-77` | CONFORMS | every SPEC keyword present as a word-boundary regex |
| (mechanism) `deterministic keyword router` | `offline.py:82-94`: weighted scoring, ties resolved by SPEC declaration order | CONFORMS | weights are additive detail; determinism pinned by `tests/test_offline.py:105` |
| `regex number/list extraction (e.g. "capacity 15")` | `offline.py:113-311`; capacity forms pinned by `tests/test_offline.py:140-151` | CONFORMS | |
| `else the template bundled demo dataset with assumption "demo data used (offline mode)"` | `offline.py:27` (exact string), used at `:260,296-311` | CONFORMS | verbatim |
| `Same input -> byte-identical IR (CI-testable)` | pure functions of the text; `tests/test_offline.py:105` asserts byte-identical IR JSON | CONFORMS | |
| `Unroutable -> 422 NO_LLM_AVAILABLE naming the five supported types and the template+data alternative` | `offline.py:97-106` (message names all five ids and the template path), raised at `:322-323`; 422 mapping `app/errors.py:112-115` | CONFORMS | |
| `Explanations from each template deterministic renderer (+ the mandatory caveat)` | `app/llm/explainer.py:333-343` | CONFORMS | |
| `/healthz reports mode: "offline"; readyz stays ready` | `app/api/routes_meta.py:38`, `:59-64` (readiness does not consider the LLM) | CONFORMS | |
| `scripts/demo.py exercises all five templates end-to-end offline` | `scripts/demo.py:146-150` (loops TEMPLATE_IDS, forces `llm: "offline"`, seed 42), prints solutions, baselines, gaps `:178-189` | CONFORMS | |
| `Worker: N asyncio consumer tasks (lifespan-started) + ThreadPoolExecutor(worker_concurrency). No ProcessPoolExecutor` | `app/services/worker.py:53-69`; started from the lifespan at `app/main.py:129-131`; grep: no multiprocessing anywhere | CONFORMS | |
| `Claiming is an atomic BEGIN IMMEDIATE UPDATE (status queued -> formulating)` | `app/store/jobs.py:88-122` | CONFORMS | |
| `an asyncio Event nudges consumers on submit (poll fallback 250 ms)` | `worker.py:30` (`POLL_INTERVAL_S = 0.25`), `:90-102` (`notify`, thread-safe), `:161-167`; called on submit at `app/api/routes_jobs.py:79-81` | CONFORMS | |
| `Restart safety: mid-run jobs re-queued with attempts += 1; jobs still queued left untouched; any queued job whose attempts > 2 -> failed INTERNAL (poison guard)` | `jobs.py:351-390` (the UPDATE excludes `queued`; poison guard `attempts > max_attempts` with `max_attempts=2`); called once per boot at `main.py:122` | CONFORMS | |
| `Deadlines: options.time_limit_s propagated; stages check remaining budget; solver params sized to it; overrun -> SOLVER_TIMEOUT` | `pipeline.py:108-109,464-482` (deadline), `:301` (solver gets the remaining budget), `:335` (baseline gets the remainder); `app/solvers/annealer.py:148-186` | CONFORMS | |
| `Crash containment: any pipeline exception marks THAT job failed ... and never kills the pool` | `pipeline.py:540-543` (run_job never raises), `worker.py:143-159` (belt-and-braces guard), `:112-121` (claim errors back off without killing the consumer); a template baseline that cannot serve as a compile witness now degrades to a warning instead of failing the job (`pipeline.py:245-262`) | CONFORMS | pinned by `tests/test_pipeline_resilience.py` |
| `Observability: JSON log lines {ts, level, event, request_id, tenant_id, job_id, stage, ms}` | `app/observability.py:82-109` | CONFORMS | |
| `X-Request-Id middleware; stage timings on the status endpoint; minimal stdlib /metrics; /healthz + /readyz` | `observability.py:24-80` (bounded, charset-restricted inbound id); `routes_jobs.py:167`; `observability.py:170-192`; `routes_meta.py:35-69` | CONFORMS | the request id is bound for the whole request including unhandled 500s (`main.py:200-206,243-253`), so every § 10 log line carries it |
| `OPERATIONS.md documents the growth path and the data-privacy note` | — | MISSING | file absent (checklist 1) |

## 15. Test plan (§ 11 and QC § 5)

280 test functions across 14 files. Row-by-row against the § 11 table:

| SPEC row (file — what it pins down) | Code | Verdict | Coverage notes |
|---|---|---|---|
| `test_ir_validate.py` — schema + semantic lint failures with exact codes; sense normalization; caps | present, 33 tests | CONFORMS | wire strings `:189`; dangling/non-finite/per-type `:244,331,413`; duplicates `:431,436,446`; names `:457-467`; caps `:482-511`; empty model `:529`; sense `:582-611`; verbatim issue list `:625`; § 4.2 shape `:813,841` |
| `test_store.py` — migrations idempotent; claim-next races (two claimers, one winner); tenant scoping; requeue attempts guard; purge | present, 15 tests | CONFORMS | idempotent migrations `:72`, version 0 before migrate `:95`; two-thread single-winner `:104` and many-thread no-double-claim `:133`, FIFO `:157`; requeue semantics `:171` and poison-guard boundary `:204`, plus a real lifespan restart `:218`; purge keeps usage_events `:256`; repository tenant scoping `:296`; keyset pagination `:325`; stage-timing accumulation `:361`; cancel flag on running jobs `:373`; metering rejects unknown metrics `:389` |
| `test_encodings.py` — property-style: every bitstring of every encoder decodes in-range; round-trips exact (QC: widths to 12 bits, VariableMap bijection) | present, 12 tests | CONFORMS | totality/surjectivity by width `:64`; exhaustive round-trip `:81,92`; bijection on random maps `:166`; totality over partial/extra keys `:190`; name-collision proof `:227` |
| `test_penalties.py` — adversarial objectives; hint override; dynamic-range warning (QC: snap path, hint flips certificate, vacuous/infeasible/floor branches, non-integer eq rhs) | present, 24 tests | CONFORMS | T3 by brute force `:138`; floor tightening `:232`; vacuous `:255`; infeasible with numbers `:291`; hint override and boundary `:349,376`; unscaled fallback `:408` |
| `test_compiler_golden.py` — 5 golden instances; ground state equals the independently computed optimum; energy*norm_scale + offset equals the true objective | present, 9 tests | CONFORMS | identity and power-of-two scale `:46-67`; portfolio maximize `:266`; covariance stressor `:278`; snap-and-certify vs past-the-cap `:323,343,375` |
| `test_templates.py` — build_ir shape, decode round-trip, KPI math, baseline feasible + sane on toy data | present, 42 tests | CONFORMS | per-template build/decode/KPI/baseline plus registry metadata `:236-355` and data-limit rejections `:962` |
| `test_solvers.py` — seeded annealer + exact find golden optima; seeded QAOA 6-node max-cut chain; QAOA >24 refusal; auto never routes to qaoa; selector matrix incl. tier denials + upgrade-hint messages | present, 39 tests | CONFORMS | registry/caps `:157-175`; QAOA plumbing `:488`; cap refusal `:532`; selector matrix `:585-615` including every auto row and tier denial |
| `test_postprocess.py` — feasible-first pick; violation ranking (not energy); each repair family re-audited; baseline gated before swap-in; certificate downgrade; maximize-sense golden; certificate/gap math | present, 29 tests | CONFORMS | infeasible baseline never swaps `:430`; swap-in cases `:455,472`; uncertified penalty downgrade `:501`; hint never trusted `:513-527`; maximize portfolio golden `:574`; QC extras: tamper test `:655`, slack independence `:683` |
| `test_formulator.py` — faked anthropic client: strict tool round-trip, invalid then repaired, second-failure error, refusal stop_reason, token metering, few-shots present in prompt | present, 24 tests | CONFORMS | strict-tool contract `:227`; few-shots + cache_control `:284`; exact kwargs `:310`; repair `:377`; second failure with exactly two calls `:429`; refusal `:464`; no live API (`import anthropic` only to build typed exceptions, `:26`) |
| `test_offline.py` — router determinism (byte-identical), number extraction, demo-data assumption, unsupported-text guidance | present, 28 tests | CONFORMS | routing table `:57`; byte-identical `:105`; capacity and item extraction `:124-176`; NO_LLM_AVAILABLE message and 422 body `:245,257` |
| `test_api_e2e_offline.py` — full HTTP lifecycle per template; dry-run formulate; artifacts tier gate; cancel; pagination; RFC7807 + request-id echo | present, 48 tests | CONFORMS | 401/403 `:121-137`; fast-path and offline-text lifecycle per template `:154,185`; dry run incl. 422 validator lists `:258-309`; artifacts 403/200/409 `:329-358`; cancel 200/409/404 `:369-402`; result 409 and failed-closure `:411-456`; pagination, limit cap, status filter, garbage cursor `:466-515`; RFC7807 `status` member, request-id echo, opaque 500 `:529-608`; the 20 000-char and 512 KB caps `:629-639`; tier clamp `:658`; health/ready/metrics/catalog `:704-788` |
| `test_auth_metering.py` — tenant isolation (A cannot read B, 404), quota/rate-limit rejections, key rotation (old key dies), usage rollup math incl. CSV | present, 22 tests | CONFORMS | cross-tenant 404 indistinguishable from missing `:64,83`; tenant-scoped usage `:95`; rate limit with Retry-After `:110,124`; daily quota incl. the 24th/25th job and unlimited enterprise `:138-161`; rotation revokes the old key immediately `:178`; admin auth matrix `:207-256`; rollup equals inserted events `:282`, CSV columns match JSON `:318`, per-job usage block `:334`; failed jobs still bill `:358-403`; cross-tenant export `:423`; hash-only key lookup `:455` |
| QC § 5 `test_compiler_fuzz.py` — seeded random-IR generator, brute-force ground truth for N <= 14 | present, 23 tests | CONFORMS | plus named attacks: snap path, past-cap, slack overflow, hint boundaries, alpha, N16/N17 boundaries, determinism, tier gate counting slack bits |
| QC § 5 `test_compiler_metamorphic.py` — +const moves only offset; scaling; permutation; maximize round trip; vacuous no-op; duplicated constraint | present, 7 tests (R1-R7) | CONFORMS | R7 additionally pins duplicate-term folding (QC Phase 1) |
| QC § 5 `test_compiler_differential.py` — small random IRs vs QuadraticProgramToQubo | present, 3 tests | CONFORMS | independent implementation, test-only import `:33` |
| § 12-0 `interop spike ships as a CI test on the pinned versions` | `tests/test_interop_spike.py`, 6 tests | CONFORMS | locks both audit S-1 failure modes and the eight pinned versions |
| `Determinism rules: fixed seeds everywhere; offline formulation byte-identical; conftest scrubs ANTHROPIC_API_KEY (autouse)` | `tests/conftest.py:35-48` (also scrubs every QOPT_* var, clears the settings cache and the metrics registry) | CONFORMS | |
| `Pre-GA acceptance gate for the LLM path (>= 20 NL problems, live key, human-reviewed IR diffs)` | — | out of CI scope by SPEC | the SPEC places it outside CI; no artifact exists in-repo |

---

## Summary counts

Verdict rows across the fifteen checklists: **270** — **CONFORMS 240 · DRIFT 22 · MISSING 7** (plus one row, the pre-GA LLM acceptance gate, that the SPEC itself places outside CI).

The 7 MISSING rows cover **6 distinct missing artifacts**, all documentation (`OPERATIONS.md` is cross-referenced from checklist 14). The 22 DRIFT rows cover **20 distinct drifts** (the model-level `separation_certified` semantics is judged in both checklist 4 and checklist 11; the `ir/model.py` row in checklist 1 cross-references the tool-schema drift in checklist 8).

Per checklist: 1 file tree 37/5/6 · 2 state machine 5/1/0 · 3 routing 9/1/0 · 4 CompiledModel 9/3/0 · 5 SolveParams 3/1/0 · 6 result object 15/1/0 · 7 IR contract 8/0/0 · 8 tool schema 7/2/0 · 9 LLM call 10/0/0 · 10 REST 33/2/0 · 11 compiler + validation 23/6/0 · 12 solvers 15/0/0 · 13 DB/auth/tiers/metrics/settings 26/0/0 · 14 offline + workers 23/0/1 · 15 test plan 17/0/0 (CONFORMS/DRIFT/MISSING).

**Revision note.** An earlier pass of this audit recorded `tests/test_store.py`, `tests/test_api_e2e_offline.py` and `tests/test_auth_metering.py` as MISSING; that reading caught the tree mid-write. All three exist (15 / 48 / 22 tests) and are re-verified row by row in checklist 15. Five code changes landed after the first pass and have been re-checked in place: the third condition on `verification.separation_certified`, the RFC7807 reserved-member merge order plus the `job_status` extension, request-id sanitization and its survival into 500s, the pipeline-side witness pre-audit, and the letter-adjacent numeral post-check.

### MISSING (6 distinct artifacts, 7 rows)

| Item | SPEC reference |
|---|---|
| `README.md` | § 2 file tree |
| `docs/API.md` (the frozen human-written REST contract customers integrate against) | § 2, § 5 closing line |
| `docs/TEMPLATES.md` | § 2 |
| `docs/ADDING_A_TEMPLATE.md` | § 2 |
| `docs/OPERATIONS.md` | § 2, § 10 |
| `docs/QUANTUM_HONESTY.md` (the honesty requirement is called non-negotiable in § 1) | § 1, § 2, § 7.3, § 13 |

### DRIFT (20 distinct, 22 rows)

Undocumented modules and artefacts (5): `requirements.txt` adds `pytest-timeout`; `app/templates/_common.py`; `app/solvers/_common.py`; `docs/AGENTS.md` + `docs/INTEROP_NOTES.md` + `.claude/agents/`; `ir/model.py` is not the last word on the wire schema (cross-reference to the tool-schema drift below).
Contract shape (8): tool schema wrapped under a root `formulation` property with `oneOf` rewritten to `anyOf`; numeric/length keywords demoted to `description` text; `quality` carries three extra keys; `SolveParams.constrained`; `CompiledModel` internal fields; `verification` extra keys; per-stage `status` vocabulary unspecified in § 5; the three 409 bodies carry `job_status` where § 5 writes `status`.
Behaviour (7): the generic + data formulation branch (labelled `source: "template"`); framework 404/405 error codes; objective coefficients snapped (QC Phase 1); `d` derived from coefficient denominators only (QC 3.3 vs 3.4); slack-width overflow caps the slack range instead of reverting to unscaled; float-margin failure decertifies instead of raising; V4 uncertified/infeasible degrades to a warning.
Documented-field semantics (1, and the most consequential): model-level `verification.separation_certified` now means `all constraints certified AND float resolution proven`, not QC Phase 8's AND-over-constraints.

## Prioritized customer-visible drifts

1. **`verification.separation_certified` changed meaning, and it gates `quality.certificate`.** `app/compiler/compile.py:1006-1008` now requires two conditions beyond QC Phase 8's AND over constraints (that value moved to the new key `constraints_certified`, `:1009`): `float_resolution_ok is True`, and `feasible_exists is not False` — a model proven to have no feasible assignment is no longer certified, since T3 is conditional on a feasible point existing. Undetermined feasibility (above the exhaustive size) stays non-blocking. `app/postprocess/__init__.py:313` reads exactly this flag for § 3 stage 5 rule (a), so a model whose objective is not decimal-snappable and that is above `verify_exhaustive_max` can no longer be certified `"optimal"` by rule (a) — it now returns `"heuristic"` plus a new warning (`compile.py:959-968`). The change is strictly safer (it never claims optimality it cannot prove) and rule (b), the IR-space enumeration for n <= 18, is unaffected. **Recommend amending QC Phase 8 to define both keys**, and amending SPEC § 3 stage 5 rule (a), which still says "separation_certified is true for every constraint" — the code demands more than the SPEC text.
2. **The three 409 bodies rename `status` to `job_status`.** `app/api/routes_jobs.py:214-215` (`/result` not ready), `:241` (`/artifacts` not ready) and `:263` (`DELETE` not cancellable) carry the job status as the `job_status` extension, because `app/errors.py:44-46` now reserves `status` for the integer HTTP status code (RFC7807 §3.1) and writes the reserved members over any caller extension. § 5 literally specifies `409 RESULT_NOT_READY {status}`. This is the right call on the standard, but it is a customer-visible rename on three responses: **`docs/API.md` must document `job_status`** and § 5 should be amended. Recommend SPEC amendment.
3. **`quality` carries three undocumented keys** — `gap_vs_baseline_pct`, `baseline_feasible`, `solver_feasible` (`app/postprocess/__init__.py:336-345`) — against the five in § 4.4. `gap_vs_baseline_pct` is the "relative form" § 3 stage 5 promises without naming. With `docs/API.md` missing, integrators have no contract for them. Recommend SPEC amendment.
4. **Error codes outside the § 5 table.** `NOT_FOUND` / `METHOD_NOT_ALLOWED` on unrouted paths (`app/main.py:44,175-187`), and 422 `VALIDATION_ERROR` where a client might expect 404 for an unknown template id (`app/templates/registry.py:41-51`) or an unknown tenant on admin PATCH / rotate-key (`app/api/routes_admin.py:28-32`). All are defensible — the table has no generic not-found code — but the SPEC should state the intended code so `docs/API.md` and clients agree.
5. **`time_limit_s` above the plan cap is clamped, not rejected** (`app/services/pipeline.py:472-478`). A free-tier customer asking for 300 s silently gets 30 s, visible only as a string in `result.warnings`. This satisfies "tier-capped" as written; recommend the SPEC say "clamped, with a result warning" (or switch to 422 if rejection was intended).
6. **The `emit_formulation` wire schema no longer constrains sizes, patterns or bounds** (`app/llm/formulator.py:167-186`): `maxItems` 256/512/20, the variable-name `pattern`, `minimum: 0` and `exclusiveMinimum: 0` are folded into `description` prose, because the strict-tool grammar rejects them. Pydantic still enforces every one of them on the response, and a violation costs one repair round and can end as a customer-visible `FORMULATION_INVALID`. Recommend § 4.2 describe the shipped policy (including the root-object wrapper and `oneOf` to `anyOf`).
7. **Compiler leniency in three places, all surfacing as `certificate: "heuristic"` rather than an error**: float-margin decertification (`compile.py:1135-1142`), uncertified or provably infeasible V4 outcomes degrading to warnings (`:893-915`), and slack-width overflow capping the slack range instead of reverting to unscaled (`app/compiler/penalties.py:386-391`). Every case is flagged in `warnings[]` and `penalty_report`, never silent, and the answer is still audited against the original model — better behaviour than the documented "assert"/"compile unscaled", but not what QC § 2 Phases 3, 6 and 7 say. Recommend QC amendment.
8. **`SolveParams.constrained`** (`app/solvers/base.py:29`) is undocumented in § 3 stage 4, yet it selects the § 7.2 constrained `num_reads` formula that customers observe in `solver.params`. A third-party hardware adapter written to the SPEC would miss it. Recommend SPEC amendment.
9. **`formulation.source == "template"` for a customer-authored generic model** (`app/services/pipeline.py:165-183`). The § 4.1 vocabulary `llm|template|offline` has no value for "the customer supplied the model", so provenance is mislabelled. Recommend adding a value.

Not customer-visible, but still blocking the § 12-5 ship gate and the § 1 trust claims: the six missing docs — notably `QUANTUM_HONESTY.md`, which § 1 calls non-negotiable, and `API.md`, the contract customers integrate against and the natural home for the `job_status` rename above. The test-coverage gap flagged in the first pass is closed: cross-tenant isolation, claim-next atomicity, quota and rate limiting, key rotation, usage/CSV math and the full HTTP lifecycle are all now verified (checklist 15).
