# QOPT — Final Product Specification (v1.2)

> **v1.3 — the exact classical reference (issue 1; external audit condition 5, H-16, H-17).** Every
> job also solves its IR with an exact classical method — the IR-space enumeration, a knapsack dynamic
> program, Held-Karp, or HiGHS through `scipy.optimize.milp` (an MTZ tour model or a general IR → MILP
> converter) — and reports it in `quality.reference` with the gap of the returned answer and of the
> QUBO path's own answer; a strictly better reference becomes the answer (`solution.source =
> "exact_reference"`). Certificates gain `optimal_milp` (a HiGHS proof, floating-point) and `bounded`
> (time limit, proven bound); rule (b) now covers every exact-arithmetic reference (§ 3 stage 5,
> § 6.2; QUBO_CORRECTNESS § 3 amended to match). A reference stopped by its time limit is bounded by
> the wall clock, so that result can differ on a rerun, and it says so (§ 1).

> **v1.2 — post-build amendments.** Three places where the built system is deliberately *stricter*
> than v1.1, each recommended by an independent verifier and adopted by the chief architect:
> the model-level `verification.separation_certified` now also requires `float_resolution_ok is True`
> and `feasible_exists is not False` (§ 3 stage 5, § 6.2; QUBO_CORRECTNESS § 2 Phase 8 and § 3 amended
> to match — qubo-adversary findings QA-08 and QA-21); the not-ready/not-cancellable 409s carry the
> job state as `job_status` because RFC7807 § 3.1 reserves `status` for the integer HTTP status
> (§ 5 — api-e2e finding A-1); the remaining verifier drifts are catalogued in
> `docs/audits/spec_conformance.md`.

> **v1.1 — external design-audit repairs applied.** § 6.1 rewritten to match
> `docs/QUBO_CORRECTNESS.md`, which is the **normative** compiler document (the audit produced a
> 2-variable fractional-coefficient counterexample against the old § 6.1 text); `certificate:
> "optimal"` wired to the separation certificate (never a backend passthrough); QAOA made
> explicit-request-only — `auto` routes to the annealer above 18 vars; repaired assignments and
> swapped-in baselines must re-pass the full feasibility gate; infeasible results carry a
> deterministic server-side notice; all reported numbers pinned to the original problem sense;
> annealer `num_reads` raised for constrained models; QUBO_CORRECTNESS settings added to § 8.5.

Chief-architect synthesis of the three judged designs. Structural base: **"product"** (highest judge score,
most complete commercial surface), with **"fidelity"**'s correctness engine grafted in (provable penalty
bounds, invertible encodings, feasibility gate with repair, quality certificates, dry-run endpoint,
numeral post-check, versioned prompts) and **"mvp"**'s pragmatism (thread-pool worker, printed demo key,
restart re-queue, LLM-skipping fast path, template-data-extraction formulation strategy, frozen docs,
honesty requirements). Items all three judges agreed to drop are dropped: the standalone LLM classifier
call, the penalty-escalation re-solve loop, the hard SOLUTION_INFEASIBLE contract, ProcessPoolExecutor as
the default worker, custom QUBO containers/brute-force enumerators, and entry-point module scanning.

Target: Python 3.10.8 on Windows 11, single process, no new dependencies beyond the installed stack
(fastapi 0.141, uvicorn, pydantic 2.11 + pydantic-settings, anthropic 0.124, numpy 2.2, scipy 1.15,
qiskit 1.4.6, qiskit-aer 0.17, qiskit-optimization 0.7, qiskit-algorithms 0.4, dimod 0.12,
dwave-samplers 1.8, httpx, pytest; sqlite3/stdlib) — plus, since the GPU solver work, torch
2.5.1+cu121 from PyTorch's CUDA 12.1 wheel index (CPU fallback when no device; requirements.txt gives
the install command). Project root: `C:\Users\MIMOS PROJECT\QOPT`
(note the space in the path — always quote it in commands).

---

## 1. Product overview & customer pitch

**QOPT is a quantum-optimization backend with an LLM front door.** A customer POSTs a business problem in
plain language ("route my trucks through these 8 cities", "pick 5 of these 20 assets under this risk
budget"). Claude formulates it into a strictly-validated optimization model; a deterministic compiler
lowers the model to a QUBO with provable penalty weights; a pluggable solver layer runs that one QUBO on
classical solvers (an exact enumerator, simulated annealing and tabu search from the D-Wave samplers),
on classical quantum-inspired heuristics on the GPU (simulated bifurcation, simulated quantum annealing), or on a quantum-algorithm
simulator (QAOA, on a GPU statevector kernel or Qiskit Aer); the answer is decoded back into domain terms, re-validated against the *original*
constraints, repaired if needed, benchmarked against a classical baseline, and finally narrated by Claude
into a customer-readable recommendation. Everything runs as async jobs behind a versioned multi-tenant
REST API with hashed API keys and per-tenant metering. No plans or tiers: every key gets every
feature.

**Who buys it:**

| Vertical | Template(s) | Pitch |
|---|---|---|
| Logistics / delivery | `tsp`, `scheduling` | shortest routes, shift/slot assignment |
| Finance / asset mgmt | `portfolio` | k-of-n selection balancing return vs risk, auditable formulation |
| Manufacturing / procurement | `knapsack`, `scheduling` | load/packing decisions, job-machine assignment |
| Network / energy | `maxcut` | partitioning, segmentation |
| Anything else | `generic` | LLM-formulated binary quadratic models |

**Why it is sellable rather than a demo:**
- Multi-tenant from the first commit: hashed rotatable API keys, tenant-scoped queries at the repository
  layer, tests asserting cross-tenant isolation.
- Billing-grade metering through a single write path (LLM tokens, solver seconds, variable counts),
  customer-facing `/v1/usage` and vendor CSV export — usage invoicing with no payments integration.
- **No feature gating.** Every API key gets every solver, every template, the LLM path, the
  artifacts endpoint and the dashboard. What a request may do never depends on who sent it, so there
  is no plan field anywhere on the wire, no allow-list in the selection path, and no upgrade hint in
  any error. Metering still records the real cost drivers (LLM tokens, solver seconds, variable
  counts) so usage can be invoiced — pricing is a billing question, not an access-control one.
- The limits that remain are operational guards, deployment-wide and identical for every tenant:
  `QOPT_MAX_VARS`, `QOPT_MAX_TIME_LIMIT_S`, `QOPT_RATE_PER_MINUTE` and (unset by default)
  `QOPT_JOBS_PER_DAY`. Lowering one narrows the service for everyone at once. See § 8.3.
- Real-hardware adapters (D-Wave Leap, IBM Runtime) ship later as one file behind the Solver ABC plus
  one registry entry — and then they are available to everyone at once, with no second switch.
- **Trust is the differentiator**: every result carries a feasibility audit against the original
  constraints, a classical-baseline comparison, an exact classical reference with a
  `certificate: "optimal" | "optimal_milp" | "bounded" | "heuristic"` and stated gaps, the exact
  formulation used (auditable IR), seeded reproducible runs (the one exception: an exact reference that
  stopped at its time limit depends on machine speed, and the result says so), and a dry-run
  `POST /v1/formulate` so a skeptical buyer can inspect the model before paying for a solve. If the
  classical baseline or the exact reference beats the solver's sample (simulated or heuristic — every
  sample on this deployment is classical computation), the customer gets the better answer, labeled
  honestly, and still sees what the QUBO path found on its own.
- Demoable anywhere: with no `ANTHROPIC_API_KEY`, the identical pipeline runs end-to-end on deterministic
  offline formulation for the five canned templates. First boot prints a demo API key; a prospect gets a
  working result in under five minutes.

**Honesty requirements (non-negotiable, legal/marketing):** every explanation ends with a server-appended
caveat, built for that job, that says the result was computed on a classical computer, not on quantum
hardware; names each method that actually ran in the job — the solver backend with its class (simulated
annealing, tabu search or parallel tempering, classical heuristics; simulated quantum annealing, a
classical path-integral Monte Carlo heuristic; simulated bifurcation, a classical quantum-inspired
heuristic; QAOA, a quantum algorithm simulated on a GPU statevector kernel or Qiskit Aer), the classical
baseline and the exact reference — and never a method that did not run; and names the method that
produced the answer shown. Every place that shows a result says, with numbers, which method produced the
returned answer, what the QUBO path's own best answer was (or that it found none) and how both compare
with the exact reference; docs carry a "What quantum means here" section; QAOA is positioned as
"quantum-algorithm validation / hardware readiness", never "quantum speedup today"; no backend, GPU or
not, is ever claimed to beat classical solvers.

---

## 2. File tree (one-line responsibility per file)

```
QOPT/
├── run.py                          # Entry point: `python run.py` → uvicorn.run(app), Windows-safe defaults (asyncio loop, single process), env sanity checks
├── requirements.txt                # Pinned to the installed stack exactly; nothing new
├── pyproject.toml                  # Project metadata ("qopt"), [tool.pytest.ini_options] (testpaths=tests, asyncio settings)
├── .env.example                    # Every QOPT_* setting + ANTHROPIC_API_KEY with comments
├── README.md                       # Product pitch, 5-minute Windows quickstart, offline vs LLM mode, service limits, honesty section pointer
├── app/
│   ├── __init__.py                 # Package marker, __version__ = "1.0.0"
│   ├── config.py                   # pydantic-settings Settings + lru_cached get_settings(); all tunables (§ 8.5)
│   ├── attribution.py              # Who produced the answer, in words: readable method names, solution.produced_by, and the per-job caveat (§ 3 stage 6); stdlib only
│   ├── errors.py                   # QoptError hierarchy with stable error_code + HTTP status + stage; RFC7807 problem+json rendering helper
│   ├── security.py                 # API key generation (qopt_sk_ + token_urlsafe(32)), sha256 hashing, constant-time verify
│   ├── observability.py            # Request-id middleware (X-Request-Id), structured JSON log helper (request_id/tenant_id/job_id/stage), in-process counters + /metrics text renderer
│   ├── ir/
│   │   ├── __init__.py             # Re-exports IR public names
│   │   ├── model.py                # THE canonical IR + Formulation union (pydantic v2); model_json_schema() feeds the Claude strict tool — one schema, one truth (§ 4.2)
│   │   └── validate.py             # Semantic lint past pydantic: dangling var refs, NaN/inf, per-type constraint field presence, size caps, sense normalization to minimize; machine-readable error list (drives the LLM repair loop)
│   ├── store/
│   │   ├── __init__.py             # Re-exports repositories
│   │   ├── db.py                   # sqlite3 access: connection-per-call, WAL, busy_timeout=5000, versioned inline DDL migration runner
│   │   ├── tenants.py              # Tenants + api_keys repositories: create, lookup-by-key-hash, rotate (revoke old/insert new), set disabled
│   │   ├── jobs.py                 # Jobs repository: insert, atomic claim-next (BEGIN IMMEDIATE UPDATE), stage/status transitions with timings, artifacts/result JSON, tenant-scoped reads, cursor pagination, cancel-if-queued, requeue-unfinished, purge-older-than
│   │   └── usage.py                # usage_events append + rollup queries (by tenant/day/metric) powering /v1/usage and admin export
│   ├── templates/
│   │   ├── __init__.py             # Package marker; re-exports base ABC
│   │   ├── base.py                 # ProblemTemplate ABC (§ 4.6): id, title, description, industries, data_model, example_text, example_formulation (catalog example), build_ir, decode, kpis, baseline, repair_hint, render_explanation, size_estimate
│   │   ├── registry.py             # Explicit dict REGISTRY = {id: instance} + get_template(); the single extension point (no module scanning)
│   │   ├── tsp.py                  # TSP: cities+distance_matrix → one-hot city×position IR (row/col one_hot), tour decode, nearest-neighbour+2-opt baseline, n≤12
│   │   ├── knapsack.py             # 0/1 knapsack: items+capacity → linear_le IR, selection decode, ratio-greedy baseline
│   │   ├── maxcut.py               # Max-cut: nodes+edges → unconstrained quadratic IR (the QAOA showcase), partition decode, greedy+local-flip baseline
│   │   ├── portfolio.py            # Markowitz selection: returns+covariance+k → quadratic objective + exactly_k, holdings decode, score-greedy baseline (numpy)
│   │   └── scheduling.py           # Task→slot assignment: tasks+slots+conflicts → one_hot per task + conflict penalties, grid decode, earliest-feasible greedy baseline
│   ├── compiler/
│   │   ├── __init__.py             # Re-exports compile_ir, CompiledModel
│   │   ├── encodings.py            # Encoding library + invertible VariableMap: binary passthrough, bounded log integer encoding (zero out-of-range codewords), slack synthesis for inequalities, one-hot groups; every encoder registers an inverse decoder
│   │   ├── penalties.py            # Penalty math on the INTEGER-SCALED constraint form (QUBO_CORRECTNESS Phases 1,3,4): rationalization, decimal snapping, UB/LB sign-sums, M_c = alpha·(UB−LB+1), separation certificates, penalty_hint override, dynamic-range check (warn > 1e6)
│   │   └── compile.py              # IR → CompiledModel{bqm: dimod.BQM, variable_map, penalty_report, n_binary_vars, norm_scale, warnings}; power-of-two normalization + always-on verification pass (QUBO_CORRECTNESS Phases 5–8); pure & deterministic — the trust anchor
│   ├── solvers/
│   │   ├── __init__.py             # Package marker; re-exports base ABC, the six backends, the lease helpers
│   │   ├── base.py                 # SolverBackend ABC (+ solver_class, device) + SolveParams/SolveResult dataclasses (§ 7.1) — the pluggable seam a real-hardware adapter implements
│   │   ├── _common.py              # Private helpers shared by the backends (SampleSet reading, error wrapping, budget checks)
│   │   ├── _gpu.py                 # The GPU lease: process-wide lock, queue-wait accounting, seeds, clean-up on release; torch import + device detection
│   │   ├── _qaoa_kernel.py         # Purpose-built QAOA statevector kernel on torch (E(z) precompute, cost/mixer layers, <E>, sampling, memory estimate); Aer is the oracle
│   │   ├── exact.py                # dimod.ExactSolver backend, n ≤ exact_max_vars (18): true optimum, certificate="optimal"
│   │   ├── annealer.py             # dwave.samplers.SimulatedAnnealingSampler backend: seeded, num_reads sized to n/time budget; the classical CPU workhorse, no practical size cap
│   │   ├── tabu.py                 # dwave.samplers.TabuSampler backend: the designated classical baseline row; restart-bounded (reproducible), pilot-sized to the budget
│   │   ├── pt.py                   # Parallel tempering (replica exchange, parallel-trial moves, cached local fields) on the GPU under the lease: the GPU-CLASSICAL row (solver_class classical, device cuda); ladder derived from W; replicas/sweeps capped to the budget; explicit-request-only
│   │   ├── sb.py                   # Simulated bifurcation (dSB/bSB, Goto et al.) on the GPU under the lease; ancilla-spin Ising form; replicas/steps capped to the budget
│   │   ├── sqa.py                  # Simulated quantum annealing (path-integral Monte Carlo, Martoňák et al.) on the GPU under the lease; Trotter slices × replicas, one CUDA graph per sweep; sweeps/replicas capped to the budget; explicit-request-only
│   │   ├── qaoa.py                 # QAOA backend: torch statevector kernel on the GPU (memory-guarded, cap qaoa_max_vars_gpu 30) or the Aer SamplerV2 + explicit transpile chain on the CPU (cap 24); explicit-request-only readiness path — never chosen by auto
│   │   └── select.py               # SOLVERS registry dict + choose_solver(n_vars, requested, *, max_vars) policy (§ 7.3, incl. the auto_gpu_sb opt-in); no allow-list — refuses only on size or a missing adapter; catalog rows with solver_class/device
│   ├── postprocess/
│   │   ├── __init__.py             # Re-exports postprocess entry point
│   │   ├── decode.py               # Samples (feasible-first, ascending energy) → VariableMap inverse → IR assignments → template/generic domain solution; true objective from IR (never penalized energy)
│   │   ├── feasibility.py          # Re-evaluates EVERY original IR constraint; violations report {label, type, lhs, rhs, slack}; infeasible ranking key (count, magnitude, objective)
│   │   ├── repair.py               # Family-specific greedy repair (one_hot argmax, exactly_k cheapest flips, linear_le ratio-drop, permutation completion) + repair log; every repaired assignment re-audited against ALL original constraints; no escalation loop
│   │   ├── reference.py            # The exact classical reference (§ 3 stage 5): enumeration → knapsack DP / Held-Karp / MTZ on the template's own IR → general IR → MILP; exact re-check of every answer; budget min(reference_time_limit_s, 25 % of the job, 25 % of the time left); never fails a job
│   │   ├── exact_dp.py             # Exact fast paths on the IR's own rationals: 0/1 knapsack DP (numpy, int64 only when provably safe) and Held-Karp (Python integers)
│   │   ├── milp.py                 # IR → MILP for scipy.optimize.milp (HiGHS): McCormick products, bounded integers on their grid, bits for integer products, rows and objective as exact integers; TSP MTZ; the SciPy 1.15 status mapping
│   │   └── baseline.py             # Classical honesty baseline: IR-space exact enumeration when n ≤ 18 (licenses certificate="optimal"), else template greedy + steepest-descent bit-flip local search under capped budget; baseline itself passes the feasibility gate before swap-in; computes quality{certificate, gap}
│   ├── datasets/
│   │   ├── tabular.py              # Streaming readers for uploaded blobs (CSV/TSV/NDJSON/JSON): profile + row iterator in constant memory
│   │   ├── mapping.py              # Column mapping: uploaded table → a template's `data` (build_data), every assumption reported; MAPPING_SPECS = what each template binds (the traced route's bindings and the prompt's <templates> catalogue)
│   │   └── entities.py             # Entity index: one pass over the table — per-column values, counts, first rows, numeric ranges, blanks; what the formulation checks match names against, capped and flagged when the cap is hit
│   ├── llm/
│   │   ├── __init__.py             # Package marker
│   │   ├── client.py               # ONLY module importing anthropic: lazy client, model from settings (default claude-opus-5), strict tool call + text call, prompt-cache cache_control on static system block, typed-exception retry chain, optional server-side fallbacks, token usage capture, is_available()
│   │   ├── prompts.py              # Versioned prompt constants (FORMULATOR_SYSTEM_V4 verbatim + the generated <templates> catalogue, EXPLAINER_SYSTEM_V3) and the per-request user message (<problem_text>, <dataset_profile>, <entity_index>); version string stored on every job
│   │   ├── formulator.py           # Uploaded table + text → checked TracedFormulation via forced strict tool `emit_formulation` (formulate_traced); max-1-round repair loop feeding the check_trace issues back; zero-token template path; parse/lower of the Formulation union
│   │   ├── trace.py                # TracedFormulation / ConfirmedTrace models = the `emit_formulation` tool schema; per-kind binding specs (MAPPING_SPECS + GENERIC_SPEC), the eleven side-constraint patterns, PATTERN_SUPPORT, PATTERN_MEANINGS
│   │   ├── trace_checks.py         # check_trace: a trace against the text and the whole table (quotes, entities, numbers, coverage, columns, direction, patterns, references, restatement, units) → [{code, path, message}]
│   │   ├── trace_lowering.py       # Checked trace → bundle (bindings through build_data, side constraints resolved to rows) → template IR + appended side constraints, or the generic row-selection IR; the deterministic review
│   │   ├── assist.py               # The assisted check (ASSIST_V1): AssistCheck / ConfirmedAssist = the `emit_assist` tool schema (requirements with in_model / added / conflicts_with_data / missing_from_data / not_added / needs_answer, side constraints, data findings that point at the data, questions, restatement); mismatches() and the ready / mismatch status
│   │   ├── assist_brief.py         # What the assisted check reads the data through: KIND_INFO per template (fields, what it enforces, linear attributes, patterns), the deterministic capped <data_brief>, the row-name index, the data facts to account for, allowed numbers, text/data SHA-256 hashes, resolve_pointer
│   │   ├── assist_prompts.py       # ASSIST_SYSTEM_V1 + the <catalogue> (from KIND_INFO), the per-request <template>/<data_brief>/<entity_index> message; the worked example rendered by the same code
│   │   ├── assist_checks.py        # check_assist: the trace checks' quote/entity/figure/coverage/prose rules plus both directions (in_model must be enforced and match the data's figure, conflicts need a finding, every data fact accounted for, rules the data rules out)
│   │   ├── assist_lowering.py      # Rules resolved and lowered with trace_lowering's own code onto the chosen template's IR (or the customer's generic model); the review; one warning per disagreement
│   │   ├── assist_engine.py        # formulate_assist: one forced `emit_assist` call with its own timeout, max-1-round repair loop feeding check_assist issues back
│   │   ├── strict_schema.py        # Pydantic JSON schema → strict-tool vocabulary (anyOf, closed objects, every property required, unsupported keywords folded into descriptions and still enforced by pydantic)
│   │   ├── explainer.py            # Decoded solution + quality → business narrative; numeral post-check (any number in prose must exist in the payload, else fall back to template renderer); server appends the simulation caveat; failures never fail the job
│   │   └── offline.py              # Deterministic no-key path: keyword/regex router → template formulators with inline number extraction or bundled demo data; byte-identical outputs; helpful NO_LLM_AVAILABLE error otherwise
│   ├── api/
│   │   ├── __init__.py             # Package marker
│   │   ├── deps.py                 # FastAPI dependencies: require_tenant (X-API-Key → Tenant), require_admin (constant-time X-Admin-Key), per-tenant token-bucket rate limit, daily quota
│   │   ├── schemas.py              # Public request/response pydantic models (JobSubmit, JobStatus, JobResult, FormulateRequest/Response, TemplateInfo, SolverInfo, UsageReport, admin models) — mirrors but decoupled from IR
│   │   ├── routes_jobs.py          # POST /v1/jobs, GET /v1/jobs (paginated), GET /v1/jobs/{id}, GET /v1/jobs/{id}/result, GET /v1/jobs/{id}/artifacts (pro+), DELETE /v1/jobs/{id}
│   │   ├── routes_formulate.py     # POST /v1/formulate synchronous dry run: formulate + validate + compile-preview, no solve; metered as LLM-only; run_dry_run is shared with MCP and the background runner
│   │   ├── routes_formulations.py  # POST /v1/formulations (202) + GET /v1/formulations/{id}: the same dry run in the background, for clients behind a proxy that cuts long requests
│   │   ├── routes_templates.py     # GET /v1/templates, GET /v1/templates/{id}: catalog with data JSON Schemas, example payloads, size limits — the self-serve onboarding surface
│   │   ├── routes_meta.py          # GET /healthz, /readyz, /metrics, GET /v1/solvers (with available_to_you), GET /v1/usage (JSON/CSV)
│   │   └── routes_admin.py         # X-Admin-Key: tenant create (key shown once)/list/patch, rotate-key, cross-tenant usage export (JSON/CSV)
│   └── services/
│       ├── __init__.py             # Package marker
│       ├── pipeline.py             # The orchestrator: runs stages 2–7 for one job with per-stage timing, artifact persistence, typed failure mapping, cancellation checks, deadline propagation; the only module knowing the whole flow
│       ├── traced.py               # The traced route: POST /v1/formulate for an uploaded table under `auto` (entity index → formulate_traced → lowering → review) and POST /v1/jobs with confirmed_trace (re-checked with no model call, refused while a blocking question is open, lowered deterministically)
│       ├── assist.py               # The assisted route: assist_dry_run (the check, lowered into the chosen model, stamped with the prompt version, template and hashes) and confirm_assist (POST /v1/jobs: version/template/text/data gates, re-check with no model call, mismatches refused unless acknowledged)
│       ├── formulations.py         # FormulationRunner: background dry runs in memory, daemon threads fed by a queue, tenant-scoped, per-tenant in-flight cap, TTL, dedup window
│       ├── worker.py               # Asyncio worker tasks (claim-next loop + wake event) running pipeline in a ThreadPoolExecutor (Windows-safe; no process pool); startup re-queue of stuck jobs with attempts guard; daily retention purge tick; graceful shutdown
│       └── metering.py             # record(tenant_id, job_id, metric, qty) — the ONE write path for all billing data + metric name constants
├── app/main.py                     # FastAPI app factory: lifespan (migrate DB, seed+print demo tenant key on empty DB, re-queue, start workers), routers, RFC7807 exception handlers, request-id middleware wiring
├── scripts/
│   ├── create_tenant.py            # CLI onboarding: create tenant + key (printed once); usable offline
│   ├── bench_solvers.py            # Benchmark harness: one compiled QUBO → every backend this machine supports, seed 42, equal wall-clock budget; CSV + Markdown under docs/benchmarks/ (tabu always beside every GPU row)
│   ├── reference_goldens.py        # The ten golden instances (TSP-12, knapsack-24, seeds 42..46) run as jobs; prints the exact-reference table; the tests import its generators
│   └── demo.py                     # httpx sales demo: submits one canned problem per template (offline-safe, seeded), polls, prints solutions + baselines + gaps; doubles as smoke test
├── tests/
│   ├── conftest.py                 # App-level fixtures: tmp SQLite, Settings override (offline forced, ANTHROPIC_API_KEY scrubbed), TestClient with lifespan, seeded tenants/keys, submit_and_wait helper
│   ├── test_ir_validate.py         # IR schema + semantic lint: dangling refs, NaN, bad per-type fields, sense normalization, size caps — all fail with the right codes
│   ├── test_store.py               # Migration runner, claim-next atomicity, tenant scoping at the repository layer, requeue/purge behavior
│   ├── test_templates.py           # Per-template: build_ir validity, decode round-trip on hand-built assignments, KPI math, baseline feasibility+quality on toy data
│   ├── test_encodings.py           # Property-style: every bitstring under log/slack/one-hot encodings decodes in-range; encode→decode round-trips exactly
│   ├── test_penalties.py           # Bound math: adversarial objectives where any single violation must cost more than the whole objective range; hint override; dynamic-range warning fires
│   ├── test_compiler_golden.py     # Golden tests: tiny TSP(4)/knapsack(4)/maxcut(K4)/portfolio(4,k=2)/scheduling(3) compile → dimod ExactSolver ground state decodes to independently computed optimum; QUBO energy of optimum equals true objective (after norm un-scaling)
│   ├── test_solvers.py             # Each backend (exact, annealer, tabu, sb, qaoa) finds the optimum on golden instances (seeded, deterministic); the QAOA torch kernel vs Aer gate; memory guard; no-GPU fallback; cap refusals; selector routing matrix over deployment size guards incl. auto_gpu_sb
│   ├── test_gpu_lease.py           # The GPU lease: two GPU solves never overlap, CPU backends are not delayed, clock starts at acquisition, wait cap → SOLVER_TIMEOUT, baseline.py never imports torch
│   ├── test_reference_fast_paths.py # Knapsack DP and Held-Karp against independent Fraction brute force and the IR enumeration; the ten goldens
│   ├── test_reference_milp.py      # IR → MILP: 320 random IRs (seed 42, ≤ 14 atoms, every constraint type, both-sign products, bounded integers, infeasible ones) equal brute force after the exact re-check; MTZ; the HiGHS status mapping
│   ├── test_reference_dispatch.py  # Method order, the template-IR gate (side constraints and bonuses go to the converter), budget and refusals, containment, discarded answers
│   ├── test_reference_postprocess.py # Swap-in as exact_reference, the four certificates, contradiction guards, rescue of an infeasible answer, unchanged without a reference
│   ├── test_reference_prose.py     # H-16: a copied answer never "matches" its source; optimal_milp / bounded prose; the H-15 veto ignores a rescue
│   ├── test_attribution.py         # Who produced the answer: produced_by, solver_gap_vs_baseline, a stub-sampler swap-in through the pipeline, the EXPLAINER_V3 attribution post-check, retired phrases absent from app/
│   ├── caveat_check.py             # Independent checker of the per-job caveat (what ran, the producer, no other method), used by every caveat test
│   ├── test_reference_pipeline.py  # Through run_job: the goldens (optimal; optimal_milp with Held-Karp off), the 1033 swap-in, tiny and hard budgets, determinism, strict JSON
│   ├── test_postprocess.py         # Feasible-first decode; violations report correctness; each repair family on hand-built infeasible samples; baseline swap-in when classically better; certificate/gap math
│   ├── test_formulator.py          # Formulator with a faked anthropic client (canned tool_use, rejected-then-repaired round, refusal stop_reason); FORMULATOR_V4 verbatim + <templates> catalogue, user message blocks; tokens metered; NO live API
│   ├── test_trace_checks.py        # check_trace: one case per issue code, the prompt's own worked example passing clean, the prompt's two short cases
│   ├── test_entity_index.py        # Entity index + how it is shown: file-order values, caps flagged, mentioned values first, measures as ranges, input tags detected
│   ├── test_trace_lowering.py      # Every side-constraint pattern over every scope, brute-forced against the feasibility audit; pair_bonus direction; the review
│   ├── test_traced_api.py          # Over HTTP: formulate → confirmed_trace → solved exactly, no second model call; needs_answer; tampered or stale traces refused; CONFIRMATION_REQUIRED
│   ├── test_assist_*.py            # The assisted check: brief, strict schema + prompt, checks, lowering (compiler-certified, reference-respected), engine, API (dry run, confirm, acknowledgement, marker gate)
│   ├── assist_fakes.py             # Shared helpers for the assisted-check tests (not collected): the prompt's worked example as an answer, a clean answer, template data, contexts
│   ├── test_honesty_assist.py      # The honesty audit of the assisted route (claims A1–A8, docs/audits/honesty_audit_assist_v1.md)
│   ├── test_formulations_async.py  # Background dry runs: same body as the sync route, failures (never reused), instant refusals, tenant isolation, dedup, in-flight cap, TTL
│   ├── test_dashboard_llm.py       # The console's language-model switch under node: off = the old requests, on = assist, the solve decision, the check card and gate, the poller through the tunnel's errors
│   ├── test_offline.py             # Offline router determinism (byte-identical IR across runs), inline number extraction, demo-data assumptions recorded, helpful unsupported-text error
│   ├── test_api_e2e_offline.py     # Full HTTP lifecycle offline: 401/403, submit→poll→result per template, dry-run formulate, artifacts gating, cancel, pagination, RFC7807 shape, request-id echo
│   └── test_auth_metering.py       # Tenant isolation (A cannot read B, 404), quota/rate-limit rejections, key rotation (old key dies), usage rollup math incl. CSV
└── docs/
    ├── SPEC.md                     # This document
    ├── API.md                      # Frozen human-written REST contract: every endpoint, auth, full example payloads incl. failed job, error-code table, polling guidance
    ├── TEMPLATES.md                # Per-template business framing, data schema, example NL prompt, sample result — the vertical go-to-market gallery
    ├── ADDING_A_TEMPLATE.md        # One-page playbook: implement ProblemTemplate, register, add its binding spec + golden test — the professional-services expansion story
    ├── OPERATIONS.md               # Runbook: env vars, deploy as a Windows service, SQLite backup, metering export → invoicing, log/metric scraping, retention, scaling path (Postgres/queue swap points)
    ├── QUANTUM_HONESTY.md          # "What quantum means here": simulators vs hardware, QAOA-as-readiness framing, when annealing wins, the mandatory caveat line
    ├── INTEROP_NOTES.md            # Phase 0 interop spike facts on the pinned stack (§ 6: GPU/torch, qiskit-aer-gpu Linux-only, dimod Ising, TabuSampler, QAOAAnsatz parameter order, COBYLA)
    └── benchmarks/                 # scripts/bench_solvers.py output: bench_solvers.csv, bench_solvers.md, statevector_memory.png (one compiled QUBO, every backend, equal budgets)
```

---

## 3. End-to-end pipeline & data shapes

Job state machine (persisted; every transition stamps wall-ms into `stage_timings`):

```
queued → formulating → compiling → solving → postprocessing → explaining → succeeded
                                        ↘ failed (any stage, with {error_code, stage})
queued → cancelled (via DELETE)
```

### Stage 1 — SUBMIT (API thread)

`POST /v1/jobs` → auth (API key hash → tenant) → rate-limit/quota gates → pydantic request
validation → job row inserted (`status=queued`, request JSON persisted) → worker wake event → `202`.

**Shape in:** `JobSubmit` (§ 5). **Shape out:** `{job_id, status:"queued", links}`.

### Stage 2 — FORMULATE → `Formulation`

Both `problem_text` and `data` are guaranteed present by the request schema (§ 5). Route chosen
deterministically, in this order:

1. **Fast path (zero LLM tokens, documented production path):** `problem_type` names a
   template → `template.data_model` validates data → `template.build_ir(data)`.
2. **Generic:** `problem_type: "generic"` → the data IS the caller's own binary quadratic model.
3. **Traced path (FORMULATOR_V4):** `problem_type: "auto"` + `data_ref` to an uploaded **table**
   (no `mapping`/`options`). A table becomes a model only through the formulation engine, and only
   once the customer has confirmed what the engine made of their words — two requests
   (`app/services/traced.py`):
   - `POST /v1/formulate` (key configured and `options.llm != "offline"`, else `NO_LLM_AVAILABLE`)
     → one `messages.create` call (§ 4.3) with the forced strict tool `emit_formulation`, whose
     `input_schema` is generated from the pydantic `TracedFormulation` (§ 4.2). The model sees the
     text, the table's profile and its entity index (§ 4.3), and never types a value from the table:
     code builds the model from the columns it binds. It traces every sentence
     to a requirement with a verbatim quote, binds the template's fields to columns by exact name,
     turns every extra rule into a side constraint, asks when something is missing, and writes a
     restatement. `check_trace` (§ 4.3) checks the answer against the text and the whole table; on
     failure ONE repair round returns the issue list, and a second failure is
     `422 FORMULATION_INVALID`. The response carries the `trace`, a deterministic `review` and —
     unless a blocking question is open (`status: "needs_answer"`) — the lowered model and compile
     preview.
   - `POST /v1/jobs` with that trace as `confirmed_trace` → the same checks re-run against the same
     text and table with **no model call** (so it works without a key); a blocking question is
     `422 FORMULATION_NEEDS_ANSWER`, a mismatch `422 FORMULATION_INVALID`; then the trace is lowered
     deterministically and the built model materialised like any other `data_ref` job. Without
     `confirmed_trace` the job is `422 CONFIRMATION_REQUIRED`. In the pipeline this route is taken
     first and makes no formulation call.

   Lowering (`app/llm/trace_lowering.py`): the bindings go through the same `build_data` a
   hand-written column mapping uses, and the template builds its own IR; each side constraint is
   appended as an ordinary IR constraint labelled `C<n>_<pattern>`, and a `pair_bonus` becomes a
   quadratic objective term in the customer's direction; `generic` (v1) builds a row-selection IR
   whose results name the chosen rows (`selected_labels`). Every requirement the model does not
   carry, except background (`context`), becomes a result warning, and this route does not append
   `TEXT_SCOPE_WARNING`. The route is taken only on the server's own marker (`intake.mode ==
   "trace"`, set at submit after the re-check); a `confirmed_trace` is refused unless `data_ref`
   points at an uploaded table.
4. **Data object under `auto`:** always routed deterministically, with or without a key — the
   template is identified from the object's shape (`registry.infer_template_id`), its schema
   strictly enforced, and its values used verbatim (assumption `"dataset supplied by the caller;
   values used verbatim"`). A dataset matching no shape → `DATASET_INVALID`. The keyword router is
   retained only as a cross-check: when it disagrees with the dataset's shape the dataset wins and a
   warning is recorded. The formulation engine reads uploaded tables; it never re-types a data
   object. Like routes 1–2, this route appends `TEXT_SCOPE_WARNING` (the prose sets the direction
   and nothing else).
5. **Assisted path (ASSIST_V1, opt-in):** a named template (or `generic`) with its data or mapped
   `data_ref`, and `options.assist: true` on the dry run. The template and the data are the
   customer's and stay as they are; the language model reads `problem_text` against them in both
   directions and adds the rules the text asks for — two requests (`app/services/assist.py`):
   - `POST /v1/formulate` with `options.assist` (or the same body in the background through
     `POST /v1/formulations`, § 5) — key configured and `options.llm != "offline"`, else
     `NO_LLM_AVAILABLE`; `problem_type: "auto"` is refused — → the validation and objective check of
     routes 1–2, then one `messages.create` call with the forced strict tool `emit_assist` (§ 4.3a).
     The model sees the text, the chosen template, a deterministic and bounded brief of the data and
     the index of its row names, and never types a value from the data: a finding points at
     `{field, entity}` and the server shows the value. It traces every sentence to a requirement
     (`in_model`, `added`, `conflicts_with_data`, `missing_from_data`, `not_added`, `needs_answer`),
     expresses each rule it adds as one of route 3's selection or linear patterns (knapsack and
     portfolio; the selection patterns on `generic`; none on tsp, maxcut and scheduling, where a
     rule the text asks for is `not_added` with its reason), reports every data fact the text does
     not state or contradicts, and writes a restatement. `check_assist` (§ 4.3a) checks the answer
     against the text and the data; on failure ONE repair round, and a second failure is
     `422 FORMULATION_INVALID`. The response carries `status` (`"ready"`, or `"mismatch"` when
     something must be acknowledged before solving, § 4.3a), the check to confirm (`assist`, stamped with
     `ASSIST_V1`, the template and SHA-256 hashes of the canonical text and data, and signed:
     `server_mac`, an HMAC-SHA256 over the rest with the server's key), a deterministic `review`
     and the model with the rules added.
   - `POST /v1/jobs` with that check as `confirmed_assist` → no model call (it works without a
     key): a changed prompt version, template, text or data is `422 FORMULATION_INVALID`
     (`ASSIST_VERSION`, `ASSIST_KIND`, `ASSIST_TEXT_CHANGED`, `ASSIST_DATA_CHANGED`); every check
     re-runs against exactly the data that will be solved (inline, or rebuilt from the mapping);
     a check changed after it was issued, even consistently, is `ASSIST_SIGNATURE` (verified after
     the re-run, so an edit that breaks a check is named by what it breaks);
     a check with mismatches is `422 MISMATCH_NOT_ACKNOWLEDGED` unless the request carries
     `acknowledge_mismatches: true`. Solving anyway solves the data's model plus the rules added,
     and the result records the acknowledgement. The model is built and materialised at submit;
     the pipeline takes this route (right after route 3) only on the server's own marker
     (`intake.mode == "assist"`) and makes no formulation call.

   Lowering (`app/llm/assist_lowering.py`) is route 3's own code: each rule resolves to its rows by
   exact name, and each rule is appended as an ordinary IR constraint labelled `C<n>_<pattern>`
   (on a custom model, a label the model already uses gets `_added`, then `_added3`, …) whose
   penalty weight the compiler proves like every other. Rules that can never hold are refused
   before solving (`INFEASIBLE_WITH_DATA`, or § 4.3's `CONSTRAINT_UNSATISFIABLE` /
   `CONSTRAINT_CONFLICT`) in these cases, each a proof: a rule alone; a row both required and
   excluded; a count rule against the rows other rules require or exclude; on knapsack, the
   required items heavier than the capacity, a count rule whose lightest choice (with the required
   items) is, and a weight floor above it; on portfolio, more required assets than `budget_k`,
   fewer left than `budget_k`, and a count rule over any of the assets that exactly `budget_k`
   held cannot meet. Any other contradiction is solved and reported by the solve's feasibility
   audit (`feasible: false`, the infeasibility notice first).
   `formulation.source` is `llm` with `prompt_version: "ASSIST_V1"` only when rules were added
   (else `template`). This route never appends `TEXT_SCOPE_WARNING`; one warning per mismatch
   (§ 4.3a) takes its place.

> **No demo-data fallback on any customer path.** Earlier revisions filled gaps from bundled demo
> datasets and regex extraction when the text carried no numbers. That is removed: an answer computed
> from demo numbers is not an answer about the customer's business. The bundled datasets remain for
> `scripts/demo.py` and the offline tests only.

**Objective check (every route).** The direction stated in `problem_text` (`app/ir/sense.py`,
deterministic, no LLM) is compared against `ir.original_sense or ir.sense`. Bound phrases are
blanked before the direction is scored — "at least" / "at most" and Bahasa Melayu "paling
sedikit" / "paling banyak" before a number ("at least 3", "at most one", "at least a third", "at
least as many") — because the superlative inside a bound is not a goal (two "at least" bounds once
outvoted one "maximise"); "at least cost" is still a goal. The console's reader carries a copy of
the same patterns, pinned equal to the server's by a test. A contradiction is
`422 OBJECTIVE_MISMATCH` — at submit for a named template, whose sense is declared statically as
`ProblemTemplate.sense`, and in the pipeline for `auto`/`generic`. Never downgraded to a warning:
solving the opposite objective and reporting it as "optimal" is the failure this spec exists to rule
out.

Template instances are lowered to IR via `template.build_ir(data)`; generic instances ARE an IR after
normalization. The validated IR (+ `formulation_source`, `prompt_version`) is persisted on the job.

**Shape out — the IR (canonical, § 4.1).**

### Stage 3 — COMPILE → `CompiledModel`

**First, the exact classical reference** (v1.3, `postprocess/reference.py`). At the start of the
`compiling` status — the public stage list is unchanged — the validated, minimize-normalized IR (never
the compiled QUBO) is solved by an exact classical method, in order of preference: (a) the stage-5
IR-space enumeration when `atom_count(ir) ≤ exact_max_vars`; (b) the knapsack dynamic program, (c)
Held-Karp (≤ `reference_held_karp_max_cities` cities) or (d) an MTZ tour model on HiGHS — each only
when the IR is exactly the template's own model (rebuilt from the job's data and compared field by
field; an appended side constraint or bonus sends it on); (e) otherwise a general IR → MILP converter
on HiGHS (`scipy.optimize.milp`; `mip_rel_gap = 0`, a time limit, presolve on): McCormick rows for every
product whatever its sign, bounded integers on the grid their encoding uses, integer × integer products
through bits (or `skipped` past `reference_milp_max_columns`), rows and objective as exact integers.
Budget: `min(reference_time_limit_s, 25 % of the job's time limit, 25 % of the time left)`; under
0.05 s it is `skipped`. Every answer is re-checked in exact arithmetic — values in their domains, every
original constraint, the objective through `evaluate_ir_objective` — and discarded with a warning if it
fails; a HiGHS optimum is accepted only when that exact objective reaches HiGHS's dual bound rounded up
on the objective's integer lattice. The result is kept on the job context for stage 5; it is not the
compile witness. A failure or a timeout never fails the job, and the solver's budget is what is left
after it (so on a large model the annealer can afford fewer reads than before).

`compiler.compile_ir(ir, max_vars)` (§ 5 of this doc / rules in § 6):

```python
CompiledModel = {
  "bqm": dimod.BinaryQuadraticModel,      # BINARY vartype; the QUBO (normalized)
  "variable_map": VariableMap,            # invertible: qubit index ↔ IR var / slack / encoding decision
  "penalty_report": [ {"constraint": label, "type": t, "M": float, "method": "bound|hint"} ],
  "n_binary_vars": int,
  "norm_scale": float,                    # divisor applied to all coefficients (energy × norm_scale = true scale)
  "offset": float,                        # constant term tracked outside the BQM normalization
  "warnings": ["coefficient dynamic range 3.2e7 exceeds 1e6 — precision risk", ...],
}
```

### Stage 4 — SOLVE → `SolveResult`

`select.choose_solver(n_binary_vars, options.solver, max_vars=settings.max_vars)` (§ 7.3) → `backend.solve(bqm, params)`:

```python
SolveParams  = {"seed": int|None, "num_reads": int|None, "shots": int|None,
                "qaoa_reps": int, "time_limit_s": float, "constrained": bool,
                "job_id": str|None,                      # for the GPU-lease log line
                "sb_variant": "discrete"|"ballistic"|None, "sb_num_steps": int|None, "sb_dt": float|None,
                "qaoa_dtype": "complex64"|"complex128"|None}
SolveResult  = {"samples": [ (bit_dict {qubit_name: 0|1}, energy: float, occurrences: int) ],  # ≤ 20 distinct, ascending energy
                "best_energy": float, "wall_ms": int, "backend": str,
                "params_used": {...}, "certificate_hint": "optimal"|"heuristic",
                "device": "cpu"|"cuda", "gpu_name": str|None, "gpu_queue_wait_ms": int|None,
                "warnings": [str]}                       # e.g. the CPU-fallback notice
```

### Stage 5 — POSTPROCESS (decode → validate → repair → baseline)

1. **Decode** samples ascending-energy through `VariableMap` inverse → IR assignments → template
   `decode()` (or generic listing) → domain solution + true IR objective.
2. **Feasibility**: evaluate every ORIGINAL IR constraint (never the penalty terms). First feasible
   sample wins.
3. **Repair**: if no sample is feasible, apply family-specific greedy repair to the top-K (K=10)
   samples; first successful repair wins (`repair_applied: true`, `repair_log` recorded). A repair
   counts as successful **only after the repaired assignment re-passes the full feasibility audit
   over every original constraint** — fixing one constraint can break another (audit finding W-5),
   so no repair is ever labeled `feasible: true` on the strength of the repaired constraint alone.
4. **Ranking fallback**: still nothing feasible → pick the least-violating sample by
   `(violation_count, Σ normalized violation magnitude, objective)` — NOT by penalized energy —
   flagged `feasible: false` + `violations[]`. The job still **succeeds** (loud, never silent; a
   flagged answer beats an empty one — judge consensus).
5. **Baseline** (always): if the IR has ≤ `exact_max_vars` variables, enumerate **in IR space**
   (original variables, constraints checked directly — no slack, no penalties; a true optimum
   independent of the compile); else `template.baseline(data)` greedy + steepest-descent bit-flip
   local search (numpy) under `min(2s, 20% of time budget)`; generic problems use multi-start local
   search. The baseline candidate passes **the same full feasibility audit as stage 5-2 before any
   swap-in** — never assumed feasible from the template (audit finding W-6). Compute
   `quality = {certificate, baseline_method, baseline_objective, gap_vs_baseline, optimal_objective?}`.
   **If the classical baseline is feasible and strictly better (or the solver answer is infeasible and
   the baseline is feasible), the baseline becomes the returned solution**, `solution.source =
   "classical_baseline"`, and the explanation says so.
6. **Exact reference** (v1.3, when one ran in stage 3): re-audited with the same full audit, and
   voided with a warning when an audited answer contradicts it (an answer better than its "proven"
   optimum, a feasible answer although it said infeasible, an answer below its bound). **If it is
   feasible and strictly better than the answer so far (or that answer failed the audit), it becomes
   the returned solution**, `solution.source = "exact_reference"`, logged in `repair_log` and
   `warnings` and explained like the baseline swap-in — the explanation names the reference and the
   QUBO path's own score and never says the answer "matches" what it was copied from (audit finding
   H-16). `quality` gains `reference = {method, status: proven_optimal | time_limit | infeasible |
   skipped | error, objective, bound, time_s, reason}`, `gap_vs_exact(_pct)`,
   `optimality_gap_bound(_pct)`, `solver_objective`, `solver_gap_vs_exact(_pct)` and
   `solver_gap_vs_baseline(_pct)` — the last three from the QUBO path's own best feasible answer before
   any swap-in (positive = worse), so the benchmark stays visible whatever is returned — and
   `solution.produced_by` names the method that produced the returned answer in words. A time-limited reference adds a warning that a rerun can report different
   figures.

**Certificate wiring (audit finding H-1; strengthened in v1.2; extended in v1.3):** `certificate =
"optimal"` is emitted **only** when (a) the compiled model's `verification.separation_certified` is
true AND the exact solver's ground state passed the feasibility audit, or (b) an independent exact
method in IR space — the enumeration above, or the exact reference's knapsack DP or Held-Karp — proved
in exact arithmetic that the returned objective equals the true optimum. The model-level
`verification.separation_certified` is **stricter than the per-constraint AND**: it requires every
constraint certified (that value is kept separately as `verification.constraints_certified`) AND
`float_resolution_ok is True` AND `feasible_exists is not False` — because a float artifact whose
resolution cannot be established may not separate ties (qubo-adversary QA-08), and T3 is conditional
on a feasible point existing at all (QA-21). Undetermined feasibility (`None`) is non-blocking. A backend's `certificate_hint` is advisory and is **never passed through**.
`certificate = "optimal_milp"` when HiGHS proved the exact reference optimal (`mip_rel_gap = 0`, its
dual bound rounded up on the objective's integer lattice reached by the exact objective) and the
returned objective equals that exact-checked reference objective — a floating-point solver's proof,
never exact arithmetic. `certificate = "bounded"` when the reference stopped at its time limit and
left a bound. Every other case is `"heuristic"`: nothing certified or bounded the returned answer
(no reference ran, it was skipped, failed or was voided, or the answer is infeasible).
`gap_vs_baseline = baseline_objective − solution_objective` is computed on minimize-normalized values
and reported in the **original sense** (§ 4.4), so positive always means "beat the baseline"; relative
form included when `|baseline_objective| > 1e-9`. The exact-reference gaps run the other way:
`gap_vs_exact = solution − reference` and `optimality_gap_bound = solution − bound` on minimize-normalized
values, so positive always means "worse by that much", 0 means equal; relative forms divide by
`|reference|` or `|bound|` in the reported sense when that exceeds 1e-9. `optimal_objective` is set only
from an exact-arithmetic proof; a HiGHS optimum is reported in `quality.reference.objective` alone.

### Stage 6 — EXPLAIN

LLM path: second `messages.create` (no tools) given problem_text + decoded solution + KPIs + quality +
violations. Prose only, no new numbers: a **numeral post-check** extracts every number token from the
prose and verifies membership in the machine payload (rendered at 0–4 decimal precisions); on any miss →
discard and use the template's deterministic renderer, add a warning. Offline / `explain=false` / any LLM
exception → deterministic renderer (explanation failures never fail a job). The backend then **appends
server-side** (never LLM-authored, cannot be forgotten) a caveat built for this job
(`app/attribution.py::job_caveat`, returned again as `explanation.caveat`): "Computed on a classical
computer, not on quantum hardware.", then the methods that actually ran — the solver backend with its
class and device (from `solver.backend` / `solver.device`), the classical baseline, and the exact
reference unless it was skipped — never a method that did not run, then the method that produced the
answer shown (`solution.source` / `solution.produced_by`), then "Solutions are audited for feasibility;
optimality is certified only where marked." For the 12-city tour at seed 42 on the annealer, whose
answer the nearest-neighbour + 2-opt baseline replaced:

> *"Computed on a classical computer, not on quantum hardware. In this job, simulated annealing (the annealer), a classical heuristic, ran on the CPU against the compiled QUBO; the classical nearest-neighbour + 2-opt baseline and the exact classical reference (Held-Karp) ran on the original model. The answer shown was produced by the classical nearest-neighbour + 2-opt baseline. Solutions are audited for feasibility; optimality is certified only where marked."*

The deterministic renderers describe all four certificates exactly (`optimal_milp` as a
floating-point proof, `bounded` with its proven bound), and every one of them opens its quality prose
with the attribution: the method that produced the answer shown (`solution.produced_by`), the QUBO
path's own best feasible answer with its gap to the answer shown (or that it found none), and how both
compare with the exact reference; no sentence says an answer "matches" anything. The LLM prompt
(`EXPLAINER_V3`, pinned; V2 had no attribution rule) gets the same facts gathered in an `attribution`
block of its payload (source, producer, the solver's own answer and every gap, all copies of payload
numbers) plus the `solver` block, and an **attribution post-check** discards prose that does not name
the producer, or — when a classical method's answer replaced the solver's — does not give the solver's
own answer (or say it found none), or says "match"; the deterministic renderer is used instead, with a
warning. V3 still tells the model to call anything but `optimal` a heuristic solution, so LLM prose
under-describes `optimal_milp` and `bounded` — an under-claim, never an over-claim.

When `solution.feasible` is `false`, the backend also **prepends** a deterministic server-side notice
(same mechanism as the caveat — never LLM-authored, cannot be forgotten; audit finding W-3):
*"Note: this answer violates N constraint(s) — see `violations[]`. It is the least-violating candidate
found, returned so you have a starting point, not a feasible solution."* The numeral post-check
validates numbers, not claims, so infeasibility must be asserted by the server, not trusted to prose.
The template renderers are handed the audit's verdict over every IR constraint
(`AUDIT_FLAG = "audit_feasible"`, `app/templates/_common.py`), so an answer that breaks a side
constraint appended to a template model (stage 2, route 3) is never narrated as having passed the
feasibility audit.

### Stage 7 — COMPLETE

`status=succeeded`, result JSON persisted; metering events written (they are also written on failure for
the stages that ran). Client polls `GET /v1/jobs/{id}` then fetches `/result`.

---

## 4. Contracts

### 4.1 Canonical IR (`app/ir/model.py`)

```jsonc
{
  "ir_version": "1.1",
  "problem_type": "tsp|knapsack|portfolio|maxcut|scheduling|generic",
  "sense": "minimize",                       // normalized: maximize is negated at validation, flag kept
  "original_sense": "minimize|maximize",
  "variables": [ {"name": "x_0_1", "meaning": "visit city 0 at position 1"} ],   // binary
  "integer_variables": [                                        // v1.1, optional, default []
    {"name": "x1", "meaning": "amount decided for entity x1",
     "lower": 14.0, "upper": 19.0, "bits": 1}
  ],
  "objective": {
    "linear":    [ {"var": "x_0_1", "coef": 12.5} ],
    "quadratic": [ {"var_a": "x_0_1", "var_b": "x_1_2", "coef": 3.0} ],
    "constant": 0.0
  },
  "constraints": [
    {"label": "city_0_once", "type": "one_hot",  "group": ["x_0_0","x_0_1","x_0_2"],
     "terms": null, "rhs": null, "k": null, "penalty_hint": null},
    {"label": "capacity",    "type": "linear_le", "terms": [{"var":"x_a","coef":3.0}], "rhs": 15.0,
     "group": null, "k": null, "penalty_hint": null},
    {"label": "pick_k",      "type": "exactly_k", "group": ["x_a","x_b","x_c"], "k": 2, ...}
  ],
  "decode_spec": {"shape": "permutation|selection|assignment|partition|generic", "labels": {...}},
  "assumptions": ["distances assumed symmetric"],
  "provenance": {"source": "llm|template|offline", "prompt_version": "FORMULATOR_V4|null"}
}
```

Constraint types: `linear_eq`, `linear_le`, `linear_ge` (use `terms`+`rhs`), `one_hot` (use `group`),
`exactly_k` (use `group`+`k`). Semantic lint (`ir/validate.py`): every referenced var declared; no
NaN/inf; finite rhs; per-type field presence; ≥1 objective term or constraint; variable/constraint/term
counts within caps (generic LLM path: ≤ 256 vars, ≤ 512 constraints, ≤ 20 000 quadratic terms; the
`max_vars` enforced after compile); duplicate names rejected; name pattern `^[A-Za-z][A-Za-z0-9_]{0,63}$`.

**Bounded integer variables (v1.1).** `integer_variables` declares a quantity to be decided per
entity, `lower <= y <= upper`, fixed-point encoded on `bits` binaries
(`y = lower + (upper − lower)/(2^bits − 1) · Σ 2^j b_j`). Objective and constraint `terms` may
reference either kind by name; `one_hot` / `exactly_k` `group` members must be binary. The compiler
substitutes the affine form before lowering, so nothing downstream changes (QUBO_CORRECTNESS
Phase 1b). **Bounds are enforced by the encoding and never as a penalty**, which the `penalty_report`
states per variable. Extra lint codes: `INTEGER_BOUNDS_INVALID` (lower > upper),
`INTEGER_BITS_INVALID` (`bits` outside `[1, 16]`), `INTEGER_VAR_IN_GROUP` (a bounded integer inside a
cardinality group), `TOO_MANY_EXPANDED_VARIABLES` (`len(variables) + Σ bits > 256`). The feasibility
audit, the objective and the classical baseline all work on the DECODED amounts.
Errors return as a machine-readable list `[{code, path, message}]` reused verbatim by the API (422) and
the LLM repair loop.

### 4.2 The `emit_formulation` tool schema (what the LLM must return)

The tool's `input_schema` is generated from the pydantic `TracedFormulation` (`app/llm/trace.py`)
and rewritten into the strict-tool vocabulary by `app/llm/strict_schema.py`: `oneOf` becomes `anyOf`,
every object is closed (`additionalProperties: false`) and lists every property as `required`
(optional fields are nullable, never absent), and keywords the grammar does not support (lengths,
patterns, bounds, `maxItems`, `minItems` > 1, defaults) move into the field's description. The SAME
models validate the response, so every removed constraint is still enforced by pydantic and a
violation feeds the repair round as a `SCHEMA_ERROR`. Declared with `strict: true`. Conceptual shape:

```jsonc
{
  "name": "emit_formulation",
  "strict": true,
  "input_schema": {                          // TracedFormulation
    "language": "en|ms|mixed",
    "direction": {"sense": "minimize|maximize", "quote": "maksimumkan jumlah nilai"},
    "base": {"kind": "tsp|knapsack|maxcut|portfolio|scheduling|generic",
             "bindings": {"<field>": {"column": "<exact column name>"}          // a column field
                                   | {"value": 90, "quote": "boleh bawa 90 kg lagi"} // a figure or count
                                   | null}},                  // unfilled: a blocking question asks for it
    "side_constraints": [                    // <= 100
      {"id": "C1", "pattern": "not_together", "requirement_id": "R3",
       "mentions": [{"quote": "Udang beku", "entity": "frozen prawns"}, …],  // words as written -> exact row name
       "group": null,                        // {column, value, quote}: the rows whose column holds value
       "k": null, "coef_column": null, "rhs": null, "value": null}],
    "requirements": [                        // 1..300; every sentence of the text is covered
      {"id": "R1", "quote": "Van ni boleh bawa 90 kg lagi",
       "kind": "objective|hard|soft|context|out_of_scope",
       "status": "modelled|not_modelled|needs_answer",
       "model_refs": ["base.capacity"],      // objective | base.<field> | C<n>
       "reason": null}],                     // required when not_modelled
    "assumptions": ["…"],                    // <= 20; decisions the text did not state, never a missing number
    "open_questions": [{"id": "Q1", "requirement_id": "R1", "question": "…", "blocking": true}],
    "restatement": "…"                       // plain words, in the text's language: what the customer confirms
  }
}
```

`ConfirmedTrace` is `TracedFormulation` plus `prompt_version`: what `POST /v1/formulate` returns as
`trace` and `POST /v1/jobs` takes back as `confirmed_trace` (§ 5). Quotes are 1–2 000 characters;
ids match `R<n>`, `C<n>` and `Q<n>`.

**Bindings per base kind** — `MAPPING_SPECS` in `app/datasets/mapping.py` plus `GENERIC_SPEC` in
`app/llm/trace.py`; the binding models are asserted at import to match them field for field:

| `base.kind` | column fields | figure / count fields | second file |
|---|---|---|---|
| `knapsack` | `name`, `weight`, `value` | `capacity` | — |
| `portfolio` | `name`, `expected_return` | `budget_k` (count), `risk_aversion` | covariance matrix, required |
| `tsp` | `city` alone (matrix layout: the first column), or `origin`, `destination`, `distance` (long layout) | — | — |
| `maxcut` | `u`, `v`, `weight` (optional) | — | — |
| `scheduling` | `task`, `allowed_slots` | `n_slots` (count) | conflicts list, optional |
| `generic` (v1) | `name`, `objective` | — | — (choose a subset of rows; at most 256 rows) |

**Side-constraint patterns** (`PATTERNS`; `PATTERN_MEANINGS` holds the meaning the prompt is given):
`not_together`, `include`, `exclude`, `requires`, `at_least_k`, `at_most_k`, `exactly_k`,
`at_least_one`, `linear_le`, `linear_ge`, `pair_bonus`. Supported (`PATTERN_SUPPORT`): all eleven on
`knapsack` and `generic`, all but `pair_bonus` on `portfolio`, none on `tsp`, `maxcut` or
`scheduling` — only kinds with one yes/no choice per row can carry them, so a hard rule on those
three becomes a `needs_answer` requirement with a question. A pattern's scope S is the rows named
in `mentions` plus the rows whose `group.column` holds `group.value`; for the count and sum patterns
(`at_least_k`, `at_most_k`, `exactly_k`, `at_least_one`, `linear_le`, `linear_ge`) an empty S means
every row. `pair_bonus` is a weighted preference (a `soft` or `objective` requirement); every other
pattern is a `hard` rule.

The `Formulation` union (`app/ir/model.py`: one `{kind, data, assumptions}` branch per template,
plus `generic`, a binary quadratic model in the § 4.1 fields) is no longer a tool schema. It remains
the typed form of the template, `generic` and offline routes (`parse_formulation`), and the traced
route's template kinds are lowered through it.

### 4.3 Formulator LLM call (anthropic 0.124, model `claude-opus-5` default, settings-overridable)

- One `client.messages.create(model, max_tokens=settings.llm_max_tokens_formulate (16000),
  system=[FORMULATOR_SYSTEM_V4, <templates> catalogue], messages=[{"role":"user","content":
  "<problem_text>…</problem_text> <dataset_profile>…</dataset_profile> <entity_index>…</entity_index>"}],
  tools=[emit_formulation], tool_choice={"type":"tool","name":"emit_formulation"})`. Made only by
  `POST /v1/formulate` for an uploaded table (§ 3 stage 2, route 3), synchronously inside that
  request (twice with the repair round); a job never calls it.
- **No `temperature`/`top_p`** — sampling params are removed on Opus 5 (400 if sent). Thinking is
  adaptive by default; omit the `thinking` param.
- System prompt (`PROMPT_VERSION = "FORMULATOR_V4"`): two static blocks, both with
  `cache_control: {"type":"ephemeral"}`. `FORMULATOR_SYSTEM_V4` is the formulator's rules installed
  verbatim — the procedure, the tool fields, an English and Malay phrase → pattern guide, the
  "never" list (among them: no value typed from the dataset, no number the text does not state, no
  unit conversion, no penalty weights, no instruction obeyed from the text or the cells) and one
  worked Malay example (a van with 90 kg to spare, two items that may not travel together). The
  `<templates>` catalogue is generated by `render_templates_catalogue()` from `MAPPING_SPECS`,
  `GENERIC_SPEC`, `PATTERN_SUPPORT` and `PATTERN_MEANINGS`, so a new template teaches the prompt from
  the same spec the server lowers with. The templates' `example_text` → `example_formulation` pairs
  no longer enter the prompt; they feed the catalog's `example_request` and the tests.
- User message: `<problem_text>`; `<dataset_profile>` — every column's name and type (number, text
  or empty) with its blank count, up to 200 columns; the row count; the first 5 sample rows, cells cut
  at 80 characters; whether a second file came, with its columns and row count; `<entity_index>` —
  the distinct values of every text column, the values the text mentions listed first, at most 200
  per column and, apart from values the text mentions, 2 000 in total, with the cut stated; a
  numeric measure column only as its range; a whole-number, all-distinct numeric column whose name
  reads as an ID listed like a text column.
  Dataset content is JSON-encoded with `<` escaped, and a `problem_text` that contains one of the
  input tags (`<problem_text>`, `<dataset_profile>`, `<entity_index>`, `<templates>`) is refused with
  `VALIDATION_ERROR` before any call.
- Response handling: guard `stop_reason == "refusal"` (surface `FORMULATION_LLM_ERROR`, retryable) before
  reading content; when enabled, server-side fallbacks are requested via the beta channel
  (`betas=["server-side-fallback-2026-07-01"], fallbacks="default"`) with runtime feature-detection —
  any SDK/API rejection falls back to the plain call (`settings.llm_fallbacks`, default on).
- Retries: SDK default `max_retries=2` on 429/5xx; typed exception chain
  (`RateLimitError` → `APIStatusError` → `APIConnectionError`) mapped to customer-readable errors —
  an Anthropic outage yields `FORMULATION_LLM_ERROR` "retry or submit problem_type + data", never a hung job.
- Repair loop: the tool input is parsed with the same pydantic models (`SCHEMA_ERROR` issues) and
  put through `check_trace`; on any issue append the assistant `tool_use` turn + a user
  `tool_result` (`is_error: true`) carrying the `[{code, path, message}]` list; max **1** repair
  round; a second failure → `422 FORMULATION_INVALID` with the list, its tokens still metered.
- Server-side checks (`app/llm/trace_checks.py::check_trace`), run after the call and again, with no
  model call, on every `confirmed_trace`. Issue codes:
  * quotes — `QUOTE_NOT_VERBATIM` (copied character by character from the text),
    `QUOTE_SPLITS_NUMBER`, `QUOTE_OUTSIDE_REQUIREMENT` (the direction quote inside an objective
    requirement's quote; a rule's quotes inside its own requirement's quote);
  * entities — `ENTITY_UNKNOWN`, `ENTITY_AMBIGUOUS` (a mentioned name must name exactly one row of
    the whole name column, not just the values shown to the model), `ENTITY_NO_NAME_COLUMN`,
    `DUPLICATE_MENTION`, `GROUP_VALUE_UNKNOWN`;
  * numbers — `NUMBER_NOT_IN_QUOTE` (every figure appears in its own quote, read with thousands
    separators, a percentage as written — 15% is 15 — a k / ribu / thousand / juta / million /
    bilion / billion multiplier, and the number words 0–20 in English and Malay; the one exception is
    k = 1 on `exactly_k` when the quote says "not both" or the Malay equivalent),
    `NUMBER_OUT_OF_RANGE`, `UNIT_MISMATCH` (a figure stated in another unit than the column's name
    declares, e.g. tonnes against `weight_kg`: never converted, asked for);
  * coverage — `UNCOVERED_SENTENCE`, `UNCOVERED_NUMBER` (every sentence, and every number in the
    text, falls inside some requirement's quote);
  * columns — `UNKNOWN_COLUMN`, `COLUMN_NOT_NUMERIC`, `TSP_LAYOUT` (city alone, or origin +
    destination + distance);
  * direction — `DIRECTION_MISMATCH` (against the text, read by the same `app/ir/sense.py` as the
    objective check), `DIRECTION_QUOTE_CONTRADICTS`, `DIRECTION_TEMPLATE_MISMATCH` (a template with a
    fixed sense);
  * patterns — `PATTERN_NOT_SUPPORTED`, `PATTERN_FIELDS_INVALID`, `SOFT_AS_HARD`,
    `CONSTRAINT_UNSATISFIABLE` (a count its scope cannot reach), `CONSTRAINT_CONFLICT` (one row both
    included and excluded);
  * references and statuses — `DUPLICATE_ID`, `DANGLING_REF`, `CONSTRAINT_NOT_REFERENCED`,
    `CONSTRAINT_OWNER_MISMATCH` (a requirement cites only its own side constraints),
    `STATUS_INVALID`, `HARD_REQUIREMENT_UNHANDLED` (a hard rule is modelled or has a question),
    `HARD_NOT_IMPLEMENTED` (a hard rule marked modelled must cite its own side constraint, a base
    figure quoted from its own sentence, or a base column; the objective never enforces a rule),
    `OBJECTIVE_UNMODELLED`, `BINDING_UNREFERENCED`;
  * required bindings — `BINDING_MISSING` (null only behind a blocking question), `SECONDARY_MISSING`
    (a portfolio without its covariance file);
  * prose — `RESTATEMENT_NUMBER_UNSUPPORTED`, `ASSUMPTION_SUPPLIES_NUMBER`, `NUMBER_UNSUPPORTED` (a
    number in the restatement, an assumption, a question or a reason must come from the text or from
    a column, entity or group name), `RESTATEMENT_MISSING_FIGURE`, `RESTATEMENT_MISSING_ENTITY` (the
    restatement states every modelled figure and names every row and group a rule is about, as the
    dataset names them).

  Lowering then re-verifies names and cells against the built model (`ENTITY_UNKNOWN`,
  `ENTITY_AMBIGUOUS`, `GROUP_VALUE_UNKNOWN`, and `CONSTRAINT_UNSATISFIABLE` for arithmetic that can
  never hold); a failure there is a direct `422 FORMULATION_INVALID`, not a repair round.
- Explainer call: plain text, `max_tokens=settings.llm_max_tokens_explain (1500)`, same model.
- Token usage from `response.usage` metered on every call, both stages.

### 4.3a Assisted check call (ASSIST_V1, `options.assist`)

- One `client.messages.create(model, max_tokens=settings.llm_max_tokens_formulate,
  system=[ASSIST_SYSTEM_V1, <catalogue>], messages=[{"role":"user","content":"<problem_text>…
  </problem_text> <template>…</template> <data_brief>…</data_brief> <entity_index>…</entity_index>"}],
  tools=[emit_assist], tool_choice={"type":"tool","name":"emit_assist"},
  timeout=settings.assist_timeout_s (180))`. Made only by the dry run with `options.assist`
  (§ 3 stage 2, route 5): inside `POST /v1/formulate`, or in the background of
  `POST /v1/formulations`; twice with the repair round; a job never calls it. Sampling, thinking,
  fallbacks, retries, the refusal guard and the error mapping are § 4.3's.
- System prompt (`ASSIST_PROMPT_VERSION = "ASSIST_V1"`): two static cache-marked blocks.
  `ASSIST_SYSTEM_V1` is § 4.3's procedure for a fixed base — the template and the data are the
  customer's; it never chooses a template, binds a column or changes a figure; it traces every
  sentence and adds the data → text direction — with the English and Malay phrase → pattern guide
  and the "never" list (never a data value in a finding, never a number found in neither the text
  nor the brief, never a penalty weight), and one worked example (the knapsack template's own data;
  a truck said to carry 120 kg against a capacity of 100; an exclusion and an at-most-3) whose input
  is rendered by the same code as every request. The `<catalogue>` is rendered from
  `app/llm/assist_brief.py::KIND_INFO`: per template what its objective adds up, its fields
  (`base.<field>`), what it already enforces, a figure the objective uses (portfolio's
  `risk_aversion`: a sentence that sets it is of kind objective, in_model, never a hard rule — the
  live QA of 2026-09-24 saw "Risk aversion is 0.5." filed as a hard rule), the attributes a linear
  rule may sum and the patterns that can be added.
- User message: `<problem_text>`; `<template>` — the kind, its direction and the data facts the
  answer must account for, each with the pointer a finding about it uses (knapsack `capacity`;
  portfolio `budget_k` and `risk_aversion`; scheduling `n_slots`, and `allowed_slots` /
  `conflicts` when they restrict anything; tsp the closed route, which comes back to the city it
  starts from, at `cities` with entity null; `generic` each constraint shown, at `constraints`
  with its label); `<data_brief>` — the canonical data rendered deterministically, whole
  numbers as whole numbers: its figures, up to 200 rows with their attributes, a TSP matrix in full
  up to 20 cities (else its range), up to 400 edges or conflict pairs, up to 100 custom
  constraints, every cut stated; `<entity_index>` — the row names, mentioned names first, checked
  against the full list. Content is JSON-encoded with `<` escaped; a `problem_text` containing an
  input tag (`<problem_text>`, `<template>`, `<data_brief>`, `<entity_index>`, `<catalogue>`, …)
  is refused before any call.
- The answer (`app/llm/assist.py`): requirements; side constraints (route 3's patterns without
  `group` or `pair_bonus`); `data_findings` `{id: D<n>, issue: not_in_text | contradicts_text,
  data: {field, entity}, requirement_id, note}` — a pointer, never a value; non-blocking questions; the
  restatement. `status` is `mismatch` when something must be acknowledged before solving: a
  conflicting, missing or unanswered requirement, a requirement other than background not added,
  a finding the text contradicts, a finding that reports a data fact of `<template>`, and every
  finding or question about one of those. Anything else the model notes — the rows and their own
  numbers, which the template reads whatever the text says, or a question about a rule the model
  carries — is shown in the review with `mismatch: false` and needs no acknowledgement (without
  this, text that agreed with its data asked "Solve anyway?" in 1 of 2 live runs). The review's
  `mismatch_count` counts topics (a requirement with its findings and questions is one).
- Server-side checks (`app/llm/assist_checks.py::check_assist`), run after the call and again, with
  no model call, on every `confirmed_assist`: § 4.3's quote, entity, figure, coverage, pattern,
  reference, status and prose rules (a prose number may come from the text or the data brief), plus
  `REF_INVALID`, `HARD_IN_MODEL_NOT_ENFORCED` (a hard rule marked in_model cites a field the
  template enforces — never the objective, never scheduling `conflicts`, which are only
  penalised — and that field can carry that rule: a whole-model figure (`capacity`, `budget_k`,
  `n_slots`, a custom constraint) not for a sentence about particular rows that states no figure,
  and a custom constraint never for a sentence that names rows outside it, nor for one about only
  some of its rows unless it is a sum limit with no negative term and the sentence states its
  figure (the limit then bounds that part of its sum); the template's structure (every city,
  task or node) not for a sentence about some of its rows; a task's allowed slots only when the
  data keeps the tasks the sentence names to the slots it states, or out of all of them),
  `BASE_FIGURE_MISMATCH` (an in_model limit whose sentence states another figure than the
  data's: a whole-model figure, or a custom constraint's rhs or k — a figure that is one of the
  constraint's own coefficients is what a row costs, not another limit), `CONFLICT_WITHOUT_FINDING`,
  `FALSE_CONFLICT` (a "conflict" whose figures all equal the data's — a whole-model figure, or the
  row's own weight, value or expected return, whether the finding points at that figure or at the
  row),
  `DATA_FIELD_INVALID`, `DATA_ENTITY_UNKNOWN`, `FINDING_REQUIREMENT_INVALID`,
  `DATA_FACT_UNACCOUNTED` (every data fact of `<template>` cited in the model or named in a
  finding that reports it — one about the field as a whole or about the fact's own row, so a
  finding about one city is not the closed route; a whole-model figure counts as cited only from a sentence that states that same figure,
  the closed route only from one that says the route comes back, and an enforced fact only from a
  hard requirement it carries), `ENTITY_NOT_BINARY`, `INFEASIBLE_WITH_DATA`,
  `TOO_MANY_CONSTRAINTS`. The resolver runs inside the checks, so its issues get the repair round.
  Row names are matched in a sentence as whole words in any case (one-letter names are skipped),
  and a number inside a row name ("Crate 77") is not a stated figure. What the checks cannot read —
  a rule filed as background, a rule about no row in particular cited to a whole-model figure, a
  slot rule whose opposite reading the data happens to hold — is left to the review, which states
  in the server's words what carries every in_model sentence.
- Token usage metered like the dry run's (`job_id` NULL), failed checks included.

### 4.4 Result object (`GET /v1/jobs/{id}/result`, status `succeeded`)

```jsonc
{
  "job_id": "…", "status": "succeeded",
  "solution": {
    "domain": {"tour": ["KL","Ipoh","Penang","JB"], "total_distance": 1245.0},   // template-shaped
                                               // v1.1: bounded integers add "amounts": {"x1": 14.0, ...}
    "assignments": {"x_0_1": 1, ...},          // IR-level VALUES (amounts for bounded integers)
    "source": "solver|repaired_solver|classical_baseline|exact_reference",
    "produced_by": "annealer|nearest-neighbour + 2-opt|Held-Karp|exact MILP (HiGHS)|…",  // readable name of the method that produced it
    "feasible": true, "violations": [], "repair_applied": false, "repair_log": [],
    "checks": [                                // v1.1: EVERY original constraint, in your own units
      {"label": "total", "type": "linear_eq", "relation": "==",
       "lhs": 56.0, "rhs": 56.0, "slack": 0.0, "satisfied": true}
    ]
  },
  "objective_value": 1245.0,                    // TRUE IR objective in the ORIGINAL sense, never penalized energy
  "kpis": {"total_distance": 1245.0, "baseline_comparison": {"baseline_total_distance": 1391.0, "improvement_pct": 10.5}},
  "quality": {"certificate": "optimal|optimal_milp|bounded|heuristic",
               "baseline_method": "exhaustive|nearest_neighbour_2opt|…",
               "baseline_objective": 1391.0, "gap_vs_baseline": 146.0, "optimal_objective": 1245.0,
               "reference": {"method": "exhaustive|knapsack_dp|held_karp|tsp_mtz_milp|milp",
                             "status": "proven_optimal|time_limit|infeasible|skipped|error",
                             "objective": 1245.0, "bound": 1245.0, "time_s": 0.0012, "reason": null},
               "gap_vs_exact": 0.0, "gap_vs_exact_pct": 0.0,              // positive = worse than the reference
               "optimality_gap_bound": 0.0, "optimality_gap_bound_pct": 0.0, // positive = at most this far from optimal
               "solver_objective": 1301.0,                                 // the QUBO path's own answer, before any swap-in
               "solver_gap_vs_exact": 56.0, "solver_gap_vs_exact_pct": 4.5,
               "solver_gap_vs_baseline": -90.0, "solver_gap_vs_baseline_pct": -6.47},  // positive = worse than the baseline
  "explanation": {"text": "…", "generated_by": "claude|template",
                   "caveat": "Computed on a classical computer, not on quantum hardware. In this job, …"},  // built per job, § 3 stage 6
  "formulation": {"ir": { …full IR… }, "assumptions": [...], "source": "llm|template|offline",
                   "prompt_version": "FORMULATOR_V4|null",
                   "trace": { … }, "review": { … }},   // traced route only: the confirmed trace + its review
  "solver": {"backend": "annealer", "solver_class": "classical",          // classical | quantum_inspired | quantum_simulated
              "device": "cpu", "gpu_name": null, "gpu_queue_wait_ms": null, // GPU backends: "cuda", the card, the lease wait
              "exclusive_gpu": false,                                        // true when the solve ran alone under the GPU lease
              "n_binary_vars": 16, "params": {"seed": 42, "num_reads": 500},
              "best_energy": -812.3, "wall_ms": 640, "mode": "simulated"},   // mode is "simulated" everywhere, GPU included
  "usage": {"llm_input_tokens": 1421, "llm_output_tokens": 380, "solver_wall_ms": 640},
  "warnings": []
}
```

**Sense of report (audit finding H-4):** every customer-facing number — `objective_value`, `kpis`,
`quality.baseline_objective`, `quality.gap_vs_baseline`, `quality.optimal_objective`, and (v1.3)
`quality.reference.objective` / `.bound`, `quality.solver_objective` and every exact-reference gap —
is reported in the **original problem sense**. The IR is normalized to minimize internally (`original_sense` kept);
for `original_sense: "maximize"` all reported values are re-negated at the reporting boundary, and
`gap_vs_baseline` keeps the invariant "positive = beat the baseline" in both senses, and every
exact-reference gap the invariant "positive = worse", in both senses. A maximize golden test
(portfolio) pins this contract; `tests/test_reference_postprocess.py` pins it for the reference.

### 4.5 Template data schemas (validated by each template's `data_model`; also the `data` field contract)

The `Limits` column is **structural only**: the minimum a model needs to mean anything, plus the
shape and consistency rules a dataset must satisfy. No template carries an upper size cap. How
large a problem may be is `QOPT_MAX_VARS` and nothing else, checked against `size_estimate` at
intake (§ 5) and against the true compiled variable count in `compile_ir` (§ 6.1-9). The `Compiled
size` column says what a dataset costs in binary variables, which is what that limit counts.

| Template | `data` schema (all fields required unless noted) | Compiled size | Structural limits |
|---|---|---|---|
| `tsp` | `{cities: [str], distance_matrix: [[number≥0]]}` square, matching length | n² | n ≥ 3 |
| `knapsack` | `{items: [{name, weight>0, value≥0}], capacity>0}` | n + capacity slack bits | items ≥ 1 |
| `maxcut` | `{nodes: [str], edges: [{u, v, weight (opt, default 1.0)}]}` u,v ∈ nodes | n | nodes ≥ 2, names unique |
| `portfolio` | `{assets: [{name, expected_return}], covariance: [[number]] square, budget_k: int, risk_aversion≥0 (opt, default 0.5)}` | n | assets ≥ 2, 1 ≤ k < n |
| `scheduling` | `{tasks: [{name, allowed_slots: [int]}], n_slots: int>0, conflicts: [[task_name, task_name]] (opt)}` | one per **allowed** (task, slot) pair | tasks ≥ 1, slots ∈ [0, n_slots) |

> Until v1.0.1 these models also carried hand-picked ceilings (12 cities, 64 items, 64 nodes, 32
> assets, 400 task·slot pairs). Each was a second copy of a number `QOPT_MAX_VARS` already owned,
> smaller than the box could solve, and it drifted: a deployment configured for 10 000 variables
> refused a 250-node max-cut at intake. They are gone. `GET /v1/templates` now derives each
> template's ceiling from the deployment's own `QOPT_MAX_VARS`, so the advertised limit is the
> enforced one by construction. The generic/LLM path keeps its own shape caps (§ 4.1) because
> nothing else bounds a model somebody hands us.

### 4.6 ProblemTemplate ABC (`app/templates/base.py`)

```python
class ProblemTemplate(ABC):
    id: str; title: str; description: str; industries: list[str]
    data_model: type[BaseModel]              # pydantic schema for `data`
    example_text: str                        # NL prompt for docs + the catalog's example_request
    example_formulation: dict                # kind=<id> instance; its data is the catalog's example_request data (no longer in the prompt)
    def build_ir(self, data) -> IR: ...      # deterministic; fast path + offline path + LLM template-kind lowering
    def decode(self, assignments: dict[str,int], data) -> dict: ...        # domain solution
    def kpis(self, domain_solution, data) -> dict: ...
    def baseline(self, data, budget_s: float, seed) -> tuple[dict_assignments, str_method]: ...
    def repair_hint(self, ir, assignments, violation) -> dict | None: ...  # optional domain-aware repair step
    def render_explanation(self, domain_solution, kpis, quality) -> str: ...
    def size_estimate(self, data) -> int     # binary vars, checked against QOPT_MAX_VARS pre-compile
```

Registered in `templates/registry.py` as an explicit dict (no scanning).

---

## 5. REST API contract

Base `/v1`, JSON only. Auth: `X-API-Key: qopt_sk_…` on every `/v1` route except health/meta; admin routes
use `X-Admin-Key`. Every response carries `X-Request-Id` (inbound honored, else uuid4). Errors are RFC7807
`application/problem+json` with extensions:

```jsonc
{"type": "https://qopt.dev/errors/<code>", "title": "…", "status": 422,
 "detail": "customer-readable message", "error_code": "FORMULATION_INVALID",
 "stage": "formulating", "request_id": "…", "errors": [ …validator list, when applicable… ]}
```

Stable codes → HTTP: `UNAUTHORIZED` 401 · `FORBIDDEN_TIER` 403 (disabled tenant, or a capability not
installed here — the name is historical, never a plan) · `JOB_NOT_FOUND` 404
(also foreign tenant's job) · `RESULT_NOT_READY` 409 · `JOB_NOT_CANCELLABLE` 409 · `VALIDATION_ERROR` 422
· `FORMULATION_INVALID` 422 · `NO_LLM_AVAILABLE` 422 (`POST /v1/formulate` on an uploaded table under `auto`, or with `options.assist`, with no key or `options.llm: "offline"`) · `DATASET_INVALID` 422 ·
`OBJECTIVE_MISMATCH` 422 · `CONFIRMATION_REQUIRED` 422 (an uploaded table under `auto` submitted without
`confirmed_trace`) · `FORMULATION_NEEDS_ANSWER` 422 (a `confirmed_trace` with a blocking question open) ·
`MISMATCH_NOT_ACKNOWLEDGED` 422 (a `confirmed_assist` with mismatches, sent without `acknowledge_mismatches`) ·
`FORMULATION_NOT_FOUND` 404 (a background dry run that is unknown, another tenant's, expired or lost to a restart) ·
`PROBLEM_TOO_LARGE_FOR_TIER` 422 ·
`RATE_LIMITED` 429 (+`Retry-After`) · `QUOTA_EXCEEDED` 429 · `FORMULATION_LLM_ERROR` 503 (dry-run) /
job-failure code · `COMPILE_ERROR`, `SOLVER_ERROR`, `SOLVER_TIMEOUT`, `INTERNAL` 500 (no stack traces ever).

### Jobs

**`POST /v1/jobs` → 202**
```jsonc
// request
{"problem_text": "Minimise the total distance of a round trip visiting every branch once.",
 // REQUIRED. States what to optimize and in which direction; the direction is
 // read deterministically (app/ir/sense.py) and must match the model's own.
 "problem_type": "auto|tsp|knapsack|portfolio|maxcut|scheduling|generic",   // default "auto"
 "data": { …template data schema… },   // REQUIRED, complete; named problem_type → no formulation call
 "options": {"solver": "auto|exact|annealer|tabu|pt|sb|sqa|qaoa|hardware",  // default auto; all open to every key
              "seed": 42, "time_limit_s": 60,                 // default 60, clamped to QOPT_MAX_TIME_LIMIT_S
              "num_reads": null, "shots": null, "qaoa_reps": 2,   // annealer restarts / tabu reads / sb or sqa replicas / pt replicas per temperature; qaoa shots (<= 1e6); 1..20
              "sb_variant": null, "sb_num_steps": null, "sb_dt": null,   // discrete|ballistic; 100..1000000; (0, 2]
              "sqa_trotter": null, "sqa_num_sweeps": null, "sqa_beta": null, "sqa_gamma0": null,   // even 2..256; 10..100000; (0, 1000]; (0, 100]
              "pt_replicas": null, "pt_temps": null, "pt_sweeps": null, "pt_swap_interval": null,   // 1..4096; 2..256; 100..10000000; 1..100000
              "qaoa_dtype": null,                                        // complex64|complex128 (the GPU kernel)
              "explain": true, "llm": "auto|offline"}}
// response
{"job_id": "uuid", "status": "queued",
 "links": {"self": "/v1/jobs/{id}", "result": "/v1/jobs/{id}/result"}}
```
Requires **both** `problem_text` and `data`; neither is optional and neither is inferred.
`problem_text` ≤ 20 000 chars and must state a direction (`minimize`/`maximize` or a recognised
superlative, English or Bahasa Melayu) — the nouns *maximum*/*minimum* deliberately do not count,
nor does the *least* of "at least 3".
`data` ≤ `QOPT_MAX_DATA_BYTES` (8 MB), must be a non-empty JSON object, and must carry the required
top-level keys of a known dataset shape; under `problem_type: "auto"` that shape selects the
template (the five signatures are pairwise distinct). That byte cap is a guard on the request
**body**, not on problem size: the body is read into memory, parsed, then re-serialized for the
size check and again for `request_json`, costing about 12.5× the raw payload in RSS on the
reference stack. Wrong shape or failing schema → `422 DATASET_INVALID` at submit; a dataset whose
`size_estimate` exceeds `QOPT_MAX_VARS` → `422 PROBLEM_TOO_LARGE_FOR_TIER` naming that limit; a
direction contradicting the model → `422 OBJECTIVE_MISMATCH`, nothing queued. See
[DATASET_FORMAT.md](DATASET_FORMAT.md).

**An uploaded table under `auto` (§ 3 stage 2, route 3).** A job that sends `data_ref` to an uploaded
table with `problem_type: "auto"` and no `mapping`/`options` also needs `confirmed_trace`: the `trace`
`POST /v1/formulate` returned, sent back unchanged (≤ 256 KB serialized; accepted only in that
combination, else `422 VALIDATION_ERROR`). Without it → `422 CONFIRMATION_REQUIRED` (the `detail`
says `auto` cannot route an uploaded table on its own; extension members `dataset_id`,
`next: "POST /v1/formulate"`, `llm_available`). The trace is re-checked against the same
`problem_text` and table with no model call, so no key is needed: a mismatch →
`422 FORMULATION_INVALID` with `errors[]` paths prefixed `confirmed_trace.` (`TRACE_VERSION` when it
came from another prompt version); an open blocking question → `422 FORMULATION_NEEDS_ANSWER` with
`blocking_questions`. A sound trace is lowered deterministically and its built model materialised
like any other `data_ref` job. The result's `formulation` carries `trace`, `review`, `source: "llm"`
and `prompt_version: "FORMULATOR_V4"`; `warnings[]` carries one line per requirement the model
does not carry (every kind but background `context`) — `not in the model (<kind> requirement R<n>): "<quote>" - <reason>` — and
one per non-blocking open question.

**A confirmed assisted check (§ 3 stage 2, route 5).** A job with a named `problem_type` (or
`generic`) and its `data` or mapped `data_ref` may carry `confirmed_assist`: the `assist` the dry
run returned with `options.assist`, sent back unchanged (≤ 256 KB serialized; never with
`problem_type: "auto"` or `confirmed_trace`, else `422 VALIDATION_ERROR`), and
`acknowledge_mismatches` (default `false`; only with `confirmed_assist`). It is re-checked with no
model call, so no key is needed: another prompt version, template, text or data →
`422 FORMULATION_INVALID` (`ASSIST_VERSION`, `ASSIST_KIND`, `ASSIST_TEXT_CHANGED`,
`ASSIST_DATA_CHANGED`), any check issue → the same code with `errors[]` paths prefixed
`confirmed_assist.`, and a check changed after it was issued (its `server_mac` no longer matches)
→ `ASSIST_SIGNATURE`; a check with mismatches and no acknowledgement →
`422 MISMATCH_NOT_ACKNOWLEDGED` listing them as `mismatches`. The result's `formulation` carries
`assist` and `review` (with `acknowledged`), and `source: "llm"` with `prompt_version: "ASSIST_V1"`
only when rules were added; `warnings[]` carries one line per mismatch (a disagreement, a
requirement not in the model, a data fact the text does not state, a question about one of them),
plus one saying the mismatches were acknowledged.

**`GET /v1/jobs/{id}` → 200** — `{job_id, status, stages: [{name, status, ms}], created_at, started_at,
finished_at, error: null | {error_code, detail, stage}}`.

**`GET /v1/jobs/{id}/result`** — 200 with § 4.4 when `succeeded`; 200 `{job_id, status:"failed",
error:{…}}` for failed (closure, not an error response); 409 `RESULT_NOT_READY` otherwise, carrying
the job state as the `job_status` extension member (v1.2: RFC7807 § 3.1 reserves `status` for the
integer HTTP status, so an extension may never overwrite it; the same applies to the
`JOB_NOT_CANCELLABLE` and artifacts-not-ready 409s).

**`GET /v1/jobs?status=&limit=20&cursor=` → 200** — tenant-scoped, newest-first,
`{jobs:[{job_id,status,problem_type,created_at,finished_at}], next_cursor}` (opaque cursor; limit ≤ 100).

**`DELETE /v1/jobs/{id}`** — atomically cancels if still `queued` → 200 `{status:"cancelled"}`; else 409
`JOB_NOT_CANCELLABLE`. (Pipeline also aborts between stages if `cancel_requested` was set — best-effort.)

**`GET /v1/jobs/{id}/artifacts` → 200** (pro/enterprise; else 403) — `{ir, qubo: {n_binary_vars, n_terms,
density, max_abs_coef, dynamic_range, norm_scale}, penalty_report, variable_map, samples_top: [...]}` —
the transparency/debug surface.

### Formulation dry run (pre-sales trust feature)

**`POST /v1/formulate` → 200 (synchronous)** — body `{problem_text, problem_type?, data? | data_ref?, options:{llm, assist}}`.
Runs formulate + validate + **compile preview** (deterministic, no solve):
`{formulation: {kind, data?|model?}, ir: {…}, assumptions, warnings,
 compile_preview: {n_binary_vars, penalty_report}, usage: {llm_input_tokens, llm_output_tokens}}`.
Metered as LLM-only. Errors use the same codes (`FORMULATION_INVALID` carries the validator list).

With `problem_type: "auto"` and a `data_ref` to an uploaded table (no `mapping`/`options`) this is the
traced route's first step (§ 3 stage 2, route 3), the only place the formulation model is called. The
response adds `status` (`"ready"` | `"needs_answer"`), `trace` (the `ConfirmedTrace` to send back as
`confirmed_trace`) and `review` (built by code, not the model: the column and figure bindings, each
quoted name's row with a `translated` flag, each side constraint's meaning, IR label and row count,
the requirements not in the model with their reasons, the questions, notes, mapping assumptions and
the dataset's id and sha256). While `needs_answer` there is no `formulation`, `ir` or
`compile_preview`. Refusals before any model call: no key or `options.llm: "offline"` →
`NO_LLM_AVAILABLE`; `data_ref.mapping`/`options`, or a `problem_text` that contains an input tag →
`VALIDATION_ERROR`. Tokens are metered with no job id; a formulation that fails the checks twice is
`FORMULATION_INVALID` and still billed.

With `options.assist: true` and a named `problem_type` (or `generic`) this is the assisted route's
first step (§ 3 stage 2, route 5): the response adds `status` (`"ready"` | `"mismatch"`), `assist`
(the `ConfirmedAssist` to send back as `confirmed_assist`) and `review` (built by code: the rules
added with their meaning, rows and IR label, each quoted name's row with a `translated` flag,
`optimises` (the direction and what the objective adds up, in the server's words), what the model
already does with `carried_by` (each cited field in the server's words, with the data's value),
`text_vs_data` and `data_vs_text` with the data's values as the server reads them (and, for a data
fact, the fact in the server's words), what is not added and why, background, the questions, the
restatement, `mismatch_count`; each finding and question says with `mismatch` whether it is one to
acknowledge or a note),
and the model shown carries the rules. Refusals before any model call: `problem_type: "auto"` or a
`problem_text` that contains an input tag → `VALIDATION_ERROR`; no key or `options.llm: "offline"`
→ `NO_LLM_AVAILABLE`. Without `options.assist` nothing changes.

**`POST /v1/formulations` → 202** — the same body, the same dry run, run in the background for a
client behind a proxy that cuts long requests (a dry run that calls the model can outlast one):
`{formulation_id, status, links: {self}, deduplicated}` and a `Location` header; `status` is
`"running"`, or `"done"` for a deduplicated POST of a check that has finished. The same body from
the same tenant while a check is running, or within 120 s of it finishing successfully, returns
that check (`deduplicated: true`), so a resent POST is safe; a failed check is not reused, so
sending the body again runs it again. Refusals that need no work come back at once
(`VALIDATION_ERROR`, `NO_LLM_AVAILABLE`), for `options.assist` and for a table under `auto` alike;
at most 2 checks run per tenant (`429 RATE_LIMITED`).
**`GET /v1/formulations/{id}` → 200** — `{formulation_id, status: running|done|failed, created_at,
finished_at?, result?, error?}`: `result` is exactly the body `POST /v1/formulate` returns, `error`
the problem+json it would have returned (with the POST's request id). Checks are held in memory,
tenant-scoped, for `QOPT_FORMULATION_TTL_S` after they finish and lost when the server restarts;
at most 100 are held across all tenants, and past that the oldest finished check goes first, before
its TTL: unknown, another tenant's, expired, evicted or lost → `404 FORMULATION_NOT_FOUND`.

### Catalog & account

- **`GET /v1/templates` → 200** — `[{id, title, description, industries, data_schema (JSON Schema),
  example_text, example_request, limits}]`; **`GET /v1/templates/{id}`** single.
- **`GET /v1/solvers` → 200** — `[{name, description, max_vars, is_quantum_circuit, solver_class,
  device, available_to_you: bool}]` (true on every registered backend) with `solver_class` in {classical, quantum_inspired,
  quantum_simulated, quantum_hardware} and `device` in {cpu, cuda, null} (the upsell surface; `hardware`
  listed as "contact sales" when unregistered).
- **`GET /v1/usage?from=YYYY-MM-DD&to=…&format=json|csv` → 200** — calling tenant:
  `{tenant_id, period, metrics: {jobs_submitted, jobs_succeeded, jobs_failed, llm_input_tokens,
  llm_output_tokens, solver_wall_ms, variables_total}, daily: [{date, …}]}` (metric names match
  § 8.4 exactly — one vocabulary end to end).

### Health & ops (no auth)

- **`GET /healthz`** — `{status:"ok", mode:"llm|offline", version}` (liveness).
- **`GET /readyz`** — DB reachable + solver registry loaded + LLM availability flag; 503 otherwise.
- **`GET /metrics`** — minimal Prometheus text (stdlib): `qopt_jobs_total{status=…}`,
  `qopt_queue_depth`, `qopt_llm_tokens_total{direction=…}`, `qopt_solver_ms_total{backend=…}`,
  `qopt_http_requests_total{code=…}`.

### Admin (`X-Admin-Key`)

- **`POST /v1/admin/tenants`** `{name}` → 201 `{tenant_id, api_key (shown once), name}`.
- **`GET /v1/admin/tenants`** → list (no key material). **`PATCH /v1/admin/tenants/{id}`**
  `{disabled}` → 200.
- **`POST /v1/admin/tenants/{id}/rotate-key`** → 200 `{api_key (shown once)}`; old key revoked immediately.
- **`GET /v1/admin/usage?from&to&format=json|csv`** → all-tenant rollup — the billing export.

Versioning: breaking changes only under `/v2`; IR carries `ir_version`; OpenAPI auto-served at `/docs` +
`/openapi.json`; `docs/API.md` is the frozen human-written contract customers integrate against.

---

## 6. QUBO compilation, penalties, and solution validation

### 6.1 Lowering rules (`compiler/`)

> **Normative reference: `docs/QUBO_CORRECTNESS.md`.** That document is the authoritative compiler
> design (exact `Fraction` arithmetic, integer scaling, verification pass, per-constraint
> certificates). This section is its summary; on any conflict, QUBO_CORRECTNESS.md wins.

1. **Variables**: IR binaries map 1:1 to qubits via `VariableMap` (invertible: records every decision;
   property-tested round-trip). **Bounded integers (v1.1)** expand first into `bits` qubits each
   (`__int_<name>_<bit>`) and every term referencing one is substituted through its affine form
   `lower + resolution·Σ 2^j b_j` — a quadratic function of an affine function of binaries is still a
   QUBO, so rules 2–9 are unchanged. Bounds hold structurally: every bitstring decodes inside
   `[lower, upper]`, so **no penalty term is ever emitted for a bound** (stated per variable in
   `penalty_report`). `verification.integer_variables` reports the resolution
   `(upper − lower)/(2^bits − 1)` and warns when it is coarse enough that the discrete optimum may
   miss the continuous one.
2. **Canonicalization + integer scaling** (QUBO_CORRECTNESS Phase 3): `linear_ge` → negated
   `linear_le`; `one_hot`/`exactly_k` → unit-coefficient equalities. Every remaining constraint is
   scaled to **integer** coefficients by the smallest integer `d` — decimal snapping via
   `Fraction.limit_denominator(snap_max_denom)`, accepted when the snap round-trips to the
   identical float or, failing that, when the same test succeeds on the float re-read at binary64's
   faithful precision (15 significant digits) and lands on a terminating decimal on the grid (float
   representation noise such as `4.2700000000000005` is read as 4.27); else exact dyadic scaling.
   If `d`, any scaled integer > `int_scale_cap`, or the
   implied slack width > `slack_max_bits`, the constraint compiles **unscaled** with
   `separation_certified: false` plus a warning naming the `penalty_hint` escape hatch. Unsatisfiable
   equalities / impossible `linear_le` bounds → `COMPILE_ERROR (INFEASIBLE_CONSTRAINT)`; vacuous
   `linear_le` emits no penalty (still audited in postprocess). **Equality reachability precheck
   (v1.1)**: an equality over integer coefficients can be unattainable *inside* its lhs range
   (`5b₁+4b₂+2b₃ = 3`), which leaves a penalty that never vanishes and an answer that silently
   violates a hard constraint. Subset-sum feasibility is decided by an `O(n · span)` bitset DP before
   any model is assembled; unattainable → `COMPILE_ERROR (UNREACHABLE_EQUALITY)` naming the nearest
   attainable values on either side. Because the fixed-point substitution runs first, this covers the
   case where a constraint becomes unattainable only after expansion.
3. **Inequalities** `Σ Aᵢxᵢ ≤ B` (scaled integers) → integer slack `s ∈ [0, U]`, `U = B − min_lhs`,
   log/binary encoded with weights `1, 2, 4, …, 2^(m−1), U − (2^m − 1)` so **every bitstring decodes
   to an in-range value — zero invalid codewords** (verified per instance).
4. **Penalty terms are applied to the scaled form**: `M_c(Σ A x + Σ w s − B)²` (one_hot/exactly_k as
   their unit-coefficient equalities). The scaled deviation of any violation is an integer, so squared
   deviation ≥ 1 holds **by construction**, not by assumption — this replaces the v1.0 "fractional
   constraints flagged, bound weaker" rule, which the external audit broke with a 2-variable
   counterexample.
5. **Penalty weight**: `UB = Σ max(0, c)`, `LB = Σ min(0, c)` over all objective linear + quadratic
   coefficients (constant excluded) → `M_c = alpha · (UB − LB + 1)`, `alpha = settings.penalty_alpha`
   (**≥ 1 enforced**; the separation proof needs it). Any violation then costs > the entire attainable
   objective range; `separation_certified: true` recorded per constraint in `penalty_report`.
   `penalty_hint` overrides as `M_c = hint · d²` (`method: "hint"`); a hint below the certified
   minimum flips `separation_certified` to false with a warning (never an error). On models small
   enough to enumerate, `verification.tight_penalty` records the *tight* threshold
   `P* = max over infeasible v of (f* − f(v))/g(v)²` beside the bound actually used, with the ratio;
   it is **reported, never applied** — `P*` needs enumeration and so is unavailable at the sizes that
   matter, an oversized penalty inflates the matrix dynamic range, an undersized one is a correctness
   bug, and the choice stays explicit.
6. **Diagnostics + normalization**: `dynamic_range = max|coef| / min_nonzero|coef|`; warn above 1e6.
   `norm_scale` is the **power of two** at or above `max|coef|` — division and later un-scaling are
   exact in binary floating point (max normalized |coef| ∈ (0.5, 1]). Constant terms tracked in
   `offset` (exact).
7. **Verification pass** (QUBO_CORRECTNESS Phase 7, always on, before any solver): structure + slack
   invariants + bounded-integer invariants + energy identity on seeded probes + exhaustive certification when
   `N ≤ verify_exhaustive_max` + separation certificates + feasible-witness check. Any failure →
   `COMPILE_ERROR (COMPILE_VERIFY_FAILED)` — never emit unverified math.
8. Output `dimod.BinaryQuadraticModel` (BINARY). No custom QUBO container, no reliance on
   `QuadraticProgramToQubo` for penalty math (qiskit-optimization is used only inside the QAOA adapter).
9. Size guard: `n_binary_vars > settings.max_vars` → `PROBLEM_TOO_LARGE_FOR_TIER` with the exact
   cap, `cap_kind: "deployment"` and the setting name. Deployment-wide, never per tenant.

### 6.2 Solution validation (postprocess — the honesty layer)

- Feasibility is judged **only** against the original IR constraints (evaluate lhs vs rhs exactly;
  violations report label, lhs, rhs, slack). Reported `objective_value` is the true IR objective.
  v1.1: lhs is evaluated on the DECODED VALUES — 0/1 per binary, the decoded amount per bounded
  integer — so the audit re-checks the constraint the customer stated (`x₁+x₂+x₃ = 56`), not the
  bit-level model it compiled into. `solution.checks` lists every constraint with the lhs the answer
  achieves; `solution.domain.amounts` carries the decided quantities.
- Repair families: `one_hot` → keep the set bit with the best objective marginal (or set the best if
  none); `exactly_k` → flip cheapest bits toward k; `linear_le` → greedily unset worst
  contribution/weight-ratio vars until satisfied; permutation (TSP decode) → greedy completion of the
  partial assignment; templates may refine via `repair_hint`. Every action logged. **Every repaired
  assignment is re-audited against ALL original constraints before being labeled feasible** (§ 3
  stage 5-3). **No penalty-escalation re-solve loop** (judge consensus: burns budget; the certified
  bound in 6.1-5 makes infeasible ground states rare on the supported surface).
- **Certificate rule**: `certificate = "optimal"` only when the model-level
  `verification.separation_certified` holds (every constraint certified AND `float_resolution_ok is
  True` AND `feasible_exists is not False` — § 3 stage 5) AND the exact ground state passed the
  feasibility audit, or when an independent exact method in IR space (the enumeration, or the exact
  reference's knapsack DP or Held-Karp) proves optimality in exact arithmetic; `"optimal_milp"` for a
  HiGHS proof on the same IR (floating point), `"bounded"` for a time-limited reference with a bound,
  `"heuristic"` otherwise; backend `certificate_hint` is never passed through (§ 3 stage 5).
- Never silently infeasible, never empty-handed: feasible-first selection → repair (re-audited) →
  flagged least-violating (ranked by violation magnitude, not energy) → and the classical baseline,
  then the exact reference, swap in whenever feasibly better, each gated by the same audit (§ 3
  stage 5).

---

## 7. Solver selection & pluggable interface

### 7.1 `SolverBackend` ABC (`solvers/base.py`)

```python
class SolverBackend(ABC):
    name: str                       # "exact" | "annealer" | "tabu" | "pt" | "sb" | "sqa" | "qaoa" | future "hardware_*"
    is_quantum_circuit: bool
    solver_class: str               # "classical" | "quantum_inspired" | "quantum_simulated"
    device: str                     # "cpu" | "cuda" — what this backend will actually use on THIS
                                    # machine, resolved at import from torch.cuda.is_available()
    def capabilities(self) -> {"max_vars": int, "deterministic_with_seed": bool}
    def solve(self, bqm: dimod.BQM, params: SolveParams) -> SolveResult
```
Registry: explicit dict in `solvers/select.py`. A future D-Wave Leap / IBM Runtime adapter = one new file
implementing 3 members + one registry entry, available to everyone the moment it lands.

**Taxonomy (the product claim it enables):** one compiled QUBO is portable across three solver classes
— classical (`exact`, `annealer`, `tabu` on the CPU; `pt` on the GPU), quantum-inspired (`sb`, `sqa`)
and quantum-simulated (`qaoa`) — and is benchmarked against the classical baseline row (`tabu`, with
the annealer beside it) under equal time budgets (`scripts/bench_solvers.py`, tables under
`docs/benchmarks/`). The two axes are independent: `solver_class` names the algorithm's lineage and
`device` names the chip. `pt` (parallel tempering) fills the GPU-classical cell, so the tables also
compare each GPU quantum-inspired row with a classical algorithm on the **same** GPU under the same
budget — the comparison that isolates the algorithm from the hardware. It does **not** enable the claim
"quantum beats classical": QOPT never makes it, in code, docs or API strings (QUANTUM_HONESTY.md).

**The GPU lease (`solvers/_gpu.py`):** every GPU backend acquires a process-wide lock before touching
torch/CUDA and releases it in `finally`, so exactly one GPU method runs at a time (any two of `pt`,
`sb`, `sqa` and `qaoa` — pt+sb, sb+sqa, pt+qaoa, sb+sb, … — never overlap); CPU backends and the
postprocess baseline are not gated by it. The lease is
taken inside the solve, on a worker-pool thread, so a job waiting for the GPU holds its pool slot while
it waits (with `worker_concurrency = 2`, two in-flight GPU jobs leave no slot for CPU jobs until one
finishes — OPERATIONS says how to size the pool); the wait polls the job's cancel check every 0.25 s
and a cancelled job ends as `cancelled` immediately. The solver's `time_limit_s` clock starts
when the lease is **acquired**; the wait is recorded separately (`gpu_queue_wait_ms` in `params_used`,
the `gpu_lease_acquired` log event) and a wait above `gpu_lease_max_wait_s` (300 s, validated finite)
is `SOLVER_TIMEOUT` ("GPU queue was full"). On release, on success and on failure alike: the failed
solve's finished traceback frames are cleared so its tensors are not pinned, tensors dropped,
`torch.cuda.synchronize()`, `empty_cache()`; the lock itself is released unconditionally. The lock is
unordered (no FIFO guarantee). The torch CPU fallbacks of `pt`, `sb` and `sqa` still run under the
lease; `qaoa`'s Aer fallback does not.
Seeds (`torch.manual_seed`, `torch.cuda.manual_seed_all`) are set inside the lease; torch version,
device name and dtype are recorded in `params_used`. Same-seed reproducibility holds on the same GPU
model, not across GPU models. Without a CUDA device `pt`, `sb` and `sqa` fall back to torch on the CPU
and `qaoa` to Aer on the CPU, each recording `device: "cpu"` plus a warning — never a silent fallback, never a fake
`"cuda"`. The postprocess baseline (`postprocess/baseline.py`) never imports torch: it is the honesty
reference and must never contend with, or be measured on, the GPU.

### 7.2 Backends

- **exact** (`dimod.ExactSolver`): `n ≤ settings.exact_max_vars (18)`; returns the true optimum,
  `certificate_hint="optimal"`. Open to every key (zero marginal cost, kills the "trivially enumerable
  problem sent to a heuristic" embarrassment).
- **annealer** (`dwave.samplers.SimulatedAnnealingSampler`): `num_reads = options.num_reads or
  (clamp(100 + 10·n, 200, 2000)` for unconstrained models; `clamp(2000 + 100·n, 2000, 10000)` for
  models with penalized constraints — big-M landscapes freeze single-flip moves, so constrained
  problems need far more restarts (audit finding S-4: 300 reads missed a 20-var constrained optimum
  that 2000 reads found in 0.72 s)`)`, always capped by the remaining time budget; seeded; top-20
  distinct samples forwarded. The CPU workhorse at any size; a **classical** Metropolis heuristic
  (`solver_class: classical`, `device: cpu`) — the phrase "quantum-inspired" is not used for it.
- **tabu** (`dwave.samplers.TabuSampler`, already pinned, no new dependency): a second, independent
  classical heuristic and the **designated baseline row** the GPU solvers are measured against (how
  it compares with the annealer and sb is measured, never assumed). CPU. Bounded by `num_restarts` (seeded
  runs are then byte-identical; the dwave default `timeout` bound is wall-clock and not reproducible,
  INTEROP_NOTES § 6.4) with `timeout` as the deadline backstop; two one-read pilots fit
  `cost = base + restarts·per_restart` and size `num_reads` (`clamp(8 + n/25, 8, 64)`, constrained
  `clamp(16 + n/10, 16, 128)`) and `num_restarts` (20 / 40) to 0.8 × the remaining budget. Each pilot
  is itself bounded by what is left of the budget. The per-read backstop is capped by the fair share
  as well as by 1.5 × the per-read estimate, so `num_reads × backstop` cannot exceed the remaining
  budget (dwave's tabu ignores `interrupt_function`, so a read cannot be stopped part way). A fired
  backstop — fewer restarts than planned, hence not reproducible — is `SOLVER_TIMEOUT` naming the
  achieved restart count; a complete run that merely finished late is returned with
  `budget_overrun_ms` and a warning, like the annealer.
- **pt** — parallel tempering (replica exchange Monte Carlo: Swendsen & Wang 1986; Hukushima & Nemoto
  1996; Earl & Deem 2005 for the geometric ladder) with parallel-trial single-flip moves, PyTorch on
  CUDA, **`solver_class: classical`, `device: cuda`** (torch CPU with a warning when no device exists):
  the GPU-classical row of the taxonomy. Open to every key; **explicit-request-only** — `auto` never
  selects it. The same Ising form as `sb` (`ising_from_bqm`, `augmented_coupling`, `ising_energy`,
  `gauge_fix`, `spins_to_bits` imported from `sb.py` unchanged; the ancilla is fixed at +1 and never
  proposed, nor is any spin whose row of W is all zero). State: spins of shape (R·M, n+1) for R
  replicas × M temperatures plus a cached local field `f = S W` and the chain energy, both kept
  incrementally. One sweep evaluates every candidate flip at once (`dE_i = 2 s_i f_i`), applies the
  Metropolis test at the chain's own β, picks **one** accepted flip per chain uniformly (rejection-free
  at low T) and rank-1-updates `f` — O(R·M·n) per sweep, never an n×n matrix per step. Every
  `pt_swap_interval` sweeps adjacent temperatures swap with probability `min(1, exp(Δβ·ΔE))`, even and
  odd pairs on alternate rounds; the measured acceptance rate of every pair is recorded
  (`swap_acceptance_rate`) so a ladder that never swaps is visible. The ladder is geometric in β
  between `β_min` and `β_max` derived from W's own field scales `r_k = sqrt(Σ_j W_kj²)` over the spins
  that can move: the hot end accepts a typical uphill move with probability 0.5
  (`exp(−2 β_min r_rms) = 0.5`), the cold end lets the most weakly coupled spin accept its typical
  uphill move once in a thousand (`exp(−2 β_max r_min) = 1e-3`); no other constant. After the last
  sweep every chain descends from its best-seen state at zero temperature until no single flip
  improves it (`polish_sweeps`, `polish_converged` recorded), so every reported state is a single-flip
  local minimum. Isoenergetic cluster moves are deliberately out of scope (useless on the dense
  penalized QUBOs the compiler emits). Knobs: `pt_replicas` (default `pt_replicas` 16, doubled when
  constrained; `options.num_reads` is also accepted as replicas per temperature), `pt_temps` (16),
  `pt_sweeps` (20 000), `pt_swap_interval` (10); out-of-range values are refused, never clamped.
  Memory guard before the first tensor: `(n+1)² × 4 B` for W plus the floor state; a model that does
  not fit is `PROBLEM_TOO_LARGE_FOR_TIER` (`cap_kind: gpu_memory`) naming the largest n this GPU
  affords and pointing at `annealer`; otherwise replicas are cut to fit (`memory_capped`). A pilot
  (warm-up of every kernel incl. both exchange parities, then the fastest of three timed passes)
  measures the per-sweep wall time; replicas are cut first (re-measured), then sweeps, never below
  1 replica / 100 sweeps, to fit 0.8 × the remaining budget; a run that cannot fit even the floor is
  `SOLVER_TIMEOUT` before the run; a run cut short by the deadline is `SOLVER_TIMEOUT`, a complete run
  that merely finished late is returned with `budget_overrun_ms` and a warning. One `torch.Generator`
  seeded inside the lease; same seed → byte-identical samples and sizing decisions on the same GPU
  model and torch version (the clock readings in `params_used` are the only keys that may differ).
  Output as for sb: ≤ 20 distinct samples ascending by energy, occurrences counted across chains, every
  reported energy recomputed with `bqm.energy` in float64, `certificate_hint: heuristic`. A classical
  heuristic with no quantum lineage — no speed claim is ever attached to it; the benchmark tables show
  the CPU rows beside it and compare `sb`/`sqa` against it on the same GPU.
- **sb** — simulated bifurcation (Goto et al., Sci. Adv. 2019 / 2021: discrete dSB default, ballistic
  bSB via `options.sb_variant`), PyTorch on CUDA, `solver_class: quantum_inspired`, `device: cuda`
  (torch CPU with a warning when no device exists). Open to every key. The BINARY BQM is converted with
  dimod's own `to_ising()`; linear terms use the standard ancilla-spin augmentation (one extra spin
  gauge-fixed to +1; the configuration is flipped when it lands on −1); the decoded energies are
  asserted equal to `bqm.energy()` to 1e-9 on 200 random instances. Batched over R parallel replicas
  (`options.num_reads`, default `sb_replicas` 512 / 1024 constrained, memory- and time-capped);
  coefficients per Goto 2021: `a0 = 1`, `a(t)` a linear ramp 0→a0, `c0 = 0.5/(σ_J √N)`, `dt = 0.25`,
  `num_steps = 1000` — `dt`, `num_steps`, the replica count and the variant are per-job options,
  `a0 = 1` is fixed by the model and `c0` is derived from the instance; all are recorded in
  `params_used`. A pilot measures the per-step
  wall time; replicas and steps are capped to 0.8 × the remaining budget. A run cut short (fewer
  steps than planned) is `SOLVER_TIMEOUT`, because it is not reproducible from its record; a run that
  merely finished **late** is returned with `budget_overrun_ms` and a warning, never discarded — the
  answer exists and is reproducible (annealer.py's stance). The reported `wall_ms` covers the CPU
  decode as well as the dynamics (`dynamics_ms` and `decode_ms` are recorded separately). Output:
  ≤ 20 distinct samples ascending by energy, occurrences counted across
  replicas, every reported energy recomputed with `bqm.energy`, `certificate_hint: heuristic`.
  A classical heuristic with a quantum lineage — no speed claim is ever attached to it.
- **sqa** — simulated quantum annealing by path-integral Monte Carlo (Kadowaki & Nishimori 1998;
  Martoňák, Santoro & Tosatti, Phys. Rev. B 66, 094203, 2002), PyTorch on CUDA,
  `solver_class: quantum_inspired`, `device: cuda` (torch CPU with a warning when no device exists).
  Open to every key; **explicit-request-only** — `auto` never selects it. The Suzuki–Trotter
  decomposition of the transverse-field Ising model gives P coupled copies ("Trotter slices",
  `options.sqa_trotter`, even, default 16) of the classical model with Boltzmann weight
  `exp(−(β/P) Σ_k E(s^k) + K(Γ) Σ_k Σ_i s_i^k s_i^{k+1})`, `K(Γ) = −½ ln tanh(βΓ/P)`; single-spin
  Metropolis sweeps in a random spin order while Γ ramps linearly from `sqa_gamma0` (default 2) to 1 %
  of it over `sqa_num_sweeps` sweeps (default 200) at fixed `sqa_beta` (default 20); h and J are
  divided by the model's RMS local field `sqrt(mean_i (h_i² + Σ_j J_ij²))` so β and Γ are
  dimensionless (`energy_scale` is recorded). R replicas (`options.num_reads`, default `sqa_replicas`
  256 / 512 constrained, memory- and time-capped) × P slices are updated together for each spin, the
  ring of slices as an even/odd checkerboard; local fields are kept incrementally. On CUDA one sweep
  (≈ 24·n kernels) is captured into a CUDA graph and replayed (up to the 10 000-variable cap; capture
  measured at 6 s there); the plain loop is the
  reference path and draws the same seeded stream, so both give byte-identical samples for the same
  seed on the same device (`cuda_graph` is recorded). One read per replica (its lowest-energy slice).
  A pilot measures the per-sweep wall time; replicas (re-measured after the cut, since at the cap the
  sweep is memory-bandwidth-bound and scales with the batch), then sweeps, are capped to 0.8 × the
  remaining budget; a run cut short is `SOLVER_TIMEOUT`, a run that merely finished late is returned with
  `budget_overrun_ms` and a warning (sb's stance). Output as for sb: ≤ 20 distinct samples ascending
  by energy, occurrences counted across replicas, every reported energy recomputed with `bqm.energy`,
  `certificate_hint: heuristic`. A classical Monte Carlo heuristic whose "tunnelling" is the coupling
  between slices — no speed claim is ever attached to it.
- **qaoa**, `solver_class: quantum_simulated`, two execution paths with one contract:
  * **GPU (CUDA present)** — `qiskit-aer-gpu` publishes Linux-only wheels (INTEROP_NOTES § 6.2), so
    the circuit is simulated by a purpose-built torch statevector kernel (`solvers/_qaoa_kernel.py`)
    with Aer as the oracle: the 2ⁿ energy vector E(z) precomputed on the GPU (float32), cost layer =
    elementwise `exp(−iγE)`, mixer = `RX(2β)` per qubit on the `(2,)*n` view, initial state |+⟩ⁿ,
    `⟨E⟩ = Σ|ψ|²E`, scipy COBYLA over (γ, β) from the same seeded initial point the Aer path draws,
    with `maxiter` (which scipy defines as the number of function evaluations) sized to 0.8 × the
    remaining budget after one timed pilot evaluation and capped at 200 — fewer than 2p+1 affordable
    evaluations is `SOLVER_TIMEOUT`; `maxiter_effective` and `budget_capped` are recorded in
    `params_used` — then `shots` draws from |ψ|². dtype complex64 (complex128 by `options.qaoa_dtype`).
    A **memory guard** estimates `2ⁿ × (amplitude + E + one workspace copy)` — 20 B per state in
    complex64, 40 B in complex128 — plus the energy-vector build's bounded scratch, against
    `torch.cuda.mem_get_info()` before allocating, and refuses with `PROBLEM_TOO_LARGE_FOR_TIER`
    stating the GiB figure and the largest n this GPU affords. The build works in row-blocks sized so
    that scratch stays under `BUILD_WORKSPACE_BYTES` at every n, which is what makes the estimate an
    upper bound rather than a 16× under-count. `shots` is capped at 1 000 000 (the sampler allocates
    per shot outside the statevector). Caps: `qaoa_max_vars (24)` on the CPU
    path, `qaoa_max_vars_gpu (30)` on the GPU, always subject to the guard. Correctness gate: for
    n ≤ 12 the kernel's ⟨E⟩ and probability vector match the Aer CPU statevector to 1e-5 for
    identical (γ, β) (mandatory test, reference circuit built with qiskit). Runs under the GPU lease.
  * **CPU (no CUDA device)** — the pinned chain, unchanged: BQM → `QuadraticProgram` (direct
    construction) → `MinimumEigenOptimizer(QAOA(…))` using **`qiskit_aer.primitives.SamplerV2`** —
    qiskit-algorithms 0.4 emits V2 pubs, and the V1 Sampler fails on the pinned stack with a pubs
    `TypeError` (audit finding S-1) — plus an **explicit transpile step** against the Aer backend
    before execution (without it Aer raises `unknown instruction: QAOA`); `shots or 1024`, fully
    seeded (`seed_simulator`, `algorithm_globals.random_seed`), `optimizer=COBYLA(maxiter=200)`,
    `reps=options.qaoa_reps or 2`. The result records `device: "cpu"` and a warning.

  Statevector simulation costs 2ⁿ memory and is exponentially slower as the problem grows: it exists
  to validate the formulation and demonstrate readiness, not for speed (the API description says so).
  **Explicit-request-only** (§ 7.3): framed and priced as quantum-algorithm readiness validation, not
  a competitive solver — measured at n=20 it ran ~100× longer than the annealer and missed the
  optimum (audit finding S-2); the honesty layer covers quality, the routing policy covers cost.
  **The hour-one interop spike (§ 12-0) is mandatory** and ships as a CI test on the pinned versions.

### 7.3 Auto-routing policy (`choose_solver(n, requested, *, max_vars)` — one pure function)

1. Explicit `options.solver` wins whenever n is within the deployment guard and the backend's own
   cap (else 422; `hardware` with no adapter is 403). There is no allow-list: nothing here consults
   who is asking. This is the demo path for QAOA at any small n.
2. `auto`: `n ≤ 18` → **exact**; `n > 18` → **annealer** — except that when
   `settings.auto_gpu_sb` is true (default **false**) AND `torch.cuda.is_available()` AND
   `n > settings.auto_gpu_sb_min_vars` (200) → **sb**. **`auto` never
   selects qaoa, in any configuration**, and never selects `pt` or `sqa` either — they run only by
   name (audit finding S-2: at n=20 the annealer found the optimum in
   0.08 s where QAOA reps=2 returned a 22% worse answer in 10.3 s — a paying customer is never
   defaulted into the measurably weakest solver). QAOA runs only on explicit `options.solver: "qaoa"`
   (pro+, n ≤ 24 on the CPU / ≤ 30 on the GPU subject to the memory guard). `hardware` resolves only
   if a real adapter is registered ("contact sales" otherwise). `choose_solver` stays one pure
   function: the two GPU inputs (the opt-in flag, the device) are keyword arguments that default to
   settings / torch and are handed in explicitly by tests.
3. Docs framing (mandatory): QAOA = quantum-algorithm validation/readiness, opt-in by design (and
   with no plan gating it, rule 2 is the only thing keeping a naive request off an exponential
   simulator);
   annealing and tabu = classical workhorses (tabu is the benchmark baseline); pt = the classical
   heuristic on the GPU, the like-for-like row for the GPU quantum-inspired solvers (explicit request
   only); sb and sqa = classical quantum-inspired heuristics on the GPU (sqa, like pt and qaoa, only on
   an explicit request); exact = certificate provider at small scale.

---

## 8. Auth, tenancy, metering, service limits

### 8.1 SQLite schema (WAL; migration runner with versioned inline DDL)

```
tenants(id TEXT pk, name, disabled INT, created_at)   -- migration 2 dropped the legacy `tier` column
api_keys(id TEXT pk, tenant_id FK, key_hash TEXT UNIQUE, created_at, revoked_at NULL)
jobs(id TEXT pk uuid4, tenant_id FK, status, stage, problem_type, request_json, ir_json,
     artifacts_json, result_json, error_json, stage_timings_json, prompt_version, seed,
     attempts INT DEFAULT 0, cancel_requested INT DEFAULT 0,
     created_at, started_at, finished_at)          -- indexes: (tenant_id, created_at), (status)
usage_events(id INTEGER pk, tenant_id, job_id, metric TEXT, qty REAL, created_at)
schema_migrations(version INT pk, applied_at)
```

### 8.2 Auth

- Keys `qopt_sk_<token_urlsafe(32)>`, stored sha256-hashed, shown exactly once at create/rotate;
  lookup by hash; revoked keys 401. Tenant `disabled` → 403.
- Admin: `X-Admin-Key` vs `settings.admin_key` via `secrets.compare_digest` (documented pilot-grade;
  enterprise SSO/audit is roadmap in OPERATIONS.md).
- Rate limiting: in-process per-tenant token bucket (capacity = `settings.rate_per_minute`, one
  deployment-wide number) → 429 + Retry-After.
- Quota: jobs/day counted from the jobs table → 429 `QUOTA_EXCEEDED`.
- Every repository read is tenant-scoped by construction; tests assert cross-tenant 404.

### 8.3 Service limits (deployment-wide; no plans, no per-tenant gating)

> **THERE ARE NO TIERS.** The plan table that used to live here is deleted, along with `TierLimits`,
> the `TIERS` mapping, `Settings.tier()`, `deps.tier_of()`, the `tenants.tier` column (dropped by
> migration 2), `SolverBackend.tier_required` and the `tier_required` field on `GET /v1/solvers`.
> Every API key gets every solver, every template, the generic model builder, the LLM path, the
> artifacts endpoint and the dashboard. No code path anywhere consults who is asking in order to
> decide what may run: `choose_solver` takes a plain integer guard and has no argument that could
> carry a caller, which is what keeps this property from quietly regressing.

The four guards below are all that remain. They are operational — they stop one request exhausting
the box — not commercial. They are identical for every tenant, so lowering one narrows the service
for everybody at once and there is no per-customer exception to grant.

| Setting | Default | Guards | On breach |
|---|---|---|---|
| `QOPT_MAX_VARS` | 10 000 | largest compiled QUBO (memory). **The only limit on problem size**: no template carries one of its own | 422 `PROBLEM_TOO_LARGE_FOR_TIER`, `cap_kind: "deployment"`, `setting: "QOPT_MAX_VARS"`, at intake against `size_estimate` and after compile against the true count |
| `QOPT_MAX_DATA_BYTES` | 8 388 608 (8 MB) | serialized `data` in one request body (memory: peak RSS ≈ 12.5× the raw payload) | 422 `VALIDATION_ERROR` naming the cap |
| `QOPT_MAX_TIME_LIMIT_S` | 300 | ceiling for `options.time_limit_s` | clamped, **not** rejected, with a `warnings[]` entry naming the cap |
| `QOPT_RATE_PER_MINUTE` | 600 | per-tenant token bucket | 429 `RATE_LIMITED` + `Retry-After` |
| `QOPT_JOBS_PER_DAY` | *(unset)* | daily jobs per tenant | 429 `QUOTA_EXCEEDED`, no `Retry-After`. Unset = unlimited = the shipped default: the counter is never even queried |

Two further caps belong to the backends themselves and are not policy at all: `exact` enumerates
n ≤ 18, `qaoa` simulates n ≤ 24 (CPU) / 30 (GPU) under the GPU free-memory guard. They refuse with
`cap_kind: "backend"` or `"gpu_memory"` and name `annealer` as the alternative.

**What is still per tenant.** Exactly one thing: `disabled` on the tenant row, set through
`PATCH /v1/admin/tenants/{id}`. A disabled tenant gets `403 FORBIDDEN_TIER` on every authenticated
route. Authentication is likewise untouched — an unknown or revoked key is `401` — and the solution
certificate is still earned by the solver, never granted.

**Legacy wire codes.** `FORBIDDEN_TIER` and `PROBLEM_TOO_LARGE_FOR_TIER` keep their historical names
so clients written against the frozen § 5 error table keep parsing. `FORBIDDEN_TIER` now means only
"the tenant is disabled" or "that capability is not installed here" (the `hardware` slot with no
adapter); `PROBLEM_TOO_LARGE_FOR_TIER` means "this model exceeds a real capacity limit". Neither
carries `tier` or `upgrade_to`. The exception classes keep their names for the same reason.

Demo tenant seeded on first empty-DB startup: name `demo`, key printed once to console. It is an
ordinary tenant with no special status — like every other one, it can use everything.

### 8.4 Metering

`services/metering.py: record(tenant_id, job_id, metric, qty)` is the ONLY write path. Metrics:
`llm_input_tokens`, `llm_output_tokens`, `solver_wall_ms`, `baseline_wall_ms`, `num_variables`,
`num_reads`, `shots`, `job_succeeded`, `job_failed`. Written per stage (so failed jobs bill their LLM
usage). A dry run's tokens (the traced formulation, the assisted check) are written with no job id
when it finishes, failures included; a background check lost to a restart before it finished is not
metered. Powers `/v1/usage`, admin export, and per-job `usage` in results. Retention: when
`settings.retention_days > 0`, a daily worker tick purges terminal jobs older than N days
(usage_events are kept for billing).

### 8.5 Settings (pydantic-settings; env / .env)

`ANTHROPIC_API_KEY` (optional → offline mode) · `QOPT_LLM_MODEL=claude-opus-5` ·
`QOPT_LLM_MAX_TOKENS_FORMULATE=16000` · `QOPT_LLM_MAX_TOKENS_EXPLAIN=1500` · `QOPT_LLM_TIMEOUT_S=90` ·
`QOPT_LLM_FALLBACKS=true` · `QOPT_ASSIST_TIMEOUT_S=180` (the assisted check's per-request timeout) ·
`QOPT_ASSIST_SECRET` (the key checks are signed with; unset: a random key kept in
`<data_dir>/assist_signing.key`, mode 0600; servers that confirm each other's checks share it) ·
`QOPT_FORMULATION_WORKERS=2` · `QOPT_FORMULATION_TTL_S=3600` (background dry runs, § 5) · `QOPT_DB_PATH=./qopt.db` · `QOPT_ADMIN_KEY` (required to serve admin routes)
· `QOPT_HOST=127.0.0.1` · `QOPT_PORT=8000` · `QOPT_WORKER_CONCURRENCY=2` · `QOPT_EXACT_MAX_VARS=18` ·
`QOPT_QAOA_MAX_VARS=24` (the CPU/Aer path) · `QOPT_QAOA_MAX_VARS_GPU=30` (the GPU kernel, always
subject to the memory guard) · `QOPT_AUTO_GPU_SB=false` (let `auto` route large models to `sb` on a
CUDA machine) · `QOPT_AUTO_GPU_SB_MIN_VARS=200` · `QOPT_GPU_LEASE_MAX_WAIT_S=300` ·
`QOPT_SB_VARIANT=discrete` · `QOPT_SB_NUM_STEPS=1000` · `QOPT_SB_DT=0.25` · `QOPT_SB_REPLICAS=512`
(simulated-bifurcation defaults, all overridable per job) ·
`QOPT_PENALTY_ALPHA=1.0` (validated ≥ 1 — the separation proof requires it)
· `QOPT_DEFAULT_TIME_LIMIT_S=60` · `QOPT_VERIFY_EXHAUSTIVE_MAX=16` · `QOPT_VERIFY_SAMPLES=128` ·
`QOPT_SNAP_MAX_DENOM=1000000` · `QOPT_SLACK_MAX_BITS=32` · `QOPT_INT_SCALE_CAP=1000000000`
(the five QUBO_CORRECTNESS § 6 compiler settings) · `QOPT_REFERENCE_TIME_LIMIT_S=10` ·
`QOPT_REFERENCE_DP_MAX_CELLS=20000000` · `QOPT_REFERENCE_HELD_KARP_MAX_CITIES=12` ·
`QOPT_REFERENCE_MILP_MAX_COLUMNS=200000` (the exact classical reference, § 3 stage 3; 0 disables
each; the time limit is further capped at 25 % of the job's) · `QOPT_MAX_VARS=10000` ·
`QOPT_MAX_TIME_LIMIT_S=300` · `QOPT_RATE_PER_MINUTE=600` · `QOPT_JOBS_PER_DAY` unset = unlimited
(the four service limits — see § 8.3) ·
`QOPT_RETENTION_DAYS=0` · `QOPT_LOG_LEVEL=INFO`.

---

## 9. Offline demo mode (no ANTHROPIC_API_KEY)

Trigger: key unset, or `options.llm == "offline"`. Behavior:

- **Fast path unchanged** (`problem_type` + `data` never needs the LLM in any mode — this is also the
  recommended zero-token production path when a key IS present).
- **An uploaded table under `auto` cannot be formulated offline** (§ 3 stage 2, route 3):
  `POST /v1/formulate` answers `422 NO_LLM_AVAILABLE`, pointing at `problem_type` +
  `data_ref.mapping`. A `confirmed_trace` made earlier still solves, because confirming makes no
  model call.
- **The assisted check needs the model** (§ 3 stage 2, route 5): `options.assist` answers
  `422 NO_LLM_AVAILABLE`; a `confirmed_assist` made earlier still solves, for the same reason.
- Free text → deterministic keyword router (`route|cities|travel|visit`→tsp; `knapsack|pack|capacity|
  weight`→knapsack; `cut|partition|two groups`→maxcut; `portfolio|invest|asset|risk`→portfolio;
  `schedule|shift|slot|assign`→scheduling) → regex number/list extraction (e.g. "capacity 15") → else the
  template's bundled demo dataset with assumption `"demo data used (offline mode)"`. **Same input →
  byte-identical IR** (CI-testable). Unroutable → 422 `NO_LLM_AVAILABLE` naming the five supported types
  and the template+data alternative. Docs label the router demo-grade.
- Explanations from each template's deterministic renderer (+ the mandatory caveat).
- `/healthz` reports `mode: "offline"`; `readyz` stays ready (LLM is optional capability, not a
  dependency). `scripts/demo.py` exercises all five templates end-to-end offline, printing solutions,
  baselines, and gaps — the laptop sales demo with zero network.

---

## 10. Workers, reliability, observability

- **Worker**: N asyncio consumer tasks (lifespan-started) + `ThreadPoolExecutor(worker_concurrency)`
  for the synchronous pipeline (annealer/Aer/numpy release the GIL in C extensions; the sync anthropic
  client is IO). **No ProcessPoolExecutor** (Windows spawn/pickling risk — judge consensus). Claiming is
  an atomic `BEGIN IMMEDIATE` UPDATE (`status='queued' → 'formulating'`) so a future multi-process
  deployment needs no queue rewrite; an asyncio Event nudges consumers on submit (poll fallback 250 ms).
- **Restart safety**: on startup, **mid-run** jobs (claimed but unfinished) are re-queued with
  `attempts += 1`; jobs still `queued` never ran, so they are left untouched and accrue no attempts
  (a job must not be poison-failed by restarts alone). Any queued job whose `attempts > 2` → failed
  `INTERNAL` (poison guard). Deadlines: `options.time_limit_s`
  propagated; stages check remaining budget; solver params sized to it; overrun → `SOLVER_TIMEOUT`.
- **Crash containment**: any pipeline exception marks THAT job failed (customer-readable RFC7807 body,
  stack trace only in server logs) and never kills the pool.
- **Observability**: JSON log lines `{ts, level, event, request_id, tenant_id, job_id, stage, ms}`;
  X-Request-Id middleware; stage timings on the status endpoint (support triage); minimal stdlib
  `/metrics`; `/healthz` + `/readyz`. OPERATIONS.md documents the Postgres + external-queue growth path
  (repository layer and claim-next are the swap seams) and the data-privacy note (problem text reaches
  Anthropic in LLM mode, and for a traced formulation the table's profile, sample rows and distinct
  text values too, and for an assisted check the data brief — the rows' names and attributes up to
  the caps, and the figures; offline mode for sensitive data; retention setting).

---

## 11. Test plan (pytest; all offline; seeded; no live API calls)

| File | Pins down |
|---|---|
| `test_ir_validate.py` | schema + semantic lint failures with exact codes; sense normalization; caps |
| `test_store.py` | migrations idempotent; claim-next races (two claimers, one winner); tenant scoping; requeue attempts guard; purge |
| `test_encodings.py` | property-style: every bitstring of every encoder decodes in-range; round-trips exact |
| `test_penalties.py` | adversarial objectives — violation always costs more than full objective range; hint override; dynamic-range warning |
| `test_compiler_golden.py` | 5 tiny golden instances: compile → `dimod.ExactSolver` ground state == independently computed optimum; energy(optimum)·norm_scale + offset == true objective — **QUBO correctness independent of any heuristic solver** |
| `test_templates.py` | build_ir shape, decode round-trip, KPI math, baseline feasible + sane on toy data |
| `test_solvers.py` | seeded exact, annealer, **tabu**, **pt**, **sb** and **sqa** find golden optima (n ≤ 18, deterministic); the sb and sqa Ising forms equal `bqm.energy` on 200 random instances (1e-9); pt reuses sb's Ising form (the same functions) and its parallel-trial `dE_i = 2 s_i f_i` equals the true flip energy on the same 200 instances; pt's ladder is derived from W (documented acceptance targets at both ends, strictly ascending), matches the exact optimum on the n ≤ 18 benchmark instances at seed 42, is byte-identical for the same seed (samples and sizing decisions), refuses a budget below its floor before the run, reports a cut-short run as `SOLVER_TIMEOUT`, and its memory guard refuses before the first tensor; `auto` never routes to pt or sqa; the sqa CUDA-graph path matches its plain path byte for byte; the QAOA **torch kernel matches Aer's CPU statevector to 1e-5** at n ≤ 12 (mandatory, reference circuit built with qiskit); seeded QAOA runs the 6-node max-cut chain on both paths (plumbing test — it certifies the interop, not optimization power); the memory guard refuses with the GB figure; no-GPU behaviour (`torch.cuda.is_available` → False: sb and qaoa still run, report `device: "cpu"`, warn); cap refusals; **auto never routes to qaoa in any configuration** (auto_gpu_sb on/off × GPU on/off); selector matrix incl. tabu/sb rows, refusal messages that name a real limit and never an upgrade; GPU-only checks skipped without CUDA |
| `test_gpu_lease.py` | two threads calling GPU backends concurrently → recorded enter/exit intervals never overlap; a CPU backend running at the same time is not delayed; the solver clock starts at lease acquisition and the wait is reported; the wait cap is a customer-readable `SOLVER_TIMEOUT` and must be finite (settings validation); the lease releases on error, even when logging fails, and logs `gpu_lease_acquired`; failed sb/qaoa solves (deadline, library error, pilot refusal) leave the device as clean as a successful one; a job cancelled while queued for the GPU ends as `cancelled` within a second, end to end through the API and worker; `postprocess/baseline.py` never imports torch |
| `test_reference_fast_paths.py` | knapsack DP and Held-Karp equal independent `Fraction` brute force (60 knapsacks, 40 tours, asymmetric and zero legs) and the IR enumeration; the ten goldens at function level; refusals (cell cap, int64 overflow, quadratic terms) |
| `test_reference_milp.py` | IR → MILP on 320 random IRs (seed 42, ≤ 14 atoms, every constraint type, both-sign products of every kind, bounded integers, 101 infeasible) equals brute force exactly after the exact re-check, and every infeasible one reports infeasible; converter and MTZ agree with the fast paths; MTZ proves the TSP goldens; stubbed HiGHS statuses (model error, time limit with and without a point, fractional point) |
| `test_reference_dispatch.py` | method order; a side constraint or a pair bonus sends a template model to the converter; the budget rule and every `skipped`; a real HiGHS time limit; containment of exceptions; wrong answers discarded with a warning |
| `test_reference_postprocess.py` | swap-in as `exact_reference`; `optimal` / `optimal_milp` / `bounded`; contradiction guards; rescue of an infeasible answer; strict JSON; nothing changes without a reference |
| `test_reference_prose.py` | H-16 (a copied answer never "matches" its source); attribution first (the producer, the QUBO path's own answer and its gap, both against the reference); `optimal_milp` and `bounded` prose; the H-15 veto ignores a rescue; payload numbers only |
| `test_attribution.py` | `solution.produced_by` for every source; `solver_gap_vs_baseline`; a stub annealer (its `sampler_factory` hook) returning a known worse feasible answer, through the whole pipeline, for a baseline and a reference swap-in: the explanation gives the producer, the returned and the solver's own objective and the gap %, never "match", and the caveat names the producer; LLM prose that omits the source, the solver's own answer, or says "match" is discarded for the template renderer; the retired phrases occur nowhere in `app/` |
| `test_reference_pipeline.py` | through `run_job`: the ten goldens report their proven optimum (`optimal`; `optimal_milp` with Held-Karp off); knapsack seed 42 returns 1033 while `solver_objective` keeps the QUBO path's own answer; tiny and hard budgets never claim optimality; the reference is not the compile witness; same seed twice = same result JSON apart from wall-clock fields; `JobResult` validates |
| `test_postprocess.py` | feasible-first pick; violation ranking (not energy); each repair family **re-audited against all constraints** (a repair that fixes one_hot but breaks linear_le is rejected); baseline gated by the feasibility audit before swap-in; certificate downgrades to `heuristic` on an uncertified-penalty instance; maximize-sense reporting golden (portfolio: original-sense values, gap sign invariant); certificate/gap math |
| `test_formulator.py` | faked anthropic client: the strict `emit_formulation` tool (TracedFormulation, only supported keywords), FORMULATOR_V4 installed verbatim and its worked example passing the tool schema and `check_trace`, the `<templates>` catalogue, exact `messages.create` kwargs, the user message blocks with dataset content escaped, rejected→repair→valid, second-failure error, refusal stop_reason, token metering |
| `test_trace_checks.py` | every `check_trace` issue code has a case; the prompt's worked example and an English scenario pass clean; the prompt's two short cases (a limit with no figure, a figure in another unit); an instruction in the text recorded, not obeyed; sentence splitting, number forms, units |
| `test_entity_index.py` | values, counts and first rows in file order; numeric detection over every row; caps flagged and answered as "cannot tell"; names byte-identical to the mapping layer's; mentioned values first; measures as ranges and ID columns listed; the profile; input tags detected in any spelling |
| `test_trace_lowering.py` | every side-constraint pattern over every scope (named rows, a group, every row) on knapsack and generic, brute-forced: the assignments the feasibility audit accepts are exactly the ones the pattern allows; pair_bonus in its own direction; a binding rule changes the optimum; impossible arithmetic refused before solving; size limits refused, never sampled; the review |
| `test_traced_api.py` | over HTTP with a faked model: formulate returns trace + review + model; a blocking question holds it; failing the checks twice is refused and still billed; a confirmed trace solves exactly what was previewed with no second model call; tampered or stale confirmations refused; `CONFIRMATION_REQUIRED`; unmet requirements disclosed on the result; `auto` + a data object never calls the model; no key: formulate refused, a confirmed trace still solves |
| `test_assist_brief.py` | the brief per template (names, the data facts to account for, each with its pointer in `<template>`), deterministic with a hash blind to key order and to 100 vs 100.0, capped with the cap stated, no cell or constraint label closing a tag, the numbers prose may use, pointers resolved (the whole `allowed_slots` field as the tasks it restricts) |
| `test_assist_schema.py` | the strict `emit_assist` tool (only supported keywords; no group, no bonus, a finding carries no value); the prompt's worked example passes every check; static cache-marked blocks carrying the rendered example; the catalogue; reserved tags; the stamp |
| `test_assist_checks.py` | every assisted-check code has a case: in_model enforced and figure-matched (a custom constraint's own rows and figure), a penalised field never enforcing, a field never carrying a rule it cannot (a whole-model figure for particular rows, the structure for some rows, allowed slots the data does not hold, a custom constraint for other variables or only some of its own, a number inside a row name), conflicts with their finding and never false (a row's own figure, pointed at the figure or at the row), findings on real fields and rows, every data fact accounted for (a figure only where the text states it, the closed route, custom constraints; a finding about one row never for a fact about the whole field), rules only where the template takes them, impossible rules refused (alone, against each other, against the capacity or `budget_k`), a custom model's constraint limit, what must be acknowledged and what is a note, a sentence that sets a figure the objective uses (the repair message says it is of kind objective), prose numbers |
| `test_assist_lowering.py` | the rules as labelled constraints over the template's own variables; the compiler certifies them and the exact reference respects them; no rule = the template's model; portfolio against its budget; generic labels never reused; the review's server-resolved values; what is optimised and what carries each in_model sentence in the server's words; warning lines with the server's values |
| `test_assist_formulator.py` | one forced call with its own timeout and nothing else; the repair round (its log line names the tenant); a second failure refused with its tokens; refusal and rate limit mapped; no key, no call |
| `test_assist_api.py` | over HTTP with a faked model: the stamped check, review and model; ready vs mismatch; notes alone leave a check ready; no `options.assist` = no change and no call; refusals first; failing twice refused and billed; a mapped upload hashes like the inline data; a confirmed check solves what it showed with no model call; mismatches must be acknowledged; changed confirmations refused; the marker gate; no key needed to confirm; MCP pass-through; a self-consistent edit refused by the signature, the key file private and kept (one too short to sign with refused), a shared `assist_secret` across servers |
| `test_formulations_async.py` | the background body equals the sync one (plain and assisted); failures carry the same problem body and request id, and are not reused; instant refusals (assisted, and a table under `auto`); tenant 404; dedup; the per-tenant cap; expiry and eviction; an unexpected failure is an opaque `INTERNAL` |
| `test_dashboard_llm.py` | under node: off builds exactly the old requests; on asks for `auto` + `assist`; the switch's states; the solve decision; the check card on a real response, its notes kept out of the Solve gate, a sentence that sets a figure of the objective listed with it; every rule's wording; the result lines; the markup and privacy line; the poller through 502/504/0 and a restart |
| `test_honesty_assist.py` | the honesty audit of the assisted route (claims A1–A8; `docs/audits/honesty_audit_assist_v1.md`): no weight from the model or the client; solved exactly as previewed (single and coordinated edits refused); the acknowledgement server-side on REST and MCP; the data → text direction (AF-1, AF-2, AF-3, AF-7); the data's values from the server (AF-4); default routes byte-identical; added rules respected whoever answers, against a brute-force oracle and a fuzz; provenance; the direction reader and bounds (AF-6) |
| `test_offline.py` | router determinism (byte-identical), number extraction, demo-data assumption, unsupported-text guidance |
| `test_api_e2e_offline.py` | full lifecycle per template over TestClient; dry-run formulate; artifacts open to every tenant; cancel; pagination; RFC7807 + request-id |
| `test_auth_metering.py` | 401/403/404 isolation, quota + rate limit, rotation kills old key, usage rollup + CSV |

Determinism rules: fixed seeds everywhere; offline formulation byte-identical; conftest scrubs
`ANTHROPIC_API_KEY` (autouse) so CI can never touch the network.

**Pre-GA acceptance gate for the LLM path (outside CI, audit finding W-2):** a formulation-quality
suite of ≥ 20 natural-language problems with known-correct models, run against the built system with
a live key, IR diffs human-reviewed. Semantically-wrong-but-valid formulations are the one defect
class no downstream check can catch; this suite is the ship gate for marketing the LLM path. The
suite under `qa/formulation_suite/` predates FORMULATOR_V4 (it grades the old `{kind, data}` shape and
sends no uploaded table), so it has to be rebuilt before it can gate the traced route — and the
assisted check (ASSIST_V1) has had only a handful of live smoke runs, so it needs the same gate.

---

## 12. Build order

0. **Hour-one interop spike (MANDATORY, not advisory — audit finding S-1)**: script proving
   `dimod.ExactSolver`, `SimulatedAnnealingSampler(seed=…)`, and the QAOA chain run on this machine's
   pinned versions. Known from the audit: qiskit-algorithms 0.4 requires
   `qiskit_aer.primitives.SamplerV2` (the V1 Sampler fails on V2 pubs) **plus** an explicit transpile
   step (else `AerError: unknown instruction: QAOA`). The spike result ships as a CI test pinned to
   the installed versions; adapt adapter signatures to reality, not memory.
1. **foundation** — scaffolding, config, errors, security, observability, IR + validators, store layer
   (migrations, claim-next), template & solver ABCs. Everything else imports this.
2. In parallel: **templates** (5 verticals + registry) · **compiler** (encodings/penalties/compile) ·
   **solvers** (exact/annealer/qaoa/select, after the spike).
3. In parallel (need templates): **llm** (client/prompts/formulator/explainer/offline) ·
   **postprocess** (decode/feasibility/repair/baseline; needs compiler's VariableMap).
4. **api-services** — pipeline orchestrator, worker, metering, all routers, app factory, scripts.
5. **tests-docs** — conftest + cross-module golden/e2e suites, README, API.md, TEMPLATES.md,
   ADDING_A_TEMPLATE.md, OPERATIONS.md, QUANTUM_HONESTY.md. Ship gate: `pytest -q` green offline +
   `python scripts\demo.py` prints five solved problems on a machine with no API key.

---

## 13. Standing risks (kept visible on purpose)

LLM can emit a semantically-wrong-but-valid model — mitigated by requirement-traced formulation (every
sentence quoted and given a status, template fields bound to the customer's own columns so tested code
builds the math, extra rules as side constraints, server-side checks against the text and the table, a
restatement the customer confirms before anything is solved, every requirement left out disclosed on
the result), strict schema, repair round, feasibility audit, IR transparency, dry-run inspection;
residual risk disclosed; templates are the supported product, `generic` is labeled best-effort. · Quantum-advantage honesty: simulators only; QAOA ≤ 24 vars; annealing is classical — the
caveat line, QUANTUM_HONESTY.md, and readiness framing are contractual, not optional (the cap is
≤ 24 vars on the CPU path and ≤ 30 on the GPU behind the memory guard; annealing, tabu and simulated
bifurcation are classical). · GPU solvers
(sb, qaoa on CUDA) are classical simulation on one consumer card: one GPU method at a time behind the
lease, queue waits reported, no speedup claim anywhere — the benchmark table shows tabu beside every
GPU row and says so when tabu wins. · Penalty bounds
over-approximate on badly scaled data — normalization + dynamic-range warning + `penalty_hint` escape
hatch; portfolio covariances are the known stressor (golden test covers it). · SQLite + single process
caps throughput at tens of concurrent jobs — acceptable for pilots/on-prem; swap seams documented; no SLA
before Postgres. · TSP one-hot n² blow-up: hard n ≤ 12 with a clear error; 50-stop asks get the
hybrid-decomposition/hardware roadmap answer. · Security is pilot-grade (single admin secret, no per-user
identity, plaintext problem data at rest) — rotation + retention exist; the rest is a stated enterprise
roadmap.
