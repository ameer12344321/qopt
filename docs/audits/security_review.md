# QOPT security review (pilot-grade scope)


> **Superseded on one point (2026-09-08): plans/tiers were removed.** This report is a dated
> record and its findings are kept verbatim. Since it was written, the tier table, `TierLimits`,
> `Settings.tier()`, `deps.tier_of()`, the `tenants.tier` column, `SolverBackend.tier_required`
> and the `tier_required` catalog field were deleted: every API key now gets every solver,
> template, the LLM path and the artifacts endpoint, and the only limits left are the
> deployment-wide guards in `docs/SPEC.md` § 8.3. Wherever this report verifies per-plan
> behaviour, read it as history, not as the current contract.

Author: security-reviewer agent. Method: manual review (the `security-review` skill aborted — it
requires a git repo and QOPT is not one) plus live probes against `create_app(Settings(...))` under
`TestClient(raise_server_exceptions=False)`, offline, scratch SQLite.

## Findings summary by severity

| Severity | Count |
|---|---|
| Critical | 0 |
| Major | 0 |
| Minor | 2 (F-01, F-02) |
| Observation | 6 (O-01 … O-06) |

## Findings table

| ID | Sev | Verdict | Location | Repro | Recommended fix |
|---|---|---|---|---|---|
| F-01 | Minor | FAIL | `app/main.py:152-153`, `:189-196`; `app/observability.py:39-74` | GET a route that raises → response has **no** `X-Request-Id` header, body `"request_id": null`, and the `unhandled_error` log line has `"request_id": null` (traceback is present). A 401 on the same client keeps its id correctly. | `add_middleware` places `RequestIdMiddleware` *inside* Starlette's `ServerErrorMiddleware`, so the `@app.exception_handler(Exception)` handler runs after `request_id_var.reset(token)` and after the send-wrapper is unwound. Set the id in a dependency / `ServerErrorMiddleware`-outer position, or mint and stash it on `request.state` and read that in the 500 handler. |
| F-02 | Minor | FAIL | `app/observability.py:51-56`, `:67` | `GET /healthz` with a 5000-char `X-Request-Id` → echoed back at full length. Raw-ASGI probe with a CRLF-bearing `x-request-id` value → echoed verbatim into the response header list. | Bound and sanitize the inbound id: truncate to ~128 chars and reject/strip anything outside `[A-Za-z0-9._-]`, else mint a fresh uuid4. Impact today is limited (h11 raises `LocalProtocolError` on the CRLF value, so uvicorn fails the response rather than splitting it; `json.dumps` escapes the id in logs) — but that is a client-triggered 500 and unbounded header/log growth. |
| O-01 | Obs | — | `app/api/deps.py:112-114` | Admin key with a trailing space → 200. | `.strip()` before `compare_digest` widens the accepted set by whitespace variants. Harmless in practice; drop the strip or document it. |
| O-02 | Obs | — | `app/api/deps.py:139-152`; `app/errors.py:137-140` | Quota 429 carries `error_code: QUOTA_EXCEEDED` and no `Retry-After` (rate-limit 429 does, value 2). | SPEC section 5 mandates `Retry-After` only for `RATE_LIMITED`, so this is conformant. Consider seconds-to-UTC-midnight for client friendliness. |
| O-03 | Obs | — | `app/api/routes_formulate.py:79-94` | With the daily job quota exhausted, `POST /v1/formulate` still returns 200 and meters LLM tokens. | Per SPEC section 8.2 quota is jobs/day from the jobs table, so dry-run spend is bounded only by the rate limit. If LLM cost control matters at pilot, meter dry runs against a separate daily cap. |
| O-04 | Obs | — | `app/api/routes_meta.py:67-69`; `app/main.py:140-146` | `/metrics`, `/healthz`, `/readyz`, `/docs`, `/openapi.json` all 200 without auth. | Intended by SPEC section 5. Counters are aggregate (no tenant labels), so no cross-tenant leak. Keep `QOPT_HOST=127.0.0.1` and put ops endpoints behind the reverse proxy in any exposed deployment. |
| O-05 | Obs | — | `app/api/deps.py:36-71` | — | The token-bucket dict is in-process, unbounded in tenant count, and resets on restart. Acceptable for a single-process pilot; a swap seam when Postgres/multi-process lands. |
| O-06 | Obs | — | `app/main.py:162-164` | A 3000-char `status` query value → 3124-char `detail` echoed into the problem body and a 3411-char log line. | User input echoed into `detail` and the `request_error` log. JSON-escaped, so no injection; cap `detail` length if log volume matters. |

## Checklist verdicts

**1. API keys — PASS.** `qopt_sk_` + `token_urlsafe(32)` at `app/security.py:16-18` (probe: length 51); stored sha256-only, `app/store/tenants.py:47`, `:134` (probe: 3 rows, all 64-hex, no plaintext). Never returned after create/rotate — the rotate body is exactly `{tenant_id, api_key}`; `GET /v1/admin/tenants` contains no `key_hash` and no `qopt_sk_`. Revoked key → 401, new key → 200 (`app/store/tenants.py:110-142`, `app/api/deps.py:90-92`). Disabled tenant → 403 `FORBIDDEN_TIER` (`app/api/deps.py:93-97`). Constant-time comparison at `app/security.py:30-37`; the tenant path resolves by indexed sha256 lookup rather than `compare_digest` (`app/api/deps.py:90`) — acceptable, since a timing oracle on a stored *hash* requires a preimage to exploit. `verify_key` (`app/security.py:30`) is currently unused by the auth path.

**2. Admin key — PASS.** `secrets.compare_digest` via `constant_time_equals` (`app/api/deps.py:113`, `app/security.py:35-37`). Unset key refuses: with `admin_key=None` and with `admin_key=""`, all admin routes 401 "Admin routes are disabled on this deployment" (`app/api/deps.py:107-111`); no default is baked in (`app/config.py:102`). A tenant `X-API-Key` does not authenticate admin (401). No key hashes in any admin response. See O-01.

**3. Tenant scoping — PASS.** Every job read/write takes `tenant_id` as a parameter: `get_job` `app/store/jobs.py:243-246`, `list_jobs` `:280-281`, `cancel_if_queued` `:326-341`, `count_jobs_since` `:435`. A foreign job is indistinguishable from a missing one on all four surfaces — status/result/artifacts/cancel returned identical status codes and identical bodies modulo `request_id`/`job_id`, with identical `detail` text (`app/api/routes_jobs.py:118-123`). Pro-tier foreign artifacts → 404 identical to the missing-job 404 (the free-tier gate at `:227` returns 403 for both foreign and missing, so still no oracle). `DELETE` on a foreign queued job returned 404 and left `status=queued, cancel_requested=False`. Usage is scoped to the calling tenant (`app/api/routes_meta.py:192`).

**4. No traces, paths or SQL in responses — PASS (with F-01 on the logging half).** Provoked a genuine unhandled `RuntimeError` carrying a fake path and SQL: the body was exactly `{"type":".../INTERNAL","title":"Internal error","status":500,"detail":"An internal error occurred.",...}` — no marker, no `Traceback`, no `.py`, no `SELECT`, media type `application/problem+json` (`app/main.py:189-196`, `app/errors.py:201-209`). Malformed JSON → 422 with no trace. `/readyz` on an unreachable DB → 503 exposing only `"reason":"OperationalError"`, not the path (`app/api/routes_meta.py:53-58`). Pipeline failures persist an opaque `INTERNAL` detail with the trace log-side only (`app/services/pipeline.py:546-567`). The server log does carry the traceback (`app/main.py:193-194`) but with `request_id: null` — that half is F-01.

**5. Input caps — PASS.** `problem_text` 20 001 chars → 422; 20 000 accepted (`app/api/schemas.py:24`, `:88`, `:196`). `data` over 512 KB → 422 "data must serialize to at most 512 KB of JSON" (`app/api/schemas.py:25`, `:48-53`) — enforced in the model validator, before any work. IR caps 256/512/20 000 enforced at `app/ir/validate.py:21-23`, `:74-96` (257/513/20 001 raise `FORMULATION_INVALID`; 256/512/20 000 pass — boundaries inclusive); generic payloads also capped at `app/ir/model.py:279`, `:281`. `limit` 0 and 101 → 422 (`app/api/routes_jobs.py:91`), and the repo re-clamps to [1,100] (`app/store/jobs.py:279`). `time_limit_s` above the tier cap is accepted then clamped with a warning (`app/services/pipeline.py:464-482`) — intended per `app/api/schemas.py:10-11`. `extra="forbid"` confirmed on job submit, nested options, formulate and admin create (`app/api/schemas.py:44-45`).

**6. Rate limit and quota — PASS** (see O-02, O-03). The token bucket denies the 31st request at 30/min (`app/api/deps.py:44-64`); over HTTP the free tenant got 429 `RATE_LIMITED` after 31 requests with `Retry-After: 2`. No bypass via header casing, via `Date`/`X-Forwarded-For`/`X-Real-IP` spoofing, or via key rotation (the bucket is keyed on `tenant["id"]`, `app/api/deps.py:123`). A missing or unknown key is 401 before the limiter runs, so there is no anonymous bucket to exhaust. Quota counts rows since UTC midnight from the jobs table (`app/api/deps.py:139-152`, `app/store/jobs.py:428-440`) — monotonic clock for the bucket, DB timestamps for quota, so no client clock influence; 26 rows against the free 25/day → 429 `QUOTA_EXCEEDED`.

**7. Cursors — PASS.** Base64url of `created_at|id` (`app/store/jobs.py:252-265`), opaque on the wire. A forged cursor naming another tenant's job id returned 7 rows, every one owned by the caller — the cursor only moves the keyset offset while `tenant_id = ?` stays in the WHERE clause (`app/store/jobs.py:280-289`). Six malformed cursors (including bad padding, a null byte, an embedded SQL fragment and non-ASCII) and a 30 000-char cursor all returned 200 "start from top" with no 500 and no trace.

**8. Parameterized SQL — PASS.** Every value is bound. The six f-strings in `store/` interpolate only server-side literals, never request data: `app/store/jobs.py:168` and `app/store/tenants.py:164` join fixed `"col = ?"` fragments; `app/store/jobs.py:189` takes `column` from an internal 6-name tuple (`:26-33`); `:291` joins fixed predicates; `:331` and `:338` splice a constant tenant clause; `app/store/db.py:47` interpolates the `BUSY_TIMEOUT_MS` int constant. The SQL-fragment cursor probe confirmed no injection reaches the query.

**9. LLM privacy and retention — PASS, with one NOT TESTED.** `anthropic` is imported lazily inside `app/llm/client.py:72-79` and that is the only import of it in the tree; the LLM path is gated on `settings.llm_available and tier.llm_allowed and llm != "offline"` (`app/services/pipeline.py:192`, `app/api/routes_formulate.py:47`). With no key, `POST /v1/formulate` returned 422 `NO_LLM_AVAILABLE` — no network attempt. `.env.example:5` carries the privacy note (problem text reaches Anthropic in LLM mode; keep it unset for sensitive data) and the offline alternative. The retention purge deletes only from `jobs` (`app/store/jobs.py:393-413`); the probe deleted 8 jobs while `usage_events` stayed at 40. **`docs/OPERATIONS.md`: NOT TESTED — the file does not exist yet** (docs-writer runs after this review); it must carry the section 10 data-privacy note and the enterprise-roadmap statement referenced by SPEC section 8.2.

**10. Log hygiene — FAIL (F-02; F-01 for the request-id field).** Secrets: PASS. Scanned 66 JSON log lines from job submit, dry run, tenant create, a bogus `X-API-Key` and a bogus `X-Admin-Key`: zero occurrences of either tenant key, the admin key, the bogus credentials, or the unique problem-text marker. Problem text is never passed to `log_event` (`app/api/routes_jobs.py:82` logs only ids and `problem_type`); the demo key goes to stdout once (`app/main.py:100-105`) and is absent from the JSON log, and `log_event` at `app/main.py:106` deliberately omits it. `ANTHROPIC_API_KEY` never reaches a log statement. The request-id bound is the failing half — F-02 (5000 chars echoed, control chars echoed) and F-01 (null id on 500s).

**11. No import-time network, no eval/exec/pickle — PASS.** A subprocess with `socket.connect`, `create_connection` and `getaddrinfo` monkeypatched to raise imported `app.main`, `app.llm.client`, `app.llm.formulator`, `app.llm.explainer`, `app.solvers`, `app.compiler`, `app.templates` and `app.postprocess` with return code 0, and `anthropic` was absent from `sys.modules`. Grep for `eval`, `exec`, `pickle`, `marshal`, `shelve`, `yaml.load`, `subprocess` and `os.system` across `app/`: zero matches. LLM tool inputs are parsed with `json.loads`, never string-matched or eval'd (`app/llm/client.py:276-278`).

## Within pilot-grade scope

SPEC section 13 (`docs/SPEC.md:867-869`) states security is deliberately pilot-grade: **single admin
secret, no per-user identity, plaintext problem data at rest** — with key rotation and retention as
the compensating controls and "the rest a stated enterprise roadmap." SPEC section 8.2 (`:725-726`)
likewise defers **enterprise SSO and audit** to the OPERATIONS.md roadmap.

Accordingly the following are **explicitly deferred, not defects**, and are not counted above: SSO,
OIDC or SAML; per-user identity, RBAC and per-user audit trails; encryption at rest for
`request_json` and `result_json`; a second admin credential or an admin key rotation flow; TLS
termination (expected at the reverse proxy — `QOPT_HOST` defaults to `127.0.0.1`); and durable or
distributed rate-limit state (the in-process bucket resets on restart, matching the documented
single-process SQLite pilot posture and its Postgres swap seam).

Both FAILs are in scope, both Minor, and both live in `app/observability.py` (with the middleware
ordering at `app/main.py:152-153`). F-02 is a roughly five-line sanitizer; F-01 needs the request id
set where the 500 handler can still see it.
