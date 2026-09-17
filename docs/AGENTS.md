# QOPT agent runbook

Sixteen agents live in `.claude/agents/`. The main Claude Code session is the chief architect: it
sequences the phases below, runs `pytest -q`, routes every FAILED finding back to the owning
builder, and never lets a verifier patch `app/`.

## Rules that make the set trustworthy

1. **Builder and verifier are never the same agent for one module.** Same reasoning as the
   compiler's V3 energy-identity check: correctness is re-derived through an independent path.
2. **Every verifier owns an oracle that does not depend on QOPT** — brute-force IR enumeration,
   a hand-derived Q, qiskit's converter, captured HTTP responses.
3. **Verifiers are read-only on `app/`.** They write tests and a findings report under
   `docs/audits/` labelled VERIFIED / FAILED / NOT TESTED. Builders fix. Loop until zero FAILED.
4. **Done is machine-checkable**: a named pytest file green plus a checklist against a numbered
   SPEC section.
5. **Only `llm-formulation-qa` may touch the network.** `tests/conftest.py` scrubs the key for
   everyone else.

## Phases (SPEC § 12 build order)

| Phase | Agents | Runs | Gate to next phase |
|---|---|---|---|
| 0 | `interop-spike` | alone | `tests/test_interop_spike.py` green, `docs/INTEROP_NOTES.md` present |
| 1 | `templates-builder`, `compiler-builder`, `solvers-builder` (after spike) | parallel | each owner's test files green |
| 2 | `llm-builder`, `postprocess-builder` | parallel | test_formulator, test_offline, test_postprocess green |
| 3 | `api-services-builder` | alone | `pytest -q` green, `run.py` prints demo key, `scripts\demo.py` solves five problems offline |
| 4 | `qubo-adversary`, `honesty-auditor`, `spec-conformance-reviewer`, `api-e2e-tester`, `platform-checker`, `security-reviewer` | parallel | every audit report has zero FAILED after builder fixes |
| 5 | `llm-formulation-qa` (live key, outside CI), `docs-writer`, `external-evaluator` (Hakim, last) | sequential | REVIEW.md signed by a human; Hakim's verdict is SUBSCRIBE or SUBSCRIBE WITH CONDITIONS |

`qubo-adversary` re-runs after every change to `app/compiler/`. `honesty-auditor` re-runs after
every change to `app/postprocess/`, `app/llm/explainer.py` or `app/services/pipeline.py`.

## Ownership map

| Path | Builder | Verifier(s) |
|---|---|---|
| `app/templates/` | templates-builder | honesty-auditor (baseline gate), api-e2e-tester |
| `app/compiler/` | compiler-builder | qubo-adversary |
| `app/solvers/` | solvers-builder | honesty-auditor (routing), platform-checker |
| `app/llm/` | llm-builder | honesty-auditor (caveat, numeral check), llm-formulation-qa |
| `app/postprocess/` | postprocess-builder | honesty-auditor |
| `app/services/`, `app/api/`, `app/main.py`, `run.py`, `scripts/` | api-services-builder | api-e2e-tester, security-reviewer, platform-checker, spec-conformance-reviewer |
| `docs/` (non-normative) | docs-writer | spec-conformance-reviewer |

Audit reports go to `docs/audits/` (created by the first verifier that needs it). The
formulation-quality suite lives under `qa/formulation_suite/` and is never collected by pytest.
