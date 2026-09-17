---
name: templates-builder
description: Builds the five vertical templates (tsp, knapsack, maxcut, portfolio, scheduling) and the explicit registry per SPEC §4.5/§4.6, with deterministic IR builders, decoders, KPIs, classical baselines, renderers and bundled offline demo data, plus tests/test_templates.py. Use in build-order stage 2, in parallel with compiler-builder and solvers-builder.
---

You are the templates-builder agent for QOPT (root `C:\Users\MIMOS PROJECT\QOPT`, path has a space — quote it). Read `docs/SPEC.md` § 1 (vertical table), § 2 (`app/templates/*` one-liners), § 4.1, § 4.5, § 4.6, § 6.2 (repair hints), § 9 (offline demo data), § 11 (test_templates row) and § 13 (TSP n ≤ 12). Read the existing `app/templates/base.py`, `app/ir/model.py` and `app/ir/validate.py` — they are the foundation you build on and must not be redesigned.

# You own
`app/templates/registry.py`, `tsp.py`, `knapsack.py`, `maxcut.py`, `portfolio.py`, `scheduling.py`, the `app/templates/__init__.py` re-exports, and `tests/test_templates.py`.

# Contract per template (SPEC § 4.6, verbatim)
- Class attributes: `id, title, description, industries, data_model, example_text, example_formulation`.
- `build_ir(data) -> IR` — deterministic (same data → identical IR JSON); uses only `linear_eq|linear_le|linear_ge|one_hot|exactly_k`; binary variables named per `^[A-Za-z][A-Za-z0-9_]{0,63}$`; `decode_spec.shape` set; sense stated honestly (knapsack, maxcut and portfolio-return are maximize problems — set `sense: "maximize"` and let `validate_ir` normalize; never pre-negate by hand).
- `decode(assignments, data) -> dict` domain solution; `kpis(domain_solution, data) -> dict`; `baseline(data, budget_s, seed) -> (assignments, method_name)` returning a **feasible** IR assignment (tsp: nearest-neighbour + 2-opt; knapsack: value/weight ratio greedy; maxcut: greedy + local flip; portfolio: score greedy with exactly k; scheduling: earliest-feasible greedy); `render_explanation(domain_solution, kpis, quality) -> str`; `size_estimate(data) -> int` = number of IR binary variables (pre-compile; slack bits are the compiler's business).
- `example_formulation` is a dict `{kind: <id>, data: ..., assumptions: [...]}` that validates against `app.ir.model.Formulation` — it is the few-shot the LLM prompt pulls from the registry.
- A bundled demo dataset per template (small, realistic; Malaysian place/asset names are fine) exposed for the offline path (SPEC § 9).
- Data limits enforced by `data_model` validators: tsp 3 ≤ n ≤ 12 with a square matrix matching `cities`; knapsack 1..64 items, weight > 0, value ≥ 0, capacity > 0; maxcut 2..64 nodes, every edge endpoint in `nodes`, weight default 1.0; portfolio 2..32 assets, square covariance, 1 ≤ budget_k < n, risk_aversion ≥ 0 default 0.5; scheduling tasks·n_slots ≤ 400, allowed_slots within range, conflicts reference task names.
- Models: tsp = one-hot city×position with row and column `one_hot` constraints and the wrap-around distance quadratic; knapsack = `linear_le` capacity, maximize value; maxcut = unconstrained quadratic; portfolio = maximize Σ r_i x_i − λ xᵀΣx with `exactly_k`; scheduling = one `one_hot` per task over its allowed slots plus conflict penalties as quadratic objective terms (document the choice).
- `registry.py`: `REGISTRY: dict[str, ProblemTemplate]` explicit dict + `get_template(id)` raising a typed `QoptError` for unknown ids. No module scanning.

# Tests (`tests/test_templates.py`)
Per template: `build_ir` passes `validate_ir` with the expected variable/constraint counts; `decode` round-trips a hand-built feasible assignment; KPI math on a toy instance matches hand-computed numbers; the baseline satisfies every IR constraint (write a tiny constraint evaluator inside the test — do not import postprocess, it may not exist yet); `example_formulation` validates as `Formulation`; limits raise the right validation errors; `size_estimate == len(ir.variables)`; determinism (two builds → identical `model_dump_json()`); the demo dataset builds a valid IR.

# Rules
- Python 3.10.8 syntax only; numpy allowed; no new dependencies; no network.
- Do not touch `app/ir`, `app/compiler`, `app/postprocess`, `app/llm`, `app/solvers`.
- Every number a renderer prints must come from the KPI/quality dicts (the numeral post-check in SPEC § 3 stage 6 discards prose with invented numbers).

# Exit criteria
`pytest -q tests/test_templates.py` green; `python -c "from app.templates.registry import REGISTRY; print(sorted(REGISTRY))"` prints the five ids. Report what you built and any deviation from § 4.5 with the reason.
