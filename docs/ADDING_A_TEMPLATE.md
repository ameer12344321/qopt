# Adding a template

A new vertical is **one new file, one dict entry, one binding spec and one golden test**. There is
no module scanning, no plugin registry and no entry-point magic: the registry is an explicit dict, so
if you did not add your template to it, it does not exist.

Budget roughly half a day for a template you already understand mathematically. Everything downstream
of `build_ir` — the compiler, the solvers, the feasibility audit, the classical baseline gate, the
certificate, metering, the API surface, the catalog entry, the formulation prompt's `<templates>`
entry (generated from your binding spec, step 4) — is inherited.

---

## Checklist

- [ ] **1.** Add the pydantic data model to `app/ir/model.py` and register it in `TEMPLATE_DATA_MODELS`.
- [ ] **2.** Add the `<id>Formulation` branch to the `Formulation` union in `app/ir/model.py`.
- [ ] **3.** Write `app/templates/<id>.py` implementing `ProblemTemplate`.
- [ ] **4.** Add `example_text` + `example_formulation` (the catalog's example request) and `demo_data()`,
  and the binding spec: a `MAPPING_SPECS` entry with its `build_data` branch in `app/datasets/mapping.py`,
  the matching binding model in `app/llm/trace.py`, and the kind's `PATTERN_SUPPORT` and
  `KIND_SUMMARIES` lines.
- [ ] **5.** Register it in `app/templates/registry.py`.
- [ ] **6.** Add the `Literal` value to `ProblemType` in `app/api/schemas.py`.
- [ ] **7.** Add offline routing keywords in `app/llm/offline.py` (and an extractor, if you want one).
- [ ] **8.** Add a golden test to `tests/test_compiler_golden.py` and template tests to `tests/test_templates.py`.
- [ ] **9.** Run the suite, `python scripts\demo.py`, and add a section to `docs/TEMPLATES.md`.

---

## 1–2. The data model and the formulation branch

Both live in `app/ir/model.py` so that there is exactly one schema per template and the API `data`
validator, the typed formulation (`parse_formulation`) and the template all read the same object.

```python
class DepotData(_StrictBase):        # _StrictBase = extra="forbid": an unknown key is refused
    """{sites: [{name, demand>=0}], depots: int>0}; 2 <= sites <= 40."""

    sites: list[SiteSpec] = Field(min_length=2, max_length=40)
    depots: int = Field(gt=0)

TEMPLATE_DATA_MODELS: dict[str, type[BaseModel]] = {
    …,
    "depot": DepotData,          # the registry asserts template.data_model is this exact object
}

class DepotFormulation(_StrictBase):
    kind: Literal["depot"]
    data: DepotData
    assumptions: list[str] = Field(default_factory=list, max_length=20)

FormulationUnion = Annotated[Union[…, DepotFormulation, GenericFormulation],
                             Field(discriminator="kind")]
```

Put the size caps **in the model** (`min_length` / `max_length` / `gt` / `ge`). They become the JSON
Schema that `GET /v1/templates/{id}` serves and the validator that turns a bad `data` payload into a
`422` with a field-level error list.

The model's docstring becomes the schema `description` customers read. Write it as a one-line
summary of the shape and the limits, like the existing five.

## 3. The template class

`app/templates/<id>.py`, implementing the ABC in `app/templates/base.py`:

```python
class DepotTemplate(ProblemTemplate):
    id = "depot"
    title = "Depot siting (p-median)"
    description = "…one paragraph; this is the catalog copy customers read…"
    industries = ["logistics", "retail"]
    sense = "minimize"           # the direction build_ir states; see below
    data_model = DepotData
    example_text = "…"            # a realistic customer prompt
    example_formulation = {...}   # the catalog's example request; see step 4

    def demo_data(self) -> dict: ...                       # bundled offline dataset
    def build_ir(self, data) -> IR: ...                    # deterministic; the only model builder
    def decode(self, assignments, data) -> dict: ...       # 0/1 -> domain solution
    def kpis(self, domain_solution, data) -> dict: ...     # business numbers
    def baseline(self, data, budget_s, seed) -> tuple[dict, str]: ...   # (assignments, method_name)
    def repair_hint(self, ir, assignments, violation) -> dict | None: ...  # optional
    def render_explanation(self, domain_solution, kpis, quality) -> str: ...
    def size_estimate(self, data) -> int: ...              # binary vars, checked against QOPT_MAX_VARS at submit
    # optional: @property limits -> dict, derived from get_settings().max_vars
```

Rules that matter:

- **`build_ir` is deterministic.** Same data in, byte-identical IR out. No clocks, no randomness, no
  set iteration order. Every number in the IR must come from `data`.
- **Binary variables only**, objective at most quadratic, constraint types `linear_eq`, `linear_le`,
  `linear_ge`, `one_hot`, `exactly_k`. Names match `^[A-Za-z][A-Za-z0-9_]{0,63}$`.
- **State your sense honestly.** Set `sense: "maximize"` if that is what it is; validation normalizes
  to minimize internally and keeps `original_sense`, and every reported number is re-negated back at
  the boundary. Do not pre-negate your own coefficients.
- **Fill `assumptions`** with everything you decided that the customer did not say ("distances assumed
  symmetric", "each site served by exactly one depot"). This is what a skeptical buyer reads first.
- **`decode` must be total.** It will be handed assignments from an infeasible sample and from a
  repaired one. Return the best domain reading you can plus validity flags (`valid_permutation`,
  `unassigned`, …); never raise.
- **`baseline` must be honest and cheap.** Respect `budget_s`. Return real assignments — postprocess
  re-audits them against every original constraint before it will swap them in, so a baseline that
  cheats is discarded with a warning, not trusted.
- **`render_explanation` gets no free numbers.** Only values present in `domain_solution`, `kpis` and
  `quality`. On the LLM path a numeral post-check compares every number token in the prose against the
  machine payload, and a miss discards the prose in favour of your renderer — so your renderer is the
  fallback that must always be right. Do not add a simulation caveat: the server appends it.
- **`size_estimate` may over-estimate but must not under-estimate.** It gates the size check at
  submit, against `QOPT_MAX_VARS`, before anything is queued; `compile_ir` re-checks the true
  compiled count (slack bits included) as the authoritative gate. An under-estimate would let a job
  through to fail one stage later, which is worse for the customer but never wrong — the compile
  gate still refuses it.
- **Do not put a size cap in your `data_model`.** Structural rules belong there — the minimum your
  model needs to mean anything, squareness, references that must resolve, positivity — and they are
  enforced forever. A maximum does not: `QOPT_MAX_VARS` already owns that number, and a second copy
  drifts from it. The five shipped templates each carried one (12 cities, 64 items, 64 nodes, 32
  assets, 400 task·slot pairs) and every one of them ended up smaller than the box could solve.
- **Derive `limits` rather than storing it.** Override the `limits` property, express your ceiling
  in your own units as a function of `get_settings().max_vars`, and merge `**super().limits`. That
  is what `GET /v1/templates` advertises, so deriving it keeps the advertised limit and the enforced
  limit the same number.

Reuse `app/templates/_common.py` for number formatting, name joining and the standard quality
sentences so your prose matches the other five.

## 4. The catalog example and the binding spec

`example_text` and `example_formulation` no longer feed the formulator prompt. `GET /v1/templates`
serves them as the copy-pasteable `example_request` (`example_text` as its `problem_text`,
`example_formulation["data"]` as its `data`), and `tests/test_templates.py` checks that the pair
validates and builds and that the text states every number in the data.

```python
example_formulation = {
    "kind": "depot",
    "data": copy.deepcopy(EXAMPLE_DATA),      # must validate against DepotData
    "assumptions": ["each site is served by exactly one depot"],
}
```

Keep `example_text` a realistic customer sentence with the numbers embedded in prose, and
`example_formulation.data` the exact extraction of those numbers. `demo_data()` is separate and is what
the offline tests and `scripts/demo.py` run on.

What teaches the formulation engine (FORMULATOR_V4) your template is its **binding spec**. The engine
reads an uploaded table: it binds your template's fields to the table's columns, or to figures quoted
from the customer's text, and the server builds `data` from those bindings with the same `build_data`
a hand-written column mapping uses. `app/llm/trace.py` reads a spec for every registered template at
import, so a template without one stops the app from starting. Add:

- **A `MAPPING_SPECS` entry** in `app/datasets/mapping.py`: one `BindingField` per field — `column` (a
  dataset column), `figure` (a number quoted from the text) or `count` (a whole number); whether it is
  required; the `build_data` key it feeds; `numeric` for a column that must hold numbers; and a
  one-line `meaning` the prompt shows. Set `secondary` if the template takes a second file. Add the
  `build_data` branch and the id to `MAPPABLE_TEMPLATES` — the module asserts both list the same
  templates.
- **A binding model** in `app/llm/trace.py`: a `DepotBindings` model with one optional field per spec
  field (`ColumnRef`, `Figure` or `Count`) and a `DepotBase` with `kind: Literal["depot"]`, added to
  the `Base` union and `_BASE_MODELS`. The module asserts at import that it matches the spec field for
  field, name and kind.
- **A `PATTERN_SUPPORT` entry** in `app/llm/trace.py` — `()` if the template carries no side
  constraints — and a one-line `KIND_SUMMARIES` entry in `app/llm/prompts.py`.

The prompt's `<templates>` catalogue is generated from these (`render_templates_catalogue()`), so there
is no prompt text to write.

Side constraints (`not_together`, `include`, `exclude`, `requires`, `at_least_k`, `at_most_k`,
`exactly_k`, `at_least_one`, `linear_le`, `linear_ge`, `pair_bonus`) are optional, and only make sense
for a template with one yes/no variable per row, as knapsack and portfolio have: every city of a tour
and every task of a schedule is always in the answer, and a max-cut node is always on one side or the
other, so tsp, scheduling and maxcut support none. To support them, list the patterns in
`PATTERN_SUPPORT`, give the lowering your variable naming and row names (`VAR_NAMES` and
`_row_names` in `app/llm/trace_lowering.py`), and add the kind to the ones whose `name` binding
names rows in `app/llm/trace_checks.py` (`_Checker.name_column`).

## 5. Register it

```python
# app/templates/registry.py
REGISTRY: dict[str, ProblemTemplate] = {
    "tsp": TspTemplate(), "knapsack": KnapsackTemplate(), "maxcut": MaxCutTemplate(),
    "portfolio": PortfolioTemplate(), "scheduling": SchedulingTemplate(),
    "depot": DepotTemplate(),
}
```

The module then asserts at import time that `template.id` equals its key, that
`template.data_model is TEMPLATE_DATA_MODELS[id]`, and that `template.sense` is the sense
`build_ir` actually states (checked by building the IR from your `demo_data()`). A mismatch is a
startup crash, by design.

`sense` is a customer-facing contract, not decoration: `POST /v1/jobs` reads the direction out of
the caller's `problem_text` and rejects the request with `422 OBJECTIVE_MISMATCH` when it is the
opposite of this value — before anything is queued. Declare the direction as the customer thinks of
it (`"maximize"` for a value-maximizing template), not the minimization `validate_ir` normalizes it
to.

You also owe the new shape an entry in `DATASET_SIGNATURES` (same module): the required top-level
keys that identify your dataset. They must not be a superset or subset of another template's — the
registry asserts every template has a signature, and `tests/test_sense.py` asserts the signatures
stay pairwise distinct, because `problem_type: "auto"` routes on shape alone.

Registration order is the order of the catalog listing and of the prompt's `<templates>` catalogue;
the per-kind tables of step 4 (`_BASE_MODELS`, `PATTERN_SUPPORT`, `KIND_SUMMARIES`) must follow it,
with `generic` last.

## 6. Open the API door

`app/api/schemas.py` has an import-time assertion that the public `ProblemType` literal matches the
registry exactly, so the app will refuse to start until you add the value:

```python
ProblemType = Literal["auto", "tsp", "knapsack", "portfolio", "maxcut", "scheduling", "depot", "generic"]
```

Nothing else in the API layer changes. The catalog, the `data` validator, the fast path, the dry run
and the size guard all read the registry.

## 7. Offline routing

`app/llm/offline.py` holds the deterministic keyword router — the demo-grade free-text path used when
no LLM is configured. Add a route with weighted patterns (3 for the type name itself, 2 for
distinctive keywords, 1 for overloaded ones; ties resolve by declaration order):

```python
("depot", [
    (re.compile(r"\bdepots?\b|\bp-median\b", re.I), 3),
    (re.compile(r"\bwarehouse(?:s)?\b|\bsiting\b", re.I), 2),
    (re.compile(r"\bcover(?:s|age|ing)?\b", re.I), 1),
]),
```

An extractor in `extract_data` is optional. With no branch of your own, routed text falls through to
`get_demo_data("depot")` with the assumption `"demo data used (offline mode)"` recorded — which is
correct behaviour, and is exactly what the router is for. Add a `_extract_depot` only if the numbers
are cheap to pull with a regex.

Whatever you do, keep it **byte-identical across runs**: `tests/test_offline.py` asserts that the same
text produces the same IR JSON, twice.

## 8. Tests

Two files, both required before the template ships.

**`tests/test_compiler_golden.py`** — the trust anchor. A tiny instance whose optimum you can compute
by hand or by brute force, compiled and solved by `dimod.ExactSolver`:

```python
def test_depot_golden():
    ir = validate_ir(DepotTemplate().build_ir(DepotData.model_validate(TINY_DATA)))
    cm = compile_timed(ir)                     # asserts the compile is under one second
    sample, energy = ground_state(cm)
    check_common(ir, cm, true_optimum=Fraction(...))   # energy*norm_scale + offset == true objective,
                                                       # norm_scale a power of two, ground state optimal
    assert DepotTemplate().decode(decode_assignments(cm, sample), TINY_DATA)["…"] == …
```

Keep it small enough (≤ 12 IR variables) that exhaustive enumeration is the oracle. The point is that
the QUBO is correct independently of any heuristic solver.

**`tests/test_templates.py`** — one block per template covering: `build_ir` validates and has the
expected variable and constraint counts; `decode` round-trips a hand-built assignment; `kpis` maths
checked against hand-computed numbers; `baseline` returns something feasible and sane on toy data;
`size_estimate` is not an under-estimate; the catalog metadata is present; the data model rejects
every STRUCTURALLY invalid payload (and does not reject a merely large one); and `limits` tracks
`QOPT_MAX_VARS` when the setting moves.

Then:

```bat
cd "C:\Users\MIMOS PROJECT\QOPT"
python -m pytest -q
python scripts\demo.py
```

`scripts/demo.py` loops the registry, so your template appears in the demo automatically — and
`0 of N` in that output is a release blocker. The full suite must be green offline, with no API key.

## 9. Document it

Add a section to `docs/TEMPLATES.md` following the existing shape: business framing (including where
it does *not* fit), the `data_schema` pasted from `GET /v1/templates/depot`, the example prompt, a
sample result **captured from a real run**, and a limits table. Never hand-write a sample payload —
run it and paste what came back.

---

## Definition of done

| | |
|---|---|
| `GET /v1/templates` lists it with schema, example and limits | |
| `POST /v1/jobs` with `problem_type: "depot"` + `data` solves end to end offline | |
| `POST /v1/formulate` returns the IR and a compile preview for it | |
| The prompt's `<templates>` catalogue lists it with its fields and patterns (registry order) | |
| The offline router reaches it from plain text | |
| `pytest -q` green with no `ANTHROPIC_API_KEY` set | |
| `python scripts\demo.py` prints it among the solved problems | |
| `docs/TEMPLATES.md` has its section with a captured result | |

## When not to add a template

If the shape is a one-off, use `problem_type: "generic"` and send the model directly — it gets the
same compiler, audit, baseline and certificate. Add a template when the *same* shape keeps coming
back and it deserves a domain decoder, real KPIs, a domain baseline and a repair strategy. That, and
not the maths, is what a template is for.
