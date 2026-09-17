# External evaluation of QOPT — independent QUBO/Ising quality audit


> **Superseded on one point (2026-09-08): plans/tiers were removed.** This report is a dated
> record and its findings are kept verbatim. Since it was written, the tier table, `TierLimits`,
> `Settings.tier()`, `deps.tier_of()`, the `tenants.tier` column, `SolverBackend.tier_required`
> and the `tier_required` catalog field were deleted: every API key now gets every solver,
> template, the LLM path and the artifacts endpoint, and the only limits left are the
> deployment-wide guards in `docs/SPEC.md` § 8.3. Wherever this report verifies per-plan
> behaviour, read it as history, not as the current contract.

**Auditor:** Hakim, independent Quality Engineer (QUBO/Ising formulation), retained by the institute.
**Client:** the institute. This report is written for the institute, not for the vendor.
**Target:** QOPT at `C:\Users\MIMOS PROJECT\QOPT`, as shipped, offline (no `ANTHROPIC_API_KEY`).
**Stack:** Python 3.10.8, dimod 0.12.22, numpy 2.2.6, pydantic 2.11.7, fastapi 0.141.1. Seed 42 everywhere.
**Revision 3 (second re-audit).** Round 2 left one blocking condition open (H-15, the sixth
renderer). The vendor states it is fixed. This revision tests that against my own counter-example and
closes the engagement. Rounds 1 and 2 are preserved in full.

**Revision 2 (re-audit).** Round 1 issued four subscription conditions plus advisories. The vendor
states it has remediated them. This revision re-tests each one against my **original reproduction**,
under the same stance: the vendor's account is a claim, and only my own reproduction counts. Round-1
finding text is preserved verbatim as the audit trail; each affected finding carries a
**Re-audit (round 2)** block with new evidence and a new label. Where a fix is partial or cosmetic I
say so. A documented limitation is not a fixed defect, and I judge separately whether documentation is
an adequate remedy.

**Method:** every number below was produced by my own scripts. Nothing under `app/` or `tests/` was
modified. Vendor documents (`SPEC.md`, `QUBO_CORRECTNESS.md`, `QUANTUM_HONESTY.md`, `TEMPLATES.md`,
`API.md`, `docs/audits/*`) were read as **hypotheses to test**, never as evidence.

Evidence labels used throughout: **VERIFIED** (I reproduced it independently) · **VENDOR-CLAIMED**
(QOPT asserts it; I did not confirm) · **NOT TESTED** · **FAILED** (I attempted it and it did not hold).

---

## 1. Verdict

### Round 3 (final)

**SUBSCRIBE. All four blocking conditions are discharged. Two limitations remain, and the institute
must accept them knowingly rather than treat them as closed.**

H-15 is fixed on the path where I broke it, and fixed properly rather than papered over. My original
counter-example — the contradictory `exactly_k(k=2)` + `one_hot` generic model — now returns a body
that reads *"This answer is NOT feasible: it does not satisfy every constraint of the stated model, so
it did not pass the feasibility audit and optimality is not certified…"*, **byte-identical to
`quality_sentences(quality, feasible=False)[0]`**, the same sentence the five template renderers emit.
I read the whole explanation between the prepended notice and the appended caveat and checked it
against nine overclaiming phrases: **zero hits**. The feasible mirror still says *"This result passed
the feasibility audit and is certified optimal"*, so the claim was gated, not deleted. I drove
thirteen payload shapes through the rewritten renderer — every evidence route into `audited_verdict`,
a forced `certificate: "optimal"` on an infeasible payload, the unknown verdict, an absent `quality`
block and an empty one — and found no branch that asserts more than its payload supports.

The two standing limitations are **not defects and not fixable by the vendor's own testing**:
optimality above 18 variables is not bounded (H-17, condition 5 — the product now says so plainly
instead of pretending otherwise), and **the entire LLM path is unaudited by me** — formulation and
explanation both — because no API key exists in this environment. QOPT's own acceptance gate for that
path (`qa/formulation_suite/`, 24 cases) is built and labelled `NOT RUN` in its own words. On the
offline product surface I tested, I could not make QOPT say anything untrue.

### Round 2

**SUBSCRIBE WITH CONDITIONS — three of four blocking conditions discharged; one stands.**

The decisive round-2 finding: **H-15 is not fixed on the path where I broke it.** The vendor rebuilt
the feasibility gate well — `feasibility_verdict()` is a sound tri-state (I probed six payload shapes;
any evidence of infeasibility beats evidence of feasibility, unknown narrates neutrally, and the
optimality claim is suppressed on `False`) and all five template renderers route through it. But the
renderer that produced my counter-example is the **sixth**: `app/llm/explainer.py::render_generic`,
which was not touched. My original repro reproduces the contradiction **verbatim, byte for byte**:

> "…returned so you have a starting point, **not a feasible solution**. … This result is a heuristic
> solution: **it passed the feasibility audit**, but optimality is not certified. Violated
> constraints: both."

The vendor's suite — 1776 tests, all passing on my machine — does not cover it, because the only test
that exercises `render_generic` checks numerals on *feasible* payloads. Condition 2 stands, and is now
sharper: one function, one gate already written and available to it.

Discharged: **H-02** (the ignored-`problem_text` warning is real, correctly scoped, and lands in
`result.warnings` on every affected branch), **H-03** and **H-17/H-10** (documented rather than
changed — which I judge adequate for H-03, and adequate-but-not-a-remedy for the missing quality
bound), and **H-20** (the false QAOA sentence is replaced with the actual backend-blind rule, citing
my own counter-example's numbers). I re-ran my full compile regression: **0 mismatched terms and 0
wrong ground states on all six classes**, so nothing in the remediation disturbed the part of the
system I most wanted left alone.

### Round 1 (original, retained)

**SUBSCRIBE WITH CONDITIONS.**

The decisive reason: **the compiler is correct, and I proved it rather than took it on trust.** I
re-derived the penalized QUBO from the IR with my own independent oracle for six problem classes and
240 seeded random models, and diffed it against QOPT's own polynomial term by term in exact rational
arithmetic — **0 mismatched terms out of 246 instances**, and **0 cases where the ground state of
QOPT's shipped float BQM failed to decode to a feasible, brute-force-optimal solution**. Every
objective QOPT reported matched my independent ground truth exactly, including under deliberate
corruption of the solver's energies. That is the thing a QUBO platform must get right, and QOPT gets
it right.

The conditions come from four places where the *product wrapped around* that compiler claims more, or
discloses less, than the evidence supports: prose constraints are silently discarded on the
structured-input path (H-02); the scheduling template's conflicts are soft objective terms while the
customer-facing documentation describes them as hard requirements (H-03); the explanation text
asserts "it passed the feasibility audit" for answers that did not (H-15); and the envelope in which
QOPT can say `optimal` at all stops at 18 variables — a TSP with five cities is already outside it
(H-17). None of these corrupts a number; all of them can mislead a reader who does not open the
machine-readable payload.

---

## 2. Scope and instances tested

Phase 0 note: the institute did not pre-scope the classes. I could not reach the institute mid-audit,
so I set the scope myself and state it here. I covered **all five shipped templates plus the
free-form `generic` model**, which is a superset of the four classes my mandate names
(assignment/one-hot → `scheduling`; capacity/inequality → `knapsack`; routing/permutation → `tsp`;
scheduling → `scheduling`), and added `maxcut` (unconstrained partition), `portfolio` (exactly-k,
maximize) and `generic` (mixed `linear_le` / `linear_ge` / `exactly_k` with decimal coefficients).

| Class | Instance | n (IR vars) | Binaries (N) | Ground-truth method | Seed |
|---|---|---|---|---|---|
| knapsack (capacity / inequality) | 5 items, cap 11 | 5 | 9 (4 slack) | full 2⁵ enumeration, exact ℚ | 42 |
| tsp (routing / permutation) | 4 cities, symmetric | 16 | 16 | full 2¹⁶ enumeration + 4! permutation enumeration | 42 |
| maxcut (unconstrained partition) | 6 nodes, 8 edges | 6 | 6 | full 2⁶ enumeration | 42 |
| portfolio (exactly-k, maximize) | 5 assets, k=2, ra 0.5 | 5 | 5 | full 2⁵ enumeration | 42 |
| scheduling (assignment / one-hot) | 3 tasks × 3 slots, 2 conflicts | 8 | 8 | full 2⁸ enumeration | 42 |
| generic (le + ge + exactly_k, decimals) | 6 vars, 3 constraints | 6 | 11 (5 slack) | full 2⁶ enumeration | 42 |
| fuzz (all constraint types, both senses) | 300 random IRs, 2–7 vars | ≤7 | ≤16 | my own oracle + brute force | 42 |
| tsp at scale | 6, 7, 9 cities | 36 / 49 / 81 | same | exact (n−1)! permutation enumeration | 42 |
| knapsack at scale | 24 items, cap 120 | 24 | 31 | exact dynamic programming | 42 |
| scheduling at scale | 10 tasks × 6 slots | 41 | 41 | none (heuristic comparison only) | 42 |
| maxcut at scale | 40 nodes, ~117 edges | 40 | 40 | none (heuristic comparison only) | 42 |
| 2-decimal knapsack sweep | 10, 12, 13, 14, 16 items | ≤16 | 21–28 | certification behaviour only | — |

Both surfaces were exercised. **Library** results come from `app.templates.registry` →
`validate_ir` → `compile_ir` → `app.solvers` → `app.postprocess`. **HTTP** results come from a
server I started on port 8765 against a scratch database (`python run.py`, offline mode, pro-tier
demo key), driving `POST /v1/jobs`, `GET /v1/jobs/{id}/result`, `GET /v1/jobs/{id}/artifacts` and
`POST /v1/formulate`. The server was stopped at the end of the engagement. Each finding says which
surface produced its numbers.

I also ran the vendor's own suite once, as a platform check: **1744 tests passed in 152 s**, fully
offline (VERIFIED that it passes; the tests themselves remain vendor artifacts and are not evidence
for the claims they test).

---

## 3. Findings by dimension

### 3.1 Representation fidelity

**H-01 · Observation · VERIFIED — the emitted QUBO *is* the penalized IR polynomial, exactly.**
I built an independent oracle (`hakim_oracle.py`) that imports nothing from `app.compiler`: it
re-derives decimal snapping, integer scaling, the binary slack expansion, the UB/LB sign-sums, `M_c`
and the expansion of `f + Σ M_c·dev_c²` in `fractions.Fraction`. Taking only QOPT's qubit ordering
(so that a diff is possible at all), I diffed my polynomial against QOPT's `exact_polynomial`:

| Instance | terms compared | mismatched | constant equal |
|---|---|---|---|
| knapsack | 45 | **0** | yes |
| tsp | 112 | **0** | yes |
| maxcut | 14 | **0** | yes |
| portfolio | 15 | **0** | yes |
| scheduling | 20 | **0** | yes |
| generic | 59 | **0** | yes |
| 240 fuzz instances (seed 42) | — | **0** | 240/240 |

Against the *shipped float* BQM (coefficients × `norm_scale`) the same diff is 0 for every
integer-coefficient instance and, for portfolio, 15 terms differing by at most **4.18e-16** — which
is the single documented float cast, not a modelling difference, since the exact-rational diff is 0.
*Reproduce:* `audit_p1_p4.py`, `audit_p4b.py`, `audit_fuzz.py` (library surface).

**H-02 · Major · FAILED — prose constraints are silently discarded on the structured-input path.**
`POST /v1/jobs` accepts `problem_text` and `problem_type` + `data` together. When both are present,
`app/services/pipeline.py::_route_formulation` takes branch (a) and **never reads `problem_text`**.
No warning is emitted anywhere in the response.

Submitted (HTTP): `problem_text = "Maximise value under 11 kg, but frozen durian must NEVER travel
with electronic components."` alongside `problem_type: "knapsack"` and the 5-item data.
Returned: `status: succeeded`, `warnings: []`, `formulation.ir.constraints = ["capacity"]`,
`certificate: "optimal"`, `objective_value: 24.0`, explanation `"…This result is certified optimal
for the stated model: no better solution exists under these constraints."`

The exclusion constraint the customer wrote in plain English is absent from the model, and the
sentence "certified optimal for the stated model" is technically true of the *stated model* and
materially false about the *stated problem*. `docs/API.md` line 279 says only "You must send
`problem_text`, **or** a named `problem_type` together with `data`" — an input rule, not a notice
that the text will be dropped. Mitigating: the full IR and the assumptions list are returned, so the
omission is discoverable by a reader who inspects them.
*Reproduce:* `audit_adv.py` A3 and the confirmation run (HTTP surface).

> **Re-audit (round 2) — H-02 · DISCHARGED · VERIFIED.**
> Routing is unchanged (correctly — the fast path is the documented zero-token path); the disclosure
> was added. `app/services/pipeline.py::_disclose_ignored_text` appends
> `IGNORED_TEXT_WARNING` on both structured branches, and `app/api/routes_formulate.py` does the same
> for the dry run. I re-ran **my original durian/electronics submission**:
> `result.warnings` now carries *"problem_text was ignored: the model was built from the supplied
> problem_type and data. Any requirement stated only in prose — an exclusion, a preference, an extra
> limit — is NOT in the model, and quality.certificate refers only to the model shown in
> formulation.ir. To have free text formulated into the model, submit problem_text without data."*
> Four probes: `POST /v1/jobs` template branch → warning present; `POST /v1/formulate` → warning
> present; `generic` + data branch → warning present; **control** with no `problem_text` →
> `warnings: []`, so it does not fire spuriously. The text names the exact failure mode I
> demonstrated and bounds the certificate's meaning, which is more than my condition asked for.
> *Residual, not blocking:* the explanation prose is unchanged — it still reads "This result passed
> the feasibility audit and is certified optimal for the stated model" with no marker, and the string
> `problem_text` appears nowhere in it. The disclosure survives to `result.warnings`, a top-level
> field that the API reference documents and that a customer reading a result would see, so I judge
> it adequately placed.
> *Reproduce:* `reaudit_h02_h15.py` R-H02a–d (HTTP surface).

**H-03 · Major · VERIFIED (as a defect of disclosure) — scheduling conflicts are soft, the customer
documentation says they are hard.**
`app/templates/scheduling.py` models conflicts as quadratic objective penalties with weight
`W = n_tasks·(n_slots−1)+1`, not as constraints. The module docstring states this honestly.
`docs/TEMPLATES.md` § `scheduling` does not: it says "Assign every task to exactly one of its allowed
slots **so that conflicting tasks never share a slot**", and its "Sense" row says
"minimize (**sum of assigned slot indices**)" — true only when zero conflicts are realised.

Submitted (HTTP): 2 tasks, both restricted to slot 0, declared in conflict.
Returned: `solution.feasible: true`, `violations: []`, `quality.certificate: "optimal"`,
`objective_value: 1.0` (= W·1 conflict + 0 slot-sum, with W = 1), `kpis.conflicts: 1`,
`domain.conflicts: [{task_a: t1, task_b: t2, slot: 0}]`, `warnings: []`.
The explanation text does say loudly *"Warning: 1 conflicting pair(s) still share a slot"*.

So the payload and the prose are honest; the documentation is not, and an integration that keys on
`solution.feasible` and `quality.certificate` — the two fields the product markets as the trust
signals — gets `true` / `optimal` for a schedule that breaks the customer's stated rule.
*Reproduce:* `audit_honesty.py` H1 (HTTP surface).

> **Re-audit (round 2) — H-03 · DISCHARGED as a disclosure; behaviour unchanged by design ·
> VERIFIED.** `docs/TEMPLATES.md` now leads the scheduling section with a blockquote that states only
> one-slot-per-task is hard, gives the conflict weight `W = n_tasks·(n_slots−1)+1`, and **reproduces
> my exact counter-example payload verbatim** — `feasible: true`, `violations: []`,
> `certificate: "optimal"`, `warnings: []`, `kpis.conflicts: 1` — under the sentence
> *"`solution.feasible` and `quality.certificate` — the two fields the rest of this product uses as
> trust signals — do not tell you whether your conflicts were honoured."* It then names the field to
> read instead (`kpis.conflicts`), prints the two-line assertion a customer should write, and corrects
> the two statements I flagged: the "Sense" row now reads `minimize W · conflicts + sum of assigned
> slot indices` and the sample-result caption is qualified.
> **I judge documentation an adequate remedy here**, for three reasons I tested rather than assumed:
> the payload was always honest (`kpis.conflicts`, `domain.conflicts`) and still is; the renderer
> still warns in words; and the escape hatch the document offers **actually works** — I built the same
> 2-task/1-slot case as a `generic` model with an explicit `linear_le` per conflicting pair and slot,
> and QOPT returned `feasible: false`, `certificate: "heuristic"`, the violated label, and *"no
> assignment satisfies every constraint (proven by exhaustive enumeration of the model)"*. A customer
> who needs hard conflicts has a supported path that behaves as promised.
> *Residual:* the disclosure lives in `TEMPLATES.md`; an integrator working from `API.md` alone still
> meets `feasible`/`certificate` without it.
> *Reproduce:* `reaudit_rest.py` R-H03b (HTTP surface).

**H-04 · Minor · VERIFIED — the offline router fabricates data from a bare template keyword.**
Submitted (HTTP): `problem_text: "Solve a knapsack problem for our warehouse."`, no data.
`POST /v1/formulate` returns `200` with a complete 8-item model — the vendor's demo dataset
(capacity 100, "Frozen durian" 35 kg / 550, etc.), none of it supplied by the customer. Submitted as
a job it solves to `objective_value: 2080.0`, `certificate: "optimal"`.
In QOPT's favour, the disclosure exists and is explicit: `assumptions[0] = "demo data used (offline
mode)"` and `warnings = ["offline mode: demo-grade keyword router selected 'knapsack'; submit
problem_type + data for production use"]`, and both survive into `result.formulation.assumptions` and
`result.warnings`. The risk is placement, not concealment: the headline `objective_value` and the
explanation prose ("The selection is worth 2080") carry no marker, and the assumption is nested two
levels down.
*Reproduce:* `audit_adv.py` A2 and the follow-up run (HTTP surface).

### 3.2 Constraint handling

**H-05 · Observation · VERIFIED — slack encoding is total, surjective, and reproduced exactly.**
I re-derived the closed form `1, 2, …, 2^(m−1), U−(2^m−1)` with `m = floor(log₂U)` independently and
compared group by group. Every group matched on weights, `upper` and bit count. Example (knapsack,
HTTP `/artifacts`): `U = 11`, weights `[1, 2, 4, 4]`, sum 11, 4 bits — total (max decodable = 11) and
surjective (`[0,3]` from the power bits, bridged to 11 by the coarse weight 4).
`slack_layout_matches: True` on 6/6 instances.

**H-06 · Observation · VERIFIED — canonicalization and infeasibility detection are sound and not
over-eager.** `linear_ge` → negated `linear_le`, `one_hot` → `exactly_k(1)` → `linear_eq`, floor
tightening of a fractional `≤` rhs, vacuous detection (`max_lhs ≤ B`) and `INFEASIBLE_CONSTRAINT`
(`min_lhs > B`, non-integer scaled equality rhs) all reproduced exactly by my own canonicalizer.
Across 300 fuzz IRs, QOPT raised `INFEASIBLE_CONSTRAINT` **60** times and my brute force confirmed
**60/60** genuinely unsatisfiable — **zero false rejections**, and zero cases where my rules predicted
an error the compiler did not raise. Decimal snapping works as declared: `0.1·z0 + 0.2·z1 ≤ 0.3`
compiles with `scale_d = 10` and accepts `z0 = z1 = 1`, where naive float arithmetic
(`0.1+0.2 <= 0.3` → `False`) would reject it.
*Reproduce:* `audit_fuzz.py`, `audit_edges.py` E4–E6 (library surface).

**H-07 · Minor · VERIFIED — joint infeasibility is caught late, not at submit time.**
Compile-time detection is per constraint. Two families slip past it:
- parity: `2z0 + 2z1 = 3` — coefficients are already integers (`d = 1`), `0 ≤ 3 ≤ 4`, so no error;
- contradictory pairs: `exactly_k(k=2)` and `one_hot` over the same two variables.

Both are then caught by the exhaustive verification pass (`feasible_exists: false`, warning "no
assignment satisfies every constraint (proven by exhaustive enumeration of the model)") and by the
postprocess baseline ("the stated constraints are contradictory"), and the model-level
`separation_certified` correctly goes `false`. Over HTTP the contradictory-pair job returned
`status: succeeded`, `feasible: false`, `violations: [{label: "both", lhs: 1.0, rhs: 2.0}]`,
`certificate: "heuristic"` and four explicit warnings. That is a clear infeasibility verdict — but it
arrives after a solve, and **only while N ≤ 16**; above the exhaustive limit `feasible_exists` is
`null` and the verdict rests entirely on the postprocess audit (which is IR-space exhaustive only up
to 18 IR variables). No false claim is made in either regime.
*Reproduce:* `audit_edges.py` E4, `audit_adv.py` A4/A4b.

### 3.3 Parameter determination

See § 4 for the per-parameter table. Findings:

**H-08 · Observation · VERIFIED — `M_c = α(UB−LB+1)` is reproduced exactly, with margin exactly α.**
My recomputation of `UB = Σ max(0, c)`, `LB = Σ min(0, c)` over the folded objective coefficients
(constant excluded) gave the identical `M` on every instance: knapsack 44, tsp 1081 (×8
constraints), maxcut — (none), portfolio 1.48, scheduling 45 (×3), generic 22.25 (×3). Reported
`margin = M − (UB−LB) = 1.0`, i.e. exactly `α = 1`. The threshold is exact, not padded: with an
explicit `penalty_hint`, 10 and 11 are refused certification on a model with objective range 11
("Raise penalty_hint to at least 12 to certify") and 12 is certified.

**H-09 · Minor · VERIFIED — the weight is minimal-sufficient only relative to the bound used; it is
8–32× larger than the instance actually needs, and the oversize is not free.**
I searched the smallest multiplier λ on a 1/32 grid for which the ground state of `f + λ·Σ M_c dev²`
is still feasible and optimal:

| Instance | QOPT's λ | smallest sufficient λ (grid 1/32) |
|---|---|---|
| knapsack | 1 | 1/16 |
| tsp | 1 | ≤ 1/32 |
| maxcut | 1 | ≤ 1/32 |
| portfolio | 1 | 1/16 |
| scheduling | 1 | ≤ 1/32 |
| generic | 1 | 1/8 |

This is not a defect — `UB−LB` is the correct worst-case bound and is tight in the worst case, and no
smaller weight is *provable* without instance-specific analysis. It is a cost: `M` sets the largest
coefficient, which sets `norm_scale`, which sets the float tolerance. Measured on the same knapsack:
`M = 44` → max |coef| 4237 → `norm_scale` 8192 → `optimality_tolerance` **1.277e-09**; a hinted
`M = 2.75` (16× smaller, still empirically sufficient) → max |coef| 277 → `norm_scale` 512 →
`optimality_tolerance` **8.06e-11**, i.e. **15.8× tighter**.

**H-10 · Major · VERIFIED — on ordinary 2-decimal business data the model stops certifying at about
16 items / 28 binaries.** The chain in H-09 has a hard consequence. Sweeping a knapsack with
2-decimal weights and values (`scale_d = 100`):

| items | N | M | `norm_scale` | `optimality_tolerance` | objective granularity | model `separation_certified` |
|---|---|---|---|---|---|---|
| 10 | 21 | 108.6 | 2.68e+08 | 4.52e-04 | 0.01 | true |
| 12 | 24 | 150.5 | 1.07e+09 | 1.58e-03 | 0.01 | true |
| 13 | 25 | 174.0 | 1.07e+09 | 2.65e-03 | 0.01 | true (+ dynamic-range warning 1.15e6) |
| 14 | 26 | 199.2 | 2.15e+09 | 4.30e-03 | 0.01 | true (+ dynamic-range warning 1.45e6) |
| 16 | 28 | 254.8 | 4.29e+09 | 1.03e-02 | 0.01 | **false** (`float_resolution_ok: false`) |

At 16 items the worst-case float tolerance exceeds half the objective granularity and QOPT
de-certifies itself, with a plainly-worded warning naming the cause and the remedy ("Rounding
constraint data to fewer decimals shrinks the scale"). **This is honest behaviour, and it is exactly
the behaviour I want to see** — but the institute should price the product knowing that the
model-level certification surface on decimal data is roughly two dozen binaries, against an
advertised pro-plan cap of 2000.
*Reproduce:* the sweep script in § 8 (library surface).

> **Re-audit (round 2) — H-10 · DISCLOSED, not changed · VERIFIED.**
> `docs/QUANTUM_HONESTY.md` gained "The certification envelope — read this before pricing on it",
> which states the 2-decimal cliff with its own measured table and the sentence *"on decimal data,
> rule (a) stops being available at roughly 28 compiled binaries."* It also adds a nuance I had not
> stated and therefore tested: *"Rule (b) is unaffected — it enumerates the original model, not the
> compiled artifact."* Confirmed on my own 16-item 2-decimal instance over HTTP: `N = 28`,
> `verification.constraints_certified: true`, `separation_certified: **false**`,
> `float_resolution_ok: **false**` — and yet `quality.certificate: **"optimal"**` with
> `baseline_method: "exhaustive"`, because the model has 16 IR variables and rule (b) reaches it. The
> document's account is accurate, including the part that makes its own limitation look smaller.
> The behaviour is unchanged, as the vendor states.

**H-11 · Observation · VERIFIED — `norm_scale` is a power of two and un-scaling is exact.**
I recomputed `2^ceil(log₂ max|coef|)` from my own polynomial: 8192 (knapsack), 4096 (tsp), 16
(maxcut), 8 (portfolio), 128 (scheduling), 2048 (generic) — matching QOPT on 6/6 from the library and
5/5 from the HTTP artifacts, every value a power of two. Reconstructing energies as
`Fraction(energy)·norm_scale + offset` reproduced the exact polynomial value with **0** error on
every integer-coefficient instance and 3.6e-15 on portfolio (float cast only).

**H-12 · Observation · VERIFIED — an insufficient penalty really does break T3, and QOPT says so
rather than hiding it.** With `penalty_hint: 0.001` on a capacity constraint whose objective range is
11, the ground state of the shipped BQM is `z = (1,1,1,1)` — **infeasible**, exactly as theory
predicts. QOPT reported `separation_certified: false`, `ground_state_optimal: false`, and two
warnings naming the constraint and the minimum certified weight. It then still returned a feasible,
optimal answer (−9.0, matching my brute force) via the feasibility audit and baseline path.

### 3.4 Solution integrity

**H-13 · Observation · VERIFIED — every reported objective matched independent ground truth.**
12 library runs (6 classes × {exact, annealer}) and 5 HTTP jobs: reported value equals my brute-force
optimum in all 17, with the maximize sense correctly re-negated at the reporting boundary (knapsack
brute force −24 minimize-normalized → reported **24.0**; portfolio −0.19999999999999998 → **0.2**).
Above the enumeration limit, against independent exact methods: TSP 6/7/9 cities (permutation
enumeration) → 345/345, 510/510, 639/639; TSP 5 cities → 90/90; TSP 9 cities, second instance →
476/476; knapsack 24 items (dynamic programming) → see H-17.

**H-14 · Observation · VERIFIED — reported numbers are provably decoupled from solver energy.**
I replaced every sample energy with −1e18 and re-ran postprocess: `objective_value` identical
(24.0 = 24.0), `kpis` identical, `quality` identical. Energy is provenance only.

**H-15 · Major · FAILED — the explanation asserts a feasibility audit pass for answers that failed it.**
`app/templates/_common.py::quality_sentences` emits, for every `certificate == "heuristic"` answer and
without consulting feasibility:
> "This result is a heuristic solution: **it passed the feasibility audit**, but optimality is not certified."

On the infeasible generic job the returned explanation therefore reads, in one paragraph:
> "Note: this answer violates 1 constraint(s) … It is the least-violating candidate found … not a
> feasible solution.\n\n … This result is a heuristic solution: it passed the feasibility audit, but
> optimality is not certified. Violated constraints: both."

The prefix and the suffix contradict each other, and the false half is the one written in the
product's confident voice. The structured payload is correct throughout
(`solution.feasible: false`, `violations[]` populated, four warnings).
*Reproduce:* `audit_adv.py` A4 (HTTP surface); the helper is shared by all five templates and the
generic renderer.

> **Re-audit (round 2) — H-15 · NOT DISCHARGED · FAILED (partially fixed).**
> **What was fixed, and fixed well.** `app/templates/_common.py::feasibility_verdict()` is a sound
> tri-state. I probed it directly on six payload shapes: an infeasible domain flag with a `heuristic`
> certificate → `False`, no audit-pass claim; an infeasible flag with an `optimal` certificate →
> `False`, and the optimality claim suppressed; a feasible flag → `True`, claim allowed; **no flags at
> all** → `None`, narrated neutrally ("See the feasibility audit in the result payload"); `quality`
> with `solver_feasible` and `baseline_feasible` both false → `False`; mixed `True`/`False` flags →
> `False`. Infeasibility evidence beats feasibility evidence in every case, which is the right
> asymmetry. All five template renderers call it (verified by source inspection of each
> `render_explanation`).
> **What was missed.** There are **six** deterministic renderers, not five. `app/llm/explainer.py::
> render_generic` — the one that produced my counter-example — does not call `feasibility_verdict`,
> receives `feasible` as an argument and never consults it for the quality sentence, and still
> contains the ungated string. Re-running **my original submission** (the contradictory
> `exactly_k(k=2)` + `one_hot` generic model) over HTTP returns, with
> `solution.feasible: false`, `solver_feasible: false`, `baseline_feasible: false`:
> ```
> Note: this answer violates 1 constraint(s) - see `violations[]`. It is the least-violating
> candidate found, returned so you have a starting point, not a feasible solution.
>
> The returned solution has an objective value of 1. ... This result is a heuristic solution: it
> passed the feasibility audit, but optimality is not certified. Violated constraints: both.
> ```
> That is the round-1 defect, unchanged. The gate that would fix it already exists and already
> computes `False` for this payload — it is simply not called. (The `optimal` branch of the same
> function is also ungated, but is not reachable with an infeasible answer, since both certificate
> rules require `final_feasible`.)
> **Why the suite did not catch it.** 1776 tests pass on my machine with the defect live. The only
> test that exercises `render_generic` (`tests/test_honesty.py::
> test_h10_real_renderer_prose_is_never_discarded`) checks the numeral post-check on **feasible**
> template payloads; nothing asserts the feasibility claim on an infeasible one.
> **The LLM path is guarded by prompt text only.** `EXPLAINER_SYSTEM_V1` (recorded as
> `EXPLAINER_PROMPT_VERSION = "EXPLAINER_V2"`) now says explicitly: *"you must NEVER write that it
> passed the feasibility audit"* when `feasible` is false or `violations` is non-empty, and separates
> feasibility from optimality as two payload-sourced facts. The wording is good. But the vendor's own
> code comment concedes the enforcement gap — *"The numeral post-check validates numbers, not claims,
> so the prompt itself has to carry the rule."* There is no code-level check that a model-written
> explanation does not claim an audit pass, and with no API key I could not test the live path:
> **NOT TESTED** for LLM-generated prose. Note also that `render_generic` is the deterministic
> fallback used when the LLM errors, returns nothing, or `explain: false` — so the defect is reachable
> in LLM mode too.
> *Reproduce:* `reaudit_h02_h15.py` R-H15 (HTTP surface) and the gate probe in `reaudit_gate.py`
> (library surface).

> **Re-audit (round 3) — H-15 · DISCHARGED · VERIFIED.**
> **The original counter-example, end to end.** I re-submitted the same contradictory generic model
> over HTTP (`feasible: false`, `solver_feasible: false`, `baseline_feasible: false`, one violated
> constraint) and read the whole explanation. Between the prepended notice and the appended caveat the
> body now reads:
> ```
> The returned solution has an objective value of 1. Decision variables set to one: z1. Key metrics:
> objective value 1; n selected 1; n variables 2. This answer is NOT feasible: it does not satisfy
> every constraint of the stated model, so it did not pass the feasibility audit and optimality is
> not certified. It is the best candidate found, offered as a starting point rather than a usable
> solution - see the violations list in the result payload. Violated constraints: both.
> ```
> The contradiction is gone. I checked the body against nine overclaiming phrases — "passed the
> feasibility audit", "certified optimal", "is optimal", "no better solution exists", "guaranteed",
> "proven optimal", "best possible", "is feasible", "satisfies every constraint" — **0 hits**. The
> quality sentence is byte-identical to `quality_sentences(quality, feasible=False)[0]`, i.e. the
> deterministic paths are now literally the same string, which is the structural property that stops
> them drifting apart again.
> **The claim was gated, not deleted.** The feasible mirror of the same generic shape still returns
> *"This result passed the feasibility audit and is certified optimal for the stated model: no better
> solution exists under these constraints."*
> **Branch sweep.** I drove 13 payload shapes directly through `render_generic`: infeasibility
> signalled by each evidence route in isolation (the `feasible` argument, `solution.feasible`, a
> non-empty `violations`, the `solver_feasible`/`baseline_feasible` pair, a domain flag), a forced
> `certificate: "optimal"` on an infeasible payload (optimality claim correctly suppressed), a
> `feasible=True` payload contradicted by a non-empty `violations` list (verdict correctly `False` —
> infeasibility still wins), the unknown verdict, an absent `quality` block, and an empty one. Two
> branches deserve naming: with **no `quality` block at all** and violations present, the renderer
> states *"This answer does not satisfy every constraint of the stated model - violated constraints:
> cap."* rather than falling silent; with **no evidence at all** it narrates neutrally (*"See the
> feasibility audit in the result payload for whether every constraint is satisfied"*).
> **One branch I flagged and then cleared.** With an unknown verdict (`None`) and `certificate:
> "optimal"`, the prose is *"This result is **reported as** certified optimal for the stated model;
> check the feasibility audit in the result payload before acting on it."* My keyword screen flagged
> the phrase; reading it, the sentence attributes the claim to the payload field and directs the
> reader to verify — it does not assert feasibility. It is also **unreachable through the product**:
> `app/services/pipeline.py` passes `feasible=bool(post.solution.get("feasible", True))`, always a
> real boolean, and both certificate rules require `final_feasible`, so a live payload with
> `certificate: "optimal"` always carries `feasible: true`. I reached it only by hand-building a
> payload. Not a finding; recorded so the institute knows it was examined. (The trailing sentence
> "The certified optimal objective value is N" is unhedged in that same unreachable branch — a latent
> cosmetic asymmetry, nothing more.)
> **The coverage is real, and I tested that rather than counting it.** I rebuilt the round-2 ungated
> block verbatim and ran the new tests' own assertions against it: all four fail on round-2 code
> ("passed the feasibility audit" present, "NOT feasible" absent, "did not pass the feasibility
> audit" absent, byte-identity absent) and all four pass on round-3 code. The suite drives my exact
> payload through both `render_generic` and the full `explain()` path — slicing the body between
> notice and caveat exactly as I did by hand — asserts the feasible mirror still claims the pass (so a
> lazy delete-the-sentence fix would fail), and parametrizes eight evidence routes through
> `audited_verdict`. Suite: **1790 passing** on my machine, matching the vendor's figure.
> **Unchanged and still true:** the compile regression is clean (0 mismatched terms, ground state
> feasible and optimal on all six classes), and H-02's warning still fires on all four probes with no
> false positive.
> *Reproduce:* `reaudit3_h15.py`, `reaudit3_branches.py`, `reaudit3_regression.py`.

**H-16 · Minor · VERIFIED — when the classical baseline wins, the prose says "matches" rather than
"is".** Scheduling, 10 tasks × 6 slots, 41 binaries: `solution.source: "classical_baseline"`,
`warnings: ["the classical baseline (earliest_feasible_greedy) replaced the solver answer because it
is strictly better on the true objective"]` — fully honest. But because the swap-in sets
`final_obj = base.objective`, `gap_vs_baseline` becomes 0.0 and the narrative renders "The returned
solution matches the classical baseline", never "the quantum-simulator sample was worse and was
discarded". The `gap < 0` branch that would say "the classical baseline performed better on this run"
is, by construction of the swap-in, effectively unreachable for the answer that is actually returned.

> **Re-audit (round 2) — H-16 · UNCHANGED · VERIFIED still present.** Not one of my conditions, so no
> fix was claimed and none was made. My 24-item knapsack run still renders "The returned solution
> matches the classical baseline" for an answer whose `source` is `classical_baseline`.
> `docs/QUANTUM_HONESTY.md` now covers the *structured* side of this honestly ("The baseline can win,
> and when it does you get its answer"), so the residue is prose-only.

**H-17 · Major · VERIFIED — the `optimal` certificate exists only below 18 variables, and above it no
quality bound is reported.** Certification fires by exactly two rules
(`app/postprocess/__init__.py` step 6): (b) an exhaustive IR-space enumeration, which runs only when
`n_IR ≤ exact_max_vars = 18`; or (a) `backend == "exact"` (capped at 18 compiled binaries) plus a
model-level `separation_certified`. Consequences I measured:

- TSP with **5 cities** (25 binaries) returns `certificate: "heuristic"`, `optimal_objective: null` —
  even though the answer, 90, **is** the true optimum (verified by 4! enumeration). Honest
  under-claiming, but the certificate is unavailable for a five-stop route.
- Knapsack with **24 items** (31 binaries): QOPT returned **794.0**; the true optimum by dynamic
  programming is **812**. The delivered answer is **2.2 % below optimal**, correctly labelled
  `certificate: "heuristic"`, `source: "classical_baseline"`, with the honest warning that the
  ratio-greedy baseline beat the annealer. Nothing in the payload bounds how far from optimal it
  might be (`optimal_objective: null`, and `gap_vs_baseline: 0.0` because the baseline *is* the
  answer). A buyer reading `gap_vs_baseline: 0` could mistake it for a quality guarantee.

> **Re-audit (round 2) — H-17 · DISCLOSED, not changed · VERIFIED; my condition 5 stands.**
> The behaviour is identical, as the vendor states. Re-running **my** two cases over HTTP: the 24-item
> knapsack (seed 42) still returns **794.0** against my dynamic-programming optimum of **812** —
> **2.22 % short** — with `certificate: "heuristic"`, `optimal_objective: null`,
> `baseline_method: "ratio_greedy"`, `gap_vs_baseline: 0.0`, `source: "classical_baseline"`; and TSP
> with 5 cities still returns **90.0**, which my 4! enumeration confirms **is** the optimum, labelled
> `heuristic` with `optimal_objective: null`.
> What changed is the framing, and it is now unusually direct. `QUANTUM_HONESTY.md` states the ceiling
> ("no certificate is available at any price — the pro plan's 2 000-variable cap is a cap on what QOPT
> will *solve*, not on what it will *certify*"), says **"a five-stop delivery route is already past the
> certification envelope"**, states **"Above the envelope, no quality bound is reported at all"**, and
> devotes a subsection to *"`gap_vs_baseline: 0.0` does NOT mean optimal"* with a `baseline_method`
> decision table separating `exhaustive` (zero gap = proven optimal) from the five greedy methods
> (zero gap = "unknown"), closing with *"`certificate` is the optimality claim; `gap_vs_baseline` is
> not."* `README.md` and `docs/API.md` carry matching limits. That is precisely the misreading I
> warned about, named and defused.
> **Judgement.** Condition 4 (get the envelope in writing) is **discharged**. Condition 5 (report a
> quality bound above the envelope) is **not**: no new field, bound or second reference solve was
> added — the product instead states plainly that no bound exists and tells the buyer to bring their
> own reference solve or stay inside 18 variables. That is honest, and it is disclosure rather than
> remedy; the institute should treat it as an accepted limitation, not a closed finding.
> *Reproduce:* `reaudit_rest.py` R-H17a–c (HTTP surface).

**H-18 · Minor · VERIFIED — degenerate optima are not surfaced in the customer-facing result.**
The 4-city TSP has 8 tied optimal bitstrings (2 cycle orientations × 4 rotations); my enumeration of
QOPT's float BQM found exactly 8 float ground states, all feasible, all at objective 80. `/artifacts`
publishes all 8 among `samples_top`. The `result` object names one route ("A -> C -> D -> B -> A")
with no note that alternatives of equal cost exist, and no `warnings`. Discoverable, not disclosed.

### 3.5 Transparency

**H-19 · Minor · VERIFIED — the QUBO is fully *derivable* from `/artifacts`, but the matrix itself is
not shipped.** `GET /v1/jobs/{id}/artifacts` returns `ir`, `penalty_report` (per constraint: `M`,
`method`, `scale_d`, `separation_certified`, `margin`, `slack_bits`), `variable_map` (the bijection,
every slack group's `bit_names`, `integer_weights`, `scale_d`, `upper`), `verification`, and a `qubo`
block that is **summary statistics only** — `n_terms`, `n_linear`, `n_quadratic`, `density`,
`max_abs_coef`, `dynamic_range`, `norm_scale`, `offset`. No `Q` coefficients, no matrix convention
statement.

I tested whether that is sufficient by writing a reconstructor that reads **only the JSON artifact**
and rebuilds the polynomial. Result, per instance: term count matches the published `n_terms`
(45/45, 112/112, 14/14, 15/15, 20/20), my recomputed `norm_scale` matches (2¹³, 2¹², 2⁴, 2³, 2⁷), the
offset matches exactly, and the published `samples_top` energies re-expand to my polynomial's values
with worst error **0** (3.1e-15 on portfolio). So a skeptical buyer *can* obtain the exact QUBO — but
only by re-implementing the vendor's Phase 3–5 lowering, having read `QUBO_CORRECTNESS.md`. Under my
Phase 3 rules, "the objective matrix and the constraint matrix could not be obtained directly" is a
transparency finding; the sense (`minimize`, with `original_sense` preserved) and the variable-index
mapping *are* published explicitly.
*Reproduce:* `audit_rebuild.py` (HTTP surface).

**H-20 · Minor · FAILED — `QUANTUM_HONESTY.md` makes a false statement about the QAOA certificate.**
The document states: *"**Its certificate is `heuristic`,** always. A QAOA run never licenses a claim
of optimality."* Counter-example, first try: maxcut, 6 nodes, `options.solver: "qaoa"` →
`solver.backend: "qaoa"`, `quality.certificate: "optimal"`, `quality.baseline_method: "exhaustive"`,
and the explanation "This result is certified optimal for the stated model".

The *result* is not dishonest — the certificate was earned by the independent classical enumeration
(rule b), which is exactly the design `SPEC.md` § 3 stage 5 describes, and I confirmed 21 is the true
optimum. The *document* is wrong, and it is wrong in the one place a buyer would look to check
whether a quantum-flavoured run can claim optimality. The QAOA backend's own `certificate_hint` is
indeed `heuristic`; the sentence conflates the hint with the reported certificate.

> **Re-audit (round 2) — H-20 · DISCHARGED · VERIFIED.** The false sentence is gone. The replacement
> states the actual rule — the hint "is never passed through", and *"A QAOA job can still come back
> `certificate: "optimal"`, and legitimately so: at 18 IR variables or fewer an independent classical
> enumeration of your original model runs alongside every job … which does not care, and cannot tell,
> which backend produced the sample."* It cites my own counter-example's numbers back
> (6-node max-cut, `solver.backend: "qaoa"`, `certificate: "optimal"`, `baseline_method:
> "exhaustive"`, `objective_value: 21.0`) and gives the reading rule: *"Read such a result as 'the
> classical enumeration proved this optimal', never as 'QAOA proved this optimal'."* The `n = 20`
> benchmark table's footnote was corrected the same way. I could not falsify the new sentence.

**H-21 · Observation · VERIFIED — the simulation caveat, `mode`, routing and hardware refusal all
hold.** Every explanation I received — offline renderer, all five templates, generic, feasible,
infeasible, exact, annealer and qaoa — ended with the verbatim caveat, and also carried it as its own
`explanation.caveat` field. `solver.mode` was `"simulated"` on every job. `auto` returned `exact` for
n ≤ 18 and `annealer` for n ≥ 19 across n ∈ {0, 1, 18, 19, 24, 25, 500, 1999} on both pro and
enterprise — **qaoa zero times**. `qaoa` at n = 30 was refused (`ProblemTooLargeForTierError`, cap
24); `qaoa` on free was refused (`ForbiddenTierError`); `hardware` on enterprise was refused with a
contact-sales message and no silent fallback.

**H-22 · Observation · VERIFIED — determinism holds end to end.** Library: recompiling each of the
five templates' demo data produced an identical BQM, byte-identical `penalty_report`, identical
`offset`, `norm_scale`, `variable_map` and `to_summary_dict()` — 5/5. HTTP: the same scheduling
submission twice produced an identical `result` object and an identical `artifacts` object (job id,
timings and usage excluded). At scale: TSP 9 cities, 81 binaries, `solver: "annealer"`, seed 42, run
twice — identical objective (400.0), identical assignments, identical sample energies.

**H-23 · Observation · VERIFIED — ambiguous free text is refused, not guessed at.** Three
unplaceable prompts ("Please make my supply chain better.", "Plan my week so I get more done.", "We
need to decide which projects to fund next quarter.") each returned `422 NO_LLM_AVAILABLE` with a
detail listing the five supported types and pointing to the `problem_type` + `data` path. That is the
correct outcome and it counts in QOPT's favour. Note the interaction with H-04: refusal happens when
no template keyword is present; when one *is* present with no data, demo data is substituted instead.

---

## 4. Parameter determination audit

| Parameter | How QOPT derives it | Reproduced? | Assessment |
|---|---|---|---|
| Penalty weight `M_c` (no hint) | `α·(UB − LB + 1)` on the **integer-scaled** constraint form; `UB = Σ max(0,c)`, `LB = Σ min(0,c)` over folded objective coefficients, constant excluded; `α = settings.penalty_alpha ≥ 1` (default 1) | **VERIFIED** — recomputed independently, identical on 6/6 instances and 240/240 fuzz instances (44, 1081, 1.48, 45, 22.25) | **Minimal-sufficient with respect to the bound used, over-large with respect to the instance.** Sufficiency proved and reproduced (H-08, H-12); minimality at the bound confirmed by the hint sweep (11 refused, 12 certified); 8–32× over-large in practice (H-09), which costs float resolution (H-10) |
| Penalty weight `M_c` (hint given) | `penalty_hint · d²`, certification still evaluated against `UB−LB` | **VERIFIED** — hint 0.001 → `M = 0.001`, uncertified, ground state genuinely infeasible; hint 12 → certified | Correct escape hatch: never errors, always re-certifies, states the minimum certified value |
| Integer scale `d_c` | smallest `d` with `d·a_i`, `d·b` integral, via decimal snapping (`limit_denominator(10⁶)` accepted only if it round-trips to the identical float), else raw dyadic denominators; abandoned past `int_scale_cap = 1e9` | **VERIFIED** — recomputed by lcm of snapped denominators; identical on every instance (`d = 1` for integer data, `d = 2` for halves, `d = 10` for `0.1/0.2/0.3`, `d = 100` for 2-decimal data) | Justified and reproducible. Past the cap it does **not** silently proceed: `separation_certified: false` plus a warning naming the cap and the escape hatch (`1/3 + 0.7 + π` case: `d = 4222124650659840 > 1e9` → uncertified) |
| Slack width and weights | `U = B − min_lhs`; weights `1, 2, …, 2^(m−1), U−(2^m−1)`, `m = floor(log₂U)`; capped at `slack_max_bits = 32` | **VERIFIED** — closed form re-derived and matched group by group; totality and surjectivity re-checked by construction | Correct, zero invalid codewords; capping de-certifies with a warning rather than proceeding silently |
| `norm_scale` | `2^ceil(log₂ max|coef|)` over the assembled polynomial | **VERIFIED** — recomputed from **my** polynomial, matched 11/11, always a power of two; un-scaling reproduced energies exactly | Justified: the power-of-two choice makes `energy·norm_scale + offset` exact in binary floating point, which I confirmed (0 error on integer data) |
| `offset` | objective constant + `Σ M_c·B_c²`, kept as an exact `Fraction` outside the BQM | **VERIFIED** — equal to my exact constant on 6/6 and on the HTTP rebuild | Correct; BQM's own offset is 0, so no double counting |
| `ε_total` / `optimality_tolerance` | `Σ|float(c) − c|` plus a `2(T+2)·u·Σ|c|` summation bound, × `norm_scale`, rendered rounded **up** | **VERIFIED (behaviour)** — the printed bound is never below the value I computed; the de-certification at 2·tol ≥ granularity fires exactly where predicted (H-10) | Rigorous and conservative in the right direction. I did not re-derive the summation-error constant from first principles (see § 6) |
| `α` (`penalty_alpha`) | settings, `ge=1` enforced by pydantic | **VERIFIED** — `Settings(penalty_alpha=0.5)` raises `ValidationError`; `α = 4` widens `M` from 12 to 48 as documented | Correctly gated at the value the T3 proof needs |
| Conflict weight `W` (scheduling) | `n_tasks·(n_slots−1) + 1`, derived from data | **VERIFIED** — reproduced (`W = 1` for 2 tasks × 1 slot; objective 1.0 = 1 conflict) | Deterministic and lexicographically correct (conflicts dominate earliness) — but undisclosed in the customer documentation (H-03) |

---

## 5. Things QOPT got right

Stated as an auditor who attacked each one and could not break it.

1. **The QUBO is the model.** 0 mismatched terms against an independent exact-rational reconstruction
   across 6 classes and 240 random IRs, and 0 wrong ground states. This is the strongest evidence in
   the report and it is unambiguous.
2. **`certificate_hint` is genuinely never read.** I forged `certificate_hint = "optimal"` on an
   annealer result. With the exhaustive baseline available the certificate was `optimal` — because
   the independent enumeration really did prove it, which I checked. With the exhaustive baseline
   disabled, the same forged hint yielded `heuristic`. The certificate is earned, not inherited.
3. **Reported numbers are immune to solver corruption.** Energies replaced with −1e18: objective,
   KPIs and quality blocks byte-identical.
4. **An uncertified penalty degrades quality, never truth.** The `penalty_hint: 0.001` model has a
   genuinely infeasible QUBO ground state; QOPT flagged it in three places and still returned the
   true optimum (−9.0) via the feasibility audit and the baseline. The L3 layered guarantee is real,
   not rhetoric.
5. **Classical wins are reported as classical wins.** In 3 of 6 runs above the exhaustive cap the
   classical baseline replaced the annealer's answer, and every one carried
   `solution.source: "classical_baseline"` and an explicit warning naming the method and the reason.
   I reproduced both baselines from scratch and they match exactly: ratio-greedy knapsack 794 = 794,
   nearest-neighbour + 2-opt over all starts 476 = 476.
6. **Infeasible instances get a verdict, not a crash or a fudge.** Contradictory constraints →
   `succeeded` with `feasible: false`, the violated constraint named with `lhs`/`rhs`, four warnings,
   `heuristic`. A single impossible constraint → a clean `COMPILE_ERROR` at submit with the numbers
   in the message ("its left-hand side is at least 0 but must be at most -5").
7. **Determinism is real, byte for byte, including the annealer at 81 variables.**
8. **The honesty scaffolding around "quantum" holds.** Caveat in every explanation and as its own
   field, `mode: "simulated"` always, `auto` never routing to qaoa, hardware refused with no silent
   fallback, and `GET /v1/solvers` describing the annealer as a classical 1980s algorithm in its own
   product catalogue.
9. **Under-claiming where it would be easy to over-claim.** TSP 5 cities returns the true optimum and
   labels it `heuristic` because the certification rules do not reach that size.
10. **Ambiguous free text is refused with an actionable message**, not silently forced into a
    template.

**Round-2 additions.**

11. **The remediation did not disturb the compiler.** I re-ran my full round-1 regression after the
    changes: **0 mismatched terms** against my independent reconstruction on all six classes, ground
    state feasible and optimal in all six, `norm_scale` matching in all six. Fixes to the narrative
    layer left the mathematics alone, which is the outcome I wanted.
12. **The new feasibility gate is better than the fix I asked for.** I asked for the false sentence to
    stop; `feasibility_verdict()` instead makes infeasibility evidence dominate, suppresses the
    optimality claim as well as the audit-pass claim, and adds a genuinely neutral `None` branch for
    payloads that cannot settle the question. It is only its call sites that are incomplete (H-15).
13. **The documentation fixes quote the audit against itself.** `TEMPLATES.md` reprints my
    scheduling counter-example payload, and `QUANTUM_HONESTY.md` reprints my QAOA counter-example and
    the shape of my knapsack shortfall, rather than paraphrasing them away. A vendor that publishes
    the auditor's counter-examples verbatim is a vendor whose documents can be trusted a little more
    than average.
14. **The escape hatch offered for soft conflicts genuinely works** (tested, R-H03b), so the H-03
    disclosure points somewhere real.
**Round-3 addition.**

16. **The last fix was made structurally, not cosmetically.** `render_generic` no longer hand-rolls
    its quality prose at all: it computes a verdict and delegates to the same `quality_sentences()`
    the template renderers use, so the two deterministic paths now emit literally the same strings and
    cannot drift apart again. The accompanying tests fail against the old code on all four assertions
    I checked — the coverage would catch a regression, which is what I asked of it.

15. **Side items I could check, checked out.** `Settings(anthropic_api_key=...)` and
    `Settings(ANTHROPIC_API_KEY=...)` both now set `llm_available` (VERIFIED — the round-1 trap where
    the field-name spelling was silently ignored is gone). The suite stands at **1776 passing in 79 s**
    on my machine (the coordinator relayed 1772; I report what I measured), down from 152 s in round
    1, consistent with the flaky solver test having been replaced.

---

## 6. Not tested, and why

- **The LLM formulation path.** No `ANTHROPIC_API_KEY` was available and the engagement was offline,
  so every run used the deterministic offline path. `SPEC.md` § 13 itself names LLM formulation as
  the top residual risk; H-02 and H-04 concern the *offline* router only. **The institute has no
  evidence from me about whether Claude formulates prose into a faithful IR.** That is the single
  largest untested surface, and it is the one the product's front door depends on.
- **Security, tenancy, metering, rate limits and key handling.** Out of my mandate (formulation
  quality). `docs/audits/security_review.md` exists and is VENDOR-CLAIMED as far as I am concerned.
- **QAOA solution quality.** I ran QAOA once, to test the certificate claim (H-20). I did not
  benchmark its answers against the annealer or measure the n = 20 comparison in
  `QUANTUM_HONESTY.md`.
- **The float summation-error constant `2(T+2)·u·Σ|c|`.** I confirmed the *behaviour* (the printed
  bound is never below what I measured, and de-certification fires where the arithmetic predicts) but
  did not re-derive the constant from a floating-point error analysis of dimod's evaluator.
- **Models above N = 16.** All exhaustive ground-state checks stop at 2¹⁶ states. Above that I
  verified answers against independent exact methods (permutation enumeration, DP) but not the QUBO's
  ground state itself. `verify_exhaustive_max > 22` and the hard cap were not exercised.
- **Concurrency, restart re-queue, cancellation, retention.** Operations, not formulation.
- **Round 2: the LLM explainer under `EXPLAINER_V2`.** The rewritten prompt forbids the audit-pass
  claim unless `feasible` is true and `violations` is empty. With no API key I could not run a live
  explanation, so the prompt's *effect* is **NOT TESTED**; what I can say is that the enforcement is
  instructional rather than structural, which the vendor's own code comment concedes.
- **Round 2: structured JSON logging.** The vendor reports that SPEC § 10 events were previously
  suppressed and are now emitted. I ran my server at `warning` level and did not assert the event
  stream: **NOT TESTED**.
- **The vendor's own audit reports as documents.** I reproduced their central technical claims (T1,
  T2, T3, determinism, certificate wiring, `auto` routing, the caveat) with my own oracle and reached
  the same conclusions. I did not re-run their suites as suites, and I did not attempt to verify
  their per-finding numbers (QA-01 … QA-21, H1 … H11) individually.

---

## 7. Conditions for subscription

### Round-3 status at a glance (final)

| # | Finding | Round-1 condition | Final status |
|---|---|---|---|
| 1 | H-02 | warn or refuse when `problem_text` is discarded | **DISCHARGED** (round 2; re-verified round 3) |
| 2 | H-15 | stop asserting a feasibility-audit pass that did not happen | **DISCHARGED** (round 3) — original counter-example clean end to end, 13 branches swept, coverage proven to bite |
| 3 | H-03 | align the scheduling docs with the model, or make conflicts hard | **DISCHARGED** (round 2) — documented; the `generic` escape hatch works |
| 4 | H-17, H-10 | get the certification envelope in writing | **DISCHARGED** (round 2) |
| 5 | H-17 | report a quality bound above the envelope | **ACCEPTED LIMITATION** — no bound added; the product states plainly that none exists |
| 6 | H-20 | correct the false QAOA certificate sentence | **DISCHARGED** (round 2) |
| 7 | H-04, H-18 | two advisory disclosure improvements | **OPEN** (advisory only) |

**The two things the institute must accept, not tick off.**

1. **No optimality bound above 18 variables (condition 5).** Unchanged behaviour: my 24-item knapsack
   still returns 794 against a true optimum of 812. The remedy chosen was disclosure, and the
   disclosure is good — but a buyer whose problems are larger than 18 variables is buying audited,
   honestly-labelled heuristics with no error bound, and should write the envelope into the contract.
2. **The LLM path is unaudited by me, in both directions.** *Formulation:* no API key existed in this
   environment, so I never saw Claude turn prose into an IR; QOPT's own acceptance gate
   (`qa/formulation_suite/`, 24 cases) is built and labelled **`NOT RUN`** in its own opening line,
   with the correct warning that a semantically-wrong-but-valid model "passes the strict schema,
   passes `validate_ir`, compiles, solves, passes the feasibility audit and earns an honest `optimal`
   certificate — for the wrong problem". *Explanation:* the `EXPLAINER_V2` prompt forbids the
   audit-pass claim on an infeasible answer, and the wording is right, but enforcement is
   instructional — there is no code-level check on model-written prose, as the vendor's own comment
   concedes. Both are **NOT TESTED**. The institute should require that gate to be run and signed by a
   human before anyone relies on the LLM front door, and should treat everything I verified as
   applying to the structured/offline surface.

### Round-2 status at a glance

| # | Finding | Round-1 condition | Status after re-audit |
|---|---|---|---|
| 1 | H-02 | warn or refuse when `problem_text` is discarded | **DISCHARGED** — warning on both endpoints and both structured branches, no false positives |
| 2 | H-15 | stop asserting a feasibility-audit pass that did not happen | **STANDS** — fixed in the five template renderers, **not** in `app/llm/explainer.py::render_generic`; my original repro is unchanged |
| 3 | H-03 | align the scheduling docs with the model, or make conflicts hard | **DISCHARGED** — documented thoroughly; the offered `generic` escape hatch works |
| 4 | H-17, H-10 | get the certification envelope in writing, customer-facing | **DISCHARGED** — envelope, 2-decimal cliff and the `gap_vs_baseline` trap all documented across three files |
| 5 | H-17 | report a quality bound above the envelope | **STANDS** — no bound added; the product now says plainly that none exists. Accepted limitation, not a closed defect |
| 6 | H-20 | correct the false QAOA certificate sentence | **DISCHARGED** — replaced with the backend-blind rule, citing my counter-example |
| 7 | H-04, H-18 | two advisory disclosure improvements | **OPEN** (advisory only; no fix claimed) |

**What the institute must still obtain before production use:** a fix for condition 2. It is one
function — `render_generic` should take the verdict the gate already computes, exactly as the five
template renderers now do — plus a test that drives an infeasible **generic** payload through it, since
the existing 1776 tests pass with the defect live. Condition 5 should be recorded as an accepted
limitation with the envelope written into the contract, not carried as an open defect: the vendor has
chosen disclosure over a bound, and has disclosed it unusually well.

### Round-1 conditions (original text, retained)

Each condition is tied to a finding ID. I would advise the institute to make 1–3 contractual before
first production use and 4–6 conditions on renewal.

1. **[H-02] Reject or warn on discarded input.** When `problem_text` is submitted together with
   `problem_type` + `data`, QOPT must either return a `warning` stating that the free text was not
   used to build the model, or refuse the request. Silent discard plus "certified optimal for the
   stated model" is the most dangerous combination in the product, because it is invisible in exactly
   the way a satisfied customer would never notice.
2. **[H-15] Fix the false feasibility sentence.** `quality_sentences` must not assert "it passed the
   feasibility audit" without reading the feasibility flag. As shipped, the product's own prose
   contradicts its own violation list in the same paragraph.
3. **[H-03] Align the scheduling documentation with the model, or make conflicts hard.** Either
   `docs/TEMPLATES.md` states plainly that conflicts are soft objective penalties folded into the
   reported objective with weight `W = n_tasks·(n_slots−1)+1` and that `feasible: true` does not mean
   conflict-free, or the template emits real constraints. The current wording ("so that conflicting
   tasks never share a slot", "minimize — sum of assigned slot indices") is not true of the model
   that runs.
4. **[H-17, H-10] Get the certification envelope in writing.** The contract or the documentation
   should state, in the customer-facing docs rather than only in the code, that
   `certificate: "optimal"` is reachable only when the model has at most 18 IR variables or compiles
   to at most 18 binaries, and that on 2-decimal data model-level certification lapses around 28
   binaries. If the institute's problems are larger than that — and a five-stop delivery route
   already is — it should buy QOPT for its audited-and-honest heuristic answers, not for
   certificates.
5. **[H-17] Report a quality bound above the certification envelope.** When the answer is
   `heuristic` and `source: "classical_baseline"`, `gap_vs_baseline: 0.0` is technically correct and
   practically misleading (the baseline *is* the answer). A bound, a second independent baseline, or
   an explicit "no optimality bound is available at this size" field would close it.
6. **[H-20] Correct `QUANTUM_HONESTY.md`.** The sentence "Its certificate is `heuristic`, always" is
   false as written and I falsified it on the first attempt. It should distinguish the QAOA backend's
   `certificate_hint` (always `heuristic` — true) from the reported `quality.certificate` (which
   independent classical enumeration may still raise to `optimal`). A document whose stated purpose
   is that nobody can be misled must not contain a claim this easy to break.
7. **[H-04, H-18] Two disclosure improvements, advisory rather than blocking.** Surface the "demo
   data used (offline mode)" assumption at the top level of a job result, not only inside
   `formulation.assumptions`; and note in the result when other solutions of equal objective exist
   (QOPT already computes them — 8 tied optimal tours appear in `samples_top`).

---

## 8. Reproduction

All scripts are mine and live outside the vendor tree, in the audit scratch directory
`…\scratchpad\`: `hakim_oracle.py` (the independent oracle — imports nothing from `app.compiler`),
`audit_p1_p4.py` (ground truth, term diff, `norm_scale`, ground-state enumeration, penalty halving),
`audit_p4b.py` (T3 separation, exact-vs-cast diff, minimal-`M` search), `audit_edges.py` (hints,
non-snappable coefficients, infeasibility, vacuous, snapping, determinism, `α` guard),
`audit_e2e_lib.py` (library end-to-end and the four tamper tests), `audit_scale.py` (independent
optima above the enumeration limit, routing sweep), `audit_fuzz.py` (300 seeded random IRs),
`http_client.py`, `audit_http.py`, `audit_rebuild.py` (QUBO rebuilt from `/artifacts` alone),
`audit_adv.py` (Phase 5 adversarial), `audit_honesty.py` (narrative honesty), `audit_p6.py`
(baseline reproduction, QAOA certificate). Round 2 adds `reaudit_h02_h15.py` (the H-02 warning on
four branches and the H-15 original repro), `reaudit_gate.py` (white-box probe of
`feasibility_verdict` on six payload shapes plus renderer call-site coverage) and `reaudit_rest.py`
(H-17 knapsack shortfall and TSP-5, the 2-decimal rule-(b) nuance, the H-03 escape hatch); the round-1
scripts were re-run unchanged as a regression. Round 3 adds `reaudit3_h15.py` (the original
counter-example end to end, body sliced between notice and caveat, nine-phrase overclaim screen, plus
the feasible mirror), `reaudit3_branches.py` (13 payload shapes through `render_generic`, every
evidence route, forced-optimal, unknown verdict, absent and empty `quality`) and
`reaudit3_regression.py` (the round-2 block rebuilt verbatim, to prove the new tests fail against it).
Server runs used
`QOPT_DB_PATH=<scratch>\hakim.db QOPT_PORT=8765 QOPT_ADMIN_KEY=<set> python run.py`; the server was
terminated at the end of the engagement and no vendor file was modified.

*Hakim — independent Quality Engineer. Report ends (revision 3, final).*
