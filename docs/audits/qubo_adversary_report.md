# QUBO adversary report — `app/compiler/` vs. QUBO_CORRECTNESS § 1 (T1/T2/T3)


> **Superseded on one point (2026-09-08): plans/tiers were removed.** This report is a dated
> record and its findings are kept verbatim. Since it was written, the tier table, `TierLimits`,
> `Settings.tier()`, `deps.tier_of()`, the `tenants.tier` column, `SolverBackend.tier_required`
> and the `tier_required` catalog field were deleted: every API key now gets every solver,
> template, the LLM path and the artifacts endpoint, and the only limits left are the
> deployment-wide guards in `docs/SPEC.md` § 8.3. Wherever this report verifies per-plan
> behaviour, read it as history, not as the current contract.

Author: qubo-adversary agent. Date: 2026-09-03. Target: `app/compiler/`.
**Revision 2** — re-run after compiler-builder's fix of QA-08 and QA-13 (model-level
`separation_certified = all_constraints_certified AND float_resolution_ok is True`; bounds rendered
rounded up via `nextafter`, `objective_granularity` rounded down). Nothing under `app/` was edited by
me; my suites were updated to assert the fixed behaviour and re-run on 300 fresh seeds.

Suites (all offline, fixed seeds, Python 3.10.8, no new dependencies):

| File | Tests | Runtime | What it pins down |
|---|---|---|---|
| `tests/test_compiler_fuzz.py` | 742 | 21.9 s | 420 seeded random IRs + **300 fresh post-fix seeds** → T1 / T2 / T3 / honesty against my own oracle; 20 named attacks from the mandate list; batch statistics |
| `tests/test_compiler_metamorphic.py` | 21 | 2.3 s | R1–R7 (const shift, ×λ, permutation, max↔min, vacuous no-op, duplicate constraint, `x + x ≤ 3` ≡ `2x ≤ 3`) on 60 seeded IRs each plus hand cases |
| `tests/test_compiler_differential.py` | 152 | 3.8 s | 150 seeded IRs → my own `QuadraticProgram` → `qiskit_optimization.converters.QuadraticProgramToQubo` argmin vs QOPT argmin vs brute force |
| **Total** | **915 passed, 0 failed** | **28.1 s** (`python -m pytest -q tests/test_compiler_fuzz.py tests/test_compiler_metamorphic.py tests/test_compiler_differential.py`) | |

## 0. Oracle and coefficient semantics (what "independent" means here)

* Every suite re-implements, inside the test file, the **declared** coefficient rule
  `snap(x) = Fraction(x).limit_denominator(10**6)` accepted only when `float(snapped) == x`, else the
  exact dyadic `Fraction(x)`. Nothing is imported from `app/compiler` except `compile_ir`, the
  `Settings`/`IR` types and the error class. `app/postprocess` is never imported. The compiler's
  `penalized_energy`, `evaluate_ir_objective`, `exact_polynomial` and its `verification` block are
  treated as vendor claims and re-derived.
* The generator emits **both** kinds of data: small-denominator rationals cast to float (so the snap
  rule is the identity: ints, k/10, k/100, k/4, k/8, k/3) **and** raw random doubles (non-snappable,
  to force the unscaled path). The oracle applies the declared rule to whatever it is given.
* T1 is checked two ways: (a) the BQM's float coefficients are read back **exactly** (`Fraction(float)`)
  and summed in ℚ — the only rounding left is the cast, so the bound is `float_cast_bound`; (b) dimod's
  own float evaluator, bounded by the compiler's claimed `energy_identity_tolerance` **and** by my own
  cast + summation bound `2(T+2)·u·Σ|c|·norm_scale`.
* T2 is checked by full enumeration of every slack group ≤ 12 bits (values ⊆ [0, U], every value
  hit) and, for wider groups, closed-form equality plus 64 constructive preimages of my own.
* T3 is checked by enumerating the shipped float BQM (all `2^N` states, `N ≤ 14`, and up to 17 in
  named attacks) and decoding **every** float ground state against a brute-force IR-space optimum.
* Post-fix additions: every instance whose model-level flag is true must also carry
  `float_resolution_ok is True`; when constraints are certified but resolution is unknown, a warning
  containing "could not be established" must be present; `float_cast_bound` is compared **strictly**
  (no rendering slack) because it is now rounded up.
* Penalties `M_c`, scales `d`, slack widths, vacuous/infeasible decisions and margins are recomputed
  from the declared rules (doc § 2 Phase 3–4 plus the builder's declared deviations) and compared
  to `penalty_report`; the only disagreement tolerated is the compiler decertifying *more* than my
  exact rules (float-margin decertification), and then a "float precision" warning must be present.

Batch statistics (fuzz, 420 instances): 64 `INFEASIBLE_CONSTRAINT` errors (every one confirmed
unsatisfiable by enumeration), 356 instances enumerated exhaustively on the float artifact, 59
proven-infeasible models (all reported `feasible_exists: false` + warning), 39 instances with an
uncertified constraint whose ground state was wrong (all reported `ground_state_optimal: false`), 1
float-margin decertification, 83 maximize instances, 86 with a `penalty_hint`.
Differential tally (150 instances): 142 compared, 1 QOPT `INFEASIBLE_CONSTRAINT` (confirmed),
7 infeasible models, 0 qiskit conversions skipped, 0 qiskit ground states infeasible, **0 disagreements**.
Fresh post-fix batch (seeds 3000-3299, never used before the fix): 62 `INFEASIBLE_CONSTRAINT`, 238
exhaustively enumerated, 173 model-certified (each one with `float_resolution_ok: True`), 65
uncertified, and 8 certified-but-provably-infeasible models (QA-21). Zero certified instances with a
float ground state decoding to a non-optimal IR point.

## 1. Findings table

Labels: **VERIFIED** (property held on my oracle), **FAILED** (counterexample), **NOT TESTED**.
Severity: HIGH = a theorem is broken on the supported surface; MEDIUM = a certificate/claim is
misleading; LOW = cosmetic / documentation.

| ID | Claim under attack | Label | Severity | Evidence (test) / numbers |
|---|---|---|---|---|
| QA-01 | **T1 faithfulness**: `energy·norm_scale + offset = P(b)` for every bitstring | VERIFIED | — | `test_fuzz_random_ir[*]`, all attacks. 420 instances × ~266 bitstrings (random + all-zeros + all-ones + every IR assignment with its exact residual slack). (a) exact read-back within `float_cast_bound` on 100 %; (b) dimod evaluator within `energy_identity_tolerance` on 100 %. `norm_scale` a power of two on 100 %; `offset` carried outside the BQM (BQM offset 0). See QA-13 for the rendering of the bound. |
| QA-02 | **T2 slack totality/surjectivity** | VERIFIED | — | every slack group in 420 + attack instances: weights equal my closed form `1,2,…,2^(m−1), U−(2^m−1)`; ≤ 12-bit groups enumerated (no value outside `[0,U]`, every value hit); a 31-bit group (`1234567890.5a + b ≤ 1234567891`, unscaled) checked by closed form + 64 constructive preimages; capped groups (`slack_max_bits=3`) have `upper = 7` and are uncertified. `VariableMap.encode/inverse` round-trips on every sampled value. |
| QA-03 | **T3 ground-state soundness** when feasible and `separation_certified` | VERIFIED (N ≤ 16) | — | 356 enumerated fuzz instances + 142 differential instances + attacks: **every** float ground state (exact float ties included) decodes to a feasible, IR-optimal assignment; un-scaled ground energy equals the optimum within tolerance. Exact ground states (exact ℚ energies over the near-min window) are IR-optimal on 100 % of instances where *my* rules certify every constraint. |
| QA-04 | `INFEASIBLE_CONSTRAINT` is raised only for truly unsatisfiable constraints, and whenever my rules predict it | VERIFIED | — | 64 + 1 errors, each named constraint unsatisfiable over the cube by enumeration; zero instances where my rules predicted an error and the compiler accepted, or vice versa. `min_lhs > B` details carry `min_lhs=-2, rhs=-3` for `-2a + 3b ≤ -3`. |
| QA-05 | Honesty of `feasible_exists`, `ground_state_optimal`, `exhaustive` | VERIFIED | — | 59 infeasible models → `feasible_exists: false` + "no assignment satisfies" warning; 39 uncertified wrong-ground-state instances → `ground_state_optimal: false` + warning; at N = 17 both are `None` and `exhaustive` is `False` (`test_attack_N16_boundary_exhaustive_and_N17_no_exhaustive`); the N = 17 all-even/odd-rhs subset-sum equality (`Σ 2xᵢ = 17`) is accepted with `feasible_exists: None` — honest (the certificate is conditional on feasibility per T3's statement); the N = 16 twin is detected. |
| QA-06 | `penalty_report` numbers (`M`, `method`, `scale_d`, `margin`, `slack_bits`, `separation_certified`) | VERIFIED | — | recomputed on every instance: `M = α(UB−LB+1)` from my own folded sign-sums, `M = snap(hint)·d²`, `d = lcm` of snapped denominators, `margin = M − rng` (None when unscaled), slack bits from my `U`. Exact agreement on 100 % except the sanctioned float-margin decertification (QA-15). |
| QA-07 | Determinism: identical BQM and byte-identical `penalty_report` | VERIFIED | — | `test_attack_determinism_byte_identical`: `bqm ==`, float dicts equal, `json.dumps(penalty_report)` identical, `to_summary_dict` identical, warnings identical, on 4 seeds; every golden-style compile pair in the metamorphic suite too. |
| **QA-08** | **T3 on the shipped float artifact at N > 16 with a non-decimal objective** while `separation_certified: true` | **VERIFIED (fixed)** - was FAILED in rev 1 | - | Fix confirmed. Same minimal IR (17 binaries, `x0: 1.0`, `x1: 1.0 + 2^-51`, `x2..x16: 2.0`, one `one_hot`): the two normalized coefficients still collapse to one float and the float ground-state set still decodes to objectives {1.0, 1.0000000000000004}, but the model now ships **`separation_certified: false`** with `float_resolution_ok: None`, `constraints_certified: true`, `optimality_tolerance: 6.55e-10` and a warning containing "could not be established". N = 16 twin unchanged (`float_resolution_ok: false`, `separation_certified: false`, `optimality_tolerance: 4.85e-10`). Across 420 + 300 fresh instances there is now **no** instance where the model-level flag is true and a float ground state decodes to a non-optimum. Tests: `test_attack_N17_non_decimal_objective_float_tie_certified` (asserts the fix) + `test_fuzz_fresh_seeds_float_artifact_T3[3000..3299]`. |
| QA-09a | `0.1/0.2/0.3` capacities snap and certify | VERIFIED | — | `scale_d = 10`, `snapped: true`, certified; `0.1 + 0.2 ≤ 0.3` feasible (`a=b=1` is an optimal point). ge-mirror identical. |
| QA-09b | `1/3` as a float | VERIFIED | — | `snap(1/3) == 1/3` (it **does** snap, as the builder declared), `d = 3`, certified, argmin `{b}`; the truly non-snappable `0.7234981723498172` is flagged (`scaled: false`, warning names `penalty_hint`), uncertified, and T1 holds on it. |
| QA-09c | Coefficients past `int_scale_cap` | VERIFIED | — | `1234567890.5a + b ≤ 1234567891` → `scale_d = 1`, uncertified, warning "exceeds the cap"; an **integer** coefficient 150 past a cap of 100 is also decertified (over-conservative, honest). |
| QA-09d | Slack width past `slack_max_bits` | VERIFIED (declared deviation judged, see QA-11) | — | `a + 20b ≤ 20`, cap 3 bits: `upper = 7`, 3 slack bits, uncertified + warning, `ground_state_optimal: false`; uncapped: 5 bits, optimal. |
| QA-09e | `penalty_hint` just below / at / above the certified minimum | VERIFIED | — | `min −a −b; a + b ≤ 1` (rng = 2, d = 1): hint 2 → margin 0, uncertified, warning "Raise penalty_hint to at least 3"; hint 3 → certified margin 1, optimal; hint 0.5 → **infeasible ground state** (`a=b=1`: −2 + 0.5 < −1), reported `ground_state_optimal: false`. Scaled units `0.1a + 0.1b ≤ 0.1` (d = 10): hint 0.02 → M = 2 uncertified (threshold 0.03 named), hint 0.03 → M = 3 certified. |
| QA-09f | `penalty_alpha` exactly 1 and below 1 | VERIFIED | — | α = 1: `M = 8.5`, margin exactly 1, certified, optimal. α = 0.999 rejected by `Settings` (ge=1); α = 0.5 injected past pydantic → `PRECONDITION_FAILED`. |
| QA-09g | All-negative objective (LB dominates) | VERIFIED | — | UB = 0, LB = −13 → `M = 14`; optimum −7.5 at `{c, d}` reproduced by the ground state. |
| QA-09h | Constant-only objective | VERIFIED | — | UB = LB = 0 → `M = 1`; `offset_exact = 5.25 + M·B² = 6.25`; ground state optimal; also with constant −1e6. |
| QA-09i | Equality with fractional rhs | VERIFIED | — | `a + b == 1.5` → `INFEASIBLE_CONSTRAINT` (constraint `frac`); reachable fractional rhs `0.5a + 0.5b == 0.5` and `1.5a + 1.5b == 1.5` compile and are optimal. |
| QA-09j | `linear_le` with `rhs = 2.5` floored | VERIFIED | — | `a + b + c ≤ 2.5` → `upper = 2`, optimum −2; ge-mirror identical. |
| QA-09k | `min_lhs > B` | VERIFIED | — | `-2a + 3b ≤ -3` → error with `min_lhs = -2, rhs = -3`; ge-mirror errors identically. |
| QA-09l | `U = 0` reached through `linear_le` | VERIFIED | — | `a + b ≤ 0` and `−a − b ≤ −2`: zero slack bits, pure equality, certified, optimal. |
| QA-09m | `linear_ge` mirror of every `linear_le` case | VERIFIED | — | every attack le has its ge mirror compiled: identical BQM, offset, report (type field aside); plus 40+ random le instances mirrored (`test_attack_ge_mirror_of_random_le_instances`). |
| QA-09n | Portfolio covariance 1e-6 .. 1e3 | VERIFIED for T1–T3 (see QA-12 for the warning) | — | 6 assets, `exactly_k = 2`, covariance entries 5e-7 .. 2500: certified, ground state optimal by brute force, `scale_d = 1`. |
| QA-09o | `N = 16` boundary / `N = 17` | VERIFIED | — | N = 16: `exhaustive: true`, basis `exhaustive`, my own 2^16 enumeration agrees. N = 17: `exhaustive: false`, `ground_state_optimal: None`, `feasible_exists: None`, basis `objective_granularity`; my 2^17 enumeration: ground state optimal. |
| QA-09p | Tier gate counts slack bits | VERIFIED | — | 2 IR vars + 4 slack bits = 6 > `max_vars = 5` → `ProblemTooLargeForTierError` with `n_binary_vars: 6`. |
| QA-09q | Infeasible caller witness | VERIFIED | — | `COMPILE_VERIFY_FAILED` (by design); a feasible witness → `witness_checked: true`, source `caller`. |
| QA-10 | Declared deviation: unscaled `linear_le` on rational residuals with integer slack | VERIFIED as flagged; **quality hazard quantified** | MEDIUM (quality, not truth) | `test_attack_unscaled_le_ground_state_prefers_infeasible_point`: `0.7234981723498172·a ≤ 0.5`, `min +a`. `U = floor(0.5 − 0) = 0` → no slack; penalty at the **feasible** point `a=0` is `M·0.25`, at the **infeasible** point `a=1` is `M·0.0499`. The ground state is infeasible. The compiler says so (`separation_certified: false`, `ground_state_optimal: false`, two warnings) — T3's precondition is not met, so no theorem is broken, but the layout is *anti-correlated* with feasibility, not merely weaker. In the fuzz batch this path produced most of the 39 wrong ground states. |
| QA-11 | Declared deviation: slack overflow keeps integer scaling and caps the range | VERIFIED as flagged | LOW | QA-09d numbers: the true optimum `a=b=0` (objective 0) carries penalty `M·13²`; the ground state is `b=1` (objective 1). Honest (`ground_state_optimal: false`). Reverting to rationals (the doc's text) would not have been better — see QA-10. |
| QA-12 | Dynamic-range warning (SPEC § 6.1-6 / § 13 "named stressor") | OBSERVATION | LOW | The diagnostic is computed on the **penalized** polynomial: with the budget `exactly_k` present every coefficient is dominated by `M ≈ 1.22e4`, the raw covariance range 5e9 collapses to a QUBO dynamic range of **1.5** and **no warning fires**; the same objective with no constraint trips it. Also: `5e-7` and `2.5e-6` need denominators > 1e6 and are **not** decimal-snapped (kept as exact dyadics `4722366482869645/2^73`) — harmless in the objective, but such a value in a constraint forces the unscaled path (QA-10). Neither affects T1–T3 (QA-09n certified and optimal). |
| QA-13 | `float_cast_bound` rendering | **VERIFIED (fixed)** - was OBSERVATION in rev 1 | - | The bound is now rendered rounded **up** (`nextafter`). Metamorphic seed 502: exact `eps_total*norm_scale = 169/(100*2^53) = 1.8762769116165145e-16`, reported `1.8762769116165147e-16` (one ulp above, >= exact); the all-terms-active bitstring's deviation equals the exact bound and is now `<=` the reported one. Both suites compare **strictly** against the reported bound with no slack and pass on all 915 tests. `energy_identity_tolerance` and `optimality_tolerance` are likewise rounded up, `objective_granularity` down - all conservative directions. |
| QA-14 | Builder's "2-decimal knapsack decertified at α = 1" limit | VERIFIED (limit confirmed and quantified) | LOW | 13/14 items (N = 25/26, d = 100): certified at α ∈ {1, 1.0000001, 1.5, 4} (margin 1.0 vs `2·tol = 0.0074`), dynamic-range warning 1.63e6 fires because of `M·d²`. 64 items (N = 78): α = 1 → constraint decertified (margin 1.0 ≤ 2·tol = 5.49); α = 1.5 → constraint certified (margin 787.5) but **`float_resolution_ok: false`** (2·tol = 8.24 > objective granularity 1) so the model is still uncertified. The summation bound `2(T+2)·u·Σ|c|` grows like `N²·M·d²` and is the sole reason: T1 evaluation errors observed in the suites are ~1e-16 objective units. Recommendation: a tighter (e.g. per-row active-term) bound or a direct float-resolution check on sampled feasible pairs would certify these honestly. |
| QA-15 | A `penalty_hint` on one constraint can decertify a sibling | VERIFIED honest | LOW (usability) | fuzz seed 1138: `c1` (`linear_ge`, d = 200, hint 242 → `M = 9.68e6`) inflates `norm_scale`; `tol = 0.649` > half the sibling one_hot's margin 1.0 → `c0` decertified with the consolidated "float precision" warning. My enumeration: the ground state was still optimal (bound pessimistic, decision honest). |
| QA-16 | Differential vs `QuadraticProgramToQubo` | VERIFIED | — | 142 instances (decimal data, both senses; maximize handed to qiskit *as* maximize): qiskit's decoded ground states and QOPT's decoded ground states are both subsets of my brute-force optimal set; objectives equal; qiskit's own objective at its argmin equals the IR objective (1e-9 rel.) for equality-only instances. Hand knapsack (opt −115 at `{a,b,c}`) and 3×3 assignment (opt 1.2) agree. |
| QA-17 | Metamorphic R1–R7 | VERIFIED | — | R1 (5 deltas × ≥ 40 IRs): BQM/report identical, `offset_exact` moves by exactly `snap(c+δ) − snap(c)`. R2 (λ ∈ {2, ½, 3, ¼, 10}): argmin sets preserved, `M' = α(λ·rng+1)`, feasible-layout energies scale by λ within cast bounds. R3: label-isomorphic float dicts, identical report/offset/bound on ≥ 40 permutations (+ reversed knapsack). R4: maximize(g) ≡ minimize(−g) bit-for-bit, ground state maximizes g, double negation identity, un-normalized maximize → `PRECONDITION_FAILED`. R5: four vacuous shapes (huge rhs, tiny ge rhs, terms folding to 0 ≤ 0 and 0 == 0) are no-ops with a `vacuous` entry `M = 0`. R6: duplicate group constraint adds exactly `M·dev²` on all `2^N` bitstrings (penalty doubles), argmin preserved; duplicate `linear_le` gets an identical second slack group and doubles on equal-slack layouts. R7: 7 term-folding pairs identical, objective folding `x+x`, `(x,y)+(y,x)`, `(z,z)` identical. |
| **QA-21** | Model-level `separation_certified: true` on a **provably infeasible** model | OBSERVATION | LOW (consumer trap, not a theorem) | Fresh seeds 3105, 3126, 3138, 3153, 3169, 3185, 3228, 3245 (8 of 300): every constraint certified, `float_resolution_ok: true` -> `separation_certified: true`, while `feasible_exists: false` and the "no assignment satisfies every constraint" warning is present. Minimal shape (seed 3105): 5 binaries, `exactly_k = 5` over all five **and** `one_hot` over `[v3, v0]` - mutually unsatisfiable. T3's precondition is "the IR has at least one feasible assignment", so certification is vacuously fine and the compile does say so; QUBO_CORRECTNESS section 3's certificate rule saves the customer only because it ANDs the feasibility audit. A consumer reading the model-level flag alone would emit `certificate: "optimal"` for a model with no feasible point. Recommendation (cheap): make the model-level flag `... AND feasible_exists is not False`. My fresh-seed test now asserts the honest property (flag true + infeasible => `feasible_exists: false` + warning) rather than the stronger one it first asserted - **the original assertion was mine to fix, not the compiler's**. |
| QA-18 | Exhaustive pass hard cap N ≤ 22, `verify_exhaustive_max > 22` | NOT TESTED | — | out of enumeration budget for my oracle; the cap is a memory guard, not a theorem. |
| QA-19 | Unscaled `linear_eq` (d past cap on an equality) beyond T1 | partially VERIFIED | — | exercised by the fuzz generator (`double` coefficients in `linear_eq`): T1 holds, constraint flagged; no targeted ground-state attack written (uncertified by construction). |
| QA-20 | `penalty_hint` on a vacuous constraint; labels with unusual characters in slack names | NOT TESTED | — | injectivity of `__slack_<label>_<bit>` argued in the source (`str(int)` has no underscore); not fuzzed. |

**Counts (revision 2):** VERIFIED 36 rows (QA-01…08, 09a–q, 10, 11, 13, 14, 15, 16, 17; QA-19 partial) ·
**FAILED 0** · OBSERVATION 2 (QA-12, QA-21) · NOT TESTED 2 (QA-18, QA-20).
Revision 1 counts were VERIFIED 34 · FAILED 1 (QA-08) · OBSERVATION 2 (QA-12, QA-13) · NOT TESTED 2.

## 2. FAILED entries

**None.** The single rev-1 FAILED (QA-08) is fixed and re-verified; its reproduction is kept below as
a regression witness.

```python
tiny = 2.0**-51
names = [f"x{i}" for i in range(17)]
ir = validate_ir(IR(problem_type="generic", variables=[Variable(name=n, meaning=n) for n in names],
    objective=Objective(linear=[LinearTerm(var=names[0], coef=1.0), LinearTerm(var=names[1], coef=1.0 + tiny)]
                               + [LinearTerm(var=names[i], coef=2.0) for i in range(2, 17)]),
    constraints=[Constraint(label="oh", type="one_hot", group=names)]))
cm = compile_ir(ir, settings=Settings(_env_file=None))
# before the fix: separation_certified True  (a float ground state decodes to 1.0000000000000004)
# after  the fix: separation_certified False, float_resolution_ok None,
#                 constraints_certified True, optimality_tolerance 6.55e-10,
#                 warning "... could not be established ..."
```

Test: `tests/test_compiler_fuzz.py::test_attack_N17_non_decimal_objective_float_tie_certified`.

## 3. Judgement of the declared deviations against the theorems

* *Objective snapped too* — consistent with the shared semantics; my oracle applies the same rule; no
  theorem affected (T1 is relative to the snapped polynomial).
* *`d` from coefficient denominators only; non-integer eq rhs → error; le rhs floored* — exact under the
  declared semantics (QA-09i/j verified, never rejects a satisfiable equality in 65 error cases).
  Usability note (not tested as a theorem): `x + y == 0.30000000000000004` (float arithmetic on the
  caller's side) is a hard `INFEASIBLE_CONSTRAINT` rather than a snap.
* *Slack overflow keeps scaling and caps the range* — QA-11: honest and no worse than the doc's text.
* *Separation-after-cast decertifies instead of raising* — QA-14/15: honest, pessimistic; the bound,
  not the artifact, is what fails at N = 78.
* *Proven-infeasible model is a warning, not an error* — QA-05: `feasible_exists: false` is always set
  when exhaustive; at N > 16 it is `None`, never `true` (honest, conditional certificate).
* *Exhaustive cap N ≤ 22* — NOT TESTED.

## 4. What I did not soften

Revision 1 carried a 2^-40 relative slack on `float_cast_bound`; the fix made it unnecessary and the
slack is **removed** - both suites now compare strictly against the reported bound. Every remaining
tolerance is either the compiler's own claim (`energy_identity_tolerance`) or my own rigorous
cast + summation bound `2(T+2)*u*sum|c|*norm_scale`.

One assertion of mine was genuinely too strong and was corrected, not softened: the first fresh-seed
test demanded `ground_state_optimal is True` whenever the model-level flag was true, which fails on
the 8 provably-infeasible-but-certified models of QA-21 - where `ground_state_optimal` is `None`
because T3's own precondition (a feasible assignment exists) does not hold. The test now asserts the
true property (certified + infeasible => `feasible_exists: false` + warning; certified + feasible =>
every float ground state is an exact IR optimum), which is strictly more informative than the
version that failed.
