# QUBO Correctness Algorithm (compiler design, v1.1)

Design for `app/compiler/` (SPEC § 6.1) with one goal: **the QUBO emitted by this backend is always
correct** — and "always" is made precise, proven where provable, machine-checked per instance where
proof depends on the data, and certified in the output where it cannot be guaranteed.

**This document is the normative compiler design.** SPEC § 6.1 (v1.1) has been rewritten to
incorporate the two amendments in § 8 below; on any residual conflict with SPEC.md, this document
wins (per the external design audit, whose fractional-coefficient counterexample broke the original
SPEC § 6.1 text but not this algorithm).

---

## 1. What "correct" means (the three theorems the compiler must satisfy)

Let `I` be a validated, sense-normalized IR (post `validate_ir`) with binary variables
`x ∈ {0,1}^n`, optionally bounded-integer variables (v1.1, § Phase 1b — expanded to binaries by an
exact affine substitution before anything below runs, so `x` may be read as the atoms throughout),
objective `f(x)`, and constraints `c ∈ C` with violation functions `v_c(x)`
(`v_c(x) = 0` iff satisfied). The compiler produces
`(Q, offset, norm_scale, M_c per constraint, VariableMap)` over qubits
`b ∈ {0,1}^N` (`N = n + integer bits + slack bits`). Define the penalized polynomial

```
P(b) = f(x(b)) + Σ_c M_c · dev_c(b)²        where dev_c is c's (scaled) deviation incl. slack
```

**T1 — Faithfulness (unconditional).** For *every* bitstring `b`:
`energy_Q(b) · norm_scale + offset = P(b)` — exactly in rational arithmetic, and within a
per-instance certified bound `ε_total` after the single float cast. The QUBO *is* the penalized
polynomial; there is no approximation step anywhere in lowering.

**T2 — Slack totality (unconditional).** Every slack bitstring decodes to an in-range slack value
(zero invalid codewords) and every in-range integer value has at least one preimage (surjectivity).
So no qubit configuration is "meaningless" and no feasible point is unreachable.

**T3 — Ground-state soundness (conditional, certified per instance).** If the IR has at least one
feasible assignment and every constraint's *separation precondition* holds (§ 4), then every ground
state of `Q` decodes to an optimal feasible solution of `I`, and its un-scaled energy equals the
true optimal objective.

Proof of T3 given T1/T2 and separation `M_c · (min nonzero dev_c)² > UB − LB` for all `c`:
for feasible `b`, `E(b) = f(x(b)) ≤ UB`; for infeasible `b`,
`E(b) ≥ f(x(b)) + M_c·dev² ≥ LB + M_c·dev² > LB + (UB − LB) = UB`. Penalties are nonnegative and
independent, so one violated constraint suffices. Hence `min over infeasible > max needed over
feasible ≥ min over feasible`, and the argmin lies in the feasible set, where energy ≡ objective. ∎

T3's precondition is *data-dependent* (it needs a lower bound on the smallest nonzero deviation).
The algorithm below **manufactures** that precondition by integer scaling wherever possible and
**certifies** per constraint whether it holds (`separation_certified: true|false` in
`penalty_report`) — never assumes it.

---

## 2. The compile algorithm, phase by phase

All arithmetic in phases 1–6 is exact (`fractions.Fraction`). Every finite float is a dyadic
rational, so the conversion in phase 1 is lossless; rounding happens exactly once, in phase 6,
and its error is measured, not estimated.

### Phase 0 — Preconditions (defense in depth)
Assert `sense == "minimize"` and `lint_ir(ir) == []` even though the pipeline already ran
`validate_ir`. A compiler must not trust its caller.

### Phase 1 — Exact rationalization
Convert every objective coefficient, constraint coefficient, `rhs`, `k`, and `penalty_hint` to
`Fraction(float_value)` (exact). Fold pathological-but-legal IR shapes deterministically first:
- duplicate linear terms on the same var → summed — **in the objective AND in every constraint's
  `terms` list** (folding is defined for every term list; a constraint `2x ≤ 3` written as
  `x + x ≤ 3` compiles identically to `2x ≤ 3`);
- quadratic `(a,b)` and `(b,a)` → one canonical `(min,max)` entry, coefficients summed;
- quadratic self-pairs `(a,a)` → folded into linear (`x² = x` on binaries);
- exact-zero coefficients dropped.

Duplicate names inside a `one_hot`/`exactly_k` `group` are **not** folded: they encode an
ambiguous/unsatisfiable cardinality (`one_hot` over `[x, x]` means `2x = 1`) and are rejected
upstream by lint (`DUPLICATE_GROUP_MEMBER`), so they never reach the compiler; Phase 0's lint
re-check enforces this here too.

### Phase 1b — Bounded integers: fixed-point substitution (v1.1)

A **bounded integer variable** `y` is declared as `{name, meaning, lower, upper, bits}` and expanded
into `k = bits` binaries:

```
y = lower + resolution · Σ_{j<k} 2^j b_j        resolution = (upper − lower) / (2^k − 1)
```

Every IR variable is mapped to an **`AffineForm`** over the compiled *atoms* — a binary `x` at atom
`i` to `(0, {i: 1})`, a bounded integer to `(lower, {bit_j: resolution·2^j})` — and every objective
term and constraint term is substituted through it *before* anything else in the compiler runs. A
quadratic function of an affine function of binaries is still a QUBO, so **no other machinery
changes**: Phases 3–7 see an ordinary binary quadratic model. Products expand with `b² = b`, which
reproduces the pre-1.1 behaviour exactly on an all-binary model (`x·x` folds into linear, `x·y`
becomes one quadratic entry), so an IR with no bounded integers compiles to a byte-identical
artifact.

**A-1 Bounds are structural, never a penalty.** `Σ_j 2^j b_j` ranges over exactly `[0, 2^k − 1]` —
no invalid codeword, no gap — so every bitstring decodes to a value in `[lower, upper]`, and both
ends are attained (all-zero bits → `lower`, all-one bits → `upper`). There is nothing for a penalty
term to enforce. The compiler emits **no penalty for a bound** and says so explicitly: one row per
bounded integer in `penalty_report` with `M = 0`, `method: "encoding"` and a `note` reading *"bounds
enforced structurally by the fixed-point encoding … no penalty term — do not add one"*. V2b asserts
the two ends decode correctly on every compile.

**A-2 Resolution is reported, and a coarse grid warns.** `verification.integer_variables` carries
`{variable, lower, upper, bits, levels, resolution, integral_grid, coarse, penalty_terms}` per
declaration. `resolution > 1` (`coarse`) means whole units of the declared range are unreachable, so
the discrete optimum may miss the continuous one — a warning names the variable, the number of
reachable amounts and the gap, and points at the bit width. A second warning fires when the grid is
non-integral (`2^k − 1` does not divide the span) on integer bounds, where the only whole numbers
reachable are the two bounds themselves. Neither is an error: the bit width is the customer's
choice, and both facts change what "optimal" means, so they are said out loud rather than hidden.

**A-3 The audit is on decoded amounts.** `VariableMap.inverse` returns `assignments` (binaries),
`amounts` (bounded integers, exact `Fraction`) and `values` (both). Postprocess evaluates the
objective and **every original constraint on `values`**, so the feasibility audit re-checks
`x₁ + x₂ + x₃ = 56` — the constraint the customer stated — and not the bit-level model it was
compiled into. `solution.domain.amounts` carries the decided quantities, `solution.checks` lists
every constraint with the left-hand side the answer achieves in the customer's own units, and the
classical baseline enumerates the same amounts from the IR declarations rather than from anything
the compiler produced. This closes the gap that hand-expansion outside QOPT leaves open: with the
bits submitted directly, the audit can only re-check the bits.

**A-4 Size.** Each declared bit is a compiled binary variable, so `len(variables) + Σ bits` is
checked against `MAX_VARIABLES` by lint (`TOO_MANY_EXPANDED_VARIABLES`) and the compiled total
against `QOPT_MAX_VARS` by the usual gate. Per-variable `bits ∈ [1, QOPT_MAX_INTEGER_BITS]`
(16). A bounded integer inside a `one_hot` / `exactly_k` group is rejected by lint
(`INTEGER_VAR_IN_GROUP`): cardinality over a quantity has no reading.

### Phase 2 — Variable mapping
Ordered bijection in three blocks: binary IR variable `i` ↔ qubit `i` in declaration order, then
each bounded integer's bits (`__int_<name>_<bit>`), then slack qubits per constraint
(`__slack_<label>_<bit>`). The IR name pattern `^[A-Za-z]…` cannot produce a leading underscore, so
collision with user variables is impossible by construction, and the two generated prefixes differ
so they cannot collide with each other. Blocks 1 and 2 are the **atoms** — the free binaries the
model is really defined over. `VariableMap` records the bijection, every slack group
`{label, bit_names, integer_weights, scale_d}`, every integer group
`{name, bit_names, lower, upper}`, and is the single inverse used by decode (property-tested
round-trip).

### Phase 3 — Constraint canonicalization (all constraints become integer equalities)
1. `linear_ge` → negate terms and rhs → `linear_le`.
2. `one_hot` → `exactly_k` with `k = 1`; `exactly_k` → `linear_eq` with unit coefficients,
   `rhs = k`. (Already integers: scale `d = 1`.)
3. **Integer scaling** (per remaining `linear_eq` / `linear_le`): find the smallest integer `d`
   such that `d·a_i` and `d·b` are all integers.
   - Try **decimal snapping** first: `Fraction(coef).limit_denominator(snap_max_denom)` accepted
     if the snapped rational round-trips to the identical float (snapping only *recognizes* that
     `0.1` meant 1/10). Failing that, the float is re-read at the decimal precision binary64
     carries faithfully (`sys.float_info.dig` = 15 significant digits, C `DBL_DIG`) and the same
     test is applied to that reading, accepted only when it lands on a terminating decimal on the
     grid — this recognizes that `4.2700000000000005` (a pandas / `json.dumps` round trip of 4.27)
     meant 427/100, and can alter a value by at most half a unit in the 15th significant digit,
     i.e. by representation noise a float literal cannot carry anyway. A value whose faithful
     reading is itself (`0.1234567` needs a denominator of 10^7) is left untouched and fails
     snapping honestly. Business data typed as decimals always snaps; `d = lcm(denominators)`
     stays small. Templates that fold data before emitting an IR (maxcut node sums, portfolio
     `λ·cov` products) accumulate in the denoted rationals and cast once, so the emitted IR float
     is the nearest double of the exact decimal rather than a float-arithmetic neighbour of it.
   - If snapping fails, the raw dyadic denominators give an exact `d = 2^e`, but may explode.
     If `d`, any scaled `|integer| > int_scale_cap`, or the implied slack width `> slack_max_bits`:
     **do not scale**. Compile continues with `d = 1` on raw rationals, the constraint is marked
     `separation_certified: false`, and a warning names the constraint and the `penalty_hint`
     escape hatch. (§ 5-L2 explains why this is still safe end-to-end.)
4. Scaled-integer tightening and infeasibility detection (`A = d·a`, `B = d·b`, all integer):
   - `linear_eq` with non-integer `B` after scaling → **unsatisfiable** → `COMPILE_ERROR`
     (`INFEASIBLE_CONSTRAINT`): `Σ A_i x_i` is always an integer.
   - `linear_le` with non-integer `B` → replace `B ← floor(B)`. Exact tightening: preserves the
     feasible set bit-for-bit and shrinks the slack range.
   - Bounds over the cube: `min_lhs = Σ min(0, A_i)`, `max_lhs = Σ max(0, A_i)`.
     `linear_le` with `max_lhs ≤ B` → **vacuous**: no penalty emitted (still audited in
     postprocess), recorded `{method: "vacuous"}`. `min_lhs > B` → `COMPILE_ERROR`
     (`INFEASIBLE_CONSTRAINT`, with the numbers in the detail).
   - **Equality reachability precheck (v1.1).** The bounds test above only proves `B` lies inside
     the interval; an equality over integer coefficients can be unattainable *inside* it
     (`5b₁ + 4b₂ + 2b₃ = 3`). When that happens the penalty never vanishes, so reported energy stops
     being comparable to the objective and the answer silently violates a hard constraint while
     looking fine. Subset-sum feasibility is therefore decided by dynamic programming before
     anything is assembled: start from the empty subset at position `−min_lhs` in a `span`-bit
     integer (`span = max_lhs − min_lhs`) and, per coefficient, `reach |= reach << A_i` (or `>>` for
     a negative `A_i`, which cannot run off the bottom because the start position is the sum of the
     negatives). `O(n · span)` bit operations. Unattainable → `COMPILE_ERROR`
     (`UNREACHABLE_EQUALITY`) naming the nearest attainable values on either side, **before any
     model is compiled and before any solver runs**. Above `REACHABILITY_MAX_SPAN` (2²⁰) the search
     is recorded as `"skipped"` rather than guessed; a skipped check never blocks a compile and
     never claims anything. Because Phase 1b substitutes bounded integers *before* this point, the
     check covers the case where a constraint becomes unattainable only after fixed-point expansion
     — the reachable set is then the lattice the encoding step sizes generate. `penalty_report`
     records `reachability: "reachable" | "skipped" | "not_applicable" | "structural"` per row.
5. **Slack synthesis** (`linear_le`, non-vacuous): `Σ A_i x_i + s = B`, `s ∈ [0, U]`,
   `U = B − min_lhs ≥ 1`. Encode `s` with `m = floor(log2(U))` bits of weights
   `1, 2, 4, …, 2^(m−1)` plus a coarse bit of weight `U − (2^m − 1)`.
   *Totality:* max decodable = `(2^m − 1) + U − (2^m − 1) = U`; all weights ≥ 0 → range ⊆ `[0, U]`.
   *Surjectivity:* the `m` power bits cover `[0, 2^m − 1]`; coarse weight
   `U − 2^m + 1 ≤ 2^m` bridges to `U` with overlap. Both are asserted per instance (§ 4-V2)
   and proven once in `test_encodings.py`. `U = 0` → pure equality, zero slack bits.

After phase 3 every penalized constraint is `Σ A_i x_i (+ Σ w_j s_j) = B` with **integer**
`A, w, B` — so any violated assignment has squared deviation `≥ 1` in scaled units. This is the
step that makes SPEC § 6.1-4's "squared deviation ≥ 1" *true by construction* instead of assumed.

### Phase 4 — Penalty weights
`UB = Σ max(0, c)`, `LB = Σ min(0, c)` over all objective linear + quadratic coefficients
(constant excluded — it shifts feasible and infeasible energies equally). Valid bounds because
every monomial `x_i`, `x_i x_j ∈ {0,1}`. Then, per constraint:

```
M_c = penalty_hint · d_c²   if hint given   (method: "hint"; certification still evaluated)
M_c = α · (UB − LB + 1)     otherwise       (method: "bound"; α = settings.penalty_alpha, ≥ 1)
```

The penalty term is written in **scaled units**: `M_c · (Σ A x + Σ w s − B)²`. Because the scaled
deviation is integer, any violation costs `≥ M_c ≥ α(UB − LB + 1) > UB − LB` — T3's precondition
holds with margin `≥ α`, with no dependence on the original coefficient granularity. A hint that
fails the inequality does not error; it flips `separation_certified` to `false` with a warning
stating the minimum certified value (hints are an escape hatch, not a foot-gun).

Note the deliberate change from the naïve reading of the SPEC: penalizing the *scaled* form means
`d` never divides into `M` (no `M/g²` blow-up) and never weakens the bound. The cost is that
penalty energies for a violated sample are in scaled units — irrelevant, because reported
objectives are never energies (§ 5-L3).

**The bound this uses, stated plainly.** T3's separation condition is
`M_c · (min nonzero dev_c)² > UB − LB`. Phase 3's integer scaling manufactures
`min nonzero dev ≥ 1`, so the condition collapses to **`M > UB − LB`** — one violation must cost
more than the entire attainable objective range — and `M = α(UB − LB + 1)` satisfies it with margin
`≥ α`. That is exactly why `α ≥ 1` is enforced: at `α < 1` the margin can vanish.

**The tight threshold, reported and deliberately not applied (v1.1).** `M > UB − LB` is a
worst-case *range* bound; the smallest weight that actually separates on a given instance is

```
P*_c = max over states violating c of (f* − E_without_c(v)) / dev_c(v)²
```

where `f*` is the feasible optimum and `E_without_c` is the energy with `c`'s own penalty removed.
`M_c > P*_c` is exactly the condition that no `c`-violating state reaches `f*`; **at `M_c = P*_c`
the model is degenerate** — an infeasible state ties the optimum — so the requirement is strict.
When the model is small enough to enumerate (`N ≤ 16`), the compiler computes `P*_c` exactly (all
integer arithmetic, maximum by cross-multiplication) and records, per constraint in
`verification.tight_penalty`: the `compiler_bound` it actually used, its `method`, the `tight_bound`
`P*`, the `bound_ratio` between them, and whether `M > P*`.

It **reports both and changes nothing**. `P*` is only computable by enumeration, so it exists
precisely at the sizes where optimality is certified anyway and is unavailable everywhere else; an
oversized penalty inflates the matrix dynamic range, which is a real concern for the hardware
adapter slot; an undersized one is a correctness bug. The choice between them is left explicit
rather than made silently. On the three-entity acceptance model the ratio is 426 / 95 ≈ 4.5.

### Phase 5 — Exact polynomial assembly
Expand `f + Σ M_c(dev_c)²` into `{(i,): Fraction}` / `{(i,j) i<j: Fraction}` / `constant`, applying
`x² = x` and canonical index ordering. Pure `Fraction` arithmetic — associative, commutative, no
rounding, so the accumulated dicts *equal* the polynomial's canonical coefficients. Constant terms
(objective constant + `M_c·B²` pieces) accumulate into `offset` (kept exact).

### Phase 6 — Normalization and the single float cast
`norm_scale = 2^ceil(log2(max |coef|))` — a **power of two**, so dividing every rational
coefficient by it is exact, and later multiplying float energies back by it is exact in binary
floating point (no roundoff on the un-scale). Max normalized |coef| ∈ (0.5, 1].
Cast each normalized coefficient to float once. Compute exactly (via `Fraction(float(c)) − c`):

```
ε_total = Σ_terms |float(c) − c|          # rigorous bound on |E_float(b) − E_exact(b)| ∀ b
```

Assert the float image still separates: `α·1 − 0 > 2 · ε_total · norm_scale / (unit scaled dev)` —
in practice `ε_total` is ~1e−13·terms while the margin is ≥ 1 objective unit; the assertion turns
"in practice" into "checked". Build the `dimod.BinaryQuadraticModel` (BINARY) from the float dicts.
`offset` stays outside the BQM, carried as exact-Fraction + float rendering.

### Phase 7 — Verification pass (always on, before any solver)
Runs on every compile, cheap (poly in term count), and **fails the compile** rather than let wrong
math reach a solver:

- **V1 Structure**: qubit count = `n + Σ slack bits`; bijection complete; no duplicate names.
- **V2 Slack invariants**: per group, `weights == [1,2,…,2^(m−1), U−(2^m−1)]`, all ≥ 0 (m ≥ 1 ⇒
  coarse ≥ 1), sum = `U` — the per-instance hypotheses of the totality/surjectivity lemma.
- **V2b Bounded-integer invariants**: per group, bit names and width match the declaration, encoded
  bounds equal the declared (snapped) bounds, and the all-zero and all-one bitstrings decode to
  exactly `lower` and `upper` — the per-instance hypotheses of A-1 (bounds are structural).
- **V3 Energy identity (core)**: for `K = min(2^N, verify_samples)` bitstrings — seeded-random plus
  structured probes (all-zeros, all-ones, per-constraint satisfy/violate-by-one probes, the
  template baseline witness when available) — evaluate (a) BQM energy → un-scale, and (b) the
  penalized polynomial directly from the IR + `M_c` in exact arithmetic. Assert
  `|a − b| ≤ ε_total · norm_scale`. This re-derives T1 on the shipped artifact through an
  independent code path (dimod's evaluator vs. the IR evaluator that postprocess also uses).
- **V4 Exhaustive certification** (`N ≤ verify_exhaustive_max`, default 16): enumerate all `2^N`
  states (numpy-vectorized on the float model), take the argmin, confirm with exact arithmetic that
  it decodes to a feasible IR-optimal assignment (ground truth = direct enumeration over the
  *atoms*). Small problems ship with *proof*, not confidence. With bounded integers this pass is
  also what proves the substitution: the ground state is decoded to AMOUNTS through
  `VariableMap.inverse` and its objective recomputed from the ORIGINAL IR term lists; equality with
  the optimum computed on the substituted atom polynomial is a failure-loud check that the
  fixed-point expansion is an identity, not an approximation. The same pass computes the tight
  penalty thresholds `P*_c` recorded in `verification.tight_penalty` (§ Phase 4).
- **V5 Separation certificate**: per constraint, record
  `{M, method, scale_d, separation_certified, margin}` into `penalty_report`.
- **V6 Feasible witness**: when a witness is cheaply available (template baseline; canonical
  assignment for pure one_hot/exactly_k systems), assert its un-scaled energy equals its IR
  objective exactly — every penalty must vanish on it. Catches sign/rhs errors instantly.

V1–V4/V6 failures → `COMPILE_ERROR` (`COMPILE_VERIFY_FAILED`, internal invariant — fail loud,
never emit unverified math). V5 is a certificate, not a gate.

### Phase 8 — Output
`CompiledModel` as SPEC § 3 stage 3, with `penalty_report` entries extended per V5 and a new
`verification` block surfaced through `/v1/formulate` compile-preview and
`/v1/jobs/{id}/artifacts`:

```jsonc
"verification": {
  "energy_identity_checks": 128, "exhaustive": true, "witness_checked": true,
  "constraints_certified": true,         // AND over constraints (the v1.0 meaning)
  "separation_certified": true,          // v1.1: constraints_certified AND float_resolution_ok is True
                                         //       AND feasible_exists is not False — the flag postprocess
                                         //       reads to license certificate: "optimal"
  "float_resolution_ok": true,           // true | false | null (undetermined, non-blocking)
  "feasible_exists": true,               // false => provably infeasible model, never certified
  "float_cast_bound": 3.1e-13,           // ε_total · norm_scale, objective units; rendered rounded UP
  "granularity": [{"constraint": "capacity", "scale_d": 10, "snapped": true,
                  "scaled": true, "expanded": false, "reachability": "not_applicable"}],
  // v1.1: one row per bounded integer — the encoding it got and what it costs
  "integer_variables": [{"variable": "x1", "lower": 14.0, "upper": 19.0, "bits": 1,
                         "levels": 2, "resolution": 5.0, "integral_grid": true,
                         "coarse": true, "bounds_enforced_by": "encoding",
                         "penalty_terms": 0}],
  // v1.1: the proven bound used, next to the tight threshold (small models only)
  "tight_penalty": [{"constraint": "total", "compiler_bound": 426.0,
                     "compiler_bound_method": "bound", "tight_bound": 95.0,
                     "bound_ratio": 4.484, "separates": true}]
}
```

`penalty_report` rows gain `reachability` and `note`; a bounded integer contributes a row of its own
with `type: "bounded_integer"`, `M: 0.0`, `method: "encoding"` and the structural-bounds note, so a
reader of the report cannot conclude that a declared bound was dropped.

---

## 3. Decode side (what postprocess must uphold so correctness survives the round trip)

- `VariableMap.inverse(sample)` is total: any bit dict over the qubit names decodes (T2 removes
  invalid slack codewords by construction, A-1 removes invalid integer codewords). Slack values are
  decoded for the audit trail but are **ignored** for feasibility — feasibility is judged only
  against original IR constraints (SPEC § 6.2), so a slack-bit artifact can never mask or fake a
  violation.
- v1.1: `inverse` returns `values` — 0/1 per binary and the exact decoded **amount** per bounded
  integer. Postprocess evaluates the objective, the feasibility audit, the repair families and the
  classical baseline on `values`, never on the fixed-point bits, so what is re-checked is the model
  the customer wrote. `solution.domain.amounts` and `solution.checks` carry those numbers out to
  the customer in their own units.
- The reported `objective_value` is recomputed from the IR on the decoded assignment — never taken
  from energy. Solver noise, normalization, and the float cast therefore *cannot* alter any number
  a customer sees; they can only make the solver find a worse (still honestly-audited) sample.
- `certificate: "optimal"` may be emitted only when the **model-level** `separation_certified` holds
  and the exact ground state passed the feasibility audit, or when an independent exact method in IR
  space — the enumeration, or (SPEC v1.3) the exact reference's knapsack dynamic program or Held-Karp
  — proves in exact arithmetic that the returned objective equals the true optimum (SPEC § 3 stage 5,
  § 6.2). A HiGHS proof on the same IR is reported as `"optimal_milp"`, never `"optimal"`: it is a
  floating-point proof, however carefully its answer is re-checked; a time-limited reference with a
  bound is `"bounded"`. None of these reads the compiled QUBO, so on small models the reference is
  also an independent check on this compiler.
  v1.1: the model-level flag is strictly stronger than "true for every constraint" — it also demands
  `float_resolution_ok is True` (an unresolvable float image may not separate near-ties after the
  cast; qubo-adversary QA-08 exhibited a 2⁻⁵¹ objective gap collapsing to one float at N = 17) and
  `feasible_exists is not False` (T3 is conditional on a feasible point existing, so certification on
  a provably infeasible model is vacuous; QA-21). The per-constraint flags keep the v1.0 meaning. An uncertified penalty can leave the QUBO ground state ≠ IR optimum, so the certificate is
  never a solver `certificate_hint` passthrough.

---

## 4. The layered guarantee (the honest meaning of "always")

- **L1 — always, unconditionally**: the emitted QUBO equals the penalized IR polynomial exactly in
  ℚ; its float image deviates by at most a per-instance certified `ε_total`; checked on every
  compile (V3), exhaustively when small (V4).
- **L2 — certified per instance**: ground state ⇔ feasible optimum (T3). Holds by construction for
  all five templates (integer/decimal data), every integer-coefficient generic IR, and every
  decimal-snappable one — i.e. the entire supported product surface. Where it cannot be certified
  (non-snappable irrational-ish coefficients past the caps, or an insufficient `penalty_hint`),
  the compile *says so* (`separation_certified: false` + warning) instead of silently hoping.
- **L3 — always, end-to-end**: regardless of L2 and regardless of solver behavior, the returned
  solution's feasibility and objective are recomputed from the original IR; infeasibility is
  flagged, repair is logged, and a feasibly-better classical baseline replaces the answer. A wrong
  QUBO (which L1 prevents) or an uncertified penalty (which L2 flags) can degrade solution
  *quality*, never solution *truthfulness*.

Out of scope by definition: whether the IR itself faithfully captures the customer's prose — that
is SPEC § 13's LLM-formulation risk, mitigated upstream (FORMULATOR_V4: every sentence traced to
a requirement with a verbatim quote, server-side checks, a strict schema, one repair round, and a
restatement the customer confirms before anything is solved). This document guarantees IR → QUBO → decoded-answer fidelity.

---

## 5. Test plan (extends SPEC § 11; all offline, seeded)

| Suite | Pins down |
|---|---|
| `test_encodings.py` | Lemma proofs by exhaustion: every slack width up to 12 bits — totality, surjectivity, round-trip; VariableMap bijection on random maps |
| `test_penalties.py` | UB/LB bound math on adversarial signs; scaled-unit separation (fractional `0.1/0.2` capacities — the snap path); hint-too-small flips the certificate; vacuous/infeasible/floor-tightening branches; non-integer eq rhs → error |
| `test_compiler_golden.py` | SPEC's five golden instances + energy(optimum)·norm_scale + offset == true objective; power-of-two `norm_scale` exactness |
| `test_compiler_fuzz.py` *(new)* | Seeded random-IR generator (mixed constraint types, signs, decimals) → compile → for `N ≤ 14` brute-force IR ground truth: argmin decodes feasible-optimal, energy identity holds; hundreds of instances |
| `test_compiler_metamorphic.py` *(new)* | Objective `+const` moves only `offset`; `×λ>0` scales gaps; variable permutation ⇒ isomorphic QUBO; maximize↔minimize round-trip; adding a vacuous constraint is a no-op; duplicated constraint doubles its penalty but preserves argmin |
| `test_compiler_differential.py` *(new)* | Small random IRs vs `qiskit_optimization.QuadraticProgramToQubo` argmin (independent implementation; test-only usage) |
| `test_postprocess.py` | Slack-ignoring feasibility; objective-from-IR (energy tampered → report unaffected) |
| `test_bounded_integers.py` *(v1.1)* | The three acceptance models: the fixed-point expansion against a hand derivation, energy(optimum) == objective exactly, `P*` = 95 with the strict-inequality requirement demonstrated at `P` = 94.9 / 95, the `P` = 100 QUBO and Ising renderings with the convention stated, structural bounds, resolution warnings, `n·k` against the size guard, the all-binary control, and the reachability precheck in both directions (every unattainable total in range rejected, every attainable one solved) plus a randomized DP-vs-brute-force check |

Portfolio covariance remains the named stressor (SPEC § 13): a golden test with badly-scaled
covariance must show snap → certify, and past the cap must show the flagged-not-silent path.

---

## 6. Settings, errors, complexity

New settings (defaults): `QOPT_VERIFY_EXHAUSTIVE_MAX=16` · `QOPT_VERIFY_SAMPLES=128` ·
`QOPT_SNAP_MAX_DENOM=1000000` · `QOPT_SLACK_MAX_BITS=32` · `QOPT_INT_SCALE_CAP=10**9`.
Compile-time constants (not env-tunable): `MAX_INTEGER_BITS=16` (per bounded-integer declaration),
`REACHABILITY_MAX_SPAN=2**20` (widest lhs range the subset-sum precheck searches).
New error details under `COMPILE_ERROR`: `INFEASIBLE_CONSTRAINT` (with lhs-range vs rhs numbers),
`UNREACHABLE_EQUALITY` (v1.1: rhs inside the range but off the lattice, with the nearest attainable
values on either side and whether the model went through fixed-point expansion),
`COMPILE_VERIFY_FAILED` (internal; customer message says "contact support", logs carry the failing
invariant). Cost: phases 1–6 are `O(terms + Σ group²)` Fraction ops within the lint caps (≤ 20 000
quadratic terms); verification is `O(K·terms)` plus `O(2^16·terms)` numpy only when small. Compile
stays well under a second at every allowed size.

---

## 7. Build order within the compiler task

1. `encodings.py`: slack closed form + VariableMap + exhaustive self-checks (V2 logic lives here).
2. `penalties.py`: rationalization, canonicalization, snapping, UB/LB, M, certificates
   (phases 1, 3, 4).
3. `compile.py`: assembly, normalization/cast, verification pass, CompiledModel (phases 5–8).
4. Test suites in § 5 order — fuzz + metamorphic before any solver work depends on the compiler.

---

## 8. Amendments to SPEC § 6.1 (deliberate, with reasons — incorporated into SPEC v1.1)

1. **§ 6.1-4**: penalties are applied to the *integer-scaled* constraint form, so the
   "unit squared deviation" premise is manufactured for all snappable data instead of assumed for
   integer data; fractional constraints go from "flagged, bound weaker" to "certified or
   explicitly uncertified". Strictly stronger; `M = α(UB − LB + 1)` is unchanged.
2. **§ 6.1-5**: `norm_scale` is the *power of two* at or above `max|coef|` rather than raw
   `max|coef|` — normalization and un-scaling become exact in floating point, at the cost of the
   max coefficient landing in `(0.5, 1]` instead of exactly 1. The dynamic-range warning (> 1e6)
   is unchanged.
