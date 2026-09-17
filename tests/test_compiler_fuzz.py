"""Adversarial fuzz suite for ``app/compiler`` (QUBO_CORRECTNESS § 1 theorems,
§ 5 test plan).  Written by the qubo-adversary; nothing under ``app/`` is
trusted here — the compiler's own verification pass, ``penalty_report`` and
``verification`` block are vendor claims that this file re-derives.

Oracle (all inside this file, never imported from ``app/``):

* ``snap`` — the DECLARED coefficient semantics re-implemented: a float
  denotes ``Fraction(x).limit_denominator(10**6)`` when that rational renders
  back to the identical float, else the terminating decimal that same test
  finds on the float re-read at 15 significant digits (float representation
  noise stripped), else the exact dyadic ``Fraction(x)``.  The generator
  mostly emits small-denominator rationals cast to float (so the rule is the
  identity) and *also* emits raw random doubles (non-snappable) to hit the
  unscaled path.
* an exact ``Fraction`` evaluator of the IR objective and of every ORIGINAL
  constraint, as written (no folding);
* a brute-force IR-space enumerator (``N_ir <= 10``) for the true optimum;
* my own integer scaling / slack closed form / ``M_c`` formula (the declared
  rules, § 2 Phase 3-4 plus the builder's declared deviations) so the
  penalized polynomial ``P(b)`` is assembled independently of Phase 5.

Every claim checked:
  T1  ``energy · norm_scale + offset == P(b)`` — (a) with the BQM's float
      coefficients read back exactly, within ``float_cast_bound`` (the cast is
      the only rounding); (b) with dimod's float evaluator, within the
      compiler's claimed ``energy_identity_tolerance``.
  T2  every slack bitstring decodes in range; every in-range value has a
      preimage; weights equal the closed form.
  T3  whenever the instance is feasible and the model is ``separation_certified``
      every float ground state decodes to a feasible IR-optimal assignment.
  H   honesty of ``feasible_exists`` / ``ground_state_optimal`` / ``scale_d`` /
      ``M`` / ``separation_certified`` against my own derivation, and every
      ``INFEASIBLE_CONSTRAINT`` names a constraint my enumerator proves
      unsatisfiable.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import time
from fractions import Fraction
from typing import Any, Optional

import numpy as np
import pytest

from app.compiler import compile_ir
from app.config import Settings
from app.errors import CompileError, ProblemTooLargeForTierError
from app.ir.model import IR, Constraint, LinearTerm, Objective, QuadraticTerm, Variable
from app.ir.validate import validate_ir

SNAP_DENOM = 10**6
ZERO = Fraction(0)


def S(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


# ===========================================================================
# Oracle — declared coefficient semantics, exact IR evaluation, brute force
# ===========================================================================


#: binary64's faithful decimal digits (C DBL_DIG): rule (2) of the declared
#: semantics re-reads a float at this many significant digits
FAITHFUL_DIGITS = 15


def _terminating(denominator: int) -> bool:
    while denominator % 2 == 0:
        denominator //= 2
    while denominator % 5 == 0:
        denominator //= 5
    return denominator == 1


def snap(x: Any, denom: int = SNAP_DENOM) -> Fraction:
    """Declared semantics (re-implemented, not imported): (1) the rational of
    denominator <= 1e6 that renders back to the identical float; (2) failing
    that, the same test on the float re-read at 15 significant digits,
    accepted only for a terminating decimal on the grid (representation
    noise: 4.2700000000000005 -> 427/100); (3) else the exact dyadic."""
    if isinstance(x, Fraction):
        return x
    exact = Fraction(x) if isinstance(x, int) else Fraction(float(x))
    if exact.denominator == 1 or denom < 1:
        return exact
    cand = exact.limit_denominator(denom)
    if cand == exact:
        return exact
    if float(cand) == float(exact):
        return cand
    faithful = float(f"{float(x):.{FAITHFUL_DIGITS}g}")
    if faithful != float(x):
        ex2 = Fraction(faithful)
        c2 = ex2 if ex2.denominator == 1 else ex2.limit_denominator(denom)
        if (c2 == ex2 or float(c2) == faithful) and c2.denominator <= denom and _terminating(c2.denominator):
            return c2
    return exact


def ir_objective(ir: IR, x: dict[str, int], denom: int = SNAP_DENOM) -> Fraction:
    """f(x) straight from the IR term lists as written."""
    total = snap(ir.objective.constant, denom)
    for t in ir.objective.linear:
        if x.get(t.var, 0):
            total += snap(t.coef, denom)
    for q in ir.objective.quadratic:
        if x.get(q.var_a, 0) and x.get(q.var_b, 0):
            total += snap(q.coef, denom)
    return total


def constraint_ok(c: Constraint, x: dict[str, int], denom: int = SNAP_DENOM) -> bool:
    """The ORIGINAL constraint, evaluated as written."""
    if c.type in ("one_hot", "exactly_k"):
        k = 1 if c.type == "one_hot" else int(c.k)
        return sum(x.get(g, 0) for g in c.group) == k
    lhs = sum((snap(t.coef, denom) for t in c.terms if x.get(t.var, 0)), ZERO)
    rhs = snap(c.rhs, denom)
    if c.type == "linear_eq":
        return lhs == rhs
    if c.type == "linear_le":
        return lhs <= rhs
    return lhs >= rhs


def ir_feasible(ir: IR, x: dict[str, int], denom: int = SNAP_DENOM) -> bool:
    return all(constraint_ok(c, x, denom) for c in ir.constraints)


def all_assignments(names: list[str]):
    for bits in itertools.product((0, 1), repeat=len(names)):
        yield dict(zip(names, bits))


def brute_force(ir: IR, denom: int = SNAP_DENOM) -> tuple[Optional[Fraction], list[dict[str, int]], int]:
    """(optimum or None, every optimal feasible assignment, #feasible)."""
    names = [v.name for v in ir.variables]
    best: Optional[Fraction] = None
    argmins: list[dict[str, int]] = []
    n_feas = 0
    for x in all_assignments(names):
        if not ir_feasible(ir, x, denom):
            continue
        n_feas += 1
        f = ir_objective(ir, x, denom)
        if best is None or f < best:
            best, argmins = f, [x]
        elif f == best:
            argmins.append(x)
    return best, argmins, n_feas


def constraint_satisfiable(c: Constraint, names: list[str], denom: int = SNAP_DENOM) -> bool:
    return any(constraint_ok(c, x, denom) for x in all_assignments(names))


# --- my own canonical form (declared rules) ---------------------------------


def my_slack_weights(upper: int) -> list[int]:
    if upper <= 0:
        return []
    m = upper.bit_length() - 1
    return [1 << i for i in range(m)] + [upper - ((1 << m) - 1)]


def my_encode(upper: int, value: int) -> list[int]:
    """My constructive preimage under the closed-form weights."""
    weights = my_slack_weights(upper)
    if not weights:
        return []
    m = len(weights) - 1
    bits = [0] * len(weights)
    rem = value
    if rem >= weights[-1]:
        bits[-1] = 1
        rem -= weights[-1]
    assert 0 <= rem < (1 << m) or m == 0
    for j in range(m):
        bits[j] = (rem >> j) & 1
    return bits


class Canon:
    """My independent Phase 3 for one constraint; ``error`` set when the
    declared rules say INFEASIBLE_CONSTRAINT."""

    def __init__(self, c: Constraint, index: dict[str, int], settings: Settings) -> None:
        denom = int(settings.snap_max_denom)
        cap = int(settings.int_scale_cap)
        self.label = c.label
        self.error: Optional[str] = None
        if c.type in ("one_hot", "exactly_k"):
            raw = {index[g]: Fraction(1) for g in c.group}
            rhs = Fraction(1 if c.type == "one_hot" else int(c.k))
            self.kind = "eq"
        else:
            raw: dict[int, Fraction] = {}
            for t in c.terms:
                raw[index[t.var]] = raw.get(index[t.var], ZERO) + snap(t.coef, denom)
            raw = {i: v for i, v in raw.items() if v != 0}
            rhs = snap(c.rhs, denom)
            if c.type == "linear_ge":
                raw = {i: -v for i, v in raw.items()}
                rhs = -rhs
            self.kind = "eq" if c.type == "linear_eq" else "le"
        raw = dict(sorted(raw.items()))
        d = 1
        for v in raw.values():
            d = math.lcm(d, v.denominator)
        scaled_rhs = rhs * d
        scaled = d <= cap and all(abs(v * d) <= cap for v in raw.values()) and abs(scaled_rhs) <= cap
        self.scaled = scaled
        if scaled:
            self.d = d
            self.A: dict[int, Any] = {i: int(v * d) for i, v in raw.items()}
            if self.kind == "eq":
                if scaled_rhs.denominator != 1:
                    self.error = "non-integer scaled rhs"
                    return
                self.B: Any = int(scaled_rhs)
            else:
                self.B = math.floor(scaled_rhs)
        else:
            self.d = 1
            self.A = dict(raw)
            self.B = rhs
        self.min_lhs = sum((a for a in self.A.values() if a < 0), 0)
        self.max_lhs = sum((a for a in self.A.values() if a > 0), 0)
        self.status = "penalized"
        self.U_needed = 0
        self.U = 0
        self.capped = False
        if self.kind == "eq":
            if self.B < self.min_lhs or self.B > self.max_lhs:
                self.error = "eq rhs outside lhs range"
                return
            if not self.A:
                self.status = "vacuous"
        else:
            if self.max_lhs <= self.B:
                self.status = "vacuous"
            elif self.min_lhs > self.B:
                self.error = "le rhs below lhs minimum"
                return
            else:
                self.U_needed = math.floor(self.B - self.min_lhs)
                self.U = self.U_needed
                if self.U_needed.bit_length() > int(settings.slack_max_bits):
                    self.U = (1 << int(settings.slack_max_bits)) - 1
                    self.capped = True
        self.weights = my_slack_weights(self.U) if self.status == "penalized" else []
        self.hint = snap(c.penalty_hint, denom) if c.penalty_hint is not None else None

    def deviation(self, vec: list[int], slack: int) -> Any:
        total = -self.B + slack
        for i, a in self.A.items():
            if vec[i]:
                total += a
        return total


def my_bounds(ir: IR, denom: int) -> tuple[Fraction, Fraction]:
    """UB / LB sign sums over the FOLDED objective coefficients."""
    lin: dict[str, Fraction] = {}
    quad: dict[tuple[str, str], Fraction] = {}
    for t in ir.objective.linear:
        lin[t.var] = lin.get(t.var, ZERO) + snap(t.coef, denom)
    for q in ir.objective.quadratic:
        if q.var_a == q.var_b:
            lin[q.var_a] = lin.get(q.var_a, ZERO) + snap(q.coef, denom)
        else:
            key = tuple(sorted((q.var_a, q.var_b)))
            quad[key] = quad.get(key, ZERO) + snap(q.coef, denom)
    coefs = [c for c in list(lin.values()) + list(quad.values()) if c != 0]
    return sum((c for c in coefs if c > 0), ZERO), sum((c for c in coefs if c < 0), ZERO)


class Oracle:
    """Everything I derive for one IR + settings, before looking at the compiler."""

    def __init__(self, ir: IR, settings: Settings) -> None:
        self.ir = ir
        self.settings = settings
        self.denom = int(settings.snap_max_denom)
        self.names = [v.name for v in ir.variables]
        self.index = {n: i for i, n in enumerate(self.names)}
        self.canon = [Canon(c, self.index, settings) for c in ir.constraints]
        self.UB, self.LB = my_bounds(ir, self.denom)
        self.rng = self.UB - self.LB
        alpha = Fraction(float(settings.penalty_alpha))
        self.M: dict[str, Fraction] = {}
        self.expect_certified: dict[str, bool] = {}
        for k in self.canon:
            if k.error or k.status == "vacuous":
                self.M[k.label] = ZERO
                self.expect_certified[k.label] = True
                continue
            m = k.hint * Fraction(k.d) ** 2 if k.hint is not None else alpha * (self.rng + 1)
            self.M[k.label] = m
            self.expect_certified[k.label] = bool(k.scaled and not k.capped and m - self.rng > 0)

    @property
    def errors(self) -> list[str]:
        return [k.label for k in self.canon if k.error]

    def penalized_value(self, vec: list[int], slack_of: dict[str, int]) -> Fraction:
        x = {n: vec[i] for n, i in self.index.items()}
        total = ir_objective(self.ir, x, self.denom)
        for k in self.canon:
            if k.status != "penalized":
                continue
            dev = k.deviation(vec, slack_of.get(k.label, 0))
            total += self.M[k.label] * dev * dev
        return total


# ===========================================================================
# Reading the shipped artifact
# ===========================================================================


def all_states(n: int) -> np.ndarray:
    idx = np.arange(1 << n, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n, dtype=np.int64)) & 1).astype(np.uint8)


def bqm_coefficients(cm) -> tuple[dict[int, float], dict[tuple[int, int], float]]:
    names = cm.variable_map.qubit_names
    pos = {n: i for i, n in enumerate(names)}
    lin = {pos[v]: float(b) for v, b in cm.bqm.linear.items()}
    quad = {}
    for (u, v), b in cm.bqm.quadratic.items():
        i, j = sorted((pos[u], pos[v]))
        assert (i, j) not in quad
        quad[(i, j)] = float(b)
    return lin, quad


def exact_coef_energy(lin: dict[int, float], quad: dict[tuple[int, int], float], vec: list[int]) -> Fraction:
    """The BQM's float coefficients read back EXACTLY and summed in Q."""
    total = ZERO
    for i, b in lin.items():
        if vec[i]:
            total += Fraction(b)
    for (i, j), b in quad.items():
        if vec[i] and vec[j]:
            total += Fraction(b)
    return total


def slack_values(cm, vec: list[int]) -> dict[str, int]:
    vm = cm.variable_map
    pos = {n: i for i, n in enumerate(vm.qubit_names)}
    return {
        g.label: sum(w for w, b in zip(g.integer_weights, g.bit_names) if vec[pos[b]])
        for g in vm.slack_groups
    }


def decode(cm, vec: list[int]) -> dict[str, int]:
    vm = cm.variable_map
    return {n: int(vec[i]) for i, n in enumerate(vm.ir_var_names)}


# ===========================================================================
# The property battery
# ===========================================================================


class Findings(dict):
    """Per-instance observations; asserts are made by ``check_instance``."""


def check_instance(ir: IR, settings: Settings, rng: random.Random, *, tag: str = "",
                   n_random_bits: int = 200, enumerate_max: int = 14) -> Findings:
    oracle = Oracle(ir, settings)
    obs = Findings(tag=tag)
    ir_json = ir.model_dump_json()

    # --- the compile itself ------------------------------------------------
    try:
        cm = compile_ir(ir, settings=settings)
    except CompileError as exc:
        reason = (exc.details or {}).get("reason")
        # INFEASIBLE_CONSTRAINT: the rhs sits outside the lhs range, or a
        # scaled equality rhs is not an integer.  UNREACHABLE_EQUALITY: the
        # rhs is inside the range but off the lattice the integer
        # coefficients generate (the subset-sum precheck).  Both are refusals
        # to compile a constraint that no assignment can satisfy.
        assert reason in ("INFEASIBLE_CONSTRAINT", "UNREACHABLE_EQUALITY"), (
            f"{tag}: unexpected CompileError {reason}: {exc}\n{ir_json}"
        )
        label = exc.details["constraint"]
        c = next(c for c in ir.constraints if c.label == label)
        # H: the named constraint really is unsatisfiable on its own over the
        # cube — brute force, so a false positive from either check fails here
        assert not constraint_satisfiable(c, oracle.names, oracle.denom), (
            f"{tag}: {reason} raised for a satisfiable constraint {label!r}\n{ir_json}"
        )
        if reason == "INFEASIBLE_CONSTRAINT":
            assert label in oracle.errors, f"{tag}: my rules did not predict the error on {label!r}\n{ir_json}"
        obs["error"] = label
        return obs
    assert not oracle.errors, f"{tag}: my rules predicted INFEASIBLE_CONSTRAINT on {oracle.errors}, compiler accepted\n{ir_json}"
    # H: nothing the precheck called "reachable" may in fact be unsatisfiable
    # over the cube — the other direction of the same claim
    for entry in cm.penalty_report:
        if entry.get("reachability") != "reachable":
            continue
        c = next(c for c in ir.constraints if c.label == entry["constraint"])
        assert constraint_satisfiable(c, oracle.names, oracle.denom), (
            f"{tag}: reachability said 'reachable' for the unsatisfiable "
            f"constraint {entry['constraint']!r}\n{ir_json}"
        )

    vm = cm.variable_map
    N = cm.n_binary_vars
    n = len(oracle.names)
    assert vm.qubit_names[:n] == oracle.names, f"{tag}: qubit order != variable order"
    assert vm.ir_var_names == oracle.names
    assert N == len(vm.qubit_names)
    assert float(cm.bqm.offset) == 0.0, f"{tag}: BQM offset must be carried outside the BQM"
    assert set(cm.bqm.variables) == set(vm.qubit_names)
    ns = Fraction(cm.norm_scale)
    assert ns > 0 and (ns.numerator == 1 or ns.denominator == 1) and (
        (ns.numerator & (ns.numerator - 1)) == 0 and (ns.denominator & (ns.denominator - 1)) == 0
    ), f"{tag}: norm_scale {cm.norm_scale} is not a power of two"
    assert cm.norm_scale_exact == ns
    offset = cm.offset_exact
    assert float(offset) == cm.offset

    # --- penalty_report vs my derivation (H) -------------------------------
    report = {e["constraint"]: e for e in cm.penalty_report}
    assert [e["constraint"] for e in cm.penalty_report] == [c.label for c in ir.constraints]
    float_decertified: list[str] = []
    for k in oracle.canon:
        e = report[k.label]
        assert e["scale_d"] == k.d, f"{tag}: scale_d {e['scale_d']} != mine {k.d} on {k.label!r}\n{ir_json}"
        if k.status == "vacuous":
            assert e["method"] == "vacuous" and e["M"] == 0.0 and e["slack_bits"] == 0 and e["separation_certified"] is True, (
                f"{tag}: vacuous constraint {k.label!r} reported as {e}\n{ir_json}")
            continue
        assert e["method"] == ("hint" if k.hint is not None else "bound"), f"{tag}: method on {k.label!r}: {e}"
        assert e["M"] == float(oracle.M[k.label]), (
            f"{tag}: M {e['M']} != my {float(oracle.M[k.label])} on {k.label!r}\n{ir_json}")
        assert e["slack_bits"] == len(k.weights), f"{tag}: slack_bits on {k.label!r}: {e} vs mine {k.weights}"
        if k.scaled:
            assert e["margin"] == float(oracle.M[k.label] - oracle.rng), f"{tag}: margin on {k.label!r}: {e}"
        else:
            assert e["margin"] is None
        mine = oracle.expect_certified[k.label]
        if e["separation_certified"] != mine:
            # the only sanctioned disagreement: the float-margin decertification
            assert mine is True and e["separation_certified"] is False, (
                f"{tag}: compiler certifies {k.label!r} but my rules do not\n{ir_json}")
            assert any("float precision" in w for w in cm.warnings), (
                f"{tag}: {k.label!r} decertified without a float-precision warning\n{ir_json}")
            float_decertified.append(k.label)
    obs["float_decertified"] = float_decertified
    all_certified_mine = all(oracle.expect_certified.values())
    assert cm.verification["constraints_certified"] == all(e["separation_certified"] for e in cm.penalty_report)
    if cm.verification["separation_certified"]:
        assert cm.verification["constraints_certified"], f"{tag}: model certified with an uncertified constraint"
        assert cm.verification["float_resolution_ok"] is True, f"{tag}: certified without a positive float-resolution check"
    elif cm.verification["constraints_certified"] and cm.verification["float_resolution_ok"] is None:
        assert any("could not be established" in w for w in cm.warnings), f"{tag}: unknown resolution without warning"

    # --- T2 slack totality / surjectivity, my closed form ------------------
    by_label = {k.label: k for k in oracle.canon}
    assert [g.label for g in vm.slack_groups] == [k.label for k in oracle.canon if k.status == "penalized" and k.weights], (
        f"{tag}: slack groups {[g.label for g in vm.slack_groups]} != mine\n{ir_json}")
    for g in vm.slack_groups:
        k = by_label[g.label]
        assert list(g.integer_weights) == k.weights, f"{tag}: weights {g.integer_weights} != closed form {k.weights}"
        assert g.upper == k.U and g.scale_d == k.d
        if k.capped:
            assert g.upper == (1 << int(settings.slack_max_bits)) - 1
            assert not report[g.label]["separation_certified"]
        else:
            assert g.upper == k.U_needed
        if len(g.integer_weights) <= 12:
            seen = set()
            for bits in itertools.product((0, 1), repeat=len(g.integer_weights)):
                v = sum(w for w, b in zip(g.integer_weights, bits) if b)
                assert 0 <= v <= g.upper, f"{tag}: slack {g.label!r} bits {bits} decode to {v} outside [0,{g.upper}]"
                seen.add(v)
            assert seen == set(range(g.upper + 1)), f"{tag}: slack {g.label!r} misses values {set(range(g.upper + 1)) - seen}"
            samples = range(g.upper + 1)
        else:
            # wide group: totality from non-negative weights summing to U (proved
            # by the closed-form equality above); surjectivity spot-checked with
            # my own constructive preimage on 64 random values
            assert all(w >= 1 for w in g.integer_weights) and sum(g.integer_weights) == g.upper
            samples = [0, g.upper, g.upper // 2] + [rng.randint(0, g.upper) for _ in range(61)]
        for value in samples:
            mine = my_encode(g.upper, value)
            assert sum(w for w, b in zip(g.integer_weights, mine) if b) == value
            bits = vm.encode({}, {g.label: value})
            assert vm.inverse(bits)["slack"][g.label] == value

    # --- T1 on random bitstrings (exact read-back + float evaluator) -------
    lin_f, quad_f = bqm_coefficients(cm)
    fcb = Fraction(cm.verification["float_cast_bound"])
    fcb_tol = fcb  # QA-13 fixed: the bound is rendered rounded UP, so no rendering slack
    eit = Fraction(cm.verification["energy_identity_tolerance"])
    sum_abs = sum(abs(Fraction(v)) for v in list(lin_f.values()) + list(quad_f.values()))
    n_terms = len(lin_f) + len(quad_f)
    my_sum_bound = 2 * (n_terms + 2) * Fraction(1, 2**53) * sum_abs * ns
    names = vm.qubit_names
    probes = [[0] * N, [1] * N]
    probes += [[rng.randint(0, 1) for _ in range(N)] for _ in range(n_random_bits)]
    # plus every IR assignment with its exact residual slack (feasible layouts)
    for x in itertools.islice(all_assignments(oracle.names), 64):
        vec = [x[nm] for nm in oracle.names] + [0] * (N - n)
        sv = {}
        for k in oracle.canon:
            if k.status == "penalized" and k.weights:
                lhs = sum(a for i, a in k.A.items() if vec[i])
                sv[k.label] = max(0, min(int(math.floor(k.B - lhs)), k.U))
        bits = vm.encode(x, sv)
        probes.append([bits[nm] for nm in names])
    arr = np.array(probes, dtype=np.uint8)
    float_e = cm.bqm.energies((arr, names))
    max_exact_ratio = 0.0
    max_float_diff = ZERO
    for r, vec in enumerate(probes):
        P = oracle.penalized_value(vec, slack_values(cm, vec))
        e_exact = exact_coef_energy(lin_f, quad_f, vec) * ns + offset
        diff_a = abs(e_exact - P)
        assert diff_a <= fcb_tol, (
            f"{tag}: T1(a) exact-coefficient energy {float(e_exact)} != P(b) {float(P)} "
            f"(diff {float(diff_a)} > float_cast_bound {float(fcb)}) on {vec}\n{ir_json}")
        if fcb > 0:
            max_exact_ratio = max(max_exact_ratio, float(diff_a / fcb))
        e_float = Fraction(float(float_e[r])) * ns + offset
        diff_b = abs(e_float - P)
        max_float_diff = max(max_float_diff, diff_b)
        assert diff_b <= eit, (
            f"{tag}: T1(b) dimod energy {float(e_float)} != P(b) {float(P)} "
            f"(diff {float(diff_b)} > energy_identity_tolerance {float(eit)}) on {vec}\n{ir_json}")
        assert diff_b <= fcb_tol + my_sum_bound, f"{tag}: T1(b) beyond cast + my summation bound"
    obs["max_cast_ratio"] = max_exact_ratio
    obs["float_diff_over_cast_bound"] = bool(max_float_diff > fcb)
    # the compiler's own energy-identity claim is a subset of T1(b)
    assert cm.unscale_energy(float_e[0]) == Fraction(float(float_e[0])) * ns + offset

    # --- T3 / H via exhaustive enumeration ---------------------------------
    if N > enumerate_max or n > 10:
        obs["enumerated"] = False
        return obs
    obs["enumerated"] = True
    optimum, argmins, n_feas = brute_force(ir, oracle.denom)
    feasible_exists = optimum is not None
    if cm.verification["exhaustive"]:
        assert cm.verification["feasible_exists"] == feasible_exists, (
            f"{tag}: feasible_exists {cm.verification['feasible_exists']} vs mine {feasible_exists}\n{ir_json}")
    states = all_states(N)
    energies = cm.bqm.energies((states, names))
    emin = float(energies.min())
    min_rows = np.flatnonzero(energies == emin)
    # exact ground state(s): exact P over a generous float window
    window = np.flatnonzero(energies <= emin + 1e-7 * max(1.0, abs(emin)))
    exact_vals = [oracle.penalized_value([int(v) for v in states[r]], slack_values(cm, [int(v) for v in states[r]])) for r in window]
    p_star = min(exact_vals)
    exact_rows = [int(window[i]) for i, v in enumerate(exact_vals) if v == p_star]
    obs["n_float_min"] = int(len(min_rows))
    obs["n_exact_min"] = len(exact_rows)

    if feasible_exists:
        # exact ground states all optimal-feasible?
        exact_ok = all(
            ir_feasible(ir, decode(cm, [int(v) for v in states[r]]), oracle.denom)
            and ir_objective(ir, decode(cm, [int(v) for v in states[r]]), oracle.denom) == optimum
            for r in exact_rows
        ) and p_star == optimum
        if cm.verification["exhaustive"]:
            assert cm.verification["ground_state_optimal"] == exact_ok, (
                f"{tag}: ground_state_optimal {cm.verification['ground_state_optimal']} vs mine {exact_ok}\n{ir_json}")
        if all_certified_mine:
            assert exact_ok, f"{tag}: T3 exact: certified model whose exact ground state is not IR-optimal\n{ir_json}"
        if cm.verification["separation_certified"]:
            for r in min_rows:
                vec = [int(v) for v in states[r]]
                x = decode(cm, vec)
                assert ir_feasible(ir, x, oracle.denom), (
                    f"{tag}: T3 float: certified model, float ground state {vec} decodes infeasible {x}\n{ir_json}")
                assert ir_objective(ir, x, oracle.denom) == optimum, (
                    f"{tag}: T3 float: certified model, float ground state {x} objective "
                    f"{float(ir_objective(ir, x, oracle.denom))} != optimum {float(optimum)}\n{ir_json}")
                assert abs(Fraction(emin) * ns + offset - optimum) <= eit
        obs["ground_state_optimal"] = exact_ok
    else:
        assert cm.verification["exhaustive"] is False or cm.verification["ground_state_optimal"] is None
        assert cm.verification["exhaustive"] is False or any("no assignment satisfies" in w for w in cm.warnings)
        obs["infeasible_model"] = True
    return obs


# ===========================================================================
# Seeded random IR generator
# ===========================================================================


def dec(rng: random.Random, kind: str) -> float:
    """A coefficient of the requested flavour, cast to float."""
    if kind == "int":
        return float(rng.randint(-6, 6))
    if kind == "bigint":
        return float(rng.randint(-60, 60))
    if kind == "dec1":
        return float(Fraction(rng.randint(-30, 30), 10))
    if kind == "dec2":
        return float(Fraction(rng.randint(-250, 250), 100))
    if kind == "dyadic":
        return float(Fraction(rng.randint(-20, 20), rng.choice((2, 4, 8))))
    if kind == "third":
        return float(Fraction(rng.randint(-9, 9), 3))
    if kind == "double":  # non-snappable
        return rng.uniform(-3, 3)
    if kind == "zero":
        return 0.0
    raise ValueError(kind)


OBJ_KINDS = ["int", "int", "dec1", "dec2", "dyadic", "third", "double", "zero", "bigint"]
CON_KINDS = ["int", "int", "int", "dec1", "dec2", "dyadic", "bigint", "zero"]


def random_ir(seed: int, *, allow_double_in_constraints: bool = True, max_qubits: int = 14) -> IR:
    rng = random.Random(seed)
    n = rng.randint(2, 8)
    names = [f"v{i}" for i in range(n)]
    linear, quadratic = [], []
    for _ in range(rng.randint(0, n + 2)):
        linear.append(LinearTerm(var=rng.choice(names), coef=dec(rng, rng.choice(OBJ_KINDS))))
    for _ in range(rng.randint(0, n)):
        a, b = rng.choice(names), rng.choice(names)  # self pairs and (b,a) duplicates happen
        quadratic.append(QuadraticTerm(var_a=a, var_b=b, coef=dec(rng, rng.choice(OBJ_KINDS))))
    constant = dec(rng, rng.choice(["int", "dec1", "zero", "double"]))
    if rng.random() < 0.15 and n >= 2:
        linear = [LinearTerm(var=nm, coef=-abs(dec(rng, "dec1")) - 0.1) for nm in names]  # all negative
    constraints: list[Constraint] = []
    kinds = CON_KINDS + (["double"] if allow_double_in_constraints else [])
    budget = max_qubits - n
    for ci in range(rng.randint(0, 3)):
        ctype = rng.choice(["one_hot", "exactly_k", "linear_eq", "linear_le", "linear_ge", "linear_le"])
        label = f"c{ci}"
        hint = None
        if rng.random() < 0.15:
            hint = float(Fraction(rng.randint(1, 400), rng.choice((1, 10, 100))))
        if ctype in ("one_hot", "exactly_k"):
            size = rng.randint(1, n)
            group = rng.sample(names, size)
            if ctype == "one_hot":
                constraints.append(Constraint(label=label, type="one_hot", group=group, penalty_hint=hint))
            else:
                k = rng.randint(0, size + (1 if rng.random() < 0.05 else 0))  # k > size is rejected by lint; avoid
                k = min(k, size)
                constraints.append(Constraint(label=label, type="exactly_k", group=group, k=k, penalty_hint=hint))
            continue
        m = rng.randint(1, n)
        terms = [LinearTerm(var=nm, coef=dec(rng, rng.choice(kinds))) for nm in rng.sample(names, m)]
        if rng.random() < 0.25:  # duplicate term on the same variable
            terms.append(LinearTerm(var=terms[0].var, coef=dec(rng, rng.choice(kinds))))
        # choose rhs relative to the exact lhs range so tight / vacuous / infeasible all occur
        folded: dict[str, Fraction] = {}
        for t in terms:
            folded[t.var] = folded.get(t.var, ZERO) + snap(t.coef)
        lo = sum((v for v in folded.values() if v < 0), ZERO)
        hi = sum((v for v in folded.values() if v > 0), ZERO)
        mode = rng.random()
        if mode < 0.08:
            rhs = float(hi + 1) if ctype != "linear_ge" else float(lo - 1)  # vacuous-ish
        elif mode < 0.14:
            rhs = float(lo - 1) if ctype != "linear_ge" else float(hi + 1)  # infeasible
        elif mode < 0.25:
            # tight: the exact value of a random subset
            subset = {nm: rng.randint(0, 1) for nm in folded}
            rhs = float(sum((v for nm, v in folded.items() if subset[nm]), ZERO))
        else:
            span = hi - lo
            rhs = float(lo + Fraction(rng.randint(0, 20), 20) * span)
            if rng.random() < 0.3:
                rhs = float(Fraction(rhs).limit_denominator(2) + Fraction(1, 2))  # x.5 rhs (floored for le)
        c = Constraint(label=label, type=ctype, terms=terms, rhs=rhs, penalty_hint=hint)
        # keep the qubit count within the enumeration budget (my own U)
        idx = {nm: i for i, nm in enumerate(names)}
        k = Canon(c, idx, S())
        bits = len(k.weights) if (k.error is None and k.status == "penalized") else 0
        if bits > budget:
            continue
        budget -= bits
        constraints.append(c)
    if not linear and not quadratic and not constraints:
        linear = [LinearTerm(var=names[0], coef=1.0)]
    sense = "maximize" if rng.random() < 0.2 else "minimize"
    ir = IR(
        problem_type="generic",
        sense=sense,
        variables=[Variable(name=nm, meaning=nm) for nm in names],
        objective=Objective(linear=linear, quadratic=quadratic, constant=constant),
        constraints=constraints,
    )
    return validate_ir(ir)


# ===========================================================================
# Fuzz
# ===========================================================================

FUZZ_SEEDS = list(range(1000, 1420))
FRESH_SEEDS = list(range(3000, 3300))  # post-fix batch (QA-08 / QA-13 re-verification)


@pytest.mark.parametrize("seed", FUZZ_SEEDS)
def test_fuzz_random_ir(seed: int) -> None:
    ir = random_ir(seed)
    check_instance(ir, S(), random.Random(seed), tag=f"seed={seed}")


@pytest.mark.parametrize("seed", FRESH_SEEDS)
def test_fuzz_fresh_seeds_float_artifact_T3(seed: int) -> None:
    """Post-fix re-verification on seeds never used before: the model-level
    certificate is never true while any float ground state decodes to a
    non-optimal IR point, and never true without float_resolution_ok True."""
    ir = random_ir(seed)
    obs = check_instance(ir, S(), random.Random(seed), tag=f"fresh seed={seed}", n_random_bits=60)
    if "error" in obs or not obs.get("enumerated"):
        return
    cm = compile_ir(ir, settings=S())
    if not cm.verification["separation_certified"]:
        return
    assert cm.verification["float_resolution_ok"] is True
    if obs.get("infeasible_model"):
        # T3's precondition ("the IR has at least one feasible assignment") does
        # not hold: certification is vacuous.  The compile must SAY so — this is
        # what stops a consumer reading the model-level flag alone (QA-21).
        assert cm.verification["feasible_exists"] is False
        assert any("no assignment satisfies" in w for w in cm.warnings)
        return
    # feasible + certified: every float ground state is an exact IR optimum
    # (already asserted inside check_instance; re-stated here explicitly)
    assert obs.get("ground_state_optimal") is True and obs["n_float_min"] >= 1


def test_fuzz_batch_statistics_and_budget() -> None:
    """Coverage sanity: the generator actually hits every path, and the whole
    batch of 420 instances stays well inside the two-minute budget."""
    t0 = time.perf_counter()
    stats = {"errors": 0, "enumerated": 0, "infeasible_model": 0, "uncertified": 0,
             "float_decertified": 0, "double_constraint": 0, "hint": 0, "maximize": 0,
             "slack_groups": 0, "ground_state_wrong_uncertified": 0, "cast_diff_seen": 0}
    for seed in FUZZ_SEEDS:
        ir = random_ir(seed)
        stats["maximize"] += ir.original_sense == "maximize"
        stats["hint"] += any(c.penalty_hint is not None for c in ir.constraints)
        obs = check_instance(ir, S(), random.Random(seed), tag=f"seed={seed}", n_random_bits=40)
        if "error" in obs:
            stats["errors"] += 1
            continue
        stats["enumerated"] += obs.get("enumerated", False)
        stats["infeasible_model"] += obs.get("infeasible_model", False)
        stats["float_decertified"] += bool(obs["float_decertified"])
        stats["cast_diff_seen"] += obs["float_diff_over_cast_bound"]
        if obs.get("ground_state_optimal") is False:
            stats["ground_state_wrong_uncertified"] += 1
    elapsed = time.perf_counter() - t0
    print("\nfuzz batch stats:", json.dumps(stats), f"elapsed={elapsed:.1f}s")
    assert stats["errors"] >= 10
    assert stats["enumerated"] >= 250
    assert stats["infeasible_model"] >= 3
    assert elapsed < 100


# ===========================================================================
# Named attacks (mandate list)
# ===========================================================================


def mk(names: list[str], *, lin=None, quad=None, const: float = 0.0, cons=(), sense="minimize") -> IR:
    return validate_ir(IR(
        problem_type="generic",
        sense=sense,
        variables=[Variable(name=n, meaning=n) for n in names],
        objective=Objective(
            linear=[LinearTerm(var=v, coef=c) for v, c in (lin or [])],
            quadratic=[QuadraticTerm(var_a=a, var_b=b, coef=c) for a, b, c in (quad or [])],
            constant=const,
        ),
        constraints=list(cons),
    ))


def le(label, terms, rhs, hint=None, type_="linear_le"):
    return Constraint(label=label, type=type_, terms=[LinearTerm(var=v, coef=c) for v, c in terms], rhs=rhs, penalty_hint=hint)


def ge(label, terms, rhs, hint=None):
    return le(label, terms, rhs, hint, "linear_ge")


def eq(label, terms, rhs, hint=None):
    return le(label, terms, rhs, hint, "linear_eq")


def mirror_ge(c: Constraint) -> Constraint:
    """The linear_ge that is mathematically the same constraint as ``c`` (linear_le)."""
    assert c.type == "linear_le"
    return Constraint(label=c.label, type="linear_ge", terms=[LinearTerm(var=t.var, coef=-t.coef) for t in c.terms],
                      rhs=-c.rhs, penalty_hint=c.penalty_hint)


def run(ir: IR, seed: int = 7, **kw) -> tuple[Any, Findings]:
    settings = kw.pop("settings", S())
    obs = check_instance(ir, settings, random.Random(seed), tag=f"attack seed={seed}", **kw)
    cm = compile_ir(ir, settings=settings) if "error" not in obs else None
    return cm, obs


def assert_le_ge_mirror(ir_le: IR, seed: int = 11, settings: Settings = None) -> None:
    """Every linear_le case gets its linear_ge mirror: identical BQM/offset/report."""
    settings = settings or S()
    ir_ge = ir_le.model_copy(update={"constraints": [mirror_ge(c) if c.type == "linear_le" else c for c in ir_le.constraints]})
    check_instance(ir_ge, settings, random.Random(seed), tag="ge-mirror")
    a = compile_ir(ir_le, settings=settings)
    b = compile_ir(ir_ge, settings=settings)
    assert a.bqm == b.bqm and a.offset_exact == b.offset_exact and a.norm_scale == b.norm_scale
    ra = [dict(e, type=None) for e in a.penalty_report]
    rb = [dict(e, type=None) for e in b.penalty_report]
    assert ra == rb


def test_attack_capacities_0_1_0_2_0_3_snap_and_certify() -> None:
    names = ["a", "b", "c"]
    ir = mk(names, lin=[("a", -1.0), ("b", -1.0), ("c", -1.0)],
            cons=[le("cap", [("a", 0.1), ("b", 0.2), ("c", 0.3)], 0.3)])
    cm, obs = run(ir)
    assert cm.penalty_report[0]["scale_d"] == 10 and cm.penalty_report[0]["separation_certified"] is True
    assert cm.verification["separation_certified"] is True
    assert cm.verification["granularity"][0]["snapped"] is True
    # 0.1 + 0.2 <= 0.3 is feasible under the declared semantics: a=b=1 or c=1 tie
    opt, argmins, _ = brute_force(ir)
    assert opt == -2 and {"a": 1, "b": 1, "c": 0} in argmins
    assert_le_ge_mirror(ir)


def test_attack_one_third_float_snaps_and_stays_faithful() -> None:
    """1/3 as a float DOES snap (to 1/3, d = 3); a random double does not and
    must be flagged (not silent) while T1 still holds."""
    names = ["a", "b"]
    ir = mk(names, lin=[("a", -1.0), ("b", -2.0)], cons=[le("third", [("a", 1 / 3), ("b", 1 / 3)], 0.5)])
    cm, _ = run(ir)
    assert snap(1 / 3) == Fraction(1, 3)
    assert cm.penalty_report[0]["scale_d"] == 3 and cm.penalty_report[0]["separation_certified"] is True
    opt, argmins, _ = brute_force(ir)
    assert opt == -2 and argmins == [{"a": 0, "b": 1}]
    assert_le_ge_mirror(ir)
    # truly non-snappable double: flagged, uncertified, faithful
    bad = 0.7234981723498172
    assert snap(bad) == Fraction(bad) and Fraction(bad).denominator > SNAP_DENOM
    ir2 = mk(names, lin=[("a", -1.0), ("b", -2.0)], cons=[le("odd", [("a", bad), ("b", bad)], 1.0)])
    cm2, obs2 = run(ir2)
    assert cm2.penalty_report[0]["separation_certified"] is False and cm2.penalty_report[0]["scale_d"] == 1
    assert any("could not be scaled" in w for w in cm2.warnings)
    assert cm2.verification["granularity"][0]["scaled"] is False
    assert cm2.verification["separation_certified"] is False
    assert_le_ge_mirror(ir2)


def test_attack_coefficients_past_int_scale_cap() -> None:
    names = ["a", "b"]
    ir = mk(names, lin=[("a", -1.0), ("b", -1.0)], cons=[le("big", [("a", 1234567890.5), ("b", 1.0)], 1234567891.0)])
    cm, _ = run(ir, settings=S())
    e = cm.penalty_report[0]
    assert e["scale_d"] == 1 and e["separation_certified"] is False and e["margin"] is None
    assert any("exceeds the cap" in w for w in cm.warnings)
    # an INTEGER coefficient past a small cap: over-conservative but honest
    ir2 = mk(names, lin=[("a", -1.0), ("b", -1.0)], cons=[le("big", [("a", 150.0), ("b", 1.0)], 150.0)])
    cm2, _ = run(ir2, settings=S(int_scale_cap=100))
    assert cm2.penalty_report[0]["separation_certified"] is False
    assert_le_ge_mirror(ir2, settings=S(int_scale_cap=100))


def test_attack_slack_width_past_slack_max_bits() -> None:
    """U = 20 needs 5 bits; cap 3 -> slack capped at 7, uncertified with a
    warning; the true optimum (a=b=0) is unreachable without penalty and the
    compiler must SAY the ground state is wrong."""
    names = ["a", "b"]
    ir = mk(names, lin=[("a", 1.0), ("b", 1.0)], cons=[le("room", [("a", 1.0), ("b", 20.0)], 20.0)])
    settings = S(slack_max_bits=3)
    cm, obs = run(ir, settings=settings)
    e = cm.penalty_report[0]
    assert e["slack_bits"] == 3 and e["separation_certified"] is False
    assert cm.variable_map.slack_groups[0].upper == 7
    assert any("slack range" in w for w in cm.warnings)
    assert cm.verification["ground_state_optimal"] is False and cm.verification["separation_certified"] is False
    assert obs["ground_state_optimal"] is False
    assert_le_ge_mirror(ir, settings=settings)
    # uncapped: certified and correct
    cm_ok, obs_ok = run(ir)
    assert cm_ok.penalty_report[0]["slack_bits"] == 5 and obs_ok["ground_state_optimal"] is True


def test_attack_penalty_hint_just_below_and_above_certified_minimum() -> None:
    """minimize -a - b ; a + b <= 1 has UB = 0, LB = -2, rng = 2, d = 1, one slack bit.
    hint = 2 (M = rng): margin 0 -> uncertified; hint = 3 = (rng+1)/d²: certified;
    hint = 0.5: the infeasible point a=b=1 wins (-2 + 0.5 < -1) and the compiler
    must report ground_state_optimal False."""
    names = ["a", "b"]

    def ir_with(hint):
        return mk(names, lin=[("a", -1.0), ("b", -1.0)], cons=[le("cap", [("a", 1.0), ("b", 1.0)], 1.0, hint)])

    below, obs_b = run(ir_with(2.0))
    assert below.penalty_report[0]["separation_certified"] is False and below.penalty_report[0]["margin"] == 0.0
    assert any("Raise penalty_hint to at least 3" in w for w in below.warnings), below.warnings
    assert below.verification["separation_certified"] is False
    above, obs_a = run(ir_with(3.0))
    assert above.penalty_report[0]["separation_certified"] is True and above.penalty_report[0]["margin"] == 1.0
    assert above.penalty_report[0]["method"] == "hint" and above.penalty_report[0]["M"] == 3.0
    assert obs_a["ground_state_optimal"] is True and above.verification["separation_certified"] is True
    low, obs_low = run(ir_with(0.5))
    assert low.verification["ground_state_optimal"] is False and obs_low["ground_state_optimal"] is False
    assert low.verification["separation_certified"] is False
    assert any("exhaustive check: the QUBO ground state is not the true optimum" in w for w in low.warnings)
    # scaled units: 0.1a + 0.1b <= 0.1 has d = 10 -> the hint threshold divides by 100
    ir_dec = mk(names, lin=[("a", -1.0), ("b", -1.0)], cons=[le("cap", [("a", 0.1), ("b", 0.1)], 0.1, 0.02)])
    cm_dec, _ = run(ir_dec)
    assert cm_dec.penalty_report[0]["M"] == 2.0 and cm_dec.penalty_report[0]["separation_certified"] is False
    assert any("at least 0.03" in w for w in cm_dec.warnings), cm_dec.warnings
    ir_dec2 = ir_dec.model_copy(update={"constraints": [le("cap", [("a", 0.1), ("b", 0.1)], 0.1, 0.03)]})
    cm_dec2, obs_dec2 = run(ir_dec2)
    assert cm_dec2.penalty_report[0]["M"] == 3.0 and cm_dec2.penalty_report[0]["separation_certified"] is True
    assert obs_dec2["ground_state_optimal"] is True
    assert_le_ge_mirror(ir_with(2.0))
    assert_le_ge_mirror(ir_with(0.5))


def test_attack_penalty_alpha_exactly_one_and_below() -> None:
    names = ["a", "b", "c"]
    ir = mk(names, lin=[("a", -3.0), ("b", 2.0), ("c", -1.0)], quad=[("a", "c", 1.5)],
            cons=[Constraint(label="oh", type="one_hot", group=names)])
    cm, obs = run(ir, settings=S(penalty_alpha=1.0))
    assert cm.penalty_report[0]["M"] == 8.5 and cm.penalty_report[0]["margin"] == 1.0
    assert cm.verification["separation_certified"] is True and obs["ground_state_optimal"] is True
    with pytest.raises(Exception):
        S(penalty_alpha=0.999)  # pydantic ge=1 guard
    settings = S(penalty_alpha=1.0)
    object.__setattr__(settings, "penalty_alpha", 0.5)  # bypass pydantic to hit the compiler's own guard
    with pytest.raises(CompileError) as ei:
        compile_ir(ir, settings=settings)
    assert ei.value.details["reason"] == "PRECONDITION_FAILED"


def test_attack_all_negative_objective_lb_dominates() -> None:
    names = ["a", "b", "c", "d"]
    ir = mk(names, lin=[(n, -float(i + 1)) for i, n in enumerate(names)], quad=[("a", "b", -2.5), ("c", "d", -0.5)],
            cons=[Constraint(label="pick2", type="exactly_k", group=names, k=2)])
    cm, obs = run(ir)
    assert cm.penalty_report[0]["M"] == 14.0  # UB = 0, LB = -13
    assert obs["ground_state_optimal"] is True
    opt, argmins, _ = brute_force(ir)
    assert opt == Fraction(-15, 2) and argmins == [{"a": 0, "b": 0, "c": 1, "d": 1}]


def test_attack_constant_only_objective() -> None:
    names = ["a", "b"]
    ir = mk(names, const=5.25, cons=[Constraint(label="oh", type="one_hot", group=names)])
    cm, obs = run(ir)
    assert cm.penalty_report[0]["M"] == 1.0  # UB = LB = 0
    assert cm.offset_exact == Fraction(21, 4) + 1  # constant + M·B²
    assert obs["ground_state_optimal"] is True
    ir2 = mk(names, const=-1e6, cons=[le("cap", [("a", 1.0), ("b", 1.0)], 1.0)])
    cm2, obs2 = run(ir2)
    assert obs2["ground_state_optimal"] is True


def test_attack_equality_fractional_rhs_errors() -> None:
    names = ["a", "b"]
    ir = mk(names, lin=[("a", 1.0)], cons=[eq("frac", [("a", 1.0), ("b", 1.0)], 1.5)])
    _, obs = run(ir)
    assert obs.get("error") == "frac"
    with pytest.raises(CompileError) as ei:
        compile_ir(ir, settings=S())
    assert ei.value.details["reason"] == "INFEASIBLE_CONSTRAINT" and ei.value.details["constraint"] == "frac"
    # a fractional rhs that IS reachable must NOT error: 0.5a + 0.5b == 0.5
    ok = mk(names, lin=[("a", 1.0)], cons=[eq("half", [("a", 0.5), ("b", 0.5)], 0.5)])
    cm, obs = run(ok)
    assert "error" not in obs and obs["ground_state_optimal"] is True
    # 1.5a + 1.5b == 1.5 (d = 2, B = 3): feasible
    ok2 = mk(names, lin=[("a", 1.0)], cons=[eq("three_halves", [("a", 1.5), ("b", 1.5)], 1.5)])
    cm2, obs2 = run(ok2)
    assert obs2["ground_state_optimal"] is True


def test_attack_linear_le_rhs_2_5_floored() -> None:
    names = ["a", "b", "c"]
    ir = mk(names, lin=[("a", -1.0), ("b", -1.0), ("c", -1.0)], cons=[le("cap", [("a", 1.0), ("b", 1.0), ("c", 1.0)], 2.5)])
    cm, obs = run(ir)
    assert cm.variable_map.slack_groups[0].upper == 2  # floor(2.5) - 0
    assert obs["ground_state_optimal"] is True
    opt, _, _ = brute_force(ir)
    assert opt == -2
    assert_le_ge_mirror(ir)


def test_attack_min_lhs_greater_than_B() -> None:
    names = ["a", "b"]
    ir = mk(names, lin=[("a", 1.0)], cons=[le("imp", [("a", -2.0), ("b", 3.0)], -3.0)])
    _, obs = run(ir)
    assert obs.get("error") == "imp"
    with pytest.raises(CompileError) as ei:
        compile_ir(ir, settings=S())
    d = ei.value.details
    assert d["reason"] == "INFEASIBLE_CONSTRAINT" and d["min_lhs"] == -2 and d["rhs"] == -3
    # the ge mirror errors identically
    ir_ge = ir.model_copy(update={"constraints": [mirror_ge(ir.constraints[0])]})
    with pytest.raises(CompileError) as ei2:
        compile_ir(ir_ge, settings=S())
    assert ei2.value.details["reason"] == "INFEASIBLE_CONSTRAINT"


def test_attack_U_zero_through_linear_le() -> None:
    names = ["a", "b", "c"]
    # a + b <= 0 forces a = b = 0 with zero slack bits
    ir = mk(names, lin=[("a", -1.0), ("b", -1.0), ("c", -1.0)], cons=[le("zero", [("a", 1.0), ("b", 1.0)], 0.0)])
    cm, obs = run(ir)
    assert cm.penalty_report[0]["slack_bits"] == 0 and cm.n_binary_vars == 3
    assert cm.penalty_report[0]["separation_certified"] is True and obs["ground_state_optimal"] is True
    assert brute_force(ir)[1] == [{"a": 0, "b": 0, "c": 1}]
    # -a - b <= -2 forces a = b = 1, U = 0 too
    ir2 = mk(names, lin=[("a", 1.0), ("b", 1.0), ("c", 1.0)], cons=[le("force", [("a", -1.0), ("b", -1.0)], -2.0)])
    cm2, obs2 = run(ir2)
    assert cm2.penalty_report[0]["slack_bits"] == 0 and obs2["ground_state_optimal"] is True
    assert brute_force(ir2)[1] == [{"a": 1, "b": 1, "c": 0}]
    assert_le_ge_mirror(ir)
    assert_le_ge_mirror(ir2)


def test_attack_portfolio_covariance_dynamic_range() -> None:
    """Covariance entries spanning 1e-6 .. 1e3 in the objective (the SPEC § 13
    stressor): dynamic-range warning, snap behaviour, T3 by brute force."""
    rng = random.Random(3)
    n = 6
    names = [f"asset{i}" for i in range(n)]
    mags = [1e-6, 1e-5, 1e-3, 1e-1, 1e1, 1e3]
    cov = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            v = mags[(i + j) % n] * rng.choice((1, 2, 5))
            cov[i][j] = cov[j][i] = v
    returns = [float(Fraction(rng.randint(1, 30), 100)) for _ in range(n)]
    quad = [(names[i], names[j], 0.5 * cov[i][j]) for i in range(n) for j in range(i, n)]  # includes (i,i) self-pairs
    ir = mk(names, lin=[(names[i], -returns[i]) for i in range(n)], quad=quad,
            cons=[Constraint(label="budget", type="exactly_k", group=names, k=2)])
    cm, obs = run(ir)
    assert cm.verification["granularity"][0]["scale_d"] == 1
    assert obs["ground_state_optimal"] is True
    assert cm.verification["separation_certified"] is True, cm.warnings
    # OBSERVATION (QA-12): the dynamic-range diagnostic is measured on the
    # penalized polynomial, where every coefficient is dominated by M ~ 1.2e4,
    # so the raw 5e9 covariance range collapses to ~1.5 and NO warning fires.
    raw = [abs(snap(q.coef)) for q in ir.objective.quadratic if q.coef]
    raw_range = max(raw) / min(raw)
    summary = cm.to_summary_dict()
    print(f"portfolio: raw covariance range {float(raw_range):.3g}, QUBO dynamic_range {summary['dynamic_range']:.3g}, "
          f"warnings={cm.warnings}")
    assert raw_range > 10**6
    assert not any("dynamic range" in w for w in cm.warnings)
    # without the budget penalty the same objective DOES trip the warning
    ir_free = mk(names, lin=[(names[i], -returns[i]) for i in range(n)], quad=quad)
    cm_free, obs_free = run(ir_free)
    assert any("dynamic range" in w for w in cm_free.warnings), cm_free.warnings
    assert obs_free["ground_state_optimal"] is True
    # snap behaviour: 1e-6 -> 1/10^6 snaps (denominator == cap); 5e-7 = 0.5·1e-6
    # needs denominator 2·10^6 > snap_max_denom and stays the exact dyadic
    # (harmless in the objective, but it would force the unscaled path in a constraint)
    assert snap(1e-6) == Fraction(1, 10**6) and snap(2.5e-6) == Fraction(1, 400000)
    assert snap(5e-7) == Fraction(5e-7) and Fraction(5e-7).denominator == 2**73
    unsnapped = sorted({q.coef for q in ir.objective.quadratic if snap(q.coef).denominator > SNAP_DENOM})
    print("portfolio: objective entries kept as raw dyadics:", unsnapped)
    # the same covariance as a linear_le budget constraint: 1e-6 .. 1e3 forces d = 1e6
    ir2 = mk(names, lin=[(names[i], -returns[i]) for i in range(n)],
             cons=[le("risk_cap", [(names[i], cov[i][i]) for i in range(n)], 1e3)])
    cm2, obs2 = run(ir2)
    e = cm2.penalty_report[0]
    assert e["scale_d"] == 10**6
    print("portfolio risk_cap:", e, cm2.warnings)
    # T1/T2 hold regardless; certificate must be honest about its own float image
    if not e["separation_certified"]:
        assert any("float precision" in w for w in cm2.warnings)
    else:
        assert obs2["ground_state_optimal"] is True


def knapsack_ir(n: int, seed: int, decimals: int = 2, capacity_frac: Fraction = Fraction(1, 2)) -> IR:
    rng = random.Random(seed)
    names = [f"item{i}" for i in range(n)]
    scale = 10**decimals
    weights = [Fraction(rng.randint(1, 9 * scale), scale) for _ in range(n)]
    values = [float(rng.randint(1, 50)) for _ in range(n)]
    cap = float(Fraction(int(sum(weights) * capacity_frac * scale), scale))
    return mk(names, lin=[(names[i], -values[i]) for i in range(n)],
              cons=[le("capacity", [(names[i], float(weights[i])) for i in range(n)], cap)])


def test_attack_N16_boundary_exhaustive_and_N17_no_exhaustive() -> None:
    # N = 16: 12 one_hot-free items + 4 slack bits -> exhaustive True
    ir16 = mk([f"x{i}" for i in range(12)], lin=[(f"x{i}", -float(i + 1)) for i in range(12)],
              cons=[le("cap", [(f"x{i}", 1.0) for i in range(12)], 11.0)])  # U = 11 -> 4 bits
    cm16 = compile_ir(ir16, settings=S())
    assert cm16.n_binary_vars == 16 and cm16.verification["exhaustive"] is True
    assert cm16.verification["ground_state_optimal"] is True and cm16.verification["feasible_exists"] is True
    assert cm16.verification["float_resolution_basis"] == "exhaustive"
    # verify by my own enumeration on the float artifact (2^16)
    check_instance(ir16, S(), random.Random(16), tag="N16", enumerate_max=16)
    # N = 17: one more item, same slack -> exhaustive False, certificate stays conditional
    ir17 = mk([f"x{i}" for i in range(13)], lin=[(f"x{i}", -float(i + 1)) for i in range(13)],
              cons=[le("cap", [(f"x{i}", 1.0) for i in range(13)], 11.0)])
    cm17 = compile_ir(ir17, settings=S())
    assert cm17.n_binary_vars == 17 and cm17.verification["exhaustive"] is False
    assert cm17.verification["ground_state_optimal"] is None and cm17.verification["feasible_exists"] is None
    assert cm17.verification["float_resolution_basis"] == "objective_granularity"
    check_instance(ir17, S(), random.Random(17), tag="N17", enumerate_max=17)
    # N = 17 with an UNSATISFIABLE integer equality (all-even coefficients,
    # odd rhs).  This used to be the compiler's blind spot: above the
    # exhaustive size it could only decline to CLAIM feasibility
    # (feasible_exists None) and would still hand the solver a model whose
    # penalty can never vanish.  The subset-sum reachability precheck decides
    # it in O(n · span) at ANY size, so the compile now fails outright.
    ir_odd = mk([f"x{i}" for i in range(17)], lin=[(f"x{i}", 1.0) for i in range(17)],
                cons=[eq("parity", [(f"x{i}", 2.0) for i in range(17)], 17.0)])
    with pytest.raises(CompileError) as ei_odd:
        compile_ir(ir_odd, settings=S())
    assert ei_odd.value.details["reason"] == "UNREACHABLE_EQUALITY"
    assert ei_odd.value.details["constraint"] == "parity"
    # the neighbours it names are the true lattice neighbours of 17
    assert ei_odd.value.details["nearest_reachable_below"] == 16
    assert ei_odd.value.details["nearest_reachable_above"] == 18
    # brute force on a shrunken copy agrees the shape is unsatisfiable
    assert brute_force(ir_odd.model_copy(update={"variables": ir_odd.variables[:8], "constraints": [eq("parity", [(f"x{i}", 2.0) for i in range(8)], 17.0)], "objective": Objective(linear=[LinearTerm(var=f"x{i}", coef=1.0) for i in range(8)])}))[0] is None
    # ... and at N = 16, where the exhaustive pass could also have caught it,
    # the precheck still gets there first (before any model is assembled)
    ir_odd16 = mk([f"x{i}" for i in range(16)], lin=[(f"x{i}", 1.0) for i in range(16)],
                  cons=[eq("parity", [(f"x{i}", 2.0) for i in range(16)], 15.0)])
    with pytest.raises(CompileError) as ei_odd16:
        compile_ir(ir_odd16, settings=S())
    assert ei_odd16.value.details["reason"] == "UNREACHABLE_EQUALITY"
    # a model that IS satisfiable but whose infeasibility could only be seen
    # exhaustively still reports feasible_exists honestly at N = 16
    ir_pair16 = mk([f"x{i}" for i in range(16)], lin=[(f"x{i}", 1.0) for i in range(16)],
                   cons=[eq("even", [(f"x{i}", 2.0) for i in range(16)], 16.0),
                         eq("odd_too", [(f"x{i}", 4.0) for i in range(16)], 4.0)])
    cm_pair16 = compile_ir(ir_pair16, settings=S())
    assert cm_pair16.verification["feasible_exists"] is False
    assert any("no assignment satisfies" in w for w in cm_pair16.warnings)


def test_attack_N17_non_decimal_objective_float_tie_certified() -> None:
    """Two feasible points whose objectives differ by one ulp collapse to the
    SAME float coefficient after normalization.  At N <= 16 the compiler
    notices (float_resolution_ok False -> decertified).  At N = 17 there is no
    exhaustive pass, float_resolution_ok is None and the model ships
    separation_certified=True although a float ground state decodes to a
    sub-optimal point (by one ulp, below optimality_tolerance).

    Rebased: the original pair 1.0 / 1.0 + 2^-51 is now READ AS 1 / 1 by
    snap_fraction rule (2) (float representation noise around a decimal, the
    intended behaviour), so the attack uses two off-grid full-precision
    coefficients one ulp apart, which no noise rule may legitimately merge."""
    base = 1.2345678901234567
    step = Fraction(math.nextafter(base, math.inf)) - Fraction(base)
    for n in (16, 17):
        names = [f"x{i}" for i in range(n)]
        lin = [(names[0], base), (names[1], math.nextafter(base, math.inf))] + [(names[i], 2.0) for i in range(2, n)]
        ir = mk(names, lin=lin, cons=[Constraint(label="oh", type="one_hot", group=names)])
        cm = compile_ir(ir, settings=S())
        assert cm.n_binary_vars == n
        vm = cm.variable_map
        pos = {nm: i for i, nm in enumerate(vm.qubit_names)}
        lin_f = {nm: float(b) for nm, b in cm.bqm.linear.items()}
        assert lin_f[names[0]] == lin_f[names[1]], "the one-ulp gap must vanish in the cast for this attack"
        states = all_states(n)
        e = cm.bqm.energies((states, vm.qubit_names))
        min_rows = np.flatnonzero(e == e.min())
        decoded = [decode(cm, [int(v) for v in states[r]]) for r in min_rows]
        objs = sorted({ir_objective(ir, x) for x in decoded})
        assert len(objs) == 2 and objs[1] - objs[0] == step
        gap = float(objs[1] - objs[0])
        print(f"N={n}: float ground states decode to objectives {[float(o) for o in objs]}, "
              f"separation_certified={cm.verification['separation_certified']}, "
              f"float_resolution_ok={cm.verification['float_resolution_ok']}, "
              f"optimality_tolerance={cm.verification['optimality_tolerance']}")
        assert gap < cm.verification["optimality_tolerance"]
        if n == 16:
            assert cm.verification["float_resolution_ok"] is False
            assert cm.verification["separation_certified"] is False
        else:
            # QA-08 fixed: unknown float resolution no longer licenses the certificate
            assert cm.verification["float_resolution_ok"] is None
            assert cm.verification["separation_certified"] is False
            assert cm.verification["constraints_certified"] is True
            assert any("could not be established" in w for w in cm.warnings), cm.warnings
        # in both cases: no float ground state decoding to a non-optimum ships as certified
        assert not (cm.verification["separation_certified"] and len(objs) > 1)


def test_attack_two_decimal_knapsack_N17_N18_alpha_one_vs_above() -> None:
    """Builder's own 'attack first': 2-decimal weights (d = 100) at N = 17/18.
    Whatever the certificate says, T1/T2 must hold and the certificate must be
    consistent with my float-margin arithmetic."""
    for n, seed in ((13, 1), (14, 2)):
        ir = knapsack_ir(n, seed, decimals=2)
        for alpha in (1.0, 1.0000001, 1.5, 4.0):
            settings = S(penalty_alpha=alpha)
            obs = check_instance(ir, settings, random.Random(seed), tag=f"knap n={n} alpha={alpha}", enumerate_max=0)
            cm = compile_ir(ir, settings=settings)
            e = cm.penalty_report[0]
            print(f"knapsack n={n} N={cm.n_binary_vars} alpha={alpha}: certified={e['separation_certified']} "
                  f"margin={e['margin']} tol={cm.verification['energy_identity_tolerance']:.3g} "
                  f"norm_scale={cm.norm_scale:.3g}")
            assert e["scale_d"] == 100
            tol = Fraction(cm.verification["energy_identity_tolerance"])
            if e["separation_certified"]:
                assert Fraction(e["margin"]) > 2 * tol
            else:
                assert obs["float_decertified"] == ["capacity"]


def test_attack_determinism_byte_identical() -> None:
    for seed in (1003, 1017, 1042, 1111):
        ir = random_ir(seed)
        try:
            a = compile_ir(ir, settings=S())
        except CompileError:
            continue
        b = compile_ir(ir, settings=S())
        assert a.bqm == b.bqm
        assert dict(a.bqm.linear) == dict(b.bqm.linear) and dict(a.bqm.quadratic) == dict(b.bqm.quadratic)
        assert json.dumps(a.penalty_report) == json.dumps(b.penalty_report)
        assert json.dumps(a.to_summary_dict(), sort_keys=True) == json.dumps(b.to_summary_dict(), sort_keys=True)
        assert a.offset_exact == b.offset_exact and a.norm_scale == b.norm_scale and a.warnings == b.warnings
        assert a.variable_map.to_dict() == b.variable_map.to_dict()


def test_attack_ge_mirror_of_random_le_instances() -> None:
    """Every linear_le in 60 random instances rewritten as its linear_ge mirror
    compiles to the identical BQM, offset and report."""
    done = 0
    for seed in range(2000, 2200):
        ir = random_ir(seed, allow_double_in_constraints=False)
        if not any(c.type == "linear_le" for c in ir.constraints):
            continue
        try:
            compile_ir(ir, settings=S())
        except CompileError:
            continue
        assert_le_ge_mirror(ir, seed=seed)
        done += 1
    assert done >= 40


def test_attack_size_guard_counts_slack_bits() -> None:
    ir = mk(["a", "b"], lin=[("a", -1.0)], cons=[le("cap", [("a", 5.0), ("b", 5.0)], 9.0)])  # U = 9 -> 4 slack bits
    cm = compile_ir(ir, settings=S())
    assert cm.n_binary_vars == 6
    with pytest.raises(ProblemTooLargeForTierError) as ei:
        compile_ir(ir, settings=S(), max_vars=5)
    assert ei.value.details["n_binary_vars"] == 6 and ei.value.details["max_vars"] == 5


def test_attack_infeasible_caller_witness_and_feasible_witness() -> None:
    ir = mk(["a", "b"], lin=[("a", -1.0), ("b", -1.0)], cons=[Constraint(label="oh", type="one_hot", group=["a", "b"])])
    with pytest.raises(CompileError) as ei:
        compile_ir(ir, settings=S(), witness={"a": 1, "b": 1})
    assert ei.value.details["reason"] == "COMPILE_VERIFY_FAILED"
    cm = compile_ir(ir, settings=S(), witness={"a": 1, "b": 0})
    assert cm.verification["witness_checked"] is True and cm.verification["witness_source"] == "caller"


def test_attack_unscaled_le_ground_state_prefers_infeasible_point() -> None:
    """Declared limit (2) made concrete: 0.7234981723498172·a <= 0.5 compiles
    on raw rationals with U = 0, so the FEASIBLE point a=0 carries penalty
    M·0.25 while the INFEASIBLE point a=1 carries M·0.0499.  The ground state
    is infeasible; the compiler must flag it (uncertified + ground_state_optimal False)."""
    bad = 0.7234981723498172
    ir = mk(["a"], lin=[("a", 1.0)], cons=[le("odd", [("a", bad)], 0.5)])
    cm, obs = run(ir)
    e = cm.penalty_report[0]
    assert e["separation_certified"] is False and e["slack_bits"] == 0
    assert cm.verification["ground_state_optimal"] is False and obs["ground_state_optimal"] is False
    assert cm.verification["feasible_exists"] is True
    x = decode(cm, [1])
    assert not ir_feasible(ir, x)
