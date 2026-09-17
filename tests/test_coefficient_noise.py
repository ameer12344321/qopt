"""Coefficient representation-noise normalization (``snap_fraction`` rule (2))
and the precision diagnostics that name off-grid coefficients.

Background.  Objective coefficients arriving from customer JSON often carry
float64 representation noise: a source cell of 4.27 is sent as the literal
4.2700000000000005 by pandas or a plain ``json.dumps`` of a computed float64.
Rule (1) — accept ``limit_denominator`` only on an exact float round-trip —
rejected those, the objective granularity became unprovable, the job fell
back to a raw numeric tolerance (observed 8.3e-10) and the warning named
nothing.  The maxcut template compounded it: float ``+=`` over edge weights
left about a third of the node sums one ulp off even for clean literals.

Pinned here:
  * the four observed literals snap to the decimals they were meant to be;
  * rule (1) is untouched: every value that snapped before snaps identically,
    and full-precision random doubles are still read exactly;
  * a coefficient that genuinely carries more decimals than the grid is left
    alone and still fails snapping honestly;
  * signs, zero and tiny magnitudes;
  * a 64-node / 214-edge maxcut compiled from noisy and from clean literals
    is the same model, entry by entry, with no float-precision warning;
  * when snapping still fails the warning names the offending coefficients
    (path, identifier, value, decimal places) and says the cause is
    coefficient precision, not problem size — and the size sentence appears
    only when it is true;
  * end to end over HTTP: the noisy 64-node job carries no float-precision
    warning and ships ``float_resolution_ok: true``.
"""

from __future__ import annotations

import math
import random
import sys
from fractions import Fraction
from typing import Any

import pytest

from app.compiler import compile_ir
from app.compiler.penalties import (
    FLOAT_FAITHFUL_DIGITS,
    decimal_places_needed,
    denoised_coefficients,
    faithful_float,
    is_snappable,
    snap_fraction,
    unsnappable_objective_coefficients,
)
from app.config import Settings
from app.ir.model import (
    IR,
    Constraint,
    IntegerVariable,
    LinearTerm,
    Objective,
    QuadraticTerm,
    Variable,
)
from app.ir.validate import validate_ir
from app.templates.maxcut import MaxCutTemplate
from tests.conftest import OBJECTIVE_TEXT, auth, wait_for_job

SNAP = 10**6

#: (source cell, literal actually sent) — observed on a 214-edge maxcut job.
#: The fourth was reported against a source cell of "4.40"; the literal is
#: the double one ulp below 4.0, i.e. representation noise of 4.00 (4.40 is
#: 0.4 away, which no normalization may bridge), and is treated as such.
OBSERVED = [
    ("4.27", "4.2700000000000005"),
    ("3.12", "3.1199999999999997"),
    ("-27.64", "-27.639999999999997"),
    ("4.00", "3.9999999999999996"),
]


def S(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


def legacy_snap(x: float, denom: int = SNAP) -> Fraction:
    """Rule (1) alone, exactly as the compiler read floats before this change."""
    exact = Fraction(x)
    if exact.denominator == 1 or denom < 1:
        return exact
    cand = exact.limit_denominator(denom)
    return cand if (cand != exact and float(cand) == float(exact)) else exact


def generic_ir(
    n: int,
    linear: list[tuple[str, float]],
    quadratic: list[tuple[str, str, float]] = (),
    constraints: list[Constraint] = (),
    integer_variables: list[IntegerVariable] = (),
) -> IR:
    ir = IR(
        problem_type="generic",
        sense="minimize",
        variables=[Variable(name=f"x_{i}", meaning=f"x_{i}") for i in range(n)],
        integer_variables=list(integer_variables),
        objective=Objective(
            linear=[LinearTerm(var=v, coef=c) for v, c in linear],
            quadratic=[QuadraticTerm(var_a=a, var_b=b, coef=c) for a, b, c in quadratic],
        ),
        constraints=list(constraints),
    )
    return validate_ir(ir)


def one_ulp_off(x: float, rng: random.Random) -> float:
    return math.nextafter(x, math.inf if rng.random() < 0.5 else -math.inf)


def maxcut_dataset(noisy: bool, n_nodes: int = 64, n_edges: int = 214, seed: int = 214) -> dict:
    """A deterministic 64-node / 214-edge graph with 2-decimal weights.  The
    first four edges carry the observed literals verbatim; every other weight
    is sent either clean or perturbed by one ulp (what a float64 round trip
    does).  ``noisy=False`` and ``noisy=True`` describe the SAME graph."""
    rng = random.Random(seed)
    nodes = [f"n{i}" for i in range(n_nodes)]
    seen: set[tuple[int, int]] = set()
    edges = []
    while len(edges) < n_edges:
        u, v = rng.sample(range(n_nodes), 2)
        key = (min(u, v), max(u, v))
        if key in seen:
            continue
        seen.add(key)
        k = len(edges)
        if k < len(OBSERVED):
            clean_lit, noisy_lit = OBSERVED[k]
            clean, noisy_value = float(clean_lit), float(noisy_lit)
        else:
            cents = rng.randint(1, 5000) * (-1 if rng.random() < 0.1 else 1)
            clean = float(f"{cents / 100:.2f}")
            noisy_value = one_ulp_off(clean, rng)
        edges.append({"u": nodes[key[0]], "v": nodes[key[1]], "weight": noisy_value if noisy else clean})
    return {"nodes": nodes, "edges": edges}


def bqm_dicts(cm: Any) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    lin = {str(v): float(b) for v, b in cm.bqm.linear.items()}
    quad = {(str(u), str(v)): float(b) for (u, v), b in cm.bqm.quadratic.items()}
    return lin, quad


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("clean_lit,noisy_lit", OBSERVED)
def test_observed_literals_snap_to_the_decimal_they_were_meant_to_be(clean_lit: str, noisy_lit: str):
    noisy, clean = float(noisy_lit), float(clean_lit)
    assert noisy != clean  # the literals really are different doubles
    assert legacy_snap(noisy).denominator > SNAP  # and rule (1) alone rejects them
    intended = Fraction(clean_lit)  # exact decimal of the source cell
    assert snap_fraction(noisy, SNAP) == intended
    assert snap_fraction(clean, SNAP) == intended  # same reading as the clean literal
    assert is_snappable(noisy, SNAP)
    print(f"{noisy_lit:>22} -> {snap_fraction(noisy, SNAP)}  (legacy rule kept the dyadic {legacy_snap(noisy)})")


def test_faithful_precision_is_derived_from_the_float_type():
    assert FLOAT_FAITHFUL_DIGITS == sys.float_info.dig == 15
    # any decimal of at most 15 significant digits is its own faithful reading
    for lit in ("4.27", "0.1", "123456789.123456", "1e-7", "0.000123", "99.99", "1234567890123.45"):
        assert faithful_float(float(lit)) == float(lit)
    assert faithful_float(4.2700000000000005) == 4.27
    assert faithful_float(3.9999999999999996) == 4.0


def test_rule_one_is_untouched_for_every_value_that_snapped_before():
    """A strict no-op for clean values: the pre-change rule and the new rule
    agree on integers, short decimals, dyadics, thirds, tiny and huge values."""
    values: list[float] = []
    values += [k / 100 for k in range(-500, 501)]
    values += [k / 1000 for k in range(-300, 301, 7)]
    values += [k / 10**6 for k in range(-50, 51, 3)]
    values += [float(k) for k in range(-40, 41)]
    values += [0.75, -0.75, 0.5, 0.125, 1 / 3, -2 / 3, 5 / 7, 0.1, 0.2, 0.3, 1e-6, 2.5e-6, 5e-7]
    values += [1e-300, 5e-324, 1e15 + 0.5, 123456789012.25, 1e22, 0.7234981723498172, math.pi]
    for x in values:
        assert snap_fraction(x, SNAP) == legacy_snap(x), x
    print(f"{len(values)} clean/legacy values: new rule == old rule on every one")


def test_full_precision_random_doubles_are_still_read_exactly():
    """Rule (2) only fires for terminating decimals on the grid; a random
    full-precision double must keep its exact dyadic value (the terminating
    guard is what keeps accidental matches at ~1e-8)."""
    rng = random.Random(2024)
    changed = 0
    for _ in range(4000):
        x = rng.uniform(-3, 3)
        if snap_fraction(x, SNAP) != legacy_snap(x):
            changed += 1
    assert changed == 0
    print("4000 random doubles: 0 read differently from the exact dyadic")


def test_genuinely_finer_precision_is_left_alone_and_fails_honestly():
    for lit in ("0.1234567", "0.12345670000000001", "2.0000001", "0.7234981723498172", "4.27e-10"):
        x = float(lit)
        assert snap_fraction(x, SNAP) == Fraction(x), lit  # untouched: the exact dyadic
        assert not is_snappable(x, SNAP), lit
    assert decimal_places_needed(0.1234567) == 7
    assert decimal_places_needed(0.12345670000000001) == 7  # what it needs once noise is stripped
    assert decimal_places_needed(2.0000001) == 7
    assert decimal_places_needed(4.27) == 2 and decimal_places_needed(4.0) == 0
    assert decimal_places_needed(0.7234981723498172) == 15
    # 6 decimals is the last grid point at the default denominator; 7 is off it
    assert is_snappable(0.123457, SNAP) and not is_snappable(0.1234567, SNAP)


def test_signs_zero_and_small_magnitudes():
    assert snap_fraction(-27.639999999999997, SNAP) == Fraction(-691, 25)
    assert snap_fraction(-0.30000000000000004, SNAP) == Fraction(-3, 10)
    assert snap_fraction(0.0, SNAP) == 0 and snap_fraction(-0.0, SNAP) == 0
    assert snap_fraction(0.30000000000000004, SNAP) == Fraction(3, 10)  # 0.1 + 0.2
    assert snap_fraction(0.9999999999999999, SNAP) == 1 and snap_fraction(-0.9999999999999999, SNAP) == -1
    assert snap_fraction(1.0000000000000002, SNAP) == 1
    assert snap_fraction(0.7500000000000001, SNAP) == Fraction(3, 4)
    # below the grid: NOT snapped to zero, left as the exact dyadic
    assert snap_fraction(4.27e-10, SNAP) == Fraction(4.27e-10) != 0
    assert snap_fraction(4.2700000000000004e-10, SNAP) == Fraction(4.2700000000000004e-10)
    assert snap_fraction(1e-300, SNAP) == Fraction(1e-300)
    assert snap_fraction(5e-324, SNAP) == Fraction(5e-324)  # subnormal: no crash, no change
    # noise on a 6-decimal value (the grid's last point) is recovered too
    assert snap_fraction(math.nextafter(0.000123, math.inf), SNAP) == Fraction(123, 10**6)
    # snapping disabled: nothing is interpreted at all
    assert snap_fraction(4.2700000000000005, 0) == Fraction(4.2700000000000005)


# ---------------------------------------------------------------------------
# compiled models
# ---------------------------------------------------------------------------


def test_noisy_and_clean_maxcut_compile_to_the_identical_model():
    clean, noisy = maxcut_dataset(noisy=False), maxcut_dataset(noisy=True)
    noisy_weights = [e["weight"] for e in noisy["edges"]]
    assert sum(1 for w in noisy_weights if legacy_snap(w).denominator > SNAP) == len(noisy_weights)
    template = MaxCutTemplate()
    ir_clean = validate_ir(template.build_ir(clean))
    ir_noisy = validate_ir(template.build_ir(noisy))
    # the template folds exactly, so the IR itself already agrees...
    assert [(t.var, t.coef) for t in ir_noisy.objective.linear] == [(t.var, t.coef) for t in ir_clean.objective.linear]
    assert [(q.var_a, q.var_b, q.coef) for q in ir_noisy.objective.quadratic] == [
        (q.var_a, q.var_b, q.coef) for q in ir_clean.objective.quadratic
    ]
    assert all(decimal_places_needed(t.coef) <= 2 for t in ir_noisy.objective.linear)
    # ...and so does everything the compiler derives from it
    cm_clean = compile_ir(ir_clean, settings=S())
    cm_noisy = compile_ir(ir_noisy, settings=S())
    lin_c, quad_c = bqm_dicts(cm_clean)
    lin_n, quad_n = bqm_dicts(cm_noisy)
    assert lin_n == lin_c and quad_n == quad_c  # Q matrix, entry by entry, exact floats
    assert cm_noisy.offset == cm_clean.offset and cm_noisy.norm_scale == cm_clean.norm_scale
    assert cm_noisy.exact_polynomial.linear == cm_clean.exact_polynomial.linear
    assert cm_noisy.exact_polynomial.quadratic == cm_clean.exact_polynomial.quadratic
    assert cm_noisy.exact_polynomial.constant == cm_clean.exact_polynomial.constant
    assert cm_noisy.bqm == cm_clean.bqm
    for cm in (cm_clean, cm_noisy):
        assert not any(w.startswith("float precision") for w in cm.warnings), cm.warnings
        v = cm.verification
        assert v["exhaustive"] is False and cm.n_binary_vars == 64
        assert v["float_resolution_ok"] is True and v["float_resolution_basis"] == "objective_granularity"
        assert v["separation_certified"] is True and v["constraints_certified"] is True
        # 2-decimal weights: granularity 1/100, rendered rounded DOWN (a valid lower bound, QA-13)
        assert Fraction(1, 100) * (1 - Fraction(1, 2**50)) <= Fraction(v["objective_granularity"]) <= Fraction(1, 100)
    max_diff = max(
        [abs(lin_n[k] - lin_c[k]) for k in lin_c] + [abs(quad_n[k] - quad_c[k]) for k in quad_c]
    )
    print(
        f"64 nodes / {len(clean['edges'])} edges: {len(lin_c)} linear + {len(quad_c)} quadratic Q entries "
        f"compared, max |noisy - clean| = {max_diff}; warnings(noisy) = {cm_noisy.warnings}; "
        f"optimality_tolerance = {cm_noisy.verification['optimality_tolerance']}"
    )


def test_denoised_coefficients_are_logged_not_warned(monkeypatch):
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr("app.compiler.compile.log_event", lambda event, **kw: events.append((event, kw)) or "")
    ir = generic_ir(3, [("x_0", 4.2700000000000005), ("x_1", 3.1199999999999997), ("x_2", 2.0)])
    cm = compile_ir(ir, settings=S())
    assert not any(w.startswith("float precision") for w in cm.warnings)
    logged = [kw for event, kw in events if event == "coefficients_denoised"]
    assert len(logged) == 1 and logged[0]["count"] == 2
    assert {e["path"] for e in logged[0]["examples"]} == {"objective.linear[0].coef", "objective.linear[1].coef"}
    assert denoised_coefficients(ir, SNAP)[0] == ("objective.linear[0].coef", 4.2700000000000005, Fraction(427, 100))


# ---------------------------------------------------------------------------
# the warning names the offenders and the cause
# ---------------------------------------------------------------------------


def _float_precision_warnings(cm: Any) -> list[str]:
    return [w for w in cm.warnings if w.startswith("float precision")]


def test_precision_failure_names_the_offending_coefficients_not_the_size():
    n = 20  # above the exhaustive-verification size, no constraints
    lin = [(f"x_{i}", 1.0 + i) for i in range(n)]
    lin[3] = ("x_3", 0.1234567)
    ir = generic_ir(n, lin, quadratic=[("x_5", "x_9", 2.0000001), ("x_1", "x_2", -0.5)])
    cm = compile_ir(ir, settings=S())
    v = cm.verification
    assert v["float_resolution_ok"] is None and v["separation_certified"] is False
    assert v["constraints_certified"] is True
    offenders = unsnappable_objective_coefficients(ir, SNAP)
    assert [(o.path, o.identifier, o.value, o.decimal_places) for o in offenders] == [
        ("objective.linear[3].coef", "x_3", 0.1234567, 7),
        ("objective.quadratic[0].coef", "(x_5, x_9)", 2.0000001, 7),
    ]
    warnings = _float_precision_warnings(cm)
    assert len(warnings) == 1
    w = warnings[0]
    print(w)
    assert "2 objective coefficients carry more decimal precision than the snapping grid" in w
    assert "QOPT_SNAP_MAX_DENOM=1000000: at most 6 decimal places" in w
    assert "objective.linear[3].coef x_3 = 0.1234567 (7 decimal places)" in w
    assert "objective.quadratic[0].coef (x_5, x_9) = 2.0000001 (7 decimal places)" in w
    assert "The cause is coefficient precision, not the size of the model" in w
    assert "could not be established" in w and "optimality_tolerance" in w and "still audited" in w
    assert "Round the listed coefficients to at most 6 decimal places" in w
    # the size fact is stated separately, and only because it is true here (N = 20 > 16)
    assert "The model is above the exhaustive-verification size" in w
    assert "not decimal-snappable and the model is above" not in w  # the old conflated sentence is gone


def test_noise_on_a_fine_coefficient_is_reported_with_the_literal_sent():
    n = 18
    literal = 0.12345670000000001  # a 7-decimal value plus float noise: still off the grid
    lin = [(f"x_{i}", 1.0 + i) for i in range(n)]
    lin[7] = ("x_7", literal)
    cm = compile_ir(generic_ir(n, lin), settings=S())
    assert cm.verification["float_resolution_ok"] is None
    (w,) = _float_precision_warnings(cm)
    print(w)
    assert "1 objective coefficient carries more decimal precision" in w
    # the value is shown as the customer would see it in formulation.ir (its repr),
    # with the decimal places it needs once representation noise is stripped
    assert f"objective.linear[7].coef x_7 = {literal!r} (7 decimal places)" in w


def test_size_sentence_is_absent_when_the_exhaustive_pass_settles_it():
    """The same off-grid coefficient at N <= 16: the exhaustive pass decides
    the float resolution directly, so there is nothing to warn about and no
    'above the exhaustive-verification size' sentence anywhere."""
    n = 10
    lin = [(f"x_{i}", 1.0 + i) for i in range(n)]
    lin[3] = ("x_3", 0.1234567)
    cm = compile_ir(generic_ir(n, lin), settings=S())
    v = cm.verification
    assert v["exhaustive"] is True and v["float_resolution_ok"] in (True, False)
    assert v["float_resolution_basis"] == "exhaustive"
    assert not any("could not be established" in w for w in cm.warnings)
    assert not any("exhaustive-verification size" in w for w in cm.warnings)


def test_constraint_precision_failure_names_the_term_and_magnitude_failure_does_not():
    # rhs 1.0 < max lhs 1.1234567, so the constraint is penalized (1.5 would make it vacuous)
    fine = Constraint(label="fine", type="linear_le", terms=[LinearTerm(var="x_0", coef=0.1234567), LinearTerm(var="x_1", coef=1.0)], rhs=1.0)
    cm = compile_ir(generic_ir(2, [("x_0", -1.0), ("x_1", -2.0)], constraints=[fine]), settings=S())
    (w,) = [w for w in cm.warnings if "could not be scaled to integers" in w]
    print(w)
    assert "constraint 'fine'" in w and "penalty_hint" in w
    assert "the cause is coefficient precision, not magnitude" in w
    assert "constraints[0].terms[0].coef x_0 = 0.1234567 (7 decimal places)" in w
    assert "x_1" not in w.split("beyond the snapping grid")[1]  # the clean term is not blamed
    huge = Constraint(label="huge", type="linear_le", terms=[LinearTerm(var="x_0", coef=3e9), LinearTerm(var="x_1", coef=1.0)], rhs=2e9)
    cm2 = compile_ir(generic_ir(2, [("x_0", -1.0), ("x_1", -2.0)], constraints=[huge]), settings=S())
    (w2,) = [w for w in cm2.warnings if "could not be scaled to integers" in w]
    assert "exceeds the cap" in w2 and "coefficient precision" not in w2
    # a noisy constraint coefficient and rhs snap cleanly and certify
    noisy = Constraint(label="cap", type="linear_le", terms=[LinearTerm(var="x_0", coef=4.2700000000000005), LinearTerm(var="x_1", coef=3.1199999999999997)], rhs=3.9999999999999996)
    cm3 = compile_ir(generic_ir(2, [("x_0", -1.0), ("x_1", -2.0)], constraints=[noisy]), settings=S())
    entry = next(e for e in cm3.penalty_report if e["constraint"] == "cap")
    assert entry["scale_d"] == 100 and entry["separation_certified"] is True
    assert cm3.verification["granularity"][0]["snapped"] is True


def test_bounded_integer_resolution_is_not_blamed_on_coefficient_precision():
    """Clean coefficients, but a bounded integer whose fixed-point step
    7/65535 pushes the folded objective off the grid: the warning must name
    the variable and say the coefficients are not at fault."""
    y = IntegerVariable(name="y", meaning="amount", lower=0.0, upper=7.0, bits=16)
    ir = generic_ir(1, [("y", 4.27), ("x_0", 1.0)], integer_variables=[y])
    cm = compile_ir(ir, settings=S())
    assert cm.n_binary_vars == 17 and cm.verification["float_resolution_ok"] is None
    assert unsnappable_objective_coefficients(ir, SNAP) == []
    (w,) = _float_precision_warnings(cm)
    print(w)
    assert "every objective coefficient is decimal-snappable" in w
    assert "bounded integer(s) ['y']" in w
    assert "not a precision problem in your coefficients" in w
    assert "could not be established" in w and "objective.linear" not in w


# ---------------------------------------------------------------------------
# end to end over HTTP
# ---------------------------------------------------------------------------


def test_noisy_64_node_maxcut_job_has_no_float_precision_warning(client, tenants):
    key = tenants["c"]["api_key"]  # artifacts allowed; widest polling budget
    payload = {
        "problem_type": "maxcut",
        "problem_text": OBJECTIVE_TEXT["maxcut"],
        "data": maxcut_dataset(noisy=True),
        "options": {"seed": 42, "time_limit_s": 15},
    }
    r = client.post("/v1/jobs", json=payload, headers=auth(key))
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    status = wait_for_job(client, key, job_id, timeout_s=180, poll_s=0.5)
    assert status["status"] == "succeeded", status
    result = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()
    assert result["status"] == "succeeded" and result["solution"]["feasible"] is True
    float_warnings = [w for w in result["warnings"] if w.startswith("float precision")]
    print("result.warnings:", result["warnings"])
    assert float_warnings == []
    artifacts = client.get(f"/v1/jobs/{job_id}/artifacts", headers=auth(key)).json()
    v = artifacts["verification"]
    print("artifacts.verification:", {k: v[k] for k in ("separation_certified", "constraints_certified", "float_resolution_ok", "float_resolution_basis", "objective_granularity", "optimality_tolerance", "exhaustive")})
    assert v["float_resolution_ok"] is True and v["separation_certified"] is True
    assert v["float_resolution_basis"] == "objective_granularity"
    # the IR the customer sees carries the decimals, not the noise
    ir = artifacts["ir"]
    assert all(decimal_places_needed(t["coef"]) <= 2 for t in ir["objective"]["linear"])
    assert all(decimal_places_needed(q["coef"]) <= 2 for q in ir["objective"]["quadratic"])
