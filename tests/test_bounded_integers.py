"""Bounded integer variables and the equality reachability precheck
(docs/QUBO_CORRECTNESS.md section 2-A and 3-A).

The three acceptance models, each verified independently by exhaustive
enumeration before it was written down here:

* **A** — three entities with bounds (14,19), (24,28), (12,14) at ``k = 1``,
  minimising the sum of squared decided amounts subject to their total being
  exactly 56.  Exercises the fixed-point expansion, the identity ``b² = b``,
  the tight-versus-proven penalty bound, the QUBO and Ising renderings, and
  the feasibility audit reporting the total in DECODED units.
* **B** — two jobs on two machines, one-hot per job, no bounded integers: the
  control that proves nothing about the all-binary path moved.
* **C** — A with an unattainable required total: a named error before any
  model is compiled.

Everything runs offline, seeded, through the same pipeline a customer hits.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from typing import Any, Optional

import dimod
import pytest

from app.compiler import compile_ir
from app.compiler.encodings import IntegerGroup, integer_bit_name, integer_resolution
from app.compiler.penalties import (
    UNREACHABLE_EQUALITY,
    reachable_mask,
    reachable_neighbours,
)
from app.config import Settings
from app.errors import CompileError
from app.ir.model import (
    IR,
    Constraint,
    DecodeSpec,
    IntegerVariable,
    LinearTerm,
    Objective,
    QuadraticTerm,
    Variable,
)
from app.ir.validate import validate_ir
from app.postprocess.baseline import atom_count, enumerate_ir_space
from app.postprocess.feasibility import constraint_forms
from tests.conftest import auth, objective_text

# ---------------------------------------------------------------------------
# model builders
# ---------------------------------------------------------------------------

#: (name, lower, upper) — the entity table Test A's dataset supplies
ENTITIES = (("x1", 14, 19), ("x2", 24, 28), ("x3", 12, 14))


def S(**kw: Any) -> Settings:
    return Settings(_env_file=None, anthropic_api_key=None, **kw)


def model_a(
    *, total: float = 56.0, bits: int = 1, hint: Optional[float] = None
) -> dict[str, Any]:
    """Test A as the customer would send it: one bounded integer per entity,
    a quadratic self-term per amount, one equality on their sum."""
    return {
        "kind": "generic",
        "sense": "minimize",
        "variables": [],
        "integer_variables": [
            {"name": n, "meaning": f"amount decided for entity {n}",
             "lower": float(lo), "upper": float(hi), "bits": bits}
            for n, lo, hi in ENTITIES
        ],
        "objective": {
            "linear": [],
            "quadratic": [
                {"var_a": n, "var_b": n, "coef": 1.0} for n, _, _ in ENTITIES
            ],
            "constant": 0.0,
        },
        "constraints": [
            {
                "label": "total", "type": "linear_eq",
                "terms": [{"var": n, "coef": 1.0} for n, _, _ in ENTITIES],
                "group": None, "rhs": total, "k": None, "penalty_hint": hint,
            }
        ],
        "decode_spec": {"shape": "generic"},
        "assumptions": [],
    }


def ir_a(**kw: Any) -> IR:
    from app.ir.model import Formulation

    return validate_ir(Formulation.model_validate(model_a(**kw)).root.to_ir("template"))


def model_b(hint: Optional[float] = 10.0) -> dict[str, Any]:
    """Test B: assign two jobs to two machines, one-hot per job.
    job 1 costs 3 on A / 7 on B; job 2 costs 5 on A / 2 on B."""
    cost = {"x11": 3.0, "x12": 7.0, "x21": 5.0, "x22": 2.0}
    return {
        "kind": "generic",
        "sense": "minimize",
        "variables": [
            {"name": n, "meaning": f"job {n[1]} runs on machine {n[2]}"} for n in cost
        ],
        "integer_variables": [],
        "objective": {
            "linear": [{"var": n, "coef": c} for n, c in cost.items()],
            "quadratic": [],
            "constant": 0.0,
        },
        "constraints": [
            {"label": "job1", "type": "one_hot", "terms": None,
             "group": ["x11", "x12"], "rhs": None, "k": None, "penalty_hint": hint},
            {"label": "job2", "type": "one_hot", "terms": None,
             "group": ["x21", "x22"], "rhs": None, "k": None, "penalty_hint": hint},
        ],
        "decode_spec": {"shape": "selection"},
        "assumptions": [],
    }


def ir_b(hint: Optional[float] = 10.0) -> IR:
    from app.ir.model import Formulation

    return validate_ir(Formulation.model_validate(model_b(hint)).root.to_ir("template"))


def upper_triangular(cm: Any) -> list[list[float]]:
    """The un-normalized upper-triangular Q the compiled BQM represents."""
    names = cm.variable_map.qubit_names
    n = len(names)
    scale = cm.norm_scale
    q = [[0.0] * n for _ in range(n)]
    for i, name in enumerate(names):
        q[i][i] = float(cm.bqm.linear[name]) * scale
    for (a, b), v in cm.bqm.quadratic.items():
        i, j = sorted((names.index(a), names.index(b)))
        q[i][j] = float(v) * scale
    return q


def ground_states(cm: Any) -> list[dict[str, int]]:
    """Every exact minimiser of the compiled model (dimod, independent path)."""
    sampleset = dimod.ExactSolver().sample(cm.bqm)
    best = sampleset.first.energy
    return [
        {str(k): int(v) for k, v in row.sample.items()}
        for row in sampleset.data(["sample", "energy"])
        if math.isclose(row.energy, best, rel_tol=0, abs_tol=1e-9)
    ]


def report_row(cm: Any, label: str) -> dict[str, Any]:
    return next(e for e in cm.penalty_report if e["constraint"] == label)


# ===========================================================================
# Test A — bounded integers with an equality constraint
# ===========================================================================


def test_a_expansion_matches_the_hand_derivation():
    """After substitution and ``b² = b``::

        objective  = 916 + 165 b1 + 208 b2 + 52 b3
        constraint = 5 b1 + 4 b2 + 2 b3 = 6
    """
    ir = ir_a()
    cm = compile_ir(ir, settings=S())
    vm = cm.variable_map
    # one bit per entity, named so it can never collide with a user variable
    assert vm.qubit_names == [integer_bit_name(n, 0) for n, _, _ in ENTITIES]
    assert vm.n_ir_vars == 0 and vm.n_integer_bits == 3 and vm.n_slack_bits == 0
    assert cm.n_binary_vars == 3

    # the affine form: x_i = LB_i + (UB_i - LB_i)/(2^k - 1) * sum 2^j b_j
    for name, lo, hi in ENTITIES:
        g = vm.integer_group(name)
        assert g.resolution == integer_resolution(lo, hi, 1) == hi - lo
        assert g.decode({}) == lo  # all-zero bits
        assert g.decode({g.bit_names[0]: 1}) == hi  # all-one bits

    # constraint, in scaled integer form: 5 b1 + 4 b2 + 2 b3 = 6
    con = next(c for c in cm.constraint_forms if c.label == "total")
    assert con.scale_d == 1
    assert list(con.coefficients) == [5, 4, 2]
    assert con.rhs == 6
    assert con.lhs_offset == 50 and con.expanded is True

    # objective: the assembled polynomial minus the penalty is the expansion.
    # Read it back by compiling the SAME objective with no constraint at all.
    bare = ir.model_copy(update={"constraints": []})
    poly = compile_ir(bare, settings=S()).exact_polynomial
    assert poly.constant == 916
    assert [poly.linear[i] for i in range(3)] == [165, 208, 52]
    assert poly.quadratic == {}  # every self-pair collapsed by b² = b


def test_a_optimum_amounts_and_objective():
    """Optimum amounts 14 / 28 / 14, total 56, objective 1176."""
    ir = ir_a()
    cm = compile_ir(ir, settings=S())
    states = ground_states(cm)
    assert len(states) == 1
    amounts = cm.variable_map.inverse(states[0])["amounts"]
    assert amounts == {"x1": Fraction(14), "x2": Fraction(28), "x3": Fraction(14)}
    assert sum(amounts.values()) == 56
    assert sum(v * v for v in amounts.values()) == 1176

    # and the independent IR-space enumeration agrees
    enum = enumerate_ir_space(ir, 10**6)
    assert enum["assignments"] == amounts
    assert enum["objective"] == 1176
    assert enum["n_feasible"] == 1 and enum["n_states"] == 8
    assert atom_count(ir) == 3


def test_a_reported_energy_equals_the_objective_exactly():
    """Every penalty vanishes on the feasible set, so the un-scaled energy of
    the optimum IS the objective.  A mismatch means a dropped constant or a
    penalty that does not vanish — the cheapest detector of a broken
    formulation there is, so it is asserted on the nose rather than to a
    tolerance."""
    cm = compile_ir(ir_a(), settings=S())
    bits = ground_states(cm)[0]
    energy = cm.unscale_energy(cm.bqm.energy(bits))
    assert energy == Fraction(1176)  # exact, not approx
    assert isinstance(energy, Fraction)
    # the same identity through the independent penalized-polynomial oracle
    from app.compiler import penalized_energy

    assert penalized_energy(ir_a(), cm, bits) == Fraction(1176)


def test_a_tight_penalty_threshold_is_95_and_the_requirement_is_strict():
    """P* = max over infeasible v of (f* - f(v)) / g(v)^2 = 95, attained at
    b = (1,0,0) where f = 1081 and g = -1.  At P = 95 the model is degenerate:
    (0,1,1) and (1,0,0) both reach 1176, so M > P* must be STRICT."""
    cm = compile_ir(ir_a(), settings=S())
    tight = next(t for t in cm.verification["tight_penalty"] if t["constraint"] == "total")
    assert tight["tight_bound"] == 95.0
    assert tight["separates"] is True

    # P = 95 exactly: two ground states, one of them infeasible
    at_star = compile_ir(ir_a(hint=95.0), settings=S())
    decoded = [at_star.variable_map.inverse(b)["amounts"] for b in ground_states(at_star)]
    totals = sorted(int(sum(d.values())) for d in decoded)
    assert totals == [55, 56], "P* is the exact tie point, not a safe weight"

    # P = 94.9: the infeasible (1,0,0) wins outright and decodes to total 55
    below = compile_ir(ir_a(hint=94.9), settings=S())
    states = ground_states(below)
    assert len(states) == 1
    amounts = below.variable_map.inverse(states[0])["amounts"]
    assert amounts == {"x1": Fraction(19), "x2": Fraction(24), "x3": Fraction(12)}
    assert sum(amounts.values()) == 55
    assert below.verification["ground_state_optimal"] is False
    assert report_row(below, "total")["separation_certified"] is False
    tight_below = next(
        t for t in below.verification["tight_penalty"] if t["constraint"] == "total"
    )
    assert tight_below["separates"] is False and tight_below["tight_bound"] == 95.0


def test_a_compiler_bound_is_reported_next_to_the_tight_one_and_not_replaced():
    """The compiler keeps its PROVEN bound M = alpha*(UB - LB + 1) = 426 and
    reports the tight threshold beside it with the ratio.

    Neither number is silently preferred: an oversized penalty inflates the
    matrix dynamic range (a real concern for the hardware adapter slot), an
    undersized one is a correctness bug, and only the proven bound is
    available above the enumeration sizes where P* can be computed at all."""
    cm = compile_ir(ir_a(), settings=S())
    row = report_row(cm, "total")
    assert row["method"] == "bound" and row["M"] == 426.0
    # UB - LB over the folded objective coefficients: 165 + 208 + 52 = 425
    assert row["margin"] == 1.0  # M - (UB - LB)
    assert row["separation_certified"] is True

    tight = next(t for t in cm.verification["tight_penalty"] if t["constraint"] == "total")
    assert tight["compiler_bound"] == 426.0
    assert tight["compiler_bound_method"] == "bound"
    assert tight["tight_bound"] == 95.0
    assert tight["bound_ratio"] == pytest.approx(426 / 95, rel=1e-12)
    assert 4.4 < tight["bound_ratio"] < 4.6, "roughly 4.5x looser, as derived"
    # the conservative range bound the derivation names, for reference
    assert 425 / 95 == pytest.approx(4.4736, rel=1e-4)

    # the compiler DID NOT adopt the tight bound: the shipped coefficient of
    # b1 is 165 + M*(5^2 - 2*6*5) = 165 - 35 M, and M is 426, not 95
    assert row["M"] != tight["tight_bound"]
    coefficient = float(cm.bqm.linear[integer_bit_name("x1", 0)]) * cm.norm_scale
    assert coefficient == pytest.approx(165 - 35 * 426, rel=1e-12) == pytest.approx(-14745.0)
    assert coefficient != pytest.approx(165 - 35 * 95, rel=1e-12)


def test_a_qubo_matrix_and_conventions_at_p_100():
    """At P = 100 the upper-triangular Q is
    [[-3335, 4000, 2000], [0, -2992, 1600], [0, 0, -1948]] with constant
    916 + 36P = 4516.  The symmetric form halves the off-diagonals."""
    cm = compile_ir(ir_a(hint=100.0), settings=S())
    q = upper_triangular(cm)
    assert q == [[-3335.0, 4000.0, 2000.0], [0.0, -2992.0, 1600.0], [0.0, 0.0, -1948.0]]
    assert cm.offset == 4516.0 == 916 + 36 * 100
    assert cm.offset_exact == Fraction(4516)

    # THE CONVENTION THE SOLVER CONSUMED: dimod BINARY vartype, upper
    # triangular — one entry per unordered pair, the whole coefficient of
    # b_i b_j on it.  The BQM stores no offset; QOPT carries the constant
    # outside it (`cm.offset`), which is why `bqm.offset` is 0.
    assert cm.bqm.vartype is dimod.BINARY
    assert float(cm.bqm.offset) == 0.0
    names = cm.variable_map.qubit_names
    assert len(cm.bqm.quadratic) == 3  # not 6: pairs are not double counted

    # the symmetric form halves each off-diagonal and mirrors it
    sym = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        sym[i][i] = q[i][i]
        for j in range(i + 1, 3):
            sym[i][j] = sym[j][i] = q[i][j] / 2
    assert sym == [
        [-3335.0, 2000.0, 1000.0],
        [2000.0, -2992.0, 800.0],
        [1000.0, 800.0, -1948.0],
    ]
    # both conventions give the same energy on every state, which is the point
    for r in range(8):
        x = [(r >> i) & 1 for i in range(3)]
        upper = sum(q[i][i] * x[i] for i in range(3)) + sum(
            q[i][j] * x[i] * x[j] for i in range(3) for j in range(i + 1, 3)
        )
        symmetric = sum(
            sym[i][j] * x[i] * x[j] for i in range(3) for j in range(3)
        ) - sum(sym[i][i] * x[i] * x[i] for i in range(3)) + sum(
            sym[i][i] * x[i] for i in range(3)
        )
        assert upper == pytest.approx(symmetric, rel=1e-12)
        bits = {n: x[i] for i, n in enumerate(names)}
        assert float(cm.unscale_energy(cm.bqm.energy(bits))) == pytest.approx(
            upper + cm.offset, rel=1e-12
        )


def test_a_ising_form_at_p_100():
    """h = (-167.5, -96, -74); J_01 = 1000, J_02 = 500, J_12 = 400;
    offset -2237.5 — the offset of the BQM ALONE, since QOPT carries the
    QUBO constant (4516) outside the BQM.  -2237.5 + 4516 = 2278.5 is the
    full Ising constant of the penalized polynomial."""
    cm = compile_ir(ir_a(hint=100.0), settings=S())
    scale = cm.norm_scale
    names = cm.variable_map.qubit_names
    h, j, offset = cm.bqm.to_ising()

    assert [float(h[n]) * scale for n in names] == [-167.5, -96.0, -74.0]
    couplings = {
        tuple(sorted((names.index(a), names.index(b)))): float(v) * scale
        for (a, b), v in j.items()
    }
    assert couplings == {(0, 1): 1000.0, (0, 2): 500.0, (1, 2): 400.0}
    assert float(offset) * scale == -2237.5
    assert float(offset) * scale + cm.offset == 2278.5


def test_a_bounds_are_structural_and_the_penalty_report_says_so():
    """No bound may ever appear as a penalty term.  The penalty report carries
    one row per bounded integer stating that, so nobody adds a redundant one."""
    cm = compile_ir(ir_a(), settings=S())
    # exactly one penalized constraint: the equality the customer wrote
    penalized = [e for e in cm.penalty_report if e["M"] != 0.0]
    assert [e["constraint"] for e in penalized] == ["total"]

    for name, lo, hi in ENTITIES:
        row = report_row(cm, f"{name} ∈ [{lo}, {hi}]")
        assert row["type"] == "bounded_integer"
        assert row["M"] == 0.0 and row["method"] == "encoding"
        assert row["slack_bits"] == 0
        assert row["separation_certified"] is True
        assert "no penalty term" in row["note"]
        assert "structurally" in row["note"]

    # structurally: EVERY bitstring decodes inside the declared bounds
    vm = cm.variable_map
    for r in range(1 << cm.n_binary_vars):
        bits = {n: (r >> i) & 1 for i, n in enumerate(vm.qubit_names)}
        for name, lo, hi in ENTITIES:
            assert lo <= vm.inverse(bits)["amounts"][name] <= hi


def test_a_resolution_is_reported_and_a_coarse_grid_warns():
    """Resolution (UB - LB)/(2^k - 1), and a warning when it is coarse enough
    that the discrete optimum may miss the continuous one."""
    cm = compile_ir(ir_a(), settings=S())
    rows = {r["variable"]: r for r in cm.verification["integer_variables"]}
    assert [rows[n]["resolution"] for n, _, _ in ENTITIES] == [5.0, 4.0, 2.0]
    assert all(rows[n]["levels"] == 2 and rows[n]["bits"] == 1 for n, _, _ in ENTITIES)
    assert all(rows[n]["coarse"] is True for n, _, _ in ENTITIES)
    assert all(rows[n]["penalty_terms"] == 0 for n, _, _ in ENTITIES)
    coarse = [w for w in cm.warnings if w.startswith("bounded integer")]
    assert len(coarse) == 3
    assert "resolution of 5" in coarse[0] and "2 reachable amount(s)" in coarse[0]
    assert "Raise its 'bits'" in coarse[0]

    # a fine grid on a span it divides exactly: no warning
    fine = compile_ir(
        validate_ir(
            IR(
                problem_type="generic",
                variables=[],
                integer_variables=[
                    IntegerVariable(name="y", meaning="y", lower=0, upper=7, bits=3)
                ],
                objective=Objective(linear=[LinearTerm(var="y", coef=1.0)]),
                decode_spec=DecodeSpec(shape="generic"),
            )
        ),
        settings=S(),
    )
    assert fine.verification["integer_variables"][0]["resolution"] == 1.0
    assert fine.verification["integer_variables"][0]["coarse"] is False
    assert not [w for w in fine.warnings if w.startswith("bounded integer")]


def test_a_non_integer_grid_warns_separately():
    """5 units across 2 bits gives a step of 5/3: the whole numbers between
    the bounds are unreachable, which is worth saying out loud."""
    ir = validate_ir(
        IR(
            problem_type="generic",
            variables=[],
            integer_variables=[
                IntegerVariable(name="y", meaning="y", lower=14, upper=19, bits=2)
            ],
            objective=Objective(linear=[LinearTerm(var="y", coef=1.0)]),
            decode_spec=DecodeSpec(shape="generic"),
        )
    )
    cm = compile_ir(ir, settings=S())
    row = cm.verification["integer_variables"][0]
    assert row["resolution"] == pytest.approx(5 / 3)
    assert row["integral_grid"] is False and row["coarse"] is True
    g = cm.variable_map.integer_group("y")
    assert [g.decode_level(t) for t in range(4)] == [
        Fraction(14), Fraction(47, 3), Fraction(52, 3), Fraction(19)
    ]
    assert any("non-integer grid" in w for w in cm.warnings)


def test_the_size_guard_counts_n_times_k():
    """n * k must fit QOPT_MAX_VARS — bits are compiled binary variables like
    any other.  The guard is deployment-wide; there is no plan to vary it."""
    from app.errors import ProblemTooLargeForTierError

    ir = ir_a(bits=8)  # 3 * 8 = 24 compiled binaries
    cm = compile_ir(ir, settings=S(), max_vars=24)
    assert cm.n_binary_vars == 24 and cm.n_integer_bits == 24
    with pytest.raises(ProblemTooLargeForTierError) as ei:
        compile_ir(ir, settings=S(), max_vars=23)
    assert ei.value.details == {
        "n_binary_vars": 24, "max_vars": 23, "cap_kind": "deployment", "setting": "QOPT_MAX_VARS",
    }

    # the IR-level cap counts the expansion too
    from app.ir.validate import MAX_VARIABLES, expanded_variable_count, lint_ir

    assert expanded_variable_count(ir) == 24
    wide = IR(
        problem_type="generic",
        variables=[Variable(name="a", meaning="a")],
        integer_variables=[
            IntegerVariable(name=f"y{i}", meaning="y", lower=0, upper=15, bits=16)
            for i in range(16)
        ],
        objective=Objective(linear=[LinearTerm(var="a", coef=1.0)]),
        decode_spec=DecodeSpec(shape="generic"),
    )
    assert expanded_variable_count(wide) == 257 > MAX_VARIABLES
    assert any(i["code"] == "TOO_MANY_EXPANDED_VARIABLES" for i in lint_ir(wide))


# ===========================================================================
# Test B — one-hot, no bounded integers (the all-binary control)
# ===========================================================================


def test_b_one_hot_matrix_and_optimum():
    """At P = 10: Q = [[-7,20,0,0],[0,-3,0,0],[0,0,-5,20],[0,0,0,-8]],
    constant 20.  Optimum (1,0,0,1), energy 5, equal to the true cost 5."""
    cm = compile_ir(ir_b(), settings=S())
    assert cm.n_binary_vars == 4 and cm.n_integer_bits == 0 and cm.n_slack_bits == 0
    assert upper_triangular(cm) == [
        [-7.0, 20.0, 0.0, 0.0],
        [0.0, -3.0, 0.0, 0.0],
        [0.0, 0.0, -5.0, 20.0],
        [0.0, 0.0, 0.0, -8.0],
    ]
    assert cm.offset == 20.0 and cm.offset_exact == Fraction(20)

    states = ground_states(cm)
    assert len(states) == 1
    names = cm.variable_map.qubit_names
    assert [states[0][n] for n in names] == [1, 0, 0, 1]
    assert cm.unscale_energy(cm.bqm.energy(states[0])) == Fraction(5)
    # equal to the true cost: 3 (job 1 on A) + 2 (job 2 on B)
    from app.compiler import evaluate_ir_objective

    assert evaluate_ir_objective(ir_b(), states[0]) == Fraction(5)

    # no bounded integers anywhere in the report
    assert not cm.verification["integer_variables"]
    assert all(e["type"] != "bounded_integer" for e in cm.penalty_report)
    assert all(e["note"] is None for e in cm.penalty_report)


def test_b_all_binary_path_is_byte_identical_to_the_pre_expansion_compile():
    """The expansion is the identity on a model with no bounded integers: an
    IR carrying an empty ``integer_variables`` compiles to exactly the same
    artifact as one that predates the field."""
    ir = ir_b()
    assert ir.integer_variables == []
    cm = compile_ir(ir, settings=S())
    again = compile_ir(ir.model_copy(deep=True), settings=S())
    assert cm.bqm == again.bqm
    assert cm.offset_exact == again.offset_exact
    assert cm.variable_map.to_dict() == again.variable_map.to_dict()
    assert json.dumps(cm.penalty_report) == json.dumps(again.penalty_report)
    assert cm.variable_map.atom_names == cm.variable_map.ir_var_names
    assert cm.variable_map.integer_groups == []


# ===========================================================================
# Test C — reachability
# ===========================================================================


def test_c_unattainable_total_fails_before_compiling():
    """53 cannot be reached: the amounts sit on 50 + {0,2,4,5,6,7,9,11}."""
    with pytest.raises(CompileError) as ei:
        compile_ir(ir_a(total=53.0), settings=S())
    d = ei.value.details
    assert d["reason"] == UNREACHABLE_EQUALITY
    assert d["constraint"] == "total" and d["constraint_type"] == "linear_eq"
    assert d["rhs"] == 53
    assert d["nearest_reachable_below"] == 52 and d["nearest_reachable_above"] == 54
    assert d["after_fixed_point_expansion"] is True
    assert "can never be satisfied" in ei.value.detail
    assert "No model was compiled and no solver was run." in ei.value.detail
    assert "encoding step sizes" in ei.value.detail


def test_c_the_reachable_set_is_exactly_the_enumerated_one():
    """Ground truth by enumeration: the precheck must reject every
    unattainable total in range and accept every attainable one.

    NOTE ON THE BRIEF: the acceptance criteria named 57 as unattainable, but
    57 = 19 + 24 + 14 (b = (1,0,1), step sizes 5 + 2 = 7 on the base 50) and
    the enumeration below proves it.  The unattainable totals in range are
    51, 53, 58 and 60.  A precheck that only rejects is worthless, so both
    directions are pinned here."""
    reachable = sorted(
        {
            sum(lo + (hi - lo) * ((r >> i) & 1) for i, (_, lo, hi) in enumerate(ENTITIES))
            for r in range(8)
        }
    )
    assert reachable == [50, 52, 54, 55, 56, 57, 59, 61]

    for total in range(50, 62):
        if total in reachable:
            cm = compile_ir(ir_a(total=float(total)), settings=S())
            assert cm.verification["feasible_exists"] is True, total
            assert report_row(cm, "total")["reachability"] == "reachable"
        else:
            with pytest.raises(CompileError) as ei:
                compile_ir(ir_a(total=float(total)), settings=S())
            assert ei.value.details["reason"] == UNREACHABLE_EQUALITY, total


def test_c_precheck_also_catches_a_plain_binary_lattice_gap():
    """The precheck is not specific to bounded integers: 5p + 4q + 2r = 3 is
    inside the lhs range [0, 11] and still unattainable."""
    ir = validate_ir(
        IR(
            problem_type="generic",
            variables=[Variable(name=n, meaning=n) for n in ("p", "q", "r")],
            objective=Objective(
                linear=[LinearTerm(var=n, coef=1.0) for n in ("p", "q", "r")]
            ),
            constraints=[
                Constraint(
                    label="lattice", type="linear_eq",
                    terms=[
                        LinearTerm(var="p", coef=5.0),
                        LinearTerm(var="q", coef=4.0),
                        LinearTerm(var="r", coef=2.0),
                    ],
                    rhs=3.0,
                )
            ],
            decode_spec=DecodeSpec(shape="selection"),
        )
    )
    with pytest.raises(CompileError) as ei:
        compile_ir(ir, settings=S())
    assert ei.value.details["reason"] == UNREACHABLE_EQUALITY
    assert ei.value.details["after_fixed_point_expansion"] is False
    assert ei.value.details["nearest_reachable_below"] == 2
    assert ei.value.details["nearest_reachable_above"] == 4


def test_reachability_dp_agrees_with_brute_force():
    """The O(n * rhs) subset-sum DP against exhaustive enumeration, including
    negative coefficients (which shift the window down)."""
    import itertools
    import random

    rng = random.Random(20260904)
    for _ in range(200):
        n = rng.randint(1, 9)
        coefs = [rng.choice([-1, 1]) * rng.randint(1, 12) for _ in range(n)]
        min_lhs = sum(c for c in coefs if c < 0)
        max_lhs = sum(c for c in coefs if c > 0)
        mask = reachable_mask(coefs, min_lhs, max_lhs)
        assert mask is not None
        truth = {
            sum(c for c, b in zip(coefs, bits) if b)
            for bits in itertools.product((0, 1), repeat=n)
        }
        got = {v + min_lhs for v in range(max_lhs - min_lhs + 1) if (mask >> v) & 1}
        assert got == truth, (coefs,)
        # neighbours of an unattainable point really are the closest attainable
        for target in range(min_lhs, max_lhs + 1):
            if target in truth:
                continue
            below, above = reachable_neighbours(mask, target - min_lhs)
            lower = [t for t in truth if t < target]
            higher = [t for t in truth if t > target]
            assert (below + min_lhs if below is not None else None) == (
                max(lower) if lower else None
            )
            assert (above + min_lhs if above is not None else None) == (
                min(higher) if higher else None
            )


def test_reachability_is_skipped_not_guessed_on_a_huge_range():
    """Above the DP's span budget the check records ``skipped`` and the
    compile proceeds — a skipped check never blocks and never claims."""
    from app.compiler.penalties import REACHABILITY_MAX_SPAN

    assert reachable_mask([1, 2], 0, REACHABILITY_MAX_SPAN + 1) is None
    ir = validate_ir(
        IR(
            problem_type="generic",
            variables=[Variable(name=n, meaning=n) for n in ("p", "q")],
            objective=Objective(linear=[LinearTerm(var="p", coef=1.0)]),
            constraints=[
                Constraint(
                    label="wide", type="linear_eq",
                    terms=[
                        LinearTerm(var="p", coef=3.0),
                        LinearTerm(var="q", coef=float(REACHABILITY_MAX_SPAN + 5)),
                    ],
                    rhs=float(REACHABILITY_MAX_SPAN + 8),
                )
            ],
            decode_spec=DecodeSpec(shape="selection"),
        )
    )
    cm = compile_ir(ir, settings=S())
    assert report_row(cm, "wide")["reachability"] == "skipped"


# ===========================================================================
# End to end: the pipeline a customer actually hits
# ===========================================================================


def test_end_to_end_bounded_integers_through_the_api(client, tenants, submit_and_wait):
    """The whole pipeline, offline: formulate -> compile -> solve -> audit ->
    explain, with certificate ``optimal`` and the audit in decoded units."""
    key = tenants["a"]["api_key"]
    payload = {
        "problem_type": "generic",
        "problem_text": objective_text("generic", "minimize"),
        "data": model_a(),
        "options": {"llm": "offline", "seed": 42, "solver": "exact"},
    }
    status, result = submit_and_wait(client, key, payload)
    assert status["status"] == "succeeded", status

    amounts = result["solution"]["domain"]["amounts"]
    assert amounts == {"x1": 14.0, "x2": 28.0, "x3": 14.0}
    assert result["objective_value"] == 1176.0
    assert result["solution"]["feasible"] is True
    assert result["quality"]["certificate"] == "optimal"
    assert result["quality"]["optimal_objective"] == 1176.0

    # the feasibility audit reports the total in DECODED units, not bits
    check = next(c for c in result["solution"]["checks"] if c["label"] == "total")
    assert check == {
        "label": "total", "type": "linear_eq", "relation": "==",
        "lhs": 56.0, "rhs": 56.0, "slack": 0.0, "satisfied": True,
    }
    # solution.assignments carries amounts too, never the bits
    assert result["solution"]["assignments"] == {"x1": 14.0, "x2": 28.0, "x3": 14.0}
    assert not any(k.startswith("__int_") for k in result["solution"]["assignments"])

    # the audit is done against the ORIGINAL constraint, on the amounts
    ir = ir_a()
    form = next(f for f in constraint_forms(ir, 10**6) if f.label == "total")
    assert form.lhs({k: Fraction(v).limit_denominator(10**6) for k, v in amounts.items()}) == 56

    # generic KPIs count binaries as selections and amounts as amounts
    kpis = result["kpis"]
    assert kpis["n_selected"] == 0 and kpis["n_variables"] == 0
    assert kpis["n_integer_variables"] == 3 and kpis["total_amount"] == 56.0


def test_end_to_end_dry_run_preview_reports_the_encoding(client, tenants):
    """``POST /v1/formulate`` shows the resolution, the structural bounds and
    the tight-versus-proven penalty comparison before anything is solved."""
    r = client.post(
        "/v1/formulate",
        json={
            "problem_type": "generic",
            "problem_text": objective_text("generic", "minimize"),
            "data": model_a(),
            "options": {"llm": "offline"},
        },
        headers=auth(tenants["a"]["api_key"]),
    )
    assert r.status_code == 200, r.text
    body = r.json()
    preview = body["compile_preview"]
    assert preview["n_binary_vars"] == 3
    v = preview["verification"]
    assert v["separation_certified"] is True
    assert [row["resolution"] for row in v["integer_variables"]] == [5.0, 4.0, 2.0]
    assert v["tight_penalty"][0]["tight_bound"] == 95.0
    assert v["tight_penalty"][0]["compiler_bound"] == 426.0
    assert any(e["type"] == "bounded_integer" for e in preview["penalty_report"])
    assert any(w.startswith("bounded integer") for w in body["warnings"])
    assert body["ir"]["integer_variables"][0]["bits"] == 1


def test_end_to_end_unreachable_total_fails_the_job_with_the_named_error(
    client, tenants, submit_and_wait
):
    key = tenants["a"]["api_key"]
    status, _ = submit_and_wait(
        client,
        key,
        {
            "problem_type": "generic",
            "problem_text": objective_text("generic", "minimize"),
            "data": model_a(total=53.0),
            "options": {"llm": "offline", "seed": 42},
        },
    )
    assert status["status"] == "failed"
    assert status["error"]["error_code"] == "COMPILE_ERROR"
    assert status["error"]["stage"] == "compiling"
    assert "can never be satisfied" in status["error"]["detail"]


def test_end_to_end_reproducible_and_baseline_still_runs(
    client, tenants, submit_and_wait
):
    """The guarantees the README sells are unchanged on this path: seeded
    reproducibility, a classical baseline, the audit and the caveat."""
    key = tenants["a"]["api_key"]
    payload = {
        "problem_type": "generic",
        "problem_text": objective_text("generic", "minimize"),
        "data": model_a(bits=2),
        "options": {"llm": "offline", "seed": 7, "solver": "annealer"},
    }
    _, first = submit_and_wait(client, key, payload)
    _, second = submit_and_wait(client, key, payload)
    assert first["solution"]["domain"]["amounts"] == second["solution"]["domain"]["amounts"]
    assert first["objective_value"] == second["objective_value"]
    assert first["quality"]["baseline_method"] == "exhaustive"
    assert first["quality"]["baseline_objective"] is not None
    assert "not on quantum hardware" in first["explanation"]["caveat"]
    # 2 bits per entity -> a finer grid than Test A, so a better objective
    assert first["objective_value"] < 1176.0


# ===========================================================================
# Shapes the acceptance models do not cover
# ===========================================================================


def _one_integer_ir(ctype: str, rhs: float, *, lower=2, upper=5, bits=2,
                    sense: str = "minimize", coef: float = 1.0) -> IR:
    return validate_ir(
        IR(
            problem_type="generic", sense=sense, variables=[],
            integer_variables=[
                IntegerVariable(name="y", meaning="amount", lower=lower, upper=upper, bits=bits)
            ],
            objective=Objective(linear=[LinearTerm(var="y", coef=coef)]),
            constraints=[
                Constraint(label="c", type=ctype,
                           terms=[LinearTerm(var="y", coef=1.0)], rhs=rhs)
            ],
            decode_spec=DecodeSpec(shape="generic"),
        )
    )


@pytest.mark.parametrize(
    "ctype,rhs,expect",
    [
        ("linear_le", 1.0, "ranges over [2, 5] but must be at most 1"),
        ("linear_ge", 9.0, "ranges over [2, 5] but must be at least 9"),
        ("linear_eq", 7.0, "ranges over [2, 5] but must equal 7"),
    ],
)
def test_infeasible_messages_are_in_the_customers_units(ctype, rhs, expect):
    """The fixed-point substitution moves a constant onto the right-hand side
    and a ``linear_ge`` is negated on the way in.  Neither may leak into what
    the customer reads: ``y`` ranges over [2, 5], not over the internal
    [-3, 0] of its bits."""
    with pytest.raises(CompileError) as ei:
        compile_ir(_one_integer_ir(ctype, rhs), settings=S())
    assert ei.value.details["reason"] == "INFEASIBLE_CONSTRAINT"
    assert expect in ei.value.detail, ei.value.detail
    assert ei.value.details["min_lhs"] == 2 and ei.value.details["max_lhs"] == 5
    assert ei.value.details["rhs"] == rhs


def test_inequality_over_amounts_gets_slack_and_audits_on_amounts():
    """``linear_le`` over bounded integers: the slack machinery is untouched
    (it sees an ordinary integer-scaled constraint) and the audit still
    reports the left-hand side as an amount."""
    ir = _one_integer_ir("linear_le", 4.0, coef=-1.0)  # minimise -y => push y up
    cm = compile_ir(ir, settings=S())
    assert cm.n_integer_bits == 2
    assert cm.n_slack_bits > 0  # U = 4 - 2 = 2 in scaled units
    assert cm.variable_map.slack_groups[0].label == "c"
    assert cm.verification["separation_certified"] is True

    states = ground_states(cm)
    amounts = cm.variable_map.inverse(states[0])["amounts"]
    assert amounts == {"y": Fraction(4)}  # the largest amount that fits
    form = next(f for f in constraint_forms(ir, 10**6) if f.label == "c")
    assert form.lhs(amounts) == 4 and form.is_satisfied(amounts)
    # the slack decodes for the audit trail but never enters feasibility
    assert cm.variable_map.inverse(states[0])["slack"] == {"c": 0}


def test_maximize_over_amounts_round_trips_through_sense_normalization():
    """A maximize model is negated internally and re-negated at the reporting
    boundary; bounded integers ride along unchanged."""
    ir = _one_integer_ir("linear_le", 4.0, sense="maximize")
    assert ir.sense == "minimize" and ir.original_sense == "maximize"
    assert [v.name for v in ir.integer_variables] == ["y"]
    cm = compile_ir(ir, settings=S())
    amounts = cm.variable_map.inverse(ground_states(cm)[0])["amounts"]
    assert amounts == {"y": Fraction(4)}
    enum = enumerate_ir_space(ir, 10**6)
    assert enum["assignments"] == {"y": Fraction(4)}
    assert enum["objective"] == -4  # minimize-normalized; re-negated on report


def test_variable_map_with_integer_groups_survives_the_artifact_round_trip():
    """``variable_map`` is persisted as a job artifact, so its JSON form has to
    reconstruct exactly — including bounds that are not representable as short
    decimals."""
    from app.compiler.encodings import VariableMap

    ir = _one_integer_ir("linear_le", 4.0, lower=0.1, upper=9.7, bits=5)
    cm = compile_ir(ir, settings=S())
    payload = json.loads(json.dumps(cm.variable_map.to_dict()))
    again = VariableMap.from_dict(payload)
    assert again == cm.variable_map
    assert again.qubit_names == cm.variable_map.qubit_names
    g, g2 = cm.variable_map.integer_groups[0], again.integer_groups[0]
    # exact: 0.1 means 1/10 under the shared snapping rule, and it comes back
    assert g.lower == Fraction(1, 10) == g2.lower
    assert g.resolution == g2.resolution
    # every bitstring decodes identically through the reconstructed map
    for t in range(g.levels):
        bits = {n: (t >> j) & 1 for j, n in enumerate(g.bit_names)}
        assert g.decode(bits) == g2.decode(bits)


def test_mixed_binary_and_integer_model_compiles_and_audits():
    """Binaries and bounded integers in one model, including a cross term
    ``x·y`` — an affine form times an atom, which stays quadratic."""
    ir = validate_ir(
        IR(
            problem_type="generic", sense="minimize",
            variables=[Variable(name="x", meaning="switch on")],
            integer_variables=[
                IntegerVariable(name="y", meaning="amount", lower=0, upper=3, bits=2)
            ],
            objective=Objective(
                linear=[LinearTerm(var="x", coef=5.0), LinearTerm(var="y", coef=-2.0)],
                quadratic=[QuadraticTerm(var_a="x", var_b="y", coef=1.0)],
            ),
            constraints=[
                Constraint(label="cap", type="linear_le",
                           terms=[LinearTerm(var="x", coef=1.0), LinearTerm(var="y", coef=1.0)],
                           rhs=3.0)
            ],
            decode_spec=DecodeSpec(shape="selection"),
        )
    )
    cm = compile_ir(ir, settings=S())
    vm = cm.variable_map
    assert vm.ir_var_names == ["x"] and vm.n_integer_bits == 2
    assert vm.atom_names == ["x", "__int_y_0", "__int_y_1"]

    # brute force over the atoms, evaluating the ORIGINAL IR on decoded values
    from app.compiler import evaluate_ir_objective

    best = None
    for r in range(1 << vm.n_atoms):
        bits = {n: (r >> i) & 1 for i, n in enumerate(vm.qubit_names)}
        values = vm.inverse(bits)["values"]
        form = next(f for f in constraint_forms(ir, 10**6) if f.label == "cap")
        if not form.is_satisfied(values):
            continue
        obj = evaluate_ir_objective(ir, values)
        if best is None or obj < best[0]:
            best = (obj, values)
    assert best is not None
    # x = 0, y = 3: objective 5*0 - 2*3 + 0 = -6
    assert best[1] == {"x": 0, "y": Fraction(3)} and best[0] == -6
    got = vm.inverse(ground_states(cm)[0])["values"]
    assert got == best[1]
    assert cm.verification["ground_state_optimal"] is True


def test_repair_holds_amounts_fixed_and_still_re_audits_everything():
    """Repair moves binaries only; a bounded integer is left where the solver
    put it.  That can only make a repair FAIL, never make an infeasible answer
    look feasible, because the full audit still decides."""
    from app.postprocess import repair_candidate

    ir = validate_ir(
        IR(
            problem_type="generic", sense="minimize",
            variables=[Variable(name=n, meaning=n) for n in ("a", "b")],
            integer_variables=[
                IntegerVariable(name="y", meaning="amount", lower=0, upper=3, bits=2)
            ],
            objective=Objective(
                linear=[LinearTerm(var="a", coef=1.0), LinearTerm(var="b", coef=2.0),
                        LinearTerm(var="y", coef=1.0)]
            ),
            constraints=[
                Constraint(label="pick", type="one_hot", group=["a", "b"]),
            ],
            decode_spec=DecodeSpec(shape="selection"),
        )
    )
    # both binaries set (violates the one_hot) and an arbitrary amount
    start = {"a": 1, "b": 1, "y": Fraction(2)}
    out = repair_candidate(ir, start, snap_max_denom=10**6)
    assert out.success is True
    assert out.assignments["y"] == Fraction(2), "the amount was not touched"
    assert (out.assignments["a"], out.assignments["b"]) == (1, 0)
    assert out.audit["feasible"] is True
    assert any(e["action"] == "full_audit" for e in out.log)
