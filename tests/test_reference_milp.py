"""The IR -> MILP converter and HiGHS status mapping (app/postprocess/milp.py).

The fuzz draws at least 300 random IRs with at most 14 atoms (binaries plus
bounded-integer bits) at seed 42: every constraint type, quadratic terms of
both signs (binary x binary, binary x integer, integer x integer, squares,
self-pairs, reversed duplicates), bounded integers on terminating and
non-terminating grids, and right-hand sides that make some models
infeasible.  For each one the MILP's answer, re-checked in exact arithmetic,
must equal brute force exactly: ``enumerate_ir_space`` on every model and an
oracle written here, in ``Fraction`` from the IR's decimal coefficients, on
every model of at most 9 atoms.  Infeasible models must report infeasible.
"""

from __future__ import annotations

import itertools
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from app.compiler import evaluate_ir_objective, ir_constraint_violations
from app.config import Settings
from app.errors import QoptError
from app.ir.model import (
    CONSTRAINT_TYPES,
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
from app.llm.formulator import formulate_from_template
from app.postprocess import milp as milp_module
from app.postprocess.baseline import atom_count, enumerate_ir_space
from app.postprocess.exact_dp import NotApplicable, held_karp, knapsack_dp, tsp_distances
from app.postprocess.milp import (
    build_ir_milp,
    build_tsp_mtz,
    lattice_ceiling,
    solve_milp,
)
from scripts.reference_goldens import TSP_OPTIMA, tsp12_data

SNAP = int(Settings(_env_file=None).snap_max_denom)
COLUMNS = 200_000
N_IRS = 320


def q(x: float) -> Fraction:
    """The decimal an IR number was written as."""
    return Fraction(repr(float(x)))


def check_proof(ir: IR, model, run) -> Fraction:
    """The exact re-check the reference applies: feasible against every
    original constraint, objective recomputed from the IR, and HiGHS's
    optimum confirmed on the objective's integer lattice."""
    assert run.assignments is not None
    assert ir_constraint_violations(ir, run.assignments, snap_max_denom=SNAP) == []
    obj = evaluate_ir_objective(ir, run.assignments, snap_max_denom=SNAP)
    scaled = (obj - model.offset) / model.unit
    assert scaled.denominator == 1, "the objective must sit on its integer lattice"
    assert run.lattice_bound == scaled.numerator, (run.lattice_bound, scaled)
    return obj


# ---------------------------------------------------------------------------
# an oracle independent of QOPT: brute force in Fraction from the IR's decimals
# ---------------------------------------------------------------------------


def oracle(ir: IR):
    """(optimum or None when infeasible) of the minimize-normalized IR."""
    binaries = [v.name for v in ir.variables]
    grids = []
    for v in ir.integer_variables:
        lo, hi, levels = q(v.lower), q(v.upper), (1 << v.bits) - 1
        step = (hi - lo) / levels
        grids.append([lo + step * i for i in range(levels + 1)])
    ints = [v.name for v in ir.integer_variables]

    def holds(c: Constraint, a: dict) -> bool:
        if c.type == "one_hot":
            return sum(a[g] for g in c.group) == 1
        if c.type == "exactly_k":
            return sum(a[g] for g in c.group) == c.k
        lhs = sum((q(t.coef) * a[t.var] for t in c.terms), Fraction(0))
        rhs = q(c.rhs)
        return {"linear_eq": lhs == rhs, "linear_le": lhs <= rhs, "linear_ge": lhs >= rhs}[c.type]

    best = None
    for bits in itertools.product((0, 1), repeat=len(binaries)):
        for amounts in itertools.product(*grids):
            a = dict(zip(binaries, bits))
            a.update(zip(ints, amounts))
            if not all(holds(c, a) for c in ir.constraints):
                continue
            f = q(ir.objective.constant)
            f += sum((q(t.coef) * a[t.var] for t in ir.objective.linear), Fraction(0))
            f += sum((q(t.coef) * a[t.var_a] * a[t.var_b] for t in ir.objective.quadratic), Fraction(0))
            best = f if best is None or f < best else best
    return best


# ---------------------------------------------------------------------------
# the random IR generator
# ---------------------------------------------------------------------------

COEFS = (-5.0, -3.0, -2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.75)
LOWERS = (-3.0, -1.5, 0.0, 0.0, 1.0, 2.5)
SPANS = (0.0, 1.0, 1.5, 2.5, 3.0, 7.0, 10.0)  # step span/(2^bits-1): some grids non-terminating


def random_ir(rng: np.random.Generator) -> IR:
    nb = int(rng.integers(1, 9))
    ints: list[IntegerVariable] = []
    atoms = nb
    if rng.random() < 0.55:
        for i in range(int(rng.integers(1, 3))):
            bits = int(rng.integers(1, 4))
            if atoms + bits > 14:
                break
            lower = float(rng.choice(LOWERS))
            ints.append(IntegerVariable(name=f"y{i}", meaning="amount", lower=lower,
                                        upper=lower + float(rng.choice(SPANS)), bits=bits))
            atoms += bits
    binaries = [f"x{i}" for i in range(nb)]
    names = binaries + [v.name for v in ints]

    def coef() -> float:
        return float(rng.choice(COEFS))

    def pick() -> str:
        return str(rng.choice(names))

    linear = [LinearTerm(var=pick(), coef=coef()) for _ in range(int(rng.integers(0, len(names) + 2)))]
    quadratic = [QuadraticTerm(var_a=pick(), var_b=pick(), coef=coef())
                 for _ in range(int(rng.integers(0, 2 * len(names) + 2)))]
    # a random point, so most right-hand sides are attainable and some are not
    point = {n: int(rng.integers(0, 2)) for n in binaries}
    for v in ints:
        levels = (1 << v.bits) - 1
        point[v.name] = q(v.lower) + (q(v.upper) - q(v.lower)) / levels * int(rng.integers(0, levels + 1))
    constraints: list[Constraint] = []
    for c in range(int(rng.integers(0, 4))):
        kind = str(rng.choice(CONSTRAINT_TYPES))
        label = f"c{c}"
        if kind in ("one_hot", "exactly_k"):
            size = int(rng.integers(1, nb + 1))
            group = [str(g) for g in rng.choice(binaries, size=size, replace=False)]
            if kind == "one_hot":
                constraints.append(Constraint(label=label, type="one_hot", group=group))
            else:
                constraints.append(Constraint(label=label, type="exactly_k", group=group,
                                              k=int(rng.integers(0, size + 1))))
        else:
            terms = [LinearTerm(var=pick(), coef=coef()) for _ in range(int(rng.integers(1, 4)))]
            lhs = sum((q(t.coef) * point[t.var] for t in terms), Fraction(0))
            shift = float(rng.choice((0.0, 0.0, 0.0, 1.0, -1.0, 0.5, -2.5)))
            constraints.append(Constraint(label=label, type=kind, terms=terms,
                                          rhs=round(float(lhs) + shift, 2)))
    ir = IR(
        problem_type="generic",
        sense=str(rng.choice(("minimize", "maximize"))),
        variables=[Variable(name=n, meaning="choice") for n in binaries],
        integer_variables=ints,
        objective=Objective(linear=linear, quadratic=quadratic, constant=coef()),
        constraints=constraints,
        decode_spec=DecodeSpec(shape="generic"),
    )
    return validate_ir(ir)


def random_irs(seed: int, count: int) -> list[IR]:
    rng = np.random.default_rng(seed)
    out: list[IR] = []
    while len(out) < count:
        try:
            out.append(random_ir(rng))
        except QoptError:  # a draw the linter rejects (e.g. an empty model)
            continue
    return out


def features(ir: IR) -> set[str]:
    found = set()
    ints = {v.name for v in ir.integer_variables}
    if ints:
        found.add("integers")
    for t in ir.objective.quadratic:
        kinds = (t.var_a in ints) + (t.var_b in ints)
        found.add({0: "binary_pair", 1: "binary_integer", 2: "integer_pair"}[kinds])
        if t.coef < 0:
            found.add("negative_quadratic")
        if t.coef > 0:
            found.add("positive_quadratic")
    for c in ir.constraints:
        found.add(c.type)
    return found


# ---------------------------------------------------------------------------
# the fuzz
# ---------------------------------------------------------------------------


def test_milp_equals_brute_force_on_300_random_irs():
    seen: set[str] = set()
    infeasible = with_oracle = 0
    for i, ir in enumerate(random_irs(42, N_IRS)):
        assert atom_count(ir) <= 14
        seen |= features(ir)
        truth = enumerate_ir_space(ir, SNAP)["objective"]
        if atom_count(ir) <= 9:
            assert oracle(ir) == truth, i
            with_oracle += 1
        model = build_ir_milp(ir, SNAP, max_columns=COLUMNS)
        run = solve_milp(model, time_limit_s=30.0)
        if truth is None:
            infeasible += 1
            assert run.status == "infeasible", (i, run.status, run.message)
            continue
        assert run.status == "optimal", (i, run.status, run.message)
        assert check_proof(ir, model, run) == truth, i
    assert {"integers", "binary_pair", "binary_integer", "integer_pair", "negative_quadratic",
            "positive_quadratic", *CONSTRAINT_TYPES} <= seen, seen
    assert infeasible >= 20 and with_oracle >= 100, (infeasible, with_oracle)


def test_integer_squares_and_products_use_the_ir_grid():
    """y ranges over lower + step*k only: minimizing (y - 1.2)^2 on the grid
    {0, 1/3, 2/3, 1} (bits 2, span 1) must land on 1, never on 1.2."""
    ir = validate_ir(IR(
        problem_type="generic", sense="minimize", variables=[],
        integer_variables=[IntegerVariable(name="y", meaning="amount", lower=0.0, upper=1.0, bits=2)],
        objective=Objective(linear=[LinearTerm(var="y", coef=-2.4)],
                            quadratic=[QuadraticTerm(var_a="y", var_b="y", coef=1.0)], constant=1.44),
        decode_spec=DecodeSpec(shape="generic"),
    ))
    model = build_ir_milp(ir, SNAP, max_columns=COLUMNS)
    run = solve_milp(model, time_limit_s=30.0)
    assert run.status == "optimal" and run.assignments == {"y": Fraction(1)}
    assert check_proof(ir, model, run) == Fraction(1, 25)  # (1 - 1.2)^2


# ---------------------------------------------------------------------------
# agreement with the exact fast paths
# ---------------------------------------------------------------------------


def test_converter_agrees_with_the_knapsack_dp():
    rng = np.random.default_rng(42)
    for case in range(25):
        n = int(rng.integers(2, 15))
        data = {"items": [{"name": f"i{i}", "weight": float(rng.integers(1, 20)),
                           "value": float(rng.integers(0, 60))} for i in range(n)],
                "capacity": float(rng.integers(1, 10 * n))}
        ir = formulate_from_template("knapsack", data).ir
        model = build_ir_milp(ir, SNAP, max_columns=COLUMNS)
        run = solve_milp(model, time_limit_s=30.0)
        assert run.status == "optimal"
        obj = check_proof(ir, model, run)
        assert obj == knapsack_dp(ir, SNAP, max_cells=10**7).objective == enumerate_ir_space(ir, SNAP)["objective"], case


def test_converter_and_mtz_agree_with_held_karp():
    rng = np.random.default_rng(42)
    for case in range(10):
        n = int(rng.integers(3, 7))
        d = [[0.0 if i == j else float(rng.integers(1, 100)) for j in range(n)] for i in range(n)]
        ir = formulate_from_template("tsp", {"cities": [f"c{i}" for i in range(n)], "distance_matrix": d}).ir
        exact = held_karp(ir, SNAP, max_cities=12).objective
        conv = build_ir_milp(ir, SNAP, max_columns=COLUMNS)
        run = solve_milp(conv, time_limit_s=30.0)
        assert run.status == "optimal" and check_proof(ir, conv, run) == exact, case
        mtz = build_tsp_mtz(*tsp_distances(ir, SNAP), max_columns=COLUMNS)
        run = solve_milp(mtz, time_limit_s=30.0)
        assert run.status == "optimal" and check_proof(ir, mtz, run) == exact, case


@pytest.mark.parametrize("seed", sorted(TSP_OPTIMA))
def test_mtz_proves_the_tsp_goldens(seed):
    ir = formulate_from_template("tsp", tsp12_data(seed)).ir
    model = build_tsp_mtz(*tsp_distances(ir, SNAP), max_columns=COLUMNS)
    run = solve_milp(model, time_limit_s=30.0)
    assert run.status == "optimal"
    assert check_proof(ir, model, run) == TSP_OPTIMA[seed]


# ---------------------------------------------------------------------------
# refusals and the HiGHS status mapping
# ---------------------------------------------------------------------------


def test_size_and_exactness_refusals():
    ir = formulate_from_template("tsp", tsp12_data(42)).ir
    with pytest.raises(NotApplicable, match="columns"):
        build_ir_milp(ir, SNAP, max_columns=100)
    # coprime coefficients, so dividing by their gcd cannot shrink them:
    # (2e11 + 1) * 65535 is past 2**53
    huge = validate_ir(IR(
        problem_type="generic", sense="minimize", variables=[Variable(name="x", meaning="choice")],
        integer_variables=[IntegerVariable(name="y", meaning="amount", lower=0.0, upper=65535.0, bits=16)],
        objective=Objective(linear=[LinearTerm(var="y", coef=200000000001.0), LinearTerm(var="x", coef=1.0)]),
        decode_spec=DecodeSpec(shape="generic"),
    ))
    with pytest.raises(NotApplicable, match="double precision"):
        build_ir_milp(huge, SNAP, max_columns=COLUMNS)


def test_lattice_ceiling():
    assert lattice_ceiling(2819.0) == 2819
    assert lattice_ceiling(2818.9999999) == 2819
    assert lattice_ceiling(2818.5) == 2819
    assert lattice_ceiling(-1033.0000001) == -1033
    assert lattice_ceiling(float("-inf")) is None
    assert lattice_ceiling(float("nan")) is None
    assert lattice_ceiling(None) is None


def _knapsack_model():
    ir = formulate_from_template("knapsack", {"items": [{"name": "a", "weight": 1.0, "value": 2.0},
                                                         {"name": "b", "weight": 1.0, "value": 3.0}],
                                              "capacity": 1.0}).ir
    return build_ir_milp(ir, SNAP, max_columns=COLUMNS)


@pytest.mark.parametrize(
    "fake, expected",
    [
        # SciPy maps a model HiGHS could not load to status 2 as well
        (dict(status=2, message="model_status is Model error; primal_status is None"), "error"),
        (dict(status=2, message="The problem is infeasible. (HiGHS Status 8: ...)"), "infeasible"),
        (dict(status=4, message="The problem is unbounded or infeasible. (HiGHS Status 10: ...)"), "infeasible"),
        (dict(status=3, message="The problem is unbounded. (HiGHS Status 10: ...)"), "error"),
        (dict(status=1, message="Time limit reached. (HiGHS Status 13: ...)"), "time_limit"),
        (dict(status=0, message="Optimization terminated successfully."), "error"),  # no point
    ],
)
def test_status_mapping(monkeypatch, fake, expected):
    monkeypatch.setattr(milp_module, "_milp", lambda *a, **k: SimpleNamespace(
        x=None, mip_dual_bound=None, mip_node_count=None, **fake))
    run = solve_milp(_knapsack_model(), time_limit_s=1.0)
    assert run.status == expected and run.assignments is None and run.lattice_bound is None


def test_time_limit_point_is_decoded_and_bad_points_are_refused(monkeypatch):
    model = _knapsack_model()
    x = np.zeros(model.n_cols)
    x[1] = 1.0  # item b
    monkeypatch.setattr(milp_module, "_milp", lambda *a, **k: SimpleNamespace(
        status=1, message="Time limit reached.", x=x, mip_dual_bound=float("-inf"), mip_node_count=7))
    run = solve_milp(model, time_limit_s=1.0)
    assert run.status == "time_limit" and run.assignments == {"x_0": 0, "x_1": 1}
    assert run.lattice_bound is None and run.node_count == 7  # a -inf bound is no bound
    bad = x.copy()
    bad[0] = 0.4
    monkeypatch.setattr(milp_module, "_milp", lambda *a, **k: SimpleNamespace(
        status=0, message="ok", x=bad, mip_dual_bound=-3.0, mip_node_count=1))
    run = solve_milp(model, time_limit_s=1.0)
    assert run.status == "error" and "not an integer" in run.message


def test_options_are_the_documented_ones(monkeypatch):
    seen = {}

    def fake(c, **kwargs):
        seen.update(kwargs["options"])
        return SimpleNamespace(status=2, message="The problem is infeasible.", x=None,
                               mip_dual_bound=None, mip_node_count=None)

    monkeypatch.setattr(milp_module, "_milp", fake)
    solve_milp(_knapsack_model(), time_limit_s=2.5)
    assert seen == {"mip_rel_gap": 0.0, "time_limit": 2.5, "presolve": True}
