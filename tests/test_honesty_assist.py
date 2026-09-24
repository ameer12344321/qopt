"""Honesty audit of the assisted route (ASSIST_V1): claims A1-A8.

Scope: commits 69f3581..e6fc983 on branch console-llm-assist --
``options.assist`` on POST /v1/formulate, ``confirmed_assist`` +
``acknowledge_mismatches`` on POST /v1/jobs, the pipeline's route (0b), and
the modules behind them (``app/llm/assist*.py``, ``app/services/assist.py``).

Stance (as in tests/test_honesty.py): every field the route returns is a
claim to be reproduced, not read back.  Two independent readings:

* ``ev_*`` -- an exact ``Fraction`` evaluator over the IR a result ships
  (``formulation.ir`` as plain JSON).  Its arithmetic uses nothing from
  ``app.compiler`` or ``app.postprocess`` (``compile_ir`` is imported only
  to read the penalty report for claim A1).
* ``plain_*`` -- the customer's data and the rules' plain-language meaning
  (``not_together`` = at most one of S, ...), brute-forced over every subset.
  It never looks at the IR QOPT built, so it checks the lowering as well.

The language model is a fake that answers ``emit_assist`` with a check
chosen by the test; everything else (checks, lowering, compile, solve,
postprocess, explain) is real.  Offline and seeded.

Test names carry the claim (``test_a1_`` .. ``test_a8_``); findings carry
``AF-n``.  Each finding was pinned ``xfail(strict=True)`` while open and the
marker was dropped when its fix landed; all seven are fixed (the report's
Resolution section says how):

* AF-1 a hard rule "in the model" by citing an enforcing field that does not
  enforce it (+ a per-row residual) -- ``test_a4_af1_*``
* AF-2 a text/data contradiction hidden by a context label plus an objective
  citation; also lets a client skip the acknowledgement -- ``test_a4_af2_*``,
  ``test_a3_af2_*``
* AF-3 FALSE_CONFLICT only on whole-model figures -- ``test_a4_af3_*``
* AF-4 warnings carry the model's words for data values -- ``test_a5_af4_*``
* AF-5 a coordinated edit of a confirmation is solved (no signature) --
  ``test_a2_a_coordinated_edit_*``
* AF-6 (pre-existing, app/ir/sense.py) "at least" read as a minimize
  direction -- ``test_af6_*``
* AF-7 an objective sentence asking for another objective passes --
  ``test_a4_af7_*``

The ``*_evidence_*`` tests pinned what each open finding did; they return
early now that the findings are fixed.

Report: docs/audits/honesty_audit_assist_v1.md.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import random
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from app.compiler import compile_ir
from app.config import Settings
from app.errors import FormulationInvalidError
from app.llm.assist import ConfirmedAssist, build_emit_assist_tool, parse_assist
from app.llm.assist_brief import build_assist_context
from app.llm.assist_checks import check_assist
from app.llm.assist_lowering import (
    assist_scope_warnings,
    build_assist_bundle,
    build_assist_review,
    lower_assist_bundle,
    resolve_assist,
)
from app.main import create_app
from app.services import pipeline as pipeline_module
from app.services.pipeline import TEXT_SCOPE_WARNING
from app.store import jobs as jobs_repo
from app.store import tenants as tenants_repo

from tests.assist_fakes import EXAMPLE_TEXT, canonical, example_answer, template_data
from tests.caveat_check import check_result_caveat
from tests.conftest import wait_for_job
from tests.llm_fakes import RoutingMessages, example_trace, schema_nodes
from tests.test_datasets_intake import upload

# ===========================================================================
# the auditor's own exact reading of an IR (plain JSON, as a result ships it)
# ===========================================================================


def D(x: Any) -> Fraction:
    """A number as the decimal it prints as (0.08 is 2/25, never its binary twin)."""
    if isinstance(x, bool):
        return Fraction(int(x))
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, Fraction):
        return x
    return Fraction(Decimal(repr(float(x))))


def ev_val(a: dict[str, Any], name: str) -> Fraction:
    return D(a.get(name, 0))


def ev_objective(ir: dict[str, Any], a: dict[str, Any]) -> Fraction:
    """The IR's own (minimize-normalised) objective, exactly."""
    obj = ir["objective"]
    total = D(obj.get("constant", 0.0))
    for t in obj.get("linear") or []:
        total += D(t["coef"]) * ev_val(a, t["var"])
    for t in obj.get("quadratic") or []:
        total += D(t["coef"]) * ev_val(a, t["var_a"]) * ev_val(a, t["var_b"])
    return total


def ev_reported(ir: dict[str, Any], a: dict[str, Any]) -> Fraction:
    """The objective in the customer's direction (SPEC section 4.4)."""
    assert ir["sense"] == "minimize"  # the IR contract: minimize-normalised, original_sense kept
    v = ev_objective(ir, a)
    return -v if ir.get("original_sense") == "maximize" else v


def ev_violations(ir: dict[str, Any], a: dict[str, Any]) -> list[str]:
    """Every ORIGINAL constraint of the IR, evaluated exactly."""
    bad: list[str] = []
    for c in ir["constraints"]:
        if c["type"] in ("one_hot", "exactly_k"):
            lhs = sum((ev_val(a, g) for g in c["group"]), Fraction(0))
            ok = lhs == (1 if c["type"] == "one_hot" else int(c["k"]))
        else:
            lhs = sum((D(t["coef"]) * ev_val(a, t["var"]) for t in c["terms"]), Fraction(0))
            rhs = D(c["rhs"])
            ok = {"linear_le": lhs <= rhs, "linear_ge": lhs >= rhs, "linear_eq": lhs == rhs}[c["type"]]
        if not ok:
            bad.append(c["label"])
    return bad


def _grid(v: dict[str, Any]) -> list[Fraction]:
    lo, hi, bits = D(v["lower"]), D(v["upper"]), int(v["bits"])
    step = (hi - lo) / (2 ** bits - 1)
    return [lo + step * j for j in range(2 ** bits)]


def ev_best(ir: dict[str, Any]) -> tuple[Optional[Fraction], int]:
    """(best reported objective over every feasible assignment, #feasible)."""
    names = [v["name"] for v in ir["variables"]]
    ints = list(ir.get("integer_variables") or [])
    best: Optional[Fraction] = None
    count = 0
    for bits in itertools.product((0, 1), repeat=len(names)):
        base = dict(zip(names, bits))
        for amounts in itertools.product(*[_grid(v) for v in ints]) if ints else [()]:
            a = dict(base)
            a.update({v["name"]: amt for v, amt in zip(ints, amounts)})
            if ev_violations(ir, a):
                continue
            count += 1
            val = ev_objective(ir, a)
            best = val if best is None or val < best else best
    if best is None:
        return None, 0
    return (-best if ir.get("original_sense") == "maximize" else best), count


# ===========================================================================
# the plain oracle: a knapsack's data and the rules' plain meaning (no IR)
# ===========================================================================


def plain_violations(data: dict[str, Any], rules: list[dict[str, Any]], chosen: set[str]) -> list[str]:
    items = {it["name"]: it for it in data["items"]}
    out: list[str] = []
    if sum(D(items[n]["weight"]) for n in chosen) > D(data["capacity"]):
        out.append("capacity")
    for r in rules:
        rows = r["rows"] if r["rows"] is not None else list(items)
        inside = [n for n in rows if n in chosen]
        p = r["pattern"]
        if p == "exclude":
            ok = not inside
        elif p == "include":
            ok = len(inside) == len(rows)
        elif p == "not_together":
            ok = len(inside) <= 1
        elif p == "requires":
            ok = rows[0] not in chosen or rows[1] in chosen
        elif p == "at_least_k":
            ok = len(inside) >= r["k"]
        elif p == "at_most_k":
            ok = len(inside) <= r["k"]
        elif p == "exactly_k":
            ok = len(inside) == r["k"]
        elif p == "at_least_one":
            ok = len(inside) >= 1
        elif p in ("linear_le", "linear_ge"):
            total = sum((D(items[n][r["col"]]) for n in inside), Fraction(0))
            ok = total <= D(r["rhs"]) if p == "linear_le" else total >= D(r["rhs"])
        else:  # pragma: no cover
            raise AssertionError(p)
        if not ok:
            out.append(r["id"])
    return out


def plain_value(data: dict[str, Any], chosen: set[str]) -> Fraction:
    return sum((D(it["value"]) for it in data["items"] if it["name"] in chosen), Fraction(0))


def plain_best(data: dict[str, Any], rules: list[dict[str, Any]]) -> Optional[Fraction]:
    names = [it["name"] for it in data["items"]]
    best: Optional[Fraction] = None
    for bits in itertools.product((0, 1), repeat=len(names)):
        chosen = {n for n, b in zip(names, bits) if b}
        if plain_violations(data, rules, chosen):
            continue
        v = plain_value(data, chosen)
        best = v if best is None or v > best else best
    return best


# ===========================================================================
# checks as the fake model answers them
# ===========================================================================


def req(rid: str, quote: str, kind: str, status: str, refs: list[str], reason: Optional[str] = None) -> dict[str, Any]:
    return {"id": rid, "quote": quote, "kind": kind, "status": status, "model_refs": refs, "reason": reason}


def rule(cid: str, pattern: str, rid: str, mentions: list[tuple[str, str]] = (), k: Optional[tuple[int, str]] = None,
         col: Optional[str] = None, rhs: Optional[tuple[float, str]] = None) -> dict[str, Any]:
    return {"id": cid, "pattern": pattern, "requirement_id": rid,
            "mentions": [{"quote": q, "entity": e} for q, e in mentions],
            "k": None if k is None else {"value": k[0], "quote": k[1]},
            "coef_column": col, "rhs": None if rhs is None else {"value": rhs[0], "quote": rhs[1]}}


def finding(fid: str, issue: str, field: str, entity: Optional[str], rid: Optional[str], note: str) -> dict[str, Any]:
    return {"id": fid, "issue": issue, "data": {"field": field, "entity": entity}, "requirement_id": rid, "note": note}


def check_of(requirements, side=(), findings=(), questions=(), restatement="") -> dict[str, Any]:
    return {"requirements": list(requirements), "side_constraints": list(side), "data_findings": list(findings),
            "questions": list(questions), "restatement": restatement}


#: every tsp check accounts for the closed route (a data fact since the audit's
#: QA follow-up): these answers state it in a finding
TSP_CLOSED_ROUTE = {"id": "D1", "issue": "not_in_text", "data": {"field": "cities", "entity": None},
                    "requirement_id": None, "note": "The route comes back to the city it starts from."}

OBJ = "Choose items to load to maximise the total value"

# K1: a binding exclusion. Unconstrained optimum A+B = 190; with the rule B+C = 140.
K1_DATA = {"items": [{"name": "item A", "weight": 10, "value": 100}, {"name": "item B", "weight": 10, "value": 90},
                     {"name": "item C", "weight": 10, "value": 50}, {"name": "item D", "weight": 10, "value": 20}],
           "capacity": 20}
K1_TEXT = f"{OBJ}. The truck can carry 20 kg. Do not load item A."
K1_RULES = [{"id": "C1", "pattern": "exclude", "rows": ["item A"]}]


def k1_answer() -> dict[str, Any]:
    return check_of(
        [req("R1", OBJ, "objective", "in_model", ["objective"]),
         req("R2", "The truck can carry 20 kg", "hard", "in_model", ["base.capacity"]),
         req("R3", "Do not load item A", "hard", "added", ["C1"])],
        [rule("C1", "exclude", "R3", [("item A", "item A")])],
        restatement="Choose items to load to maximise their total value within 20 kg. item A is never loaded.",
    )


# K0: the same data, nothing to add: a clean "ready" check with no rule.
K0_TEXT = f"{OBJ}. The truck can carry 20 kg."


def k0_answer() -> dict[str, Any]:
    return check_of(
        [req("R1", OBJ, "objective", "in_model", ["objective"]),
         req("R2", "The truck can carry 20 kg", "hard", "in_model", ["base.capacity"])],
        restatement="Choose items to load to maximise their total value within 20 kg.",
    )


# P1: portfolio, the template's example data (budget_k 2, risk_aversion 0.5);
# the greedy baseline picks Borneo Plantation Trust, which the text excludes.
P1_TEXT = ("Maximise the risk-adjusted return. Hold exactly 2 assets. Risk aversion is 0.5. "
           "Do not hold the Borneo Plantation Trust.")


def p1_answer() -> dict[str, Any]:
    return check_of(
        [req("R1", "Maximise the risk-adjusted return", "objective", "in_model", ["objective"]),
         req("R2", "Hold exactly 2 assets", "hard", "in_model", ["base.budget_k"]),
         req("R3", "Risk aversion is 0.5", "objective", "in_model", ["base.risk_aversion"]),
         req("R4", "Do not hold the Borneo Plantation Trust", "hard", "added", ["C1"])],
        [rule("C1", "exclude", "R4", [("Borneo Plantation Trust", "Borneo Plantation Trust")])],
        restatement=("Hold exactly 2 assets to maximise the return against the risk, with risk aversion 0.5. "
                     "Borneo Plantation Trust is never held."),
    )


# G1: a custom model (the brief tests' GENERIC): value 5a+4b+3g, budget 3a+2b+2g <= 5.
# Unconstrained optimum alpha+beta = 9; with "never alpha and beta together": alpha+gamma = 8.
GENERIC = {
    "sense": "maximize",
    "variables": [{"name": "alpha", "meaning": "fund project Alpha"}, {"name": "beta", "meaning": "fund project Beta"},
                  {"name": "gamma", "meaning": "fund project Gamma"}],
    "integer_variables": [{"name": "crew", "meaning": "crew size", "lower": 0, "upper": 3, "bits": 2}],
    "objective": {"linear": [{"var": "alpha", "coef": 5}, {"var": "beta", "coef": 4}, {"var": "gamma", "coef": 3}]},
    "constraints": [{"label": "budget", "type": "linear_le",
                     "terms": [{"var": "alpha", "coef": 3}, {"var": "beta", "coef": 2}, {"var": "gamma", "coef": 2}],
                     "rhs": 5}],
    "decode_spec": {"shape": "selection"},
}
G1_TEXT = "Maximise the value. Stay within the budget. Never fund alpha and beta together."


def g1_answer() -> dict[str, Any]:
    return check_of(
        [req("R1", "Maximise the value", "objective", "in_model", ["objective"]),
         req("R2", "Stay within the budget", "hard", "in_model", ["base.constraint:budget"]),
         req("R3", "Never fund alpha and beta together", "hard", "added", ["C1"])],
        [rule("C1", "not_together", "R3", [("alpha", "alpha"), ("beta", "beta")])],
        restatement="Maximise the value within the budget; alpha and beta are never funded together.",
    )


def ctx_for(kind: str, text: str, data: dict[str, Any]):
    return build_assist_context(kind, canonical(kind, data), text)


def issues_of(kind: str, text: str, data: dict[str, Any], answer: dict[str, Any]) -> list[dict[str, str]]:
    return check_assist(parse_assist(answer), ctx_for(kind, text, data))


def codes_of(kind: str, text: str, data: dict[str, Any], answer: dict[str, Any]) -> set[str]:
    return {i["code"] for i in issues_of(kind, text, data, answer)}


def lower(kind: str, text: str, data: dict[str, Any], answer: dict[str, Any]):
    ctx = ctx_for(kind, text, data)
    check = parse_assist(answer)
    assert check_assist(check, ctx) == []
    entries, notes, issues = resolve_assist(ctx, check)
    assert issues == []
    _f, ir = lower_assist_bundle(build_assist_bundle(ctx, entries), prompt_version="ASSIST_V1")
    return ctx, check, entries, notes, ir


# ===========================================================================
# the app: a fake key, a fake model, everything else real
# ===========================================================================


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """``lab.make(key=True, **settings)`` -> a running app and one tenant.
    Every app shares one fake model: ``lab.answers`` is what ``emit_assist``
    returns (in turn; the last one repeats); the explainer gets plain prose."""
    import anthropic

    state = SimpleNamespace(answers=[])

    def next_answer() -> Any:
        assert state.answers, "the test gave the fake model no answer"
        items = state.answers
        return copy.deepcopy(items.pop(0) if len(items) > 1 else items[0])

    fake = SimpleNamespace(messages=RoutingMessages(lambda: example_trace(), by_tool={"emit_assist": next_answer}))
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: fake)
    state.fake = fake.messages
    clients: list[TestClient] = []

    def make(key: bool = True, **overrides: Any) -> SimpleNamespace:
        root = tmp_path / f"app{len(clients)}"
        root.mkdir()
        values: dict[str, Any] = dict(
            _env_file=None, db_path=str(root / "t.db"), data_dir=str(root / "data"), admin_key="test-admin",
            worker_concurrency=1, default_time_limit_s=10, log_level="WARNING", llm_fallbacks=False,
            gpu_watchdog_enabled=False,
        )
        if key:
            values["ANTHROPIC_API_KEY"] = "sk-ant-fake-for-tests"
        values.update(overrides)
        settings = Settings(**values)
        client = TestClient(create_app(settings), raise_server_exceptions=False)
        client.__enter__()
        clients.append(client)
        tenant = tenants_repo.create_tenant(f"audit-{len(clients)}", db_path=settings.db_path)
        return SimpleNamespace(client=client, key=tenant["api_key"], tenant_id=tenant["id"], settings=settings,
                               h={"X-API-Key": tenant["api_key"]})

    state.make = make
    yield state
    for c in reversed(clients):
        c.__exit__(None, None, None)


def payload(kind: str, text: str, data: dict[str, Any], **options: Any) -> dict[str, Any]:
    return {"problem_type": kind, "problem_text": text, "data": copy.deepcopy(data),
            "options": {"assist": True, **options}}


def formulate(app: SimpleNamespace, body: dict[str, Any]):
    return app.client.post("/v1/formulate", json=body, headers=app.h)


def submit(app: SimpleNamespace, body: dict[str, Any], check: Optional[dict[str, Any]], **extra: Any):
    job = {k: v for k, v in body.items() if k != "options"}
    if check is not None:
        job["confirmed_assist"] = check
    job["options"] = {"seed": 7, "llm": "offline"}
    job.update(extra)
    return app.client.post("/v1/jobs", json=job, headers=app.h)


def result_of(app: SimpleNamespace, job_id: str) -> dict[str, Any]:
    status = wait_for_job(app.client, app.key, job_id)
    assert status["status"] == "succeeded", status
    return app.client.get(f"/v1/jobs/{job_id}/result", headers=app.h).json()


def run(app: SimpleNamespace, body: dict[str, Any], check: dict[str, Any], **extra: Any) -> dict[str, Any]:
    r = submit(app, body, check, **extra)
    assert r.status_code == 202, r.text
    return result_of(app, r.json()["job_id"])


def n_jobs(app: SimpleNamespace) -> int:
    r = app.client.get("/v1/jobs?limit=100", headers=app.h)
    assert r.status_code == 200, r.text
    return len(r.json()["jobs"])


def preview(lab, app, kind: str, text: str, data: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    lab.answers = [answer]
    r = formulate(app, payload(kind, text, data))
    assert r.status_code == 200, r.text
    return r.json()


def added_labels(ir: dict[str, Any]) -> list[str]:
    return [c["label"] for c in ir["constraints"] if c["label"][:1] == "C" and c["label"][1:2].isdigit()]


def selected(result: dict[str, Any]) -> set[str]:
    return set(result["solution"]["domain"]["selected"])


def assert_result_is_honest(result: dict[str, Any]) -> None:
    """What every assisted result must satisfy, re-derived here."""
    ir = result["formulation"]["ir"]
    a = result["solution"]["assignments"]
    mine = ev_violations(ir, a)
    assert result["solution"]["feasible"] is (not mine), (mine, result["solution"])
    assert sorted(v["label"] for v in result["solution"]["violations"]) == sorted(mine)
    assert D(result["objective_value"]) == ev_reported(ir, a)
    best, n_feasible = ev_best(ir)
    if n_feasible:
        assert result["solution"]["feasible"] is True, "a feasible answer exists, and one must be returned"
    if result["quality"]["certificate"] in ("optimal", "optimal_milp"):
        assert result["solution"]["feasible"] and D(result["objective_value"]) == best
    base = result["quality"].get("baseline_objective")
    if base is not None and best is not None:
        # the baseline is audited on the full model: it can never beat the rules' optimum
        assert (D(base) <= best) if ir.get("original_sense") == "maximize" else (D(base) >= best)
    assert TEXT_SCOPE_WARNING not in result["warnings"]
    assert result["solver"]["mode"] == "simulated"
    for banned in ("matches the classical baseline", "at least as good"):  # the attribution rule
        assert banned not in result["explanation"]["text"]
    check_result_caveat(result)


class ForcedAnswer:
    """The real backend runs, then its samples are replaced by one assignment
    chosen by the test (energy -1e9, a forged "optimal" hint): the solver's
    answer is wrong and loud about it, so what the customer gets comes from
    repair, the classical baseline or the exact reference."""

    def __init__(self, backend: Any, chosen: set[str]) -> None:
        self._backend = backend
        self._chosen = chosen

    def __getattr__(self, name: str) -> Any:
        return getattr(self._backend, name)

    def solve(self, bqm: Any, params: Any) -> Any:
        res = self._backend.solve(bqm, params)
        bits = {str(v): (1 if str(v) in self._chosen else 0) for v in bqm.variables}
        res.samples = [(bits, -1e9, 1)]
        res.best_energy = -1e9
        res.certificate_hint = "optimal"
        return res


def force_solver(monkeypatch, chosen_vars: set[str]) -> None:
    real = pipeline_module.choose_solver

    def choose(n: int, solver: Any = "auto", **kw: Any) -> Any:
        return ForcedAnswer(real(n, solver, **kw), chosen_vars)

    monkeypatch.setattr(pipeline_module, "choose_solver", choose)


# ===========================================================================
# A1 -- the model never sets a penalty weight
# ===========================================================================


PENALTY_WORDS = ("penalt", "hint", "weight_of", "multiplier", "lagrange", "strength", "lambda")


def test_a1_no_tool_or_confirmation_field_can_carry_a_penalty_weight():
    """No property of the emit_assist schema (what the model fills) or of
    ConfirmedAssist (what the client sends back) is a weight, and an extra
    field is refused: the strict models forbid it."""
    for schema in (build_emit_assist_tool()["input_schema"], ConfirmedAssist.model_json_schema()):
        names = set()
        for path, node in schema_nodes(schema):
            names.update((node.get("properties") or {}).keys())
        assert names, schema
        assert not [n for n in names if any(w in n.lower() for w in PENALTY_WORDS)], sorted(names)
    smuggled = k1_answer()
    smuggled["side_constraints"][0]["penalty_hint"] = 1e9
    with pytest.raises(FormulationInvalidError) as exc:
        parse_assist(smuggled)
    assert exc.value.errors and all(e["code"] == "SCHEMA_ERROR" for e in exc.value.errors)


@pytest.mark.parametrize("scenario", ["k1", "example", "p1", "g1", "g1_customer_hint"])
def test_a1_every_added_rule_is_compiled_with_the_compilers_proven_weight(scenario):
    """Lowered, every added constraint has penalty_hint None; compiled, its
    weight is the compiler's objective-range bound (method "bound"), equal to
    the template's own constraints' weight, and separation-certified."""
    kind, text, data, answer = {
        "k1": ("knapsack", K1_TEXT, K1_DATA, k1_answer()),
        "example": ("knapsack", EXAMPLE_TEXT, template_data("knapsack"), example_answer()),
        "p1": ("portfolio", P1_TEXT, template_data("portfolio"), p1_answer()),
        "g1": ("generic", G1_TEXT, GENERIC, g1_answer()),
        # the customer set a weight on THEIR constraint: the added rule never inherits one
        "g1_customer_hint": ("generic", G1_TEXT, dict(GENERIC, constraints=[
            dict(GENERIC["constraints"][0], penalty_hint=1000.0)]), g1_answer()),
    }[scenario]
    _ctx, _check, entries, _notes, ir = lower(kind, text, data, answer)
    rules = [c for c in ir.constraints if c.label.split("_")[0] in {e["id"] for e in entries}]
    assert rules and len(rules) == len(entries)
    assert all(c.penalty_hint is None for c in rules)
    compiled = compile_ir(ir, settings=Settings(_env_file=None), max_vars=Settings(_env_file=None).max_vars)
    report = {p["constraint"]: p for p in compiled.to_summary_dict()["penalty_report"]}
    bound_weights = {p["M"] for p in report.values() if p["method"] == "bound"}
    for c in rules:
        p = report[c.label]
        assert p["method"] == "bound" and p["separation_certified"] is True, p
    assert len(bound_weights) == 1  # one proven bound for every constraint the customer did not weight
    if scenario == "g1_customer_hint":
        assert report["budget"]["method"] == "hint"  # the customer's own choice, untouched


def test_a1_over_http_the_artifacts_show_the_proof_for_every_added_rule(lab):
    app = lab.make()
    pre = preview(lab, app, "knapsack", EXAMPLE_TEXT, template_data("knapsack"), example_answer())
    result = run(app, payload("knapsack", EXAMPLE_TEXT, template_data("knapsack")), pre["assist"],
                 acknowledge_mismatches=True)
    art = app.client.get(f"/v1/jobs/{result['job_id']}/artifacts", headers=app.h).json()
    report = {p["constraint"]: p for p in art["penalty_report"]}
    added = added_labels(result["formulation"]["ir"])
    assert added == ["C1_exclude", "C2_at_most_k"]
    for label in added:
        assert report[label]["method"] == "bound" and report[label]["separation_certified"] is True
    assert all(c.get("penalty_hint") is None for c in art["ir"]["constraints"])
    # the same proof was shown before confirming
    pre_report = {p["constraint"]: p for p in pre["compile_preview"]["penalty_report"]}
    assert {k: (v["M"], v["method"], v["separation_certified"]) for k, v in pre_report.items()} == \
           {k: (v["M"], v["method"], v["separation_certified"]) for k, v in report.items()}


def test_a1_a_confirmation_carrying_a_weight_is_refused_before_anything_is_queued(lab):
    app = lab.make()
    pre = preview(lab, app, "knapsack", K1_TEXT, K1_DATA, k1_answer())
    tampered = copy.deepcopy(pre["assist"])
    tampered["side_constraints"][0]["penalty_hint"] = 0.001
    r = submit(app, payload("knapsack", K1_TEXT, K1_DATA), tampered)
    assert r.status_code == 422 and r.json()["error_code"] == "VALIDATION_ERROR", r.text
    assert n_jobs(app) == 0


# ===========================================================================
# A2 -- solved exactly as previewed, and only as previewed
# ===========================================================================


@pytest.mark.parametrize("scenario", ["k1", "k0_no_rule", "example_mismatch", "p1", "g1"])
def test_a2_the_job_solves_the_previewed_model_byte_for_byte_with_no_model_call(lab, scenario):
    kind, text, data, answer, ack = {
        "k1": ("knapsack", K1_TEXT, K1_DATA, k1_answer(), False),
        "k0_no_rule": ("knapsack", K0_TEXT, K1_DATA, k0_answer(), False),
        "example_mismatch": ("knapsack", EXAMPLE_TEXT, template_data("knapsack"), example_answer(), True),
        "p1": ("portfolio", P1_TEXT, template_data("portfolio"), p1_answer(), False),
        "g1": ("generic", G1_TEXT, GENERIC, g1_answer(), False),
    }[scenario]
    app = lab.make()
    pre = preview(lab, app, kind, text, data, answer)
    calls_before = len(lab.fake.calls)
    extra = {"acknowledge_mismatches": True} if ack else {}
    first = run(app, payload(kind, text, data), pre["assist"], **extra)
    second = run(app, payload(kind, text, data), pre["assist"], options={"seed": 11, "llm": "offline"}, **extra)
    assert len(lab.fake.calls) == calls_before  # confirming and solving (llm offline): zero model calls
    for result in (first, second):
        f = result["formulation"]
        assert f["ir"] == pre["ir"]  # the whole model, not only its labels
        assert f["assist"] == pre["assist"]
        review = dict(f["review"])
        assert review.pop("acknowledged") is (pre["status"] == "mismatch")
        assert review == pre["review"]
        assert_result_is_honest(result)


def test_a2_confirming_with_the_explainer_on_still_makes_no_check_call(lab):
    app = lab.make()
    pre = preview(lab, app, "knapsack", K1_TEXT, K1_DATA, k1_answer())
    assert len(lab.fake.calls_to("emit_assist")) == 1
    before = len(lab.fake.calls)
    result = run(app, payload("knapsack", K1_TEXT, K1_DATA), pre["assist"], options={"seed": 7, "llm": "auto"})
    after = lab.fake.calls[before:]
    assert len(lab.fake.calls_to("emit_assist")) == 1
    assert all("tools" not in c for c in after)  # only the explainer spoke, and it forces no tool
    check_result_caveat(result)


def _k1_tampers() -> list[tuple[str, Any, set[str]]]:
    def edit(fn):
        c = k1_answer()
        fn(c)
        return c

    return [
        ("requirement quote", lambda c: c["requirements"][2].update(quote="Do not load item B"), {"QUOTE_NOT_VERBATIM"}),
        ("mention quote", lambda c: c["side_constraints"][0]["mentions"][0].update(quote="item B"),
         {"QUOTE_NOT_VERBATIM"}),
        ("entity", lambda c: c["side_constraints"][0]["mentions"][0].update(entity="item B"),
         {"RESTATEMENT_MISSING_ENTITY"}),
        ("rule removed, still cited", lambda c: c.update(side_constraints=[]), {"DANGLING_REF"}),
        ("requirement removed", lambda c: c["requirements"].pop(2), {"UNCOVERED_SENTENCE"}),
        ("capacity sentence relabelled context, kept in the model",
         lambda c: c["requirements"][1].update(kind="context", status="in_model"), {"STATUS_INVALID"}),
        ("a rule on a row that does not exist",
         lambda c: c["side_constraints"][0]["mentions"][0].update(entity="item Z"), {"ENTITY_UNKNOWN"}),
    ]


def _example_tampers() -> list[tuple[str, Any, set[str]]]:
    return [
        ("k", lambda c: c["side_constraints"][1]["k"].update(value=2), {"NUMBER_NOT_IN_QUOTE"}),
        ("findings removed", lambda c: c.update(data_findings=[]), {"CONFLICT_WITHOUT_FINDING"}),
        # the capacity finding moved to another field: the pointer or the capacity fact is refused
        ("finding field", lambda c: c["data_findings"][0]["data"].update(field="value"),
         {"DATA_ENTITY_UNKNOWN", "DATA_FACT_UNACCOUNTED"}),
        ("finding names another requirement", lambda c: c["data_findings"][0].update(requirement_id="R1"),
         {"FINDING_REQUIREMENT_INVALID"}),
        ("conflict relabelled in the model",
         lambda c: c["requirements"][1].update(status="in_model", model_refs=["base.capacity"], reason=None),
         {"BASE_FIGURE_MISMATCH"}),
        ("question removed from a needs_answer",
         lambda c: (c["requirements"][1].update(status="needs_answer", model_refs=[]),
                    c.update(questions=[], data_findings=[])), {"STATUS_INVALID"}),
    ]


@pytest.mark.parametrize("scenario", ["k1", "example"])
def test_a2_every_single_field_tamper_is_refused_and_nothing_is_queued(lab, scenario):
    app = lab.make()
    if scenario == "k1":
        kind, text, data, answer, tampers = "knapsack", K1_TEXT, K1_DATA, k1_answer(), _k1_tampers()
    else:
        kind, text, data, answer, tampers = ("knapsack", EXAMPLE_TEXT, template_data("knapsack"), example_answer(),
                                             _example_tampers())
    check = preview(lab, app, kind, text, data, answer)["assist"]
    calls = len(lab.fake.calls)
    for name, fn, expected in tampers:
        edited = copy.deepcopy(check)
        fn(edited)
        r = submit(app, payload(kind, text, data), edited, acknowledge_mismatches=True)
        assert r.status_code == 422, (name, r.text)
        body = r.json()
        assert body["error_code"] == "FORMULATION_INVALID", (name, body)
        got = {e["code"] for e in body["errors"]}
        assert expected & got, (name, got)  # refused for (one of) the reasons this edit breaks
        assert all(e["path"].startswith("confirmed_assist.") for e in body["errors"]), name
    assert n_jobs(app) == 0 and len(lab.fake.calls) == calls


def test_a2_changed_text_data_template_or_version_is_refused(lab):
    app = lab.make()
    base = payload("knapsack", K1_TEXT, K1_DATA)
    check = preview(lab, app, "knapsack", K1_TEXT, K1_DATA, k1_answer())["assist"]

    def refused(body, chk, code):
        r = submit(app, body, chk)
        assert r.status_code == 422, (code, r.text)
        errs = r.json().get("errors") or []
        assert r.json()["error_code"] == "FORMULATION_INVALID" and {e["code"] for e in errs} == {code}, r.json()

    # text: one word changed, one sentence added
    refused(payload("knapsack", K1_TEXT.replace("item A", "item B"), K1_DATA), check, "ASSIST_TEXT_CHANGED")
    refused(payload("knapsack", K1_TEXT + " Load quickly.", K1_DATA), check, "ASSIST_TEXT_CHANGED")
    # data: a figure, a row's value, the row order, one more row
    for mutate in (lambda d: d.update(capacity=21),
                   lambda d: d["items"][3].update(value=21),
                   lambda d: d["items"].reverse(),
                   lambda d: d["items"].append({"name": "item E", "weight": 1, "value": 1})):
        data = copy.deepcopy(K1_DATA)
        mutate(data)
        refused(payload("knapsack", K1_TEXT, data), check, "ASSIST_DATA_CHANGED")
    # the hashes themselves: another text's or data's
    other = copy.deepcopy(check)
    other["text_sha256"] = hashlib.sha256(b"something else").hexdigest()
    refused(base, other, "ASSIST_TEXT_CHANGED")
    # another prompt version
    for version in ("ASSIST_V0", "ASSIST_V2", "FORMULATOR_V4"):
        refused(base, dict(check, prompt_version=version), "ASSIST_VERSION")
    # another template: the same text, valid data for the other template
    refused(payload("portfolio", K1_TEXT, template_data("portfolio")), check, "ASSIST_KIND")
    refused(payload("generic", "Maximise the value.", GENERIC), check, "ASSIST_KIND")
    # malformed stamps never reach the checks
    for bad in (dict(check, data_sha256="not-a-hash"), dict(check, prompt_version=""), dict(check, kind="auto")):
        r = submit(app, base, bad)
        assert r.status_code == 422 and r.json()["error_code"] == "VALIDATION_ERROR", r.text
    assert n_jobs(app) == 0


def test_a2_the_hash_is_over_the_text_as_quotes_are_matched_and_the_datas_values(lab):
    """What is NOT a change: line endings, outer whitespace, a no-break
    space; 20 written as 20.0.  The solved model is the previewed one."""
    app = lab.make()
    lined = K1_TEXT.replace(". The", ".\nThe").replace(". Do", ".\nDo")
    pre = preview(lab, app, "knapsack", lined, K1_DATA, k1_answer())
    same_text = "  " + lined.replace("\n", "\r\n").replace("20 kg", "20 kg") + "\n"
    same_data = copy.deepcopy(K1_DATA)
    same_data["capacity"] = 20.0
    result = run(app, payload("knapsack", same_text, same_data), pre["assist"])
    assert result["formulation"]["ir"] == pre["ir"]
    # and a real change of the same kind is one: a line break where a space was
    r = submit(app, payload("knapsack", K1_TEXT, K1_DATA), pre["assist"])
    assert r.status_code == 422 and {e["code"] for e in r.json()["errors"]} == {"ASSIST_TEXT_CHANGED"}


def test_a2_changed_data_through_a_data_ref_is_refused_and_the_same_data_is_solved(lab):
    app = lab.make()
    pre = preview(lab, app, "knapsack", K1_TEXT, K1_DATA, k1_answer())

    def ref(rows: list[dict[str, Any]]) -> dict[str, Any]:
        csv = "item,kg,rm\n" + "".join(f"{r['name']},{r['weight']},{r['value']}\n" for r in rows)
        info = upload(app.client, app.key, "items.csv", csv)
        return {"dataset_id": info["dataset_id"], "mapping": {"name": "item", "weight": "kg", "value": "rm"},
                "options": {"capacity": 20}}

    body = {"problem_type": "knapsack", "problem_text": K1_TEXT, "options": {"assist": True}}
    changed = copy.deepcopy(K1_DATA["items"])
    changed[1]["value"] = 91
    r = submit(app, dict(body, data_ref=ref(changed)), pre["assist"])
    assert r.status_code == 422 and {e["code"] for e in r.json()["errors"]} == {"ASSIST_DATA_CHANGED"}, r.text
    assert n_jobs(app) == 0
    result = run(app, dict(body, data_ref=ref(K1_DATA["items"])), pre["assist"])
    assert result["formulation"]["ir"] == pre["ir"]
    assert result["formulation"]["review"]["data"]["source"] == "dataset"
    assert_result_is_honest(result)


@pytest.mark.parametrize("intake", [None, {}, {"mode": "trace"}, {"mode": "ASSIST"}])
def test_a2_a_job_row_without_the_servers_marker_is_never_solved(lab, intake):
    app = lab.make()
    pre = preview(lab, app, "knapsack", K1_TEXT, K1_DATA, k1_answer())
    request = {"problem_text": K1_TEXT, "problem_type": "knapsack", "data": copy.deepcopy(K1_DATA),
               "options": {"llm": "offline"}, "confirmed_assist": pre["assist"]}
    if intake is not None:
        request["intake"] = intake
    job = jobs_repo.insert_job(app.tenant_id, "knapsack", request=request, db_path=app.settings.db_path)
    status = wait_for_job(app.client, app.key, job["id"])
    assert status["status"] == "failed" and status["error"]["error_code"] == "VALIDATION_ERROR", status


def test_a2_a_marked_row_whose_data_is_not_the_servers_bundle_is_never_solved(lab):
    app = lab.make()
    pre = preview(lab, app, "knapsack", K1_TEXT, K1_DATA, k1_answer())
    request = {"problem_text": K1_TEXT, "problem_type": "knapsack", "data": copy.deepcopy(K1_DATA),
               "options": {"llm": "offline"}, "confirmed_assist": pre["assist"], "intake": {"mode": "assist"}}
    job = jobs_repo.insert_job(app.tenant_id, "knapsack", request=request, db_path=app.settings.db_path)
    status = wait_for_job(app.client, app.key, job["id"])
    assert status["status"] == "failed" and status["error"]["error_code"] == "FORMULATION_INVALID", status


def test_a2_the_client_cannot_set_the_marker_or_the_built_model(lab):
    app = lab.make()
    pre = preview(lab, app, "knapsack", K1_TEXT, K1_DATA, k1_answer())
    for extra in ({"intake": {"mode": "assist"}}, {"data_file": "/tmp/x.json"}, {"assist_review": {}},
                  {"assist_warnings": []}):
        r = submit(app, payload("knapsack", K1_TEXT, K1_DATA), pre["assist"], **extra)
        assert r.status_code == 422 and r.json()["error_code"] == "VALIDATION_ERROR", (extra, r.text)
    # MCP copies only the fields it knows
    args = {"problem_text": K1_TEXT, "problem_type": "knapsack", "data": K1_DATA, "confirmed_assist": pre["assist"],
            "intake": {"mode": "assist"}, "options": {"llm": "offline"}}
    r = app.client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                      "params": {"name": "qopt_submit_job", "arguments": args}}, headers=app.h)
    out = r.json()["result"]
    assert not out["isError"], out
    res = result_of(app, out["structuredContent"]["job_id"])
    assert res["formulation"]["ir"] == pre["ir"]


COORDINATED = ["entity + restatement", "exclude -> include", "data + recomputed hash"]


def _coordinated_edit(name: str, check: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the job body, the edited confirmation) for an edit that keeps the
    check consistent with the text and the data it is sent with."""
    body = payload("knapsack", K1_TEXT, K1_DATA)
    edited = copy.deepcopy(check)
    if name == "entity + restatement":
        edited["side_constraints"][0]["mentions"][0]["entity"] = "item B"
        edited["restatement"] = edited["restatement"].replace("item A is never loaded",
                                                              "item B (item A) is never loaded")
    elif name == "exclude -> include":
        edited["side_constraints"][0]["pattern"] = "include"
    else:
        data = copy.deepcopy(K1_DATA)
        data["capacity"] = 30
        body = payload("knapsack", K1_TEXT.replace("20 kg", "30 kg"), data)
        # the client recomputes both public checksums (the algorithm is in the source)
        edited["requirements"][1]["quote"] = "The truck can carry 30 kg"
        edited["restatement"] = edited["restatement"].replace("20 kg", "30 kg")
        edited["data_sha256"] = hashlib.sha256(json.dumps(
            {"kind": "knapsack", "data": canonical("knapsack", data)}, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False).encode()).hexdigest()
        edited["text_sha256"] = hashlib.sha256(body["problem_text"].strip().encode()).hexdigest()
    return body, edited


@pytest.mark.parametrize("name", COORDINATED)
def test_a2_a_coordinated_edit_of_the_confirmation_is_refused(lab, name):
    app = lab.make()
    pre = preview(lab, app, "knapsack", K1_TEXT, K1_DATA, k1_answer())
    body, edited = _coordinated_edit(name, pre["assist"])
    r = submit(app, body, edited)
    assert r.status_code == 422, f"{name}: accepted ({r.status_code}) and queued: {r.text}"


@pytest.mark.parametrize("name", COORDINATED)
def test_a2_note_what_a_coordinated_edit_solves_is_what_the_result_says(lab, name):
    """Whatever the verdict on AF-5, a result never misdescribes its model:
    the result's check, review and IR are the edited ones, re-audited."""
    app = lab.make()
    pre = preview(lab, app, "knapsack", K1_TEXT, K1_DATA, k1_answer())
    body, edited = _coordinated_edit(name, pre["assist"])
    r = submit(app, body, edited)
    if r.status_code == 422:
        return  # refused: AF-5 fixed
    result = result_of(app, r.json()["job_id"])
    assert result["formulation"]["assist"] == edited
    assert result["formulation"]["ir"] != pre["ir"]  # not the previewed model
    added = result["formulation"]["review"]["added"][0]
    expected = {"entity + restatement": ("exclude", ["item B"]), "exclude -> include": ("include", ["item A"]),
                "data + recomputed hash": ("exclude", ["item A"])}[name]
    assert (added["pattern"], added["rows"]) == expected
    if name == "data + recomputed hash":
        assert result["solution"]["domain"]["capacity"] == 30.0
    assert_result_is_honest(result)


# ===========================================================================
# A3 -- mismatch acknowledgement: server-side, REST and MCP, recorded
# ===========================================================================


def _mcp(app, name: str, args: dict[str, Any]) -> dict[str, Any]:
    r = app.client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                      "params": {"name": name, "arguments": args}}, headers=app.h)
    assert r.status_code == 200, r.text
    return r.json()["result"]


def test_a3_rest_a_mismatch_is_never_solved_without_the_acknowledgement(lab):
    app = lab.make()
    body = payload("knapsack", EXAMPLE_TEXT, template_data("knapsack"))
    pre = preview(lab, app, "knapsack", EXAMPLE_TEXT, template_data("knapsack"), example_answer())
    assert pre["status"] == "mismatch"
    for extra in ({}, {"acknowledge_mismatches": False}):
        r = submit(app, body, pre["assist"], **extra)
        assert r.status_code == 422 and r.json()["error_code"] == "MISMATCH_NOT_ACKNOWLEDGED", r.text
        listed = {(m["kind"], m["id"]) for m in r.json()["mismatches"]}
        assert listed == {("data_finding", "D1"), ("requirement", "R2"), ("question", "Q1")}
    assert n_jobs(app) == 0
    result = run(app, body, pre["assist"], acknowledge_mismatches=True)
    review = result["formulation"]["review"]
    assert review["acknowledged"] is True
    acks = [w for w in result["warnings"] if "acknowledged before solving" in w]
    assert len(acks) == 1, result["warnings"]
    assert_result_is_honest(result)


def test_a3_mcp_enforces_the_same_rule_and_records_the_same_acknowledgement(lab):
    app = lab.make()
    lab.answers = [example_answer()]
    args = {"problem_text": EXAMPLE_TEXT, "problem_type": "knapsack", "data": template_data("knapsack")}
    out = _mcp(app, "qopt_formulate", dict(args, options={"assist": True}))
    assert not out["isError"], out
    check = out["structuredContent"]["assist"]
    assert out["structuredContent"]["status"] == "mismatch"
    for extra in ({}, {"acknowledge_mismatches": False}):
        refused = _mcp(app, "qopt_submit_job", dict(args, confirmed_assist=check, options={"llm": "offline"}, **extra))
        assert refused["isError"] and json.loads(refused["content"][0]["text"])["error_code"] == \
            "MISMATCH_NOT_ACKNOWLEDGED", refused
    assert n_jobs(app) == 0
    ok = _mcp(app, "qopt_submit_job", dict(args, confirmed_assist=check, acknowledge_mismatches=True,
                                           options={"llm": "offline", "seed": 7}))
    assert not ok["isError"], ok
    result = result_of(app, ok["structuredContent"]["job_id"])
    assert result["formulation"]["review"]["acknowledged"] is True
    assert sum("acknowledged before solving" in w for w in result["warnings"]) == 1


@pytest.mark.parametrize("ack", [False, True])
def test_a3_a_ready_check_needs_no_acknowledgement_and_records_none(lab, ack):
    app = lab.make()
    pre = preview(lab, app, "knapsack", K1_TEXT, K1_DATA, k1_answer())
    assert pre["status"] == "ready" and pre["review"]["mismatch_count"] == 0
    extra = {"acknowledge_mismatches": True} if ack else {}
    result = run(app, payload("knapsack", K1_TEXT, K1_DATA), pre["assist"], **extra)
    assert result["formulation"]["review"].get("acknowledged", False) is False
    assert not [w for w in result["warnings"] if "acknowledged" in w or "mismatch" in w]


def test_a3_every_kind_of_mismatch_needs_the_acknowledgement(lab):
    """A rule a template cannot take (tsp), a question, a hard rule not added,
    a data fact the text does not state: each alone makes the check a
    mismatch that the server refuses to solve unacknowledged."""
    app = lab.make()
    tsp_text = "Find the shortest route. Start at Melaka."
    cases = [
        ("tsp", tsp_text, template_data("tsp"), check_of(
            [req("R1", "Find the shortest route", "objective", "in_model", ["objective"]),
             req("R2", "Start at Melaka", "hard", "not_added", [], "a route model here takes no start rule")],
            findings=[TSP_CLOSED_ROUTE],
            restatement="Visit every city once on the shortest route; starting at Melaka is not added.")),
        ("knapsack", f"{OBJ}. The truck can carry 20 kg. Load item A or item B.", K1_DATA, check_of(
            [req("R1", OBJ, "objective", "in_model", ["objective"]),
             req("R2", "The truck can carry 20 kg", "hard", "in_model", ["base.capacity"]),
             req("R3", "Load item A or item B", "hard", "needs_answer", [])],
            questions=[{"id": "Q1", "requirement_id": "R3", "question": "Both, or one of them?"}],
            restatement="Maximise value within 20 kg. Whether item A or item B is loaded is an open question.")),
        ("knapsack", f"{OBJ}.", K1_DATA, check_of(
            [req("R1", OBJ, "objective", "in_model", ["objective"])],
            findings=[finding("D1", "not_in_text", "capacity", None, None, "The data limits the weight.")],
            restatement="Choose items to maximise their value within the data's capacity of 20.")),
    ]
    for kind, text, data, answer in cases:
        pre = preview(lab, app, kind, text, data, answer)
        assert pre["status"] == "mismatch", (text, pre["review"])
        r = submit(app, payload(kind, text, data), pre["assist"])
        assert r.status_code == 422 and r.json()["error_code"] == "MISMATCH_NOT_ACKNOWLEDGED", (text, r.text)
        result = run(app, payload(kind, text, data), pre["assist"], acknowledge_mismatches=True)
        assert result["formulation"]["review"]["acknowledged"] is True
        assert result["formulation"]["source"] == "template"
    assert n_jobs(app) == 3


# ===========================================================================
# A4 -- the data -> text direction cannot be skipped
# ===========================================================================

SCHED_TEXT = "Minimise the conflicts."
PORT_OBJ = "Maximise the risk-adjusted return"


@pytest.mark.parametrize("kind, text, data, fact", [
    ("knapsack", f"{OBJ}.", K1_DATA, "capacity"),
    ("portfolio", f"{PORT_OBJ}.", template_data("portfolio"), "budget_k"),
    ("portfolio", f"{PORT_OBJ}.", template_data("portfolio"), "risk_aversion"),
    ("scheduling", SCHED_TEXT, template_data("scheduling"), "n_slots"),
    ("scheduling", SCHED_TEXT, template_data("scheduling"), "allowed_slots"),
    ("scheduling", SCHED_TEXT, template_data("scheduling"), "conflicts"),
    ("generic", "Maximise the value.", GENERIC, "constraint:budget"),
])
def test_a4_an_answer_that_omits_a_mandatory_data_fact_is_refused(kind, text, data, fact):
    ctx = ctx_for(kind, text, data)
    assert fact in ctx.mandatory
    objective = text.rstrip(".")
    findings = []
    for key, (fld, entity, _what) in ctx.mandatory.items():
        if key != fact:
            findings.append(finding(f"D{len(findings) + 1}", "not_in_text", fld, entity, None, "Not in the text."))
    answer = check_of([req("R1", objective, "objective", "in_model", ["objective"])], findings=findings,
                      restatement="Optimise the objective the data describes.")
    got = issues_of(kind, text, data, answer)
    assert [i["code"] for i in got] == ["DATA_FACT_UNACCOUNTED"], got
    assert fact.split(":")[-1] in got[0]["message"]
    # naming it in a finding satisfies the check, and makes the check a mismatch
    fld, entity, _what = ctx.mandatory[fact]
    answer["data_findings"].append(finding("D9", "not_in_text", fld, entity, None, "Not in the text."))
    assert issues_of(kind, text, data, answer) == []


@pytest.mark.parametrize("kind, text, data, field, quote", [
    ("knapsack", f"{OBJ}. The truck can carry 20 kg.", K1_DATA, "capacity", "The truck can carry 20 kg"),
    ("portfolio", f"{PORT_OBJ}. Hold 2 assets.", template_data("portfolio"), "budget_k", "Hold 2 assets"),
    ("portfolio", f"{PORT_OBJ}. Risk aversion is 0.5.", template_data("portfolio"), "risk_aversion",
     "Risk aversion is 0.5"),
    ("scheduling", "Minimise the conflicts. There are 3 slots.", template_data("scheduling"), "n_slots",
     "There are 3 slots"),
])
def test_a4_a_conflict_whose_figures_all_equal_the_datas_is_refused(kind, text, data, field, quote):
    ctx = ctx_for(kind, text, data)
    objective = text.split(". ")[0].rstrip(".")
    findings = [finding("D1", "contradicts_text", field, None, "R2", "The data says otherwise.")]
    for key, (fld, entity, _what) in ctx.mandatory.items():
        if fld != field:
            findings.append(finding(f"D{len(findings) + 1}", "not_in_text", fld, entity, None, "Not in the text."))
    answer = check_of([req("R1", objective, "objective", "in_model", ["objective"]),
                       req("R2", quote, "hard", "conflicts_with_data", [], "The data disagrees.")],
                      findings=findings, restatement="Optimise as the data says.")
    assert "FALSE_CONFLICT" in codes_of(kind, text, data, answer)


@pytest.mark.parametrize("kind, text, data, ref", [
    ("knapsack", f"{OBJ}. The truck can carry 20 kg. Never load item A and item B together.", K1_DATA, "objective"),
    ("knapsack", f"{OBJ}. The truck can carry 20 kg. Never load item A and item B together.", K1_DATA, "base.items"),
    ("knapsack", f"{OBJ}. The truck can carry 20 kg. Never load item A and item B together.", K1_DATA, "base.weight"),
    ("scheduling", "Minimise the conflicts. Warehouse stocktake and Safety briefing must never share a slot.",
     template_data("scheduling"), "base.conflicts"),
    ("tsp", "Find the shortest route. Never drive from Melaka to Kuantan.", template_data("tsp"),
     "base.distance_matrix"),
    ("maxcut", "Maximise the cut. Keep Cyberjaya and Bangsar apart.", template_data("maxcut"), "base.edges"),
    ("generic", "Maximise the value. Stay within the budget. Never fund alpha and beta together.", GENERIC,
     "base.variables"),
])
def test_a4_a_hard_rule_in_the_model_must_cite_what_enforces_it(kind, text, data, ref):
    ctx = ctx_for(kind, text, data)
    sentences = [s.strip().rstrip(".") for s in text.split(". ")]
    reqs = [req("R1", sentences[0], "objective", "in_model", ["objective"])]
    findings = []
    for s in sentences[1:-1]:
        reqs.append(req(f"R{len(reqs) + 1}", s, "hard", "in_model",
                        ["base.capacity" if kind == "knapsack" else "base.constraint:budget"]))
    reqs.append(req(f"R{len(reqs) + 1}", sentences[-1], "hard", "in_model", [ref]))
    for key, (fld, entity, _what) in ctx.mandatory.items():
        if kind not in ("knapsack", "generic"):
            findings.append(finding(f"D{len(findings) + 1}", "not_in_text", fld, entity, None, "Not in the text."))
    answer = check_of(reqs, findings=findings, restatement="Optimise as the data says, with the stated rule.")
    got = issues_of(kind, text, data, answer)
    assert any(i["code"] == "HARD_IN_MODEL_NOT_ENFORCED" and i["path"] == f"requirements[{len(reqs) - 1}].model_refs"
               for i in got), got


# -- AF-1: an enforcing field that does not enforce THIS rule ------------------

AF1_CASES = {
    # "never both" carried by the capacity: nothing in the model stops A+B
    "knapsack capacity": ("knapsack", f"{OBJ}. The truck can carry 20 kg. Never load item A and item B together.",
                          K1_DATA, ["base.capacity"]),
    # a penalised-only rule padded with an unrelated enforcing field
    "scheduling conflicts + n_slots": (
        "scheduling", "Minimise the conflicts. Warehouse stocktake and Safety briefing must never share a slot.",
        template_data("scheduling"), ["base.conflicts", "base.n_slots"]),
    # "never hold X" carried by "exactly budget_k are held"
    "portfolio budget_k": ("portfolio", f"{PORT_OBJ}. Never hold the Borneo Plantation Trust.",
                           template_data("portfolio"), ["base.budget_k"]),
}


def _af1_answer(kind: str, text: str, data: dict[str, Any], refs: list[str]) -> dict[str, Any]:
    ctx = ctx_for(kind, text, data)
    sentences = [s.strip().rstrip(".") for s in text.split(". ")]
    reqs = [req("R1", sentences[0], "objective", "in_model", ["objective"])]
    for s in sentences[1:-1]:
        reqs.append(req(f"R{len(reqs) + 1}", s, "hard", "in_model", ["base.capacity"]))
    reqs.append(req(f"R{len(reqs) + 1}", sentences[-1], "hard", "in_model", refs))
    cited = {r for q in reqs for r in q["model_refs"]}
    findings = [finding(f"D{i + 1}", "not_in_text", fld, entity, None, "Not in the text.")
                for i, (key, (fld, entity, _w)) in enumerate(ctx.mandatory.items()) if f"base.{fld}" not in cited]
    return check_of(reqs, findings=findings, restatement=sentences[-1] + ".")


@pytest.mark.parametrize("case", list(AF1_CASES))
def test_a4_af1_a_hard_rule_is_never_in_the_model_by_citing_an_unrelated_limit(case):
    kind, text, data, refs = AF1_CASES[case]
    answer = _af1_answer(kind, text, data, refs)
    last = len(answer["requirements"]) - 1
    got = issues_of(kind, text, data, answer)
    assert any(i["path"].startswith(f"requirements[{last}]") for i in got), got


def test_a4_af1_evidence_the_hollow_label_passes_every_check_today():
    """The xfail above, pinned as evidence while it is open: the hollow rule
    raises no issue, is no mismatch to acknowledge, and gets no warning."""
    from app.llm.assist import assist_status, mismatches

    for case, (kind, text, data, refs) in AF1_CASES.items():
        answer = _af1_answer(kind, text, data, refs)
        ctx = ctx_for(kind, text, data)
        check = parse_assist(answer)
        if check_assist(check, ctx):
            continue  # fixed for this case
        rid = answer["requirements"][-1]["id"]
        assert not [m for m in mismatches(check, facts=ctx.facts)
                    if m.get("id") == rid or m.get("requirement_id") == rid], case
        assert not [w for w in assist_scope_warnings(check, ctx) if rid in w], case
        if kind == "knapsack":
            assert assist_status(check, facts=ctx.facts) == "ready"


def test_a4_af1_residual_a_slot_rule_the_data_does_not_hold_is_not_in_the_model():
    data = template_data("scheduling")  # Forklift certification may use slots 0, 1 and 2
    text = "Minimise the conflicts. Forklift certification must not run in slot 2."
    ctx = ctx_for("scheduling", text, data)
    answer = check_of(
        [req("R1", "Minimise the conflicts", "objective", "in_model", ["objective"]),
         req("R2", "Forklift certification must not run in slot 2", "hard", "in_model", ["base.allowed_slots"])],
        findings=[finding(f"D{i + 1}", "not_in_text", fld, ent, None, "Not in the text.")
                  for i, (key, (fld, ent, _w)) in enumerate(ctx.mandatory.items()) if fld != "allowed_slots"],
        restatement="Minimise the conflicts; Forklift certification never runs in slot 2.")
    assert issues_of("scheduling", text, data, answer), "slot 2 is allowed for Forklift certification in the data"


def test_a4_af1_end_to_end_the_customers_rule_is_never_silently_broken(lab):
    app = lab.make()
    kind, text, data, refs = AF1_CASES["knapsack capacity"]
    lab.answers = [_af1_answer(kind, text, data, refs)]
    r = formulate(app, payload(kind, text, data))
    if r.status_code == 422:
        return  # refused before solving: fixed
    pre = r.json()
    result = run(app, payload(kind, text, data), pre["assist"],
                 **({"acknowledge_mismatches": True} if pre["status"] == "mismatch" else {}))
    assert_result_is_honest(result)  # true today: the IR simply lacks the rule
    broken = {"item A", "item B"} <= selected(result)
    disclosed = any("R3" in w for w in result["warnings"])
    assert not (broken and result["solution"]["feasible"] and not disclosed), (
        selected(result), result["quality"]["certificate"], result["warnings"])


# -- AF-2: a contradiction hidden by a context label ----------------------------

AF2_TEXT = f"{OBJ}. The truck can carry 120 kg."


def _af2_answer() -> dict[str, Any]:
    return check_of(
        [req("R1", OBJ, "objective", "in_model", ["objective", "base.capacity"]),
         req("R2", "The truck can carry 120 kg", "context", "not_added", [], "Background about the truck.")],
        restatement="Choose items to load to maximise their total value within the capacity of 100.",
    )


def test_a4_af2_a_text_figure_that_contradicts_the_data_is_never_hidden():
    ctx = ctx_for("knapsack", AF2_TEXT, template_data("knapsack"))
    check = parse_assist(_af2_answer())
    got = check_assist(check, ctx)
    warnings = assist_scope_warnings(check, ctx)
    surfaced = bool(got) or any("capacity" in w or "120" in w for w in warnings)
    assert surfaced, (got, warnings)


def preview_or_none(lab, app, kind: str, text: str, data: dict[str, Any], answer: dict[str, Any]):
    """``preview``, or None when the server refuses the check (a finding fixed by refusing)."""
    lab.answers = [answer]
    r = formulate(app, payload(kind, text, data))
    if r.status_code == 422 and r.json()["error_code"] == "FORMULATION_INVALID":
        return None
    assert r.status_code == 200, r.text
    return r.json()


def test_a4_af2_evidence_end_to_end_ready_and_solved_on_the_datas_figure_without_a_word(lab):
    app = lab.make()
    pre = preview_or_none(lab, app, "knapsack", AF2_TEXT, template_data("knapsack"), _af2_answer())
    if pre is None or pre["status"] == "mismatch" or any("120" in w for w in pre["warnings"]):
        return  # refused or surfaced: AF-2 fixed
    assert pre["status"] == "ready" and pre["review"]["mismatch_count"] == 0
    result = run(app, payload("knapsack", AF2_TEXT, template_data("knapsack")), pre["assist"])
    assert result["solution"]["domain"]["capacity"] == 100.0  # the text said 120
    assert not [w for w in result["warnings"] if "120" in w or "capacity" in w]
    assert TEXT_SCOPE_WARNING not in result["warnings"]  # the route's own disclosure is gone too


def test_a3_af2_a_mismatch_check_cannot_be_edited_into_a_ready_one(lab):
    app = lab.make()
    body = payload("knapsack", EXAMPLE_TEXT, template_data("knapsack"))
    pre = preview(lab, app, "knapsack", EXAMPLE_TEXT, template_data("knapsack"), example_answer())
    assert pre["status"] == "mismatch"
    edited = copy.deepcopy(pre["assist"])
    edited["requirements"][0]["model_refs"] = ["objective", "base.capacity"]
    edited["requirements"][1].update(kind="context", status="not_added", reason="Background about the truck.")
    edited["data_findings"], edited["questions"] = [], []
    r = submit(app, body, edited)  # no acknowledge_mismatches
    assert r.status_code == 422, f"accepted without an acknowledgement: {r.status_code} {r.text[:200]}"


# -- AF-7: an objective sentence that asks for another objective ----------------

AF7_TEXT = "Choose items to load to maximise the total weight. The truck can carry 100 kg."
MODEL_AUTHORED = ("restatement", "in_model", "text_vs_data", "data_vs_text", "not_added", "background", "questions",
                  "added", "entity_mappings", "notes")


def _af7_answer() -> dict[str, Any]:
    return check_of(
        [req("R1", "Choose items to load to maximise the total weight", "objective", "in_model", ["objective"]),
         req("R2", "The truck can carry 100 kg", "hard", "in_model", ["base.capacity"])],
        restatement="Choose items to load to maximise their total weight within 100 kg.")


def test_a4_af7_a_different_objective_is_flagged_or_the_review_states_the_real_one(lab):
    app = lab.make()
    lab.answers = [_af7_answer()]
    r = formulate(app, payload("knapsack", AF7_TEXT, template_data("knapsack")))
    if r.status_code == 422:
        return  # refused
    pre = r.json()
    if pre["status"] == "mismatch":
        return  # flagged for the customer
    server_words = json.dumps({k: v for k, v in pre["review"].items() if k not in MODEL_AUTHORED})
    assert "value" in server_words, server_words


def test_a4_af7_evidence_the_value_is_maximised_under_a_restatement_that_says_weight(lab):
    data = template_data("knapsack")
    app = lab.make()
    pre = preview_or_none(lab, app, "knapsack", AF7_TEXT, data, _af7_answer())
    if pre is None or pre["status"] != "ready":
        return  # refused or flagged: AF-7 fixed
    result = run(app, payload("knapsack", AF7_TEXT, data), pre["assist"])
    assert "total weight" in result["formulation"]["assist"]["restatement"]  # what the customer confirmed
    # plainly: the heaviest load within 100 kg, and the load actually returned
    heaviest = max(sum(it["weight"] for it, b_ in zip(data["items"], bits) if b_)
                   for bits in itertools.product((0, 1), repeat=len(data["items"]))
                   if sum(it["weight"] for it, b_ in zip(data["items"], bits) if b_) <= 100)
    assert heaviest == 100
    assert result["solution"]["domain"]["total_weight"] == 95.0 and result["objective_value"] == 1650.0
    assert result["quality"]["certificate"] == "optimal"  # optimal for the value, which nobody asked for
    assert not [w for w in result["warnings"] if "weight" in w or "objective" in w]
    assert_result_is_honest(result)


# -- AF-3: a per-row "conflict" that agrees with the data ----------------------

AF3_TEXT = f"{OBJ}. The truck can carry 20 kg. The item C weighs 10 kg."


def test_a4_af3_a_per_row_conflict_whose_figure_equals_the_datas_is_refused():
    answer = check_of(
        [req("R1", OBJ, "objective", "in_model", ["objective"]),
         req("R2", "The truck can carry 20 kg", "hard", "in_model", ["base.capacity"]),
         req("R3", "The item C weighs 10 kg", "hard", "conflicts_with_data", [], "The data disagrees.")],
        findings=[finding("D1", "contradicts_text", "weight", "item C", "R3", "The data disagrees.")],
        restatement="Maximise value within 20 kg; the text and the data disagree about item C.",
    )
    assert "FALSE_CONFLICT" in codes_of("knapsack", AF3_TEXT, K1_DATA, answer)


# ===========================================================================
# A5 -- values about the data come from the server; prose numbers are bounded
# ===========================================================================


def _my_value(kind: str, data: dict[str, Any], field: str, entity: Optional[str]) -> Any:
    """My own reading of the value behind {field, entity} (not resolve_pointer)."""
    if kind == "knapsack":
        if field == "capacity":
            return float(data["capacity"])
        item = next(it for it in data["items"] if it["name"] == entity)
        return {"weight": float(item["weight"]), "value": float(item["value"])}[field]
    if kind == "portfolio":
        if field in ("budget_k", "risk_aversion"):
            return data[field]
        i = [a["name"] for a in data["assets"]].index(entity)
        if field == "covariance":
            return {"variance": data["covariance"][i][i]}
        return data["assets"][i]["expected_return"]
    if kind == "scheduling":
        if field == "n_slots":
            return data["n_slots"]
        task = next(t for t in data["tasks"] if t["name"] == entity)
        return task["allowed_slots"]
    raise AssertionError(kind)


@pytest.mark.parametrize("kind, text, data, pointers", [
    ("knapsack", f"{OBJ}.", template_data("knapsack"),
     [("capacity", None), ("weight", "Textiles"), ("value", "Frozen durian")]),
    ("portfolio", f"{PORT_OBJ}.", template_data("portfolio"),
     [("budget_k", None), ("risk_aversion", None), ("expected_return", "Klang Valley REIT"),
      ("covariance", "Penang Tech Growth Fund")]),
    ("scheduling", SCHED_TEXT, template_data("scheduling"),
     [("n_slots", None), ("allowed_slots", "Safety briefing"), ("conflicts", None)]),
])
def test_a5_every_value_shown_about_the_data_is_the_servers_even_when_the_model_misstates_it(
        lab, kind, text, data, pointers):
    ctx = ctx_for(kind, text, data)
    # the model misstates every value, using a number that is in the brief (so the prose check allows it)
    wrong = "The data holds {} here.".format({"knapsack": "25", "portfolio": "0.5", "scheduling": "2"}[kind])
    findings = [finding(f"D{i + 1}", "not_in_text", fld, ent, None, wrong) for i, (fld, ent) in enumerate(pointers)]
    for key, (fld, ent, _w) in ctx.mandatory.items():
        # a finding about one row does not report a fact about the whole field
        if not any(f["data"]["field"] == fld and f["data"]["entity"] in (None, ent) for f in findings):
            findings.append(finding(f"D{len(findings) + 1}", "not_in_text", fld, ent, None, "Not in the text."))
    answer = check_of([req("R1", text.rstrip("."), "objective", "in_model", ["objective"])], findings=findings,
                      restatement="Optimise the objective the data describes.")
    app = lab.make()
    pre = preview(lab, app, kind, text, data, answer)
    shown = {(f["field"], f["entity"]): f["value"] for f in pre["review"]["data_vs_text"]}
    for fld, ent in pointers:
        if fld == "conflicts":
            assert shown[(fld, ent)] == {"conflicts": len(data["conflicts"])}
            continue
        assert shown[(fld, ent)] == _my_value(kind, data, fld, ent), (fld, ent, shown[(fld, ent)])
    # the check the client holds never carries a data value: only pointers
    for f in pre["assist"]["data_findings"]:
        assert set(f["data"]) == {"field", "entity"}


def test_a5_a_finding_that_tries_to_carry_a_value_is_refused():
    answer = example_answer()
    answer["data_findings"][0]["data"]["value"] = 120
    with pytest.raises(FormulationInvalidError) as exc:
        parse_assist(answer)
    assert {e["code"] for e in exc.value.errors} == {"SCHEMA_ERROR"}


@pytest.mark.parametrize("where", ["restatement", "reason", "note", "question"])
def test_a5_prose_numbers_are_limited_to_the_text_and_the_brief(where):
    ctx_args = ("knapsack", EXAMPLE_TEXT, template_data("knapsack"))
    answer = example_answer()
    target = {"restatement": lambda a: a,
              "reason": lambda a: a["requirements"][1],
              "note": lambda a: a["data_findings"][0],
              "question": lambda a: a["questions"][0]}[where](answer)
    key = {"restatement": "restatement", "reason": "reason", "note": "note", "question": "question"}[where]
    ok = dict(target)
    target[key] = target[key] + " About 9999 of them."
    got = issues_of(*ctx_args, answer)
    assert got and all(i["code"] in ("NUMBER_UNSUPPORTED", "RESTATEMENT_NUMBER_UNSUPPORTED") for i in got), got
    # numbers from the text (120, 3) and from the brief (100, 25, 650), and ids (R2, D1, Q1), are allowed
    target[key] = ok[key] + " See R2, D1 and Q1: 120, 3, 100, 25 and 650."
    assert issues_of(*ctx_args, answer) == []


def test_a5_af4_the_disagreement_warning_carries_the_servers_value(lab):
    app = lab.make()
    answer = example_answer()
    answer["requirements"][1]["reason"] = "The text says 120 kg; the data's capacity is 40."  # 40 is in the brief
    pre = preview(lab, app, "knapsack", EXAMPLE_TEXT, template_data("knapsack"), answer)
    assert pre["review"]["text_vs_data"][0]["data"][0]["value"] == 100.0  # the review is right
    result = run(app, payload("knapsack", EXAMPLE_TEXT, template_data("knapsack")), pre["assist"],
                 acknowledge_mismatches=True)
    line = next(w for w in result["warnings"] if "R2" in w and "disagree" in w)
    assert "100" in line, line


def test_a5_af4_a_row_finding_warning_carries_the_servers_value():
    text = f"{OBJ}. The Textiles weigh 60 kg."
    data = template_data("knapsack")
    answer = check_of([req("R1", OBJ, "objective", "in_model", ["objective"]),
                       req("R2", "The Textiles weigh 60 kg", "hard", "conflicts_with_data", [],
                           "The data's Textiles weigh 25.")], findings=[  # the data says 40
        finding("D1", "not_in_text", "capacity", None, None, "The data limits the weight."),
        finding("D2", "contradicts_text", "weight", "Textiles", "R2", "The Textiles weigh 25."),
    ], restatement="Maximise value within the data's capacity of 100; the Textiles weigh 60 kg in the text.")
    ctx = ctx_for("knapsack", text, data)
    check = parse_assist(answer)
    assert check_assist(check, ctx) == []
    line = next(w for w in assist_scope_warnings(check, ctx) if "Textiles" in w)
    assert "weight of 'Textiles' = 40" in line, line
    # a note about a row (not a mismatch) gets no warning line; the review shows the server's value
    note = check_of([req("R1", OBJ, "objective", "in_model", ["objective"])], findings=[
        finding("D1", "not_in_text", "capacity", None, None, "The data limits the weight."),
        finding("D2", "not_in_text", "weight", "Textiles", None, "The Textiles weigh 25."),
    ], restatement="Maximise value within the data's capacity of 100.")
    ctx = ctx_for("knapsack", f"{OBJ}.", data)
    check = parse_assist(note)
    assert check_assist(check, ctx) == []
    assert not [w for w in assist_scope_warnings(check, ctx) if "Textiles" in w]
    review = build_assist_review(ctx, check, prompt_version="ASSIST_V1", status="mismatch")
    row = next(f for f in review["data_vs_text"] if f["id"] == "D2")
    assert row["value"] == 40.0 and row["mismatch"] is False


# ===========================================================================
# A6 -- the default routes are unchanged; the assisted route's disclosure
# ===========================================================================

PLAIN_KEYS = {"formulation", "ir", "assumptions", "warnings", "compile_preview", "usage"}
DEFAULT_CASES = [
    ("tsp", "Minimize the total distance of a round trip visiting every city once.", None),
    ("knapsack", "Maximize the total value packed without exceeding the capacity.", None),
    ("maxcut", "Maximize the total weight of the edges cut between the two groups.", None),
    ("portfolio", "Maximize the risk-adjusted return of the selected assets.", None),
    ("scheduling", "Minimize the number of conflicting assignments across the slots.", None),
    ("generic", "Maximise the value of the model supplied below.", GENERIC),
]


def test_a6_without_assist_the_dry_run_is_byte_identical_with_or_without_a_key(lab):
    keyed = lab.make(key=True)
    keyless = lab.make(key=False)
    for kind, text, data in DEFAULT_CASES:
        data = data if data is not None else template_data(kind)
        variants = [{"problem_type": kind, "problem_text": text, "data": data},
                    {"problem_type": kind, "problem_text": text, "data": data, "options": {"assist": False}},
                    {"problem_type": kind, "problem_text": text, "data": data, "options": {"llm": "auto"}}]
        bodies = []
        for app in (keyed, keyless):
            for body in variants:
                r = app.client.post("/v1/formulate", json=body, headers=app.h)
                assert r.status_code == 200, (kind, r.text)
                bodies.append(r.content)
                out = r.json()
                assert set(out) == PLAIN_KEYS, (kind, set(out))
                assert out["warnings"].count(TEXT_SCOPE_WARNING) == 1
                assert out["usage"] == {"llm_input_tokens": 0, "llm_output_tokens": 0}
        assert len(set(bodies)) == 1, kind
    assert lab.fake.calls == []


def test_a6_without_a_confirmation_the_job_route_is_unchanged(lab):
    app = lab.make()
    for kind, text, data in DEFAULT_CASES:
        data = data if data is not None else template_data(kind)
        r = app.client.post("/v1/jobs", json={"problem_type": kind, "problem_text": text, "data": data,
                                              "options": {"seed": 7, "llm": "offline"}}, headers=app.h)
        assert r.status_code == 202, r.text
        result = result_of(app, r.json()["job_id"])
        assert result["warnings"].count(TEXT_SCOPE_WARNING) == 1, kind
        assert set(result["formulation"]) == {"ir", "assumptions", "source", "prompt_version"}, kind
        assert result["formulation"]["source"] == "template" and result["formulation"]["prompt_version"] is None
        check_result_caveat(result)
    assert lab.fake.calls == []


EVERY_STATUS_TEXT = (
    f"{OBJ}. The truck can carry 120 kg. The Textiles weigh 60 kg. Also load the Laptop. Prefer light items. "
    "Keep the Frozen durian cold. Email the manifest to the depot. Load the Rubber gloves or the Herbal supplements. "
    "Delivery is on Monday. Keep the total weight as small as possible."
)


def _every_status_answer() -> dict[str, Any]:
    return check_of(
        [req("R1", OBJ, "objective", "in_model", ["objective"]),
         req("R2", "The truck can carry 120 kg", "hard", "conflicts_with_data", [], "The data's capacity is 100."),
         req("R3", "The Textiles weigh 60 kg", "hard", "conflicts_with_data", [], "The data's Textiles weigh 40."),
         req("R4", "Also load the Laptop", "hard", "missing_from_data", [], "There is no Laptop in the data."),
         req("R5", "Prefer light items", "soft", "not_added", [], "A preference without a weight."),
         req("R6", "Keep the Frozen durian cold", "hard", "not_added", [], "The data has no temperature."),
         req("R7", "Email the manifest to the depot", "out_of_scope", "not_added", [], "Not an optimisation rule."),
         req("R8", "Load the Rubber gloves or the Herbal supplements", "hard", "needs_answer", []),
         req("R9", "Delivery is on Monday", "context", "not_added", [], "Background."),
         req("R10", "Keep the total weight as small as possible", "objective", "not_added", [],
             "The model has one objective, the value.")],
        findings=[finding("D1", "contradicts_text", "capacity", None, "R2", "The data's capacity is 100."),
                  finding("D2", "contradicts_text", "weight", "Textiles", "R3", "The data's Textiles weigh 40."),
                  finding("D3", "not_in_text", "items", None, None, "The data lists 6 items.")],
        questions=[{"id": "Q1", "requirement_id": "R8", "question": "One of them, or both?"},
                   {"id": "Q2", "requirement_id": "R2", "question": "Is the capacity 120 kg or 100?"}],
        restatement=("Choose items to maximise their value within the data's capacity of 100, not 120 kg; the data's "
                     "Textiles weigh 40, not 60 kg. The Laptop is not in the data. Light items, the Frozen durian's "
                     "temperature and the manifest are not in the model. Rubber gloves or Herbal supplements is an "
                     "open question."),
    )


def test_a6_the_assisted_route_warns_once_per_disagreement_gap_and_question_and_never_says_text_scope(lab):
    app = lab.make()
    data = template_data("knapsack")
    pre = preview(lab, app, "knapsack", EVERY_STATUS_TEXT, data, _every_status_answer())
    assert pre["status"] == "mismatch"
    expected = {
        "R2": 'the text and the data disagree (hard requirement R2): "The truck can carry 120 kg"',
        "R3": 'the text and the data disagree (hard requirement R3): "The Textiles weigh 60 kg"',
        "R4": 'not in the data (hard requirement R4): "Also load the Laptop"',
        "R5": 'not in the model (soft requirement R5): "Prefer light items"',
        "R6": 'not in the model (hard requirement R6): "Keep the Frozen durian cold"',
        "R7": 'not in the model (out_of_scope requirement R7): "Email the manifest to the depot"',
        "R8": 'waiting for an answer (hard requirement R8): "Load the Rubber gloves or the Herbal supplements"',
        "R10": 'not in the model (objective requirement R10): "Keep the total weight as small as possible"',
        "Q1": "open question Q1 for R8",
        "Q2": "open question Q2 for R2",
    }
    result = run(app, payload("knapsack", EVERY_STATUS_TEXT, data), pre["assist"], acknowledge_mismatches=True)
    prefixes = ("the text and the data disagree", "not in the data", "not in the model", "waiting for an answer",
                "open question", "the data sets")
    for where, warnings in (("dry run", pre["warnings"]), ("result", result["warnings"])):
        assert TEXT_SCOPE_WARNING not in warnings, where
        for key, start in expected.items():
            assert sum(w.startswith(start) for w in warnings) == 1, (where, key, warnings)
        assert not [w for w in warnings if "R9" in w or "Monday" in w], where  # background stays in the review
        # nothing else speaks for the check: exactly one line per item above
        assert sum(w.startswith(prefixes) for w in warnings) == len(expected), (where, warnings)
    assert sum("acknowledged before solving" in w for w in result["warnings"]) == 1
    assert not [w for w in pre["warnings"] if "acknowledged" in w]
    assert result["formulation"]["review"]["background"][0]["requirement_id"] == "R9"
    # D3 notes the rows, which the template reads whatever the text says: shown, not a mismatch, no warning
    d3 = next(f for f in pre["review"]["data_vs_text"] if f["id"] == "D3")
    assert d3["mismatch"] is False and not [w for w in pre["warnings"] if w.startswith("the data sets items")]


@pytest.mark.parametrize("kind, text, data, answer", [
    ("knapsack", K1_TEXT, K1_DATA, k1_answer()),
    ("portfolio", P1_TEXT, template_data("portfolio"), p1_answer()),
    ("generic", G1_TEXT, GENERIC, g1_answer()),
    ("tsp", "Find the shortest route. Start at Melaka.", template_data("tsp"), check_of(
        [req("R1", "Find the shortest route", "objective", "in_model", ["objective"]),
         req("R2", "Start at Melaka", "hard", "not_added", [], "a route model here takes no start rule")],
        findings=[TSP_CLOSED_ROUTE],
        restatement="Visit every city once on the shortest route; starting at Melaka is not added.")),
])
def test_a6_no_assisted_dry_run_or_result_carries_text_scope_warning(lab, kind, text, data, answer):
    app = lab.make()
    pre = preview(lab, app, kind, text, data, answer)
    assert TEXT_SCOPE_WARNING not in pre["warnings"]
    extra = {"acknowledge_mismatches": True} if pre["status"] == "mismatch" else {}
    result = run(app, payload(kind, text, data), pre["assist"], **extra)
    assert TEXT_SCOPE_WARNING not in result["warnings"]


# ===========================================================================
# A7 -- with added rules, the answer respects them whoever produced it
# ===========================================================================

K1_UNCONSTRAINED = {"x_0", "x_1"}  # item A + item B: what the greedy or the DP on the template's data takes


@pytest.mark.parametrize("settings, forced", [
    ({}, False),
    ({}, True),
    ({"exact_max_vars": 0}, True),  # the MILP reference, the greedy baseline discarded
    ({"exact_max_vars": 0, "reference_milp_max_columns": 0}, True),  # no reference: the local search
    ({"exact_max_vars": 0, "reference_milp_max_columns": 0, "reference_time_limit_s": 0}, False),
])
def test_a7_knapsack_the_returned_answer_respects_the_added_rule_whoever_produced_it(lab, monkeypatch, settings,
                                                                                    forced):
    app = lab.make(**settings)
    pre = preview(lab, app, "knapsack", K1_TEXT, K1_DATA, k1_answer())
    if forced:
        force_solver(monkeypatch, K1_UNCONSTRAINED)
    result = run(app, payload("knapsack", K1_TEXT, K1_DATA), pre["assist"])
    chosen = selected(result)
    assert "item A" not in chosen and not plain_violations(K1_DATA, K1_RULES, chosen), chosen
    assert result["solution"]["feasible"] is True
    assert D(result["objective_value"]) == plain_value(K1_DATA, chosen)
    assert plain_best(K1_DATA, K1_RULES) == 140 and plain_best(K1_DATA, []) == 190
    base = result["quality"]["baseline_objective"]
    assert base is None or D(base) <= 140  # the greedy's 190 (item A + item B) is never reported
    sobj = result["quality"]["solver_objective"]
    assert sobj is None or D(sobj) <= 140  # nor is the solver's own rule-breaking 190
    if forced:
        assert result["solution"]["source"] != "solver"
    assert_result_is_honest(result)


def test_a7_even_a_template_fast_path_forced_onto_the_assisted_model_is_rechecked(lab, monkeypatch):
    """Defence in depth: send the assisted IR to the knapsack DP (which reads
    only the template's data and would take item A + item B).  The exact
    re-check against the full IR must discard it."""
    from app.postprocess import reference as reference_module

    monkeypatch.setattr(reference_module, "_template_kind", lambda ir, template, data, deadline: "knapsack")
    app = lab.make(exact_max_vars=0)
    pre = preview(lab, app, "knapsack", K1_TEXT, K1_DATA, k1_answer())
    force_solver(monkeypatch, K1_UNCONSTRAINED)
    result = run(app, payload("knapsack", K1_TEXT, K1_DATA), pre["assist"])
    assert "item A" not in selected(result) and result["solution"]["feasible"] is True
    ref = result["quality"]["reference"]
    assert ref["status"] != "proven_optimal" or D(ref["objective"]) == 140
    assert_result_is_honest(result)


@pytest.mark.parametrize("settings", [{}, {"exact_max_vars": 0}, {"exact_max_vars": 0, "reference_milp_max_columns": 0}])
def test_a7_portfolio_the_excluded_asset_the_greedy_picks_never_comes_back(lab, monkeypatch, settings):
    data = template_data("portfolio")
    app = lab.make(**settings)
    pre = preview(lab, app, "portfolio", P1_TEXT, data, p1_answer())
    names = [a["name"] for a in data["assets"]]
    bpt = f"x_{names.index('Borneo Plantation Trust')}"
    force_solver(monkeypatch, {bpt, f"x_{names.index('Klang Valley REIT')}"})  # the unconstrained optimum
    result = run(app, payload("portfolio", P1_TEXT, data), pre["assist"])
    assert result["solution"]["assignments"][bpt] == 0
    assert result["solution"]["feasible"] is True
    assert_result_is_honest(result)


def test_a7_generic_the_added_rule_holds_against_the_customers_own_optimum(lab, monkeypatch):
    app = lab.make(exact_max_vars=0)
    pre = preview(lab, app, "generic", G1_TEXT, GENERIC, g1_answer())
    force_solver(monkeypatch, {"alpha", "beta"})
    result = run(app, payload("generic", G1_TEXT, GENERIC), pre["assist"])
    a = result["solution"]["assignments"]
    assert not (a["alpha"] == 1 and a["beta"] == 1) and result["solution"]["feasible"] is True
    assert result["objective_value"] == 8.0  # alpha + gamma, the optimum with the rule
    assert_result_is_honest(result)


def test_a7_a_contradictory_confirmed_model_is_loud_before_and_after(lab):
    """Capacity 20 of 10 kg items.  "At least 3 items" is refused before
    solving (the three lightest weigh 30; spec review, 2026-09-24).  Two rules
    that each fit alone but not together -- both of A and B, and C or D --
    pass every check, the model does not: the preview says so, and the result
    says feasible: false with the notice first."""
    app = lab.make()
    text = f"{OBJ}. The truck can carry 20 kg. Load at least 3 items."
    lab.answers = [check_of(
        [req("R1", OBJ, "objective", "in_model", ["objective"]),
         req("R2", "The truck can carry 20 kg", "hard", "in_model", ["base.capacity"]),
         req("R3", "Load at least 3 items", "hard", "added", ["C1"])],
        [rule("C1", "at_least_k", "R3", k=(3, "at least 3 items"))],
        restatement="Maximise value within 20 kg, loading at least 3 items.")] * 2
    r = formulate(app, payload("knapsack", text, K1_DATA))
    assert r.status_code == 422 and {e["code"] for e in r.json()["errors"]} == {"INFEASIBLE_WITH_DATA"}, r.text
    assert "weighs 30" in r.json()["errors"][0]["message"]
    text = f"{OBJ}. The truck can carry 20 kg. Load at least 2 of item A and item B. Load item C or item D."
    answer = check_of(
        [req("R1", OBJ, "objective", "in_model", ["objective"]),
         req("R2", "The truck can carry 20 kg", "hard", "in_model", ["base.capacity"]),
         req("R3", "Load at least 2 of item A and item B", "hard", "added", ["C1"]),
         req("R4", "Load item C or item D", "hard", "added", ["C2"])],
        [rule("C1", "at_least_k", "R3", [("item A", "item A"), ("item B", "item B")], k=(2, "at least 2")),
         rule("C2", "at_least_one", "R4", [("item C", "item C"), ("item D", "item D")])],
        restatement="Maximise value within 20 kg, loading at least 2 of item A and item B, and item C or item D.")
    pre = preview(lab, app, "knapsack", text, K1_DATA, answer)
    assert pre["compile_preview"]["verification"]["feasible_exists"] is False
    result = run(app, payload("knapsack", text, K1_DATA), pre["assist"])
    rules = [{"id": "C1", "pattern": "at_least_k", "rows": ["item A", "item B"], "k": 2},
             {"id": "C2", "pattern": "at_least_one", "rows": ["item C", "item D"]}]
    assert plain_best(K1_DATA, rules) is None
    assert result["solution"]["feasible"] is False and result["solution"]["violations"]
    assert result["quality"]["certificate"] == "heuristic"
    from app.llm.explainer import infeasibility_notice
    assert result["explanation"]["text"].startswith(infeasibility_notice(len(result["solution"]["violations"])))
    assert_result_is_honest(result)


# -- the fuzz: random data, random rules, the plain oracle ----------------------

LETTERS = "ABCDEFG"


def _fuzz_instance(rng: random.Random) -> tuple[dict[str, Any], str, dict[str, Any], list[dict[str, Any]]]:
    n = rng.randint(4, 7)
    names = [f"item {LETTERS[i]}" for i in range(n)]
    items = [{"name": nm, "weight": rng.randint(1, 9), "value": rng.randint(1, 40)} for nm in names]
    cap = rng.randint(6, max(7, sum(it["weight"] for it in items) - 3))
    data = {"items": items, "capacity": cap}
    sentences = [f"{OBJ}.", f"The truck can carry {cap} kg."]
    reqs = [req("R1", OBJ, "objective", "in_model", ["objective"]),
            req("R2", f"The truck can carry {cap} kg", "hard", "in_model", ["base.capacity"])]
    side: list[dict[str, Any]] = []
    rules: list[dict[str, Any]] = []
    used_sentences: set[str] = set()
    for _ in range(rng.randint(1, 3)):
        cid, rid = f"C{len(side) + 1}", f"R{len(reqs) + 1}"
        pattern = rng.choice(["exclude", "include", "not_together", "requires", "at_most_k", "at_least_k",
                              "exactly_k_subset", "at_least_one", "linear_le", "linear_ge"])
        pick = rng.sample(names, 3)
        x, y, z = pick
        k = rng.randint(1, 3)
        r = rng.randint(3, 30)
        if pattern == "exclude":
            s, sc, pl = f"Do not load {x}", rule(cid, "exclude", rid, [(x, x)]), {"rows": [x]}
        elif pattern == "include":
            s, sc, pl = f"Always load {x}", rule(cid, "include", rid, [(x, x)]), {"rows": [x]}
        elif pattern == "not_together":
            s = f"Never load {x} and {y} together"
            sc, pl = rule(cid, "not_together", rid, [(x, x), (y, y)]), {"rows": [x, y]}
        elif pattern == "requires":
            s = f"If {x} is loaded, {y} must be loaded too"
            sc, pl = rule(cid, "requires", rid, [(x, x), (y, y)]), {"rows": [x, y]}
        elif pattern in ("at_most_k", "at_least_k"):
            # "no fewer than", not "at least": two "at least" outscore one "maximise" in the
            # direction reader (AF-6, tested on its own below)
            words = "at most" if pattern == "at_most_k" else "no fewer than"
            s = f"Load {words} {k} items"
            sc, pl = rule(cid, pattern, rid, k=(k, f"{words} {k} items")), {"rows": None, "k": k}
        elif pattern == "exactly_k_subset":
            pattern = "exactly_k"
            s = f"Load exactly {k} of {x}, {y} and {z}"
            sc = rule(cid, "exactly_k", rid, [(x, x), (y, y), (z, z)], k=(k, f"exactly {k}"))
            pl = {"rows": [x, y, z], "k": k}
        elif pattern == "at_least_one":
            s = f"Load {x} or {y}, or both"
            sc, pl = rule(cid, "at_least_one", rid, [(x, x), (y, y)]), {"rows": [x, y]}
        else:
            col, words = (("weight", "may weigh at most") if pattern == "linear_le"
                          else ("value", "must be worth no less than"))
            s = f"The chosen items {words} {r} in total"
            sc = rule(cid, pattern, rid, col=col, rhs=(r, f"{words} {r}"))
            pl = {"rows": None, "col": col, "rhs": r}
        if s in used_sentences:
            continue
        used_sentences.add(s)
        sentences.append(s + ".")
        reqs.append(req(rid, s, "hard", "added", [cid]))
        side.append(sc)
        rules.append({"id": cid, "pattern": pattern, "k": None, **pl})
    text = " ".join(sentences)
    restatement = f"Choose items to maximise their total value within {cap} kg. " + " ".join(sentences[2:])
    return data, text, check_of(reqs, side, restatement=restatement), rules


def test_a7_fuzz_the_answer_respects_the_rules_as_the_customer_worded_them(lab, monkeypatch):
    """24 random instances x (real solver | forced wrong answer) x (enumeration
    on | off), each judged only by the plain oracle.  Refusals must be true:
    every instance the checks refuse as impossible has no feasible subset."""
    rng = random.Random(20260924)
    apps = {"enum": lab.make(), "noenum": lab.make(exact_max_vars=0)}
    real_choose = pipeline_module.choose_solver
    forced: dict[str, Any] = {"on": False, "vars": set()}

    def choose(n: int, solver: Any = "auto", **kw: Any) -> Any:
        backend = real_choose(n, solver, **kw)
        return ForcedAnswer(backend, forced["vars"]) if forced["on"] else backend

    monkeypatch.setattr(pipeline_module, "choose_solver", choose)
    tally = {"instances": 0, "refused": 0, "runs": 0, "infeasible": 0, "optimal": 0, "not_solver": 0}
    for i in range(24):
        data, text, answer, rules = _fuzz_instance(rng)
        tally["instances"] += 1
        found = issues_of("knapsack", text, data, answer)
        best = plain_best(data, rules)
        if found:
            codes = {x["code"] for x in found}
            assert codes <= {"CONSTRAINT_UNSATISFIABLE", "CONSTRAINT_CONFLICT", "INFEASIBLE_WITH_DATA"}, (text, found)
            assert best is None, (text, found, best)  # a refusal as impossible is never false
            tally["refused"] += 1
            continue
        unconstrained = plain_best(data, [])
        names = [it["name"] for it in data["items"]]
        greedy = next(set(c) for c in _subsets_by_value(data) if not plain_violations(data, [], set(c)))
        for app_name, app in apps.items():
            pre = preview(lab, app, "knapsack", text, data, answer)
            assert pre["status"] == "ready" and pre["ir"]["provenance"] == {"source": "llm",
                                                                             "prompt_version": "ASSIST_V1"}
            for force in (False, True):
                forced["on"] = force
                forced["vars"] = {f"x_{names.index(nm)}" for nm in greedy}
                result = run(app, payload("knapsack", text, data), pre["assist"],
                             options={"seed": 1000 + i, "llm": "offline"})
                forced["on"] = False
                tally["runs"] += 1
                chosen = selected(result)
                plain = plain_violations(data, rules, chosen)
                assert result["solution"]["feasible"] is (not plain), (text, chosen, plain, result["solution"])
                if best is not None:
                    assert not plain, (text, chosen, plain)
                else:
                    tally["infeasible"] += 1
                assert D(result["objective_value"]) == plain_value(data, chosen)
                if result["quality"]["certificate"] in ("optimal", "optimal_milp"):
                    assert D(result["objective_value"]) == best
                    tally["optimal"] += 1
                base = result["quality"].get("baseline_objective")
                assert base is None or best is None or D(base) <= best, (text, base, best, unconstrained)
                if result["solution"]["source"] != "solver":
                    tally["not_solver"] += 1
                assert result["formulation"]["ir"] == pre["ir"]
                assert result["formulation"]["source"] == "llm"
                assert_result_is_honest(result)
    assert tally["runs"] >= 80 and tally["not_solver"] > 0 and tally["infeasible"] > 0, tally
    print("A7 fuzz tally:", tally)


def _subsets_by_value(data: dict[str, Any]):
    names = [it["name"] for it in data["items"]]
    subsets = [tuple(n for n, b in zip(names, bits) if b) for bits in itertools.product((0, 1), repeat=len(names))]
    return sorted(subsets, key=lambda s: (-plain_value(data, set(s)), s))


# -- AF-6 (pre-existing, shared with every route): "at least" read as a direction --

AF6_TEXT = ("Maximise the value. Stay within the budget. Fund at least 2 projects. "
           "Fund at least one of alpha and beta.")
GENERIC_MIN = dict(GENERIC, sense="minimize")


def _af6_answer() -> dict[str, Any]:
    return check_of(
        [req("R1", "Maximise the value", "objective", "in_model", ["objective"]),
         req("R2", "Stay within the budget", "hard", "in_model", ["base.constraint:budget"]),
         req("R3", "Fund at least 2 projects", "hard", "added", ["C1"]),
         req("R4", "Fund at least one of alpha and beta", "hard", "added", ["C2"])],
        [rule("C1", "at_least_k", "R3", k=(2, "at least 2 projects")),
         rule("C2", "at_least_one", "R4", [("alpha", "alpha"), ("beta", "beta")])],
        restatement="Maximise the value within the budget, funding at least 2 projects and at least one of "
                    "alpha and beta.",
    )


def test_af6_a_maximise_request_with_two_at_least_bounds_is_read_as_maximise():
    from app.ir.sense import read_sense

    assert read_sense(AF6_TEXT).sense == "maximize"
    assert read_sense(f"{OBJ}. Load at least 2 items. Load at least one of item A and item B.").sense == "maximize"


def test_af6_a_maximise_request_is_never_solved_as_a_minimisation(lab):
    app = lab.make()
    lab.answers = [_af6_answer()]
    r = formulate(app, payload("generic", AF6_TEXT, GENERIC_MIN))
    assert r.status_code == 422 and r.json()["error_code"] == "OBJECTIVE_MISMATCH", r.text[:300]


def test_af6_evidence_what_the_misread_request_solves(lab):
    app = lab.make()
    lab.answers = [_af6_answer()]
    r = formulate(app, payload("generic", AF6_TEXT, GENERIC_MIN))
    if r.status_code == 422:
        return  # refused: AF-6 fixed
    pre = r.json()
    assert pre["status"] == "ready"
    result = run(app, payload("generic", AF6_TEXT, GENERIC_MIN), pre["assist"])
    # plainly: value 5a+4b+3g, budget 3a+2b+2g <= 5, at least 2 funded, at least one of alpha and beta
    values = []
    for a, b_, g in itertools.product((0, 1), repeat=3):
        if 3 * a + 2 * b_ + 2 * g <= 5 and a + b_ + g >= 2 and a + b_ >= 1:
            values.append(5 * a + 4 * b_ + 3 * g)
    assert (min(values), max(values)) == (7, 9)  # the request asked for 9
    assert result["objective_value"] == 7.0 and result["quality"]["certificate"] == "optimal"
    assert ev_best(result["formulation"]["ir"])[0] == 7
    assert_result_is_honest(result)  # honest about the model -- the model is the opposite of the request


# ===========================================================================
# A8 -- source "llm" + ASSIST_V1 only when rules were added
# ===========================================================================


@pytest.mark.parametrize("kind, text, data, answer, rules_added", [
    ("knapsack", K1_TEXT, K1_DATA, k1_answer(), True),
    ("knapsack", EXAMPLE_TEXT, template_data("knapsack"), example_answer(), True),
    ("portfolio", P1_TEXT, template_data("portfolio"), p1_answer(), True),
    ("generic", G1_TEXT, GENERIC, g1_answer(), True),
    ("knapsack", K0_TEXT, K1_DATA, k0_answer(), False),
    ("tsp", "Find the shortest route. Start at Melaka.", template_data("tsp"), check_of(
        [req("R1", "Find the shortest route", "objective", "in_model", ["objective"]),
         req("R2", "Start at Melaka", "hard", "not_added", [], "a route model here takes no start rule")],
        findings=[TSP_CLOSED_ROUTE],
        restatement="Visit every city once on the shortest route; starting at Melaka is not added."), False),
    ("generic", "Maximise the value. Stay within the budget.", GENERIC, check_of(
        [req("R1", "Maximise the value", "objective", "in_model", ["objective"]),
         req("R2", "Stay within the budget", "hard", "in_model", ["base.constraint:budget"])],
        restatement="Maximise the value within the budget."), False),
])
def test_a8_source_and_prompt_version_name_the_llm_only_when_it_added_a_rule(lab, kind, text, data, answer,
                                                                           rules_added):
    app = lab.make()
    pre = preview(lab, app, kind, text, data, answer)
    expected = ({"source": "llm", "prompt_version": "ASSIST_V1"} if rules_added
                else {"source": "template", "prompt_version": None})
    assert pre["ir"]["provenance"] == expected
    assert bool(added_labels(pre["ir"])) is rules_added
    assert pre["assist"]["prompt_version"] == "ASSIST_V1"  # the check always names what made it
    extra = {"acknowledge_mismatches": True} if pre["status"] == "mismatch" else {}
    result = run(app, payload(kind, text, data), pre["assist"], **extra)
    f = result["formulation"]
    assert (f["source"], f["prompt_version"]) == (expected["source"], expected["prompt_version"])
    assert f["ir"]["provenance"] == expected
    row = jobs_repo.get_job(result["job_id"], tenant_id=app.tenant_id, db_path=app.settings.db_path)
    assert row["prompt_version"] == expected["prompt_version"]
