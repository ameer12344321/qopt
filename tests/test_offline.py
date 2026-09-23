"""SPEC section 11 row ``test_offline.py``: the offline keyword router and
the explainer's honesty mechanics.

Pins: router keyword groups (SPEC section 9) and determinism (two runs of the
same text -> byte-identical IR JSON), regex number/list extraction, the
``"demo data used (offline mode)"`` assumption, the NO_LLM_AVAILABLE message
content for unroutable text; the numeral post-check (payload numbers at 0-4
decimals accepted, invented ones rejected); the caveat always appended by
code; the infeasibility notice prepended when ``feasible`` is false; the LLM
explanation discarded on a numeral miss or any exception (never raises).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.config import Settings
from app.errors import NoLlmAvailableError
from app.ir.validate import lint_ir
from app.llm import (
    audited_verdict,
    DEMO_ASSUMPTION,
    SUPPORTED_TYPES,
    ExplanationOutcome,
    build_explainer_system_blocks,
    explain,
    extract_data,
    formulate_offline,
    infeasibility_notice,
    numeral_post_check,
    render_generic,
    route_problem_type,
)
from app.templates._common import AUDIT_FLAG, SOURCE_FLAG, quality_sentences
from tests.caveat_check import body_of, check_outcome_caveat
from app.templates.registry import REGISTRY, TEMPLATE_IDS, get_demo_data


@pytest.fixture(autouse=True)
def _no_real_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("QOPT_ANTHROPIC_API_KEY", raising=False)


# ---------------------------------------------------------------------------
# router
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Plan the shortest route for the van.", "tsp"),
        ("We must visit six cities and come home.", "tsp"),
        ("Travel plan for the sales rep.", "tsp"),
        ("Pack the knapsack.", "knapsack"),
        ("What should we pack given the weight limit?", "knapsack"),
        ("The truck has a capacity of 15 tonnes.", "knapsack"),
        ("Cut the network into two groups.", "maxcut"),
        ("Partition the servers.", "maxcut"),
        ("Split the sites into two groups with maximum links between them.", "maxcut"),
        ("Build a portfolio of funds.", "portfolio"),
        ("Where should we invest? Balance return against risk.", "portfolio"),
        ("Pick three assets.", "portfolio"),
        ("Schedule the maintenance jobs.", "scheduling"),
        ("Assign nurses to shifts.", "scheduling"),
        ("Put each task in a slot.", "scheduling"),
    ],
)
def test_keyword_router(text, expected):
    assert route_problem_type(text) == expected


@pytest.mark.parametrize("template_id", list(TEMPLATE_IDS))
def test_each_template_example_text_routes_to_itself(template_id):
    assert route_problem_type(REGISTRY[template_id].example_text) == template_id


@pytest.mark.parametrize("text", ["", "   ", None, "Maximise shareholder happiness with a spreadsheet."])
def test_unroutable_text_routes_to_none(text):
    assert route_problem_type(text) is None


def test_supported_types_are_the_five_registry_templates():
    assert SUPPORTED_TYPES == tuple(TEMPLATE_IDS)
    assert len(SUPPORTED_TYPES) == 5


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Find the shortest route visiting four cities.",
        "A courier van has capacity 15 kg; which items to pack?",
        REGISTRY["tsp"].example_text,
        REGISTRY["knapsack"].example_text,
        REGISTRY["maxcut"].example_text,
        REGISTRY["portfolio"].example_text,
        REGISTRY["scheduling"].example_text,
    ],
)
def test_same_input_gives_byte_identical_ir(text):
    first = formulate_offline(text)
    second = formulate_offline(text)
    assert first.ir.model_dump_json() == second.ir.model_dump_json()
    assert first.formulation.model_dump_json() == second.formulation.model_dump_json()
    assert first.assumptions == second.assumptions
    assert first.source == "offline"
    assert first.prompt_version is None
    assert first.usage == {"llm_input_tokens": 0, "llm_output_tokens": 0}
    assert first.ir.provenance.source == "offline"
    assert lint_ir(first.ir) == []
    assert any("demo-grade" in w for w in first.warnings)


# ---------------------------------------------------------------------------
# extraction + demo data
# ---------------------------------------------------------------------------


def test_capacity_number_is_extracted_and_demo_items_flagged():
    outcome = formulate_offline("A courier van has capacity 15 kg; which items to pack?")
    assert outcome.kind == "knapsack"
    assert outcome.formulation.data.capacity == 15.0
    assert [i.name for i in outcome.formulation.data.items] == [
        i["name"] for i in get_demo_data("knapsack")["items"]
    ]
    assert DEMO_ASSUMPTION in outcome.assumptions
    assert "capacity 15 taken from the text" in outcome.assumptions
    assert DEMO_ASSUMPTION in outcome.ir.assumptions
    # the capacity constraint really carries the extracted number
    cap = next(c for c in outcome.ir.constraints if c.label == "capacity")
    assert cap.rhs == 15.0


@pytest.mark.parametrize(
    "text, capacity",
    [
        ("capacity 15", 15.0),
        ("Capacity of 42.5 kg", 42.5),
        ("capacity: 7", 7.0),
        ("100 kg of spare capacity", 100.0),
        ("the capacity is limited to 30 units", 30.0),
    ],
)
def test_capacity_regex_forms(text, capacity):
    data, _ = extract_data("knapsack", "knapsack " + text)
    assert data["capacity"] == capacity


def test_item_list_extraction_needs_no_demo_data():
    text = "Knapsack with capacity 10. Items: laptop 3 10, camera 1 5, tent 4 7."
    outcome = formulate_offline(text)
    items = outcome.formulation.data.items
    assert [(i.name, i.weight, i.value) for i in items] == [
        ("laptop", 3.0, 10.0),
        ("camera", 1.0, 5.0),
        ("tent", 4.0, 7.0),
    ]
    assert outcome.formulation.data.capacity == 10.0
    assert DEMO_ASSUMPTION not in outcome.assumptions
    assert len(outcome.ir.variables) == 3


def test_knapsack_example_text_is_fully_extracted():
    outcome = formulate_offline(REGISTRY["knapsack"].example_text)
    expected = REGISTRY["knapsack"].example_formulation["data"]
    got = outcome.formulation.data.model_dump()
    assert [i["name"].lower() for i in got["items"]] == [i["name"].lower() for i in expected["items"]]
    assert [(i["weight"], i["value"]) for i in got["items"]] == [
        (float(i["weight"]), float(i["value"])) for i in expected["items"]
    ]
    assert got["capacity"] == 100.0
    assert DEMO_ASSUMPTION not in outcome.assumptions


def test_tsp_pairwise_distances_build_the_matrix():
    outcome = formulate_offline(REGISTRY["tsp"].example_text)
    expected = REGISTRY["tsp"].example_formulation["data"]
    data = outcome.formulation.data
    assert data.cities == expected["cities"]
    assert data.distance_matrix == [[float(x) for x in row] for row in expected["distance_matrix"]]
    assert DEMO_ASSUMPTION not in outcome.assumptions
    assert any("symmetric" in a for a in outcome.assumptions)


def test_tsp_without_a_complete_matrix_uses_demo_data():
    outcome = formulate_offline("Route the van through Ipoh, Melaka and Kuantan; Ipoh-Melaka 200.")
    assert outcome.kind == "tsp"
    assert outcome.formulation.data.cities == get_demo_data("tsp")["cities"]
    assert DEMO_ASSUMPTION in outcome.assumptions


def test_maxcut_links_are_extracted():
    outcome = formulate_offline(REGISTRY["maxcut"].example_text)
    data = outcome.formulation.data
    expected = REGISTRY["maxcut"].example_formulation["data"]
    assert set(data.nodes) == set(expected["nodes"])
    assert len(data.edges) == 7
    assert {(e.u, e.v, e.weight) for e in data.edges} == {
        (e["u"], e["v"], float(e["weight"])) for e in expected["edges"]
    }
    assert DEMO_ASSUMPTION not in outcome.assumptions


def test_portfolio_numbers_overlay_demo_assets():
    outcome = formulate_offline("Build a portfolio: pick exactly 2 funds with a risk aversion of 0.8.")
    data = outcome.formulation.data
    assert data.budget_k == 2 and data.risk_aversion == 0.8
    assert [a.name for a in data.assets] == [a["name"] for a in get_demo_data("portfolio")["assets"]]
    assert DEMO_ASSUMPTION in outcome.assumptions
    assert "budget_k 2 taken from the text" in outcome.assumptions
    pick = next(c for c in outcome.ir.constraints if c.type == "exactly_k")
    assert pick.k == 2


def test_scheduling_slot_count_overlays_only_when_valid_for_demo_tasks():
    six = formulate_offline("Schedule the crew into 6 slots.")
    assert six.formulation.data.n_slots == 6
    assert "n_slots 6 taken from the text" in six.assumptions
    two = formulate_offline("Schedule the crew into 2 slots.")
    assert two.formulation.data.n_slots == get_demo_data("scheduling")["n_slots"]
    assert DEMO_ASSUMPTION in two.assumptions and DEMO_ASSUMPTION in six.assumptions


@pytest.mark.parametrize("template_id", list(TEMPLATE_IDS))
def test_pure_demo_path_builds_a_valid_ir_for_every_type(template_id):
    outcome = formulate_offline(f"please solve my {template_id} problem")
    assert outcome.kind == template_id
    assert DEMO_ASSUMPTION in outcome.assumptions
    demo = REGISTRY[template_id].data_model.model_validate(get_demo_data(template_id))
    assert outcome.formulation.data.model_dump() == demo.model_dump()
    assert lint_ir(outcome.ir) == []


# ---------------------------------------------------------------------------
# NO_LLM_AVAILABLE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["Maximise shareholder happiness with a spreadsheet.", "", "   "])
def test_unsupported_text_raises_no_llm_available_with_guidance(text):
    with pytest.raises(NoLlmAvailableError) as info:
        formulate_offline(text)
    exc = info.value
    assert exc.error_code == "NO_LLM_AVAILABLE"
    assert exc.http_status == 422
    assert exc.stage == "formulating"
    for name in TEMPLATE_IDS:
        assert name in exc.detail
    assert "problem_type + data" in exc.detail
    assert exc.details["supported_types"] == list(TEMPLATE_IDS)
    body = exc.problem_dict("req-1")
    assert body["error_code"] == "NO_LLM_AVAILABLE"
    assert body["supported_types"] == list(TEMPLATE_IDS)


# ---------------------------------------------------------------------------
# numeral post-check
# ---------------------------------------------------------------------------

PAYLOAD = {
    "solution": {
        "domain": {"tour": ["KL", "Ipoh"], "total_distance": 1245.0},
        "assignments": {"x_0_1": 1},
    },
    "objective_value": 1245.0,
    "kpis": {"total_distance": 1245.0, "average_leg": 311.25, "improvement": 0.105, "n": 4, "pct": 10.4567},
    "quality": {"certificate": "heuristic", "baseline_objective": 1391.0, "gap_vs_baseline": 146.0},
    "violations": [],
}


@pytest.mark.parametrize(
    "prose",
    [
        "The tour covers 1245 in total.",
        "The tour covers 1245.0 in total.",
        "The tour covers 1,245 units, beating the baseline 1391 by 146.",
        "Average leg 311.25; improvement 0.105 (10.4567 percent, or 10.46%).",
        "Improvement of +0.1050 versus a gap of -146.",
        "It visits 4 stops; 10.5% is the rounded figure.",
        "Variables x_0_1 and x_12 are set; the fourth stop is Ipoh.",
        "No numbers at all here.",
    ],
)
def test_numeral_post_check_accepts_payload_numbers_at_0_to_4_decimals(prose):
    assert numeral_post_check(prose, PAYLOAD) == []


@pytest.mark.parametrize(
    "prose, offending",
    [
        ("The tour covers 1250 in total.", ["1250"]),
        ("Saving 12% versus the baseline.", ["12%"]),
        ("That is 1,300 km, roughly 5 hours.", ["1,300", "5"]),
        ("The 3rd stop is the longest.", ["3rd"]),
        ("Exactly 1245.00001 units.", ["1245.00001"]),
        ("Gap 146.5.", ["146.5"]),
    ],
)
def test_numeral_post_check_rejects_invented_numbers(prose, offending):
    assert numeral_post_check(prose, PAYLOAD) == offending


def test_numeral_post_check_allows_numbers_inside_payload_strings():
    payload = {"solution": {"domain": {"slots": [{"slot": 2, "tasks": ["Gate audit 7"]}]}}}
    assert numeral_post_check("Slot 2 holds Gate audit 7.", payload) == []
    assert numeral_post_check("Slot 3 holds it.", payload) == ["3"]


# --- audit finding H10-2: numbers glued to letters are still checked --------


@pytest.mark.parametrize(
    "prose, offending",
    [
        ("saves 999 units", ["999"]),
        ("costs RM999", ["999"]),
        ("weighs 5kg", ["5"]),
        ("the solve took 30s", ["30"]),
        ("about 1e6 units", ["1e6"]),
        ("a tolerance of 2.5e-3", ["2.5e-3"]),
        ("that is $1,300 saved", ["1,300"]),
        ("an invented RM4242 figure", ["4242"]),
        ("3x the throughput", ["3"]),
    ],
)
def test_letter_adjacent_invented_numbers_are_flagged(prose, offending):
    assert numeral_post_check(prose, PAYLOAD) == offending


@pytest.mark.parametrize(
    "prose",
    [
        "the tour costs RM1245",
        "the average leg is 311.25km",
        "utilisation reached 10.4567%",
        "$1,245 in total",
        "4 stops over 1245.0 units",
    ],
)
def test_letter_adjacent_payload_numbers_are_accepted(prose):
    assert numeral_post_check(prose, PAYLOAD) == []


@pytest.mark.parametrize(
    "prose",
    [
        "Variables x_0_1, x_12 and slot_3 are set.",
        "The slack variable __slack_capacity_2 absorbed the shortfall.",
        "Prompt FORMULATOR_V1 running on claude-opus-5 produced this.",
        "Formulated on 2026-09-03.",
        "Formulated at 2026-09-03T10:30:00 and audited since.",
    ],
)
def test_identifiers_and_iso_dates_are_never_reported_as_numbers(prose):
    assert numeral_post_check(prose, PAYLOAD) == []


# ---------------------------------------------------------------------------
# explain: caveat, notice, renderer fallback, never raises
# ---------------------------------------------------------------------------


def knapsack_case():
    template = REGISTRY["knapsack"]
    data = template.example_formulation["data"]
    assignments, _ = template.baseline(data, 0.5, 0)
    domain = template.decode(assignments, data)
    kpis = template.kpis(domain, data)
    quality = {
        "certificate": "heuristic",
        "baseline_method": "ratio_greedy",
        "baseline_objective": kpis["total_value"],
        "gap_vs_baseline": 0.0,
    }
    solution = {
        "domain": domain,
        "assignments": assignments,
        "source": "solver",
        "feasible": True,
        "violations": [],
    }
    return template, solution, kpis, quality


def test_offline_explanation_uses_template_renderer_and_ends_with_caveat():
    template, solution, kpis, quality = knapsack_case()
    outcome = explain(
        problem_text=template.example_text,
        solution=solution,
        objective_value=kpis["total_value"],
        kpis=kpis,
        quality=quality,
        violations=[],
        template=template,
        feasible=True,
        use_llm=False,
    )
    assert isinstance(outcome, ExplanationOutcome)
    assert outcome.generated_by == "template"
    check_outcome_caveat(outcome, solution=solution, quality=quality)
    # the renderer is handed the audit verdict and where the answer came from
    flagged = {**solution["domain"], AUDIT_FLAG: True, SOURCE_FLAG: "solver"}
    assert outcome.text.startswith(template.render_explanation(flagged, kpis, quality))
    # ... so it says who produced the answer (no solver block here: "the solver")
    assert "The answer shown was produced by the solver." in outcome.text
    assert "matches" not in outcome.text
    assert "Note: this answer violates" not in outcome.text
    assert outcome.usage == {"llm_input_tokens": 0, "llm_output_tokens": 0}
    assert outcome.warnings == []
    # the renderer's own numbers pass the same post-check (renderer honesty)
    body = body_of(outcome.text)
    assert numeral_post_check(body, {"solution": solution, "kpis": kpis, "quality": quality}) == []


def test_infeasible_result_gets_the_notice_prepended_and_caveat_appended():
    template, solution, kpis, quality = knapsack_case()
    violations = [{"label": "capacity", "type": "linear_le", "lhs": 120.0, "rhs": 100.0}]
    outcome = explain(
        problem_text=None,
        solution=solution,
        objective_value=1.0,
        kpis=kpis,
        quality=quality,
        violations=violations,
        template=template,
        feasible=False,
        use_llm=False,
    )
    assert outcome.text.startswith(infeasibility_notice(1))
    check_outcome_caveat(outcome, solution=solution, quality=quality)
    assert infeasibility_notice(1) == (
        "Note: this answer violates 1 constraint(s) — see `violations[]`. It is the "
        "least-violating candidate found, returned so you have a starting point, "
        "not a feasible solution."
    )
    # the caveat names what this call knew ran -- the classical baseline; no solver
    # block was handed in, so no solver is named -- and the producer, never a
    # method that did not run
    assert outcome.caveat == (
        "Computed on a classical computer, not on quantum hardware. In this job, the classical ratio "
        "greedy baseline ran on the original model. The answer shown was produced by the solver. "
        "Solutions are audited for feasibility; optimality is certified only where marked."
    )


# --- external audit finding H-15 round 2: render_generic is the SIXTH -------
# --- deterministic renderer and must be gated like the other five ----------

# The auditor's counter-example: a contradictory exactly_k(k=2) + one_hot
# generic model.  Nothing here is feasible, and the payload says so three
# separate ways.
H15_SOLUTION = {
    "assignments": {"a": 1, "b": 0},
    "source": "solver",
    "feasible": False,
    "violations": [{"label": "both"}],
    "repair_applied": False,
}
H15_QUALITY = {
    "certificate": "heuristic",
    "baseline_method": "generic_multistart",
    "baseline_objective": 1.0,
    "gap_vs_baseline": 0.0,
    "solver_feasible": False,
    "baseline_feasible": False,
}
H15_VIOLATIONS = [{"label": "both", "type": "one_hot"}]
FALSE_CLAIMS = (
    "passed the feasibility audit",
    "certified optimal",
    "is a feasible",
    "no better solution exists",
)


def _h15_payload():
    return {
        "solution": H15_SOLUTION,
        "objective_value": 1.0,
        "kpis": {"n_selected": 1},
        "quality": H15_QUALITY,
        "violations": H15_VIOLATIONS,
        "feasible": False,
    }


def test_render_generic_makes_no_audit_pass_claim_on_the_auditors_payload():
    prose = render_generic(
        H15_SOLUTION, 1.0, {"n_selected": 1}, H15_QUALITY, H15_VIOLATIONS, False
    )
    for claim in FALSE_CLAIMS:
        assert claim not in prose, claim
    # it states the failure and names the violated constraint
    assert "NOT feasible" in prose
    assert "did not pass the feasibility audit" in prose
    assert "optimality is not certified" in prose
    assert "Violated constraints: both." in prose
    # and it is the SAME sentence the five template renderers emit
    assert quality_sentences(H15_QUALITY, False)[0] in prose
    # prose still prints only payload numbers
    assert numeral_post_check(prose, _h15_payload()) == []


def test_explain_generic_infeasible_body_does_not_contradict_the_notice():
    outcome = explain(
        problem_text="a contradictory model",
        solution=H15_SOLUTION,
        objective_value=1.0,
        kpis={"n_selected": 1},
        quality=H15_QUALITY,
        violations=H15_VIOLATIONS,
        template=None,
        feasible=False,
        use_llm=False,
    )
    assert outcome.generated_by == "template"
    assert outcome.text.startswith(infeasibility_notice(1))
    check_outcome_caveat(outcome, solution=H15_SOLUTION, quality=H15_QUALITY)
    body = body_of(outcome.text)[len(infeasibility_notice(1)):]
    for claim in FALSE_CLAIMS:
        assert claim not in body, claim
    assert "NOT feasible" in body


def test_render_generic_still_reports_the_audit_pass_when_the_answer_is_feasible():
    """The mirror: the claim is gated, not deleted."""
    solution = {"assignments": {"a": 1, "b": 1}, "source": "solver", "feasible": True}
    quality = {
        "certificate": "heuristic",
        "baseline_objective": 1.0,
        "gap_vs_baseline": 0.0,
        "solver_feasible": True,
        "baseline_feasible": True,
    }
    prose = render_generic(solution, 2.0, {"n_selected": 2}, quality, [], True)
    assert "it passed the feasibility audit, but optimality is not certified" in prose
    assert "NOT feasible" not in prose
    assert quality_sentences(quality, True)[0] in prose
    optimal = {**quality, "certificate": "optimal", "optimal_objective": 2.0}
    prose_opt = render_generic(solution, 2.0, {}, optimal, [], True)
    assert "passed the feasibility audit and is certified optimal" in prose_opt


def test_render_generic_suppresses_optimality_on_an_infeasible_answer():
    optimal = {**H15_QUALITY, "certificate": "optimal", "optimal_objective": 1.0}
    prose = render_generic(H15_SOLUTION, 1.0, {}, optimal, H15_VIOLATIONS, False)
    assert "certified optimal" not in prose
    assert "NOT feasible" in prose


def test_render_generic_narrates_neutrally_when_the_payload_cannot_settle_it():
    prose = render_generic(
        {"assignments": {"a": 1}}, 1.0, {}, {"certificate": "heuristic"}, [], None
    )
    assert "passed the feasibility audit" not in prose
    assert "NOT feasible" not in prose
    assert "See the feasibility audit in the result payload" in prose


def test_render_generic_states_the_failure_even_without_a_quality_block():
    prose = render_generic(H15_SOLUTION, 1.0, {}, {}, H15_VIOLATIONS, False)
    assert "passed the feasibility audit" not in prose
    assert "does not satisfy every constraint of the stated model" in prose
    assert "both" in prose


@pytest.mark.parametrize(
    "solution, quality, violations, feasible, expected",
    [
        (H15_SOLUTION, H15_QUALITY, H15_VIOLATIONS, False, False),
        ({"assignments": {}}, {"solver_feasible": False, "baseline_feasible": False}, [], True, False),
        ({"feasible": False}, {}, [], True, False),
        ({"assignments": {}}, {}, [{"label": "cap"}], True, False),
        ({"domain": {"within_capacity": False}}, {}, [], True, False),
        ({"domain": {"within_capacity": True}}, {}, [], None, True),
        ({"assignments": {}}, {}, [], True, True),
        ({"assignments": {}}, {}, [], None, None),
    ],
)
def test_audited_verdict_lets_any_infeasibility_evidence_win(
    solution, quality, violations, feasible, expected
):
    assert audited_verdict(solution, quality, violations, feasible) is expected


def test_generic_renderer_when_no_template():
    solution = {"assignments": {"a": 1, "b": 0}, "source": "classical_baseline"}
    quality = {"certificate": "optimal", "baseline_objective": 3.0, "gap_vs_baseline": 0.0, "optimal_objective": 3.0}
    outcome = explain(
        problem_text="pick projects",
        solution=solution,
        objective_value=3.0,
        kpis={"selected": 1},
        quality=quality,
        violations=[],
        template=None,
        feasible=True,
        use_llm=False,
    )
    assert outcome.generated_by == "template"
    assert "objective value of 3" in outcome.text
    assert "certified optimal" in outcome.text
    assert "baseline" in outcome.text
    assert "The answer shown, scoring 3, was produced by the classical baseline, not by the solver." in outcome.text
    check_outcome_caveat(outcome, solution=solution, quality=quality)


class _TextClient:
    """Fake exposing ``messages.create`` that returns a text block."""

    def __init__(self, text=None, exc=None):
        self.calls = []
        self._text = text
        self._exc = exc
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(
            stop_reason="end_turn",
            stop_details=None,
            content=[SimpleNamespace(type="text", text=self._text)],
            usage=SimpleNamespace(
                input_tokens=800, output_tokens=120,
                cache_creation_input_tokens=0, cache_read_input_tokens=0,
            ),
        )


class _RefusingClient(_TextClient):
    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason="refusal",
            stop_details=None,
            content=[],
            usage=SimpleNamespace(input_tokens=1, output_tokens=0),
        )


def _settings():
    # the key field has a validation alias, so the init kwarg is ANTHROPIC_API_KEY
    return Settings(_env_file=None, ANTHROPIC_API_KEY="sk-ant-test-not-a-real-key", llm_fallbacks=False)


def test_llm_explanation_with_only_payload_numbers_is_kept():
    template, solution, kpis, quality = knapsack_case()
    prose = (
        f"The solver's plan: load the selected shipments for a total value of {kpis['total_value']:.0f} "
        f"within the {kpis['capacity']:.0f} capacity."
    )
    fake = _TextClient(text=prose)
    outcome = explain(
        problem_text="load the van",
        solution=solution,
        objective_value=kpis["total_value"],
        kpis=kpis,
        quality=quality,
        violations=[],
        template=template,
        feasible=True,
        use_llm=True,
        settings=_settings(),
        client=fake,
    )
    assert outcome.generated_by == "claude"
    assert outcome.text == prose + "\n\n" + check_outcome_caveat(outcome, solution=solution, quality=quality)
    assert outcome.usage == {"llm_input_tokens": 800, "llm_output_tokens": 120}
    (call,) = fake.calls
    assert set(call) == {"model", "max_tokens", "system", "messages"}
    assert call["model"] == "claude-opus-5" and call["max_tokens"] == 1500
    assert call["system"] == build_explainer_system_blocks()
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "tools" not in call and "temperature" not in call and "thinking" not in call
    assert call["messages"][0]["role"] == "user"
    assert "load the van" in call["messages"][0]["content"]


def test_llm_explanation_with_an_invented_number_is_discarded():
    template, solution, kpis, quality = knapsack_case()
    fake = _TextClient(text="This saves about 37% compared with last week.")
    outcome = explain(
        problem_text="load the van",
        solution=solution,
        objective_value=kpis["total_value"],
        kpis=kpis,
        quality=quality,
        violations=[],
        template=template,
        feasible=True,
        use_llm=True,
        settings=_settings(),
        client=fake,
    )
    assert outcome.generated_by == "template"
    assert "37%" not in outcome.text
    assert any("37%" in w for w in outcome.warnings)
    check_outcome_caveat(outcome, solution=solution, quality=quality)
    assert outcome.usage == {"llm_input_tokens": 800, "llm_output_tokens": 120}  # still metered


def test_llm_explanation_with_a_currency_glued_invented_number_is_discarded():
    """Audit finding H10-2 end to end: an invented figure written against
    letters ("RM4242") must not survive the post-check."""
    template, solution, kpis, quality = knapsack_case()
    fake = _TextClient(text="Load the shipments; the selection is worth RM4242 in total.")
    outcome = explain(
        problem_text="load the van",
        solution=solution,
        objective_value=kpis["total_value"],
        kpis=kpis,
        quality=quality,
        violations=[],
        template=template,
        feasible=True,
        use_llm=True,
        settings=_settings(),
        client=fake,
    )
    assert outcome.generated_by == "template"
    assert "4242" not in outcome.text
    assert any("4242" in w for w in outcome.warnings)
    check_outcome_caveat(outcome, solution=solution, quality=quality)


def test_llm_exception_falls_back_to_renderer_and_never_raises():
    template, solution, kpis, quality = knapsack_case()
    fake = _TextClient(exc=RuntimeError("socket exploded"))
    outcome = explain(
        problem_text="load the van",
        solution=solution,
        objective_value=kpis["total_value"],
        kpis=kpis,
        quality=quality,
        violations=[{"label": "capacity"}],
        template=template,
        feasible=False,
        use_llm=True,
        settings=_settings(),
        client=fake,
    )
    assert outcome.generated_by == "template"
    assert any("RuntimeError" in w for w in outcome.warnings)
    assert outcome.text.startswith(infeasibility_notice(1))
    check_outcome_caveat(outcome, solution=solution, quality=quality)


def test_llm_refusal_falls_back_to_renderer():
    template, solution, kpis, quality = knapsack_case()
    outcome = explain(
        problem_text="x",
        solution=solution,
        objective_value=1.0,
        kpis=kpis,
        quality=quality,
        violations=[],
        template=template,
        feasible=True,
        use_llm=True,
        settings=_settings(),
        client=_RefusingClient(),
    )
    assert outcome.generated_by == "template"
    assert any("FormulationLlmError" in w for w in outcome.warnings)


def test_use_llm_without_a_key_silently_uses_the_renderer():
    template, solution, kpis, quality = knapsack_case()
    outcome = explain(
        problem_text="x",
        solution=solution,
        objective_value=1.0,
        kpis=kpis,
        quality=quality,
        violations=[],
        template=template,
        feasible=True,
        use_llm=True,
        settings=Settings(_env_file=None, anthropic_api_key=None),
    )
    assert outcome.generated_by == "template"
    check_outcome_caveat(outcome, solution=solution, quality=quality)


def test_broken_template_renderer_falls_back_to_generic_renderer():
    class _Broken:
        def render_explanation(self, *args):
            raise ValueError("renderer bug")

    outcome = explain(
        problem_text=None,
        solution={"assignments": {"a": 1}},
        objective_value=2.0,
        kpis={},
        quality={},
        violations=[],
        template=_Broken(),
        feasible=True,
        use_llm=False,
    )
    assert "objective value of 2" in outcome.text
    assert any("renderer failed" in w for w in outcome.warnings)
    check_outcome_caveat(outcome, solution={"assignments": {"a": 1}}, quality={})
