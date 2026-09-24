"""The console's language-model switch, run as the page runs it (its own JS,
under node): off is exactly the old console, on asks for the model and for
the assisted check, a run solves only a check of exactly this problem and
asks before solving a mismatch, and the check survives the tunnel."""

from __future__ import annotations

import copy
import json
import re

import pytest

from app.dashboard import INDEX_HTML
from tests.assist_fakes import EXAMPLE_TEXT, template_data
from tests.test_assist_api import assisted, body, formulate  # noqa: F401  (fixture)
from tests.test_dashboard import NODE, _extract_js, _run_js

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")

HTML = INDEX_HTML.read_text(encoding="utf-8")

#: the request builders as they were before the switch, verbatim: with the
#: switch off the page must build exactly these requests
OLD_CLEAN_OPTIONS = """function cleanOptions() {
  const o = S.options; const out = {solver: o.solver || 'auto', llm: 'offline'};   // LLM is never triggered
  if (isFiniteNum(o.seed)) out.seed = o.seed;
  if (isFiniteNum(o.time_limit_s) && o.time_limit_s > 0) out.time_limit_s = o.time_limit_s;
  if (isFiniteNum(o.num_reads) && o.num_reads >= 1) out.num_reads = o.num_reads;
  if (isFiniteNum(o.shots) && o.shots >= 1) out.shots = o.shots;
  if (isFiniteNum(o.qaoa_reps)) out.qaoa_reps = o.qaoa_reps;
  for (const k of (SOLVER_KNOBS[out.solver] || [])) if (isFiniteNum(o[k])) out[k] = o[k];
  out.explain = !!o.explain;
  return out;
}"""
OLD_DRY_RUN = "function dryRunRequest() { return withProblem(currentProblem(), {llm: 'offline'}); }"


def _consts() -> str:
    lines = [line for line in HTML.splitlines()
             if line.startswith("const DEFAULT_OPTIONS") or line.startswith("  sqa_trotter: null")
             or line.startswith("const SOLVER_KNOBS") or line.startswith("const RULE_WORDS")
             or line.startswith("const MISMATCH_WORDS")]
    return "\n".join(lines)


PRELUDE = "const isFiniteNum = v => typeof v === 'number' && Number.isFinite(v);\n"


def _builders(extra: str = "") -> str:
    return (PRELUDE + _consts() + "\n"
            + _extract_js(["cleanOptions", "currentProblem", "usingDataRef", "withProblem", "currentRequest",
                           "dryRunRequest"]) + "\n" + extra)


def _state(llm_on) -> str:
    data = json.dumps(template_data("knapsack"))
    on = "undefined" if llm_on is None else json.dumps(llm_on)
    return (f"const S = {{options: Object.assign({{}}, DEFAULT_OPTIONS, {{seed: 3}}), source: 'template', tplId: 'knapsack', "
            f"tplData: {data}, dataRef: null, objective: 'Maximise value.', llmOn: {on}}};\n")


def test_off_builds_exactly_the_old_consoles_requests():
    old = OLD_CLEAN_OPTIONS.replace("function cleanOptions", "function oldCleanOptions") + "\n" + \
        OLD_DRY_RUN.replace("function dryRunRequest", "function oldDryRun").replace("withProblem(", "withProblem(")
    out = {}
    for label, on in (("off", False), ("unset", None)):
        script = _builders(old) + _state(on) + (
            "const nowJob = currentRequest(); const oldJob = withProblem(currentProblem(), oldCleanOptions());"
            f"\nconsole.log(JSON.stringify({{job: [nowJob, oldJob], dry: [dryRunRequest(), oldDryRun()]}}));")
        out[label] = _run_js(script)
    for label, got in out.items():
        assert got["job"][0] == got["job"][1], label
        assert got["dry"][0] == got["dry"][1], label
        assert got["job"][0]["options"]["llm"] == "offline" and "confirmed_assist" not in got["job"][0]


def test_on_asks_for_the_model_and_previews_through_the_check():
    got = _run_js(_builders() + _state(True) + "console.log(JSON.stringify({job: currentRequest(), dry: dryRunRequest()}));")
    assert got["job"]["options"]["llm"] == "auto"
    assert got["dry"]["options"] == {"llm": "auto", "assist": True}
    assert got["dry"]["problem_text"] == got["job"]["problem_text"] and got["dry"]["data"] == got["job"]["data"]


def test_the_switch_follows_the_preference_and_the_server():
    script = _extract_js(["llmState"]) + """
const out = {
  loading: llmState('on', null), none: llmState('on', {mode: 'offline'}),
  on: llmState('on', {mode: 'llm'}), off: llmState('off', {mode: 'llm'}), dflt: llmState(undefined, {mode: 'llm'}),
};
console.log(JSON.stringify(out));"""
    got = _run_js(script)
    assert got["loading"]["on"] is False and got["loading"]["disabled"] is True
    assert got["none"]["on"] is False and got["none"]["disabled"] is True and "unavailable" in got["none"]["label"]
    assert got["on"] == {**got["on"], "on": True, "pressed": True, "disabled": False, "label": "Language model: On"}
    assert got["off"]["on"] is False and got["off"]["label"] == "Language model: Off" and got["off"]["disabled"] is False
    assert got["dflt"]["on"] is True  # the switch starts on
    for st in got.values():
        assert not re.search(r"\b(token|plan|tier|quota)s?\b", st["title"], re.I), st["title"]


def test_a_run_needs_a_check_of_exactly_this_problem_and_asks_before_a_mismatch():
    script = _extract_js(["solveDecision"]) + """
const ready = {fp: 'a', res: {status: 'ready', assist: {kind: 'knapsack'}}};
const mismatch = {fp: 'a', res: {status: 'mismatch', assist: {kind: 'knapsack'}}};
console.log(JSON.stringify({
  none: solveDecision(null, 'a', false), other: solveDecision(ready, 'b', false),
  ready: solveDecision(ready, 'a', false), gate: solveDecision(mismatch, 'a', false),
  anyway: solveDecision(mismatch, 'a', true), nofp: solveDecision(ready, null, false),
}));"""
    got = _run_js(script)
    assert got["none"] == got["other"] == got["nofp"] == {"action": "check"}
    assert got["ready"] == {"action": "submit", "check": {"kind": "knapsack"}, "acknowledge": False}
    assert got["gate"] == {"action": "gate"}
    assert got["anyway"] == {"action": "submit", "check": {"kind": "knapsack"}, "acknowledge": True}


def _page_helpers() -> str:
    fmt_num = _extract_js(["fmtNum"]) if "function fmtNum(" in HTML else "function fmtNum(v) { return String(v); }"
    nice = "function nice(k) { return String(k).replace(/_/g, ' '); }\n"
    return PRELUDE + _consts() + "\n" + fmt_num + "\n" + nice + _extract_js(
        ["checkVerdict", "valueText", "dataLabel", "ruleText", "assistResultLine", "explanationByline",
         "optimisesText", "findingValue", "carriedText"])


def test_the_check_card_reads_a_real_check(assisted):
    res = formulate(assisted, body()).json()
    script = _page_helpers() + f"""
const res = {json.dumps(res)};
const v = checkVerdict(res);
const total = res.ir.variables.length;
console.log(JSON.stringify({{v, rules: v.added.map(a => ruleText(a, 'knapsack', total)),
  values: v.textVsData.map(t => t.data.map(d => dataLabel(d) + ' = ' + valueText(d.value)))}}));"""
    got = _run_js(script)
    v = got["v"]
    assert v["status"] == "mismatch" and v["count"] == 1
    assert v["textVsData"][0]["quote"] == "The truck can carry 120 kg"
    assert got["values"] == [["capacity = 100"]]  # the data's value, as the server resolved it
    assert got["rules"] == ["Never taken: Frozen durian", "At most 3 items are taken"]
    assert v["restatement"] and v["background"][0]["quote"] == "Delivery is on Monday."


def test_the_card_says_what_is_optimised_and_what_carries_each_rule(assisted):
    """The server's own words beside the customer's (audit AF-7 and AF-1):
    what the model optimises, and what already enforces each sentence."""
    from tests.assist_fakes import READY_TEXT, ready_answer

    assisted.answers = [ready_answer()]
    res = formulate(assisted, body(READY_TEXT)).json()
    assert res["status"] == "ready", res
    script = _page_helpers() + f"""
const res = {json.dumps(res)};
const v = checkVerdict(res);
console.log(JSON.stringify({{goal: optimisesText(v.optimises), inModel: v.inModel.map(r => r.quote + ': ' + r.carried_by.map(carriedText).join('; ')),
  count: findingValue({{field: 'cities', value: {{cities: 5}}}}), row: findingValue({{field: 'weight', value: 40}}),
  column: findingValue({{field: 'weight', value: {{rows: 6, min: 15, max: 40}}}})}}));"""
    got = _run_js(script)
    assert got["column"] == " = 15 to 40 (6 rows)"  # a whole column: its range
    assert got["goal"] == "Maximise the total value of the items taken."
    assert got["inModel"] == ["The truck can carry 100 kg: the limit the total weight of the chosen items must stay "
                              "within (100)"]  # the objective sentence is the line above, not repeated here
    assert got["count"] == "" and got["row"] == " = 40"


def test_notes_are_on_the_card_and_never_in_the_solve_gate(assisted):
    """A check that is ready apart from notes: the card lists the notes apart
    (nothing to decide); the lists the gate shows hold only mismatches."""
    from tests.assist_fakes import READY_TEXT, ready_answer

    answer = ready_answer()
    answer["data_findings"] = [{"id": "D1", "issue": "not_in_text", "data": {"field": "weight", "entity": "Textiles"},
                                "requirement_id": None, "note": "The Textiles' weight comes from the data."}]
    answer["questions"] = [{"id": "Q1", "requirement_id": "R3", "question": "Is leaving it out intended?"}]
    assisted.answers = [answer]
    res = formulate(assisted, body(READY_TEXT)).json()
    assert res["status"] == "ready", res
    script = _page_helpers() + f"""
const v = checkVerdict({json.dumps(res)});
console.log(JSON.stringify({{status: v.status, count: v.count, dataOnly: v.dataOnly.length, questions: v.questions.length,
  notes: v.dataNotes.map(f => dataLabel(f) + findingValue(f)), asked: v.questionNotes.map(x => x.question)}}));"""
    got = _run_js(script)
    assert got == {"status": "ready", "count": 0, "dataOnly": 0, "questions": 0,
                   "notes": ["weight of Textiles = 40"], "asked": ["Is leaving it out intended?"]}
    # a review without the flag (none is issued now) keeps everything in the gate's lists
    script = _page_helpers() + """
const v = checkVerdict({status: 'mismatch', review: {data_vs_text: [{issue: 'not_in_text', field: 'capacity'}], questions: [{question: 'q'}]}});
console.log(JSON.stringify([v.dataOnly.length, v.questions.length, v.dataNotes.length, v.questionNotes.length]));"""
    assert _run_js(script) == [1, 1, 0, 0]


def test_a_sentence_that_sets_a_figure_of_the_objective_is_listed_with_it():
    script = _page_helpers() + """
const v = checkVerdict({status: 'ready', review: {in_model: [
  {kind: 'objective', quote: 'Maximise the return', carried_by: [{ref: 'objective', what: 'the objective: x'}]},
  {kind: 'objective', quote: 'Risk aversion is 0.5', carried_by: [{ref: 'base.risk_aversion', what: 'how much risk counts', value: 0.5}]},
  {kind: 'hard', quote: 'Hold exactly 2 assets', carried_by: [{ref: 'base.budget_k', what: 'how many', value: 2}]}]}});
console.log(JSON.stringify(v.inModel.map(r => r.quote + ': ' + r.carried_by.map(carriedText).join('; '))));"""
    assert _run_js(script) == ["Risk aversion is 0.5: how much risk counts (0.5)", "Hold exactly 2 assets: how many (2)"]


def test_rule_wording_for_every_pattern():
    script = _page_helpers() + """
const rows = ['A', 'B', 'C', 'D'];
const r = (pattern, extra) => ruleText(Object.assign({pattern, rows: rows.slice(0, 2), n_rows: 2}, extra || {}), 'portfolio', 4);
console.log(JSON.stringify([
  r('include'), r('exclude'), r('not_together'), r('requires'),
  r('at_least_k', {k: 1}), r('at_most_k', {k: 2, rows, n_rows: 4}), r('exactly_k', {k: 2}), r('at_least_one'),
  r('linear_le', {coef_column: 'expected_return', rhs: 0.2, rows, n_rows: 4}), r('linear_ge', {coef_column: 'expected_return', rhs: 0.1}),
]));"""
    got = _run_js(script)
    assert got == [
        "Always held: A, B", "Never held: A, B", "At most one is held of A, B", "If A is held, B is held too",
        "At least 1 of A, B is held", "At most 2 assets are held", "Exactly 2 of A, B are held",
        "At least one of A, B is held",
        "The total expected_return of the assets held is at most 0.2",
        "The total expected_return of the assets held among A, B is at least 0.1",
    ]


def test_the_result_says_what_the_check_did_and_who_wrote_the_explanation():
    script = _page_helpers() + """
const base = {formulation: {assist: {kind: 'knapsack'}, review: {added: [{}, {}], mismatch_count: 1, acknowledged: true}}};
console.log(JSON.stringify({
  ack: assistResultLine(base),
  none: assistResultLine({formulation: {assist: {}, review: {added: [], mismatch_count: 0}}}),
  plain: assistResultLine({formulation: {}}),
  claude: explanationByline({explanation: {generated_by: 'claude'}}),
  fell: explanationByline({explanation: {generated_by: 'template'}, warnings: ['LLM explanation failed (X); deterministic renderer used']}),
  tmpl: explanationByline({explanation: {generated_by: 'template'}, warnings: []}),
  old: explanationByline({explanation: {text: 'x'}}),
}));"""
    got = _run_js(script)
    assert got["ack"].startswith("2 rules from your text were added to the model before solving.")
    assert "Solved anyway, with 1 thing where your text and your data did not match; the model used your data." in got["ack"]
    assert got["none"].startswith("The language model checked your text against your data before solving")
    assert got["plain"] is None and got["old"] is None
    assert got["claude"]["cls"] == "ok" and "Claude (Anthropic)" in got["claude"]["text"]
    assert got["fell"]["cls"] == "warn" and got["tmpl"]["cls"] == "muted"


def test_the_markup_and_the_privacy_line():
    header = HTML.split('<header class="topbar">', 1)[1].split("</header>", 1)[0]
    assert 'id="btn-llm"' in header and 'aria-pressed="false"' in header
    privacy = re.search(r"^const LLM_PRIVACY = '(.*)';$", HTML, re.M).group(1)
    for word in ("Anthropic", "Claude", "objective sentence", "problem data", "results", "Switch it off"):
        assert word in privacy, word
    assert HTML.index('id="pv-check-card"') < HTML.index('id="pv-stats"')
    assert HTML.index('id="solve-gate"') < HTML.index('id="job-card"')
    assert ">Solve anyway<" in HTML or "'Solve anyway'" in HTML
    for banned in ("token", "your plan", "quota"):
        assert banned not in privacy.lower()


def test_off_never_touches_the_background_route():
    run = _extract_js(["runDryRun"])
    assert run.index("if (S.llmOn) { startCheck(false); return; }") < run.index("api('POST', '/v1/formulate'")
    submit = _extract_js(["submitJob"])
    assert "if (S.llmOn) {" in submit and submit.index("if (S.llmOn) {") < submit.index("req.confirmed_assist = d.check;")
    assert "S.pendingRun = {jobId: sub.job_id" in submit
    for fn in ("startCheck", "postCheck", "pollCheck", "resumeCheck"):
        assert "function " + fn + "(" in HTML
    # only these reach /v1/formulations, and every entry point is behind the switch
    callers = [m.start() for m in re.finditer(r"/v1/formulations", HTML)]
    assert callers
    resume = _extract_js(["resumeCheck"])
    assert "if (!S.llmOn" in resume


def _poll_harness(responses: list) -> dict:
    api_error = re.search(r"^class ApiError extends Error \{.*?^\}", HTML, re.M | re.S).group(0)
    gateway = re.search(r"^const GATEWAY_STATUSES = [^\n]*$", HTML, re.M).group(0)
    script = f"""
{api_error}
{gateway}
const CHECK_POLL_MS = 1, CHECK_MAX_MS = 60000, POLL_GATEWAY_MAX_FAILURES = 20;
{_extract_js(["isGatewayError"])}
const S = {{checkGen: 1, checkTimer: null, checkStarted: Date.now(), checkRef: null}};
const events = [];
function renderCheckStatus() {{}} function renderSolveGate() {{}} function saveSession() {{}} function busy() {{}}
function $() {{ return null; }}
function onCheckDone(res, fp) {{ events.push(['done', res, fp]); }}
function onCheckFailed(err) {{ events.push(['failed', err.error_code || err.detail]); }}
let posts = 0;
async function postCheck(req) {{ posts++; return {{formulation_id: 'second'}}; }}
const queue = {json.dumps(responses)};
const seen = [];
async function api(method, path) {{
  seen.push(path);
  const r = queue.shift();
  if ('status' in r && r.status !== 200) throw new ApiError(r.status, r.body || {{}}, null);
  return r.body;
}}
{_extract_js(["pollCheck"])}
pollCheck('first', 'fp1', 1, {{problem_text: 'x'}}, false);
setTimeout(() => console.log(JSON.stringify({{events, posts, seen}})), 1500);
"""
    return _run_js(script)


def test_the_check_survives_the_tunnel_and_a_server_restart():
    running = {"body": {"status": "running"}}
    got = _poll_harness([{"status": 504}, running, {"status": 502}, {"status": 0},
                         {"body": {"status": "done", "result": {"ok": 1}}}])
    assert got["events"] == [["done", {"ok": 1}, "fp1"]] and got["posts"] == 0
    got = _poll_harness([{"status": 404, "body": {"error_code": "FORMULATION_NOT_FOUND"}},
                         {"body": {"status": "done", "result": {"ok": 2}}}])
    assert got["posts"] == 1 and got["seen"] == ["/v1/formulations/first", "/v1/formulations/second"]
    assert got["events"] == [["done", {"ok": 2}, "fp1"]]
    got = _poll_harness([{"body": {"status": "failed", "error": {"error_code": "FORMULATION_INVALID"}}}])
    assert got["events"] == [["failed", "FORMULATION_INVALID"]]
    got = _poll_harness([{"status": 422, "body": {"error_code": "VALIDATION_ERROR"}}])
    assert got["events"] == [["failed", "VALIDATION_ERROR"]]
