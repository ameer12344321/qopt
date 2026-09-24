"""The bundled testing dashboard (``GET /dashboard``, ``GET /``).

* the page is served as HTML, unauthenticated, with its title;
* ``/`` redirects to ``/dashboard``;
* the lint rules the page embeds (``<script id="qopt-lint-rules">``) are pinned
  to the server's constants in ``app/ir/validate.py`` / ``app/ir/model.py``,
  and the per-type constraint field rules are proven equivalent to the server
  lint by round-tripping payloads through ``POST /v1/formulate``.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
import subprocess
from typing import Any

import pytest

from app.api.schemas import MAX_DATA_BYTES
from app.dashboard import INDEX_HTML, PAGE_TITLE
from app.ir.model import (
    CONSTRAINT_TYPES,
    MAX_INTEGER_BITS,
    NAME_PATTERN,
    GenericDecodeSpec,
)
from app.ir.validate import MAX_CONSTRAINTS, MAX_QUADRATIC_TERMS, MAX_VARIABLES
from app.solvers.select import SOLVER_CHOICES
from app.templates.registry import REGISTRY
from tests.conftest import OBJECTIVE_TEXT, auth

RULES_RE = re.compile(
    r'<script id="qopt-lint-rules" type="application/json">(.*?)</script>', re.S
)


def _rules_from_page(html: str) -> dict[str, Any]:
    m = RULES_RE.search(html)
    assert m, "the page must embed its lint rules in <script id='qopt-lint-rules'>"
    return json.loads(m.group(1))


# ---------------------------------------------------------------------------
# serving
# ---------------------------------------------------------------------------


def test_dashboard_serves_html_without_auth(client):
    r = client.get("/dashboard")  # no X-API-Key on purpose
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert f"<title>{PAGE_TITLE}</title>" in r.text
    assert r.text.lstrip().lower().startswith("<!doctype html>")
    assert r.text == INDEX_HTML.read_text(encoding="utf-8")


def test_root_redirects_to_dashboard(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (301, 302, 307, 308)
    assert r.headers["location"] == "/dashboard"
    followed = client.get("/", follow_redirects=True)
    assert followed.status_code == 200 and PAGE_TITLE in followed.text


def test_dashboard_is_self_contained_and_the_language_model_is_a_switch(client):
    html = client.get("/dashboard").text
    # one static file: no external scripts, stylesheets or fonts
    assert not re.search(r'<script[^>]+src=', html)
    assert not re.search(r'<link[^>]+rel="?stylesheet', html)
    assert "https://" not in re.sub(r"https://qopt\.dev/\S*", "", html).replace("https://localhost", "")
    # options.llm follows the header switch on every request the page builds:
    # "offline" whenever it is off (or the server has no model), never pinned on
    assert "llm: S.llmOn ? 'auto' : 'offline'" in html
    assert "S.llmOn ? {llm: 'auto', assist: true} : {llm: 'offline'}" in html
    assert "req.options.llm = S.llmOn ? 'auto' : 'offline';" in html
    assert 'id="btn-llm"' in html and 'id="llm-privacy"' in html
    # both routes are outside the /v1 contract and the OpenAPI document
    paths = client.get("/openapi.json").json()["paths"]
    assert "/dashboard" not in paths and "/" not in paths


# ---------------------------------------------------------------------------
# the embedded lint rules cannot drift from the server
# ---------------------------------------------------------------------------


def test_embedded_lint_rules_match_server_constants(client):
    rules = _rules_from_page(client.get("/dashboard").text)
    assert rules["name_pattern"] == NAME_PATTERN
    assert rules["max_variables"] == MAX_VARIABLES
    assert rules["max_constraints"] == MAX_CONSTRAINTS
    assert rules["max_quadratic_terms"] == MAX_QUADRATIC_TERMS
    assert rules["max_data_bytes"] == MAX_DATA_BYTES
    assert rules["max_integer_bits"] == MAX_INTEGER_BITS
    assert tuple(rules["constraint_types"]) == CONSTRAINT_TYPES
    assert set(rules["constraint_fields"]) == set(CONSTRAINT_TYPES)
    shapes = GenericDecodeSpec.model_fields["shape"].annotation.__args__
    assert set(rules["decode_shapes"]) == set(shapes)
    # template limits shown in the UI are the registry's own
    for tid, lim in rules["template_limits"].items():
        server = REGISTRY[tid].limits
        for k, v in lim.items():
            assert server[k] == v, (tid, k)


def _generic_model(constraint: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": "generic",
        "sense": "minimize",
        "variables": [{"name": "a", "meaning": "a"}, {"name": "b", "meaning": "b"}, {"name": "c", "meaning": "c"}],
        "objective": {"linear": [{"var": "a", "coef": 1.0}, {"var": "b", "coef": 2.0}], "quadratic": [], "constant": 0.0},
        "constraints": [constraint],
        "decode_spec": {"shape": "selection"},
        "assumptions": [],
    }


# what the dashboard would emit for each family (only the type's own fields set)
_VALID_VALUES = {
    "terms": [{"var": "a", "coef": 1.0}, {"var": "b", "coef": 1.0}],
    "group": ["a", "b", "c"],
    "rhs": 1.0,
    "k": 2,
}


def _formulate(client, key, model):
    # every model built here declares sense "minimize", so the objective
    # sentence the request now has to carry is the generic minimize default
    return client.post(
        "/v1/formulate",
        json={
            "problem_type": "generic",
            "problem_text": OBJECTIVE_TEXT["generic"],
            "data": model,
            "options": {"llm": "offline"},
        },
        headers=auth(key),
    )


@pytest.mark.parametrize("ctype", CONSTRAINT_TYPES)
def test_constraint_field_rules_round_trip_through_formulate(client, tenants, ctype):
    """For every family: the page's 'required' fields alone are accepted (200),
    dropping any required field is a 422 FORMULATION_INVALID, and setting any
    'forbidden' field is a 422 FORMULATION_INVALID - exactly what
    app/ir/validate.py enforces."""
    key = tenants["a"]["api_key"]
    rules = _rules_from_page(client.get("/dashboard").text)["constraint_fields"][ctype]
    all_fields = ("terms", "group", "rhs", "k")
    assert set(rules["required"]) | set(rules["forbidden"]) == set(all_fields)
    assert not set(rules["required"]) & set(rules["forbidden"])

    base = {"label": "c1", "type": ctype, "terms": None, "group": None, "rhs": None, "k": None, "penalty_hint": None}
    valid = dict(base, **{f: _VALID_VALUES[f] for f in rules["required"]})
    r = _formulate(client, key, _generic_model(valid))
    assert r.status_code == 200, r.text
    assert r.json()["ir"]["constraints"][0]["type"] == ctype

    for f in rules["required"]:
        broken = dict(valid); broken[f] = None
        r = _formulate(client, key, _generic_model(broken))
        assert r.status_code == 422, (ctype, f, r.text)
        body = r.json()
        assert body["error_code"] == "FORMULATION_INVALID"
        assert any(e["code"] == "CONSTRAINT_FIELDS_INVALID" for e in body["errors"]), body["errors"]

    for f in rules["forbidden"]:
        broken = dict(valid); broken[f] = _VALID_VALUES[f]
        r = _formulate(client, key, _generic_model(broken))
        assert r.status_code == 422, (ctype, f, r.text)
        body = r.json()
        assert body["error_code"] == "FORMULATION_INVALID"
        assert any(e["code"] == "CONSTRAINT_FIELDS_INVALID" for e in body["errors"]), body["errors"]


def test_lint_rule_payloads_round_trip_through_formulate(client, tenants):
    """The remaining client-side lint rules (dangling refs, duplicate labels,
    duplicate group members, k <= |group|, non-finite numbers, empty model,
    the caps) each produce the same server code the page displays."""
    key = tenants["a"]["api_key"]
    good = _generic_model({"label": "pick", "type": "exactly_k", "terms": None, "group": ["a", "b"], "rhs": None, "k": 1, "penalty_hint": None})
    assert _formulate(client, key, good).status_code == 200

    def expect(model, code):
        r = _formulate(client, key, model)
        assert r.status_code == 422, (code, r.text)
        body = r.json()
        assert body["error_code"] == "FORMULATION_INVALID"
        assert code in {e["code"] for e in body["errors"]}, (code, body["errors"])

    m = copy.deepcopy(good); m["constraints"][0]["group"] = ["a", "ghost"]
    expect(m, "DANGLING_VAR_REF")
    m = copy.deepcopy(good); m["constraints"].append(dict(good["constraints"][0]))
    expect(m, "DUPLICATE_LABEL")
    m = copy.deepcopy(good); m["constraints"][0]["group"] = ["a", "a"]
    expect(m, "DUPLICATE_GROUP_MEMBER")
    m = copy.deepcopy(good); m["constraints"][0]["k"] = 3
    expect(m, "CONSTRAINT_FIELDS_INVALID")
    m = copy.deepcopy(good); m["variables"].append({"name": "a", "meaning": "dup"})
    expect(m, "DUPLICATE_VARIABLE")
    m = copy.deepcopy(good); m["objective"] = {"linear": [], "quadratic": [], "constant": 0.0}; m["constraints"] = []
    expect(m, "EMPTY_MODEL")
    m = copy.deepcopy(good); m["objective"]["linear"][0]["var"] = "nope"
    expect(m, "DANGLING_VAR_REF")
    m = copy.deepcopy(good)
    m["variables"] = [{"name": f"v{i}", "meaning": ""} for i in range(MAX_VARIABLES + 1)]
    m["objective"] = {"linear": [{"var": "v0", "coef": 1.0}], "quadratic": [], "constant": 0.0}
    m["constraints"] = []
    # the 256 cap is enforced by the schema (max_length) before the lint's
    # TOO_MANY_VARIABLES would fire; either way it is a 422 on `variables`
    r = _formulate(client, key, m)
    assert r.status_code == 422 and r.json()["error_code"] == "FORMULATION_INVALID"
    caps = [e for e in r.json()["errors"] if e["path"] == "variables"]
    assert caps and str(MAX_VARIABLES) in caps[0]["message"], r.json()["errors"]
    # non-finite numbers cannot travel as JSON; the page rejects them client-side
    # and the server rejects the JSON body itself
    r = client.post(
        "/v1/formulate",
        content=json.dumps({"problem_type": "generic", "problem_text": OBJECTIVE_TEXT["generic"], "data": good, "options": {"llm": "offline"}}).replace('"coef": 1.0', '"coef": NaN', 1),
        headers={**auth(key), "Content-Type": "application/json"},
    )
    assert r.status_code == 422
    # a bad variable name is caught by the same pattern the page embeds
    m = copy.deepcopy(good); m["variables"][0]["name"] = "1bad"
    r = _formulate(client, key, m)
    assert r.status_code == 422 and r.json()["error_code"] == "FORMULATION_INVALID"
    assert not re.match(NAME_PATTERN, "1bad")


# ---------------------------------------------------------------------------
# the page's objective reader must not drift from the server's
# ---------------------------------------------------------------------------


def _js_sense_patterns() -> dict[str, list[list]]:
    """The ``SENSE_PATTERNS`` literal the dashboard ships, parsed back out."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    start = html.index("const SENSE_PATTERNS = {")
    end = html.index("};", start) + 2
    body = html[start:end]
    out: dict[str, list[list]] = {}
    for key in ("minimize", "maximize", "bounds"):
        m = re.search(rf"{key}:\s*(\[.*?\]),?\n", body, re.S)
        assert m, f"{key} row missing from SENSE_PATTERNS"
        out[key] = json.loads(m.group(1))
    return out


def test_dashboard_sense_patterns_match_the_server_reader():
    """`preflight()` blocks a submit on the client's reading of the objective,
    so a client that has drifted from ``app/ir/sense.py`` either refuses a
    request the server would accept or lets through one it will reject.

    Pinned as text rather than by behaviour because the page cannot import the
    Python module: the JS literal is generated from these exact tuples.
    """
    from app.ir.sense import _BOUND_PATTERNS, _MAXIMIZE_PATTERNS, _MINIMIZE_PATTERNS

    expected = {
        "minimize": [[p.pattern, w] for p, w in _MINIMIZE_PATTERNS],
        "maximize": [[p.pattern, w] for p, w in _MAXIMIZE_PATTERNS],
        "bounds": [p.pattern for p in _BOUND_PATTERNS],
    }
    assert _js_sense_patterns() == expected


def test_every_catalog_example_text_reads_as_that_templates_direction():
    """"Load example" drops ``example_text`` into the objective box, so each
    one has to read as its own template's direction on the CLIENT reader too -
    the maxcut example ("as large as possible") regressed exactly here."""
    from app.ir.sense import read_sense

    js = _js_sense_patterns()
    for template in REGISTRY.values():
        text = template.example_text
        assert read_sense(text).sense == template.sense, template.id
        for src in js["bounds"]:  # blanked first, as both readers do
            text = re.sub(src, " ", text, flags=re.I)
        scores = {}
        for key in ("minimize", "maximize"):
            scores[key] = sum(
                w * len(re.findall(src, text, re.I)) for src, w in js[key]
            )
        winner = max(scores, key=lambda k: scores[k])
        assert scores["minimize"] != scores["maximize"], (template.id, scores)
        assert winner == template.sense, (template.id, scores)


# ---------------------------------------------------------------------------
# bounded integers in the generic model builder
# ---------------------------------------------------------------------------


def test_builder_emits_integer_variables_the_server_accepts(client, tenants):
    """The shape the builder's ``genToFormulation()`` produces for a bounded
    integer has to be exactly what ``POST /v1/formulate`` accepts, and every
    lint rule the page shows has to be a rule the server actually enforces."""
    key = tenants["a"]["api_key"]

    def model(integers, variables=None, constraints=None):
        return {
            "kind": "generic", "sense": "minimize",
            "variables": variables if variables is not None else [],
            "integer_variables": integers,
            "objective": {
                "linear": [], "constant": 0.0,
                "quadratic": [{"var_a": "y", "var_b": "y", "coef": 1.0}],
            },
            "constraints": constraints if constraints is not None else [],
            "decode_spec": {"shape": "generic"}, "assumptions": [],
        }

    good = [{"name": "y", "meaning": "amount", "lower": 0.0, "upper": 7.0, "bits": 3}]
    r = _formulate(client, key, model(good))
    assert r.status_code == 200, r.text
    assert r.json()["ir"]["integer_variables"] == good
    # 3 bits of one bounded integer = 3 compiled binary variables
    assert r.json()["compile_preview"]["n_binary_vars"] == 3

    def expect(payload, code):
        resp = _formulate(client, key, payload)
        assert resp.status_code == 422, (code, resp.text)
        body = resp.json()
        assert body["error_code"] == "FORMULATION_INVALID"
        assert code in {e["code"] for e in body["errors"]}, (code, body["errors"])

    bad = copy.deepcopy(good); bad[0]["lower"] = 9.0
    expect(model(bad), "INTEGER_BOUNDS_INVALID")
    expect(model(copy.deepcopy(good), variables=[{"name": "y", "meaning": "clash"}]),
           "DUPLICATE_VARIABLE")
    expect(
        model(
            copy.deepcopy(good),
            variables=[{"name": "x", "meaning": "x"}],
            constraints=[{"label": "pick", "type": "one_hot", "terms": None,
                          "group": ["x", "y"], "rhs": None, "k": None,
                          "penalty_hint": None}],
        ),
        "INTEGER_VAR_IN_GROUP",
    )
    # bits outside [1, MAX_INTEGER_BITS] is a schema error before the lint
    over = copy.deepcopy(good); over[0]["bits"] = MAX_INTEGER_BITS + 1
    r = _formulate(client, key, model(over))
    assert r.status_code == 422 and r.json()["error_code"] == "FORMULATION_INVALID"
    # a model of bounded integers ALONE is legal (no binary variables at all)
    assert _formulate(client, key, model(good, variables=[])).status_code == 200


# ---------------------------------------------------------------------------
# the page's own JavaScript, executed
# ---------------------------------------------------------------------------

NODE = shutil.which("node")

_JS_HELPERS = (
    "toNum", "numericColumns", "textColumns", "distinctValues", "pairEvidence",
    "entityPerRow", "looksLikeMatrix", "detectPairLayout",
)


def _extract_js(names):
    """Pull named top-level ``function`` declarations out of the page.

    Brace-matched rather than regex-terminated, so a nested block cannot end
    the capture early."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    out = []
    for name in names:
        start = html.index("function " + name + "(")
        depth = 0
        i = html.index("{", start)
        while True:
            if html[i] == "{":
                depth += 1
            elif html[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        out.append(html[start:i + 1])
    return "\n".join(out)


def _run_js(script: str) -> Any:
    proc = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


#: sentences the two readers must agree on, bounds included (AF-6: two "at
#: least" bounds used to outvote one "maximise")
SENSE_SENTENCES = (
    "Maximise the value. Fund at least 2 projects. Fund at least one of alpha and beta.",
    "Minimise the cost; use at most 3 trucks and at least 2 drivers.",
    "Maksimumkan nilai. Muatkan paling sedikit 3 barang dan paling sedikit 2 kotak.",
    "Minimumkan kos. Pilih paling banyak 3 pembekal, paling banyak 30 lori.",
    "Pilih kos yang paling sedikit.",
    "Nilai paling banyak untung.",
    "Choose the least total cost.",
    "Load at least 3 items.",
    "Minimise the weight and maximise the value.",
    "Maximise value subject to a maximum capacity of 100 kg.",
    # only a bound is blanked: "at least cost" is still a goal (spec review, 2026-09-24)
    "Deliver every parcel at least cost.",
    "Maximise value; keep at least as many crates as boxes and at least as many boxes as bags.",
    "Maximise the value, spending at most RM 500 and at least a third of the budget.",
)


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_the_page_reads_the_direction_exactly_as_the_server_does():
    from app.ir.sense import read_sense

    script = (
        _extract_js(["senseScore", "readSense"]).replace("function senseScore", _sense_literal() + "\nfunction senseScore", 1)
        + "\nconsole.log(JSON.stringify(" + json.dumps(list(SENSE_SENTENCES)) + ".map(readSense)));"
    )
    page = _run_js(script)
    server = []
    for text in SENSE_SENTENCES:
        r = read_sense(text)
        server.append(r.sense or ("ambiguous" if r.ambiguous else "none"))
    assert page == server
    assert server[:4] == ["maximize", "minimize", "maximize", "minimize"]  # bounds are not goals
    assert server[-3:] == ["minimize", "maximize", "maximize"]


def _sense_literal() -> str:
    html = INDEX_HTML.read_text(encoding="utf-8")
    start = html.index("const SENSE_PATTERNS = {")
    return html[start:html.index("};", start) + 2]


def _dataset(columns, rows):
    return {"name": "d.csv", "kind": "table", "columns": columns, "rows": rows}


#: the 52-row entity-per-row dataset from the bug report: one row per entity,
#: a name and two bound columns, no second identifier anywhere
ENTITY_DS = _dataset(
    ["site", "lower_bound", "upper_bound"],
    [{"site": "Site %02d" % i, "lower_bound": 10 + i, "upper_bound": 20 + i}
     for i in range(52)],
)

#: a genuine long-format edge list: two identifier columns over the same
#: vocabulary, one row per ordered pair of four cities
ENTITY_ROWS = ENTITY_DS["rows"]
LONG_DS = _dataset(
    ["origin", "dest", "km"],
    [{"origin": a, "dest": b, "km": 10 + i}
     for i, (a, b) in enumerate(
         (a, b) for a in "ABCD" for b in "ABCD" if a != b)],
)


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_layout_autodetect_never_claims_long_format_without_pair_structure():
    """The reported bug: a 52-row entity-per-row file was announced as
    "detected: long format", ``from`` and ``to`` were mapped to the same
    column, and the build then demanded 52 x 51 = 2652 missing ordered pairs.

    Two guards, both executed here against the page's real code: genuine pair
    structure is required before long format is claimed at all, and an
    entity-per-row file is named as what it is."""
    script = (
        _extract_js(_JS_HELPERS)
        + "\nconst entity = " + json.dumps(ENTITY_DS)
        + ";\nconst long = " + json.dumps(LONG_DS)
        + ";\nconsole.log(JSON.stringify({"
          "entity: detectPairLayout(entity), long: detectPairLayout(long),"
          "entityRow: entityPerRow(entity), longRow: entityPerRow(long),"
          "entityPair: pairEvidence(entity), longPair: pairEvidence(long)}));"
    )
    out = _run_js(script)

    # entity-per-row: NOT long format, and named as what it is
    assert out["entity"]["layout"] == "entity"
    assert "long format" not in out["entity"]["label"]
    assert "one entity per row" in out["entity"]["label"]
    assert "2652" in out["entity"]["why"]  # the pair count it refuses to invent
    assert out["entityRow"]["column"] == "site" and out["entityRow"]["rows"] == 52
    assert out["entityPair"]["ok"] is False

    # a real edge list still detects as long format, with the right columns
    assert out["long"]["layout"] == "long"
    assert out["long"]["label"] == "detected: long format"
    assert out["longPair"]["ok"] is True
    assert {out["long"]["pair"]["from"], out["long"]["pair"]["to"]} == {"origin", "dest"}
    assert out["longRow"] is None


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_column_preference_no_longer_substring_matches_a_single_letter():
    """A one-letter preference ("a", "b") used to substring-match any column
    containing that letter, which is one way both ends landed on one column."""
    script = (
        "function h(t, a){const e={value:'',options:[],"
        "appendChild(x){this.options.push(x);}};return e;}\n"
        + _extract_js(("colSelect",))
        + "\nconst cols = " + json.dumps(ENTITY_DS["columns"])
        + ";\nconst from = colSelect('m-from', cols, ['from','origin','source','a']);"
          "\nconst to = colSelect('m-to', cols, ['to','dest','target','b']);"
          "\nconsole.log(JSON.stringify({from: from.value, to: to.value}));"
    )
    out = _run_js(script)
    # 'lower_bound' contains both 'a'... no: it contains 'b'. Under the old
    # rule 'b' matched it and 'a' matched nothing, so the two ends silently
    # disagreed on a file with no pair structure at all.  Now neither matches
    # and both fall back to cols[0] -- which is exactly why the build-time
    # from == to rejection has to be a hard rejection, not a warning.
    assert out["from"] == "site", out
    assert out["to"] == "site", out
    assert out["from"] == out["to"]


def test_identical_from_and_to_is_an_automatic_rejection_in_the_page_source():
    """The build-time guard is unconditional: no valid routing problem has
    ``from`` and ``to`` on one column, so it is a rejection, never a warning."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "if (fc === tc) return mapFail(" in html
    assert "if (uc === vc) return mapFail(" in html  # the same guard on maxcut
    # long format also requires real pair structure at build time
    assert "const ev = pairEvidence(ds);" in html
    assert "if (!ev.ok) return mapFail(" in html


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_builder_lint_js_matches_the_server_on_bounded_integers(client, tenants):
    """The page's ``lintGeneric`` and ``app/ir/validate.py`` must agree on the
    bounded-integer rules: same codes, and the same models accepted."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    rules = _rules_from_page(html)
    js = (
        "const RULES = " + json.dumps(rules) + ";\n"
        "const NAME_RE = new RegExp(RULES.name_pattern);\n"
        "const CON_TYPES = RULES.constraint_types;\n"
        "function isFiniteNum(x){return typeof x === 'number' && Number.isFinite(x);}\n"
        "function bytesOf(o){return JSON.stringify(o).length;}\n"
        "const isLinearType = (t) => t === 'linear_eq' || t === 'linear_le' || t === 'linear_ge';\n"
        + _extract_js(("newGeneric", "intResolution", "intLevels", "fmtNum",
                       "genToFormulation", "lintGeneric"))
    )
    cases = {
        "ok": [{"name": "y", "meaning": "", "lower": 0, "upper": 7, "bits": 3}],
        "bounds": [{"name": "y", "meaning": "", "lower": 9, "upper": 2, "bits": 3}],
        "bits": [{"name": "y", "meaning": "", "lower": 0, "upper": 7, "bits": 0}],
        "name": [{"name": "1bad", "meaning": "", "lower": 0, "upper": 7, "bits": 3}],
        "coarse": [{"name": "y", "meaning": "", "lower": 0, "upper": 100, "bits": 1}],
    }
    script = js + "\nconst S = {gen: null};\nconst out = {};\n"
    for name, integers in cases.items():
        script += (
            "{const g = newGeneric(); g.integers = " + json.dumps(integers) + ";"
            "g.linear = [{var: g.integers[0].name, coef: 1}]; S.gen = g;"
            "out[" + json.dumps(name) + "] = lintGeneric(g);}\n"
        )
    script += "console.log(JSON.stringify(out));"
    out = _run_js(script)

    assert [i for i in out["ok"] if not i["warn"]] == []
    assert "INTEGER_BOUNDS_INVALID" in {i["code"] for i in out["bounds"]}
    assert "INTEGER_BITS_INVALID" in {i["code"] for i in out["bits"]}
    assert "INVALID_NAME" in {i["code"] for i in out["name"]}
    # a coarse grid is a WARNING on the page (the compiler warns too), so it
    # must not block a submit the server would accept
    coarse = [i for i in out["coarse"] if i["code"] == "COARSE_RESOLUTION"]
    assert coarse and coarse[0]["warn"] is True

    # ... and the server agrees on every one of them
    key = tenants["a"]["api_key"]

    def model(integers):
        return {
            "kind": "generic", "sense": "minimize", "variables": [],
            "integer_variables": integers,
            "objective": {"linear": [{"var": integers[0]["name"], "coef": 1.0}],
                          "quadratic": [], "constant": 0.0},
            "constraints": [], "decode_spec": {"shape": "generic"}, "assumptions": [],
        }

    assert _formulate(client, key, model(cases["ok"])).status_code == 200
    assert _formulate(client, key, model(cases["coarse"])).status_code == 200
    for name in ("bounds", "bits", "name"):
        r = _formulate(client, key, model(cases[name]))
        assert r.status_code == 422, (name, r.text)

# ---------------------------------------------------------------------------
# solver catalog: the page must not drift from the server's own solver list
# ---------------------------------------------------------------------------

SELECT_RE = re.compile(r'<select id="opt-solver">(.*?)</select>', re.S)
OPTION_RE = re.compile(r'<option value="([^"]+)"')
PLAN_WORDS_RE = re.compile(r"\b(free tier|pro tier|enterprise tier|your plan|upgrade to)\b", re.I)


def test_solver_dropdown_fallback_offers_every_accepted_choice(client):
    """The <option>s in the markup are what the page shows before /v1/solvers
    loads; a backend missing here is unreachable until the catalog arrives, and
    that is exactly how tabu and sb went missing from the page for a release."""
    m = SELECT_RE.search(client.get("/dashboard").text)
    assert m, "the solve panel must carry a <select id='opt-solver'>"
    assert tuple(OPTION_RE.findall(m.group(1))) == tuple(SOLVER_CHOICES)


def test_solver_dropdown_is_rebuilt_from_the_served_catalog(client):
    """The fallback is only a fallback: once /v1/solvers answers, the dropdown
    is rebuilt from those rows so a new backend needs no page edit."""
    page = client.get("/dashboard").text
    assert "function rebuildSolverOptions()" in page
    assert re.search(r"function renderOptions\(\) \{\s*rebuildSolverOptions\(\);", page)


SQA_KNOB_INPUTS = {
    # input id -> (options key, JobOptions field)
    "opt-sqa-trotter": ("sqa_trotter", "sqa_trotter"),
    "opt-sqa-sweeps": ("sqa_num_sweeps", "sqa_num_sweeps"),
    "opt-sqa-beta": ("sqa_beta", "sqa_beta"),
    "opt-sqa-gamma0": ("sqa_gamma0", "sqa_gamma0"),
}


def _input_attrs(page: str, input_id: str) -> dict[str, str]:
    m = re.search(r'<input([^>]*\bid="' + re.escape(input_id) + r'"[^>]*)>', page)
    assert m, input_id
    return dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))


def test_sqa_knobs_are_on_the_page_wired_and_bounded_like_the_schema(client):
    """The simulated-quantum-annealing knobs: one row shown only while sqa is
    selected, every input read into options, saved, restored and sent -- and
    only sent for sqa -- with min/max/placeholder taken from the API schema and
    the server defaults, so the page cannot offer a value the server refuses."""
    from app.api.schemas import JobOptions
    from app.config import Settings

    page = client.get("/dashboard").text
    assert re.search(r'<div class="row" id="opt-sqa-row" hidden>', page)
    for input_id, (key, field) in SQA_KNOB_INPUTS.items():
        attrs = _input_attrs(page, input_id)
        meta = {type(m).__name__: m for m in JobOptions.model_fields[field].metadata}
        lo = meta["Ge"].ge if "Ge" in meta else meta["Gt"].gt
        hi = meta["Le"].le
        assert float(attrs["min"]) == float(lo), (input_id, attrs)
        assert float(attrs["max"]) == float(hi), (input_id, attrs)
        assert float(attrs["placeholder"]) == float(getattr(Settings(_env_file=None), field if field != "sqa_num_sweeps" else "sqa_num_sweeps")), input_id
        assert f"o.{key} = numOrNull($('{input_id}').value)" in page, key
        assert f"'{input_id}'" in page.split("forEach(id => $(id).addEventListener('change', readOptions))")[0].rsplit("\n", 1)[-1], input_id
    assert _input_attrs(page, "opt-sqa-trotter")["step"] == "2"  # even Trotter counts only
    assert "sqa: ['sqa_trotter', 'sqa_num_sweeps', 'sqa_beta', 'sqa_gamma0']" in page
    assert "for (const k of (SOLVER_KNOBS[out.solver] || [])) if (isFiniteNum(o[k])) out[k] = o[k];" in page
    assert "function showSolverKnobs()" in page and "hidden = sel !== name" in page
    assert "sqa_trotter: null, sqa_num_sweeps: null, sqa_beta: null, sqa_gamma0: null" in page


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_sqa_knobs_are_sent_only_while_sqa_is_selected(client):
    """Executed against the page's real ``cleanOptions``: the four sqa values
    ride along for solver 'sqa' and for no other solver, so switching back to
    'auto' or 'sb' never carries stale sqa knobs into the request."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    consts = "\n".join(
        line for line in html.splitlines()
        if line.startswith("const DEFAULT_OPTIONS") or line.startswith("  sqa_trotter: null")
        or line.startswith("const SOLVER_KNOBS")
    )
    knobs = {"sqa_trotter": 8, "sqa_num_sweeps": 50, "sqa_beta": 5, "sqa_gamma0": 1}
    script = (
        "const isFiniteNum = v => typeof v === 'number' && Number.isFinite(v);\n"
        + consts + "\n" + _extract_js(["cleanOptions"])
        + "\nconst S = {options: null}; const out = {};"
        + "\nfor (const solver of ['auto', 'sb', 'sqa', 'qaoa']) {"
        + "  S.options = Object.assign({}, DEFAULT_OPTIONS, " + json.dumps(knobs) + ", {solver}); out[solver] = cleanOptions(); }"
        + "\nS.options = Object.assign({}, DEFAULT_OPTIONS, {solver: 'sqa'}); out.sqa_blank = cleanOptions();"
        + "\nconsole.log(JSON.stringify(out));"
    )
    out = _run_js(script)
    for solver in ("auto", "sb", "qaoa"):
        assert not (set(out[solver]) & set(knobs)), (solver, out[solver])
    assert {k: out["sqa"][k] for k in knobs} == knobs
    assert out["sqa"]["solver"] == "sqa" and out["sqa"]["llm"] == "offline"
    assert not (set(out["sqa_blank"]) & set(knobs))  # blank inputs = server defaults, nothing sent


def test_page_never_shows_the_user_a_plan(client):
    """The page used to carry a hardcoded copy of the plan table and guess the
    caller's tier from /v1/solvers.  Both are gone: nothing in the markup or
    the script may sell an upgrade or claim a plan, because there are none."""
    page = client.get("/dashboard").text
    hits = PLAN_WORDS_RE.findall(page)
    assert not hits, hits
    assert "TIERS" not in page, "the hardcoded plan table is back"
    assert "inferTier" not in page, "the page is guessing a plan again"
    assert "tier_required" not in page, "the catalog no longer serves this field"
    # what it shows instead: an access card built from the served catalog
    assert "function renderAccess()" in page
    assert "There are no plans or tiers" in page


# ---------------------------------------------------------------------------
# remote intake: the page's server-side upload path
# ---------------------------------------------------------------------------


REMOTE_PROFILE = {
    "kind": "table", "format": "csv", "encoding": "utf-8-sig", "delimiter": ",",
    "columns": ["item", "kg", "profit"], "numeric_columns": ["kg", "profit"],
    "n_rows": 12_000_000, "n_columns": 3,
    "preview": [{"item": "widget-0", "kg": "1", "profit": "3"}],
    "preview_truncated": True,
}


def test_a_large_file_is_uploaded_instead_of_being_refused(client):
    """The page used to refuse anything over the inline request-body cap with
    FILE_TOO_LARGE.  It now streams those files to the server instead."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    # the refusal is gone as a behaviour, not merely as a string: the page no
    # longer raises that code anywhere (the name survives only in the comment
    # explaining what replaced it)
    assert "error_code: 'FILE_TOO_LARGE'" not in html
    assert "if (f.size > RULES.max_data_bytes) { uploadFile(f, cb); return; }" in html
    # and the upload is chunked at the size the SERVER advertises
    assert "sess.chunk_size" in html
    assert "'/v1/datasets/' + datasetId + '/content?offset=' + offset" in html


def test_a_lost_chunk_resumes_from_the_offset_the_server_reports(client):
    """A 409 carries ``expected_offset``; the page must resume there rather
    than restarting the upload."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "e.status === 409 && e.body && typeof e.body.expected_offset === 'number'" in html
    assert "offset = e.body.expected_offset; attempt = 0; continue;" in html


def test_a_server_side_dataset_never_reaches_the_local_build_button(client):
    """The load-bearing guard.

    ``ds.rows`` for an uploaded dataset holds only the preview window, so the
    local mapping build would silently produce a model from 20 rows of a
    12-million-row file.  The local button is therefore never placed in the
    DOM for a remote dataset -- a listener that is never rendered cannot fire.
    """
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "const remote = S.ds1 && S.ds1.remote;" in html
    assert "const buildBtn = remote ? serverBuildButton() : build;" in html
    assert "parts.push(h('div', {class: 'row'}, buildBtn," in html


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_remote_dataset_carries_the_servers_row_count_and_numeric_columns():
    """The preview window must never be mistaken for the file: the row count
    and the numeric columns are the server's, computed over every row."""
    script = (
        _extract_js(("remoteDataset", "numericColumns", "toNum"))
        + "\nconst ds = remoteDataset({name: 'big.csv'}, "
        + json.dumps({"dataset_id": "abc123", "size_bytes": 738749696, "profile": REMOTE_PROFILE})
        + ");\nconsole.log(JSON.stringify({rows: ds.rows.length, n: ds.remote.n_rows,"
          " numeric: numericColumns(ds), id: ds.remote.dataset_id, cols: ds.columns}));"
    )
    out = _run_js(script)
    assert out["rows"] == 1                      # only the preview window is held
    assert out["n"] == 12_000_000                # but the real count is reported
    assert out["numeric"] == ["kg", "profit"]    # the server's analysis, not the sample's
    assert out["id"] == "abc123"
    assert out["cols"] == ["item", "kg", "profit"]


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
@pytest.mark.parametrize(
    "template,fields,expected_mapping,expected_options",
    [
        ("knapsack", {"m-name": "item", "m-weight": "kg", "m-value": "profit", "m-capacity": "20"},
         {"name": "item", "weight": "kg", "value": "profit"}, {"capacity": 20}),
        ("maxcut", {"m-u": "from", "m-v": "to", "m-w": "cost"},
         {"u": "from", "v": "to", "weight": "cost"}, {}),
        ("tsp", {"m-tspmode": "long", "m-from": "a", "m-to": "b", "m-dist": "km"},
         {"layout": "long", "from": "a", "to": "b", "distance": "km"}, {"symmetrise": True}),
        ("tsp", {"m-tspmode": "matrix"}, {"layout": "matrix"}, {}),
        ("portfolio", {"m-name": "ticker", "m-ret": "mu", "m-k": "3", "m-ra": "0.5"},
         {"name": "ticker", "expected_return": "mu"}, {"budget_k": 3, "risk_aversion": 0.5}),
        ("scheduling", {"m-task": "job", "m-slots": "allowed", "m-nslots": "4"},
         {"task": "job", "allowed_slots": "allowed"}, {"n_slots": 4}),
    ],
)
def test_collect_mapping_sends_what_the_server_route_expects(
    template, fields, expected_mapping, expected_options
):
    """The page's mapping controls and ``POST /v1/datasets/{id}/preview-mapping``
    have to agree on every field name, for every template."""
    stub = (
        "const FIELDS = " + json.dumps(fields) + ";\n"
        "function $(id){ if (!(id in FIELDS)) return null;"
        " return {value: FIELDS[id], checked: FIELDS[id] === 'true'}; }\n"
    )
    script = stub + _extract_js(("collectMapping",)) + (
        "\nconsole.log(JSON.stringify(collectMapping(" + json.dumps(template) + ")));"
    )
    out = _run_js(script)
    assert out["mapping"] == expected_mapping
    assert out["options"] == expected_options


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_the_request_carries_data_ref_when_the_dataset_is_on_the_server():
    """A remote dataset must travel as a reference; a hand-edited data object
    supersedes it, so whichever the user touched last is what is submitted."""
    ref = {"dataset_id": "abc123", "mapping": {"name": "item"}, "options": {"capacity": 20}}
    script = (
        "const S = {source: 'template', tplId: 'knapsack', objective: 'maximize value',"
        " dataRef: " + json.dumps(ref) + ", tplData: null};\n"
        "function cleanOptions(){return {solver: 'auto'};}\n"
        "function genToFormulation(){return {kind: 'generic'};}\n"
        + _extract_js(("currentProblem", "usingDataRef", "withProblem", "currentRequest"))
        + "\nconst byRef = currentRequest();\n"
          "S.tplData = {items: [], capacity: 1};\n"   # hand-edited data wins
          "const inline = currentRequest();\n"
          "console.log(JSON.stringify({byRef: byRef, inline: inline}));"
    )
    out = _run_js(script)

    assert out["byRef"]["data_ref"] == ref
    assert "data" not in out["byRef"]
    assert out["byRef"]["problem_type"] == "knapsack"

    assert out["inline"]["data"] == {"items": [], "capacity": 1}
    assert "data_ref" not in out["inline"]


# ---------------------------------------------------------------------------
# the model as an equation (Preview) and the run-by-run comparison (Solve)
# ---------------------------------------------------------------------------

#: the pure, DOM-free half of the equation view, executed under node
_EQ_FUNCS = (
    "isFiniteNum", "fmtNum", "varParts", "numTokens", "termTokens", "polyTokens",
    "canonicalRel", "constraintParts", "constraintGroups", "slackWeights", "slackInfo",
    "symbolicForm", "eqText", "modelEquation",
)
_EQ_STUB = "const EQ_MAX_TERMS = 8; const EQ_MAX_GROUPS = 12;\n"

#: the pure half of the run comparison
_RUN_FUNCS = (
    "isFiniteNum", "fmtNum", "hashStr", "hashAssignments", "problemFingerprint", "fmtMs",
    "runSummary", "runLabel", "solverName",
)
_RUN_STUB = "const SOLVER_NAMES = {exact: 'Exact', annealer: 'Annealer', tabu: 'Tabu', sb: 'Simulated bifurcation'};\n"

#: what tests/test_honesty.py forbids in the page, plus the words a comparison
#: card must never reach for (a run "took less time"; nothing is "faster")
_FORBIDDEN_CLAIMS = ("speedup", "speed-up", "quantum advantage", "faster", "beats", "outperform", "strong")

_ENTITY_KEY = {"tsp": "cities", "knapsack": "items", "maxcut": "nodes", "portfolio": "assets", "scheduling": "tasks"}


def test_compare_solvers_feature_is_gone():
    """The 'run on all solvers' block and its repeatability twin are gone: a
    comparison now comes from the runs the user actually starts."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    for needle in ("btn-compare", "btn-determinism", "cmp-out", "det-out", "cmp-status",
                   "function runToCompletion(", "function renderCompare(", "tr.best"):
        assert needle not in html, needle


def test_the_comparison_is_charts_and_a_table_without_per_run_cards():
    """The section reads as one report: two charts, a table and the caveat.
    The per-run cards, their chips and their written verdicts are gone."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "'Solver comparison '" in html and "Solver runs in this session" not in html
    for needle in ("function renderRunCard(", "function compareRuns(", "function verdictSentence(",
                   "function deltaChip(", "function baselineRun(", "Run by run",
                   "rc-card", "rc-chips", "rc-verdict", "rc-title"):
        assert needle not in html, needle
    body = _extract_js(("renderRunComparison",))
    for kept in ("renderRunsOverview(runs)", "details('As a table', runsTable(runs)", "note info"):
        assert kept in body, kept


def test_preview_and_solve_pages_carry_the_new_sections():
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert html.index('id="pv-stats"') < html.index('id="pv-equation"') < html.index('id="pv-assumptions"')
    assert html.index('id="res-stats"') < html.index('id="res-compare"') < html.index('id="res-domain"')
    assert "function renderRunComparison()" in html
    assert "function renderEquation(" in html and "function modelEquation(" in html
    # the run history is part of the persisted session, not of the volatile set
    assert "runs: [], pendingRun: null" in html
    assert "sess.runs = S.runs; sess.pendingRun = S.pendingRun;" in html
    assert "copy.runs = []; copy.pendingRun = null;" in html
    volatile = re.search(r"const VOLATILE = \[(.*?)\];", html).group(1)
    assert "'runs'" not in volatile and "'pendingRun'" not in volatile
    # the SVG namespace has to be the http one: the page may not mention https
    assert "createElementNS(SVG_NS" in html and "const SVG_NS = 'http://www.w3.org/2000/svg';" in html


def test_run_history_is_recorded_only_for_runs_started_here():
    """Only a run submitted from the Run button joins the history: submitJob
    names the job, onTerminal records it, and a job opened from the Jobs list
    or re-fetched after a reload never sets the pending marker."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "S.pendingRun = {jobId: sub.job_id" in _extract_js(("submitJob",))
    assert "recordRun(jobId, res); renderResult(res);" in _extract_js(("onTerminal",))
    assert "if (!p || p.jobId !== jobId) return false;" in _extract_js(("recordRun",))
    for name in ("openJob", "refreshJob"):
        assert "pendingRun" not in _extract_js((name,)), name
    # and the comparison is drawn wherever a result is drawn
    assert "renderRunComparison();" in _extract_js(("renderResult",))
    assert "renderRunComparison();" in _extract_js(("restoreJobPanels",))


def _formulate_example(client, key, tid):
    tpl = REGISTRY[tid]
    r = client.post(
        "/v1/formulate",
        json={"problem_type": tid, "problem_text": OBJECTIVE_TEXT[tid],
              "data": tpl.example_formulation["data"], "options": {"llm": "offline"}},
        headers=auth(key),
    )
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_model_equation_on_every_template_example(client, tenants):
    """The equation view is built from the real POST /v1/formulate response of
    every template's bundled example: the customer's own direction (the IR is
    minimize-normalised), one 'for each' group per constraint family, the
    compiler's penalty weight per group, the slack bits of an inequality, the
    entity index, and a binary count that matches the compiler's."""
    key = tenants["a"]["api_key"]
    samples = {tid: _formulate_example(client, key, tid) for tid in REGISTRY}
    script = (
        _EQ_STUB + _extract_js(_EQ_FUNCS)
        + "\nconst samples = " + json.dumps(samples) + ";\nconst out = {};"
        "\nfor (const [tid, res] of Object.entries(samples)) {"
        " const m = modelEquation(res.ir, res.compile_preview.penalty_report);"
        " out[tid] = {sense: m.sense, flipped: m.flipped, n: m.n, text: m.text, index: m.index,"
        "  firstTermNegative: m.objective.expanded[0].body[0].t === 'op' && m.objective.expanded[0].body[0].v === '−',"
        "  nTerms: m.objective.nTerms, symbolic: !!m.objective.symbolic,"
        "  groups: m.constraints.map(g => ({pattern: g.pattern, count: g.count, rel: g.rel, rhs: g.rhs, M: g.penalty && g.penalty.M,"
        "    slack: g.slack, symbolic: g.symbolic ? eqText(g.symbolic.tokens) : null, example: eqText(g.example.tokens)})),"
        "  qubo: eqText(m.qubo.tokens), lines: m.qubo.lines.map(l => [l.label, eqText(l.tokens)]),"
        "  legend: m.legend.map(r => [eqText(r.symbol), r.kind, r.meaning, r.detail])};"
        " }\nconsole.log(JSON.stringify(out));"
    )
    out = _run_js(script)
    for tid, res in samples.items():
        ir, cp = res["ir"], res["compile_preview"]
        m = out[tid]
        assert m["sense"] == (ir.get("original_sense") or ir["sense"]), tid
        assert m["flipped"] == (ir.get("original_sense") == "maximize")
        # counting the bits the way the compiler does
        assert m["n"]["binaryTotal"] == cp["n_binary_vars"], (tid, m["n"])
        assert m["n"]["variables"] == len(ir["variables"])
        assert m["nTerms"] == len([t for t in ir["objective"]["linear"] if t["coef"]]) + len(ir["objective"]["quadratic"])
        assert m["symbolic"], "every template has a textbook form"
        # the customer's sign: a maximize template's negated coefficients are flipped back
        if m["flipped"]:
            assert ir["objective"]["linear"][0]["coef"] < 0
            assert not m["firstTermNegative"], (tid, m["text"])
        # the penalty weight of every group is the compiler's, not invented here
        report = {row["constraint"]: row for row in cp["penalty_report"]}
        for g in m["groups"]:
            first = next(c for c in ir["constraints"] if c["label"].replace("0", "#", 1) == g["pattern"] or c["label"] == g["pattern"] or re.sub(r"\d+", "#", c["label"]) == g["pattern"])
            assert g["M"] == report[first["label"]]["M"], (tid, g)
        assert sum(g["count"] for g in m["groups"]) == len(ir["constraints"])
        # the legend names the unknown and the entity index is the template's own list
        assert m["legend"][0][1] == "binary" and "1 if" in m["legend"][0][2], m["legend"][0]
        assert m["index"]["names"] == ir["decode_spec"]["labels"][_ENTITY_KEY[tid]]
        if ir["constraints"]:
            assert any(row[1] == "weight" for row in m["legend"]), tid
        for word in _FORBIDDEN_CLAIMS:
            assert word not in m["text"].lower(), (tid, word)

    tsp = out["tsp"]
    n = len(samples["tsp"]["ir"]["decode_spec"]["labels"]["cities"])
    assert [(g["count"], g["rel"], g["rhs"]) for g in tsp["groups"]] == [(n, "=", 1), (n, "=", 1)]
    assert "for each city i:" in tsp["groups"][0]["symbolic"] and "= 1" in tsp["groups"][0]["symbolic"]
    assert tsp["qubo"].startswith("H(x) = f(x) +")
    assert all(")²" in line for _, line in tsp["lines"])

    ks = out["knapsack"]
    cap_row = samples["knapsack"]["compile_preview"]["penalty_report"][0]
    (g,) = ks["groups"]
    assert g["rel"] == "≤" and g["slack"]["exact"] is True
    assert len(g["slack"]["weights"]) == cap_row["slack_bits"]
    assert sum(g["slack"]["weights"]) == g["slack"]["U"]
    assert ks["qubo"].startswith("H(x, s) = − f(x) +"), ks["qubo"]     # maximise: the solver minimises −f
    assert "+ s_{0} + 2 · s_{1}" in ks["lines"][0][1]
    assert any(row[1] == "slack" and "weights 1, 2, 4" in row[3] for row in ks["legend"])

    pf = out["portfolio"]
    labels = samples["portfolio"]["ir"]["decode_spec"]["labels"]
    assert "λ" in pf["text"]
    assert pf["groups"][0]["example"].endswith("= " + str(labels["budget_k"]))
    assert any(row[0] == "λ" and row[3] == str(labels["risk_aversion"]) for row in pf["legend"])

    assert out["maxcut"]["groups"] == [] and out["maxcut"]["qubo"] == "H(x) = − f(x)"
    assert out["scheduling"]["groups"][0]["count"] == len(samples["scheduling"]["ir"]["constraints"])


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_model_equation_truncates_and_handles_integers_and_generic():
    """A big custom model is written out only up to the cap, an amount is
    expanded into its bits, same-shaped constraints fold into one group, and
    an 'at least' constraint keeps its relation and subtracts its slack."""
    n_vars = 40
    variables = [{"name": "x_%d" % i, "meaning": "pick %d" % i} for i in range(n_vars)]
    linear = [{"var": "x_%d" % i, "coef": float(i + 1)} for i in range(n_vars)]
    quadratic = [{"var_a": "x_%d" % i, "var_b": "x_%d" % j, "coef": 0.5}
                 for i in range(n_vars) for j in range(i + 1, n_vars)][:400]
    cons = [{"label": "c%d" % k, "type": "linear_le", "terms": [{"var": "x_%d" % k, "coef": 3.0}, {"var": "x_%d" % (k + 1), "coef": 7.0}],
             "group": None, "rhs": 10.0, "k": None, "penalty_hint": None} for k in range(1, 6)]
    cons.append({"label": "c6", "type": "linear_ge", "terms": [{"var": "x_0", "coef": 1.0}, {"var": "x_1", "coef": 1.0}, {"var": "x_2", "coef": 1.0}],
                 "group": None, "rhs": 1.0, "k": None, "penalty_hint": None})
    cons.append({"label": "c7", "type": "linear_eq", "terms": [{"var": "x_3", "coef": 2.0}, {"var": "x_4", "coef": 2.0}],
                 "group": None, "rhs": 4.0, "k": None, "penalty_hint": None})
    ir = {"problem_type": "generic", "sense": "minimize", "original_sense": "minimize", "variables": variables,
          "integer_variables": [{"name": "y", "meaning": "how many pallets", "lower": 0, "upper": 7, "bits": 3}],
          "objective": {"linear": linear, "quadratic": quadratic, "constant": 0.0}, "constraints": cons,
          "decode_spec": {"shape": "generic", "labels": None}}
    report = [{"constraint": "c%d" % k, "type": "linear_le", "M": 100.0, "method": "bound", "scale_d": 1, "separation_certified": True,
               "margin": 1.0, "slack_bits": 4, "reachability": "not_applicable", "note": None} for k in range(1, 6)]
    report.append({"constraint": "c6", "type": "linear_ge", "M": 100.0, "method": "bound", "scale_d": 1, "separation_certified": True,
                   "margin": 1.0, "slack_bits": 2, "reachability": "not_applicable", "note": None})
    report.append({"constraint": "c7", "type": "linear_eq", "M": 100.0, "method": "bound", "scale_d": 1, "separation_certified": True,
                   "margin": 1.0, "slack_bits": 0, "reachability": "reachable", "note": None})
    script = (
        _EQ_STUB + _extract_js(_EQ_FUNCS)
        + "\nconst m = modelEquation(" + json.dumps(ir) + ", " + json.dumps(report) + ");"
        "\nconsole.log(JSON.stringify({nTerms: m.objective.nTerms, shown: m.objective.shown, truncated: m.objective.truncated,"
        " expanded: eqText(m.objective.expanded), symbolic: m.objective.symbolic, n: m.n,"
        " integers: m.integers.map(v => ({name: v.name, resolution: v.resolution, bits: v.bits, text: eqText(v.tokens)})),"
        " groups: m.constraints.map(g => ({pattern: g.pattern, count: g.count, rel: g.rel, rhs: g.rhs, weights: g.slack && g.slack.weights, exact: g.slack && g.slack.exact, example: eqText(g.example.tokens)})),"
        " lines: m.qubo.lines.map(l => [l.label, eqText(l.tokens)]), qubo: eqText(m.qubo.tokens),"
        " legend: m.legend.map(r => [eqText(r.symbol), r.kind, r.meaning, r.detail]), index: m.index, parts: varParts('site_A')}));"
    )
    out = _run_js(script)
    assert (out["nTerms"], out["shown"], out["truncated"]) == (n_vars + 400, 8, True)
    assert out["expanded"].startswith("x_{0} + 2 · x_{1} + 3 · x_{2}")
    assert "… 432 more terms (440 in total)" in out["expanded"]
    assert out["symbolic"] is None and out["index"] is None       # no textbook form for a custom model
    assert out["n"] == {"variables": 40, "integers": 1, "constraints": 7, "linear": 40, "quadratic": 400,
                        "slackBits": 22, "integerBits": 3, "binaryTotal": 65}
    (y,) = out["integers"]
    assert y["resolution"] == 1 and y["bits"] == 3
    assert y["text"] == "y = ( b_{y,0} + 2 · b_{y,1} + 4 · b_{y,2} )"
    assert [(g["pattern"], g["count"], g["rel"], g["rhs"]) for g in out["groups"]] == [("c#", 5, "≤", 10), ("c#", 1, "≥", 1), ("c#", 1, "=", 4)]
    assert out["groups"][0]["weights"] == [1, 2, 4, 3] and out["groups"][0]["exact"] is True
    assert out["groups"][1]["weights"] == [1, 1] and out["groups"][1]["exact"] is True
    assert out["groups"][0]["example"] == "3 · x_{1} + 7 · x_{2} ≤ 10"
    assert out["groups"][1]["example"] == "x_{0} + x_{1} + x_{2} ≥ 1"
    assert out["qubo"] == "H(x, s) = f(x) + Σ_{c}[ M_{c} · P_{c}(x, s) ]"
    le_line, ge_line, eq_line = (line for _, line in out["lines"])
    assert le_line == "100 · ( 3 · x_{1} + 7 · x_{2} + s_{1,0} + 2 · s_{1,1} + 4 · s_{1,2} + 3 · s_{1,3} − 10 )²"
    assert ge_line == "100 · ( x_{0} + x_{1} + x_{2} − s_{2,0} − s_{2,1} − 1 )²"
    assert eq_line == "100 · ( 2 · x_{3} + 2 · x_{4} − 4 )²"
    kinds = [row[1] for row in out["legend"]]
    assert kinds.count("binary") == 30 + 1 and kinds.count("integer") == 1 and kinds.count("slack") == 2 and kinds.count("weight") == 1
    assert out["parts"] == {"base": "site_A", "sub": ""}     # a custom name is never split


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_slack_weights_cover_every_value():
    """The slack encoding shown is the compiler's (QUBO_CORRECTNESS phase 3):
    weights 1, 2, 4, … and a coarse bit, non-negative, summing to U, and every
    value 0..U reachable as a subset sum."""
    script = (
        _extract_js(("slackWeights",))
        + "\nconst out = {}; for (let U = 1; U <= 64; U++) { const w = slackWeights(U);"
        " const reach = new Set([0]); for (const x of w) for (const r of Array.from(reach)) reach.add(r + x);"
        " out[U] = {w, sum: w.reduce((a, b) => a + b, 0), covers: Array.from({length: U + 1}, (_, v) => reach.has(v)).every(Boolean), nonneg: w.every(x => x > 0)}; }"
        "\nout.zero = slackWeights(0); out.hundred = slackWeights(100); console.log(JSON.stringify(out));"
    )
    out = _run_js(script)
    for U in range(1, 65):
        row = out[str(U)]
        assert row["sum"] == U and row["covers"] and row["nonneg"], (U, row)
    assert out["7"]["w"] == [1, 2, 4]
    assert out["64"]["w"] == [1, 2, 4, 8, 16, 32, 1]
    assert out["hundred"] == [1, 2, 4, 8, 16, 32, 37]     # the knapsack example's 7 slack bits
    assert out["zero"] == []


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_run_summary_is_compact_and_key_order_independent():
    """A run record keeps what the cards need and nothing heavy: no
    assignments, no domain view, under a kilobyte, with an answer hash that
    does not depend on the key order the server happened to use."""
    result = {
        "job_id": "job_abc", "status": "succeeded",
        "solution": {"feasible": True, "source": "solver", "violations": [], "checks": [], "repair_applied": False, "repair_log": [],
                     "assignments": {"x_%d" % i: i % 2 for i in range(200)}, "domain": {"selected": ["a"] * 50}},
        "objective_value": 1750.0, "kpis": {"total_value": 1750},
        "quality": {"certificate": "optimal", "baseline_method": "greedy", "baseline_objective": 1700.0, "gap_vs_baseline": 50.0,
                    "gap_vs_baseline_pct": 2.94, "optimal_objective": 1750.0, "baseline_feasible": True, "solver_feasible": True,
                    "reference": {"method": "knapsack_dp", "status": "proven_optimal", "objective": 1750.0, "bound": 1750.0,
                                  "time_s": 0.001, "reason": None},
                    "solver_objective": 1720.0, "solver_gap_vs_exact": 30.0, "solver_gap_vs_exact_pct": 1.71},
        "explanation": {"text": "x" * 5000}, "formulation": {"kind": "knapsack", "ir": {"problem_type": "knapsack", "sense": "minimize", "original_sense": "maximize"}},
        "solver": {"backend": "exact", "device": "cpu", "n_binary_vars": 13, "wall_ms": 7, "params": {"seed": 42, "time_limit_s": 30}},
        "usage": {}, "warnings": [],
    }
    permuted = json.loads(json.dumps(result))
    permuted["solution"]["assignments"] = dict(reversed(list(result["solution"]["assignments"].items())))
    meta = {"jobId": "job_abc", "requested": "auto", "seed": 42, "timeLimitS": 30, "fingerprint": "fp", "finishedAt": "2026-09-23T10:00:00Z"}
    script = (
        _RUN_STUB + _extract_js(_RUN_FUNCS)
        + "\nconst a = runSummary(" + json.dumps(result) + ", " + json.dumps(meta) + ", 3);"
        "\nconst b = runSummary(" + json.dumps(permuted) + ", " + json.dumps(meta) + ", 3);"
        "\nconsole.log(JSON.stringify({a, b, bytes: JSON.stringify(a).length,"
        " labels: [runLabel(Object.assign({}, a, {requested: 'exact'})), runLabel(a), runLabel(null)],"
        " ms: [fmtMs(312), fmtMs(3210), fmtMs(45000), fmtMs(null)],"
        " fp: problemFingerprint({problem_type: 'knapsack', data: {items: []}, problem_text: 'x'}),"
        " fp2: problemFingerprint({problem_type: 'knapsack', data: {items: [1]}, problem_text: 'x'})}));"
    )
    out = _run_js(script)
    a = out["a"]
    assert out["bytes"] < 1000
    assert "assignments" not in json.dumps(a) and "domain" not in json.dumps(a)
    assert a["answerHash"] == out["b"]["answerHash"] and a["answerHash"]
    assert a["sense"] == "maximize" and a["problemType"] == "knapsack"
    assert (a["jobId"], a["n"], a["backend"], a["requested"], a["seed"], a["timeLimitS"]) == ("job_abc", 3, "exact", "auto", 42, 30)
    assert (a["objective"], a["feasible"], a["certificate"], a["wallMs"], a["nVars"]) == (1750.0, True, "optimal", 7, 13)
    assert (a["baselineObjective"], a["baselineMethod"], a["gap"], a["at"]) == (1700.0, "greedy", 50.0, "2026-09-23T10:00:00Z")
    # the QUBO path's own answer and the exact reference, for the comparison chart
    assert (a["solverObjective"], a["refObjective"], a["refMethod"]) == (1720.0, 1750.0, "knapsack_dp")
    assert out["fp"] != out["fp2"] and re.fullmatch(r"[0-9a-z]+", out["fp"])
    assert out["labels"] == ["Run 3 · Exact", "Run 3 · Automatic → Exact", "—"]
    assert out["ms"] == ["312 ms", "3.21 s", "45.0 s", "—"]


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_reference_line_puts_the_exact_reference_beside_the_qubo_path():
    """The one line under the headline figures: "Exact reference: <objective>
    (<method>, <time>) | QUBO path: <objective> (+x%)", in the problem's own
    sense, for every state the reference can be in.  A result stored before the
    server computed a reference reports neither field, and the line must not
    read that absence as "no feasible answer"."""
    proven = {"reference": {"method": "knapsack_dp", "status": "proven_optimal", "objective": 1033.0,
                            "bound": 1033.0, "time_s": 0.0004, "reason": None},
              "solver_objective": 952.0, "solver_gap_vs_exact_pct": 7.841239109390126}
    milp = {"reference": {"method": "tsp_mtz_milp", "status": "proven_optimal", "objective": 2819.0,
                          "bound": 2819.0, "time_s": 0.041, "reason": None},
            "solver_objective": 2819.0, "solver_gap_vs_exact_pct": 0.0}
    limited = {"reference": {"method": "milp", "status": "time_limit", "objective": 12700.0, "bound": 13012.5,
                             "time_s": 2.5, "reason": "HiGHS stopped at the time limit before proving optimality"},
               "solver_objective": 12690.0, "solver_gap_vs_exact_pct": 0.07874015748031496}
    skipped = {"reference": {"method": None, "status": "skipped", "objective": None, "bound": None,
                             "time_s": None, "reason": "no exact reference was run for this result"},
               "solver_objective": None, "solver_gap_vs_exact_pct": None}
    older = {"certificate": "heuristic", "baseline_method": "ratio_greedy", "baseline_objective": 1021.0,
             "gap_vs_baseline": 0.0, "gap_vs_baseline_pct": 0.0, "optimal_objective": None}
    script = (
        _extract_js(("isFiniteNum", "fmtNum", "fmtMs", "referenceLine"))
        + "\nconsole.log(JSON.stringify([" + ", ".join(
            "referenceLine(" + json.dumps(q) + ")" for q in (proven, milp, limited, skipped, older)) + ", referenceLine(null)]));"
    )
    assert _run_js(script) == [
        "Exact reference: 1033 (dynamic programming, < 1 ms) | QUBO path: 952 (+7.84%)",
        "Exact reference: 2819 (HiGHS MILP, 41 ms) | QUBO path: 2819 (0%)",
        "Exact reference: 12700 (HiGHS MILP, stopped at its time limit, 2.50 s), bound 13012.5 | QUBO path: 12690 (+0.08%)",
        "Exact reference: not run | QUBO path: no feasible answer",
        "Exact reference: not run (this result predates the exact reference)",
        "Exact reference: not run (this result predates the exact reference)",
    ]


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_the_run_chart_plots_only_the_qubo_paths_own_answer():
    """The chart and table call a value "QUBO path", so a classical answer the
    server returned instead never stands in for it: a reported null stays a gap,
    and a run recorded before solverObjective existed counts only when the
    solver's own feasible answer was the one returned."""
    runs = [
        {"sense": "maximize", "source": "exact_reference", "feasible": True, "objective": 1033.0, "solverObjective": 952.0},
        {"sense": "maximize", "source": "classical_baseline", "feasible": True, "objective": 1021.0, "solverObjective": None},
        {"sense": "maximize", "source": "solver", "feasible": True, "objective": 1000.0},
        {"sense": "maximize", "source": "repaired_solver", "feasible": True, "objective": 990.0},
        {"sense": "maximize", "source": "classical_baseline", "feasible": True, "objective": 1021.0},
        {"sense": "maximize", "source": "solver", "feasible": False, "objective": 2000.0},
    ]
    script = (
        _extract_js(("isFiniteNum", "runValue", "bestRunIndex"))
        + "\nconst runs = " + json.dumps(runs) + ";"
        "\nconsole.log(JSON.stringify({values: runs.map(runValue), best: bestRunIndex(runs),"
        " none: bestRunIndex([runs[1], runs[4]]), nil: runValue(null)}));"
    )
    assert _run_js(script) == {"values": [952.0, None, 1000.0, 990.0, None, None], "best": 2, "none": -1, "nil": None}


def test_result_view_knows_every_certificate_and_source():
    """Badges for the four certificate values, a label for the exact
    reference as a source, and no page text left claiming that a proven
    optimum needs 18 variables or fewer."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    badge = _extract_js(("qualityBadge",))
    for text in ("'Optimal (proven)'", "'Optimal (MILP solver proof)'", "'Bounded (within a proven gap)'",
                 "'Heuristic (no optimality bound)'"):
        assert text in badge, text
    assert "exact_reference: 'Exact classical reference'" in _extract_js(("sourceLabel",))
    assert 'id="res-reference"' in html and "setContent($('res-reference'), h('div', {class: 'muted'}, referenceLine(q)))" in html
    # the retired claims: a proof needed 18 variables or fewer, a baseline swap needed only "as good"
    for retired in ("A proven optimum is only available for models of 18 variables or fewer",
                    "so optimality can be proven by enumeration", "at least as good", "will be labelled "):
        assert retired not in html, retired
    assert html.index('id="res-stats"') < html.index('id="res-reference"') < html.index('id="res-compare"')


# ---------------------------------------------------------------------------
# honest attribution on the result panel
# ---------------------------------------------------------------------------

_ATTR_FUNCS = ("isFiniteNum", "fmtNum", "solverName", "answerProducer", "solverOwnText", "attributionLines")


def _attr_result(source, produced_by, objective, quality, backend="annealer"):
    return {"objective_value": objective, "solution": {"source": source, "produced_by": produced_by, "feasible": True},
            "quality": quality, "solver": {"backend": backend}}


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_the_result_panel_says_who_produced_the_answer_with_numbers():
    tsp = _attr_result("classical_baseline", "nearest-neighbour + 2-opt", 2819.0, {
        "baseline_method": "nearest_neighbour_2opt", "solver_objective": 3823.0, "solver_gap_vs_baseline": 1004.0,
        "solver_gap_vs_baseline_pct": 35.61546647747428, "solver_gap_vs_exact": 1004.0,
        "solver_gap_vs_exact_pct": 35.61546647747428})
    knapsack = _attr_result("exact_reference", "knapsack dynamic programming", 1033.0, {
        "baseline_method": "ratio_greedy", "reference": {"method": "knapsack_dp"}, "solver_objective": 952.0,
        "solver_gap_vs_exact": 81.0, "solver_gap_vs_exact_pct": 7.841239109390126})
    nothing = _attr_result("classical_baseline", "ratio greedy", 1021.0, {"solver_objective": None})
    own = _attr_result("solver", "annealer", 1000.0, {"solver_objective": 1000.0})
    repaired = _attr_result("repaired_solver", "tabu search + classical repair", 990.0, {"solver_objective": 990.0},
                            backend="tabu")
    stored_before = _attr_result("classical_baseline", None, 1021.0, {"baseline_method": "ratio_greedy"})
    cases = [tsp, knapsack, nothing, own, repaired, stored_before]
    script = (
        _RUN_STUB + _extract_js(_ATTR_FUNCS)
        + "\nconst cases = " + json.dumps(cases) + ";"
        "\nconsole.log(JSON.stringify(cases.map(r => ({lines: attributionLines(r), own: solverOwnText(r),"
        " producer: answerProducer(r)}))));"
    )
    out = _run_js(script)
    assert out[0]["lines"] == [
        "The answer shown (2819) was produced by the classical baseline (nearest-neighbour + 2-opt), not by the "
        "solver (Annealer).",
        "The solver's own best answer was 3823, 1004 (35.62 %) worse than the answer shown.",
    ]
    assert out[0]["producer"] == {"label": "nearest-neighbour + 2-opt", "kind": "classical baseline",
                                  "replaced": True, "source": "classical_baseline"}
    assert out[1]["lines"] == [
        "The answer shown (1033) was produced by the exact classical reference (knapsack dynamic programming), not "
        "by the solver (Annealer).",
        "The solver's own best answer was 952, 81 (7.84 %) worse than the answer shown.",
    ]
    assert out[2]["lines"][1] == "The solver found no feasible answer." and out[2]["own"] == "no feasible answer"
    assert out[3]["lines"] == ["The answer shown (1000) was produced by the solver (Annealer)."]
    assert out[3]["own"] == "1000 (the answer shown)" and out[3]["producer"]["replaced"] is False
    assert out[4]["lines"] == ["The answer shown (990) was produced by the solver (Tabu) and then repaired by a "
                               "classical step until every constraint held."]
    # a result stored before the server reported produced_by / solver_objective claims nothing it cannot show
    assert out[5]["lines"] == [
        "The answer shown (1021) was produced by the classical baseline (ratio greedy), not by the solver (Annealer).",
        "The solver's own answer is not reported (this result predates it).",
    ]
    assert out[5]["own"] == "not reported (this result predates it)"
    for row in out:
        assert not any("match" in line.lower() or "at least as good" in line for line in row["lines"])


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_a_schedule_with_conflicts_is_feasible_but_flagged_and_the_preview_badge_says_what_it_checks():
    sols = [
        ({"feasible": True, "domain": {"n_conflicts": 2}}, {"conflicts": 2}),
        ({"feasible": True, "domain": {"n_conflicts": 1}}, None),
        ({"feasible": True}, {"conflicts": 0}),
        ({"feasible": False, "violations": [{"label": "cap"}]}, {}),
    ]
    script = (
        _extract_js(("isFiniteNum", "feasText", "certText"))
        + "\nconst CERT_TITLE = " + json.dumps(
            re.search(r"const CERT_TITLE = '([^']*)';", INDEX_HTML.read_text(encoding="utf-8")).group(1)) + ";"
        + "\nconst sols = " + json.dumps(sols) + ";"
        "\nconsole.log(JSON.stringify({feas: sols.map(([s, k]) => feasText(s, k)),"
        " ok: certText({separation_certified: true}), bad: certText({separation_certified: false}), none: certText(null)}));"
    )
    out = _run_js(script)
    assert [(f["cls"], f["text"]) for f in out["feas"]] == [
        ("warn", "Feasible, but 2 conflicts"), ("warn", "Feasible, but 1 conflict"), ("ok", "Feasible"),
        ("bad", "Infeasible — 1 violation(s)")]
    assert "conflicts are penalties in the model, not constraints" in out["feas"][0]["title"]
    assert (out["ok"]["cls"], out["ok"]["text"]) == ("ok", "QUBO checked against the model")
    assert (out["bad"]["cls"], out["bad"]["text"]) == ("warn", "QUBO check incomplete") == (
        out["none"]["cls"], out["none"]["text"])
    assert out["ok"]["title"] == ("Checks that the compiled QUBO encodes the model shown here, with every penalty "
                                  "weight proven. It does not check that the model matches your problem text, or how "
                                  "good any answer is.")
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "Model certified" not in html and "Model valid, optimality not certified" not in html


def test_the_result_panel_puts_the_producer_beside_the_solver():
    body = _extract_js(("renderResult",))
    assert body.index("stat('Solver'") < body.index("stat('Answer produced by'") < body.index("stat('Solver\\'s own answer'")
    assert "feasBadge(sol, res.kpis)" in body and "feasBadge(sol)" not in body
    assert "attributionLines(res)" in body
    # the vague notes that carried no numbers are gone
    for retired in ("it scored strictly better than the solver", "found a better answer than the QUBO path",
                    "is a classical simulation of the quantum algorithms"):
        assert retired not in INDEX_HTML.read_text(encoding="utf-8"), retired


# ---------------------------------------------------------------------------
# honest attribution in the Solver comparison
# ---------------------------------------------------------------------------

_ROW_FUNCS = ("isFiniteNum", "fmtNum", "fmtMs", "solverName", "runLabel", "runValue", "bestRunIndex",
              "runReplaced", "runSourceText", "runRows")
REPLACED_RUN = {"n": 1, "backend": "annealer", "requested": "annealer", "sense": "minimize",
                "source": "classical_baseline", "producedBy": "nearest-neighbour + 2-opt", "feasible": True,
                "objective": 2819.0, "solverObjective": 3823.0, "ownGapPct": 35.61546647747428,
                "wallMs": 11665, "baselineMs": 12, "certificate": "optimal"}
OWN_RUN = {"n": 2, "backend": "annealer", "requested": "annealer", "sense": "minimize", "source": "solver",
           "producedBy": "annealer", "feasible": True, "objective": 2900.0, "solverObjective": 2900.0,
           "ownGapPct": None, "wallMs": 9000, "baselineMs": 12, "certificate": "heuristic"}


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_a_replaced_run_says_answer_from_classical_baseline_and_plots_the_solvers_own_answer():
    runs = [REPLACED_RUN, OWN_RUN]
    script = (
        _RUN_STUB + _extract_js(_ROW_FUNCS)
        + "\nconst runs = " + json.dumps(runs) + ";"
        "\nconsole.log(JSON.stringify({rows: runRows(runs, runValue), src: runs.map(runSourceText),"
        " rep: runs.map(runReplaced), none: runSourceText(null)}));"
    )
    out = _run_js(script)
    replaced, own = out["rows"]
    # the bar is the solver's own answer, never the classical answer that was returned
    assert replaced["value"] == 3823.0 and own["value"] == 2900.0
    assert out["src"][0] == "Answer from: classical baseline (nearest-neighbour + 2-opt) 2819"
    assert "Answer from: classical baseline (nearest-neighbour + 2-opt) 2819, which replaced the solver's answer" \
        in replaced["title"]
    assert "solver's own answer 3823 (35.62 % worse)" in replaced["title"]
    assert replaced["cls"] == "other replaced" and replaced["tag"] == "answer replaced"
    # the run whose own answer was returned is the best solver answer, and is not marked
    assert own["cls"] == "best" and own["tag"] is None and "Answer from: solver 2900" in own["title"]
    assert out["rep"] == [True, False] and out["none"] == "Answer from: not reported"


@pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")
def test_the_run_record_keeps_who_produced_the_answer():
    result = {
        "job_id": "job_x", "objective_value": 1033.0,
        "solution": {"feasible": True, "source": "exact_reference", "produced_by": "knapsack dynamic programming",
                     "violations": [], "assignments": {"x_0": 1}},
        "quality": {"certificate": "optimal", "baseline_objective": 1021.0, "solver_objective": 952.0,
                    "solver_gap_vs_exact_pct": 7.841239109390126, "solver_gap_vs_baseline_pct": 6.758080313418217,
                    "reference": {"method": "knapsack_dp", "objective": 1033.0}},
        "formulation": {"ir": {"original_sense": "maximize"}}, "solver": {"backend": "annealer", "params": {"seed": 42}},
    }
    script = (
        _RUN_STUB + _extract_js(_RUN_FUNCS)
        + "\nconsole.log(JSON.stringify(runSummary(" + json.dumps(result) + ", {jobId: 'job_x'}, 1)));"
    )
    run = _run_js(script)
    # the gap that applies to where the answer came from: the exact reference's here
    assert (run["source"], run["producedBy"], run["ownGapPct"]) == (
        "exact_reference", "knapsack dynamic programming", 7.841239109390126)
    assert len(json.dumps(run)) < 1000


def test_the_comparison_draws_both_lines_and_the_attribution_columns():
    overview = _extract_js(("renderRunsOverview",))
    assert "runRows(runs, runValue)" in overview and "'Solver\\'s own answer per run'" in overview
    assert "label: 'exact reference'" in overview and "label: 'classical baseline', dash: true" in overview
    table_js = _extract_js(("runsTable",))
    for column in ("label: 'Solver\\'s own answer'", "label: 'Answer from'", "label: 'Answer shown'"):
        assert column in table_js, column
    assert "pill('replaced', 'warn')" in table_js
    chart = _extract_js(("barChart",))
    assert "spec.refs" in chart and "ref.dash" in chart and "r.tag" in chart
    legend = _extract_js(("renderRunComparison",))
    assert "'Answer replaced by a classical method'" in legend
    assert "Every run is a classical simulation" not in INDEX_HTML.read_text(encoding="utf-8")
