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


def test_dashboard_is_self_contained_and_offline_only(client):
    html = client.get("/dashboard").text
    # one static file: no external scripts, stylesheets or fonts
    assert not re.search(r'<script[^>]+src=', html)
    assert not re.search(r'<link[^>]+rel="?stylesheet', html)
    assert "https://" not in re.sub(r"https://qopt\.dev/\S*", "", html).replace("https://localhost", "")
    # the page pins options.llm to "offline" on every request it builds
    assert "llm: 'offline'" in html
    assert html.count("'offline'") >= 3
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
    for key in ("minimize", "maximize"):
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
    from app.ir.sense import _MAXIMIZE_PATTERNS, _MINIMIZE_PATTERNS

    expected = {
        "minimize": [[p.pattern, w] for p, w in _MINIMIZE_PATTERNS],
        "maximize": [[p.pattern, w] for p, w in _MAXIMIZE_PATTERNS],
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
        scores = {}
        for key, rows in js.items():
            scores[key] = sum(
                w * len(re.findall(src, text, re.I)) for src, w in rows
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
