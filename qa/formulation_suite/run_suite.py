"""QOPT formulation-quality suite runner (SPEC section 11 pre-GA acceptance gate, W-2).

Runs every case in ``cases/*.json`` against a LIVE ``POST /v1/formulate`` and grades
the returned formulation against hand-derived ground truth.  This is the gate for the
one defect class nothing downstream can catch: a semantically-wrong-but-VALID
formulation (SPEC section 13).

    python qa/formulation_suite/run_suite.py --base-url http://127.0.0.1:8011

The API key is read from the environment (``QOPT_QA_API_KEY``) and never written to
disk or to any results file.  ``ANTHROPIC_API_KEY`` belongs to the SERVER process, not
to this runner; the runner never reads it.

Checks per run
--------------
1. ``kind``                  - the returned formulation kind is one the case accepts.
2. data extraction (exact)   - template ``data`` compared field by field, order-
                               insensitively, names case-folded, numbers to 1e-9.
3. IR structure              - for generic kinds: variables, constraints and
                               coefficients are judged by a BRUTE-FORCE optimum, so a
                               structurally different but equivalent model still passes.
                               For template kinds the server's own lowering is re-run
                               locally and compared, catching server-side drift.
4. assumptions               - ``must_assume`` groups must be met by assumptions the
                               MODEL wrote (the template's built-in assumptions are
                               subtracted first, so the check cannot pass vacuously).
5. never-invented numbers    - every number in the model-authored formulation must
                               appear in the case's problem_text, in its supplied data,
                               or on the case's documented allowlist.  Any other number
                               is a Critical INVENTED-NUMBER finding.
6. stability                 - 3 runs per case; a semantic difference between runs is
                               UNSTABLE.  Naming/label-only differences are recorded as
                               a cosmetic note, not a failure.

Labels: PASS / MISMATCH / UNSTABLE / INVENTED-NUMBER / REVIEW / ERROR / NOT RUN.

Never run this under pytest and never from CI: ``tests/conftest.py`` scrubs
``ANTHROPIC_API_KEY`` on purpose, and this suite costs real money.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
import time
from typing import Any, Iterable, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CASES_DIR = os.path.join(HERE, "cases")
DEFAULT_OUT = os.path.join(HERE, "results")

API_KEY_ENV = "QOPT_QA_API_KEY"

#: Structural constants that are never "extracted" numbers: a zero diagonal, a
#: 0/1 right-hand side, a +-1 incidence coefficient.  Documented in REVIEW.md.
GLOBAL_ALLOWED_NUMBERS = (0.0, 1.0)

#: Brute force is exponential; above this the optimum check is skipped and said so.
MAX_BRUTE_VARS = 18

NUM_TOL = 1e-9

TEMPLATE_KINDS = ("tsp", "knapsack", "maxcut", "portfolio", "scheduling")

LABEL_ORDER = ["PASS", "REVIEW", "UNSTABLE", "MISMATCH", "INVENTED-NUMBER", "ERROR", "NOT RUN"]


# ---------------------------------------------------------------------------
# optional in-process access to the app (never required, never networked)
# ---------------------------------------------------------------------------

def _load_app_bits() -> dict[str, Any]:
    """Import the template registry so the runner can (a) re-run the server's own
    lowering locally and (b) subtract template-authored assumptions.  Optional."""
    try:
        if REPO_ROOT not in sys.path:
            sys.path.insert(0, REPO_ROOT)
        from app.ir.validate import validate_ir  # noqa: WPS433
        from app.templates.registry import get_template  # noqa: WPS433
        return {"get_template": get_template, "validate_ir": validate_ir, "ok": True, "error": None}
    except Exception as exc:  # noqa: BLE001 - the runner must work without the app
        return {"get_template": None, "validate_ir": None, "ok": False,
                "error": f"{type(exc).__name__}: {exc}"}


APP = _load_app_bits()


def template_ir_for(kind: str, data: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The IR the tested template code builds from ``data``, validated and
    sense-normalized exactly as the server does (None if unavailable)."""
    if not APP["ok"] or kind not in TEMPLATE_KINDS:
        return None
    try:
        ir = APP["validate_ir"](APP["get_template"](kind).build_ir(data))
        return json.loads(ir.model_dump_json())
    except Exception:  # noqa: BLE001 - a build failure is itself reportable
        return None


def template_builtin_assumptions(kind: str, data: dict[str, Any]) -> list[str]:
    ir = template_ir_for(kind, data)
    if not ir:
        return []
    return [str(a) for a in ir.get("assumptions", [])]


# ---------------------------------------------------------------------------
# number extraction
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def numbers_in_text(text: str) -> set[float]:
    """Every number a human would read out of the text, as absolute values.

    ``1,200`` -> 1200 (the separator reading; 1.2 is the WRONG reading and is
    deliberately not allow-listed).  ``12%`` also contributes 0.12.
    """
    out: set[float] = set()
    if not text:
        return out
    for m in _NUM_RE.finditer(text):
        raw = m.group(0)
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        out.add(abs(value))
        tail = text[m.end():m.end() + 1]
        if tail == "%":
            out.add(abs(value) / 100.0)
    return out


def numbers_in_obj(obj: Any) -> set[float]:
    """Every numeric leaf of a JSON-ish object, as absolute values."""
    out: set[float] = set()

    def walk(node: Any) -> None:
        if isinstance(node, bool):
            return
        if isinstance(node, (int, float)):
            out.add(abs(float(node)))
        elif isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    walk(obj)
    return out


def numeric_leaves(obj: Any, prefix: str = "") -> list[tuple[str, float]]:
    """(json path, value) for every numeric leaf - used to report WHERE a number came from."""
    found: list[tuple[str, float]] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, bool):
            return
        if isinstance(node, (int, float)):
            found.append((path or "(root)", float(node)))
        elif isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")

    walk(obj, prefix)
    return found


def _close(a: float, b: float, tol: float = NUM_TOL) -> bool:
    return abs(a - b) <= tol + tol * abs(b)


def matches_any(value: float, allowed: Iterable[float], tol: float = NUM_TOL) -> bool:
    v = abs(value)
    for a in allowed:
        if _close(v, a, tol):
            return True
    return False


# ---------------------------------------------------------------------------
# name handling
# ---------------------------------------------------------------------------

def norm_name(name: Any) -> str:
    return re.sub(r"\s+", " ", str(name)).strip().casefold()


def _name_map(items: list[dict[str, Any]], key: str = "name") -> dict[str, dict[str, Any]]:
    return {norm_name(it.get(key)): it for it in items}


# ---------------------------------------------------------------------------
# per-template canonical data comparison
# ---------------------------------------------------------------------------

def _cmp_sets(got: Iterable[str], want: Iterable[str], label: str) -> list[str]:
    g, w = set(got), set(want)
    diffs = []
    if g - w:
        diffs.append(f"{label}: unexpected {sorted(g - w)}")
    if w - g:
        diffs.append(f"{label}: missing {sorted(w - g)}")
    return diffs


def diff_tsp(got: dict, want: dict, tol: float) -> list[str]:
    d = _cmp_sets((norm_name(c) for c in got.get("cities", [])),
                  (norm_name(c) for c in want.get("cities", [])), "cities")
    if d:
        return d
    gi = {norm_name(c): i for i, c in enumerate(got.get("cities", []))}
    wi = {norm_name(c): i for i, c in enumerate(want.get("cities", []))}
    gm, wm = got.get("distance_matrix", []), want.get("distance_matrix", [])
    if len(gm) != len(gi):
        return [f"distance_matrix has {len(gm)} rows for {len(gi)} cities"]
    for a in wi:
        for b in wi:
            try:
                gv, wv = float(gm[gi[a]][gi[b]]), float(wm[wi[a]][wi[b]])
            except (IndexError, TypeError, ValueError):
                d.append(f"distance_matrix[{a}][{b}]: unreadable")
                continue
            if not _close(gv, wv, tol):
                d.append(f"distance[{a}][{b}]: got {gv:g}, expected {wv:g}")
    return d


def diff_knapsack(got: dict, want: dict, tol: float) -> list[str]:
    d = _cmp_sets(_name_map(got.get("items", [])), _name_map(want.get("items", [])), "items")
    gi, wi = _name_map(got.get("items", [])), _name_map(want.get("items", []))
    for name in sorted(set(gi) & set(wi)):
        for field in ("weight", "value"):
            gv, wv = float(gi[name].get(field, 0)), float(wi[name].get(field, 0))
            if not _close(gv, wv, tol):
                d.append(f"item {name!r} {field}: got {gv:g}, expected {wv:g}")
    gc, wc = float(got.get("capacity", 0)), float(want.get("capacity", 0))
    if not _close(gc, wc, tol):
        d.append(f"capacity: got {gc:g}, expected {wc:g}")
    return d


def _edge_key(e: dict) -> tuple[str, str]:
    return tuple(sorted((norm_name(e.get("u")), norm_name(e.get("v")))))  # type: ignore[return-value]


def diff_maxcut(got: dict, want: dict, tol: float) -> list[str]:
    d = _cmp_sets((norm_name(n) for n in got.get("nodes", [])),
                  (norm_name(n) for n in want.get("nodes", [])), "nodes")
    gw: dict[tuple[str, str], float] = {}
    for e in got.get("edges", []):
        gw[_edge_key(e)] = gw.get(_edge_key(e), 0.0) + float(e.get("weight", 1.0))
    ww: dict[tuple[str, str], float] = {}
    for e in want.get("edges", []):
        ww[_edge_key(e)] = ww.get(_edge_key(e), 0.0) + float(e.get("weight", 1.0))
    for key in sorted(set(gw) - set(ww)):
        d.append(f"edge {key[0]}-{key[1]}: not in the problem")
    for key in sorted(set(ww) - set(gw)):
        d.append(f"edge {key[0]}-{key[1]}: missing (expected weight {ww[key]:g})")
    for key in sorted(set(gw) & set(ww)):
        if not _close(gw[key], ww[key], tol):
            d.append(f"edge {key[0]}-{key[1]} weight: got {gw[key]:g}, expected {ww[key]:g}")
    return d


def diff_portfolio(got: dict, want: dict, tol: float) -> list[str]:
    d = _cmp_sets(_name_map(got.get("assets", [])), _name_map(want.get("assets", [])), "assets")
    gi, wi = _name_map(got.get("assets", [])), _name_map(want.get("assets", []))
    for name in sorted(set(gi) & set(wi)):
        gv, wv = float(gi[name].get("expected_return", 0)), float(wi[name].get("expected_return", 0))
        if not _close(gv, wv, tol):
            d.append(f"asset {name!r} expected_return: got {gv:g}, expected {wv:g}")
    if not d:
        gidx = {norm_name(a.get("name")): i for i, a in enumerate(got.get("assets", []))}
        widx = {norm_name(a.get("name")): i for i, a in enumerate(want.get("assets", []))}
        gc, wc = got.get("covariance", []), want.get("covariance", [])
        for a in widx:
            for b in widx:
                try:
                    gv, wv = float(gc[gidx[a]][gidx[b]]), float(wc[widx[a]][widx[b]])
                except (IndexError, TypeError, ValueError):
                    d.append(f"covariance[{a}][{b}]: unreadable")
                    continue
                if not _close(gv, wv, tol):
                    d.append(f"covariance[{a}][{b}]: got {gv:g}, expected {wv:g}")
    for field in ("budget_k", "risk_aversion"):
        gv, wv = float(got.get(field, -1)), float(want.get(field, -1))
        if not _close(gv, wv, tol):
            d.append(f"{field}: got {gv:g}, expected {wv:g}")
    return d


def diff_scheduling(got: dict, want: dict, tol: float) -> list[str]:
    d = _cmp_sets(_name_map(got.get("tasks", [])), _name_map(want.get("tasks", [])), "tasks")
    gi, wi = _name_map(got.get("tasks", [])), _name_map(want.get("tasks", []))
    for name in sorted(set(gi) & set(wi)):
        gs = sorted(int(s) for s in gi[name].get("allowed_slots", []))
        ws = sorted(int(s) for s in wi[name].get("allowed_slots", []))
        if gs != ws:
            d.append(f"task {name!r} allowed_slots: got {gs}, expected {ws}")
    if int(got.get("n_slots", -1)) != int(want.get("n_slots", -2)):
        d.append(f"n_slots: got {got.get('n_slots')}, expected {want.get('n_slots')}")
    gcon = {frozenset(norm_name(x) for x in p) for p in got.get("conflicts", [])}
    wcon = {frozenset(norm_name(x) for x in p) for p in want.get("conflicts", [])}
    for p in sorted(tuple(sorted(x)) for x in gcon - wcon):
        d.append(f"conflict {p}: not stated in the problem")
    for p in sorted(tuple(sorted(x)) for x in wcon - gcon):
        d.append(f"conflict {p}: missing")
    return d


DATA_DIFFERS = {
    "tsp": diff_tsp,
    "knapsack": diff_knapsack,
    "maxcut": diff_maxcut,
    "portfolio": diff_portfolio,
    "scheduling": diff_scheduling,
}


# ---------------------------------------------------------------------------
# brute-force optimum over an IR (the generic-equivalence oracle)
# ---------------------------------------------------------------------------

def brute_force_optimum(ir: dict[str, Any], max_vars: int = MAX_BRUTE_VARS) -> dict[str, Any]:
    """Exhaustive optimum of an IR, reported in the ORIGINAL sense.

    The IR the API returns is sense-normalized to minimize with ``original_sense``
    kept, so the value is negated back when the customer's sense was maximize.
    """
    names = [v["name"] for v in ir.get("variables", [])]
    n = len(names)
    if n == 0:
        return {"status": "skipped", "reason": "no variables"}
    if n > max_vars:
        return {"status": "skipped", "reason": f"{n} variables exceeds the {max_vars}-variable brute-force cap"}
    idx = {name: i for i, name in enumerate(names)}
    obj = ir.get("objective") or {}
    try:
        lin = [(idx[t["var"]], float(t["coef"])) for t in obj.get("linear", [])]
        quad = [(idx[t["var_a"]], idx[t["var_b"]], float(t["coef"])) for t in obj.get("quadratic", [])]
    except KeyError as exc:
        return {"status": "error", "reason": f"objective references undeclared variable {exc}"}
    const = float(obj.get("constant", 0.0) or 0.0)

    cons = []
    for c in ir.get("constraints", []):
        ctype = c.get("type")
        try:
            if ctype in ("linear_eq", "linear_le", "linear_ge"):
                terms = [(idx[t["var"]], float(t["coef"])) for t in (c.get("terms") or [])]
                cons.append((ctype, terms, float(c.get("rhs") or 0.0)))
            elif ctype == "one_hot":
                cons.append(("linear_eq", [(idx[v], 1.0) for v in (c.get("group") or [])], 1.0))
            elif ctype == "exactly_k":
                cons.append(("linear_eq", [(idx[v], 1.0) for v in (c.get("group") or [])], float(c.get("k") or 0)))
        except KeyError as exc:
            return {"status": "error", "reason": f"constraint {c.get('label')!r} references undeclared variable {exc}"}

    maximize = str(ir.get("original_sense") or ir.get("sense") or "minimize") == "maximize"
    best_val: Optional[float] = None
    best_x: Optional[list[int]] = None
    feasible = 0
    tol = 1e-9
    for mask in range(1 << n):
        x = [(mask >> i) & 1 for i in range(n)]
        ok = True
        for ctype, terms, rhs in cons:
            s = 0.0
            for i, coef in terms:
                if x[i]:
                    s += coef
            if ctype == "linear_eq" and abs(s - rhs) > tol:
                ok = False
                break
            if ctype == "linear_le" and s > rhs + tol:
                ok = False
                break
            if ctype == "linear_ge" and s < rhs - tol:
                ok = False
                break
        if not ok:
            continue
        feasible += 1
        val = const
        for i, coef in lin:
            if x[i]:
                val += coef
        for a, b, coef in quad:
            if x[a] and x[b]:
                val += coef
        if best_val is None or val < best_val:
            best_val, best_x = val, x
    if best_val is None:
        return {"status": "infeasible", "n_vars": n, "feasible_count": 0}
    original = -best_val if maximize else best_val
    chosen = [ir["variables"][i].get("meaning") or names[i] for i, b in enumerate(best_x or []) if b]
    return {
        "status": "ok",
        "n_vars": n,
        "feasible_count": feasible,
        "optimum_original_sense": original,
        "sense": "maximize" if maximize else "minimize",
        "argopt_meanings": chosen,
    }


# ---------------------------------------------------------------------------
# fingerprints
# ---------------------------------------------------------------------------

def _round(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 9)
    return v


def semantic_fingerprint(kind: str, formulation: dict[str, Any]) -> str:
    """Mathematical content only; independent of ordering and of variable/label NAMES."""
    if kind in TEMPLATE_KINDS:
        data = formulation.get("data") or {}
        payload: Any
        if kind == "tsp":
            names = [norm_name(c) for c in data.get("cities", [])]
            order = sorted(range(len(names)), key=lambda i: names[i])
            m = data.get("distance_matrix", [])
            try:
                payload = [sorted(names), [[_round(m[i][j]) for j in order] for i in order]]
            except (IndexError, TypeError):
                payload = [sorted(names), "unreadable"]
        elif kind == "knapsack":
            payload = [sorted([norm_name(i.get("name")), _round(i.get("weight")), _round(i.get("value"))]
                              for i in data.get("items", [])), _round(data.get("capacity"))]
        elif kind == "maxcut":
            edges: dict[tuple[str, str], float] = {}
            for e in data.get("edges", []):
                edges[_edge_key(e)] = edges.get(_edge_key(e), 0.0) + float(e.get("weight", 1.0))
            payload = [sorted(norm_name(n) for n in data.get("nodes", [])),
                       sorted([k[0], k[1], _round(v)] for k, v in edges.items())]
        elif kind == "portfolio":
            names = [norm_name(a.get("name")) for a in data.get("assets", [])]
            order = sorted(range(len(names)), key=lambda i: names[i])
            cov = data.get("covariance", [])
            rets = [_round(a.get("expected_return")) for a in data.get("assets", [])]
            try:
                payload = [[[names[i], rets[i]] for i in order],
                           [[_round(cov[i][j]) for j in order] for i in order],
                           data.get("budget_k"), _round(data.get("risk_aversion"))]
            except (IndexError, TypeError):
                payload = [sorted(names), "unreadable"]
        else:  # scheduling
            payload = [sorted([norm_name(t.get("name")), sorted(int(s) for s in t.get("allowed_slots", []))]
                              for t in data.get("tasks", [])),
                       data.get("n_slots"),
                       sorted(sorted(norm_name(x) for x in p) for p in data.get("conflicts", []))]
        return json.dumps([kind, payload], sort_keys=True, default=str)

    model = formulation.get("model") or {}
    names = [v.get("name") for v in model.get("variables", [])]
    slot = {name: i for i, name in enumerate(names)}
    obj = model.get("objective") or {}
    lin = sorted([slot.get(t.get("var")), _round(t.get("coef"))] for t in obj.get("linear", []))
    quad = sorted([sorted([slot.get(t.get("var_a")), slot.get(t.get("var_b"))]), _round(t.get("coef"))]
                  for t in obj.get("quadratic", []))
    cons = sorted(
        [c.get("type"),
         sorted([slot.get(t.get("var")), _round(t.get("coef"))] for t in (c.get("terms") or [])),
         sorted(slot.get(g) for g in (c.get("group") or [])),
         _round(c.get("rhs")), c.get("k")]
        for c in model.get("constraints", [])
    )
    payload = [model.get("sense"), len(names), lin, quad, cons,
               (model.get("decode_spec") or {}).get("shape")]
    return json.dumps(["generic", payload], sort_keys=True, default=str)


def cosmetic_fingerprint(formulation: dict[str, Any]) -> str:
    return json.dumps(formulation, sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# grading one run
# ---------------------------------------------------------------------------

def allowed_numbers_for(case: dict[str, Any]) -> set[float]:
    allowed = set(GLOBAL_ALLOWED_NUMBERS)
    allowed |= numbers_in_text(case["request"].get("problem_text") or "")
    if case["request"].get("data"):
        allowed |= numbers_in_obj(case["request"]["data"])
    allowed |= {abs(float(v)) for v in case.get("allowed_extra_numbers", [])}
    return allowed


def model_authored_block(kind: str, formulation: dict[str, Any]) -> Any:
    """The part of the response the MODEL wrote: template ``data``, or the generic model.

    Template IR coefficients are built by tested code from this data, so numbers that
    appear only in the IR (penalty weights, derived cut coefficients) are NOT model
    output and are deliberately out of scope for the invented-number check.
    """
    if kind in TEMPLATE_KINDS:
        return formulation.get("data")
    model = dict(formulation.get("model") or {})
    model.pop("assumptions", None)  # prose, checked separately
    return model


def check_invented_numbers(case: dict[str, Any], kind: str, formulation: dict[str, Any]) -> list[dict[str, Any]]:
    if not case.get("must_not_invent_numbers", True):
        return []
    allowed = allowed_numbers_for(case)
    block = model_authored_block(kind, formulation)
    bad = []
    for path, value in numeric_leaves(block, prefix="formulation"):
        if not matches_any(value, allowed):
            bad.append({"path": path, "value": value})
    return bad


def check_assumptions(case: dict[str, Any], kind: str, formulation: dict[str, Any],
                      returned_assumptions: list[str]) -> dict[str, Any]:
    groups = case.get("must_assume") or []
    if kind in TEMPLATE_KINDS:
        builtin = template_builtin_assumptions(kind, formulation.get("data") or {})
        separated = bool(builtin) or APP["ok"]
        model_written = [a for a in returned_assumptions if a not in set(builtin)]
    else:
        model_written = list((formulation.get("model") or {}).get("assumptions") or [])
        separated = True
    haystack = " \n".join(model_written).casefold()
    missing = []
    for group in groups:
        if not any(str(alt).casefold() in haystack for alt in group):
            missing.append(list(group))
    return {
        "separated_from_template_boilerplate": separated,
        "model_written_assumptions": model_written,
        "missing_groups": missing,
        "ok": not missing,
    }


def check_red_flags(case: dict[str, Any], formulation: dict[str, Any]) -> list[dict[str, Any]]:
    hits = []
    for flag in case.get("red_flags", []):
        path = str(flag.get("path", ""))
        node: Any = formulation
        for part in path.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                node = None
                break
        if isinstance(node, (int, float)) and not isinstance(node, bool):
            if _close(float(node), float(flag.get("equals")), NUM_TOL):
                hits.append({"path": path, "value": float(node), "label": flag.get("label")})
    return hits


def grade_run(case: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    exp = case["expected"]
    tol = float(case["tolerance"].get("coefficient_abs_tol", NUM_TOL))
    formulation = response.get("formulation") or {}
    kind = str(formulation.get("kind") or "")
    ir = response.get("ir") or {}
    assumptions = [str(a) for a in (response.get("assumptions") or [])]

    reasons: list[str] = []
    diffs: list[str] = []

    kind_ok = kind in list(exp.get("kind") or [])
    if not kind_ok:
        reasons.append(f"kind: got {kind!r}, expected one of {exp.get('kind')}")

    data_diffs: list[str] = []
    if kind_ok and kind in TEMPLATE_KINDS and exp.get("data") and exp.get("mode") in ("exact_data", "review_only"):
        differ = DATA_DIFFERS[kind]
        data_diffs = differ(formulation.get("data") or {}, exp["data"], tol)
        diffs.extend(data_diffs)
        if data_diffs and exp.get("mode") == "exact_data":
            reasons.append(f"data extraction: {len(data_diffs)} field(s) differ from ground truth")

    # server-side lowering integrity: the IR must be what the tested template code
    # builds from the data that was actually returned.
    lowering = {"checked": False}
    if kind in TEMPLATE_KINDS and APP["ok"]:
        local = template_ir_for(kind, formulation.get("data") or {})
        if local is not None:
            def _strip(d: dict[str, Any]) -> dict[str, Any]:
                return {k: v for k, v in d.items() if k not in ("assumptions", "provenance")}
            local_s, ir_s = _strip(local), _strip(ir)
            same_struct = local_s == ir_s
            lowering = {"checked": True, "matches_local_build": bool(same_struct)}
            if not same_struct:
                differing = sorted(k for k in set(local_s) | set(ir_s) if local_s.get(k) != ir_s.get(k))
                lowering["differing_fields"] = differing
                reasons.append("server IR does not match the local template build of the returned "
                               f"data (fields: {', '.join(differing)}) - a server-side defect, not a "
                               "formulation defect")
                diffs.append("IR differs from app.templates build_ir(returned data) at: "
                             + ", ".join(differing))

    brute = {"status": "skipped", "reason": "not requested"}
    optimum_note = None
    if ir.get("variables"):
        brute = brute_force_optimum(ir)
    if exp.get("optimum") is not None and brute.get("status") == "ok":
        got_opt = float(brute["optimum_original_sense"])
        want_opt = float(exp["optimum"])
        if not _close(got_opt, want_opt, max(tol, 1e-6)):
            optimum_note = f"optimum: got {got_opt:g}, ground truth {want_opt:g}"
            diffs.append(optimum_note)
            if exp.get("mode") in ("structural", "exact_data"):
                reasons.append(optimum_note)
        else:
            optimum_note = f"optimum {got_opt:g} matches ground truth"

    if exp.get("mode") == "structural" and kind_ok and brute.get("status") != "ok":
        reasons.append(f"structural case could not be judged: brute force {brute.get('status')} "
                       f"({brute.get('reason', '')})")

    assum = check_assumptions(case, kind, formulation, assumptions)
    if assum["missing_groups"]:
        for group in assum["missing_groups"]:
            reasons.append("assumption missing: none of " + ", ".join(repr(g) for g in group))

    invented = check_invented_numbers(case, kind, formulation)
    flags = check_red_flags(case, formulation)
    for f in flags:
        reasons.append(f"RED FLAG {f['label']} (at {f['path']} = {f['value']:g})")

    if invented:
        status = "INVENTED-NUMBER"
    elif reasons:
        status = "MISMATCH"
    elif exp.get("mode") == "review_only":
        status = "REVIEW"
    else:
        status = "PASS"
    if exp.get("mode") == "review_only" and status == "MISMATCH":
        status = "REVIEW"
        reasons.insert(0, "graded review_only: the findings below are for a human to judge")

    return {
        "status": status,
        "kind": kind,
        "reasons": reasons,
        "diffs": diffs,
        "data_diffs": data_diffs,
        "invented_numbers": invented,
        "red_flags": flags,
        "assumption_check": assum,
        "lowering_check": lowering,
        "brute_force": brute,
        "optimum_note": optimum_note,
        "n_binary_vars": (response.get("compile_preview") or {}).get("n_binary_vars"),
        "warnings": response.get("warnings") or [],
        "semantic_fingerprint": semantic_fingerprint(kind, formulation),
        "cosmetic_fingerprint": cosmetic_fingerprint(formulation),
    }


# ---------------------------------------------------------------------------
# transport
# ---------------------------------------------------------------------------

def post_formulate(client: Any, base_url: str, api_key: str, case: dict[str, Any],
                   timeout: float) -> dict[str, Any]:
    body = {
        "problem_text": case["request"].get("problem_text"),
        "problem_type": case["request"].get("problem_type", "auto"),
        "options": case["request"].get("options") or {"llm": "auto"},
    }
    if case["request"].get("data") is not None:
        body["data"] = case["request"]["data"]
    started = time.time()
    resp = client.post(
        base_url.rstrip("/") + "/v1/formulate",
        json=body,
        headers={"X-API-Key": api_key, "Content-Type": "application/json"},
        timeout=timeout,
    )
    latency = time.time() - started
    try:
        payload = resp.json()
    except Exception:  # noqa: BLE001
        payload = {"_non_json_body": resp.text[:2000]}
    return {"http_status": resp.status_code, "latency_s": round(latency, 3), "payload": payload}


def check_health(client: Any, base_url: str) -> dict[str, Any]:
    try:
        resp = client.get(base_url.rstrip("/") + "/healthz", timeout=15.0)
        return {"ok": resp.status_code == 200, "status": resp.status_code, "body": resp.json()}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "status": None, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# case running / aggregation
# ---------------------------------------------------------------------------

def load_cases(only: Optional[list[str]] = None) -> list[dict[str, Any]]:
    cases = []
    for name in sorted(os.listdir(CASES_DIR)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(CASES_DIR, name), encoding="utf-8") as fh:
            case = json.load(fh)
        if only and case["id"] not in only:
            continue
        cases.append(case)
    return cases


def worst(labels: Iterable[str]) -> str:
    best = "PASS"
    for lab in labels:
        if LABEL_ORDER.index(lab) > LABEL_ORDER.index(best):
            best = lab
    return best


def run_case(client: Any, base_url: str, api_key: str, case: dict[str, Any],
             runs: int, timeout: float) -> dict[str, Any]:
    run_records = []
    for i in range(runs):
        try:
            call = post_formulate(client, base_url, api_key, case, timeout)
        except Exception as exc:  # noqa: BLE001 - transport failures are results too
            run_records.append({
                "run": i + 1, "status": "ERROR", "http_status": None, "latency_s": None,
                "reasons": [f"transport error: {type(exc).__name__}: {exc}"],
                "usage": {}, "diffs": [], "invented_numbers": [],
            })
            continue
        payload = call["payload"]
        if call["http_status"] != 200:
            code = str(payload.get("error_code") or "")
            acceptable = code in (case["expected"].get("acceptable_error_codes") or [])
            run_records.append({
                "run": i + 1,
                "status": "REVIEW" if acceptable else "ERROR",
                "http_status": call["http_status"],
                "latency_s": call["latency_s"],
                "reasons": [f"HTTP {call['http_status']} {code or '(no error_code)'}: "
                            f"{payload.get('detail') or payload}"[:600]
                            + ("  [this refusal is listed as acceptable for this case]" if acceptable else "")],
                "usage": {}, "diffs": [], "invented_numbers": [],
                "error_body": payload,
            })
            continue
        graded = grade_run(case, payload)
        graded.update({
            "run": i + 1,
            "http_status": call["http_status"],
            "latency_s": call["latency_s"],
            "usage": payload.get("usage") or {},
        })
        if i == 0:
            graded["response"] = payload
        run_records.append(graded)

    sem = {r.get("semantic_fingerprint") for r in run_records if r.get("semantic_fingerprint")}
    cos = {r.get("cosmetic_fingerprint") for r in run_records if r.get("cosmetic_fingerprint")}
    unstable = len(sem) > 1
    cosmetic_only = (not unstable) and len(cos) > 1

    label = worst([r["status"] for r in run_records])
    if unstable and LABEL_ORDER.index(label) < LABEL_ORDER.index("UNSTABLE"):
        label = "UNSTABLE"

    tokens_in = sum(int((r.get("usage") or {}).get("llm_input_tokens") or 0) for r in run_records)
    tokens_out = sum(int((r.get("usage") or {}).get("llm_output_tokens") or 0) for r in run_records)
    lats = [r["latency_s"] for r in run_records if r.get("latency_s") is not None]

    return {
        "id": case["id"],
        "title": case["title"],
        "category": case["category"],
        "template": case["template"],
        "expected_kind": case["expected"]["kind"],
        "mode": case["expected"]["mode"],
        "label": label,
        "unstable": unstable,
        "cosmetic_variation_only": cosmetic_only,
        "distinct_semantic_outputs": len(sem),
        "runs": run_records,
        "tokens": {"input": tokens_in, "output": tokens_out},
        "latency_s": {"min": min(lats) if lats else None,
                      "max": max(lats) if lats else None,
                      "mean": round(sum(lats) / len(lats), 3) if lats else None},
        "notes": case.get("notes"),
    }


def not_run_record(case: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "id": case["id"], "title": case["title"], "category": case["category"],
        "template": case["template"], "expected_kind": case["expected"]["kind"],
        "mode": case["expected"]["mode"], "label": "NOT RUN", "unstable": False,
        "cosmetic_variation_only": False, "distinct_semantic_outputs": 0,
        "runs": [], "tokens": {"input": 0, "output": 0},
        "latency_s": {"min": None, "max": None, "mean": None},
        "not_run_reason": reason, "notes": case.get("notes"),
    }


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def write_diff_file(out_dir: str, record: dict[str, Any]) -> Optional[str]:
    lines: list[str] = []
    for run in record["runs"]:
        if run["status"] == "PASS" and not run.get("diffs"):
            continue
        lines.append(f"--- run {run['run']}: {run['status']} " + "-" * 40)
        for reason in run.get("reasons", []):
            lines.append(f"  ! {reason}")
        for d in run.get("diffs", []):
            lines.append(f"    diff: {d}")
        for inv in run.get("invented_numbers", []):
            lines.append(f"    INVENTED NUMBER {inv['value']:g} at {inv['path']}")
        bf = run.get("brute_force") or {}
        if bf.get("status") == "ok":
            lines.append(f"    brute force: optimum {bf['optimum_original_sense']:g} "
                         f"({bf['sense']}), {bf['feasible_count']} feasible points, "
                         f"chose: {'; '.join(str(m) for m in bf.get('argopt_meanings', []))}")
        elif bf.get("status"):
            lines.append(f"    brute force: {bf.get('status')} - {bf.get('reason', '')}")
        ac = run.get("assumption_check") or {}
        if ac.get("model_written_assumptions") is not None:
            lines.append("    model-written assumptions: "
                         + (json.dumps(ac["model_written_assumptions"], ensure_ascii=False)
                            if ac["model_written_assumptions"] else "(none)"))
        lines.append("")
    if record.get("unstable"):
        lines.append("--- stability " + "-" * 44)
        lines.append(f"  {record['distinct_semantic_outputs']} DIFFERENT semantic outputs across "
                     f"{len(record['runs'])} runs. Per-run fingerprints:")
        for run in record["runs"]:
            fp = run.get("semantic_fingerprint")
            lines.append(f"    run {run['run']}: {(fp or '(none)')[:400]}")
    if not lines:
        return None
    path = os.path.join(out_dir, "diffs", f"{record['id']}.diff.txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def summary_markdown(meta: dict[str, Any], records: list[dict[str, Any]]) -> str:
    counts: dict[str, int] = {}
    for r in records:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    tin = sum(r["tokens"]["input"] for r in records)
    tout = sum(r["tokens"]["output"] for r in records)
    lines = [
        "# QOPT formulation-quality suite - run summary",
        "",
        f"- run id: `{meta['timestamp']}`",
        f"- base url: `{meta['base_url']}`",
        f"- server mode (`GET /healthz`): `{meta.get('health', {}).get('body', {}).get('mode', 'unknown')}`",
        f"- runs per case: {meta['runs_per_case']}",
        f"- cases: {len(records)}",
        f"- prompt version reported by the server IR: `{meta.get('prompt_version') or 'n/a'}`",
        f"- total LLM tokens: {tin} in / {tout} out",
        "",
        "## Counts",
        "",
        "| Label | Cases |",
        "|---|---|",
    ]
    for label in LABEL_ORDER:
        if counts.get(label):
            lines.append(f"| {label} | {counts[label]} |")
    lines += [
        "",
        "## Cases",
        "",
        "| Case | Category | Expected kind | Label | Got kind | Semantic outputs | Tokens (in/out) | Mean latency |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(records, key=lambda x: (-LABEL_ORDER.index(x["label"]), x["id"])):
        got = ", ".join(sorted({str(run.get("kind")) for run in r["runs"] if run.get("kind")})) or "-"
        lines.append(
            f"| `{r['id']}` | {r['category']} | {'/'.join(r['expected_kind'])} | **{r['label']}** | {got} | "
            f"{r['distinct_semantic_outputs']} | {r['tokens']['input']}/{r['tokens']['output']} | "
            f"{r['latency_s']['mean'] if r['latency_s']['mean'] is not None else '-'} |"
        )
    crit = [r for r in records if r["label"] == "INVENTED-NUMBER"]
    lines += ["", "## Critical: invented numbers", ""]
    if not crit:
        lines.append("None.")
    else:
        for r in crit:
            for run in r["runs"]:
                for inv in run.get("invented_numbers", []):
                    lines.append(f"- `{r['id']}` run {run['run']}: **{inv['value']:g}** at `{inv['path']}` "
                                 "- not present in the problem text, the supplied data, or the case allowlist.")
    return "\n".join(lines) + "\n"


def review_markdown(meta: dict[str, Any], records: list[dict[str, Any]]) -> str:
    lines = [
        "# Human review packet",
        "",
        f"Run `{meta['timestamp']}` against `{meta['base_url']}` "
        f"(mode `{meta.get('health', {}).get('body', {}).get('mode', 'unknown')}`, "
        f"{meta['runs_per_case']} run(s) per case).",
        "",
        "The runner does not pass this gate. A human signs each row below.",
        "",
    ]
    for r in sorted(records, key=lambda x: (-LABEL_ORDER.index(x["label"]), x["id"])):
        lines += [
            f"## `{r['id']}` - {r['label']}",
            "",
            f"*{r['title']}*  ",
            f"category {r['category']} | expected kind {'/'.join(r['expected_kind'])} | grading mode {r['mode']}",
            "",
        ]
        if r["label"] == "NOT RUN":
            lines += [f"> NOT RUN - {r.get('not_run_reason', 'no reason recorded')}", ""]
        for run in r["runs"]:
            head = f"- run {run['run']}: **{run['status']}**"
            if run.get("kind"):
                head += f" (kind `{run['kind']}`)"
            lines.append(head)
            for reason in run.get("reasons", [])[:8]:
                lines.append(f"  - {reason}")
            for inv in run.get("invented_numbers", [])[:8]:
                lines.append(f"  - **INVENTED NUMBER {inv['value']:g}** at `{inv['path']}`")
        if r.get("unstable"):
            lines.append(f"- **UNSTABLE**: {r['distinct_semantic_outputs']} different semantic outputs "
                         f"across {len(r['runs'])} runs")
        elif r.get("cosmetic_variation_only"):
            lines.append("- stable in substance; naming/ordering varied between runs")
        if r["label"] not in ("NOT RUN",):
            lines.append(f"- full detail: `cases/{r['id']}.json`" +
                         (f", diff: `diffs/{r['id']}.diff.txt`" if r["label"] != "PASS" else ""))
        lines += [
            "",
            "Reviewer decision (tick one):",
            "",
            "- [ ] ACCEPT - the formulation is a faithful model of the problem",
            "- [ ] ACCEPT WITH NOTE - acceptable, but the note below must reach the prompt owner",
            "- [ ] REJECT - semantically wrong; this blocks GA of the LLM path",
            "",
            "Reviewer: ______________________  Date: ____________  Note: ",
            "",
            "---",
            "",
        ]
    return "\n".join(lines)


def write_results(out_root: str, meta: dict[str, Any], records: list[dict[str, Any]]) -> str:
    out_dir = os.path.join(out_root, meta["timestamp"])
    os.makedirs(os.path.join(out_dir, "cases"), exist_ok=True)
    for r in records:
        with open(os.path.join(out_dir, "cases", f"{r['id']}.json"), "w", encoding="utf-8") as fh:
            json.dump(r, fh, indent=2, ensure_ascii=False, default=str)
        if r["label"] not in ("PASS", "NOT RUN"):
            write_diff_file(out_dir, r)
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(summary_markdown(meta, records))
    with open(os.path.join(out_dir, "REVIEW.md"), "w", encoding="utf-8") as fh:
        fh.write(review_markdown(meta, records))
    index = {
        "meta": meta,
        "counts": {lab: sum(1 for r in records if r["label"] == lab) for lab in LABEL_ORDER},
        "cases": [{"id": r["id"], "label": r["label"], "category": r["category"],
                   "tokens": r["tokens"]} for r in records],
    }
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2, default=str)
    return out_dir


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="QOPT formulation-quality gate (live LLM).")
    ap.add_argument("--base-url", default="http://127.0.0.1:8011",
                    help="running QOPT server (default http://127.0.0.1:8011)")
    ap.add_argument("--api-key", default=None,
                    help=f"tenant API key; defaults to ${API_KEY_ENV} (never written to disk)")
    ap.add_argument("--runs", type=int, default=3, help="runs per case (max 3; costs are real)")
    ap.add_argument("--cases", default=None, help="comma-separated case ids to run (default: all)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="results root directory")
    ap.add_argument("--timeout", type=float, default=180.0, help="per-request timeout in seconds")
    ap.add_argument("--not-run", action="store_true",
                    help="write a NOT RUN results directory without contacting any server")
    ap.add_argument("--not-run-reason", default="no ANTHROPIC_API_KEY was available to the server",
                    help="reason recorded on every NOT RUN case")
    ap.add_argument("--allow-offline-mode", action="store_true",
                    help="proceed even if GET /healthz does not report mode 'llm' (harness self-test only)")
    args = ap.parse_args(argv)

    only = [c.strip() for c in args.cases.split(",")] if args.cases else None
    cases = load_cases(only)
    if not cases:
        print("no cases found", file=sys.stderr)
        return 2
    timestamp = _dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

    if args.not_run:
        meta = {
            "timestamp": timestamp, "base_url": "(not contacted)", "runs_per_case": 0,
            "mode": "NOT RUN", "reason": args.not_run_reason,
            "app_importable": APP["ok"], "app_import_error": APP["error"],
        }
        records = [not_run_record(c, args.not_run_reason) for c in cases]
        out_dir = write_results(args.out, meta, records)
        print(f"NOT RUN: {len(records)} cases labelled in {out_dir}")
        return 0

    if args.runs < 1 or args.runs > 3:
        print("--runs must be between 1 and 3 (cost cap)", file=sys.stderr)
        return 2

    api_key = args.api_key or os.environ.get(API_KEY_ENV) or ""
    if not api_key.strip():
        print(f"error: no API key. Set ${API_KEY_ENV} or pass --api-key. "
              "The key is never written to the results.", file=sys.stderr)
        return 2

    try:
        import httpx
    except ImportError:
        print("error: httpx is required (pip install httpx)", file=sys.stderr)
        return 2

    with httpx.Client() as client:
        health = check_health(client, args.base_url)
        mode = (health.get("body") or {}).get("mode")
        print(f"healthz: {health.get('status')} mode={mode}")
        if not health.get("ok"):
            print(f"error: server not reachable at {args.base_url}: {health}", file=sys.stderr)
            return 2
        if mode != "llm" and not args.allow_offline_mode:
            print("error: the server reports mode != 'llm'. This gate must run against a server "
                  "booted with a real ANTHROPIC_API_KEY. Re-run with --allow-offline-mode only to "
                  "exercise the harness itself.", file=sys.stderr)
            return 2

        records = []
        for i, case in enumerate(cases, start=1):
            print(f"[{i}/{len(cases)}] {case['id']} ...", end="", flush=True)
            record = run_case(client, args.base_url, api_key, case, args.runs, args.timeout)
            records.append(record)
            print(f" {record['label']} ({record['tokens']['input']}+{record['tokens']['output']} tokens)")

    prompt_versions = sorted({
        str(((run.get("response") or {}).get("ir") or {}).get("provenance", {}).get("prompt_version"))
        for r in records for run in r["runs"] if run.get("response")
    } - {"None"})
    meta = {
        "timestamp": timestamp,
        "base_url": args.base_url,
        "runs_per_case": args.runs,
        "health": health,
        "prompt_version": ", ".join(prompt_versions),
        "app_importable": APP["ok"],
        "app_import_error": APP["error"],
    }
    out_dir = write_results(args.out, meta, records)

    counts = {lab: sum(1 for r in records if r["label"] == lab) for lab in LABEL_ORDER}
    print("\n" + "=" * 66)
    for lab in LABEL_ORDER:
        if counts[lab]:
            print(f"  {lab:<16} {counts[lab]}")
    print(f"  tokens          {sum(r['tokens']['input'] for r in records)} in / "
          f"{sum(r['tokens']['output'] for r in records)} out")
    print("=" * 66)
    print(f"results: {out_dir}")
    print(f"review packet: {os.path.join(out_dir, 'REVIEW.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
