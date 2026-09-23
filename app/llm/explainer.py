"""Stage 6 EXPLAIN (SPEC section 3 stage 6).

* LLM path: one plain-text call given problem_text + the machine payload,
  then the **numeral post-check** — every number token in the prose must be
  present in the payload (solution + objective_value + kpis + quality +
  violations + solver + attribution) rendered at 0-4 decimal precisions —
  and the **attribution post-check** — the prose names the method that
  produced the answer shown, gives the solver's own answer (or says it found
  none) when a classical method's answer replaced it, and never says such a
  copied answer "matches" anything.  Any miss discards the prose and uses the
  template's deterministic renderer (or the generic renderer when there is no
  template), with a warning.
* Any exception anywhere -> deterministic renderer.  ``explain`` never raises.
* The caveat is appended by code (never LLM-authored) and, when the solution
  is infeasible, the deterministic notice is prepended by code.  The caveat is
  built for THIS job (``job_caveat``): not on quantum hardware, the methods
  that actually ran (the solver backend with its class, the classical
  baseline, the exact reference when it ran) and the method that produced the
  answer shown -- never a method that did not run.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from app.attribution import AUDIT_NOTE, NO_QUANTUM_HARDWARE, solver_label
from app.attribution import job_caveat as build_job_caveat
from app.config import Settings, get_settings
from app.llm.client import LlmClient, zero_usage
from app.llm.prompts import build_explainer_system_blocks

# The generic renderer is the SIXTH deterministic renderer (external audit
# finding H-15, round 2): the five template renderers gate every feasibility
# and optimality claim through these two helpers, so this one uses the very
# same functions rather than a parallel copy that can drift out of step.
from app.templates._common import (
    AUDIT_FLAG,
    PRODUCED_BY_FLAG,
    SOLVER_FLAG,
    SOURCE_FLAG,
    feasibility_verdict,
    quality_sentences,
)

_log = logging.getLogger("qopt.llm")

#: The caveat when nothing is known about the job: it still says "not on
#: quantum hardware", and names no method, because none is known to have run.
BASE_CAVEAT = f"{NO_QUANTUM_HARDWARE} {AUDIT_NOTE}"


def job_caveat(solution: Any, quality: Any, solver: Optional[dict[str, Any]] = None) -> str:
    """The caveat for this job, read from the result: the backend that ran
    (``solver.backend`` / ``solver.device``), the classical baseline
    (``quality.baseline_method``), the exact reference when it ran
    (``quality.reference.method`` with a status other than ``skipped``), and
    the producer (``solution.source`` / ``solution.produced_by``)."""
    sol = solution if isinstance(solution, dict) else {}
    q = quality if isinstance(quality, dict) else {}
    sv = solver if isinstance(solver, dict) else {}
    reference = q.get("reference") if isinstance(q.get("reference"), dict) else {}
    ran_reference = reference.get("method") if reference.get("status") != "skipped" else None
    return build_job_caveat(
        backend=sv.get("backend"),
        device=sv.get("device"),
        baseline_method=q.get("baseline_method"),
        reference_method=ran_reference,
        source=sol.get("source"),
        produced=sol.get("produced_by"),
    )


def infeasibility_notice(n_violations: int) -> str:
    return (
        f"Note: this answer violates {int(n_violations)} constraint(s) — see "
        "`violations[]`. It is the least-violating candidate found, returned so "
        "you have a starting point, not a feasible solution."
    )


@dataclass
class ExplanationOutcome:
    text: str
    generated_by: Literal["claude", "template"]
    caveat: str
    usage: dict[str, int] = field(default_factory=zero_usage)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# numeral post-check
# ---------------------------------------------------------------------------

# A number token: optional sign, digits with optional thousands separators,
# optional decimals, optional exponent, optional percent, optional ordinal
# suffix.  Deliberately NO letter-adjacency lookarounds (audit finding H10-2):
# a figure glued to letters -- "RM999", "5kg", "30s", "1e6" -- is exactly the
# register a business explanation uses, so it must be extracted and checked.
# Real identifiers are exempted afterwards by _iter_number_tokens, which knows
# the difference between "RM999" (a figure) and "x_0_1" / "FORMULATOR_V1" /
# "claude-opus-5" / an ISO date (not figures).
_NUM_TOKEN = re.compile(
    r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?%?"
    r"(?:(?:st|nd|rd|th)(?![A-Za-z]))?"
)
_ORDINAL = re.compile(r"(st|nd|rd|th)$")
_SCIENTIFIC = re.compile(r"[eE][-+]?\d+")
_IDENT_LEFT = re.compile(r"[A-Za-z0-9_]*$")
_IDENT_RIGHT = re.compile(r"[A-Za-z0-9_]*")
#: ISO 8601 dates / timestamps are calendar labels, not measurements.
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?")
_SIGNS = "-+−"


def iter_number_spans(text: str):
    """Yield ``(start, end, token, is_scientific)`` for every number token in
    ``text`` that is a real figure rather than part of an identifier.

    Never yielded (identifiers and labels, not measurements):

    * anything whose surrounding word carries an underscore -- ``x_0_1``,
      ``x_12``, ``slot_3``, ``__slack_capacity_2``, ``FORMULATOR_V1``;
    * a number joined to a word by ``-`` or ``.`` -- ``claude-opus-5``;
    * ISO dates and timestamps -- ``2026-09-03``, ``2026-09-03T10:30:00``.

    Everything else is a figure and gets checked, including currency-prefixed
    (``RM999``, ``$1,200``) and unit-suffixed (``5kg``, ``30s``, ``12%``)
    forms, which the previous letter-adjacency guard silently skipped.

    The spans are what the formulation checks use to tie a figure to the
    customer's own words (app/llm/trace_checks.py).
    """
    skip = [m.span() for m in _ISO_DATE.finditer(text)]
    for match in _NUM_TOKEN.finditer(text):
        start, end = match.span()
        if any(s < end and start < e for s, e in skip):
            continue
        token = match.group(0)
        core = start + (1 if token[0] in _SIGNS else 0)
        left = _IDENT_LEFT.search(text[:core]).group(0)
        right = _IDENT_RIGHT.match(text, end).group(0)
        if "_" in left or "_" in right:
            continue
        if core >= 1 and text[core - 1] in "-.":
            before = text[core - 2] if core >= 2 else ""
            if before.isalpha():
                continue
        yield start, end, token, bool(_SCIENTIFIC.search(token))


def _iter_number_tokens(text: str):
    """``(token, is_scientific)`` for every figure in ``text`` (see
    ``iter_number_spans``)."""
    for _start, _end, token, is_scientific in iter_number_spans(text):
        yield token, is_scientific


def _normalize_token(token: str) -> str:
    t = token.strip().lstrip("+-−").rstrip("%")
    t = _ORDINAL.sub("", t)
    return t.replace(",", "")


def _renderings(value: Any) -> set[str]:
    """Every string form of a payload number the prose may legitimately use."""
    out: set[str] = set()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return out
    if isinstance(value, int):
        out.add(str(abs(value)))
        value = float(value)
    x = abs(float(value))
    if not math.isfinite(x):
        return out
    for precision in range(5):
        out.add(f"{x:.{precision}f}")
    plain = repr(x)
    if "e" not in plain and "E" not in plain:
        out.add(plain)
        if plain.endswith(".0"):
            out.add(plain[:-2])
    return out


def _collect_allowed(payload: Any, allowed: set[str]) -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            _collect_allowed(key, allowed)
            _collect_allowed(value, allowed)
    elif isinstance(payload, (list, tuple, set)):
        for item in payload:
            _collect_allowed(item, allowed)
    elif isinstance(payload, bool):
        return
    elif isinstance(payload, (int, float)):
        allowed.update(_renderings(payload))
    elif isinstance(payload, str):
        for token, is_scientific in _iter_number_tokens(payload):
            if not is_scientific:
                allowed.add(_normalize_token(token))


def numeral_post_check(text: str, payload: Any) -> list[str]:
    """Return the number tokens in ``text`` that are NOT in ``payload``.

    Accepted: payload numbers rendered at 0-4 decimals, with or without
    thousands separators, a leading sign, a trailing percent or ordinal
    suffix, a currency prefix (``RM650``, ``$1,200``) or a unit suffix
    (``25kg``, ``30s``).  Scientific notation (``1e6``, ``2.5e-3``) is never
    a 0-4 decimal rendering, so it is always reported.  Identifiers
    (``x_0_1``, ``FORMULATOR_V1``, ``claude-opus-5``) and ISO dates are not
    figures and are never reported.  Empty list == pass.
    """
    allowed: set[str] = set()
    _collect_allowed(payload, allowed)
    offending: list[str] = []
    for token, is_scientific in _iter_number_tokens(text or ""):
        missing = is_scientific or _normalize_token(token) not in allowed
        if missing and token not in offending:
            offending.append(token)
    return offending


# ---------------------------------------------------------------------------
# attribution: the payload block and the post-check (EXPLAINER_V3)
# ---------------------------------------------------------------------------

_COPIED = ("classical_baseline", "exact_reference")
_MATCH = re.compile(r"\bmatch(?:es|ed|ing)?\b", re.IGNORECASE)


def attribution_payload(
    solution: Any, objective_value: Any, quality: Any, solver: Optional[dict[str, Any]]
) -> dict[str, Any]:
    """Who produced the answer, gathered in one place for the model.  Every
    number is a copy of a ``quality`` / ``objective_value`` number, so the
    numeral post-check accepts nothing it did not accept before; the solver's
    gap to the answer shown is the one that applies to where it came from."""
    sol = solution if isinstance(solution, dict) else {}
    q = quality if isinstance(quality, dict) else {}
    ref = q.get("reference") if isinstance(q.get("reference"), dict) else {}
    source = sol.get("source")
    gap_key = {"classical_baseline": "solver_gap_vs_baseline", "exact_reference": "solver_gap_vs_exact"}.get(source)
    return {
        "source": source,
        "produced_by": sol.get("produced_by"),
        "solver_backend": (solver or {}).get("backend"),
        "answer_shown_objective": objective_value,
        "solver_objective": q.get("solver_objective"),
        "solver_gap_vs_answer_shown": q.get(gap_key) if gap_key else None,
        "solver_gap_vs_answer_shown_pct": q.get(gap_key + "_pct") if gap_key else None,
        "baseline_objective": q.get("baseline_objective"),
        "reference_method": ref.get("method") if ref.get("status") != "skipped" else None,
        "reference_objective": ref.get("objective"),
        "gap_vs_exact": q.get("gap_vs_exact"),
        "gap_vs_exact_pct": q.get("gap_vs_exact_pct"),
        "solver_gap_vs_exact": q.get("solver_gap_vs_exact"),
        "solver_gap_vs_exact_pct": q.get("solver_gap_vs_exact_pct"),
    }


def _mentions_number(text: str, value: Any) -> bool:
    wanted = _renderings(value)
    return any(_normalize_token(tok) in wanted for tok, _ in _iter_number_tokens(text or ""))


def attribution_post_check(text: str, payload: Any) -> list[str]:
    """What LLM prose must say about who produced the answer.  Returns the
    problems found; empty == pass.

    * It names the producer: the solver (by name or as "the solver") when the
      solver's own answer is shown, the classical baseline or the exact
      reference when theirs is.
    * When a classical method's answer replaced the solver's, it gives the
      solver's own answer (a payload rendering of ``solver_objective``) or
      says the solver found no feasible answer, and it never says "match".
    Payloads that do not say where the answer came from are not judged."""
    attribution = payload.get("attribution") if isinstance(payload, dict) else None
    if not isinstance(attribution, dict):
        return []
    source = attribution.get("source")
    low = (text or "").lower()
    produced = str(attribution.get("produced_by") or "").lower()
    problems: list[str] = []
    if source == "classical_baseline":
        if "baseline" not in low and not (produced and produced in low):
            problems.append("it does not say that the classical baseline produced the answer shown")
    elif source == "exact_reference":
        if "reference" not in low and not (produced and produced in low):
            problems.append("it does not say that the exact reference produced the answer shown")
    elif source in ("solver", "repaired_solver"):
        backend = attribution.get("solver_backend")
        names = {"solver", produced.split(" + ")[0], str(backend or "").lower()}
        if backend:
            names.add(solver_label(backend).lower())
        if not any(name and name in low for name in names):
            problems.append("it does not name the solver that produced the answer shown")
    if source in _COPIED:
        own = attribution.get("solver_objective")
        if _is_number(own):
            if not _mentions_number(text, own):
                problems.append("it does not give the solver's own answer")
        elif "no feasible" not in low:
            problems.append("it does not say that the solver found no feasible answer")
        if _MATCH.search(text or ""):
            problems.append('it says "match" about an answer copied from a classical method')
    return problems


# ---------------------------------------------------------------------------
# deterministic generic renderer (template=None)
# ---------------------------------------------------------------------------


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _fmt(x: Any) -> str:
    if isinstance(x, int):
        return str(x)
    xf = float(x)
    return f"{xf:.0f}" if xf.is_integer() else f"{xf:.2f}"


def _humanize(key: str) -> str:
    return str(key).replace("_", " ")


def audited_verdict(
    solution: Any,
    quality: Any,
    violations: Any,
    feasible: Optional[bool],
) -> Optional[bool]:
    """Tri-state audited outcome for the RETURNED answer: True / False / None.

    Reuses ``app.templates._common.feasibility_verdict`` for the payload
    evidence (domain feasibility flags; ``solver_feasible`` and
    ``baseline_feasible`` both false) and adds the two signals the generic
    path carries directly: the ``feasible`` argument ``explain()`` is given,
    and a non-empty ``violations`` list.

    Same asymmetry as the template gate (audit finding H-15): ANY evidence of
    infeasibility wins over evidence of feasibility, so the prose can never
    upgrade a broken answer to "audit passed"; ``None`` means "cannot tell
    from this payload" and is narrated neutrally.
    """
    evidence = feasibility_verdict(
        _domain_solution(solution), quality if isinstance(quality, dict) else None
    )
    stated = solution.get("feasible") if isinstance(solution, dict) else None
    if (
        feasible is False
        or evidence is False
        or stated is False
        or bool(violations)
    ):
        return False
    if feasible is True or evidence is True or stated is True:
        return True
    return None


def _str_or_none(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None


def render_generic(
    solution: Any,
    objective_value: Any,
    kpis: Any,
    quality: Any,
    violations: Any,
    feasible: Optional[bool],
    solver: Optional[str] = None,
) -> str:
    """Deterministic prose for generic models; prints only payload numbers.

    Every feasibility and optimality claim is gated on ``audited_verdict``,
    and the quality sentences come from the same ``quality_sentences`` helper
    the five template renderers use, so the two deterministic paths cannot
    contradict each other or the server-prepended infeasibility notice.
    ``solver`` is the backend that ran (``solver.backend``), named when the
    prose says who produced the answer.
    """
    verdict = audited_verdict(solution, quality, violations, feasible)
    parts: list[str] = []
    if _is_number(objective_value):
        parts.append(
            f"The returned solution has an objective value of {_fmt(objective_value)}."
        )
    assignments = solution.get("assignments") if isinstance(solution, dict) else None
    domain = _domain_solution(solution)
    chosen_labels = domain.get("selected_labels") if isinstance(domain, dict) else None
    if isinstance(chosen_labels, list):
        # a traced generic model: name the chosen rows, not their variables
        if chosen_labels:
            shown = ", ".join(str(n) for n in chosen_labels[:30])
            parts.append(f"Chosen: {shown}{', ...' if len(chosen_labels) > 30 else ''}.")
        else:
            parts.append("Nothing is chosen in this solution.")
    elif isinstance(assignments, dict):
        chosen = [str(k) for k, v in assignments.items() if v in (1, True)]
        if chosen:
            shown = ", ".join(chosen[:30]) + (", ..." if len(chosen) > 30 else "")
            parts.append(f"Decision variables set to one: {shown}.")
        else:
            parts.append("No decision variable is set to one in this solution.")
    if isinstance(kpis, dict):
        metrics = [
            f"{_humanize(k)} {_fmt(v)}" for k, v in kpis.items() if _is_number(v)
        ]
        if metrics:
            parts.append("Key metrics: " + "; ".join(metrics) + ".")
    # certificate / baseline / gap prose: the SAME helper the five template
    # renderers call, given the same audited verdict (audit finding H-15).
    sol = solution if isinstance(solution, dict) else {}
    quality_prose = quality_sentences(
        quality if isinstance(quality, dict) else None,
        verdict,
        source=_str_or_none(sol.get("source")),
        produced_by=_str_or_none(sol.get("produced_by")),
        solver=_str_or_none(solver),
    )
    parts.extend(quality_prose)
    if verdict is False and violations:
        labels = [
            str(v.get("label") or v.get("constraint") or "?")
            for v in violations
            if isinstance(v, dict)
        ]
        if labels:
            listing = ", ".join(labels[:20])
            if quality_prose:  # the NOT-feasible sentence was already stated
                parts.append(f"Violated constraints: {listing}.")
            else:  # no quality block: state the failure here, never imply a pass
                parts.append(
                    "This answer does not satisfy every constraint of the stated "
                    f"model - violated constraints: {listing}."
                )
    if not parts:
        parts.append("The optimization run completed and the solution is listed above.")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# explain
# ---------------------------------------------------------------------------


def _domain_solution(solution: Any) -> Any:
    """Template renderers take the domain-shaped solution (SPEC 4.4 puts it
    under ``solution.domain``); accept either shape."""
    if isinstance(solution, dict) and isinstance(solution.get("domain"), dict):
        return solution["domain"]
    return solution


def _render_deterministic(
    template: Any,
    solution: Any,
    objective_value: Any,
    kpis: Any,
    quality: Any,
    violations: Any,
    feasible: Optional[bool],
    warnings: list[str],
    objective_includes_bonus: bool = False,
    solver: Optional[str] = None,
) -> str:
    if template is not None:
        domain = _domain_solution(solution)
        if isinstance(domain, dict) and isinstance(feasible, bool):
            # the audit's verdict over every IR constraint, so a side constraint
            # the template knows nothing about still gates the prose
            domain = {**domain, AUDIT_FLAG: feasible}
        sol = solution if isinstance(solution, dict) else {}
        if isinstance(domain, dict):
            # where the answer came from, which method produced it and which
            # backend ran, so the prose says who produced the answer shown and
            # never credits the solver with a copied one (audit finding H-16)
            for flag, value in (
                (SOURCE_FLAG, sol.get("source")),
                (PRODUCED_BY_FLAG, sol.get("produced_by")),
                (SOLVER_FLAG, solver),
            ):
                if isinstance(value, str):
                    domain = {**domain, flag: value}
        try:
            text = template.render_explanation(domain, kpis or {}, quality or {})
            if isinstance(text, str) and text.strip():
                text = text.strip()
                if objective_includes_bonus and _is_number(objective_value):
                    # the template's headline figure is its own (e.g. total value);
                    # a pair bonus makes the objective differ, so say what it is
                    text += (
                        " Counting the pair bonus, the objective value is "
                        f"{_fmt(objective_value)}."
                    )
                return text
            warnings.append("template renderer returned no text; generic renderer used")
        except Exception as exc:  # noqa: BLE001 — explanation failures never fail a job
            warnings.append(
                f"template renderer failed ({type(exc).__name__}); generic renderer used"
            )
    try:
        return render_generic(solution, objective_value, kpis, quality, violations, feasible, solver=solver)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"generic renderer failed ({type(exc).__name__})")
        return "The optimization run completed; see the solution and KPIs above."


def _explainer_user_message(problem_text: Optional[str], payload: dict[str, Any]) -> str:
    problem = (problem_text or "").strip() or "(submitted as structured template data — no free text)"
    return (
        "Customer problem:\n"
        + problem
        + "\n\nResult payload (JSON). Every number in your explanation must appear "
        "in this payload exactly as written (trailing zeros may be dropped):\n"
        + json.dumps(payload, sort_keys=True, default=str)
        + "\n\nWrite the explanation now."
    )


def explain(
    *,
    problem_text: Optional[str],
    solution: Any,
    objective_value: Any,
    kpis: Any,
    quality: Any,
    violations: Any,
    template: Any = None,
    feasible: Optional[bool] = True,
    use_llm: bool = False,
    settings: Optional[Settings] = None,
    client: Any = None,
    objective_includes_bonus: bool = False,
    solver: Optional[dict[str, Any]] = None,
) -> ExplanationOutcome:
    """Build the customer explanation.  Never raises.

    ``objective_includes_bonus`` marks a model whose objective carries a pair
    bonus on top of the template's own objective (FORMULATOR_V4), so the
    deterministic template prose also states the objective value.

    ``solver`` is the result's solver block (``backend``, ``device``): the
    backend that ran is named when the prose says who produced the answer."""
    warnings: list[str] = []
    usage = zero_usage()
    violations = list(violations or [])
    solver = dict(solver) if isinstance(solver, dict) else {}
    backend = _str_or_none(solver.get("backend"))
    payload: dict[str, Any] = {
        "solution": solution,
        "objective_value": objective_value,
        "kpis": kpis,
        "quality": quality,
        "violations": violations,
        "feasible": feasible if feasible is None else bool(feasible),
        "solver": {"backend": backend, "device": _str_or_none(solver.get("device"))},
        "attribution": attribution_payload(solution, objective_value, quality, solver),
    }
    body: Optional[str] = None
    generated_by: Literal["claude", "template"] = "template"

    if use_llm:
        try:
            settings = settings if settings is not None else get_settings()
            llm = client if isinstance(client, LlmClient) else LlmClient(settings, client=client)
            if llm.is_available():
                text, usage = llm.create_text(
                    build_explainer_system_blocks(),
                    [{"role": "user", "content": _explainer_user_message(problem_text, payload)}],
                    settings.llm_max_tokens_explain,
                    stage="explaining",
                )
                offending = numeral_post_check(text, payload)
                unattributed = attribution_post_check(text, payload) if text.strip() else []
                if offending:
                    warnings.append(
                        "LLM explanation discarded: numbers not present in the "
                        "result payload: " + ", ".join(offending[:10])
                    )
                elif unattributed:
                    warnings.append(
                        "LLM explanation discarded: " + "; ".join(unattributed)
                        + " (deterministic renderer used)"
                    )
                elif not text.strip():
                    warnings.append("LLM explanation was empty; deterministic renderer used")
                else:
                    body = text.strip()
                    generated_by = "claude"
        except Exception as exc:  # noqa: BLE001 — explanation failures never fail a job
            _log.warning("llm explanation failed: %s: %s", type(exc).__name__, exc)
            warnings.append(
                f"LLM explanation failed ({type(exc).__name__}); deterministic renderer used"
            )

    if body is None:
        body = _render_deterministic(
            template, solution, objective_value, kpis, quality, violations, feasible, warnings,
            objective_includes_bonus=objective_includes_bonus, solver=backend,
        )
        generated_by = "template"

    try:
        caveat = job_caveat(solution, quality, solver)
    except Exception:  # noqa: BLE001 - the caveat is never lost: the base one still says it
        caveat = BASE_CAVEAT
    parts: list[str] = []
    if feasible is False or (feasible is None and violations):
        parts.append(infeasibility_notice(len(violations)))
    parts.append(body)
    parts.append(caveat)
    return ExplanationOutcome(
        text="\n\n".join(parts),
        generated_by=generated_by,
        caveat=caveat,
        usage=usage,
        warnings=warnings,
    )
