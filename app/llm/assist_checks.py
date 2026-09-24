"""Server-side checks on an assisted check (ASSIST_V1).

The prompt tells the model: "Code checks your output before the customer
sees it: quotes are matched against the text character by character, row
names against the data, numbers against their quotes, every sentence of the
text must be covered, and every data fact <template> lists must be accounted
for."  This module is that code.  It runs right after the model answers
(with one repair round on failure) and again, with no model call, when the
customer sends the confirmed check back to ``POST /v1/jobs``.

The quote, mention, figure, coverage and prose-number rules are the traced
formulation's own (``app/llm/trace_checks.py``).  What is new is the second
direction and the labels that make the model look complete: the checks are
strict on "already in the model" and "added" -- a false one silently drops a
rule -- and lenient on labels that only raise a flag, which costs the
customer one click.

* ``in_model`` must cite what really does it: a hard rule cites a field the
  template enforces (never the objective, never a penalised field), and a
  limit whose sentence states a figure must match the data's figure.
* ``conflicts_with_data`` must point at the data with a finding, and a
  "conflict" whose figures all equal the data's is refused.
* every data fact the brief lists (capacity, budget_k, a custom constraint,
  ...) must be cited as in the model or named in a finding.
* a finding points at a field of this template and a row that exists.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

from app.llm.assist import AssistCheck
from app.llm.assist_brief import ENTITY_FIELDS, SCALAR_FIELDS, AssistContext, fields_of, pointer_resolves
from app.llm.assist_lowering import resolve_assist
from app.llm.trace_checks import (
    Issue,
    as_fraction,
    check_coverage,
    check_duplicate_ids,
    check_figures_in_quotes,
    check_include_exclude,
    check_mentions,
    check_pattern_fields,
    check_prose_numbers,
    check_quote_fields,
    check_restatement,
    check_rule_quotes_inside,
    check_satisfiable,
    numbers_in,
    occurrences,
    rule_figures,
    rule_quotes,
)

#: Requirement / constraint / finding / question ids are labels, not figures.
ASSIST_ID_TOKEN = re.compile(r"\b[RCQD][1-9][0-9]{0,3}\b")
#: The generic IR's own constraint cap (``app/ir/validate.py``).
GENERIC_MAX_CONSTRAINTS = 512

_NO_REFS = ("conflicts_with_data", "missing_from_data", "not_added", "needs_answer")
_NEEDS_REASON = ("conflicts_with_data", "missing_from_data", "not_added")


def check_assist(check: AssistCheck, ctx: AssistContext) -> list[Issue]:
    """Every problem with ``check`` against ``ctx``; empty when it is sound."""
    checker = _AssistChecker(check, ctx)
    checker.run()
    return checker.issues


class _AssistChecker:
    def __init__(self, check: AssistCheck, ctx: AssistContext) -> None:
        self.c = check
        self.ctx = ctx
        self.text = ctx.text
        self.kind = ctx.kind
        self.info = ctx.info
        self.issues: list[Issue] = []
        self.requirements = {r.id: r for r in reversed(check.requirements)}
        self.constraint_ids = {sc.id for sc in check.side_constraints}
        self.constraint_owner = {sc.id: sc.requirement_id for sc in reversed(check.side_constraints)}
        self.questioned = {q.requirement_id for q in check.questions}
        self.req_spans = {r.id: occurrences(self.text, r.quote) for r in check.requirements}

    def add(self, code: str, path: str, message: str) -> None:
        issue = {"code": code, "path": path, "message": message}
        if issue not in self.issues:
            self.issues.append(issue)

    def add_all(self, issues: Any) -> None:
        for issue in issues:
            self.add(issue["code"], issue["path"], issue["message"])

    def run(self) -> None:
        self.add_all(check_duplicate_ids((
            ("requirements", self.c.requirements),
            ("side_constraints", self.c.side_constraints),
            ("data_findings", self.c.data_findings),
            ("questions", self.c.questions),
        )))
        self.add_all(check_quote_fields(self.text, self.quote_fields()))
        self.check_requirements()
        for i, sc in enumerate(self.c.side_constraints):
            self.check_side_constraint(i, sc)
        self.add_all(check_include_exclude(self.c.side_constraints))
        self.check_capacity_of_model()
        self.check_resolution()
        self.add_all(check_figures_in_quotes(rule_figures(self.c.side_constraints)))
        self.check_findings()
        self.check_data_facts()
        self.check_questions()
        covered = [span for spans in self.req_spans.values() for span in spans]
        self.add_all(check_coverage(self.text, covered))
        self.check_prose_numbers()
        self.add_all(check_restatement(self.c.restatement, rule_figures(self.c.side_constraints),
                                       self.c.side_constraints))

    # -- quotes ---------------------------------------------------------------

    def quote_fields(self) -> list[tuple[str, str]]:
        fields = [(f"requirements[{i}].quote", r.quote) for i, r in enumerate(self.c.requirements)]
        for i, sc in enumerate(self.c.side_constraints):
            fields.extend(rule_quotes(f"side_constraints[{i}]", sc))
        return fields

    # -- requirements ---------------------------------------------------------

    def check_requirements(self) -> None:
        for i, r in enumerate(self.c.requirements):
            p = f"requirements[{i}]"
            if r.kind in ("context", "out_of_scope") and r.status != "not_added":
                self.add("STATUS_INVALID", f"{p}.status", f"a {r.kind} requirement is not_added")
            if r.status == "added" and r.kind != "hard":
                code = "SOFT_AS_HARD" if r.kind == "soft" else "STATUS_INVALID"
                self.add(code, f"{p}.status",
                         f"only a hard rule is added as a side constraint; a {r.kind} requirement is "
                         "in_model or not_added (a preference without a weight is not_added)")
            if r.status in _NEEDS_REASON and not (r.reason or "").strip():
                self.add("STATUS_INVALID", f"{p}.reason", f"a {r.status} requirement gives its reason")
            if r.status in _NO_REFS and r.model_refs:
                self.add("STATUS_INVALID", f"{p}.model_refs",
                         f"a {r.status} requirement lists no model_refs: nothing in the model carries it")
            if r.status in ("in_model", "added") and not r.model_refs:
                self.add("STATUS_INVALID", f"{p}.model_refs",
                         f"an {r.status} requirement lists what carries it (objective, base.<field>, C1, ...)")
            if r.status == "needs_answer" and r.id not in self.questioned:
                self.add("STATUS_INVALID", f"{p}.status",
                         f"a needs_answer requirement has a question in questions for {r.id}")
            if r.status == "in_model":
                self.check_in_model(p, r)
            elif r.status == "added":
                self.check_added(p, r)
            elif r.status == "conflicts_with_data":
                self.check_conflict(p, r)
        if not any(r.kind == "objective" for r in self.c.requirements):
            self.add("OBJECTIVE_UNMODELLED", "requirements",
                     "the sentence that states what to optimise is a requirement of kind objective")

    def check_in_model(self, p: str, r: Any) -> None:
        enforced = False
        for j, ref in enumerate(r.model_refs):
            path = f"{p}.model_refs[{j}]"
            if ref in self.constraint_ids:
                self.add("REF_INVALID", path,
                         f"{ref} is a rule you add: its requirement's status is added, not in_model")
                continue
            if ref == "objective":
                continue
            if ref not in self.ctx.base_refs:
                allowed = ", ".join(sorted(self.ctx.base_refs)[:30])
                self.add("REF_INVALID", path,
                         f"{ref!r} is not objective or a field of this {self.kind} model ({allowed})")
                continue
            if ref in self.ctx.enforcing:
                enforced = True
            self.check_base_figure(path, r, ref)
        if r.kind == "hard" and not enforced:
            enforcing = ", ".join(sorted(self.ctx.enforcing)[:12]) or "nothing: this template enforces no extra limit"
            self.add("HARD_IN_MODEL_NOT_ENFORCED", f"{p}.model_refs",
                     f"{r.id} is a hard rule marked in_model, but nothing in {r.model_refs} enforces it. "
                     f"Only these do: {enforcing}. The objective never enforces a rule, and a penalised "
                     "field only discourages. If the template does not already do it, add it as a rule "
                     "(status added) or give the reason it is not_added")

    def check_base_figure(self, path: str, r: Any, ref: str) -> None:
        """A limit the text states with a figure is in the model only when
        the data holds that figure."""
        field_name = ref[len("base."):]
        if field_name not in SCALAR_FIELDS[self.kind]:
            return
        value = self.ctx.data.get(field_name)
        wanted = as_fraction(value)
        stated = numbers_in(r.quote)
        if wanted is None or not stated or wanted in stated:
            return
        self.add("BASE_FIGURE_MISMATCH", path,
                 f"the quote {r.quote!r} states {_fmt_set(stated)}, but the data's {field_name} is "
                 f"{value}; the text and the data disagree: set {r.id} to conflicts_with_data and add a "
                 f"finding with issue contradicts_text pointing at {field_name}")

    def check_added(self, p: str, r: Any) -> None:
        for j, ref in enumerate(r.model_refs):
            path = f"{p}.model_refs[{j}]"
            if ref not in self.constraint_ids:
                self.add("DANGLING_REF", path,
                         f"{ref!r} is not a side constraint id; an added requirement cites only its own rules")
                continue
            owner = self.constraint_owner.get(ref)
            if owner != r.id:
                self.add("CONSTRAINT_OWNER_MISMATCH", path,
                         f"{ref} belongs to requirement {owner}; a requirement cites only its own side "
                         "constraints (a sentence that repeats another rule is context)")

    def check_conflict(self, p: str, r: Any) -> None:
        findings = [f for f in self.c.data_findings
                    if f.requirement_id == r.id and f.issue == "contradicts_text"]
        if not findings:
            self.add("CONFLICT_WITHOUT_FINDING", p,
                     f"{r.id} says the data contradicts the text; add a data finding with issue "
                     f"contradicts_text, requirement_id {r.id}, pointing at what the data holds")
            return
        stated = numbers_in(r.quote)
        if not stated:
            return
        for f in findings:
            if f.data.field not in SCALAR_FIELDS[self.kind]:
                continue
            wanted = as_fraction(self.ctx.data.get(f.data.field))
            if wanted is not None and stated <= {wanted, abs(wanted)}:
                self.add("FALSE_CONFLICT", p,
                         f"every figure in {r.quote!r} equals the data's {f.data.field} ({_fmt(wanted)}); "
                         "the text and the data agree here, so this requirement is in_model citing "
                         f"base.{f.data.field}, with no finding")

    # -- side constraints -----------------------------------------------------

    def check_side_constraint(self, i: int, sc: Any) -> None:
        p = f"side_constraints[{i}]"
        supported = self.info.patterns
        if sc.pattern not in supported:
            allowed = ", ".join(supported) if supported else (
                f"none: a {self.kind} model takes no added rules, so every extra hard rule is "
                "not_added with its reason"
            )
            self.add("PATTERN_NOT_SUPPORTED", f"{p}.pattern",
                     f"{sc.pattern} is not supported on {self.kind}; supported: {allowed}")
            return
        self.add_all(check_pattern_fields(p, sc))
        req = self.c.requirement(sc.requirement_id)
        if req is None:
            self.add("DANGLING_REF", f"{p}.requirement_id", f"no requirement has id {sc.requirement_id!r}")
        else:
            if sc.id not in req.model_refs:
                self.add("CONSTRAINT_NOT_REFERENCED", f"{p}.requirement_id",
                         f"requirement {req.id} must list {sc.id} in its model_refs")
            if req.kind != "hard":
                self.add("SOFT_AS_HARD", f"{p}.requirement_id",
                         f"{sc.pattern} is a rule that must hold; it belongs to a hard requirement, "
                         f"not a {req.kind} one (a preference without a weight is not_added)")
            if req.status != "added":
                self.add("STATUS_INVALID", f"{p}.requirement_id",
                         f"requirement {req.id} is carried by {sc.id}, so its status is added")
            self.add_all(check_rule_quotes_inside(self.text, p, sc, req.id, self.req_spans.get(req.id) or []))
        if sc.mentions:
            self.check_mentions(p, sc)
        if sc.coef_column is not None and sc.coef_column not in self.info.attributes:
            allowed = ", ".join(self.info.attributes) or "none on this template"
            self.add("UNKNOWN_COLUMN", f"{p}.coef_column",
                     f"{sc.coef_column!r} is not an attribute of this {self.kind} data; a linear rule sums "
                     f"one of: {allowed}")
        self.add_all(check_satisfiable(p, sc, self.ctx.index, self.ctx.n_rows))

    def check_mentions(self, p: str, sc: Any) -> None:
        if self.ctx.integer_names:
            for j, m in enumerate(sc.mentions):
                if m.entity in self.ctx.integer_names:
                    self.add("ENTITY_NOT_BINARY", f"{p}.mentions[{j}].entity",
                             f"{m.entity!r} is a whole-number quantity, not a yes/no variable; a rule "
                             "chooses yes/no variables only, so this requirement is not_added")
            mentions = [m for m in sc.mentions if m.entity not in self.ctx.integer_names]
            sc = _WithMentions(sc, mentions)
        self.add_all(check_mentions(p, sc, self.ctx.index, self.info.entity,
                                    where=f"<entity_index> ({self.info.entity})"))

    def check_capacity_of_model(self) -> None:
        if self.kind != "generic" or not self.c.side_constraints:
            return
        have = len(self.ctx.data.get("constraints") or [])
        if have + len(self.c.side_constraints) > GENERIC_MAX_CONSTRAINTS:
            self.add("TOO_MANY_CONSTRAINTS", "side_constraints",
                     f"the model has {have} constraints; {len(self.c.side_constraints)} more would pass the "
                     f"custom model's limit of {GENERIC_MAX_CONSTRAINTS}")

    def check_resolution(self) -> None:
        """What the lowering will do with the rules, run now so the repair
        round can fix it: a row that does not resolve, arithmetic that can
        never hold, rules the data's own limit rules out."""
        if any(sc.pattern not in self.info.patterns for sc in self.c.side_constraints):
            return  # already refused; the resolver would only repeat it
        _entries, _notes, issues = resolve_assist(self.ctx, self.c)
        self.add_all(issues)

    # -- findings -------------------------------------------------------------

    def check_findings(self) -> None:
        fields = fields_of(self.kind)
        for i, f in enumerate(self.c.data_findings):
            p = f"data_findings[{i}]"
            fld, entity = f.data.field, f.data.entity
            if fld not in fields:
                self.add("DATA_FIELD_INVALID", f"{p}.data.field",
                         f"{fld!r} is not a field of this {self.kind} data; the fields are {', '.join(fields)}")
                continue
            if fld not in ENTITY_FIELDS[self.kind] and entity is not None:
                self.add("DATA_FIELD_INVALID", f"{p}.data.entity",
                         f"{fld} is one figure for the whole model, so data.entity is null")
            elif not pointer_resolves(self.ctx, fld, entity):
                self.add("DATA_ENTITY_UNKNOWN", f"{p}.data.entity",
                         f"{entity!r} is not a row of this data for {fld}; copy the name exactly from "
                         "<entity_index> (a custom model's constraint by its label), or use null for the "
                         "field as a whole")
            if f.issue == "contradicts_text":
                req = self.requirements.get(f.requirement_id or "")
                if req is None:
                    self.add("FINDING_REQUIREMENT_INVALID", f"{p}.requirement_id",
                             "a contradicts_text finding names the requirement the data contradicts")
                elif req.status != "conflicts_with_data":
                    self.add("FINDING_REQUIREMENT_INVALID", f"{p}.requirement_id",
                             f"{req.id} is contradicted by the data, so its status is conflicts_with_data")
            elif f.requirement_id is not None and f.requirement_id not in self.requirements:
                self.add("DANGLING_REF", f"{p}.requirement_id", f"no requirement has id {f.requirement_id!r}")

    def check_data_facts(self) -> None:
        """Every data fact the brief lists is cited as in the model or named
        in a finding -- the data -> text direction cannot be skipped."""
        cited = {ref for r in self.c.requirements if r.status == "in_model" for ref in r.model_refs}
        for key, (fld, entity, what) in self.ctx.mandatory.items():
            ref = f"base.constraint:{entity}" if fld == "constraints" else f"base.{fld}"
            if ref in cited:
                continue
            named = any(
                f.data.field == fld and (entity is None or f.data.entity in (None, entity))
                for f in self.c.data_findings
            )
            if named:
                continue
            self.add("DATA_FACT_UNACCOUNTED", "data_findings",
                     f"the data sets {what}; cite it ({ref}) from an in_model requirement whose sentence "
                     f"states it, or add a finding pointing at data.field {fld!r}"
                     + (f" (entity {entity!r})" if entity else "")
                     + " with issue not_in_text (or contradicts_text when the text says otherwise)")

    def check_questions(self) -> None:
        for i, q in enumerate(self.c.questions):
            if q.requirement_id not in self.requirements:
                self.add("DANGLING_REF", f"questions[{i}].requirement_id",
                         f"no requirement has id {q.requirement_id!r}")

    # -- prose ----------------------------------------------------------------

    def check_prose_numbers(self) -> None:
        checks: list[tuple[str, str, str]] = [("RESTATEMENT_NUMBER_UNSUPPORTED", "restatement", self.c.restatement)]
        checks += [("NUMBER_UNSUPPORTED", f"requirements[{i}].reason", r.reason)
                   for i, r in enumerate(self.c.requirements) if r.reason]
        checks += [("NUMBER_UNSUPPORTED", f"data_findings[{i}].note", f.note)
                   for i, f in enumerate(self.c.data_findings)]
        checks += [("NUMBER_UNSUPPORTED", f"questions[{i}].question", q.question)
                   for i, q in enumerate(self.c.questions)]
        self.add_all(check_prose_numbers(
            checks, self.ctx.allowed_numbers, ASSIST_ID_TOKEN,
            source="problem_text or <data_brief>",
            rule="never write a number that appears in neither",
        ))


class _WithMentions:
    """A side constraint seen with some of its mentions (the checks read by
    attribute)."""

    def __init__(self, sc: Any, mentions: list[Any]) -> None:
        self._sc = sc
        self.mentions = mentions

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sc, name)


def _fmt(value: Fraction) -> str:
    return str(int(value)) if value.denominator == 1 else f"{float(value):g}"


def _fmt_set(values: set[Fraction]) -> str:
    shown = sorted({abs(v) for v in values})[:4]
    return ", ".join(_fmt(v) for v in shown)


__all__ = ["ASSIST_ID_TOKEN", "check_assist"]
