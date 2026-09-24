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
* a cited field must be able to carry THAT rule (honesty audit AF-1).  Code
  cannot read the rule, so it refuses the citations that cannot be right: a
  whole-model figure (capacity, budget_k, n_slots, a custom constraint) for
  a sentence about particular rows that states no figure; the template's
  structure (every city, task or node) for a sentence about some of its
  rows; a task's allowed slots that neither keep it to the slots the
  sentence states nor keep it out of them.
* ``conflicts_with_data`` must point at the data with a finding, and a
  "conflict" whose figures all equal the data's is refused -- a whole-model
  figure or a row's own (AF-3).
* every data fact the brief lists (capacity, budget_k, a custom constraint,
  the closed route, ...) must be cited as in the model or named in a
  finding.  A whole-model figure counts as cited only from a sentence that
  states that same figure (AF-2): "within the capacity" or an objective
  sentence citing it does not tell the customer the data's 100, so the
  figure is shown in a finding instead.
* a finding points at a field of this template and a row that exists.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

from app.llm.assist import AssistCheck
from app.llm.assist_brief import (
    ENTITY_FIELDS,
    SCALAR_FIELDS,
    AssistContext,
    fields_of,
    generic_constraint,
    pointer_resolves,
    reports_fact,
    resolve_pointer,
    rows_named,
)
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
#: words that say a route comes back to where it started: a sentence citing
#: base.cities accounts for the tsp closed-route fact only when it says so
RETURN_WORDS = re.compile(
    r"\b(?:return(?:s|ed|ing)?|back|round[\s-]?trip|loop|circuit|kembali|balik|pulang|pusingan)\b",
    re.IGNORECASE,
)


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
        self._named: dict[str, set[str]] = {}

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
                self.add("STATUS_INVALID", f"{p}.status", f"a {r.kind} requirement is not_added"
                         + self.tunes_hint(r.model_refs))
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
        cannot: list[str] = []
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
            if ref in self.ctx.enforcing and r.kind == "hard":
                why = self.cannot_carry(r.quote, ref)
                if why is None:
                    enforced = True
                else:
                    cannot.append(why)
            self.check_base_figure(path, r, ref)
        if r.kind == "hard" and not enforced:
            enforcing = ", ".join(sorted(self.ctx.enforcing)[:12]) or "nothing: this template enforces no extra limit"
            detail = "".join(f" {why}." for why in cannot)
            self.add("HARD_IN_MODEL_NOT_ENFORCED", f"{p}.model_refs",
                     f"{r.id} is a hard rule marked in_model, but nothing in {r.model_refs} enforces it.{detail} "
                     f"Only these can: {enforcing}. The objective never enforces a rule, and a penalised "
                     "field only discourages. If the template does not already do it, add it as a rule "
                     "(status added) or give the reason it is not_added" + self.tunes_hint(r.model_refs))

    def tunes_hint(self, refs: Any) -> str:
        """Where a sentence that sets a figure the objective uses belongs
        (live QA, 2026-09-24: "Risk aversion is 0.5." was still filed as a
        hard rule after the repair round, and the check failed)."""
        tunes = [ref for ref in refs if ref in self.info.tunes]
        if not tunes:
            return ""
        return (f". {', '.join(tunes)} is a figure the objective uses, not a rule: a sentence that sets it "
                "is kind objective, status in_model, citing it")

    def cannot_carry(self, quote: str, ref: str) -> str | None:
        """Why citing enforcing ``ref`` cannot make the rule in ``quote``
        hold, or None when it can.  Code cannot read the rule; it refuses
        only the citations that cannot be right (honesty audit AF-1)."""
        fld = ref[len("base."):]
        named = self.rows_named(quote)
        entity = self.info.entity
        if fld in SCALAR_FIELDS[self.kind]:
            if self.figures(quote) or not named:
                return None  # a stated figure is compared with the data's by check_base_figure
            return (f"{ref} is one figure for the whole model ({_fmt_value(self.ctx.data.get(fld))}); a sentence "
                    f"about particular {entity}s ({_names(named)}) that states no figure is not that limit")
        if fld.startswith("constraint:"):
            # a sentence about other rows is never this constraint, whatever
            # figure it states; its figure is compared by check_base_figure
            label = fld[len("constraint:"):]
            on = self.constraint_rows(label)
            if not named or named == on:
                return None
            c = next((c for c in self.ctx.data.get("constraints") or [] if str(c.get("label")) == label), {})
            coefs = [as_fraction(t.get("coef")) for t in c.get("terms") or []]
            limit = {as_fraction(c[k]) for k in ("rhs", "k") if c.get(k) is not None} - {None}
            if (named <= on and c.get("type") == "linear_le" and coefs and all(v is not None and v >= 0 for v in coefs)
                    and limit & self.figures(quote)):
                return None  # the limit bounds any part of its own sum with the same figure
            if named <= on:
                return (f"the constraint {label} is on {_names(on)}; a sentence about only {_names(named)} is "
                        "another rule (only a limit on a sum with no negative term bounds a part of it, with "
                        "the same figure)")
            return (f"the constraint {label} is on {_names(on) or 'no yes/no variable'}; a sentence about "
                    f"{_names(named)} is not that constraint")
        if self.kind == "scheduling" and fld == "allowed_slots":
            return self.slots_cannot_carry(quote, named)
        if fld == self.info.rows_field:
            if not named or len(named) == len(self.ctx.rows_by_name):
                return None
            return (f"{ref} is the template's own structure ({self.info.enforces}); it carries no rule about "
                    f"particular {entity}s ({_names(named)})")
        return None

    def slots_cannot_carry(self, quote: str, named: set[str]) -> str | None:
        """allowed_slots carries a slot rule only if, for the tasks the
        sentence names (every task when it names none), the data keeps them
        to the slots it states or keeps them out of all of them."""
        stated = {int(v) for v in self.figures(quote) if v.denominator == 1 and v >= 0}
        if not stated:
            return ("base.allowed_slots carries a slot rule only when the sentence states the slots; this one "
                    "states none")
        tasks = self.ctx.data.get("tasks") or []
        allowed = {
            name: set().union(*(set(tasks[i]["allowed_slots"]) for i in self.ctx.rows_by_name[name]))
            for name in (named or set(self.ctx.rows_by_name))
        }
        if all(a <= stated for a in allowed.values()) or all(not (a & stated) for a in allowed.values()):
            return None
        shown = "; ".join(f"{name}: {sorted(a)}" for name, a in sorted(allowed.items())[:6])
        return (f"the data's allowed slots ({shown}) neither keep {'these tasks' if named else 'every task'} to "
                f"slots {sorted(stated)} nor keep them out of those slots, so base.allowed_slots does not "
                "carry this rule")

    def rows_named(self, quote: str) -> set[str]:
        found = self._named.get(quote)
        if found is None:
            found = self._named[quote] = rows_named(self.ctx, quote)
        return found

    def figures(self, quote: str) -> set[Fraction]:
        """The numbers ``quote`` states, not counting the ones inside the
        row names it uses ("Crate 77")."""
        text = quote
        for name in sorted(self.rows_named(quote), key=len, reverse=True):
            text = re.sub(r"(?<!\w)" + re.escape(name.strip()) + r"(?!\w)", " ", text, flags=re.IGNORECASE)
        return numbers_in(text)

    def constraint_rows(self, label: str) -> set[str]:
        """The yes/no variables a custom constraint is on."""
        for c in self.ctx.data.get("constraints") or []:
            if str(c.get("label")) == label:
                on = {str(t["var"]) for t in c.get("terms") or []} | {str(v) for v in c.get("group") or []}
                return {name for name in self.ctx.rows_by_name if name in on}
        return set()

    def check_base_figure(self, path: str, r: Any, ref: str) -> None:
        """A limit the text states with a figure is in the model only when
        the data holds that figure."""
        field_name = ref[len("base."):]
        if field_name.startswith("constraint:"):
            self.check_constraint_figure(path, r, field_name[len("constraint:"):])
            return
        if field_name not in SCALAR_FIELDS[self.kind]:
            return
        value = self.ctx.data.get(field_name)
        wanted = as_fraction(value)
        stated = self.figures(r.quote)
        if wanted is None or not stated or wanted in stated:
            return
        self.add("BASE_FIGURE_MISMATCH", path,
                 f"the quote {r.quote!r} states {_fmt_set(stated)}, but the data's {field_name} is "
                 f"{_fmt_value(value)}; the text and the data disagree: set {r.id} to conflicts_with_data and "
                 f"add a finding with issue contradicts_text pointing at {field_name}")

    def check_constraint_figure(self, path: str, r: Any, label: str) -> None:
        """A custom constraint carries a sentence's figure only when it is the
        constraint's own: its rhs or k, or one of its coefficients (a
        sentence may state what a row costs).  Any other figure is another
        limit than the data's."""
        view = generic_constraint(self.ctx, label) or {}
        limit = {as_fraction(view[k]) for k in ("rhs", "k") if view.get(k) is not None} - {None}
        stated = self.figures(r.quote)
        if not limit or not stated or limit & stated:
            return
        c = next((c for c in self.ctx.data.get("constraints") or [] if str(c.get("label")) == label), {})
        coefs = {as_fraction(t.get("coef")) for t in c.get("terms") or []} - {None}
        if stated <= coefs | {abs(v) for v in coefs}:
            return
        self.add("BASE_FIGURE_MISMATCH", path,
                 f"the quote {r.quote!r} states {_fmt_set(stated)}, but the constraint {label}'s figure is "
                 f"{_fmt_set(limit)}; the text and the data disagree: set {r.id} to conflicts_with_data and "
                 f"add a finding with issue contradicts_text pointing at constraints, entity {label!r}")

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
        stated = self.figures(r.quote)
        if not stated:
            return
        row_fix = "context (or covered by the requirement that uses it)"
        for f in findings:
            fld, entity = f.data.field, f.data.entity
            if fld in SCALAR_FIELDS[self.kind]:
                values, what, fix = [self.ctx.data.get(fld)], f"the data's {fld}", f"in_model citing base.{fld}"
            elif fld in self.info.attributes and entity is not None:
                # a row's own figure (AF-3): "item C weighs 10 kg" when it does
                values, what, fix = [resolve_pointer(self.ctx, fld, entity)], f"the data's {fld} of {entity!r}", row_fix
            elif fld == self.info.rows_field and entity is not None and self.info.attributes:
                # the row itself: its own figures, whichever the sentence states
                row = resolve_pointer(self.ctx, fld, entity)
                row = row if isinstance(row, dict) else {}
                values = [row.get(a) for a in self.info.attributes]
                what, fix = f"the data's figures for {entity!r}", row_fix
            else:
                continue
            wanted = {v for v in map(as_fraction, values) if v is not None}
            if wanted and stated <= wanted | {abs(v) for v in wanted}:
                self.add("FALSE_CONFLICT", p,
                         f"every figure in {r.quote!r} equals {what} ({_fmt_set(wanted)}); the text and the data "
                         f"agree here, so this requirement is {fix}, with no finding")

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
                         "<entity_index> (a custom model's constraint by its label)"
                         + ("" if entity is None else ", or use null for the field as a whole"))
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
        in a finding that reports it (``reports_fact``: at its field, about
        the whole field or the fact's own row, so the review shows the fact
        on that line) -- the data -> text direction cannot be skipped."""
        in_model = [r for r in self.c.requirements if r.status == "in_model"]
        for key, (fld, entity, what) in self.ctx.mandatory.items():
            ref = fact_ref(fld, entity)
            if any(ref in r.model_refs and self.accounts(r, ref, key) for r in in_model):
                continue
            if any(reports_fact((fld, entity), f.data.field, f.data.entity) for f in self.c.data_findings):
                continue
            self.add("DATA_FACT_UNACCOUNTED", "data_findings",
                     f"<template> lists this fact to account for: {what}; cite it ({ref}) {self.how_cited(ref, key)}, "
                     f"or add a finding pointing at data.field {fld!r} and data.entity "
                     + (repr(entity) if entity else "null")
                     + " with issue not_in_text (or contradicts_text when the text says otherwise)")

    def accounts(self, r: Any, ref: str, key: str) -> bool:
        """Whether in_model requirement ``r`` citing ``ref`` tells the
        customer the fact ``key``.  A whole-model figure only when the
        sentence states that same figure (AF-2: an objective sentence, or
        "within the capacity", must not stand in for the data's 100)."""
        fld = ref[len("base."):]
        if fld in SCALAR_FIELDS[self.kind]:
            wanted = as_fraction(self.ctx.data.get(fld))
            return wanted is not None and wanted in self.figures(r.quote)
        if key == "closed_route":
            return bool(RETURN_WORDS.search(r.quote))
        if ref in self.ctx.enforcing:
            return r.kind == "hard" and self.cannot_carry(r.quote, ref) is None
        return True  # a penalised field (the conflicts) may be cited by the objective sentence

    def how_cited(self, ref: str, key: str) -> str:
        fld = ref[len("base."):]
        if fld in SCALAR_FIELDS[self.kind]:
            return (f"from an in_model requirement whose sentence states the data's figure "
                    f"({_fmt_value(self.ctx.data.get(fld))})")
        if key == "closed_route":
            return "from an in_model requirement whose sentence says the route comes back to its start"
        if ref in self.ctx.enforcing:
            return "from a hard in_model requirement that it enforces"
        return "from an in_model requirement whose sentence states it"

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


def fact_ref(fld: str, entity: str | None) -> str:
    """The ref that cites a data fact (``ctx.mandatory``'s field and entity)."""
    return f"base.constraint:{entity}" if fld == "constraints" else f"base.{fld}"


def _fmt(value: Fraction) -> str:
    return str(int(value)) if value.denominator == 1 else f"{float(value):g}"


def _fmt_value(value: Any) -> str:
    """A data figure as the customer wrote it (100, not 100.0)."""
    as_frac = as_fraction(value)
    return _fmt(as_frac) if as_frac is not None else str(value)


def _names(names: set[str]) -> str:
    shown = sorted(names)
    return ", ".join(repr(n) for n in shown[:6]) + (f" and {len(shown) - 6} more" if len(shown) > 6 else "")


def _fmt_set(values: set[Fraction]) -> str:
    shown = sorted({abs(v) for v in values})[:4]
    return ", ".join(_fmt(v) for v in shown)


__all__ = ["ASSIST_ID_TOKEN", "RETURN_WORDS", "check_assist", "fact_ref"]
