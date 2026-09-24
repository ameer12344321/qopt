"""Shared helpers for the assisted-check tests (ASSIST_V1).  Not collected by
pytest (no ``test_`` prefix).

``example_answer()`` reads the worked example straight out of the prompt, so a
test built on it pins the prompt and the server-side checks to each other."""

from __future__ import annotations

import copy
import json
from typing import Any

from app.llm.assist import parse_assist
from app.llm.assist_brief import AssistContext, build_assist_context
from app.llm.assist_prompts import EXAMPLE_OUTPUT, EXAMPLE_TEXT, example_context
from app.llm.formulator import parse_formulation
from app.templates.registry import get_template

READY_TEXT = (
    "Choose items to load to maximise the total value. The truck can carry 100 kg. "
    "Do not load the frozen durian."
)


def example_answer() -> dict[str, Any]:
    return copy.deepcopy(json.loads(EXAMPLE_OUTPUT))


def example_check() -> Any:
    return parse_assist(example_answer())


def template_data(kind: str) -> dict[str, Any]:
    return copy.deepcopy(get_template(kind).example_formulation["data"])


def canonical(kind: str, data: dict[str, Any]) -> dict[str, Any]:
    if kind == "generic":
        body = dict(data)
        body.setdefault("kind", "generic")
        return parse_formulation(body).model_dump(mode="json")
    return parse_formulation({"kind": kind, "data": data, "assumptions": []}).data.model_dump(mode="json")


def context(kind: str, text: str, data: dict[str, Any] | None = None) -> AssistContext:
    return build_assist_context(kind, canonical(kind, data if data is not None else template_data(kind)), text)


def ready_answer() -> dict[str, Any]:
    """A clean check: the text agrees with the data, one rule added."""
    return {
        "requirements": [
            {"id": "R1", "quote": "Choose items to load to maximise the total value", "kind": "objective",
             "status": "in_model", "model_refs": ["objective"], "reason": None},
            {"id": "R2", "quote": "The truck can carry 100 kg", "kind": "hard", "status": "in_model",
             "model_refs": ["base.capacity"], "reason": None},
            {"id": "R3", "quote": "Do not load the frozen durian", "kind": "hard", "status": "added",
             "model_refs": ["C1"], "reason": None},
        ],
        "side_constraints": [
            {"id": "C1", "pattern": "exclude", "requirement_id": "R3",
             "mentions": [{"quote": "frozen durian", "entity": "Frozen durian"}],
             "k": None, "coef_column": None, "rhs": None},
        ],
        "data_findings": [],
        "questions": [],
        "restatement": ("Choose items to load so that their total value is as large as possible, within the "
                        "capacity of 100 kg. Frozen durian is never loaded."),
    }


def ready_context() -> AssistContext:
    return context("knapsack", READY_TEXT)


__all__ = [
    "EXAMPLE_TEXT",
    "READY_TEXT",
    "canonical",
    "context",
    "example_answer",
    "example_check",
    "example_context",
    "ready_answer",
    "ready_context",
    "template_data",
]
