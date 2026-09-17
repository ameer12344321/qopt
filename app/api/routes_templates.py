"""Template catalog (SPEC section 5 "Catalog"): the self-serve onboarding surface."""

from __future__ import annotations

import copy
from typing import Any

from fastapi import APIRouter, Depends, Request

from app.api import schemas
from app.api.deps import rate_limit
from app.templates.base import ProblemTemplate
from app.templates.registry import REGISTRY, get_template

router = APIRouter(prefix="/v1/templates", tags=["templates"])

_EXAMPLE_OPTIONS = {"solver": "auto", "seed": 42, "time_limit_s": 60, "explain": True}


def template_row(template: ProblemTemplate) -> dict[str, Any]:
    example = copy.deepcopy(getattr(template, "example_formulation", {}) or {})
    return {
        "id": template.id,
        "title": template.title,
        "description": template.description,
        "industries": list(template.industries),
        "data_schema": template.data_model.model_json_schema(),
        "example_text": template.example_text,
        # A copy-pasteable request: since SPEC section 5 requires problem_text
        # alongside data, an example without it would 422 on arrival.  The
        # registry asserts at import that example_text states this template's
        # own direction, so this example always survives the objective check.
        "example_request": {
            "problem_type": template.id,
            "problem_text": template.example_text,
            "data": example.get("data"),
            "options": dict(_EXAMPLE_OPTIONS),
        },
        "limits": dict(getattr(template, "limits", {}) or {}),
    }


@router.get("", response_model=list[schemas.TemplateInfo], summary="Template catalog")
def list_templates(request: Request, tenant: dict[str, Any] = Depends(rate_limit)) -> list[dict[str, Any]]:
    return [template_row(t) for t in REGISTRY.values()]


@router.get("/{template_id}", response_model=schemas.TemplateInfo, summary="One template")
def get_template_info(
    template_id: str, request: Request, tenant: dict[str, Any] = Depends(rate_limit)
) -> dict[str, Any]:
    return template_row(get_template(template_id))  # unknown -> 422 VALIDATION_ERROR (registry contract)
