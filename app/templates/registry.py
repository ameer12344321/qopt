"""Explicit template registry (SPEC sections 2, 4.6): the single extension point.

No module scanning and no entry points: adding a vertical is one import plus
one dict entry here (see docs/ADDING_A_TEMPLATE.md).  The catalog serves each
template's ``example_text`` / ``example_formulation`` as its example request;
the formulation engine's ``<templates>`` catalogue is rendered from
``app.datasets.mapping.MAPPING_SPECS`` in this registry's order; the offline
router (SPEC section 9) pulls bundled demo data through ``get_demo_data``.
"""

from __future__ import annotations

from typing import Optional

from app.errors import ValidationApiError
from app.ir.model import TEMPLATE_DATA_MODELS
from app.ir.sense import read_sense
from app.templates.base import ProblemTemplate
from app.templates.knapsack import KnapsackTemplate
from app.templates.maxcut import MaxCutTemplate
from app.templates.portfolio import PortfolioTemplate
from app.templates.scheduling import SchedulingTemplate
from app.templates.tsp import TspTemplate

REGISTRY: dict[str, ProblemTemplate] = {
    "tsp": TspTemplate(),
    "knapsack": KnapsackTemplate(),
    "maxcut": MaxCutTemplate(),
    "portfolio": PortfolioTemplate(),
    "scheduling": SchedulingTemplate(),
}

#: Registration order, also the order the catalog and the formulation engine's
#: ``<templates>`` catalogue use.
TEMPLATE_IDS: tuple[str, ...] = tuple(REGISTRY)

for _key, _template in REGISTRY.items():
    if _template.id != _key:
        raise RuntimeError(f"template registered as {_key!r} reports id {_template.id!r}")
    if TEMPLATE_DATA_MODELS.get(_key) is not _template.data_model:
        raise RuntimeError(
            f"template {_key!r} data_model must be app.ir.model.TEMPLATE_DATA_MODELS[{_key!r}]"
        )
    if _template.sense not in ("minimize", "maximize"):
        raise RuntimeError(
            f"template {_key!r} declares sense {_template.sense!r}; "
            "expected 'minimize' or 'maximize'"
        )
    # the declared sense is a contract the API rejects requests against, so it
    # must be the sense build_ir actually states - checked here, on the
    # bundled demo dataset, rather than trusted
    _built = _template.build_ir(_template.data_model.model_validate(_template.demo_data())).sense
    if _built != _template.sense:
        raise RuntimeError(
            f"template {_key!r} declares sense {_template.sense!r} but build_ir "
            f"produced {_built!r}"
        )
    # example_text is served as the catalog's example problem_text, so it has to
    # be a request the API would actually accept: it must state a direction, and
    # that direction must be this template's own (api e2e finding (d)-2).
    _stated = read_sense(_template.example_text).sense
    if _stated != _template.sense:
        raise RuntimeError(
            f"template {_key!r} example_text states direction {_stated!r} but the "
            f"template is {_template.sense!r}; the catalog's example_request would "
            "be rejected with OBJECTIVE_MISMATCH"
        )
del _key, _template, _built, _stated


#: template id -> the direction it optimizes in the customer's terms.
TEMPLATE_SENSES: dict[str, str] = {tid: t.sense for tid, t in REGISTRY.items()}


def get_template(template_id: str) -> ProblemTemplate:
    """Look up a template by id; unknown ids raise a typed 422."""
    try:
        return REGISTRY[template_id]
    except KeyError:
        raise ValidationApiError(
            f"unknown problem_type {template_id!r}; supported templates: "
            + ", ".join(TEMPLATE_IDS),
            stage="formulating",
            details={"template_id": template_id, "supported": list(TEMPLATE_IDS)},
        ) from None


def get_demo_data(template_id: str) -> dict:
    """Fresh copy of the template's bundled offline demo dataset (SPEC section 9)."""
    return get_template(template_id).demo_data()


# ---------------------------------------------------------------------------
# dataset shape recognition
# ---------------------------------------------------------------------------

#: Required top-level keys that identify each template's dataset shape.
#: The five signatures are pairwise disjoint, so a correctly formatted dataset
#: names its own template: ``problem_type: "auto"`` can then be resolved from
#: the data alone, with no LLM and no keyword guessing.
DATASET_SIGNATURES: dict[str, tuple[str, ...]] = {
    "tsp": ("cities", "distance_matrix"),
    "knapsack": ("items", "capacity"),
    "maxcut": ("nodes", "edges"),
    "portfolio": ("assets", "covariance", "budget_k"),
    "scheduling": ("tasks", "n_slots"),
}

for _tid in DATASET_SIGNATURES:
    if _tid not in REGISTRY:
        raise RuntimeError(f"DATASET_SIGNATURES names unregistered template {_tid!r}")
if set(DATASET_SIGNATURES) != set(REGISTRY):
    raise RuntimeError("every registered template needs a dataset signature")
del _tid


def infer_template_id(data: object) -> Optional[str]:
    """The template whose required keys ``data`` carries, or None.

    Exactly one signature must match: a payload that satisfies two of them is
    ambiguous and is rejected upstream rather than guessed at.
    """
    if not isinstance(data, dict):
        return None
    keys = set(data)
    matches = [tid for tid, req in DATASET_SIGNATURES.items() if keys.issuperset(req)]
    return matches[0] if len(matches) == 1 else None


def dataset_shape_help() -> str:
    """One-line-per-template summary of the required top-level keys, for the
    ``DATASET_INVALID`` message."""
    return "; ".join(
        f"{tid}: {{{', '.join(req)}}}" for tid, req in DATASET_SIGNATURES.items()
    )
