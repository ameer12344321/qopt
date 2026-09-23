"""ProblemTemplate ABC — SPEC section 4.6, verbatim contract.

A template packages one vertical: pydantic data schema, deterministic IR
builder, domain decode, KPI math, classical baseline, optional repair hint,
deterministic explanation renderer, and a size estimate for the size guard.
Concrete templates register themselves in ``templates/registry.py`` as an
explicit dict (no module scanning).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from pydantic import BaseModel

from app.config import get_settings
from app.ir.model import IR


class ProblemTemplate(ABC):
    """One vertical problem template (tsp, knapsack, maxcut, portfolio,
    scheduling). Class attributes are the catalog metadata; methods are the
    deterministic model-building and post-processing hooks."""

    id: str
    title: str
    description: str
    industries: list[str]
    #: The direction this template optimizes, in the CUSTOMER's terms
    #: ("minimize" | "maximize") - i.e. the sense ``build_ir`` states before
    #: ``validate_ir`` normalizes the model to a minimization.  Declared here
    #: so the API can reject a request whose ``problem_text`` asks for the
    #: opposite direction WITHOUT building anything; ``registry.py`` asserts
    #: at import that it agrees with ``build_ir``.
    sense: str
    data_model: type[BaseModel]  # pydantic schema for `data`
    example_text: str  # NL request for docs + the catalog's example_request
    example_formulation: dict  # kind=<id> instance whose data is the catalog's example

    @property
    def limits(self) -> dict[str, Any]:
        """Catalog metadata for ``GET /v1/templates``: this template's
        STRUCTURAL minimums, plus the size ceiling ``settings.max_vars``
        implies for its own encoding.

        The ceiling is derived, never stored.  Templates used to carry a
        hand-picked ``max_nodes``/``max_items``/... here, which duplicated the
        deployment's real limit and drifted from it -- a box configured for
        10 000 variables still advertised, and enforced, 64 nodes.  Deriving it
        means raising ``QOPT_MAX_VARS`` moves the documented cap, the advertised
        cap and the enforced cap together, because they are one number."""
        return {"sized_by": "QOPT_MAX_VARS", "max_vars": int(get_settings().max_vars)}

    @abstractmethod
    def build_ir(self, data: Any) -> IR:
        """Deterministically lower validated data to the canonical IR.
        Used by the fast path, the offline path, and LLM template-kind
        lowering alike."""

    @abstractmethod
    def decode(self, assignments: dict[str, int], data: Any) -> dict:
        """IR-level 0/1 assignments -> domain solution (tour, selection, ...)."""

    @abstractmethod
    def kpis(self, domain_solution: dict, data: Any) -> dict:
        """Business KPIs for the decoded solution."""

    @abstractmethod
    def baseline(
        self, data: Any, budget_s: float, seed: Optional[int]
    ) -> tuple[dict, str]:
        """Classical honesty baseline under a time budget.
        Returns (assignments, method_name)."""

    def repair_hint(
        self, ir: IR, assignments: dict[str, int], violation: dict
    ) -> Optional[dict]:
        """Optional domain-aware repair step; None defers to the generic
        family repairs in postprocess/repair.py."""
        return None

    @abstractmethod
    def render_explanation(
        self, domain_solution: dict, kpis: dict, quality: dict
    ) -> str:
        """Deterministic customer-readable explanation (offline / LLM
        fallback path). The server appends the simulation caveat separately."""

    @abstractmethod
    def size_estimate(self, data: Any) -> int:
        """Estimated number of binary variables, checked against QOPT_MAX_VARS
        before compiling."""
