"""Problem templates package: the ProblemTemplate ABC, the five verticals and
the explicit registry (SPEC sections 4.5, 4.6).

Import order matters for the package: ``base`` first (the concrete modules
import it), then the registry, which imports every concrete template.
"""

from app.templates.base import ProblemTemplate
from app.templates.registry import (
    REGISTRY,
    TEMPLATE_IDS,
    get_demo_data,
    get_template,
)
from app.templates.knapsack import KnapsackTemplate
from app.templates.maxcut import MaxCutTemplate
from app.templates.portfolio import PortfolioTemplate
from app.templates.scheduling import SchedulingTemplate
from app.templates.tsp import TspTemplate

__all__ = [
    "ProblemTemplate",
    "REGISTRY",
    "TEMPLATE_IDS",
    "get_demo_data",
    "get_template",
    "KnapsackTemplate",
    "MaxCutTemplate",
    "PortfolioTemplate",
    "SchedulingTemplate",
    "TspTemplate",
]
