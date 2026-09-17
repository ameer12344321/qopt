"""LLM layer (SPEC sections 3 stage 2 / 6, 4.2, 4.3, 9): client, versioned
prompts, strict-tool formulator with one repair round, explainer with the
numeral post-check and the server-appended caveat, offline keyword router.

``app.llm.client`` is the only module that imports ``anthropic``.
"""

from app.llm.client import (
    FALLBACK_BETA,
    FALLBACK_MODE,
    USAGE_KEYS,
    LlmClient,
    add_usage,
    get_client,
    reset_clients,
    usage_from_response,
    zero_usage,
)
from app.llm.explainer import (
    CAVEAT,
    ExplanationOutcome,
    audited_verdict,
    explain,
    infeasibility_notice,
    numeral_post_check,
    render_generic,
)
from app.llm.formulator import (
    SCHEMA_ERROR,
    TOOL_NAME,
    FormulationOutcome,
    build_emit_formulation_tool,
    formulate,
    formulate_from_template,
    lower_formulation,
    parse_formulation,
    pydantic_errors_to_issues,
)
from app.llm.offline import (
    DEMO_ASSUMPTION,
    SUPPORTED_TYPES,
    extract_data,
    formulate_offline,
    route_problem_type,
)
from app.llm.prompts import (
    EXPLAINER_PROMPT_VERSION,
    EXPLAINER_SYSTEM_V1,
    FORMULATOR_SYSTEM_V1,
    PROMPT_VERSION,
    build_explainer_system_blocks,
    build_formulator_system_blocks,
    render_few_shots,
)

__all__ = [
    "FALLBACK_BETA",
    "FALLBACK_MODE",
    "USAGE_KEYS",
    "LlmClient",
    "add_usage",
    "get_client",
    "reset_clients",
    "usage_from_response",
    "zero_usage",
    "CAVEAT",
    "ExplanationOutcome",
    "audited_verdict",
    "explain",
    "infeasibility_notice",
    "numeral_post_check",
    "render_generic",
    "SCHEMA_ERROR",
    "TOOL_NAME",
    "FormulationOutcome",
    "build_emit_formulation_tool",
    "formulate",
    "formulate_from_template",
    "lower_formulation",
    "parse_formulation",
    "pydantic_errors_to_issues",
    "DEMO_ASSUMPTION",
    "SUPPORTED_TYPES",
    "extract_data",
    "formulate_offline",
    "route_problem_type",
    "EXPLAINER_PROMPT_VERSION",
    "EXPLAINER_SYSTEM_V1",
    "FORMULATOR_SYSTEM_V1",
    "PROMPT_VERSION",
    "build_explainer_system_blocks",
    "build_formulator_system_blocks",
    "render_few_shots",
]
