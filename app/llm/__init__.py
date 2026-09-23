"""LLM layer (SPEC sections 3 stage 2 / 6, 4.2, 4.3, 9): client, versioned
prompts, the requirement-traced formulation engine (strict tool, server-side
checks, one repair round, lowering into the IR), explainer with the numeral
post-check and the server-appended caveat, offline keyword router.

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
    BASE_CAVEAT,
    ExplanationOutcome,
    audited_verdict,
    explain,
    infeasibility_notice,
    job_caveat,
    numeral_post_check,
    render_generic,
)
from app.llm.formulator import (
    SCHEMA_ERROR,
    FormulationOutcome,
    TracedLlmResult,
    formulate_from_template,
    formulate_traced,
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
    FORMULATOR_SYSTEM_V4,
    PROMPT_VERSION,
    build_explainer_system_blocks,
    build_formulator_system_blocks,
    render_formulator_user_message,
    render_templates_catalogue,
)
from app.llm.trace import (
    TOOL_NAME,
    ConfirmedTrace,
    TracedFormulation,
    build_emit_formulation_tool,
    parse_trace,
)
from app.llm.trace_checks import TraceContext, check_trace, trace_status
from app.llm.trace_lowering import (
    build_review,
    lower_bundle,
    resolve_trace,
    trace_scope_warnings,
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
    "BASE_CAVEAT",
    "ExplanationOutcome",
    "audited_verdict",
    "explain",
    "infeasibility_notice",
    "job_caveat",
    "numeral_post_check",
    "render_generic",
    "SCHEMA_ERROR",
    "TOOL_NAME",
    "FormulationOutcome",
    "TracedLlmResult",
    "build_emit_formulation_tool",
    "formulate_from_template",
    "formulate_traced",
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
    "FORMULATOR_SYSTEM_V4",
    "PROMPT_VERSION",
    "build_explainer_system_blocks",
    "build_formulator_system_blocks",
    "render_formulator_user_message",
    "render_templates_catalogue",
    "ConfirmedTrace",
    "TraceContext",
    "TracedFormulation",
    "build_review",
    "check_trace",
    "lower_bundle",
    "parse_trace",
    "resolve_trace",
    "trace_scope_warnings",
    "trace_status",
]
