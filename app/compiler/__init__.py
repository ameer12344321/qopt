"""QOPT compiler package: IR -> verified QUBO (docs/QUBO_CORRECTNESS.md).

Re-exports the public surface downstream modules code against:

* ``compile_ir`` / ``CompiledModel`` — the entry point and its output.
* ``VariableMap`` / ``SlackGroup`` — the invertible qubit map (decode inverse).
* ``evaluate_ir_objective`` / ``penalized_energy`` /
  ``ir_constraint_violations`` — exact evaluators independent of dimod.
* ``snap_fraction`` — the one coefficient-semantics rule shared with postprocess.
"""

from app.compiler.compile import (
    COMPILE_VERIFY_FAILED,
    PRECONDITION_FAILED,
    CompiledModel,
    ExactPolynomial,
    compile_ir,
    evaluate_ir_objective,
    ir_constraint_violations,
    penalized_energy,
)
from app.compiler.encodings import (
    SLACK_PREFIX,
    SlackGroup,
    VariableMap,
    check_slack_group,
    decode_slack,
    encode_slack,
    slack_bit_count,
    slack_bit_name,
    slack_weights,
)
from app.compiler.penalties import (
    INFEASIBLE_CONSTRAINT,
    CanonicalConstraint,
    ExactConstraint,
    RationalObjective,
    exact_constraint_forms,
    exact_fraction,
    snap_fraction,
)

__all__ = [
    "COMPILE_VERIFY_FAILED",
    "INFEASIBLE_CONSTRAINT",
    "PRECONDITION_FAILED",
    "SLACK_PREFIX",
    "CanonicalConstraint",
    "CompiledModel",
    "ExactConstraint",
    "ExactPolynomial",
    "RationalObjective",
    "SlackGroup",
    "VariableMap",
    "check_slack_group",
    "compile_ir",
    "decode_slack",
    "encode_slack",
    "evaluate_ir_objective",
    "exact_constraint_forms",
    "exact_fraction",
    "ir_constraint_violations",
    "penalized_energy",
    "slack_bit_count",
    "slack_bit_name",
    "slack_weights",
    "snap_fraction",
]
