"""Markowitz k-of-n portfolio selection template (SPEC sections 2, 4.5, 4.6).

Model (n assets => n binaries, n >= 2 bounded by QOPT_MAX_VARS, 1 <= k < n)::

    x_{i} = 1  iff asset i is held (equal-weight, k names)
    maximize  sum_i r_i x_i  -  lambda * x^T Sigma x
    exactly_k "pick_k": sum_i x_i = k

On binaries ``x_i^2 = x_i``, so the diagonal of the covariance folds into the
linear coefficient ``r_i - lambda * Sigma_ii`` and each unordered pair i < j
carries ``-lambda * (Sigma_ij + Sigma_ji)`` (an asymmetric matrix is honoured
exactly, as the quadratic form would).  Exact zeros are dropped.  The sense is
stated as "maximize"; ``validate_ir`` negates it and keeps ``original_sense``.

Baseline: score greedy with exactly k — assets are added one at a time by the
best marginal contribution ``r_i - lambda * (Sigma_ii + sum_{j in S}(Sigma_ij +
Sigma_ji))``, then improved by best single swaps (in/out) until no swap raises
the score.  numpy, deterministic; ``seed`` accepted for uniformity only.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Optional

import numpy as np

from app.compiler.penalties import snap_fraction
from app.config import get_settings
from app.ir.model import (
    IR,
    Constraint,
    DecodeSpec,
    LinearTerm,
    Objective,
    PortfolioData,
    Provenance,
    QuadraticTerm,
    Variable,
)
from app.templates._common import (
    answer_attribution,
    bit,
    coerce_data,
    feasibility_verdict,
    fmt_number,
    is_number,
    join_names,
    quality_sentences,
)
from app.templates.base import ProblemTemplate

BASELINE_METHOD = "score_greedy_swap"

EXAMPLE_DATA: dict = {
    "assets": [
        {"name": "Malayan Banking Fund", "expected_return": 0.08},
        {"name": "Klang Valley REIT", "expected_return": 0.06},
        {"name": "Borneo Plantation Trust", "expected_return": 0.11},
        {"name": "Penang Tech Growth Fund", "expected_return": 0.14},
    ],
    "covariance": [
        [0.04, 0.01, 0.02, 0.03],
        [0.01, 0.02, 0.005, 0.01],
        [0.02, 0.005, 0.09, 0.05],
        [0.03, 0.01, 0.05, 0.16],
    ],
    "budget_k": 2,
    "risk_aversion": 0.5,
}

DEMO_DATA: dict = {
    "assets": [
        {"name": "Malayan Banking Fund", "expected_return": 0.08},
        {"name": "Klang Valley REIT", "expected_return": 0.06},
        {"name": "Borneo Plantation Trust", "expected_return": 0.11},
        {"name": "Penang Tech Growth Fund", "expected_return": 0.14},
        {"name": "Johor Logistics Fund", "expected_return": 0.09},
        {"name": "Sabah Energy Infrastructure Fund", "expected_return": 0.10},
        {"name": "Malaysian Government Bond Fund", "expected_return": 0.04},
        {"name": "Langkawi Tourism Fund", "expected_return": 0.12},
    ],
    "covariance": [
        [0.0400, 0.0122, 0.0203, 0.0262, 0.0188, 0.0187, 0.0025, 0.0186],
        [0.0122, 0.0196, 0.0107, 0.0162, 0.0110, 0.0102, 0.0015, 0.0095],
        [0.0203, 0.0107, 0.0900, 0.0206, 0.0212, 0.0284, 0.0022, 0.0356],
        [0.0262, 0.0162, 0.0206, 0.1600, 0.0230, 0.0202, 0.0032, 0.0174],
        [0.0188, 0.0110, 0.0212, 0.0230, 0.0625, 0.0189, 0.0022, 0.0202],
        [0.0187, 0.0102, 0.0284, 0.0202, 0.0189, 0.0784, 0.0020, 0.0286],
        [0.0025, 0.0015, 0.0022, 0.0032, 0.0022, 0.0020, 0.0025, 0.0019],
        [0.0186, 0.0095, 0.0356, 0.0174, 0.0202, 0.0286, 0.0019, 0.1225],
    ],
    "budget_k": 3,
    "risk_aversion": 0.5,
}


def var_name(i: int) -> str:
    return f"x_{i}"


def _stats(d: PortfolioData, selected: list[int]) -> tuple[float, float, float]:
    """(expected_return, variance, score) of an index set, plain floats in a
    fixed summation order so the numbers are reproducible."""
    ret = sum(float(d.assets[i].expected_return) for i in selected)
    var = 0.0
    for i in selected:
        for j in selected:
            var += float(d.covariance[i][j])
    return ret, var, ret - float(d.risk_aversion) * var


class PortfolioTemplate(ProblemTemplate):
    id = "portfolio"
    sense = "maximize"
    title = "Portfolio selection (k of n, return vs risk)"
    description = (
        "Pick exactly k of n assets to maximise expected return minus a "
        "risk-aversion-weighted portfolio variance (Markowitz selection with a "
        "cardinality budget). One binary variable per asset, so the asset count "
        "is bounded by the deployment's QOPT_MAX_VARS."
    )
    industries = ["asset management", "pension funds", "treasury", "insurance"]
    data_model = PortfolioData

    @property
    def limits(self) -> dict[str, Any]:
        return {"min_assets": 2, "max_assets": int(get_settings().max_vars),
                "budget_k": "1 <= k < n_assets", "binaries": "one per asset",
                **super().limits}
    example_text = (
        "Pick exactly 2 of these 4 funds for the pension mandate, maximising the "
        "risk-adjusted return. Expected annual "
        "returns: Malayan Banking Fund 0.08, Klang Valley REIT 0.06, Borneo "
        "Plantation Trust 0.11, Penang Tech Growth Fund 0.14. Return variances "
        "are 0.04, 0.02, 0.09 and 0.16 respectively; covariances: "
        "Banking-REIT 0.01, Banking-Plantation 0.02, Banking-Tech 0.03, "
        "REIT-Plantation 0.005, REIT-Tech 0.01, Plantation-Tech 0.05. Use a risk "
        "aversion of 0.5."
    )
    example_formulation = {
        "kind": "portfolio",
        "data": copy.deepcopy(EXAMPLE_DATA),
        "assumptions": [
            "returns and covariances are annual figures in the same (fractional) units",
            "selected assets are held in equal weight",
        ],
    }

    def demo_data(self) -> dict:
        return copy.deepcopy(DEMO_DATA)

    # ---- IR ------------------------------------------------------------------
    def build_ir(self, data: Any) -> IR:
        d = coerce_data(PortfolioData, data)
        n = len(d.assets)
        lam = float(d.risk_aversion)
        # Fold exactly, in the rationals the numbers DENOTE (``snap_fraction``:
        # a decimal and its float-noise twin both mean the decimal), and cast
        # once per coefficient.  ``lam * cov`` in float left products such as
        # 0.3 * 0.07 one ulp off the decimal they were meant to be, which the
        # compiler then could not snap.
        snap = get_settings().snap_max_denom
        lam_exact = snap_fraction(d.risk_aversion, snap)
        cov = [[snap_fraction(v, snap) for v in row] for row in d.covariance]
        variables = [
            Variable(
                name=var_name(i),
                meaning=f"hold asset {a.name} (expected return {a.expected_return:g})",
            )
            for i, a in enumerate(d.assets)
        ]
        linear: list[LinearTerm] = []
        for i, a in enumerate(d.assets):
            coef = snap_fraction(a.expected_return, snap) - lam_exact * cov[i][i]
            if coef != 0:
                linear.append(LinearTerm(var=var_name(i), coef=float(coef)))
        quadratic: list[QuadraticTerm] = []
        for i in range(n):
            for j in range(i + 1, n):
                coef = -lam_exact * (cov[i][j] + cov[j][i])
                if coef != 0:
                    quadratic.append(
                        QuadraticTerm(var_a=var_name(i), var_b=var_name(j), coef=float(coef))
                    )
        pick_k = Constraint(
            label="pick_k",
            type="exactly_k",
            group=[var_name(i) for i in range(n)],
            k=int(d.budget_k),
        )
        return IR(
            problem_type="portfolio",
            sense="maximize",
            variables=variables,
            objective=Objective(linear=linear, quadratic=quadratic),
            constraints=[pick_k],
            decode_spec=DecodeSpec(
                shape="selection",
                labels={
                    "assets": [a.name for a in d.assets],
                    "var_name": "x_{asset_index}",
                    "budget_k": int(d.budget_k),
                    "risk_aversion": lam,
                },
            ),
            assumptions=[
                "exactly budget_k assets are selected and held in equal weight",
                "objective = expected return minus risk_aversion times portfolio variance",
                "covariance diagonal folds into the linear term because x*x = x on binaries",
            ],
            provenance=Provenance(source="template"),
        )

    def size_estimate(self, data: Any) -> int:
        return len(coerce_data(PortfolioData, data).assets)

    # ---- decode / KPIs -------------------------------------------------------
    def decode(self, assignments: dict[str, int], data: Any) -> dict:
        d = coerce_data(PortfolioData, data)
        selected = [i for i in range(len(d.assets)) if bit(assignments, var_name(i))]
        ret, var, score = _stats(d, selected)
        return {
            "holdings": [d.assets[i].name for i in selected],
            "selected_indices": selected,
            "n_selected": len(selected),
            "expected_return": ret,
            "variance": var,
            "risk_std": math.sqrt(max(var, 0.0)),
            "risk_adjusted_score": score,
            "meets_budget": len(selected) == int(d.budget_k),
        }

    def kpis(self, domain_solution: dict, data: Any) -> dict:
        d = coerce_data(PortfolioData, data)
        selected = list(domain_solution["selected_indices"])
        ret, var, score = _stats(d, selected)
        return {
            "expected_return": round(ret, 6),
            "portfolio_variance": round(var, 6),
            "portfolio_risk": round(math.sqrt(max(var, 0.0)), 6),
            "risk_adjusted_score": round(score, 6),
            "risk_aversion": float(d.risk_aversion),
            "n_selected": len(selected),
            "budget_k": int(d.budget_k),
            "n_assets": len(d.assets),
            "meets_budget": len(selected) == int(d.budget_k),
        }

    # ---- classical baseline --------------------------------------------------
    def baseline(
        self, data: Any, budget_s: float, seed: Optional[int]
    ) -> tuple[dict, str]:
        d = coerce_data(PortfolioData, data)
        n = len(d.assets)
        k = int(d.budget_k)
        lam = float(d.risk_aversion)
        r = np.array([float(a.expected_return) for a in d.assets], dtype=float)
        sigma = np.array(d.covariance, dtype=float)
        deadline = time.perf_counter() + max(float(budget_s), 0.0)

        def score(sel: list[int]) -> float:
            x = np.zeros(n)
            x[sel] = 1.0
            return float(r @ x - lam * (x @ sigma @ x))

        selected: list[int] = []
        while len(selected) < k:
            best_i, best_gain = -1, -math.inf
            for i in range(n):
                if i in selected:
                    continue
                cross = sum(sigma[i, j] + sigma[j, i] for j in selected)
                gain = float(r[i] - lam * (sigma[i, i] + cross))
                if gain > best_gain:
                    best_i, best_gain = i, gain
            selected.append(best_i)

        current = score(selected)
        improved = True
        while improved and time.perf_counter() <= deadline:
            improved = False
            best_swap: Optional[tuple[int, int]] = None
            best_score = current
            for out in list(selected):
                for inn in range(n):
                    if inn in selected:
                        continue
                    cand = [inn if s == out else s for s in selected]
                    val = score(cand)
                    if val > best_score + 1e-12:
                        best_swap, best_score = (out, inn), val
            if best_swap is not None:
                out, inn = best_swap
                selected = [inn if s == out else s for s in selected]
                current = best_score
                improved = True
        chosen = set(selected)
        assignments = {var_name(i): (1 if i in chosen else 0) for i in range(n)}
        return assignments, BASELINE_METHOD

    # ---- explanation ---------------------------------------------------------
    def render_explanation(
        self, domain_solution: dict, kpis: dict, quality: dict
    ) -> str:
        parts: list[str] = []
        holdings = list(domain_solution.get("holdings", []))
        n_sel, budget_k, n_assets = (
            kpis.get("n_selected"),
            kpis.get("budget_k"),
            kpis.get("n_assets"),
        )
        if is_number(n_sel) and is_number(n_assets):
            parts.append(
                f"Recommended holdings ({fmt_number(n_sel)} of "
                f"{fmt_number(n_assets)} assets): {join_names(holdings)}."
            )
        ret, var, risk = (
            kpis.get("expected_return"),
            kpis.get("portfolio_variance"),
            kpis.get("portfolio_risk"),
        )
        if is_number(ret) and is_number(var) and is_number(risk):
            parts.append(
                f"Expected return {fmt_number(ret)} with portfolio variance "
                f"{fmt_number(var)} (standard deviation {fmt_number(risk)})."
            )
        score, lam = kpis.get("risk_adjusted_score"), kpis.get("risk_aversion")
        if is_number(score) and is_number(lam):
            parts.append(
                f"At a risk aversion of {fmt_number(lam)} the risk-adjusted "
                f"score is {fmt_number(score)}."
            )
        if kpis.get("meets_budget") is False and is_number(budget_k):
            parts.append(
                f"Warning: the selection does not hold exactly "
                f"{fmt_number(budget_k)} assets; see the feasibility audit."
            )
        parts.extend(
            quality_sentences(
                quality,
                feasible=feasibility_verdict(domain_solution, quality),
                **answer_attribution(domain_solution),
            )
        )
        return " ".join(parts)
