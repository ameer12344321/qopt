"""Max-cut template (SPEC sections 2, 4.5, 4.6): two-way partitioning.

Model (n nodes => n binaries, n >= 2, bounded by QOPT_MAX_VARS, no constraints)::

    x_{i} = 1  iff node i is on side B (0 => side A)
    maximize  sum_{(u,v,w) in edges} w * (x_u + x_v - 2 * x_u * x_v)

which is the total weight of edges whose endpoints lie on different sides.
Per-node linear coefficients and per-pair quadratic coefficients are
accumulated (parallel edges merge) exactly, in the rationals the weights
denote (``snap_fraction``), cast to float once, emitted in node-index order
with the lower index first, and exact zeros are dropped.  Self-loops can never be cut
and are ignored; a graph with no cuttable edge is an empty model and raises
``FormulationInvalidError`` (code ``EMPTY_MODEL``) up front.

Baseline: greedy placement (each node joins the side that cuts more weight
against the nodes already placed) followed by steepest single-node flips,
then a small number of seeded random restarts of the same local search
(``numpy.random.default_rng(seed)``); the best partition is returned.
Deterministic for a given seed when the budget is not exhausted.
"""

from __future__ import annotations

import copy
import time
from fractions import Fraction
from typing import Any, Optional

import numpy as np

from app.compiler.penalties import snap_fraction
from app.config import get_settings
from app.errors import FormulationInvalidError
from app.ir.model import (
    IR,
    DecodeSpec,
    LinearTerm,
    MaxCutData,
    Objective,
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

BASELINE_METHOD = "greedy_local_flip"
_RESTARTS = 4

EXAMPLE_DATA: dict = {
    "nodes": ["Cyberjaya", "Bangsar", "Shah Alam", "Putrajaya", "Klang"],
    "edges": [
        {"u": "Cyberjaya", "v": "Bangsar", "weight": 10},
        {"u": "Cyberjaya", "v": "Putrajaya", "weight": 8},
        {"u": "Bangsar", "v": "Shah Alam", "weight": 6},
        {"u": "Shah Alam", "v": "Klang", "weight": 7},
        {"u": "Putrajaya", "v": "Klang", "weight": 5},
        {"u": "Bangsar", "v": "Putrajaya", "weight": 4},
        {"u": "Cyberjaya", "v": "Shah Alam", "weight": 3},
    ],
}

DEMO_DATA: dict = {
    "nodes": [
        "Gelang Patah",
        "Skudai",
        "Senai",
        "Kulai",
        "Tebrau",
        "Pasir Gudang",
        "Ulu Tiram",
        "Kota Tinggi",
    ],
    "edges": [
        {"u": "Gelang Patah", "v": "Skudai", "weight": 12},
        {"u": "Skudai", "v": "Senai", "weight": 9},
        {"u": "Senai", "v": "Kulai", "weight": 11},
        {"u": "Skudai", "v": "Tebrau", "weight": 7},
        {"u": "Tebrau", "v": "Pasir Gudang", "weight": 10},
        {"u": "Tebrau", "v": "Ulu Tiram", "weight": 6},
        {"u": "Ulu Tiram", "v": "Kota Tinggi", "weight": 8},
        {"u": "Pasir Gudang", "v": "Kota Tinggi", "weight": 5},
        {"u": "Kulai", "v": "Ulu Tiram", "weight": 4},
        {"u": "Gelang Patah", "v": "Tebrau", "weight": 3},
        {"u": "Senai", "v": "Tebrau", "weight": 6},
        {"u": "Kulai", "v": "Kota Tinggi", "weight": 7},
        {"u": "Pasir Gudang", "v": "Ulu Tiram", "weight": 9},
    ],
}


def var_name(i: int) -> str:
    return f"x_{i}"


def _weight_matrix(d: MaxCutData) -> np.ndarray:
    n = len(d.nodes)
    idx = {name: i for i, name in enumerate(d.nodes)}
    w = np.zeros((n, n), dtype=float)
    for e in d.edges:
        u, v = idx[e.u], idx[e.v]
        if u == v:
            continue
        w[u, v] += float(e.weight)
        w[v, u] += float(e.weight)
    return w


def _cut_value(w: np.ndarray, x: np.ndarray) -> float:
    differ = x[:, None] != x[None, :]
    return float((np.triu(w, 1) * differ).sum())


def _local_flip(w: np.ndarray, x: np.ndarray, deadline: float) -> np.ndarray:
    x = x.copy()
    while time.perf_counter() <= deadline:
        same = x[:, None] == x[None, :]
        gains = (w * np.where(same, 1.0, -1.0)).sum(axis=1)
        i = int(np.argmax(gains))
        if gains[i] <= 1e-12:
            break
        x[i] = 1 - x[i]
    return x


def _greedy_start(w: np.ndarray) -> np.ndarray:
    n = w.shape[0]
    x = np.zeros(n, dtype=int)
    placed = np.zeros(n, dtype=bool)
    for i in range(n):
        cut_if_a = float((w[i] * (placed & (x == 1))).sum())
        cut_if_b = float((w[i] * (placed & (x == 0))).sum())
        x[i] = 1 if cut_if_b > cut_if_a else 0
        placed[i] = True
    return x


class MaxCutTemplate(ProblemTemplate):
    id = "maxcut"
    sense = "maximize"
    title = "Two-way network partition (max-cut)"
    description = (
        "Split nodes of a weighted network into two groups so that the total "
        "weight of links running between the groups is maximised: segmentation, "
        "redundancy planning, load splitting. One binary variable per node, so "
        "the node count is bounded by the deployment's QOPT_MAX_VARS."
    )
    industries = ["network engineering", "energy grids", "telecoms", "data centres"]
    data_model = MaxCutData

    @property
    def limits(self) -> dict[str, Any]:
        return {"min_nodes": 2, "max_nodes": int(get_settings().max_vars),
                "binaries": "one per node", **super().limits}
    example_text = (
        "Split our five data centres - Cyberjaya, Bangsar, Shah Alam, Putrajaya "
        "and Klang - into two groups so that the total capacity of links running "
        "between the two groups is as large as possible. Link capacities in "
        "Gbps: Cyberjaya-Bangsar 10, Cyberjaya-Putrajaya 8, Bangsar-Shah Alam 6, "
        "Shah Alam-Klang 7, Putrajaya-Klang 5, Bangsar-Putrajaya 4, "
        "Cyberjaya-Shah Alam 3."
    )
    example_formulation = {
        "kind": "maxcut",
        "data": copy.deepcopy(EXAMPLE_DATA),
        "assumptions": [
            "links are undirected and their capacity counts once when cut",
            "group sizes are unconstrained",
        ],
    }

    def demo_data(self) -> dict:
        return copy.deepcopy(DEMO_DATA)

    # ---- IR ------------------------------------------------------------------
    def build_ir(self, data: Any) -> IR:
        d = coerce_data(MaxCutData, data)
        n = len(d.nodes)
        idx = {name: i for i, name in enumerate(d.nodes)}
        # Fold exactly, in the rationals the weights DENOTE (``snap_fraction``:
        # 4.27 and its float-noise twin 4.2700000000000005 both mean 427/100),
        # and cast once per coefficient.  Float ``+=`` here left about a third
        # of the node sums one ulp off the decimal they were meant to be, which
        # the compiler then could not snap — clean decimal data lost its
        # certificate before it ever reached the compiler.
        snap = get_settings().snap_max_denom
        zero = Fraction(0)
        lin: list[Fraction] = [zero] * n
        quad: dict[tuple[int, int], Fraction] = {}
        for e in d.edges:
            u, v = idx[e.u], idx[e.v]
            w = snap_fraction(e.weight, snap)
            if u == v or w == 0:
                continue
            lin[u] += w
            lin[v] += w
            key = (min(u, v), max(u, v))
            quad[key] = quad.get(key, zero) - 2 * w
        linear = [
            LinearTerm(var=var_name(i), coef=float(lin[i])) for i in range(n) if lin[i] != 0
        ]
        quadratic = [
            QuadraticTerm(var_a=var_name(a), var_b=var_name(b), coef=float(quad[(a, b)]))
            for (a, b) in sorted(quad)
            if quad[(a, b)] != 0
        ]
        if not linear and not quadratic:
            raise FormulationInvalidError(
                "maxcut needs at least one weighted edge between two distinct nodes",
                stage="formulating",
                errors=[
                    {
                        "code": "EMPTY_MODEL",
                        "path": "data.edges",
                        "message": "no cuttable edge: every edge is a self-loop, "
                        "has zero weight, or cancels out",
                    }
                ],
            )
        variables = [
            Variable(name=var_name(i), meaning=f"node {name} is on side B")
            for i, name in enumerate(d.nodes)
        ]
        return IR(
            problem_type="maxcut",
            sense="maximize",
            variables=variables,
            objective=Objective(linear=linear, quadratic=quadratic),
            constraints=[],
            decode_spec=DecodeSpec(
                shape="partition",
                labels={
                    "nodes": list(d.nodes),
                    "var_name": "x_{node_index}",
                    "sides": {"0": "A", "1": "B"},
                },
            ),
            assumptions=[
                "edges are undirected; a cut edge counts its weight once",
                "self-loops cannot be cut and are ignored",
                "group sizes are not constrained",
            ],
            provenance=Provenance(source="template"),
        )

    def size_estimate(self, data: Any) -> int:
        return len(coerce_data(MaxCutData, data).nodes)

    # ---- decode / KPIs -------------------------------------------------------
    def decode(self, assignments: dict[str, int], data: Any) -> dict:
        d = coerce_data(MaxCutData, data)
        side = {name: bit(assignments, var_name(i)) for i, name in enumerate(d.nodes)}
        cut_edges = [
            [e.u, e.v, float(e.weight)]
            for e in d.edges
            if e.u != e.v and side[e.u] != side[e.v]
        ]
        return {
            "side_a": [name for name in d.nodes if side[name] == 0],
            "side_b": [name for name in d.nodes if side[name] == 1],
            "side": {name: ("B" if side[name] else "A") for name in d.nodes},
            "cut_edges": cut_edges,
            "cut_weight": sum(w for _, _, w in cut_edges),
            "n_cut_edges": len(cut_edges),
        }

    def kpis(self, domain_solution: dict, data: Any) -> dict:
        d = coerce_data(MaxCutData, data)
        on_b = set(domain_solution["side_b"])
        real_edges = [e for e in d.edges if e.u != e.v]
        cut = [e for e in real_edges if (e.u in on_b) != (e.v in on_b)]
        cut_weight = sum(float(e.weight) for e in cut)
        total_weight = sum(float(e.weight) for e in real_edges)
        pct = round(100.0 * cut_weight / total_weight, 2) if total_weight > 0 else 0.0
        return {
            "cut_weight": round(cut_weight, 6),
            "total_edge_weight": round(total_weight, 6),
            "cut_weight_pct": pct,
            "n_cut_edges": len(cut),
            "n_edges": len(real_edges),
            "n_nodes": len(d.nodes),
            "side_a_size": len(d.nodes) - len(on_b),
            "side_b_size": len(on_b),
        }

    # ---- classical baseline --------------------------------------------------
    def baseline(
        self, data: Any, budget_s: float, seed: Optional[int]
    ) -> tuple[dict, str]:
        d = coerce_data(MaxCutData, data)
        w = _weight_matrix(d)
        n = w.shape[0]
        deadline = time.perf_counter() + max(float(budget_s), 0.0)
        best = _local_flip(w, _greedy_start(w), deadline)
        best_cut = _cut_value(w, best)
        rng = np.random.default_rng(0 if seed is None else int(seed))
        for _ in range(_RESTARTS):
            if time.perf_counter() > deadline:
                break
            cand = _local_flip(w, rng.integers(0, 2, size=n), deadline)
            cut = _cut_value(w, cand)
            if cut > best_cut + 1e-12:
                best, best_cut = cand, cut
        assignments = {var_name(i): int(best[i]) for i in range(n)}
        return assignments, BASELINE_METHOD

    # ---- explanation ---------------------------------------------------------
    def render_explanation(
        self, domain_solution: dict, kpis: dict, quality: dict
    ) -> str:
        parts: list[str] = []
        side_a = list(domain_solution.get("side_a", []))
        side_b = list(domain_solution.get("side_b", []))
        parts.append(
            f"Recommended split - group A: {join_names(side_a)}; "
            f"group B: {join_names(side_b)}."
        )
        cut, n_cut, n_edges = (
            kpis.get("cut_weight"),
            kpis.get("n_cut_edges"),
            kpis.get("n_edges"),
        )
        if is_number(cut) and is_number(n_cut) and is_number(n_edges):
            parts.append(
                f"The split separates {fmt_number(n_cut)} of the "
                f"{fmt_number(n_edges)} links, with a combined cut weight of "
                f"{fmt_number(cut)}."
            )
        total, pct = kpis.get("total_edge_weight"), kpis.get("cut_weight_pct")
        if is_number(total) and is_number(pct):
            parts.append(
                f"That is {fmt_number(pct)}% of the total link weight of "
                f"{fmt_number(total)}."
            )
        parts.extend(
            quality_sentences(
                quality,
                feasible=feasibility_verdict(
                    domain_solution, quality, unconstrained=True
                ),
                **answer_attribution(domain_solution),
            )
        )
        return " ".join(parts)
