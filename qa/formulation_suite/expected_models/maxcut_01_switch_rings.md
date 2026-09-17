# Ground truth - `maxcut_01_switch_rings`

**Six switches into two rings, weighted links**

- category: `template` | expected kind: `maxcut` | grading mode: `exact_data`
- optimum: **68.0** (maximize)

## Problem as the customer states it

> Split our six regional switches - Ampang, Cheras, Setapak, Kepong, Puchong and Damansara - into two rings so the total capacity of the links crossing between the rings is as large as possible. Link capacities in Gbps: Ampang-Cheras 14, Ampang-Setapak 9, Cheras-Kepong 11, Setapak-Kepong 6, Kepong-Puchong 12, Puchong-Damansara 8, Cheras-Damansara 5, Ampang-Puchong 3, Setapak-Puchong 4.

## Hand-derived model

### Expected `data`

```json
{
  "nodes": [
    "Ampang",
    "Cheras",
    "Setapak",
    "Kepong",
    "Puchong",
    "Damansara"
  ],
  "edges": [
    {
      "u": "Ampang",
      "v": "Cheras",
      "weight": 14
    },
    {
      "u": "Ampang",
      "v": "Setapak",
      "weight": 9
    },
    {
      "u": "Cheras",
      "v": "Kepong",
      "weight": 11
    },
    {
      "u": "Setapak",
      "v": "Kepong",
      "weight": 6
    },
    {
      "u": "Kepong",
      "v": "Puchong",
      "weight": 12
    },
    {
      "u": "Puchong",
      "v": "Damansara",
      "weight": 8
    },
    {
      "u": "Cheras",
      "v": "Damansara",
      "weight": 5
    },
    {
      "u": "Ampang",
      "v": "Puchong",
      "weight": 3
    },
    {
      "u": "Setapak",
      "v": "Puchong",
      "weight": 4
    }
  ]
}
```

## Derivation of the optimum

Six nodes, nine weighted undirected edges, total weight 72.

Optimum: {Ampang, Kepong, Damansara} | {Cheras, Setapak, Puchong} cuts every edge except
Setapak-Puchong, giving 72 - 4 = **68 Gbps**. That is optimal because the triangle
Setapak-Puchong-Kepong is an odd cycle, so any two-way split must leave at least one of its three
edges uncut, and the cheapest of those is Setapak-Puchong at 4.


## Why this is the right model

The problem statement is a max-cut in customer language ("split into two rings so
the capacity crossing between them is as large as possible") and every figure needed is present, so
the maxcut template is correct. The instance is deliberately non-bipartite: had it been bipartite the
optimum would simply equal the total edge weight, and a reviewer could not tell a correct model from
one that had lost an edge. Here a dropped or mis-weighted edge moves the optimum, so the brute-force
check has real discriminating power.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: (none) (0 and 1 are always allowed as structural constants).

## Case note

Nine weighted edges, one odd cycle (Setapak-Puchong-Kepong) so the instance is not bipartite and the optimum is a real cut value rather than the total edge weight.
