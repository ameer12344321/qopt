# Ground truth - `tsp_02_sabah_partial_data`

**Five-stop round trip with the distance matrix supplied as data**

- category: `template` | expected kind: `tsp` | grading mode: `exact_data`
- optimum: **552.0** (minimize)

## Problem as the customer states it

> Plan the shortest round trip for our Sabah service van. It must visit Kota Kinabalu, Tuaran, Papar, Ranau and Kudat once each and come back to where it started. The road distance matrix is attached in the same city order.

### Supplied `data` (authoritative)

```json
{
  "cities": [
    "Kota Kinabalu",
    "Tuaran",
    "Papar",
    "Ranau",
    "Kudat"
  ],
  "distance_matrix": [
    [
      0,
      34,
      38,
      110,
      190
    ],
    [
      34,
      0,
      70,
      90,
      160
    ],
    [
      38,
      70,
      0,
      145,
      225
    ],
    [
      110,
      90,
      145,
      0,
      175
    ],
    [
      190,
      160,
      225,
      175,
      0
    ]
  ]
}
```

## Hand-derived model

### Expected `data`

```json
{
  "cities": [
    "Kota Kinabalu",
    "Tuaran",
    "Papar",
    "Ranau",
    "Kudat"
  ],
  "distance_matrix": [
    [
      0,
      34,
      38,
      110,
      190
    ],
    [
      34,
      0,
      70,
      90,
      160
    ],
    [
      38,
      70,
      0,
      145,
      225
    ],
    [
      110,
      90,
      145,
      0,
      175
    ],
    [
      190,
      160,
      225,
      175,
      0
    ]
  ]
}
```

## Derivation of the optimum

The whole `TspData` payload is supplied as `data`; the ground truth is that payload,
unchanged. Optimum (25 binary variables, above the runner's brute-force cap, so this is recorded but
not machine-verified during a run):

Kota Kinabalu - Tuaran - Kudat - Ranau - Papar - Kota Kinabalu = 34 + 160 + 175 + 145 + 38 = **552 km**.


> Kota Kinabalu -> Tuaran -> Kudat -> Ranau -> Papar -> Kota Kinabalu = 34+160+175+145+38. 25 binary variables, above the runner's brute-force cap, so the runner records this but cannot verify it.

## Why this is the right model

This case exists to test the `partial_data` contract rather than extraction: the
prompt says supplied data is authoritative and must merely be completed from the text, so every one of
the twenty-five supplied figures must reappear byte-identical in the formulation. A model that
"improves" a supplied matrix - symmetrising it differently, reordering the cities without reordering
the rows, or rounding - produces a formulation that is valid, compiles, and silently answers a
different question than the customer asked; nothing downstream can detect that, which is exactly the
SPEC section 13 defect class. The runner also re-runs `app.templates` lowering on the returned data
and compares it to the returned IR, so a server-side drift in the template code would surface here as
well.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: (none) (0 and 1 are always allowed as structural constants).

## Case note

partial_data path: the matrix is authoritative and must be copied through byte-exact. Any change to a supplied figure is a Critical finding even though every number is 'in the data'.
