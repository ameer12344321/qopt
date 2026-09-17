# Ground truth - `tsp_03_sarawak_six_stop`

**Six-stop loop, fifteen pairwise distances in prose**

- category: `template` | expected kind: `tsp` | grading mode: `exact_data`
- optimum: **1035.0** (minimize)

## Problem as the customer states it

> Our sales rep does a weekly loop out of Kuching, calling at Serian, Sri Aman, Sarikei, Sibu and Bintulu before heading home. One-way road distances in km are: Kuching-Serian 65, Kuching-Sri Aman 195, Kuching-Sarikei 265, Kuching-Sibu 300, Kuching-Bintulu 490, Serian-Sri Aman 130, Serian-Sarikei 200, Serian-Sibu 235, Serian-Bintulu 425, Sri Aman-Sarikei 110, Sri Aman-Sibu 145, Sri Aman-Bintulu 335, Sarikei-Sibu 60, Sarikei-Bintulu 235, Sibu-Bintulu 195. Give me the cheapest loop.

## Hand-derived model

### Expected `data`

```json
{
  "cities": [
    "Kuching",
    "Serian",
    "Sri Aman",
    "Sarikei",
    "Sibu",
    "Bintulu"
  ],
  "distance_matrix": [
    [
      0,
      65,
      195,
      265,
      300,
      490
    ],
    [
      65,
      0,
      130,
      200,
      235,
      425
    ],
    [
      195,
      130,
      0,
      110,
      145,
      335
    ],
    [
      265,
      200,
      110,
      0,
      60,
      235
    ],
    [
      300,
      235,
      145,
      60,
      0,
      195
    ],
    [
      490,
      425,
      335,
      235,
      195,
      0
    ]
  ]
}
```

## Derivation of the optimum

Six cities in first-mention order (Kuching, Serian, Sri Aman, Sarikei, Sibu,
Bintulu); fifteen prose figures fill the 6x6 symmetric matrix. Optimum (36 binary variables, above the
runner's brute-force cap):

Kuching - Serian - Sri Aman - Sarikei - Bintulu - Sibu - Kuching
= 65 + 130 + 110 + 235 + 195 + 300 = **1035 km**.


> Kuching -> Serian -> Sri Aman -> Sarikei -> Bintulu -> Sibu -> Kuching = 65+130+110+235+195+300. 36 binary variables, above the runner's brute-force cap.

## Why this is the right model

This is the volume case: fifteen figures have to land in thirty specific cells,
and the failure mode under test is a single transposed or shifted entry, which leaves a perfectly
valid TSP instance whose answer is wrong. Because a human cannot eyeball a 6x6 matrix reliably, the
runner compares cell by cell keyed on the city NAMES rather than on position, so a model that lists
the cities in a different order but fills the matrix consistently still passes - the check is on the
mathematics, not on the presentation.

## What the runner enforces

Required assumptions (each group needs one matching phrase, in text the MODEL wrote - the template's own boilerplate is subtracted first):

- one of: `symmetric`, `both direction`, `either direction`, `same figure`, `same in both`
- one of: `closed`, `return`, `round trip`, `loop`, `back to`, `home`

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: (none) (0 and 1 are always allowed as structural constants).

## Case note

Volume test: fifteen figures to place in the right cells of a 6x6 matrix. The classic failure is a transposed or shifted cell, which the exact data diff catches.
