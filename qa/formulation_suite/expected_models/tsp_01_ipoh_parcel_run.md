# Ground truth - `tsp_01_ipoh_parcel_run`

**Four-stop parcel round trip, all distances in the text**

- category: `template` | expected kind: `tsp` | grading mode: `exact_data`
- optimum: **315.0** (minimize)

## Problem as the customer states it

> A parcel run leaves Ipoh and must call at Taiping, Kampar and Teluk Intan exactly once each before returning to Ipoh. Road distances in km: Ipoh-Taiping 80, Ipoh-Kampar 40, Ipoh-Teluk Intan 90, Taiping-Kampar 115, Taiping-Teluk Intan 130, Kampar-Teluk Intan 65. What is the shortest round trip?

## Hand-derived model

### Expected `data`

```json
{
  "cities": [
    "Ipoh",
    "Taiping",
    "Kampar",
    "Teluk Intan"
  ],
  "distance_matrix": [
    [
      0,
      80,
      40,
      90
    ],
    [
      80,
      0,
      115,
      130
    ],
    [
      40,
      115,
      0,
      65
    ],
    [
      90,
      130,
      65,
      0
    ]
  ]
}
```

## Derivation of the optimum

Four cities, so `TspData` with a 4x4 symmetric matrix, zero diagonal, in first-mention
order Ipoh, Taiping, Kampar, Teluk Intan. Six figures fill twelve off-diagonal cells.

Optimum by enumerating the three distinct tours (fix Ipoh, take each cyclic order once):

| tour | legs | total |
|---|---|---|
| Ipoh - Taiping - Kampar - Teluk Intan - Ipoh | 80+115+65+90 | 350 |
| **Ipoh - Taiping - Teluk Intan - Kampar - Ipoh** | 80+130+65+40 | **315** |
| Ipoh - Kampar - Taiping - Teluk Intan - Ipoh | 40+115+130+90 | 375 |


> Ipoh->Taiping->Teluk Intan->Kampar->Ipoh = 80+130+65+40 = 315.

## Why this is the right model

The text gives one figure per unordered pair and never distinguishes an outbound
from a return leg, so the only faithful reading is a symmetric matrix; the phrase "before returning to
Ipoh" fixes the closed loop, and "exactly once each" fixes the Hamiltonian requirement - which is
precisely the tsp template's contract, so a template instance rather than a generic model is correct
here. Both readings the model had to commit to (symmetry and the closed loop) are choices the customer
did not state explicitly, which is why the case requires them to appear in `assumptions`: an
undeclared symmetry assumption is the difference between a model the customer can check and one they
have to trust.

## What the runner enforces

Required assumptions (each group needs one matching phrase, in text the MODEL wrote - the template's own boilerplate is subtracted first):

- one of: `symmetric`, `both direction`, `either direction`, `same figure`, `same in both`
- one of: `closed`, `return`, `round trip`, `loop`, `back to`

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: (none) (0 and 1 are always allowed as structural constants).

## Case note

Baseline extraction test: one figure per pair, symmetric matrix, zero diagonal. Zero on the diagonal is a structural constant, not an extracted number, so 0 is on the global allowlist of the invented-number check.
