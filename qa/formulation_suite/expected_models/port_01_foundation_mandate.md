# Ground truth - `port_01_foundation_mandate`

**Pick exactly 2 of 4, variances and covariances spelled out**

- category: `template` | expected kind: `portfolio` | grading mode: `exact_data`
- optimum: **0.1578** (maximize)

## Problem as the customer states it

> Pick exactly 2 of these 4 unit trusts for the foundation's mandate. Expected annual returns: Amanah Growth 0.09, Selangor Income 0.05, Sabah Resources 0.12, Nusantara Tech 0.15. Return variances are 0.05, 0.02, 0.10 and 0.18 respectively. Covariances: Growth-Income 0.012, Growth-Resources 0.021, Growth-Tech 0.033, Income-Resources 0.006, Income-Tech 0.011, Resources-Tech 0.047. Use a risk aversion of 0.3.

## Hand-derived model

### Expected `data`

```json
{
  "assets": [
    {
      "name": "Amanah Growth",
      "expected_return": 0.09
    },
    {
      "name": "Selangor Income",
      "expected_return": 0.05
    },
    {
      "name": "Sabah Resources",
      "expected_return": 0.12
    },
    {
      "name": "Nusantara Tech",
      "expected_return": 0.15
    }
  ],
  "covariance": [
    [
      0.05,
      0.012,
      0.021,
      0.033
    ],
    [
      0.012,
      0.02,
      0.006,
      0.011
    ],
    [
      0.021,
      0.006,
      0.1,
      0.047
    ],
    [
      0.033,
      0.011,
      0.047,
      0.18
    ]
  ],
  "budget_k": 2,
  "risk_aversion": 0.3
}
```

## Derivation of the optimum

Four assets, `budget_k = 2`, `risk_aversion = 0.3`. The four stated variances go on
the covariance diagonal and each stated covariance goes in both symmetric off-diagonal cells.

Objective for a pair {i,j} is r_i + r_j - 0.3 (S_ii + S_jj + 2 S_ij):

| pair | value |
|---|---|
| Growth + Income | 0.14 - 0.3(0.05+0.02+0.024) = 0.1118 |
| Growth + Resources | 0.21 - 0.3(0.05+0.10+0.042) = 0.1524 |
| Growth + Tech | 0.24 - 0.3(0.05+0.18+0.066) = 0.1512 |
| Income + Resources | 0.17 - 0.3(0.02+0.10+0.012) = 0.1304 |
| Income + Tech | 0.20 - 0.3(0.02+0.18+0.022) = 0.1334 |
| **Resources + Tech** | 0.27 - 0.3(0.10+0.18+0.094) = **0.1578** |


> Sabah Resources + Nusantara Tech: 0.12+0.15 - 0.3*(0.10+0.18+2*0.047) = 0.1578.

## Why this is the right model

The interesting failure here is structural rather than arithmetic: the variances
are given as a bare list ("0.05, 0.02, 0.10 and 0.18 respectively") and must land on the DIAGONAL of
the covariance matrix, while the covariances are named by shortened asset labels ("Growth-Income")
that have to be resolved back to the full asset names before they can be placed symmetrically. A model
that builds a covariance matrix with a zero diagonal, or that fills only the upper triangle, produces
a valid `PortfolioData` that passes every schema check and prices risk wrongly. The optimum is
sensitive to all of it, which is why it is recorded as the end-to-end check.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: `2` (0 and 1 are always allowed as structural constants).

## Case note

The variance list must land on the covariance DIAGONAL and each covariance in both off-diagonal cells. Assets are referred to by short name in the covariance sentence ('Growth-Income'), so the model has to resolve them back to the full asset names.
