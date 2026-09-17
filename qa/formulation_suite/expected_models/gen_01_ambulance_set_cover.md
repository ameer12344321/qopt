# Ground truth - `gen_01_ambulance_set_cover`

**Set cover: minimise base cost, every district covered at least once**

- category: `generic` | expected kind: `generic` | grading mode: `structural`
- optimum: **7000.0** (minimize)

## Problem as the customer states it

> Four districts - Batu Lintang, Padungan, Tabuan and Matang - must each be covered by at least one ambulance base. We can open any of four candidate bases. Base Alpha covers Batu Lintang and Padungan and costs RM 5,000 a month. Base Bravo covers Padungan and Tabuan and costs RM 4,000. Base Charlie covers Tabuan and Matang and costs RM 6,000. Base Delta covers Batu Lintang and Matang and costs RM 3,000. Open the cheapest set of bases that covers every district.

## Hand-derived model

### Expected model (one correct formulation; equivalents are accepted)

```json
{
  "sense": "minimize",
  "variables": [
    {
      "name": "open_alpha",
      "meaning": "open Base Alpha"
    },
    {
      "name": "open_bravo",
      "meaning": "open Base Bravo"
    },
    {
      "name": "open_charlie",
      "meaning": "open Base Charlie"
    },
    {
      "name": "open_delta",
      "meaning": "open Base Delta"
    }
  ],
  "objective": {
    "linear": [
      {
        "var": "open_alpha",
        "coef": 5000
      },
      {
        "var": "open_bravo",
        "coef": 4000
      },
      {
        "var": "open_charlie",
        "coef": 6000
      },
      {
        "var": "open_delta",
        "coef": 3000
      }
    ],
    "quadratic": [],
    "constant": 0.0
  },
  "constraints": [
    {
      "label": "cover_batu_lintang",
      "type": "linear_ge",
      "terms": [
        {
          "var": "open_alpha",
          "coef": 1
        },
        {
          "var": "open_delta",
          "coef": 1
        }
      ],
      "group": null,
      "rhs": 1,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "cover_padungan",
      "type": "linear_ge",
      "terms": [
        {
          "var": "open_alpha",
          "coef": 1
        },
        {
          "var": "open_bravo",
          "coef": 1
        }
      ],
      "group": null,
      "rhs": 1,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "cover_tabuan",
      "type": "linear_ge",
      "terms": [
        {
          "var": "open_bravo",
          "coef": 1
        },
        {
          "var": "open_charlie",
          "coef": 1
        }
      ],
      "group": null,
      "rhs": 1,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "cover_matang",
      "type": "linear_ge",
      "terms": [
        {
          "var": "open_charlie",
          "coef": 1
        },
        {
          "var": "open_delta",
          "coef": 1
        }
      ],
      "group": null,
      "rhs": 1,
      "k": null,
      "penalty_hint": null
    }
  ],
  "decode_spec": {
    "shape": "selection"
  }
}
```

## Derivation of the optimum

Four binary variables, one per candidate base; minimise 5000a + 4000b + 6000c +
3000d subject to four `linear_ge` coverage constraints with rhs 1
(Batu Lintang: a+d, Padungan: a+b, Tabuan: b+c, Matang: c+d).

Brute force over all 16 subsets:

| subset | covers | cost |
|---|---|---|
| Alpha + Charlie | all four | 11000 |
| **Bravo + Delta** | all four | **7000** |
| Alpha + Delta | misses Tabuan | - |
| Charlie + Delta | misses Padungan | - |
| Alpha + Bravo | misses Matang | - |
| Bravo + Charlie | misses Batu Lintang | - |

Optimum **7000** (Bravo + Delta), unique among feasible subsets; every three-base set costs at least
12000.


## Why this is the right model

"Covered by at least one" is a `linear_ge` covering constraint, which none of the
five templates express - knapsack has a single upper-bound capacity, scheduling has one-hot assignment
- so `generic` is the correct route, and returning any template kind here means a stated requirement
was dropped. Because two different modellers would name these variables differently, the case is
graded on the brute-force optimum of the returned IR rather than on its text: any model whose feasible
set has minimum cost 7000 is accepted, which is the only fair way to judge a hand-built model.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: `1` (0 and 1 are always allowed as structural constants).

## Case note

No template covers 'at least one of' covering constraints, so this must route to generic. Judged by brute-force optimum (7000, Bravo + Delta), so any equivalent variable naming passes.
