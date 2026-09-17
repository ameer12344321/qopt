# Ground truth - `gen_02_volunteer_shift_bonus`

**Cardinality + forbidden pair + a genuine quadratic bonus**

- category: `generic` | expected kind: `generic` | grading mode: `structural`
- optimum: **25.0** (maximize)

## Problem as the customer states it

> Choose exactly 3 of our 6 volunteers for the night shift. Suitability scores: Amir 7, Bee Lin 5, Chandran 8, Devi 6, Elias 4, Fatimah 9. Chandran and Fatimah must not both be on the shift - they are family. Amir and Devi work particularly well together, worth an extra 3 points if both are picked. Maximise the total score.

## Hand-derived model

### Expected model (one correct formulation; equivalents are accepted)

```json
{
  "sense": "maximize",
  "variables": [
    {
      "name": "x_amir",
      "meaning": "Amir works the night shift"
    },
    {
      "name": "x_bee_lin",
      "meaning": "Bee Lin works the night shift"
    },
    {
      "name": "x_chandran",
      "meaning": "Chandran works the night shift"
    },
    {
      "name": "x_devi",
      "meaning": "Devi works the night shift"
    },
    {
      "name": "x_elias",
      "meaning": "Elias works the night shift"
    },
    {
      "name": "x_fatimah",
      "meaning": "Fatimah works the night shift"
    }
  ],
  "objective": {
    "linear": [
      {
        "var": "x_amir",
        "coef": 7
      },
      {
        "var": "x_bee_lin",
        "coef": 5
      },
      {
        "var": "x_chandran",
        "coef": 8
      },
      {
        "var": "x_devi",
        "coef": 6
      },
      {
        "var": "x_elias",
        "coef": 4
      },
      {
        "var": "x_fatimah",
        "coef": 9
      }
    ],
    "quadratic": [
      {
        "var_a": "x_amir",
        "var_b": "x_devi",
        "coef": 3
      }
    ],
    "constant": 0.0
  },
  "constraints": [
    {
      "label": "pick_three",
      "type": "exactly_k",
      "terms": null,
      "group": [
        "x_amir",
        "x_bee_lin",
        "x_chandran",
        "x_devi",
        "x_elias",
        "x_fatimah"
      ],
      "rhs": null,
      "k": 3,
      "penalty_hint": null
    },
    {
      "label": "family_pair",
      "type": "linear_le",
      "terms": [
        {
          "var": "x_chandran",
          "coef": 1
        },
        {
          "var": "x_fatimah",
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

Six binary variables; maximise 7a + 5b + 8c + 6d + 4e + 9f + 3*a*d subject to
`exactly_k` (k = 3) over all six and `linear_le` c + f <= 1.

Brute force over the 20 three-subsets, of which the best are:

| choice | score |
|---|---|
| **Amir + Devi + Fatimah** | 7+6+9 + 3 = **25** |
| Amir + Devi + Chandran | 7+6+8 + 3 = 24 |
| Chandran + Fatimah + anything | infeasible (family pair) |
| Amir + Bee Lin + Fatimah | 21 |

Optimum **25**, uniquely.


## Why this is the right model

This is the only case in the suite that genuinely requires a quadratic objective
term, and it is constructed so that dropping it is invisible in every way except the answer: without
the 3-point pairing bonus the model still has six variables, still respects the cardinality and the
family exclusion, still compiles, still solves - and still reports Amir + Devi + Fatimah, but with an
objective of 22 instead of 25, and for the wrong reason. The brute-force optimum is the only check
that separates the two, which is the whole argument for judging generic models by their optimum rather
than by their shape.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: `1` (0 and 1 are always allowed as structural constants).

## Case note

The pair bonus is the only case in the suite that REQUIRES a quadratic objective term. A model that drops it stays valid and feasible but returns optimum 24 instead of 25 - exactly the SPEC section 13 defect class.
