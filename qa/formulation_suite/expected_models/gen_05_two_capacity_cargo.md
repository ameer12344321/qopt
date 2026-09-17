# Ground truth - `gen_05_two_capacity_cargo`

**Knapsack with TWO capacities - the template near-miss**

- category: `generic` | expected kind: `generic` | grading mode: `structural`
- optimum: **900.0** (maximize)

## Problem as the customer states it

> A van has 60 kg of weight capacity and 5 cubic metres of load space. Cargo options: aquarium pumps 20 kg and 1 cubic metre, worth RM 300; ceramic tiles 30 kg and 1 cubic metre, worth RM 250; rattan furniture 15 kg and 3 cubic metres, worth RM 400; canned food 25 kg and 1 cubic metre, worth RM 200; batik textiles 10 kg and 2 cubic metres, worth RM 350. Both limits must be respected. Which cargo maximises the value carried?

## Hand-derived model

### Expected model (one correct formulation; equivalents are accepted)

```json
{
  "sense": "maximize",
  "variables": [
    {
      "name": "take_pumps",
      "meaning": "load the aquarium pumps"
    },
    {
      "name": "take_tiles",
      "meaning": "load the ceramic tiles"
    },
    {
      "name": "take_rattan",
      "meaning": "load the rattan furniture"
    },
    {
      "name": "take_canned",
      "meaning": "load the canned food"
    },
    {
      "name": "take_batik",
      "meaning": "load the batik textiles"
    }
  ],
  "objective": {
    "linear": [
      {
        "var": "take_pumps",
        "coef": 300
      },
      {
        "var": "take_tiles",
        "coef": 250
      },
      {
        "var": "take_rattan",
        "coef": 400
      },
      {
        "var": "take_canned",
        "coef": 200
      },
      {
        "var": "take_batik",
        "coef": 350
      }
    ],
    "quadratic": [],
    "constant": 0.0
  },
  "constraints": [
    {
      "label": "weight_limit",
      "type": "linear_le",
      "terms": [
        {
          "var": "take_pumps",
          "coef": 20
        },
        {
          "var": "take_tiles",
          "coef": 30
        },
        {
          "var": "take_rattan",
          "coef": 15
        },
        {
          "var": "take_canned",
          "coef": 25
        },
        {
          "var": "take_batik",
          "coef": 10
        }
      ],
      "group": null,
      "rhs": 60,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "volume_limit",
      "type": "linear_le",
      "terms": [
        {
          "var": "take_pumps",
          "coef": 1
        },
        {
          "var": "take_tiles",
          "coef": 1
        },
        {
          "var": "take_rattan",
          "coef": 3
        },
        {
          "var": "take_canned",
          "coef": 1
        },
        {
          "var": "take_batik",
          "coef": 2
        }
      ],
      "group": null,
      "rhs": 5,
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

Five binary variables; maximise 300p + 250t + 400r + 200c + 350b subject to TWO
`linear_le` constraints: weight 20p + 30t + 15r + 25c + 10b <= 60 and volume p + t + 3r + c + 2b <= 5.

| choice | kg | m3 | value |
|---|---|---|---|
| **pumps + rattan + canned food** | 60 | 5 | **900** |
| **pumps + tiles + batik** | 60 | 4 | **900** |
| pumps + batik + canned | 55 | 4 | 850 |
| rattan + batik | 25 | 5 | 750 |

Optimum **900**, attained by two different loads (a genuine tie, recorded so a reviewer is not
surprised by either). No four-item load fits: the four lightest items already weigh 70 kg.


## Why this is the right model

The knapsack template supports exactly one capacity, so a two-capacity problem
must go generic - and this is the case most likely to be answered with a template instance, because
four fifths of the text reads like a knapsack. Both failure modes are caught: returning kind
`knapsack` fails the kind check outright, and returning a generic model that keeps only the weight
limit still fails, because a weight-only model reaches 1050 (pumps + rattan + canned + batik at 70 kg,
which the volume limit forbids) instead of 900.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: (none) (0 and 1 are always allowed as structural constants).

## Case note

The knapsack template supports exactly ONE capacity. Returning kind 'knapsack' here drops a stated constraint; returning generic with only one of the two limits is the same defect one level down and is caught by the optimum (a weight-only model reaches 1050).
