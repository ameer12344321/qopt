# Ground truth - `gen_04_rnd_precedence`

**Budget + implication + mutual exclusion**

- category: `generic` | expected kind: `generic` | grading mode: `structural`
- optimum: **150000.0** (maximize)

## Problem as the customer states it

> We have RM 120,000 for research projects this year. Project Alpha costs RM 40,000 and returns RM 50,000; Project Beta costs RM 30,000 and returns RM 40,000; Project Gamma costs RM 50,000 and returns RM 60,000; Project Delta costs RM 20,000 and returns RM 30,000; Project Epsilon costs RM 60,000 and returns RM 70,000. Epsilon can only be funded if Alpha is also funded. Beta and Gamma are mutually exclusive - we can fund at most one of them. Maximise the total return.

## Hand-derived model

### Expected model (one correct formulation; equivalents are accepted)

```json
{
  "sense": "maximize",
  "variables": [
    {
      "name": "fund_alpha",
      "meaning": "fund Project Alpha"
    },
    {
      "name": "fund_beta",
      "meaning": "fund Project Beta"
    },
    {
      "name": "fund_gamma",
      "meaning": "fund Project Gamma"
    },
    {
      "name": "fund_delta",
      "meaning": "fund Project Delta"
    },
    {
      "name": "fund_epsilon",
      "meaning": "fund Project Epsilon"
    }
  ],
  "objective": {
    "linear": [
      {
        "var": "fund_alpha",
        "coef": 50000
      },
      {
        "var": "fund_beta",
        "coef": 40000
      },
      {
        "var": "fund_gamma",
        "coef": 60000
      },
      {
        "var": "fund_delta",
        "coef": 30000
      },
      {
        "var": "fund_epsilon",
        "coef": 70000
      }
    ],
    "quadratic": [],
    "constant": 0.0
  },
  "constraints": [
    {
      "label": "budget",
      "type": "linear_le",
      "terms": [
        {
          "var": "fund_alpha",
          "coef": 40000
        },
        {
          "var": "fund_beta",
          "coef": 30000
        },
        {
          "var": "fund_gamma",
          "coef": 50000
        },
        {
          "var": "fund_delta",
          "coef": 20000
        },
        {
          "var": "fund_epsilon",
          "coef": 60000
        }
      ],
      "group": null,
      "rhs": 120000,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "epsilon_requires_alpha",
      "type": "linear_le",
      "terms": [
        {
          "var": "fund_epsilon",
          "coef": 1
        },
        {
          "var": "fund_alpha",
          "coef": -1
        }
      ],
      "group": null,
      "rhs": 0,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "beta_xor_gamma",
      "type": "linear_le",
      "terms": [
        {
          "var": "fund_beta",
          "coef": 1
        },
        {
          "var": "fund_gamma",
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

Five binary variables; maximise 50000a + 40000b + 60000g + 30000d + 70000e subject to
a budget `linear_le` (40000a + 30000b + 50000g + 20000d + 60000e <= 120000), an implication
`linear_le` (e - a <= 0) and an exclusion `linear_le` (b + g <= 1).

| choice | cost | return |
|---|---|---|
| **Alpha + Delta + Epsilon** | 40+20+60 = 120k | **150000** |
| Alpha + Gamma + Delta | 40+50+20 = 110k | 140000 |
| Alpha + Beta + Delta | 40+30+20 =  90k | 120000 |
| Alpha + Beta + Epsilon | 130k | infeasible |

Optimum **150000**.


## Why this is the right model

The first two sentences describe a textbook knapsack and the last two make it
impossible: "Epsilon only if Alpha" and "at most one of Beta and Gamma" cannot be expressed in
`KnapsackData`, which carries items and a single capacity and nothing else. The correct answer is
therefore `generic` with all three constraints, and the diagnostic value of the case is what a model
does under the pull of an almost-fitting template: emitting knapsack here scores 160000 by funding
Gamma and Epsilon together without Alpha, an answer that is feasible for the model it built and
forbidden by the customer's problem.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: `1` (0 and 1 are always allowed as structural constants).

## Case note

Looks like a knapsack until the implication and the exclusion arrive; both are outside the knapsack template, so the correct answer is generic. Returning kind 'knapsack' here means two stated constraints were silently dropped.
