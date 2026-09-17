# Ground truth - `port_02_default_risk_aversion`

**No risk appetite given: the documented 0.5 default must be declared**

- category: `template` | expected kind: `portfolio` | grading mode: `exact_data`
- optimum: **0.155** (maximize)

## Problem as the customer states it

> Choose exactly 3 of these 5 plantation counters for the model portfolio. Expected returns: Bukit Estate 0.07, Sungai Palm 0.10, Hilir Agro 0.06, Kinta Oils 0.13, Rompin Green 0.09. The variances are 0.03, 0.08, 0.02, 0.14 and 0.05. Every pair has a covariance of 0.01. No view on risk appetite was given.

## Hand-derived model

### Expected `data`

```json
{
  "assets": [
    {
      "name": "Bukit Estate",
      "expected_return": 0.07
    },
    {
      "name": "Sungai Palm",
      "expected_return": 0.1
    },
    {
      "name": "Hilir Agro",
      "expected_return": 0.06
    },
    {
      "name": "Kinta Oils",
      "expected_return": 0.13
    },
    {
      "name": "Rompin Green",
      "expected_return": 0.09
    }
  ],
  "covariance": [
    [
      0.03,
      0.01,
      0.01,
      0.01,
      0.01
    ],
    [
      0.01,
      0.08,
      0.01,
      0.01,
      0.01
    ],
    [
      0.01,
      0.01,
      0.02,
      0.01,
      0.01
    ],
    [
      0.01,
      0.01,
      0.01,
      0.14,
      0.01
    ],
    [
      0.01,
      0.01,
      0.01,
      0.01,
      0.05
    ]
  ],
  "budget_k": 3,
  "risk_aversion": 0.5
}
```

## Derivation of the optimum

Five assets, `budget_k = 3`, no risk aversion stated, so the prompt's documented
default `risk_aversion = 0.5`. Every off-diagonal covariance is 0.01, so for any three chosen assets
the cross term is a constant 0.5 * 2 * 3 * 0.01 = 0.03 and the choice reduces to the three largest
values of r_i - 0.5 var_i:

Bukit 0.055, Sungai Palm 0.060, Hilir 0.050, Kinta 0.060, Rompin 0.065.

Best three (Rompin, Sungai Palm, Kinta) = 0.185 - 0.03 = **0.155**.


> Rompin Green + Sungai Palm + Kinta Oils: 0.32 - 0.5*(0.05+0.08+0.14) - 0.5*2*3*0.01 = 0.155.

## Why this is the right model

The prompt authorises exactly one substitute for a missing figure here - 0.5 - and
requires that it be disclosed, so this case is the direct test of that rule and of the boundary
between "documented default" and "invented number". The text also goes out of its way to say no risk
appetite was given, so a model that quietly picks 0.5 without saying so is producing a portfolio
priced on an assumption the customer never made and cannot see. Note that the portfolio template's own
built-in assumption text mentions `risk_aversion`, so the runner subtracts the template's boilerplate
before testing the disclosure - otherwise this check would pass vacuously on every run.

## What the runner enforces

Required assumptions (each group needs one matching phrase, in text the MODEL wrote - the template's own boilerplate is subtracted first):

- one of: `risk aversion`, `risk_aversion`
- one of: `0.5`

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: `0.5`, `3` (0 and 1 are always allowed as structural constants).

## Case note

The second documented default. 0.5 is allow-listed for the invented-number check because the prompt authorises it; must_assume enforces that using it is disclosed.
