# Ground truth - `knap_02_capex_budget`

**Capital budget selection: money is the capacity, thousands separators**

- category: `template` | expected kind: `knapsack` | grading mode: `exact_data`
- optimum: **93000.0** (maximize)

## Problem as the customer states it

> We have RM 250,000 of capital expenditure budget for next quarter. Shortlisted projects with cost and expected annual saving: conveyor upgrade RM 80,000 saving RM 34,000; solar panels RM 120,000 saving RM 41,000; forklift fleet renewal RM 95,000 saving RM 30,000; warehouse racking RM 60,000 saving RM 21,000; ERP module RM 45,000 saving RM 18,000. Pick the set of projects with the highest total annual saving that fits the budget.

## Hand-derived model

### Expected `data`

```json
{
  "items": [
    {
      "name": "conveyor upgrade",
      "weight": 80000,
      "value": 34000
    },
    {
      "name": "solar panels",
      "weight": 120000,
      "value": 41000
    },
    {
      "name": "forklift fleet renewal",
      "weight": 95000,
      "value": 30000
    },
    {
      "name": "warehouse racking",
      "weight": 60000,
      "value": 21000
    },
    {
      "name": "ERP module",
      "weight": 45000,
      "value": 18000
    }
  ],
  "capacity": 250000
}
```

## Derivation of the optimum

Cost plays the role of weight and the budget the role of capacity: `capacity = 250000`.

Optimum: conveyor upgrade + solar panels + ERP module = 80,000 + 120,000 + 45,000 = RM 245,000 spent
for 34,000 + 41,000 + 18,000 = **RM 93,000** of annual saving. The next best triples are
conveyor + forklift + racking (235,000 spent, 85,000 saved) and conveyor + forklift + ERP
(220,000 spent, 82,000 saved).


## Why this is the right model

Two things are being tested at once. First, that "capacity" is recognised as an
abstract single resource - here money, not mass - which is what makes the knapsack template sellable
outside logistics; a model that refuses the template because "there is no weight" would push a
perfectly ordinary capital-budgeting problem onto the best-effort generic path. Second, and more
dangerous, every figure in this text carries a thousands separator: a model that reads "RM 250,000" as
250 emits a formulation that is schema-valid, compiles, solves, and returns the empty portfolio - a
silent, confident, wrong answer with no downstream signal. The suite therefore allow-lists only the
separator reading (250000) and never the 250 misreading.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: (none) (0 and 1 are always allowed as structural constants).

## Case note

Two traps: the capacity is money rather than mass, and every figure carries a thousands separator. A model that reads 'RM 250,000' as 250 produces a valid, silently wrong model.
