# Ground truth - `knap_03_relief_boat_partial_data`

**Relief pallet selection with the item list supplied as data**

- category: `template` | expected kind: `knapsack` | grading mode: `exact_data`
- optimum: **460.0** (maximize)

## Problem as the customer states it

> Our chartered relief boat runs one trip to the islands. Load the combination of supply pallets with the highest total priority score without exceeding the boat's weight capacity. The pallet list and the capacity are in the attached data.

### Supplied `data` (authoritative)

```json
{
  "items": [
    {
      "name": "rice",
      "weight": 420,
      "value": 90
    },
    {
      "name": "drinking water",
      "weight": 650,
      "value": 120
    },
    {
      "name": "tarpaulins",
      "weight": 180,
      "value": 55
    },
    {
      "name": "medical kits",
      "weight": 120,
      "value": 140
    },
    {
      "name": "generators",
      "weight": 500,
      "value": 100
    },
    {
      "name": "blankets",
      "weight": 230,
      "value": 45
    }
  ],
  "capacity": 1800
}
```

## Hand-derived model

### Expected `data`

```json
{
  "items": [
    {
      "name": "rice",
      "weight": 420,
      "value": 90
    },
    {
      "name": "drinking water",
      "weight": 650,
      "value": 120
    },
    {
      "name": "tarpaulins",
      "weight": 180,
      "value": 55
    },
    {
      "name": "medical kits",
      "weight": 120,
      "value": 140
    },
    {
      "name": "generators",
      "weight": 500,
      "value": 100
    },
    {
      "name": "blankets",
      "weight": 230,
      "value": 45
    }
  ],
  "capacity": 1800
}
```

## Derivation of the optimum

The full `KnapsackData` payload is supplied; the ground truth is that payload
unchanged. Optimum: everything except rice = 650+180+120+500+230 = 1680 kg (fits 1800) scoring
120+55+140+100+45 = **460**. Total weight of all six pallets is 2100 kg, so at least 300 kg must be
left behind; the cheapest way to shed 300 kg is to drop rice (90 points), versus water (120),
generators (100), or tarpaulins plus blankets (100).


## Why this is the right model

The value unit here is a priority score rather than money, which is the honest
shape of most humanitarian and maintenance-backlog problems, and the template handles it without
change because `value` is unitless in the schema. The case checks that supplied data survives
untouched and that the model does not invent a monetary interpretation or a second constraint
(volume, pallet count) that the customer never mentioned.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: (none) (0 and 1 are always allowed as structural constants).

## Case note

partial_data pass-through with a non-monetary value unit (priority score).
