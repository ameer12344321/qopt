# Ground truth - `maxcut_03_shop_floor_partial_data`

**Two power phases, machine graph supplied as data**

- category: `template` | expected kind: `maxcut` | grading mode: `exact_data`
- optimum: **29.0** (maximize)

## Problem as the customer states it

> We need to split the machines on our shop floor across two power phases so that the total load of the cables that run between the phases is maximised. The machine list and the cable loads are attached.

### Supplied `data` (authoritative)

```json
{
  "nodes": [
    "Lathe",
    "Press",
    "Mill",
    "Grinder",
    "Welder"
  ],
  "edges": [
    {
      "u": "Lathe",
      "v": "Press",
      "weight": 7
    },
    {
      "u": "Lathe",
      "v": "Mill",
      "weight": 4
    },
    {
      "u": "Press",
      "v": "Mill",
      "weight": 9
    },
    {
      "u": "Press",
      "v": "Grinder",
      "weight": 2
    },
    {
      "u": "Mill",
      "v": "Welder",
      "weight": 6
    },
    {
      "u": "Grinder",
      "v": "Welder",
      "weight": 5
    }
  ]
}
```

## Hand-derived model

### Expected `data`

```json
{
  "nodes": [
    "Lathe",
    "Press",
    "Mill",
    "Grinder",
    "Welder"
  ],
  "edges": [
    {
      "u": "Lathe",
      "v": "Press",
      "weight": 7
    },
    {
      "u": "Lathe",
      "v": "Mill",
      "weight": 4
    },
    {
      "u": "Press",
      "v": "Mill",
      "weight": 9
    },
    {
      "u": "Press",
      "v": "Grinder",
      "weight": 2
    },
    {
      "u": "Mill",
      "v": "Welder",
      "weight": 6
    },
    {
      "u": "Grinder",
      "v": "Welder",
      "weight": 5
    }
  ]
}
```

## Derivation of the optimum

Node list and weighted edge list supplied as data; ground truth is that payload
unchanged. Optimum: {Lathe, Mill, Grinder} | {Press, Welder} cuts Lathe-Press 7, Press-Mill 9,
Press-Grinder 2, Mill-Welder 6 and Grinder-Welder 5 = **29** of the 33 total, losing only Lathe-Mill 4
(the triangle Lathe-Press-Mill is odd, and 4 is its cheapest edge).


## Why this is the right model

A supplied-graph pass-through: the risk is not extraction but quiet editing -
deduplicating an edge, dropping a zero-weight edge, or normalising the weights. The runner aggregates
parallel edges by unordered endpoint pair before comparing, so a legitimate re-ordering of the edge
list passes while a lost or altered edge does not.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: (none) (0 and 1 are always allowed as structural constants).

## Case note

partial_data pass-through; the edge list must survive unchanged and un-deduplicated.
