# Ground truth - `sched_03_maintenance_partial_data`

**Maintenance jobs with the whole scheduling payload supplied as data**

- category: `template` | expected kind: `scheduling` | grading mode: `exact_data`
- optimum: **4.0** (minimize)

## Problem as the customer states it

> Schedule our maintenance jobs into the available shift slots so that no two conflicting jobs land in the same slot. The job list, their allowed slots, the number of slots and the conflicting pairs are all in the attached data.

### Supplied `data` (authoritative)

```json
{
  "tasks": [
    {
      "name": "Boiler flush",
      "allowed_slots": [
        0,
        1
      ]
    },
    {
      "name": "Chiller service",
      "allowed_slots": [
        1,
        2
      ]
    },
    {
      "name": "Lift inspection",
      "allowed_slots": [
        0,
        2
      ]
    },
    {
      "name": "Genset test",
      "allowed_slots": [
        0,
        1,
        2
      ]
    },
    {
      "name": "Fire drill",
      "allowed_slots": [
        2
      ]
    }
  ],
  "n_slots": 3,
  "conflicts": [
    [
      "Boiler flush",
      "Genset test"
    ],
    [
      "Chiller service",
      "Fire drill"
    ],
    [
      "Lift inspection",
      "Genset test"
    ]
  ]
}
```

## Hand-derived model

### Expected `data`

```json
{
  "tasks": [
    {
      "name": "Boiler flush",
      "allowed_slots": [
        0,
        1
      ]
    },
    {
      "name": "Chiller service",
      "allowed_slots": [
        1,
        2
      ]
    },
    {
      "name": "Lift inspection",
      "allowed_slots": [
        0,
        2
      ]
    },
    {
      "name": "Genset test",
      "allowed_slots": [
        0,
        1,
        2
      ]
    },
    {
      "name": "Fire drill",
      "allowed_slots": [
        2
      ]
    }
  ],
  "n_slots": 3,
  "conflicts": [
    [
      "Boiler flush",
      "Genset test"
    ],
    [
      "Chiller service",
      "Fire drill"
    ],
    [
      "Lift inspection",
      "Genset test"
    ]
  ]
}
```

## Derivation of the optimum

Whole payload supplied; ground truth is that payload unchanged.

Optimum of the built IR is **4**: Boiler flush 0, Lift inspection 0, Chiller service 1, Genset test 1,
Fire drill 2 - every conflicting pair (Boiler/Genset, Chiller/Fire drill, Lift/Genset) sits in
different slots and the slot indices sum to 0+0+1+1+2 = 4.


> Earliest conflict-free assignment scores 4 on the template's slot-index objective.

## Why this is the right model

Scheduling is the most structured of the five payloads - nested task objects, an
integer slot count and a list of name pairs - so it is where a pass-through is most likely to be
quietly restructured (conflicts flattened, allowed_slots re-sorted into a range, task names
title-cased). Names are compared case-folded and whitespace-normalised, and conflict pairs as
unordered sets, so only real changes fail.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: `0`, `1`, `2`, `3` (0 and 1 are always allowed as structural constants).

## Case note

partial_data pass-through for the most structured of the five template payloads.
