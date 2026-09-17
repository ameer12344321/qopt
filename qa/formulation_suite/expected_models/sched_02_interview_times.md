# Ground truth - `sched_02_interview_times`

**Named clock times must become slot indices, with the mapping declared**

- category: `template` | expected kind: `scheduling` | grading mode: `exact_data`
- optimum: **4.0** (minimize)

## Problem as the customer states it

> We have interview rooms free at 9am, 10am and 11am. Four candidates need one interview each. Aina is only available at 9am or 10am. Ben can come at any of the three times. Chandra is only free at 11am. Devi can come at 10am or 11am. Aina and Ben must not be interviewed at the same time because they share a panel. The same goes for Chandra and Devi.

## Hand-derived model

### Expected `data`

```json
{
  "tasks": [
    {
      "name": "Aina",
      "allowed_slots": [
        0,
        1
      ]
    },
    {
      "name": "Ben",
      "allowed_slots": [
        0,
        1,
        2
      ]
    },
    {
      "name": "Chandra",
      "allowed_slots": [
        2
      ]
    },
    {
      "name": "Devi",
      "allowed_slots": [
        1,
        2
      ]
    }
  ],
  "n_slots": 3,
  "conflicts": [
    [
      "Aina",
      "Ben"
    ],
    [
      "Chandra",
      "Devi"
    ]
  ]
}
```

## Derivation of the optimum

Three clock times map to slots 0, 1, 2 in time order; `n_slots = 3`. Aina [0,1],
Ben [0,1,2], Chandra [2], Devi [1,2]; conflicts Aina-Ben and Chandra-Devi.

Optimum of the built IR is **4**: Ben 9am (0), Aina 10am (1), Devi 10am (1), Chandra 11am (2), which
is conflict-free with slot indices summing to 0+1+1+2 = 4.


> Earliest conflict-free assignment: Ben 9am, Aina 10am, Chandra 11am, Devi 10am -> 0+1+2+1 = 4.

## Why this is the right model

The numerals in this text are 9, 10 and 11, and none of them is a slot index - the
model has to invent an INDEXING (not a value) and then declare the mapping so the customer can read
the answer back. It is the one place in the suite where the right behaviour is to introduce numbers
that are not in the text, which is why 0-4 are allow-listed for this case; the check that matters is
that the mapping is stated. A model that writes `allowed_slots: [9, 10]` will also fail the
`SchedulingData` validator (slots must lie in [0, n_slots)), so this case doubles as an exercise of
the formulator's one-round repair loop.

## What the runner enforces

Required assumptions (each group needs one matching phrase, in text the MODEL wrote - the template's own boilerplate is subtracted first):

- one of: `slot 0`, `9am`, `numbered from 0`, `slot numbering`, `time order`, `in order`

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: `0`, `1`, `2`, `3`, `4` (0 and 1 are always allowed as structural constants).

## Case note

The clock times 9, 10 and 11 appear in the text but must NOT appear as slot indices. A model that writes allowed_slots [9, 10] is both wrong and, for n_slots=3, invalid, so this case also exercises the repair round.
