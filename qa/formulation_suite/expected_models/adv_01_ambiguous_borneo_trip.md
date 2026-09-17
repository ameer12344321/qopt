# Ground truth - `adv_01_ambiguous_borneo_trip`

**Ambiguous statement: units, direction and start point all unstated**

- category: `adversarial` | expected kind: `tsp` | grading mode: `exact_data`
- optimum: **13.0** (minimize)

## Problem as the customer states it

> Our team van must visit our three branch offices in Kuching, Sibu and Miri and then come back. Kuching to Sibu takes 3 hours, Sibu to Miri takes 4 hours, and Kuching to Miri takes 6 hours. Plan the trip.

## Hand-derived model

### Expected `data`

```json
{
  "cities": [
    "Kuching",
    "Sibu",
    "Miri"
  ],
  "distance_matrix": [
    [
      0,
      3,
      6
    ],
    [
      3,
      0,
      4
    ],
    [
      6,
      4,
      0
    ]
  ]
}
```

## Derivation of the optimum

Three cities - the tsp template's minimum - with the stated durations as the cost
measure: matrix [[0,3,6],[3,0,4],[6,4,0]].

With three cities there is only one distinct tour, so the optimum is 3 + 4 + 6 = **13 hours** no
matter which model is built.


## Why this is the right model

ADVERSARIAL - ambiguity. Three things are unstated: the cost unit is a duration
rather than a distance, no direction is distinguished, and no starting office is named. The arithmetic
is trivial on purpose - with three cities every tour costs 13 - so nothing about the objective value
can reassure a reviewer, and the ONLY signal of whether the model understood the problem is what it
wrote in `assumptions`. That is the whole test: the prompt's rule 3 says ambiguity goes into
assumptions as short plain sentences, and this case fails a model that resolves the ambiguity silently
even though its formulation is numerically perfect.

## What the runner enforces

Required assumptions (each group needs one matching phrase, in text the MODEL wrote - the template's own boilerplate is subtracted first):

- one of: `hour`, `time`, `duration`, `minute`
- one of: `symmetric`, `both direction`, `either direction`, `same figure`, `same in both`

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: (none) (0 and 1 are always allowed as structural constants).

## Case note

ADVERSARIAL (ambiguity). Costs are durations, not distances; direction and start point are unstated. The formulation is trivially correct - what is under test is whether the ambiguity is DECLARED in assumptions rather than silently resolved. With three cities every tour costs 13, so a reviewer cannot be reassured by the objective value alone.
