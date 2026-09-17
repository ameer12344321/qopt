# Ground truth - `sched_01_clinic_slots`

**Five clinic activities into four numbered slots**

- category: `template` | expected kind: `scheduling` | grading mode: `exact_data`
- optimum: **4.0** (minimize)

## Problem as the customer states it

> Assign five clinic activities to 4 consultation slots numbered 0 to 3. The vaccination drive can run in slot 0, 1 or 2. Health screening can run in any slot. The dental check can run in slot 2 or 3. The nutrition talk must be in slot 1. Blood donation can run in slot 0 or 3. The vaccination drive cannot share a slot with the blood donation, and health screening cannot share a slot with the dental check.

## Hand-derived model

### Expected `data`

```json
{
  "tasks": [
    {
      "name": "vaccination drive",
      "allowed_slots": [
        0,
        1,
        2
      ]
    },
    {
      "name": "health screening",
      "allowed_slots": [
        0,
        1,
        2,
        3
      ]
    },
    {
      "name": "dental check",
      "allowed_slots": [
        2,
        3
      ]
    },
    {
      "name": "nutrition talk",
      "allowed_slots": [
        1
      ]
    },
    {
      "name": "blood donation",
      "allowed_slots": [
        0,
        3
      ]
    }
  ],
  "n_slots": 4,
  "conflicts": [
    [
      "vaccination drive",
      "blood donation"
    ],
    [
      "health screening",
      "dental check"
    ]
  ]
}
```

## Derivation of the optimum

Five tasks, `n_slots = 4`, two conflict pairs. "Can run in any slot" expands to
[0,1,2,3]; "must be in slot 1" collapses to [1].

The scheduling template minimises realised conflicts first and then the sum of slot indices, so the
optimum of the built IR is **4**: vaccination drive 1, health screening 0, dental check 2,
nutrition talk 1, blood donation 0 has no conflicting pair sharing a slot and its slot indices sum to
1+0+2+1+0 = 4.


> The scheduling template minimises realised conflicts first and then the sum of slot indices; the earliest conflict-free assignment scores 4.

## Why this is the right model

Both quantifiers in the text are traps in opposite directions: "any slot" must
expand to the full list (a model that writes [0] silently forbids three quarters of the search space)
and "must be in slot 1" must collapse to a singleton (a model that writes [0,1,2,3] silently drops a
hard requirement). Both errors leave a schema-valid `SchedulingData` and both change the answer, and
neither is visible in the solved result unless the customer reads the IR - which is exactly what the
dry-run endpoint exists for.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: `2`, `3`, `4`, `5` (0 and 1 are always allowed as structural constants).

## Case note

'can run in any slot' must expand to the full slot list; 'must be in slot 1' must collapse to a single-element allowed_slots. Both are common extraction failures.
