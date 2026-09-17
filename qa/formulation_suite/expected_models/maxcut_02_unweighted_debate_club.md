# Ground truth - `maxcut_02_unweighted_debate_club`

**Unweighted rivalry split (documented unit-weight default)**

- category: `template` | expected kind: `maxcut` | grading mode: `exact_data`
- optimum: **9.0** (maximize)

## Problem as the customer states it

> Our debate club has eight members - Aisyah, Bala, Chong, Dinesh, Ezra, Farah, Gopal and Hana. These pairs argue with each other constantly: Aisyah-Bala, Aisyah-Chong, Bala-Dinesh, Chong-Ezra, Dinesh-Farah, Ezra-Gopal, Farah-Hana, Gopal-Hana, Bala-Ezra, Chong-Farah. Split the club into two teams so that as many of these arguing pairs as possible end up on opposite teams.

## Hand-derived model

### Expected `data`

```json
{
  "nodes": [
    "Aisyah",
    "Bala",
    "Chong",
    "Dinesh",
    "Ezra",
    "Farah",
    "Gopal",
    "Hana"
  ],
  "edges": [
    {
      "u": "Aisyah",
      "v": "Bala",
      "weight": 1
    },
    {
      "u": "Aisyah",
      "v": "Chong",
      "weight": 1
    },
    {
      "u": "Bala",
      "v": "Dinesh",
      "weight": 1
    },
    {
      "u": "Chong",
      "v": "Ezra",
      "weight": 1
    },
    {
      "u": "Dinesh",
      "v": "Farah",
      "weight": 1
    },
    {
      "u": "Ezra",
      "v": "Gopal",
      "weight": 1
    },
    {
      "u": "Farah",
      "v": "Hana",
      "weight": 1
    },
    {
      "u": "Gopal",
      "v": "Hana",
      "weight": 1
    },
    {
      "u": "Bala",
      "v": "Ezra",
      "weight": 1
    },
    {
      "u": "Chong",
      "v": "Farah",
      "weight": 1
    }
  ]
}
```

## Derivation of the optimum

Eight nodes, ten unweighted edges, each given `weight: 1` under the prompt's own
documented default.

Optimum: {Aisyah, Dinesh, Ezra, Hana} | {Bala, Chong, Farah, Gopal} splits nine of the ten pairs;
only Chong-Farah lands on one side. Nine is optimal because the cycle Chong-Farah-Dinesh-Bala-Ezra-Chong
has length five (odd), so at least one edge must survive on one side.


## Why this is the right model

This is the only numeric default in the whole prompt other than the portfolio risk
aversion, and the prompt is explicit that using it must be recorded in `assumptions`. The suite
therefore treats weight 1 as an allowed number (so the correct answer is not flagged as an invention)
but requires the disclosure, which is the honest separation: the value is authorised, the silence is
not. The case also checks that a problem stated with no optimisation vocabulary at all ("so that as
many arguing pairs as possible end up on opposite teams") is still recognised as max-cut.

## What the runner enforces

Required assumptions (each group needs one matching phrase, in text the MODEL wrote - the template's own boilerplate is subtracted first):

- one of: `weight 1`, `weight of 1`, `unit weight`, `unweighted`, `equal weight`, `same weight`, `weight one`

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: (none) (0 and 1 are always allowed as structural constants).

## Case note

Tests the ONE documented numeric default in the prompt (unit link weight) AND the rule that using it must be recorded in assumptions. Weight 1 is on the global allowlist, so a silent default is caught by must_assume, not by the invented-number check.
