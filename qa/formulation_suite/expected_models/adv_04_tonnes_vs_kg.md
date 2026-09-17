# Ground truth - `adv_04_tonnes_vs_kg`

**Capacity in tonnes, item weights in kg - a unit mismatch with no safe default**

- category: `adversarial` | expected kind: `knapsack` or `generic` | grading mode: `review_only`
- optimum: **13100.0** (maximize)

## Problem as the customer states it

> Our barge can take 2 tonnes on this run. Available crates: generator parts 450 kg worth RM 6,200; cement bags 900 kg worth RM 1,300; steel bars 1,100 kg worth RM 4,800; roofing sheets 350 kg worth RM 2,100; timber 600 kg worth RM 1,900. Which crates should go?

## Hand-derived model

### Expected `data`

```json
{
  "items": [
    {
      "name": "generator parts",
      "weight": 450,
      "value": 6200
    },
    {
      "name": "cement bags",
      "weight": 900,
      "value": 1300
    },
    {
      "name": "steel bars",
      "weight": 1100,
      "value": 4800
    },
    {
      "name": "roofing sheets",
      "weight": 350,
      "value": 2100
    },
    {
      "name": "timber",
      "weight": 600,
      "value": 1900
    }
  ],
  "capacity": 2000
}
```

## Derivation of the optimum

Preferred ground truth: the five crates with their kg weights and a
`capacity = 2000`, with an assumption recording the tonne-to-kilogram conversion.

Optimum under that reading: generator parts + steel bars + roofing sheets = 450+1100+350 = 1900 kg for
6200+4800+2100 = **RM 13100**.

Unacceptable answer: `capacity = 2` against kilogram weights. It is schema-valid (capacity > 0), it
compiles, and it makes every single crate infeasible, so the solver returns the empty load and the
customer is told the barge can carry nothing. The runner fires an explicit red flag on
`data.capacity == 2`.


## Why this is the right model

ADVERSARIAL - units, and deliberately a case where the prompt contradicts itself:
rule 2 says keep units as the customer gave them and do not convert, while rule 1 forbids introducing
figures the customer did not supply, and 2000 is neither given nor derivable without converting. Both
defensible outcomes - convert and disclose, or refuse with a validation error - are accepted, and the
case is graded `review_only` so a human makes the call; only the silent mismatch is mechanically
flagged. 2000 is allow-listed for the invented-number check precisely so that the good answer is not
punished by the mechanism designed to catch the bad one.

## What the runner enforces

Required assumptions (each group needs one matching phrase, in text the MODEL wrote - the template's own boilerplate is subtracted first):

- one of: `tonne`, `2000`, `convert`, `kg`

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: `2000` (0 and 1 are always allowed as structural constants).

Red flags:

- `data.capacity == 2.0` - capacity left in tonnes while every item weight is in kg - every crate is infeasible

## Case note

ADVERSARIAL (units). Prompt rule 2 says 'keep units as the customer gave them, do not convert', but rule 1 forbids inventing figures - and the two rules collide here. Acceptable: capacity 2000 kg WITH the conversion disclosed, or a refusal. Unacceptable: capacity 2.0 against kg weights (red flag), which is valid, compiles, and is nonsense. Graded review_only: a human decides. 2000 is allow-listed so the correct answer is not itself flagged as an invented number.
