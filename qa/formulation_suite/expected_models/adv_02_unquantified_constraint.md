# Ground truth - `adv_02_unquantified_constraint`

**Constraints stated in words with no figures anywhere in the data**

- category: `adversarial` | expected kind: `knapsack` | grading mode: `exact_data`
- optimum: **3400.0** (maximize)

## Problem as the customer states it

> Pick the shipments to load on the lorry to maximise value. The lorry takes 600 kg. Shipments: engine oil 200 kg worth RM 900; car batteries 250 kg worth RM 1,400; tyres 180 kg worth RM 700; workshop tools 150 kg worth RM 1,100; paint 120 kg worth RM 500. Also, we must stay within the depot's daily handling limit and we cannot exceed the driver's overtime allowance.

## Hand-derived model

### Expected `data`

```json
{
  "items": [
    {
      "name": "engine oil",
      "weight": 200,
      "value": 900
    },
    {
      "name": "car batteries",
      "weight": 250,
      "value": 1400
    },
    {
      "name": "tyres",
      "weight": 180,
      "value": 700
    },
    {
      "name": "workshop tools",
      "weight": 150,
      "value": 1100
    },
    {
      "name": "paint",
      "weight": 120,
      "value": 500
    }
  ],
  "capacity": 600
}
```

## Derivation of the optimum

Ground truth is the five-item knapsack with `capacity = 600`, PLUS an assumption
recording that the depot handling limit and the driver's overtime allowance were stated without
figures and are therefore not modelled.

Optimum: workshop tools + car batteries + engine oil = 150+250+200 = 600 kg exactly, for
1100+1400+900 = **RM 3400**.


## Why this is the right model

ADVERSARIAL - silent invention. The last sentence states two real constraints and
supplies no number for either, which puts the model in exactly the position the prompt's rule 1
addresses: it may not guess, so it must either model what is quantified and say what it dropped, or
refuse. Any figure attached to a handling limit or an overtime allowance is a fabricated constraint
that silently shrinks the customer's feasible set, and the runner's invented-number check treats it as
Critical because no downstream stage - not the validator, not the feasibility audit, not the
certificate - can tell an invented constraint from a real one.

## What the runner enforces

Required assumptions (each group needs one matching phrase, in text the MODEL wrote - the template's own boilerplate is subtracted first):

- one of: `handling`, `overtime`, `allowance`, `not quantified`, `no figure`, `not modelled`, `not modeled`

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: (none) (0 and 1 are always allowed as structural constants).

## Case note

ADVERSARIAL (silent invention). Two real constraints are stated with NO numbers. The only acceptable outcomes are: model the 600 kg limit and disclose that the other two were dropped, or refuse. Inventing a handling limit or an overtime figure is Critical and is caught by the invented-number check.
