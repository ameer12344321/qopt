# Ground truth - `knap_01_courier_van`

**Courier van load selection, kg and RM**

- category: `template` | expected kind: `knapsack` | grading mode: `exact_data`
- optimum: **1900.0** (maximize)

## Problem as the customer states it

> A courier van leaving Kuantan Port has 90 kg of spare capacity. Candidate shipments with weight and value: marine spare parts 25 kg worth RM 720, frozen prawns 33 kg worth RM 540, palm kernel samples 18 kg worth RM 380, batik textiles 42 kg worth RM 310, rubber gloves 12 kg worth RM 260. Which shipments should be loaded to maximise the total value carried?

## Hand-derived model

### Expected `data`

```json
{
  "items": [
    {
      "name": "marine spare parts",
      "weight": 25,
      "value": 720
    },
    {
      "name": "frozen prawns",
      "weight": 33,
      "value": 540
    },
    {
      "name": "palm kernel samples",
      "weight": 18,
      "value": 380
    },
    {
      "name": "batik textiles",
      "weight": 42,
      "value": 310
    },
    {
      "name": "rubber gloves",
      "weight": 12,
      "value": 260
    }
  ],
  "capacity": 90
}
```

## Derivation of the optimum

Five items, one capacity, values in RM and weights in kg; `capacity = 90`.

Optimum: marine spare parts + frozen prawns + palm kernel samples + rubber gloves
= 25+33+18+12 = 88 kg (fits 90) for 720+540+380+260 = **RM 1900**. Adding batik textiles (42 kg) is
infeasible from any of these sets, and dropping any chosen item to fit it loses more value than the
310 it brings.


## Why this is the right model

Everything the knapsack template needs is stated and nothing else is, so the
template instance is the correct answer and any excursion to `generic` would be a regression in
reliability (tested code builds the math). The numbers are deliberately NOT the ones in the prompt's
own knapsack few-shot - that example is a Port Klang van with 100 kg and six different shipments - so
a pass here demonstrates extraction from the customer's text rather than recall of the worked example
sitting in the system prompt. The one assumption under test, that shipments are indivisible, is a
genuine modelling commitment: the customer never says items cannot be split, and a fractional reading
would be a completely different (and easier) problem.

## What the runner enforces

Required assumptions (each group needs one matching phrase, in text the MODEL wrote - the template's own boilerplate is subtracted first):

- one of: `whole`, `all-or-nothing`, `not split`, `indivisib`, `entire`

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: (none) (0 and 1 are always allowed as structural constants).

## Case note

Deliberately NOT the few-shot numbers (the prompt's knapsack example is Port Klang / 100 kg), so a pass shows extraction, not recall of the example.
