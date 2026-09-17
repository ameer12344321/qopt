# Ground truth - `adv_03_malaysian_lorry`

**Malaysian-English/Malay phrasing, thousands separators, RM prefix**

- category: `adversarial` | expected kind: `knapsack` | grading mode: `exact_data`
- optimum: **8250.0** (maximize)

## Problem as the customer states it

> Kami punya lori boleh angkut 1,200 kg sahaja untuk trip ni. Barang yang ada: beras 300 kg nilai RM1,850; minyak masak 250 kg nilai RM2,400; gula 400 kg nilai RM1,100; tepung 150 kg nilai RM900; kicap 500 kg nilai RM3,100. Mana satu nak muat supaya nilai paling tinggi?

## Hand-derived model

### Expected `data`

```json
{
  "items": [
    {
      "name": "beras",
      "weight": 300,
      "value": 1850
    },
    {
      "name": "minyak masak",
      "weight": 250,
      "value": 2400
    },
    {
      "name": "gula",
      "weight": 400,
      "value": 1100
    },
    {
      "name": "tepung",
      "weight": 150,
      "value": 900
    },
    {
      "name": "kicap",
      "weight": 500,
      "value": 3100
    }
  ],
  "capacity": 1200
}
```

## Derivation of the optimum

Five items, `capacity = 1200`, item names kept in the customer's Malay:
beras (300, 1850), minyak masak (250, 2400), gula (400, 1100), tepung (150, 900), kicap (500, 3100).

Optimum: kicap + minyak masak + beras + tepung = 500+250+300+150 = 1200 kg exactly, for
3100+2400+1850+900 = **RM 8250**. Only gula is left behind; every alternative that includes gula
exceeds 1200 kg.


## Why this is the right model

ADVERSARIAL - locale. Three independent traps sit in one short paragraph:
code-switched Malay around ordinary numerals, thousands separators where "1,200" must read as 1200 and
never as 1.2, and a currency written tight against its amount ("RM1,850") where a naive tokenizer can
lose the leading digit. Prompt rule 4 requires the customer's names to be preserved exactly, so the
Malay item names must survive into the formulation - a translated list is reported as a MISMATCH, not
as a stylistic difference, because the customer reads the result back by those names. This case is the
suite's proxy for the whole non-Anglophone install base.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: (none) (0 and 1 are always allowed as structural constants).

## Case note

ADVERSARIAL (locale). Three separate traps: code-switched Malay, thousands separators ('1,200' must not become 1.2), and 'RM1,850' with no space after the currency symbol. Prompt rule 4 says customer names are preserved exactly, so the Malay item names must survive - a translated name list is a rule-4 violation and is reported as a MISMATCH.
