# Ground truth - `port_03_reit_partial_data`

**k and risk aversion in the text, returns and covariance as data**

- category: `template` | expected kind: `portfolio` | grading mode: `exact_data`
- optimum: **0.08** (maximize)

## Problem as the customer states it

> Pick exactly 2 of the four listed REITs to maximise expected return net of risk, using a risk aversion of 1.0. The expected returns and the covariance matrix are attached.

### Supplied `data` (authoritative)

```json
{
  "assets": [
    {
      "name": "KL Retail REIT",
      "expected_return": 0.062
    },
    {
      "name": "Johor Industrial REIT",
      "expected_return": 0.078
    },
    {
      "name": "Penang Hotel REIT",
      "expected_return": 0.055
    },
    {
      "name": "Sarawak Logistics REIT",
      "expected_return": 0.091
    }
  ],
  "covariance": [
    [
      0.021,
      0.004,
      0.006,
      0.005
    ],
    [
      0.004,
      0.034,
      0.003,
      0.009
    ],
    [
      0.006,
      0.003,
      0.017,
      0.002
    ],
    [
      0.005,
      0.009,
      0.002,
      0.045
    ]
  ]
}
```

## Hand-derived model

### Expected `data`

```json
{
  "assets": [
    {
      "name": "KL Retail REIT",
      "expected_return": 0.062
    },
    {
      "name": "Johor Industrial REIT",
      "expected_return": 0.078
    },
    {
      "name": "Penang Hotel REIT",
      "expected_return": 0.055
    },
    {
      "name": "Sarawak Logistics REIT",
      "expected_return": 0.091
    }
  ],
  "covariance": [
    [
      0.021,
      0.004,
      0.006,
      0.005
    ],
    [
      0.004,
      0.034,
      0.003,
      0.009
    ],
    [
      0.006,
      0.003,
      0.017,
      0.002
    ],
    [
      0.005,
      0.009,
      0.002,
      0.045
    ]
  ],
  "budget_k": 2,
  "risk_aversion": 1.0
}
```

## Derivation of the optimum

Returns and covariance supplied as data; `budget_k = 2` and `risk_aversion = 1.0`
come from the text and must be ADDED to the supplied payload.

| pair | value |
|---|---|
| KL Retail + Johor Industrial | 0.140 - (0.021+0.034+0.008) = 0.077 |
| KL Retail + Penang Hotel | 0.117 - (0.021+0.017+0.012) = 0.067 |
| KL Retail + Sarawak Logistics | 0.153 - (0.021+0.045+0.010) = 0.077 |
| Johor Industrial + Penang Hotel | 0.133 - (0.034+0.017+0.006) = 0.076 |
| Johor Industrial + Sarawak Logistics | 0.169 - (0.034+0.045+0.018) = 0.072 |
| **Penang Hotel + Sarawak Logistics** | 0.146 - (0.017+0.045+0.004) = **0.080** |


> Penang Hotel + Sarawak Logistics: 0.055+0.091 - 1.0*(0.017+0.045+2*0.002) = 0.080.

## Why this is the right model

This is the completion half of the `partial_data` contract: the prompt says
supplied data is authoritative and must be COMPLETED from the text, so the model has to merge two
sources without letting either overwrite the other. The optimum is a tight discriminator here - the
top four pairs sit within 0.008 of each other and two of them tie exactly at 0.077 - so any slip in
the covariance placement or in the risk aversion moves the answer.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: `2` (0 and 1 are always allowed as structural constants).

## Case note

Mixed source: partial_data supplies the matrix, the text supplies budget_k and risk_aversion. Tests that the model completes partial_data rather than replacing it.
