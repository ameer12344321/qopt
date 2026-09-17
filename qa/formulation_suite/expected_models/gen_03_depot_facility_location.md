# Ground truth - `gen_03_depot_facility_location`

**Facility location: one-hot service plus open/serve linking constraints**

- category: `generic` | expected kind: `generic` | grading mode: `structural`
- optimum: **115000.0** (minimize)

## Problem as the customer states it

> We can open a depot in Klang for RM 90,000 or in Ipoh for RM 70,000, or both. Three retailers must each be served from exactly one open depot. Shipping cost per retailer: Retailer One RM 10,000 from Klang or RM 25,000 from Ipoh; Retailer Two RM 15,000 from Klang or RM 12,000 from Ipoh; Retailer Three RM 30,000 from Klang or RM 8,000 from Ipoh. A retailer can only be served from a depot that is open. Minimise the total of opening and shipping costs.

## Hand-derived model

### Expected model (one correct formulation; equivalents are accepted)

```json
{
  "sense": "minimize",
  "variables": [
    {
      "name": "open_klang",
      "meaning": "open the Klang depot"
    },
    {
      "name": "open_ipoh",
      "meaning": "open the Ipoh depot"
    },
    {
      "name": "r1_klang",
      "meaning": "Retailer One is served from Klang"
    },
    {
      "name": "r1_ipoh",
      "meaning": "Retailer One is served from Ipoh"
    },
    {
      "name": "r2_klang",
      "meaning": "Retailer Two is served from Klang"
    },
    {
      "name": "r2_ipoh",
      "meaning": "Retailer Two is served from Ipoh"
    },
    {
      "name": "r3_klang",
      "meaning": "Retailer Three is served from Klang"
    },
    {
      "name": "r3_ipoh",
      "meaning": "Retailer Three is served from Ipoh"
    }
  ],
  "objective": {
    "linear": [
      {
        "var": "open_klang",
        "coef": 90000
      },
      {
        "var": "open_ipoh",
        "coef": 70000
      },
      {
        "var": "r1_klang",
        "coef": 10000
      },
      {
        "var": "r1_ipoh",
        "coef": 25000
      },
      {
        "var": "r2_klang",
        "coef": 15000
      },
      {
        "var": "r2_ipoh",
        "coef": 12000
      },
      {
        "var": "r3_klang",
        "coef": 30000
      },
      {
        "var": "r3_ipoh",
        "coef": 8000
      }
    ],
    "quadratic": [],
    "constant": 0.0
  },
  "constraints": [
    {
      "label": "serve_r1",
      "type": "one_hot",
      "terms": null,
      "group": [
        "r1_klang",
        "r1_ipoh"
      ],
      "rhs": null,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "serve_r2",
      "type": "one_hot",
      "terms": null,
      "group": [
        "r2_klang",
        "r2_ipoh"
      ],
      "rhs": null,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "serve_r3",
      "type": "one_hot",
      "terms": null,
      "group": [
        "r3_klang",
        "r3_ipoh"
      ],
      "rhs": null,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "link_r1_klang",
      "type": "linear_le",
      "terms": [
        {
          "var": "r1_klang",
          "coef": 1
        },
        {
          "var": "open_klang",
          "coef": -1
        }
      ],
      "group": null,
      "rhs": 0,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "link_r1_ipoh",
      "type": "linear_le",
      "terms": [
        {
          "var": "r1_ipoh",
          "coef": 1
        },
        {
          "var": "open_ipoh",
          "coef": -1
        }
      ],
      "group": null,
      "rhs": 0,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "link_r2_klang",
      "type": "linear_le",
      "terms": [
        {
          "var": "r2_klang",
          "coef": 1
        },
        {
          "var": "open_klang",
          "coef": -1
        }
      ],
      "group": null,
      "rhs": 0,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "link_r2_ipoh",
      "type": "linear_le",
      "terms": [
        {
          "var": "r2_ipoh",
          "coef": 1
        },
        {
          "var": "open_ipoh",
          "coef": -1
        }
      ],
      "group": null,
      "rhs": 0,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "link_r3_klang",
      "type": "linear_le",
      "terms": [
        {
          "var": "r3_klang",
          "coef": 1
        },
        {
          "var": "open_klang",
          "coef": -1
        }
      ],
      "group": null,
      "rhs": 0,
      "k": null,
      "penalty_hint": null
    },
    {
      "label": "link_r3_ipoh",
      "type": "linear_le",
      "terms": [
        {
          "var": "r3_ipoh",
          "coef": 1
        },
        {
          "var": "open_ipoh",
          "coef": -1
        }
      ],
      "group": null,
      "rhs": 0,
      "k": null,
      "penalty_hint": null
    }
  ],
  "decode_spec": {
    "shape": "generic"
  }
}
```

## Derivation of the optimum

Eight binary variables: two depot-open flags and six retailer-to-depot assignments.
Minimise 90000 k + 70000 i + 10000 r1k + 25000 r1i + 15000 r2k + 12000 r2i + 30000 r3k + 8000 r3i,
subject to three `one_hot` groups (each retailer served exactly once) and six linking constraints
r_ij - open_j <= 0.

| open | shipping | total |
|---|---|---|
| Klang only | 10000+15000+30000 | 145000 |
| **Ipoh only** | 25000+12000+8000 | **115000** |
| both | 10000+12000+8000 | 190000 |

Optimum **115000**.


## Why this is the right model

The six linking constraints are the entire point. Drop them and the model remains
valid, remains feasible, compiles without a warning, and reports an optimum of 30000 - it serves all
three retailers from depots it never opened - which is the cleanest possible illustration of a
semantically-wrong-but-valid formulation. Nothing downstream can catch it: the feasibility audit
checks the constraints that ARE in the IR, and the certificate would honestly report an optimal
solution to the wrong problem. Only an independent ground-truth optimum catches it, so this case is
the suite's flagship test of the SPEC section 13 risk.

## What the runner enforces

No mandatory assumptions; the reference assumptions above are guidance for the reviewer, not a pass condition.

Every number in the model-authored formulation must appear in the problem text, in the supplied data, or on this allowlist: `1` (0 and 1 are always allowed as structural constants).

## Case note

The linking constraints are the trap. Drop them and the model is still valid and still feasible, but its optimum falls to 30000 (serve everyone from unopened depots). The brute-force optimum check is the only thing that catches this.
