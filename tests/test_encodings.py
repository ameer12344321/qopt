"""Lemma proofs by exhaustion for the slack encoding (QUBO_CORRECTNESS T2)
and the VariableMap bijection (Phase 2).

* Every slack width up to 12 bits, every upper bound U of that width:
  totality (every codeword decodes into [0, U]) and surjectivity (every
  value in [0, U] has a preimage) — numpy-vectorized over all 2^width
  codewords.
* Constructive round-trip ``decode(encode(v)) == v`` for every value.
* VariableMap: ``inverse ∘ encode == id`` on random maps, totality over
  arbitrary bit dicts, JSON round-trip, naming invariants.
"""

from __future__ import annotations

import json
import random
import re

import numpy as np
import pytest

from app.compiler.encodings import (
    SLACK_PREFIX,
    SlackGroup,
    VariableMap,
    check_slack_group,
    decode_slack,
    encode_slack,
    slack_bit_count,
    slack_bit_name,
    slack_weights,
)
from app.ir.model import NAME_PATTERN

MAX_WIDTH = 12


def _codewords(width: int) -> np.ndarray:
    idx = np.arange(1 << width, dtype=np.int64)
    return ((idx[:, None] >> np.arange(width, dtype=np.int64)) & 1).astype(np.int64)


# ---------------------------------------------------------------------------
# slack closed form
# ---------------------------------------------------------------------------


def test_slack_weights_closed_form_examples():
    assert slack_weights(0) == []
    assert slack_weights(1) == [1]
    assert slack_weights(2) == [1, 1]
    assert slack_weights(3) == [1, 2]
    assert slack_weights(4) == [1, 2, 1]
    assert slack_weights(5) == [1, 2, 2]
    assert slack_weights(7) == [1, 2, 4]
    assert slack_weights(8) == [1, 2, 4, 1]
    assert slack_weights(15) == [1, 2, 4, 8]
    assert slack_weights(16) == [1, 2, 4, 8, 1]
    with pytest.raises(ValueError):
        slack_weights(-1)


@pytest.mark.parametrize("width", list(range(1, MAX_WIDTH + 1)))
def test_slack_totality_and_surjectivity_every_upper_of_width(width: int):
    """For every U with bit_length == width: all 2^width codewords decode into
    [0, U] (totality) and every value of [0, U] is hit (surjectivity)."""
    codewords = _codewords(width)
    for upper in range(1 << (width - 1), 1 << width):
        weights = slack_weights(upper)
        assert len(weights) == width == slack_bit_count(upper)
        assert all(w >= 1 for w in weights)
        assert sum(weights) == upper
        assert weights[:-1] == [1 << i for i in range(width - 1)]
        assert 1 <= weights[-1] <= (1 << (width - 1))
        values = codewords @ np.array(weights, dtype=np.int64)
        assert values.min() >= 0 and values.max() <= upper, (width, upper)
        assert np.unique(values).size == upper + 1, (width, upper)
        assert check_slack_group(weights, upper) == []


def test_slack_round_trip_exhaustive_small_uppers():
    for upper in range(0, 257):
        weights = slack_weights(upper)
        for value in range(upper + 1):
            bits = encode_slack(upper, value)
            assert len(bits) == len(weights)
            assert all(b in (0, 1) for b in bits)
            assert decode_slack(weights, bits) == value


@pytest.mark.parametrize("width", list(range(9, MAX_WIDTH + 1)))
def test_slack_round_trip_boundary_and_random_uppers(width: int):
    rng = random.Random(width)
    lo, hi = 1 << (width - 1), (1 << width) - 1
    uppers = {lo, lo + 1, hi - 1, hi}
    uppers.update(rng.randint(lo, hi) for _ in range(3))
    for upper in sorted(uppers):
        weights = slack_weights(upper)
        for value in range(upper + 1):
            assert decode_slack(weights, encode_slack(upper, value)) == value


def test_encode_slack_rejects_out_of_range_and_decode_rejects_bad_length():
    with pytest.raises(ValueError):
        encode_slack(5, 6)
    with pytest.raises(ValueError):
        encode_slack(5, -1)
    with pytest.raises(ValueError):
        decode_slack([1, 2], [1])
    with pytest.raises(ValueError):
        decode_slack([1, 2], [1, 2])


def test_check_slack_group_detects_tampering():
    assert check_slack_group([1, 2, 2], 5) == []
    assert check_slack_group([1, 2, 3], 5)  # wrong closed form / sum
    assert check_slack_group([1, 2], 5)  # too few bits
    assert check_slack_group([1, 2, 0, 2], 5)  # zero weight
    assert check_slack_group([], 0) == []
    with pytest.raises(ValueError):
        SlackGroup("c", ("__slack_c_0", "__slack_c_1"), (1, 3), 1, 5)


# ---------------------------------------------------------------------------
# VariableMap
# ---------------------------------------------------------------------------


def _random_map(rng: random.Random) -> VariableMap:
    n = rng.randint(1, 12)
    names = [f"v{i}" for i in range(n)]
    groups = []
    for g in range(rng.randint(0, 4)):
        upper = rng.choice([0, 1, 2, 3, 5, 8, 17, 100, 4095, rng.randint(1, 5000)])
        if upper == 0:
            continue
        label = f"c{g}"
        weights = slack_weights(upper)
        groups.append(
            SlackGroup(
                label=label,
                bit_names=tuple(slack_bit_name(label, j) for j in range(len(weights))),
                integer_weights=tuple(weights),
                scale_d=rng.choice([1, 2, 10, 1000]),
                upper=upper,
            )
        )
    return VariableMap(names, groups)


def test_variable_map_qubit_order_and_counts():
    vmap = VariableMap(
        ["b", "a"],
        [
            SlackGroup("cap", ("__slack_cap_0", "__slack_cap_1"), (1, 2), 1, 3),
            SlackGroup("lim", ("__slack_lim_0",), (1,), 5, 1),
        ],
    )
    assert vmap.ir_var_names == ["b", "a"]
    assert vmap.qubit_names == ["b", "a", "__slack_cap_0", "__slack_cap_1", "__slack_lim_0"]
    assert vmap.n_ir_vars == 2 and vmap.n_slack_bits == 3 and vmap.n_qubits == 5
    assert [vmap.index_of(q) for q in vmap.qubit_names] == list(range(5))
    assert vmap.slack_bit_names() == vmap.qubit_names[2:]


def test_variable_map_bijection_on_random_maps():
    rng = random.Random(2024)
    for _ in range(200):
        vmap = _random_map(rng)
        assignments = {name: rng.randint(0, 1) for name in vmap.ir_var_names}
        slack_values = {g.label: rng.randint(0, g.upper) for g in vmap.slack_groups}
        bits = vmap.encode(assignments, slack_values)
        assert set(bits) == set(vmap.qubit_names)
        decoded = vmap.inverse(bits)
        assert decoded["assignments"] == assignments
        assert decoded["slack"] == slack_values
        # totality: any bit dict decodes, and re-encoding its decode reproduces it
        arbitrary = {q: rng.randint(0, 1) for q in vmap.qubit_names}
        dec = vmap.inverse(arbitrary)
        assert set(dec["assignments"]) == set(vmap.ir_var_names)
        for g in vmap.slack_groups:
            assert 0 <= dec["slack"][g.label] <= g.upper
        again = vmap.inverse(vmap.encode(dec["assignments"], dec["slack"]))
        assert again == dec
        # vector helpers agree with the dicts
        vec = vmap.bits_to_vector(arbitrary)
        assert vmap.vector_to_bits(vec) == arbitrary


def test_variable_map_inverse_is_total_over_partial_and_extra_keys():
    vmap = VariableMap(["x", "y"], [SlackGroup("c", ("__slack_c_0", "__slack_c_1"), (1, 1), 1, 2)])
    assert vmap.inverse({}) == {
        "assignments": {"x": 0, "y": 0},
        "amounts": {},
        "values": {"x": 0, "y": 0},
        "slack": {"c": 0},
    }
    assert vmap.inverse({"y": 1, "__slack_c_1": 1, "stray": 1}) == {
        "assignments": {"x": 0, "y": 1},
        "amounts": {},
        "values": {"x": 0, "y": 1},
        "slack": {"c": 1},
    }
    assert vmap.inverse({"x": np.int64(1), "y": True, "__slack_c_0": 1.0})["assignments"] == {
        "x": 1,
        "y": 1,
    }
    with pytest.raises(ValueError):
        vmap.inverse({"x": 2})
    with pytest.raises(ValueError):
        vmap.inverse({"x": 0.5})
    with pytest.raises(KeyError):
        vmap.encode({"x": 1}, {"nope": 1})
    with pytest.raises(ValueError):
        vmap.encode({"x": 1}, {"c": 3})


def test_variable_map_json_round_trip_and_equality():
    rng = random.Random(7)
    for _ in range(50):
        vmap = _random_map(rng)
        payload = json.loads(json.dumps(vmap.to_dict()))
        back = VariableMap.from_dict(payload)
        assert back == vmap
        assert back.qubit_names == vmap.qubit_names
        assert [g.to_dict() for g in back.slack_groups] == [g.to_dict() for g in vmap.slack_groups]
    tampered = vmap.to_dict()
    tampered["qubit_names"] = list(reversed(tampered["qubit_names"]))
    if len(tampered["qubit_names"]) > 1:
        with pytest.raises(ValueError):
            VariableMap.from_dict(tampered)


def test_slack_names_never_collide_with_ir_names_and_are_injective():
    name_re = re.compile(NAME_PATTERN)
    labels = ["cap", "cap_1", "c", "c_10", "x_1_0", "weird label!", "a_b_c"]
    names = set()
    for label in labels:
        for bit in range(0, 40):
            n = slack_bit_name(label, bit)
            assert n.startswith(SLACK_PREFIX)
            assert not name_re.match(n)  # cannot be an IR variable name
            assert n not in names
            names.add(n)


def test_variable_map_rejects_duplicates():
    with pytest.raises(ValueError):
        VariableMap(["x", "x"])
    g = SlackGroup("c", ("__slack_c_0",), (1,), 1, 1)
    with pytest.raises(ValueError):
        VariableMap(["x"], [g, g])
