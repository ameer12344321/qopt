"""Remote intake: chunked upload, server-side mapping, submit by reference.

The path a machine that is not the solver box uses.  What these tests hold to:

* an upload has **no size ceiling** and costs a bounded amount of memory --
  the request body is streamed to disk, never buffered;
* it is **resumable and idempotent** -- a replayed chunk changes nothing, a
  gap is refused with the byte to resume from;
* a dataset is **tenant-scoped** at the repository layer, so another tenant's
  dataset is indistinguishable from a missing one;
* the mapping **never invents data**: an impossible mapping is a 422 with the
  reason, and every judgement call it does make comes back as an assumption
  the customer sees on the job;
* a job submitted by reference carries the *reference*, not the dataset, and
  the model it built lives on disk beside it.
"""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from app.api.schemas import MAX_DATA_BYTES
from app.store import datasets as datasets_repo
from tests.conftest import auth, objective_text, wait_for_job

KNAPSACK_CSV = "item,kg,profit\n" + "".join(
    f"widget-{n},{n % 9 + 1},{n * 3 % 17 + 2}\n" for n in range(14)
)
KNAPSACK_MAP = {"name": "item", "weight": "kg", "value": "profit"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def open_upload(client, key, filename, size=None):
    body = {"filename": filename}
    if size is not None:
        body["size_bytes"] = size
    r = client.post("/v1/datasets", json=body, headers=auth(key))
    assert r.status_code == 201, r.text
    return r.json()


def put_chunk(client, key, dataset_id, offset, payload):
    return client.put(
        f"/v1/datasets/{dataset_id}/content",
        params={"offset": offset},
        content=payload,
        headers=auth(key),
    )


def upload(client, key, filename, text, chunks=1):
    """Upload text in ``chunks`` pieces and complete it; returns the info body."""
    raw = text.encode("utf-8")
    session = open_upload(client, key, filename, size=len(raw))
    dataset_id = session["dataset_id"]
    step = max(1, len(raw) // chunks + 1)
    offset = 0
    while offset < len(raw):
        r = put_chunk(client, key, dataset_id, offset, raw[offset:offset + step])
        assert r.status_code == 200, r.text
        offset = r.json()["next_offset"]
    r = client.post(
        f"/v1/datasets/{dataset_id}/complete",
        json={"sha256": hashlib.sha256(raw).hexdigest()},
        headers=auth(key),
    )
    assert r.status_code == 200, r.text
    return r.json()


# ---------------------------------------------------------------------------
# upload protocol
# ---------------------------------------------------------------------------


def test_upload_session_advertises_no_size_cap_by_default(client, tenants):
    """The default deployment sets no upload ceiling at all: the volume's free
    space is the only bound, and the create response says so with a 0."""
    session = open_upload(client, tenants["a"]["api_key"], "items.csv", size=len(KNAPSACK_CSV))
    assert session["max_upload_bytes"] == 0
    assert session["chunk_size"] >= 64 * 1024
    assert session["upload_url"].endswith("/content")


def test_chunked_upload_reassembles_the_file_exactly(client, tenants, settings):
    info = upload(client, tenants["a"]["api_key"], "items.csv", KNAPSACK_CSV, chunks=5)
    assert info["status"] == "ready"
    assert info["size_bytes"] == len(KNAPSACK_CSV.encode())
    row = datasets_repo.get(info["dataset_id"], tenants["a"]["id"], db_path=settings.db_path)
    with open(row["blob_path"], "rb") as fh:
        assert fh.read().decode() == KNAPSACK_CSV


def test_a_replayed_chunk_is_a_no_op_and_a_gap_names_the_resume_point(client, tenants):
    """A dropped connection must cost one retry, not the file."""
    key = tenants["a"]["api_key"]
    raw = KNAPSACK_CSV.encode()
    session = open_upload(client, key, "items.csv")
    did = session["dataset_id"]

    assert put_chunk(client, key, did, 0, raw[:40]).json()["next_offset"] == 40
    # the same range again: accepted, and the size does not move
    again = put_chunk(client, key, did, 0, raw[:40])
    assert again.status_code == 200
    assert again.json()["received_bytes"] == 40

    gap = put_chunk(client, key, did, 5_000, b"x")
    assert gap.status_code == 409
    body = gap.json()
    assert body["error_code"] == "UPLOAD_OFFSET_MISMATCH"
    assert body["expected_offset"] == 40 and body["next_offset"] == 40


def test_completing_a_short_upload_is_refused_with_the_resume_offset(client, tenants):
    key = tenants["a"]["api_key"]
    raw = KNAPSACK_CSV.encode()
    session = open_upload(client, key, "items.csv", size=len(raw))
    put_chunk(client, key, session["dataset_id"], 0, raw[:30])
    r = client.post(f"/v1/datasets/{session['dataset_id']}/complete", json={}, headers=auth(key))
    assert r.status_code == 422
    assert r.json()["error_code"] == "DATASET_INVALID"
    assert r.json()["next_offset"] == 30


def test_a_corrupt_upload_is_caught_by_the_checksum(client, tenants):
    key = tenants["a"]["api_key"]
    raw = KNAPSACK_CSV.encode()
    session = open_upload(client, key, "items.csv")
    put_chunk(client, key, session["dataset_id"], 0, raw)
    r = client.post(
        f"/v1/datasets/{session['dataset_id']}/complete",
        json={"sha256": hashlib.sha256(b"something else").hexdigest()},
        headers=auth(key),
    )
    assert r.status_code == 422
    assert "sha256" in r.json()["detail"]


def test_completing_twice_is_idempotent(client, tenants):
    key = tenants["a"]["api_key"]
    info = upload(client, key, "items.csv", KNAPSACK_CSV)
    r = client.post(f"/v1/datasets/{info['dataset_id']}/complete", json={}, headers=auth(key))
    assert r.status_code == 200 and r.json()["status"] == "ready"


def test_one_shot_upload_matches_the_chunked_result(client, tenants):
    key = tenants["a"]["api_key"]
    r = client.post(
        "/v1/datasets/upload", params={"filename": "items.csv"},
        content=KNAPSACK_CSV.encode(), headers=auth(key),
    )
    assert r.status_code == 201, r.text
    assert r.json()["profile"]["n_rows"] == 14


@pytest.mark.parametrize("cap", [64])
def test_an_upload_cap_is_enforced_when_one_is_configured(client, tenants, settings, cap):
    settings.max_upload_bytes = cap
    key = tenants["a"]["api_key"]
    # declared up front -> refused before a byte is sent
    r = client.post("/v1/datasets", json={"filename": "big.csv", "size_bytes": cap + 1}, headers=auth(key))
    assert r.status_code == 413 and r.json()["error_code"] == "UPLOAD_TOO_LARGE"
    # and enforced on the stream itself for a client that did not declare
    session = open_upload(client, key, "big.csv")
    r = put_chunk(client, key, session["dataset_id"], 0, b"x" * (cap + 1))
    assert r.status_code == 413


# ---------------------------------------------------------------------------
# profiling
# ---------------------------------------------------------------------------


def test_profile_reports_columns_row_count_and_a_preview_window(client, tenants):
    info = upload(client, tenants["a"]["api_key"], "items.csv", KNAPSACK_CSV)
    p = info["profile"]
    assert p["kind"] == "table" and p["format"] == "csv"
    assert p["columns"] == ["item", "kg", "profit"]
    assert p["numeric_columns"] == ["kg", "profit"]
    assert p["n_rows"] == 14
    assert 0 < len(p["preview"]) <= 20


def test_semicolon_and_tab_files_are_sniffed(client, tenants):
    semi = "item;kg;profit\n" + "".join(f"w{n};{n + 1};{n + 2}\n" for n in range(5))
    p = upload(client, tenants["a"]["api_key"], "semi.csv", semi)["profile"]
    assert p["delimiter"] == ";" and p["columns"] == ["item", "kg", "profit"]

    tab = "u\tv\tweight\n" + "".join(f"a{n}\tb{n}\t{n}\n" for n in range(4))
    p = upload(client, tenants["a"]["api_key"], "t.tsv", tab)["profile"]
    assert p["delimiter"] == "\t" and p["columns"] == ["u", "v", "weight"]


def test_ndjson_streams_as_a_table(client, tenants):
    nd = "\n".join(json.dumps({"item": f"w{n}", "kg": n + 1, "profit": n + 3}) for n in range(6))
    p = upload(client, tenants["a"]["api_key"], "rows.ndjson", nd)["profile"]
    assert p["format"] == "ndjson" and p["n_rows"] == 6
    assert p["columns"] == ["item", "kg", "profit"]


def test_a_ready_made_json_object_is_recognised_as_an_object(client, tenants):
    data = {"items": [{"name": "a", "weight": 1, "value": 2}], "capacity": 3}
    info = upload(client, tenants["a"]["api_key"], "data.json", json.dumps(data))
    assert info["profile"]["kind"] == "object"
    assert info["profile"]["top_level_keys"] == ["capacity", "items"]


def test_an_unreadable_file_marks_the_dataset_failed(client, tenants):
    key = tenants["a"]["api_key"]
    session = open_upload(key=key, client=client, filename="broken.json")
    put_chunk(client, key, session["dataset_id"], 0, b"{not json at all")
    r = client.post(f"/v1/datasets/{session['dataset_id']}/complete", json={}, headers=auth(key))
    assert r.status_code == 422 and r.json()["error_code"] == "DATASET_INVALID"
    info = client.get(f"/v1/datasets/{session['dataset_id']}", headers=auth(key)).json()
    assert info["status"] == "failed" and info["error"]["detail"]


# ---------------------------------------------------------------------------
# tenancy
# ---------------------------------------------------------------------------


def test_another_tenants_dataset_is_indistinguishable_from_a_missing_one(client, tenants):
    info = upload(client, tenants["a"]["api_key"], "items.csv", KNAPSACK_CSV)
    did = info["dataset_id"]
    other = auth(tenants["b"]["api_key"])
    assert client.get(f"/v1/datasets/{did}", headers=other).status_code == 404
    assert client.delete(f"/v1/datasets/{did}", headers=other).status_code == 404
    assert client.put(f"/v1/datasets/{did}/content", params={"offset": 0},
                      content=b"x", headers=other).status_code == 404
    assert client.post(f"/v1/datasets/{did}/complete", json={}, headers=other).status_code == 404
    r = client.post(f"/v1/datasets/{did}/preview-mapping", headers=other,
                    json={"problem_type": "knapsack", "mapping": KNAPSACK_MAP,
                          "options": {"capacity": 20}})
    assert r.status_code == 404 and r.json()["error_code"] == "DATASET_NOT_FOUND"
    # and it is still there for its owner
    assert client.get(f"/v1/datasets/{did}", headers=auth(tenants["a"]["api_key"])).status_code == 200


def test_datasets_require_authentication(client, tenants):
    info = upload(client, tenants["a"]["api_key"], "items.csv", KNAPSACK_CSV)
    assert client.get("/v1/datasets").status_code == 401
    assert client.get(f"/v1/datasets/{info['dataset_id']}").status_code == 401
    assert client.post("/v1/datasets", json={"filename": "x.csv"}).status_code == 401


def test_listing_is_tenant_scoped_and_newest_first(client, tenants):
    a, b = tenants["a"]["api_key"], tenants["b"]["api_key"]
    upload(client, a, "one.csv", KNAPSACK_CSV)
    upload(client, a, "two.csv", KNAPSACK_CSV)
    upload(client, b, "theirs.csv", KNAPSACK_CSV)
    rows = client.get("/v1/datasets", headers=auth(a)).json()["datasets"]
    assert [r["filename"] for r in rows] == ["two.csv", "one.csv"]


def test_delete_removes_the_row_and_the_blob(client, tenants, settings):
    key = tenants["a"]["api_key"]
    info = upload(client, key, "items.csv", KNAPSACK_CSV)
    row = datasets_repo.get(info["dataset_id"], tenants["a"]["id"], db_path=settings.db_path)
    blob = row["blob_path"]
    assert os.path.exists(blob)
    assert client.delete(f"/v1/datasets/{info['dataset_id']}", headers=auth(key)).status_code == 200
    assert not os.path.exists(blob)
    assert client.get(f"/v1/datasets/{info['dataset_id']}", headers=auth(key)).status_code == 404


# ---------------------------------------------------------------------------
# mapping
# ---------------------------------------------------------------------------


def test_preview_mapping_builds_the_model_and_reports_its_size(client, tenants):
    key = tenants["a"]["api_key"]
    info = upload(client, key, "items.csv", KNAPSACK_CSV)
    r = client.post(f"/v1/datasets/{info['dataset_id']}/preview-mapping", headers=auth(key),
                    json={"problem_type": "knapsack", "mapping": KNAPSACK_MAP,
                          "options": {"capacity": 20}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["valid"] and body["n_binary_vars"] == 14
    assert body["assumptions"] == ["each row is one indivisible item"]
    assert body["data_preview"]["capacity"] == 20


def test_a_non_numeric_column_is_refused_not_read_as_zero(client, tenants):
    key = tenants["a"]["api_key"]
    info = upload(client, key, "items.csv", KNAPSACK_CSV)
    r = client.post(f"/v1/datasets/{info['dataset_id']}/preview-mapping", headers=auth(key),
                    json={"problem_type": "knapsack",
                          "mapping": {"name": "item", "weight": "item", "value": "profit"},
                          "options": {"capacity": 20}})
    assert r.status_code == 422 and r.json()["error_code"] == "DATASET_INVALID"
    assert "never read as zero" in r.json()["detail"]


def test_a_missing_scalar_is_named(client, tenants):
    key = tenants["a"]["api_key"]
    info = upload(client, key, "items.csv", KNAPSACK_CSV)
    r = client.post(f"/v1/datasets/{info['dataset_id']}/preview-mapping", headers=auth(key),
                    json={"problem_type": "knapsack", "mapping": KNAPSACK_MAP})
    assert r.status_code == 422
    assert "options.capacity is required" in r.json()["detail"]


def test_tsp_long_format_symmetrises_and_says_so(client, tenants):
    """A complete undirected triangle is a legitimate 3-row edge list -- the
    pair-evidence guard must not mistake it for an entity table."""
    key = tenants["a"]["api_key"]
    legs = "from,to,km\nA,B,10\nA,C,20\nB,C,30\n"
    info = upload(client, key, "legs.csv", legs)
    r = client.post(f"/v1/datasets/{info['dataset_id']}/preview-mapping", headers=auth(key),
                    json={"problem_type": "tsp",
                          "mapping": {"layout": "long", "from": "from", "to": "to", "distance": "km"},
                          "options": {"symmetrise": True}})
    assert r.status_code == 200, r.text
    assumptions = r.json()["assumptions"]
    assert any("symmetrised: 3 reverse direction" in a for a in assumptions)
    assert any("diagonal" in a for a in assumptions)


def test_tsp_refuses_an_entity_table_read_as_an_edge_list(client, tenants):
    """One row per entity is not a routing dataset: nothing is ever revisited.
    Reading it as one would demand n*(n-1) pairs it does not contain, so it is
    refused outright rather than half-filled with zeros."""
    key = tenants["a"]["api_key"]
    info = upload(client, key, "cities.csv", "city,pop\nKL,1800000\nIpoh,760000\nPenang,740000\n")
    r = client.post(f"/v1/datasets/{info['dataset_id']}/preview-mapping", headers=auth(key),
                    json={"problem_type": "tsp",
                          "mapping": {"layout": "long", "from": "city", "to": "pop", "distance": "pop"}})
    assert r.status_code == 422
    assert "no long-format pair structure" in r.json()["detail"]


def test_tsp_refuses_from_and_to_on_one_column(client, tenants):
    key = tenants["a"]["api_key"]
    info = upload(client, key, "legs.csv", "from,to,km\nA,B,10\nB,A,10\nA,C,5\nC,A,5\nB,C,7\nC,B,7\n")
    r = client.post(f"/v1/datasets/{info['dataset_id']}/preview-mapping", headers=auth(key),
                    json={"problem_type": "tsp",
                          "mapping": {"layout": "long", "from": "from", "to": "from", "distance": "km"}})
    assert r.status_code == 422
    assert "a place to itself" in r.json()["detail"]


def test_tsp_matrix_layout_must_be_square(client, tenants):
    key = tenants["a"]["api_key"]
    info = upload(client, key, "m.csv", "city,A,B,C\nA,0,1,2\nB,1,0,3\n")
    r = client.post(f"/v1/datasets/{info['dataset_id']}/preview-mapping", headers=auth(key),
                    json={"problem_type": "tsp", "mapping": {"layout": "matrix"}})
    assert r.status_code == 422 and "not square" in r.json()["detail"]


def test_maxcut_infers_nodes_and_defaults_the_weight(client, tenants):
    key = tenants["a"]["api_key"]
    info = upload(client, key, "edges.csv", "u,v\na,b\nb,c\nc,a\n")
    r = client.post(f"/v1/datasets/{info['dataset_id']}/preview-mapping", headers=auth(key),
                    json={"problem_type": "maxcut", "mapping": {"u": "u", "v": "v"}})
    assert r.status_code == 200, r.text
    assumptions = r.json()["assumptions"]
    assert any("3 distinct" in a for a in assumptions)
    assert any("every edge weighs 1.0" in a for a in assumptions)


def test_portfolio_needs_its_covariance_file_and_says_which_field_carries_it(client, tenants):
    key = tenants["a"]["api_key"]
    assets = upload(client, key, "assets.csv", "name,mu\nA,0.1\nB,0.2\nC,0.05\n")
    r = client.post(f"/v1/datasets/{assets['dataset_id']}/preview-mapping", headers=auth(key),
                    json={"problem_type": "portfolio",
                          "mapping": {"name": "name", "expected_return": "mu"},
                          "options": {"budget_k": 2, "risk_aversion": 0.5}})
    assert r.status_code == 422
    assert "covariance_dataset_id" in r.json()["detail"]

    cov = upload(client, key, "cov.csv", "asset,A,B,C\nA,0.1,0.0,0.0\nB,0.0,0.2,0.0\nC,0.0,0.0,0.3\n")
    r = client.post(f"/v1/datasets/{assets['dataset_id']}/preview-mapping", headers=auth(key),
                    json={"problem_type": "portfolio",
                          "mapping": {"name": "name", "expected_return": "mu"},
                          "options": {"budget_k": 2, "risk_aversion": 0.5},
                          "secondary_dataset_id": cov["dataset_id"]})
    assert r.status_code == 200, r.text
    assert any("labelled 3x3" in a for a in r.json()["assumptions"])


def test_a_csv_cannot_be_routed_by_problem_type_auto(client, tenants):
    """'auto' routes on a data object's top-level keys, and a CSV has none."""
    key = tenants["a"]["api_key"]
    info = upload(client, key, "items.csv", KNAPSACK_CSV)
    r = client.post("/v1/jobs", headers=auth(key), json={
        "problem_text": objective_text("knapsack"),
        "problem_type": "auto",
        "data_ref": {"dataset_id": info["dataset_id"], "mapping": KNAPSACK_MAP,
                     "options": {"capacity": 20}},
    })
    assert r.status_code == 422
    assert "cannot route an uploaded table" in r.json()["detail"]


# ---------------------------------------------------------------------------
# submit by reference
# ---------------------------------------------------------------------------


def test_a_job_by_reference_solves_and_reports_the_mapping_assumptions(client, tenants, settings):
    key = tenants["a"]["api_key"]
    info = upload(client, key, "items.csv", KNAPSACK_CSV)
    r = client.post("/v1/jobs", headers=auth(key), json={
        "problem_text": objective_text("knapsack"),
        "problem_type": "knapsack",
        "data_ref": {"dataset_id": info["dataset_id"], "mapping": KNAPSACK_MAP,
                     "options": {"capacity": 20}},
        "options": {"solver": "auto", "seed": 7, "explain": False},
    })
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    status = wait_for_job(client, key, job_id)
    assert status["status"] == "succeeded", status
    result = client.get(f"/v1/jobs/{job_id}/result", headers=auth(key)).json()
    assert result["kpis"]["n_items"] == 14
    assert result["kpis"]["within_capacity"] is True
    assert "dataset mapping: each row is one indivisible item" in result["warnings"]


def test_the_job_row_carries_the_reference_not_the_dataset(client, tenants, settings):
    """A mapping can produce a model far larger than any request body, so the
    built model lives on disk and the row keeps only the reference."""
    key = tenants["a"]["api_key"]
    info = upload(client, key, "items.csv", KNAPSACK_CSV)
    r = client.post("/v1/jobs", headers=auth(key), json={
        "problem_text": objective_text("knapsack"),
        "problem_type": "knapsack",
        "data_ref": {"dataset_id": info["dataset_id"], "mapping": KNAPSACK_MAP,
                     "options": {"capacity": 20}},
        "options": {"solver": "auto", "seed": 7, "explain": False},
    })
    job_id = r.json()["job_id"]
    from app.store import jobs as jobs_repo

    job = jobs_repo.get_job(job_id, tenant_id=tenants["a"]["id"], db_path=settings.db_path)
    request = job["request_json"]
    assert "data" not in request
    assert request["data_ref"]["dataset_id"] == info["dataset_id"]
    assert os.path.exists(request["data_file"])
    intake = request["intake"]
    assert intake["mode"] == "mapping" and intake["n_rows"] == 14
    assert intake["sha256"] and intake["assumptions"]
    with open(request["data_file"], encoding="utf-8") as fh:
        assert len(json.load(fh)["items"]) == 14


def test_data_and_data_ref_together_are_refused(client, tenants):
    key = tenants["a"]["api_key"]
    info = upload(client, key, "items.csv", KNAPSACK_CSV)
    r = client.post("/v1/jobs", headers=auth(key), json={
        "problem_text": objective_text("knapsack"),
        "problem_type": "knapsack",
        "data": {"items": [{"name": "a", "weight": 1, "value": 2}], "capacity": 3},
        "data_ref": {"dataset_id": info["dataset_id"]},
    })
    assert r.status_code == 422
    assert "not both" in json.dumps(r.json())


def test_a_reference_to_an_incomplete_upload_is_refused_with_the_resume_offset(client, tenants):
    key = tenants["a"]["api_key"]
    session = open_upload(client, key, "items.csv")
    put_chunk(client, key, session["dataset_id"], 0, KNAPSACK_CSV.encode()[:40])
    r = client.post("/v1/jobs", headers=auth(key), json={
        "problem_text": objective_text("knapsack"),
        "problem_type": "knapsack",
        "data_ref": {"dataset_id": session["dataset_id"], "mapping": KNAPSACK_MAP,
                     "options": {"capacity": 20}},
    })
    assert r.status_code == 409
    assert r.json()["error_code"] == "DATASET_NOT_READY"
    assert r.json()["next_offset"] == 40


def test_a_reference_to_an_unknown_dataset_is_a_404(client, tenants):
    r = client.post("/v1/jobs", headers=auth(tenants["a"]["api_key"]), json={
        "problem_text": objective_text("knapsack"),
        "problem_type": "knapsack",
        "data_ref": {"dataset_id": "no-such-dataset", "mapping": KNAPSACK_MAP,
                     "options": {"capacity": 20}},
    })
    assert r.status_code == 404 and r.json()["error_code"] == "DATASET_NOT_FOUND"


def test_a_ready_made_json_object_is_used_verbatim(client, tenants):
    key = tenants["a"]["api_key"]
    data = {"items": [{"name": f"i{n}", "weight": n + 1, "value": n + 2} for n in range(6)],
            "capacity": 10}
    info = upload(client, key, "data.json", json.dumps(data))
    r = client.post("/v1/jobs", headers=auth(key), json={
        "problem_text": objective_text("knapsack"),
        "problem_type": "knapsack",
        "data_ref": {"dataset_id": info["dataset_id"]},
        "options": {"solver": "auto", "seed": 1, "explain": False},
    })
    assert r.status_code == 202, r.text
    status = wait_for_job(client, key, r.json()["job_id"])
    assert status["status"] == "succeeded", status


def test_the_objective_direction_is_still_checked_for_a_referenced_dataset(client, tenants):
    key = tenants["a"]["api_key"]
    info = upload(client, key, "items.csv", KNAPSACK_CSV)
    r = client.post("/v1/jobs", headers=auth(key), json={
        "problem_text": "Minimize the total value packed into the bag.",
        "problem_type": "knapsack",
        "data_ref": {"dataset_id": info["dataset_id"], "mapping": KNAPSACK_MAP,
                     "options": {"capacity": 20}},
    })
    assert r.status_code == 422 and r.json()["error_code"] == "OBJECTIVE_MISMATCH"


@pytest.mark.service_limits(max_vars=10)
def test_a_referenced_dataset_too_big_to_compile_is_refused_at_submit(client, tenants):
    """The upload has no ceiling; the MODEL does, and the refusal names it."""
    key = tenants["a"]["api_key"]
    info = upload(client, key, "items.csv", KNAPSACK_CSV)
    r = client.post("/v1/jobs", headers=auth(key), json={
        "problem_text": objective_text("knapsack"),
        "problem_type": "knapsack",
        "data_ref": {"dataset_id": info["dataset_id"], "mapping": KNAPSACK_MAP,
                     "options": {"capacity": 20}},
    })
    assert r.status_code == 422
    body = r.json()
    assert body["error_code"] == "PROBLEM_TOO_LARGE_FOR_TIER"
    assert body["setting"] == "QOPT_MAX_VARS"


def test_formulate_accepts_a_reference_too(client, tenants):
    key = tenants["a"]["api_key"]
    info = upload(client, key, "items.csv", KNAPSACK_CSV)
    r = client.post("/v1/formulate", headers=auth(key), json={
        "problem_text": objective_text("knapsack"),
        "problem_type": "knapsack",
        "data_ref": {"dataset_id": info["dataset_id"], "mapping": KNAPSACK_MAP,
                     "options": {"capacity": 20}},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["compile_preview"]["n_binary_vars"] > 0
    assert any(w.startswith("dataset mapping:") for w in body["warnings"])


def test_cancelling_a_queued_job_drops_its_materialized_model(client, tenants, settings):
    key = tenants["a"]["api_key"]
    info = upload(client, key, "items.csv", KNAPSACK_CSV)
    from app.store import jobs as jobs_repo

    # insert a job the worker will not claim first: submit many, cancel one fast
    r = client.post("/v1/jobs", headers=auth(key), json={
        "problem_text": objective_text("knapsack"),
        "problem_type": "knapsack",
        "data_ref": {"dataset_id": info["dataset_id"], "mapping": KNAPSACK_MAP,
                     "options": {"capacity": 20}},
        "options": {"solver": "auto", "seed": 2, "explain": False},
    })
    job_id = r.json()["job_id"]
    job = jobs_repo.get_job(job_id, tenant_id=tenants["a"]["id"], db_path=settings.db_path)
    path = job["request_json"]["data_file"]
    cancelled = client.delete(f"/v1/jobs/{job_id}", headers=auth(key))
    if cancelled.status_code == 200:
        assert not os.path.exists(path)
    else:  # the worker got there first; the job ran, which is equally correct
        assert cancelled.status_code == 409


# ---------------------------------------------------------------------------
# the two claims this path exists to make
# ---------------------------------------------------------------------------


def test_an_upload_larger_than_the_inline_request_cap_is_accepted(client, tenants):
    """The whole point of this path.

    ``QOPT_MAX_DATA_BYTES`` caps an *inline* ``data`` field -- that guard is
    real and is tested in test_api_e2e_offline.py, where a body over it is
    refused.  An uploaded dataset does not travel through that field, so the
    same volume of data goes through without complaint.  The two tests are
    pinned to the same constant so they cannot drift apart.
    """
    key = tenants["a"]["api_key"]
    # 18 is the SHORTEST a generated row can be ("widget-000000,1,2\n"), so
    # this row count clears the cap whatever the digits come out as
    n_rows = (MAX_DATA_BYTES // 18) + 20_000
    text = "item,kg,profit\n" + "".join(
        f"widget-{n:06d},{n % 9 + 1},{n * 3 % 17 + 2}\n" for n in range(n_rows)
    )
    assert len(text.encode()) > MAX_DATA_BYTES

    info = upload(client, key, "big.csv", text, chunks=4)
    assert info["status"] == "ready"
    assert info["size_bytes"] == len(text.encode())
    assert info["profile"]["n_rows"] == n_rows
    assert info["profile"]["numeric_columns"] == ["kg", "profit"]
    # and the preview stayed a window: the response does not grow with the file
    assert len(info["profile"]["preview"]) <= 20
    assert info["profile"]["preview_truncated"] is True


def test_the_upload_handler_streams_and_never_holds_the_whole_body(client, tenants, monkeypatch):
    """Peak memory is one buffer, not one file.

    Asserted at the seam rather than with a memory profiler: every byte written
    goes through ``BlobWriter.write``, so recording the largest single call
    proves nothing bigger than a buffer was ever resident.  The buffer is
    shrunk for the test so a small payload still exercises many flushes -- and
    the body is delivered as ONE chunk by the test client, which is exactly the
    case that must not be allowed to size the buffer.
    """
    from app.api import routes_datasets

    monkeypatch.setattr(routes_datasets, "STREAM_BUFFER", 64 * 1024)
    largest = {"n": 0}
    original = datasets_repo.BlobWriter.write

    def recording_write(self, data):
        largest["n"] = max(largest["n"], len(data))
        return original(self, data)

    monkeypatch.setattr(datasets_repo.BlobWriter, "write", recording_write)

    key = tenants["a"]["api_key"]
    payload = ("item,kg,profit\n" + "".join(
        f"w{n},{n % 9 + 1},{n % 7 + 1}\n" for n in range(60_000)
    )).encode()
    assert len(payload) > 8 * routes_datasets.STREAM_BUFFER

    session = open_upload(client, key, "streamed.csv", size=len(payload))
    r = put_chunk(client, key, session["dataset_id"], 0, payload)
    assert r.status_code == 200
    assert r.json()["received_bytes"] == len(payload)

    # the body was many times the buffer, yet no single write exceeded it
    assert 0 < largest["n"] <= routes_datasets.STREAM_BUFFER, largest["n"]

    # and the file on disk is byte-for-byte what was sent
    r = client.post(f"/v1/datasets/{session['dataset_id']}/complete",
                    json={"sha256": hashlib.sha256(payload).hexdigest()}, headers=auth(key))
    assert r.status_code == 200 and r.json()["profile"]["n_rows"] == 60_000


def test_a_dropped_upload_keeps_the_bytes_that_landed(client, tenants, settings):
    """A connection that dies mid-upload costs the client one resume, not the
    file: whatever reached disk is still there and ``next_offset`` finds it."""
    key = tenants["a"]["api_key"]
    raw = KNAPSACK_CSV.encode()
    session = open_upload(client, key, "items.csv", size=len(raw))
    did = session["dataset_id"]
    put_chunk(client, key, did, 0, raw[:50])

    info = client.get(f"/v1/datasets/{did}", headers=auth(key)).json()
    assert info["status"] == "uploading" and info["next_offset"] == 50

    put_chunk(client, key, did, info["next_offset"], raw[50:])
    done = client.post(f"/v1/datasets/{did}/complete", json={}, headers=auth(key)).json()
    assert done["status"] == "ready" and done["size_bytes"] == len(raw)


def test_abandoned_upload_sessions_are_reclaimed_but_ready_data_is_not(client, tenants, settings):
    key = tenants["a"]["api_key"]
    stale = open_upload(client, key, "abandoned.csv")
    ready = upload(client, key, "kept.csv", KNAPSACK_CSV)

    from app.store.db import connect

    conn = connect(settings.db_path)
    try:  # age the unfinished session past its TTL
        conn.execute("UPDATE datasets SET expires_at = ? WHERE id = ?",
                     ("2000-01-01T00:00:00.000Z", stale["dataset_id"]))
    finally:
        conn.close()

    purged = datasets_repo.purge_expired(db_path=settings.db_path)
    assert purged["expired_uploads_deleted"] == 1
    assert client.get(f"/v1/datasets/{stale['dataset_id']}", headers=auth(key)).status_code == 404
    assert client.get(f"/v1/datasets/{ready['dataset_id']}", headers=auth(key)).status_code == 200
