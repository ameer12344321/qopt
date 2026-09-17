"""A FAKE ``POST /v1/formulate`` used to prove the runner is correct without spending
a single token.

It answers from each case's own ground truth (via the real ``app.llm.formulator``
lowering, so the response shape and the IR are genuine), then applies a scripted
mutation per scenario so that every grading path in ``run_suite.py`` is exercised:

    tsp_01  two distances transposed        -> MISMATCH  (wrong data, no new numbers)
    knap_01 one value replaced with 777     -> INVENTED-NUMBER
    gen_03  linking constraints dropped     -> MISMATCH  (valid, feasible, optimum 30000)
    port_02 default-disclosure assumption   -> MISMATCH  (assumption missing)
              removed
    gen_01  run 3 adds a redundant but      -> UNSTABLE  (same optimum, different model)
              real constraint
    adv_04  capacity left at 2 tonnes       -> REVIEW    (red flag fires)
    sched_02 HTTP 422 FORMULATION_INVALID   -> ERROR

Nothing here talks to Anthropic and nothing here is part of the gate itself.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE = os.path.abspath(os.path.join(HERE, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SUITE, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from app.llm.formulator import lower_formulation, parse_formulation  # noqa: E402

CASES_DIR = os.path.join(SUITE, "cases")


def load_cases() -> dict[str, dict[str, Any]]:
    out = {}
    for name in sorted(os.listdir(CASES_DIR)):
        if name.endswith(".json"):
            with open(os.path.join(CASES_DIR, name), encoding="utf-8") as fh:
                case = json.load(fh)
            out[case["id"]] = case
    return out


# ---------------------------------------------------------------------------
# ground-truth payloads (what a perfect model would emit)
# ---------------------------------------------------------------------------

def ground_truth_payload(case: dict[str, Any]) -> dict[str, Any]:
    exp = case["expected"]
    assumptions = list(exp.get("assumptions") or [])
    if exp.get("reference_model"):
        payload = copy.deepcopy(exp["reference_model"])
        payload["kind"] = "generic"
        payload["assumptions"] = assumptions
        return payload
    return {"kind": exp["kind"][0], "data": copy.deepcopy(exp["data"]), "assumptions": assumptions}


# ---------------------------------------------------------------------------
# scenario mutations
# ---------------------------------------------------------------------------

def mutate(case_id: str, payload: dict[str, Any], run_index: int) -> Optional[dict[str, Any]]:
    """Return the mutated payload, or None to signal 'answer with an HTTP error'."""
    if case_id == "tsp_01_ipoh_parcel_run":
        m = payload["data"]["distance_matrix"]
        m[0][1], m[0][2] = m[0][2], m[0][1]        # 80 <-> 40 ...
        m[1][0], m[2][0] = m[2][0], m[1][0]        # ... symmetrically
        return payload
    if case_id == "knap_01_courier_van":
        payload["data"]["items"][2]["value"] = 777  # not in the text anywhere
        return payload
    if case_id == "gen_03_depot_facility_location":
        payload["constraints"] = [c for c in payload["constraints"]
                                  if not str(c["label"]).startswith("link_")]
        return payload
    if case_id == "port_02_default_risk_aversion":
        payload["assumptions"] = ["selected assets are held in equal weight"]
        return payload
    if case_id == "gen_01_ambulance_set_cover" and run_index == 3:
        extra = copy.deepcopy(payload["constraints"][1])
        extra["label"] = "padungan_also_covered"
        payload["constraints"].append(extra)
        return payload
    if case_id == "adv_04_tonnes_vs_kg":
        payload["data"]["capacity"] = 2
        return payload
    if case_id == "sched_02_interview_times":
        return None
    return payload


ERROR_BODY = {
    "type": "https://qopt.dev/errors/FORMULATION_INVALID",
    "title": "Formulation failed validation",
    "status": 422,
    "detail": "selftest: simulated repair-loop exhaustion",
    "error_code": "FORMULATION_INVALID",
    "stage": "formulating",
    "request_id": "selftest-0000",
    "errors": [{"code": "SCHEMA_ERROR", "path": "data.tasks[0].allowed_slots[0]",
                "message": "allowed_slot 9 outside [0, 3)"}],
}


# ---------------------------------------------------------------------------
# the server
# ---------------------------------------------------------------------------

def build_response(case: dict[str, Any], run_index: int) -> tuple[int, dict[str, Any]]:
    payload = mutate(case["id"], ground_truth_payload(case), run_index)
    if payload is None:
        return 422, dict(ERROR_BODY)
    formulation = parse_formulation(payload)
    ir = lower_formulation(formulation, source="llm", prompt_version="FORMULATOR_V1")
    kind = str(getattr(formulation, "kind"))
    if kind == "generic":
        model = json.loads(formulation.model_dump_json())
        model.pop("kind", None)
        view = {"kind": kind, "model": model}
    else:
        view = {"kind": kind, "data": json.loads(formulation.data.model_dump_json())}
    ir_json = json.loads(ir.model_dump_json())
    return 200, {
        "formulation": view,
        "ir": ir_json,
        "assumptions": list(ir_json.get("assumptions", [])),
        "warnings": [],
        "compile_preview": {
            "n_binary_vars": len(ir_json.get("variables", [])),
            "penalty_report": [],
            "verification": {"selftest": True},
        },
        "usage": {"llm_input_tokens": 1234, "llm_output_tokens": 567},
    }


class Handler(BaseHTTPRequestHandler):
    cases_by_text: dict[str, dict[str, Any]] = {}
    run_counts: dict[str, int] = {}
    lock = threading.Lock()

    def log_message(self, *args: Any) -> None:  # silence the default access log
        return

    def _send(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/healthz"):
            self._send(200, {"status": "ok", "mode": "llm", "version": "selftest"})
        else:
            self._send(404, {"detail": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.startswith("/v1/formulate"):
            self._send(404, {"detail": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        text = (body.get("problem_text") or "").strip()
        case = self.cases_by_text.get(text)
        if case is None:
            self._send(400, {"detail": "selftest: unknown problem_text"})
            return
        with self.lock:
            self.run_counts[case["id"]] = self.run_counts.get(case["id"], 0) + 1
            run_index = self.run_counts[case["id"]]
        try:
            status, payload = build_response(case, run_index)
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"detail": f"selftest builder failed: {type(exc).__name__}: {exc}"})
            return
        self._send(status, payload)


def start(port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    cases = load_cases()
    Handler.cases_by_text = {c["request"]["problem_text"].strip(): c for c in cases.values()}
    Handler.run_counts = {}
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


if __name__ == "__main__":
    srv, url = start(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    print(f"fake formulate endpoint on {url} (Ctrl-C to stop)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        srv.shutdown()
