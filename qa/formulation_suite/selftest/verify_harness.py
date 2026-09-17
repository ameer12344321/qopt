"""Prove run_suite.py grades correctly - against the FAKE endpoint, with zero tokens.

    python qa/formulation_suite/selftest/verify_harness.py

Starts ``fake_endpoint`` (which answers from each case's own ground truth and applies
seven scripted defects), runs the real suite runner against it, and asserts the label
of every case.  A green run means the comparison logic, the invented-number detector,
the brute-force equivalence oracle, the stability check and the report writer all work.

It says nothing whatsoever about the model: no Anthropic call is made.
"""

from __future__ import annotations

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE = os.path.abspath(os.path.join(HERE, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SUITE, "..", ".."))
for path in (REPO_ROOT, SUITE):
    if path not in sys.path:
        sys.path.insert(0, path)

import fake_endpoint  # noqa: E402
import run_suite  # noqa: E402

OUT = os.path.join(HERE, "results")

#: What the runner MUST report for each scripted defect (everything else must PASS).
EXPECTED_LABELS = {
    "tsp_01_ipoh_parcel_run": "MISMATCH",           # transposed distances
    "knap_01_courier_van": "INVENTED-NUMBER",       # value 777 appears nowhere
    "gen_03_depot_facility_location": "MISMATCH",   # linking constraints dropped
    "port_02_default_risk_aversion": "MISMATCH",    # undisclosed documented default
    "gen_01_ambulance_set_cover": "UNSTABLE",       # run 3 differs, same optimum
    "adv_04_tonnes_vs_kg": "REVIEW",                # red flag, human decides
    "sched_02_interview_times": "ERROR",            # HTTP 422
}


def main() -> int:
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    server, url = fake_endpoint.start()
    try:
        rc = run_suite.main([
            "--base-url", url,
            "--api-key", "selftest-not-a-real-key",
            "--runs", "3",
            "--out", OUT,
            "--timeout", "60",
        ])
    finally:
        server.shutdown()
    if rc != 0:
        print(f"runner exited {rc}", file=sys.stderr)
        return rc

    run_dir = os.path.join(OUT, sorted(os.listdir(OUT))[-1])
    with open(os.path.join(run_dir, "THESE_RESULTS_ARE_FAKE.txt"), "w", encoding="utf-8") as fh:
        fh.write(
            "These results come from selftest/fake_endpoint.py, not from a live server.\n"
            "No Anthropic call was made; the token counts are constants the stub returns.\n"
            "They prove the RUNNER works. They say nothing about the model.\n"
            "Real gate results live in qa/formulation_suite/results/.\n"
        )
    with open(os.path.join(run_dir, "index.json"), encoding="utf-8") as fh:
        index = json.load(fh)
    labels = {c["id"]: c["label"] for c in index["cases"]}

    failures = []
    for case_id, label in sorted(labels.items()):
        want = EXPECTED_LABELS.get(case_id, "PASS")
        if label != want:
            failures.append(f"{case_id}: runner said {label}, harness expected {want}")

    # the report writer must have produced everything a reviewer needs
    for name in ("summary.md", "REVIEW.md", "index.json"):
        if not os.path.isfile(os.path.join(run_dir, name)):
            failures.append(f"missing report file {name}")
    for case_id, label in labels.items():
        if not os.path.isfile(os.path.join(run_dir, "cases", f"{case_id}.json")):
            failures.append(f"missing per-case json for {case_id}")
        diff = os.path.join(run_dir, "diffs", f"{case_id}.diff.txt")
        if label != "PASS" and not os.path.isfile(diff):
            failures.append(f"missing diff for non-passing case {case_id}")

    # the invented-number finding must name the number and where it sat
    with open(os.path.join(run_dir, "cases", "knap_01_courier_van.json"), encoding="utf-8") as fh:
        knap = json.load(fh)
    found = [i for run in knap["runs"] for i in run.get("invented_numbers", [])]
    if not any(abs(i["value"] - 777.0) < 1e-9 for i in found):
        failures.append("invented-number detector did not report 777")

    # the equivalence oracle must have caught the dropped linking constraints by OPTIMUM
    with open(os.path.join(run_dir, "cases", "gen_03_depot_facility_location.json"),
              encoding="utf-8") as fh:
        gen3 = json.load(fh)
    opt = gen3["runs"][0]["brute_force"].get("optimum_original_sense")
    if opt is None or abs(opt - 30000.0) > 1e-6:
        failures.append(f"brute-force oracle reported optimum {opt}, expected 30000 for the "
                        "model with its linking constraints removed")

    # and the same oracle must CONFIRM the hand-derived optimum of every clean generic case
    for case_id, want_opt in (("gen_02_volunteer_shift_bonus", 25.0),
                              ("gen_04_rnd_precedence", 150000.0),
                              ("gen_05_two_capacity_cargo", 900.0),
                              ("gen_01_ambulance_set_cover", 7000.0)):
        with open(os.path.join(run_dir, "cases", f"{case_id}.json"), encoding="utf-8") as fh:
            rec = json.load(fh)
        got = rec["runs"][0]["brute_force"].get("optimum_original_sense")
        if got is None or abs(got - want_opt) > 1e-6:
            failures.append(f"{case_id}: brute force says {got}, hand-derived ground truth {want_opt}")

    print("\n" + "=" * 66)
    if failures:
        print("HARNESS SELF-TEST FAILED")
        for f in failures:
            print("  - " + f)
        print("=" * 66)
        return 1
    print(f"HARNESS SELF-TEST PASSED - {len(labels)} cases graded as scripted")
    for case_id, label in sorted(EXPECTED_LABELS.items()):
        print(f"  {label:<16} {case_id}")
    print(f"  PASS             the other {len(labels) - len(EXPECTED_LABELS)} cases")
    print("=" * 66)
    print(f"selftest results: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
