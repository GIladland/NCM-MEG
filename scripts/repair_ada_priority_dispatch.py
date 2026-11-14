#!/usr/bin/env python3
"""Register and apply the pre-submission ADA-priority dispatcher correction."""

import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import dispatch_no_ada as base
import dispatch_ada_priority as priority

OUT = ROOT / "campaign-status/ada_priority_20261112"
V1 = ROOT / "experiment-manifests/ada_priority_execution_v1.json"
V2 = ROOT / "experiment-manifests/ada_priority_execution_v2.json"


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def main():
    for test in ("tests/test_no_ada_dispatch.py", "tests/test_seed82_focus.py",
                 "tests/test_ada_priority.py"):
        subprocess.run([sys.executable, test], cwd=ROOT, check=True)
    receipt_path = OUT / "routing_adoption.json"
    receipt = read(receipt_path)
    if receipt["status"] not in {"ADOPTED_T5_PAUSED", "APPLIED_VERIFIED"}:
        raise ValueError("Unexpected adoption state")
    queue_before = subprocess.check_output(
        ["squeue", "--clusters=htc", "-h", "-u", "glandau", "-o", "%i|%j|%T|%Z"],
        cwd=ROOT, text=True).splitlines()
    brain_before = [line for line in queue_before if line.endswith("|" + str(ROOT))]
    if any("T5O768" in line or "_s83_" in line for line in brain_before):
        raise ValueError("Paused T5 or seed83 unexpectedly present")
    if any("NAD_NAD_COMBINED_s82_full_5000_a1" in line for line in brain_before):
        raise ValueError("Correction is only valid before the new scientific submission")
    files = [
        "scripts/dispatch_ada_priority.py", "scripts/repair_ada_priority_dispatch.py",
        "submit-jobs/ada_priority_route.sbatch", "tests/test_ada_priority.py",
        "scripts/dispatch_seed82_focus.py", "scripts/dispatch_ada_ablation_v2.py",
        "scripts/dispatch_no_ada.py",
    ]
    sources = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in files}
    if V2.exists():
        if read(V2)["sources"] != sources:
            raise ValueError("Correction policy source drift")
    else:
        save(V2, {
            "registered_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "supersedes_operational_policy": str(V1),
            "v1_sha256": base.sha(V1),
            "correction_reason": "The first dispatcher call stopped before sbatch because the transformed function referenced seed82.POLICY without binding the seed82 module in its execution namespace.",
            "state_before_correction": "T5 paused and callbacks adopted; no reduced-ADA model submitted by the failed dispatcher call.",
            "scientific_change": False, "retry_attempt_consumed": False,
            "allowed_training_seeds": [82], "deferred_training_seeds": [83],
            "paused_families": ["T5O768"], "maximum_GPU_jobs": 4,
            "maximum_reduced_ADA_GPU_jobs": 2,
            "first_freed_slot": "NAD_COMBINED seed82 full60 from fresh initialization after passed capacity32",
            "confirmation_automation": False, "confirmation_opened": False,
            "final_test_access": False, "sources": sources,
        })
    correction = {
        "status": "REGISTERED_BEFORE_NEW_MODEL_SUBMISSION",
        "at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "v1_policy": str(V1), "v1_policy_sha256": base.sha(V1),
        "v2_policy": str(V2), "v2_policy_sha256": base.sha(V2),
        "failed_dispatch_exception": "NameError: name 'seed82' is not defined",
        "t5_already_paused": True, "new_model_submitted_before_correction": False,
        "confirmation_opened": False, "queue_before": brain_before,
    }
    correction_path = OUT / "implementation_correction_v2.json"
    save(correction_path, correction)
    preflight = read(OUT / "preflight.json")
    preflight["priority_policy"] = str(V2)
    preflight["implementation_correction"] = str(correction_path)
    save(OUT / "preflight.json", preflight)
    priority.main()
    queue_after = subprocess.check_output(
        ["squeue", "--clusters=htc", "-h", "-u", "glandau", "-o", "%i|%j|%T|%Z"],
        cwd=ROOT, text=True).splitlines()
    brain_after = [line for line in queue_after if line.endswith("|" + str(ROOT))]
    if any("T5O768" in line or "_s83_" in line for line in brain_after):
        raise ValueError("Post-correction queue contains T5 or seed83")
    if not any("NAD_NAD_COMBINED_s82_full_5000_a1" in line for line in brain_after):
        raise ValueError("Corrected dispatcher did not submit no-ADA combined full")
    correction["status"] = "APPLIED_VERIFIED"
    correction["verified_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    correction["queue_after"] = brain_after
    save(correction_path, correction)
    receipt["status"] = "APPLIED_VERIFIED"
    receipt["implementation_correction"] = str(correction_path)
    receipt["priority_policy"] = str(V2)
    receipt["verified_at_utc"] = correction["verified_at_utc"]
    receipt["post_queue"] = brain_after
    save(receipt_path, receipt)
    print(json.dumps({"status": "APPLIED_VERIFIED", "queue": brain_after}, indent=2))


if __name__ == "__main__":
    main()
