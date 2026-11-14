#!/usr/bin/env python3
"""Start plain then indicator full MOTH runs before capacity32 completes."""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from promote_indicator_sentence_gate import atomic_json
from validate_sherlock_moth_ncm import sha256


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "campaign-status/moth_speculative_full_start_v1/registration.json"
PLAIN_GATE = "NCM-115"
INDICATOR_GATE = "NCM-119"
PLAIN_CAPACITY_JOB = 9211642
INDICATOR_CAPACITY_JOB = 9211657
PLAIN_FULL_JOB = 9211643
INDICATOR_FULL_JOB = 9211658
PLAIN_WATCHER = 9218453
INDICATOR_CONTROLLER = 9218729


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def show(job: int) -> str:
    return run(["scontrol", "--clusters=htc", "show", "job", str(job), "-o"])


def provisional(experiment_id: str, kind: str) -> dict:
    manifest_path = ROOT / "experiment-manifests" / f"{experiment_id}.json"
    manifest = json.loads(manifest_path.read_text())
    evaluation = json.loads(
        (ROOT / "artifacts" / experiment_id / "eval_004000.json").read_text()
    )
    scores = {name: float(value) for name, value in evaluation["strict_f1"].items()}
    if kind == "plain":
        margin = float(evaluation["margin"])
        threshold = float(manifest["success_gate"]["worst_control_margin_min"])
        passed = scores["matched"] >= 0.5 and margin >= threshold
        control = evaluation["worst_control"]
    else:
        margin = scores["matched"] - max(scores["circular"], scores["shuffled"])
        threshold = 0.25
        passed = scores["matched"] >= 0.5 and margin >= threshold
        control = "strongest within-recording circular/shuffled"
    if not passed:
        raise ValueError(f"{experiment_id} does not pass the update4000 speculative gate")
    return {
        "status": "PASSED_FITTED",
        "provisional": True,
        "scientific_classification": "user-authorized speculative execution only",
        "experiment_id": experiment_id,
        "manifest_sha256": sha256(manifest_path),
        "updates_assessed": 4000,
        "registered_endpoint_updates": 10000,
        "matched_f1": scores["matched"],
        "provisional_margin": margin,
        "provisional_control": control,
        "provisional_threshold": threshold,
        "invalid_if_final_capacity32_gate_fails": True,
        "user_authorization": (
            "2026-10-31: start plain interleaved full first and indicator soon after"
        ),
        "registered_utc": datetime.now(timezone.utc).isoformat(),
    }


def submit_audit(*, dependency: int, experiment_id: str, kind: str, chain: str) -> int:
    exported = ",".join([
        "ALL", f"NCM_SPEC_GATE_ID={experiment_id}", f"NCM_SPEC_GATE_KIND={kind}",
        f"NCM_SPEC_FULL_CHAIN={chain}",
    ])
    output = run([
        "sbatch", "--clusters=htc", "--hold", "--parsable",
        f"--dependency=afterany:{dependency}",
        f"--job-name={experiment_id.replace('-', '')}_spec_final_audit",
        f"--export={exported}",
        "submit-jobs/audit_speculative_moth_gate.sbatch",
    ])
    return int(output.split(";", 1)[0])


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError("speculative MOTH full start already registered")
    jobs = (PLAIN_CAPACITY_JOB, INDICATOR_CAPACITY_JOB, PLAIN_FULL_JOB, INDICATOR_FULL_JOB)
    before = {str(job): show(job) for job in jobs}
    if "JobState=RUNNING" not in before[str(PLAIN_CAPACITY_JOB)]:
        raise ValueError("plain capacity32 is not running")
    if "JobState=RUNNING" not in before[str(INDICATOR_CAPACITY_JOB)]:
        raise ValueError("indicator capacity32 is not running")
    if any("JobState=PENDING" not in before[str(job)] for job in (PLAIN_FULL_JOB, INDICATOR_FULL_JOB)):
        raise ValueError("a first full MOTH job is not pending")
    plain_marker = ROOT / "artifacts" / PLAIN_GATE / "PASSED_FITTED.json"
    indicator_marker = ROOT / "artifacts" / INDICATOR_GATE / "PASSED_FITTED.json"
    if plain_marker.exists() or indicator_marker.exists():
        raise FileExistsError("a capacity32 promotion marker already exists")
    plain = provisional(PLAIN_GATE, "plain")
    indicator = provisional(INDICATOR_GATE, "indicator")
    atomic_json(plain_marker, plain)
    atomic_json(indicator_marker, indicator)
    plain_audit = submit_audit(
        dependency=PLAIN_WATCHER, experiment_id=PLAIN_GATE,
        kind="plain", chain="9211643-9211654",
    )
    indicator_audit = submit_audit(
        dependency=INDICATOR_CONTROLLER, experiment_id=INDICATOR_GATE,
        kind="indicator", chain="9211658-9211669",
    )
    record = {
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "user-authorized outcome-aware speculative full execution",
        "plain_update4000_gate": plain,
        "indicator_update4000_gate": indicator,
        "plain_full_job": PLAIN_FULL_JOB,
        "indicator_full_job": INDICATOR_FULL_JOB,
        "plain_final_audit_job": plain_audit,
        "indicator_final_audit_job": indicator_audit,
        "capacity32_jobs_continue_to_registered_10000_endpoint": True,
        "full_results_provisional_until_final_audit": True,
        "active_gpu_cap": 4,
        "states_before": before,
        "released": False,
    }
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    run(["scontrol", "--clusters=htc", "update", f"JobId={PLAIN_FULL_JOB}", "Dependency="])
    run(["scontrol", "--clusters=htc", "update", f"JobId={INDICATOR_FULL_JOB}", "Dependency="])
    run(["scontrol", "--clusters=htc", "release", str(plain_audit)])
    run(["scontrol", "--clusters=htc", "release", str(indicator_audit)])
    # Plain is not held; clearing its dependency makes it eligible immediately.
    plain_started = False
    for _ in range(12):
        state = show(PLAIN_FULL_JOB)
        if "JobState=RUNNING" in state:
            plain_started = True
            break
        time.sleep(2)
    run(["scontrol", "--clusters=htc", "release", str(INDICATOR_FULL_JOB)])
    record["plain_started_before_indicator_release"] = plain_started
    record["indicator_released_utc"] = datetime.now(timezone.utc).isoformat()
    record["released"] = True
    record["states_after"] = {
        str(job): show(job)
        for job in (*jobs, plain_audit, indicator_audit)
    }
    RECEIPT.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(RECEIPT.read_text())


if __name__ == "__main__":
    main()
