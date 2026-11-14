#!/usr/bin/env python3
"""Recover one incomplete MOTH capacity-32 allocation without changing its budget."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from validate_sherlock_moth_ncm import sha256


ROOT = Path(__file__).resolve().parents[1]
FAST_FEATURES = (
    "gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB&"
    "os:redhat9&os_version:9.4&os_flavour:AlmaLinux"
)


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", choices=("NCM-115", "NCM-119"), required=True)
    parser.add_argument("--predecessor-job", type=int, required=True)
    parser.add_argument("--downstream-job", type=int, required=True)
    args = parser.parse_args()
    output = ROOT / "artifacts" / args.experiment_id
    receipt = (ROOT / "campaign-status/four_lane_acceleration_20261031" /
               f"{args.experiment_id}_capacity32_recovery.json")
    if receipt.exists():
        raise FileExistsError("capacity32 recovery already registered")
    result_path = output / "result.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text())
        receipt.write_text(json.dumps({
            "checked_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_id": args.experiment_id,
            "predecessor_job": args.predecessor_job,
            "recovery_required": False,
            "completed_status": result.get("status"),
        }, indent=2, sort_keys=True) + "\n")
        print(receipt.read_text())
        return
    state = run(["sacct", "--clusters=htc", "-X", "-j", str(args.predecessor_job),
                 "--format=State", "-n", "-P"]).splitlines()[0].strip()
    allowed = {"TIMEOUT", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "CANCELLED", "PREEMPTED"}
    if state not in allowed:
        raise ValueError(f"incomplete gate has non-recoverable state {state}")
    resume = output / "resume.pt"
    if not resume.is_file():
        raise FileNotFoundError("incomplete gate has no exact resume state")
    checkpoint_sha = sha256(resume)
    manifest = ROOT / "experiment-manifests" / f"{args.experiment_id}.json"
    job = int(run([
        "sbatch", "--clusters=htc", "--hold", "--parsable", "--time=12:00:00",
        "--partition=interactive,short",
        f"--constraint={FAST_FEATURES}",
        f"--job-name={args.experiment_id.replace('-', '')}_capacity32_resume",
        f"--export=ALL,NCM_DATASET_ID={args.experiment_id},NCM_DATASET_END_UPDATE=",
        "submit-jobs/dataset_indicator.sbatch",
    ]).split(";", 1)[0])
    record = {
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": args.experiment_id,
        "classification": "infrastructure exact-resume recovery",
        "predecessor_job": args.predecessor_job,
        "predecessor_state": state,
        "checkpoint_sha256": checkpoint_sha,
        "manifest_sha256": sha256(manifest),
        "completion_budget_updates": 10000,
        "scientific_budget_extension": False,
        "same_wandb_identity": True,
        "recovery_job": job,
        "downstream_job": args.downstream_job,
        "released": False,
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    run(["scontrol", "--clusters=htc", "update", f"JobId={args.downstream_job}",
         f"Dependency=afterok:{job}"])
    run(["scontrol", "--clusters=htc", "release", str(job)])
    record["released"] = True
    record["released_utc"] = datetime.now(timezone.utc).isoformat()
    receipt.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(receipt.read_text())


if __name__ == "__main__":
    main()

