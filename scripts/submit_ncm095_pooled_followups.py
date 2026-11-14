#!/usr/bin/env python3
"""Attach NCM-095 W&B sync jobs to the dynamically registered NCM-088 chain."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "campaign-status/pooled_bilateral5s_recovery_v1/jobs.json"
DESTINATION = ROOT / "campaign-status/ncm095_unified_wandb/pooled_sync_jobs.json"


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def main() -> None:
    if DESTINATION.exists():
        existing = json.loads(DESTINATION.read_text())
        if existing.get("released"):
            print(json.dumps(existing, indent=2, sort_keys=True))
            return
        raise ValueError("incomplete pooled sync registration already exists")
    source = json.loads(SOURCE.read_text())
    if source.get("experiment_id") != "NCM-088" or source.get("qos") != "standard":
        raise ValueError("unexpected NCM-088 scheduler receipt")
    if not source.get("released") or not source.get("jobs"):
        raise ValueError("NCM-088 scheduler chain is not released")

    submitted = []
    try:
        for row in source["jobs"]:
            output = run([
                "sbatch", "--clusters=htc", "--hold", "--parsable",
                f"--dependency=afterany:{int(row['job_id'])}",
                f"--job-name=NCM095_sync_pool_e{int(row['target_epoch'])}",
                "submit-jobs/sync_ncm_unified_validation_wandb.sbatch",
            ])
            submitted.append({
                "job_id": int(output.split(";", 1)[0]),
                "afterany": int(row["job_id"]),
                "source_target_epoch": int(row["target_epoch"]),
            })
        DESTINATION.parent.mkdir(parents=True, exist_ok=True)
        receipt = {
            "experiment_id": "NCM-095",
            "source_experiment_id": "NCM-088",
            "qos": "standard",
            "jobs": submitted,
            "released": False,
        }
        DESTINATION.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        run(["scontrol", "--clusters=htc", "release", ",".join(str(row["job_id"]) for row in submitted)])
        receipt["released"] = True
        DESTINATION.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)
    except Exception:
        if submitted:
            print(
                "NCM-095 pooled sync jobs remain held: "
                + ",".join(str(row["job_id"]) for row in submitted),
                flush=True,
            )
        raise


if __name__ == "__main__":
    main()
