#!/usr/bin/env python3
"""Submit the registered held standard-QoS NCM-088 epoch chain atomically."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from train_pooled_bilateral5s_recovery_epoch50 import sha256, validate


ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--controller-job", default=os.environ.get("SLURM_JOB_ID"))
    args = parser.parse_args()
    if not args.controller_job:
        raise ValueError("controller job ID required")
    manifest = validate(args.manifest)
    segments = manifest["scheduler_segments"]
    jobs = []
    dependency = str(args.controller_job)
    try:
        for epoch in segments:
            output = run([
                "sbatch", "--clusters=htc", "--hold", "--parsable",
                f"--dependency=afterok:{dependency}",
                f"--job-name=NCM088_pooled5s_e{epoch}",
                f"--export=ALL,NCM_POOLED_END_EPOCH={epoch}",
                "submit-jobs/pooled_bilateral5s_recovery_epoch50.sbatch",
            ])
            job_id = int(output.split(";", 1)[0])
            jobs.append({"job_id": job_id, "afterok": int(dependency), "target_epoch": epoch})
            dependency = str(job_id)
        status_path = ROOT / "campaign-status/pooled_bilateral5s_recovery_v1/jobs.json"
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status = {
            "experiment_id": "NCM-088",
            "manifest_sha256": sha256(args.manifest),
            "controller_job": int(args.controller_job),
            "qos": "standard",
            "jobs": jobs,
            "released": False,
        }
        status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
        run(["scontrol", "--clusters=htc", "release", ",".join(str(row["job_id"]) for row in jobs)])
        status["released"] = True
        status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
        print(json.dumps(status, indent=2, sort_keys=True), flush=True)
    except Exception:
        if jobs:
            print("Continuation jobs remain held after submission failure: " + ",".join(str(row["job_id"]) for row in jobs), flush=True)
        raise


if __name__ == "__main__":
    main()
