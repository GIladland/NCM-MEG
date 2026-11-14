#!/usr/bin/env python3
"""Queue one standard-QoS Sherlock+MOTH lane after the current context campaign."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from validate_sherlock_moth_ncm import sha256, validate


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "campaign-status/raw_meg_sherlock_moth_60k_v1/jobs.json"
CURRENT_CONTEXT_ENDPOINT = 9209426


def run(command):
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def main():
    if RECEIPT.exists():
        raise FileExistsError("MOTH queue receipt exists; refusing duplicate writers")
    manifests = {}
    for number in range(108, 113):
        path = ROOT / f"experiment-manifests/NCM-{number:03d}.json"
        manifests[number] = validate(path, pending=True)
    jobs = []
    try:
        audit_job = int(run(["sbatch", "--clusters=htc", "--hold", "--parsable",
                             "submit-jobs/sherlock_moth_stage0.sbatch"]).split(";", 1)[0])
        jobs.append({"job_id": audit_job, "experiment_id": "NCM-108", "stage": "audit", "afterok": None})
        # The MOTH science requires its own audit to pass. The existing context
        # endpoint is scheduler pacing only, so its scientific outcome must not
        # gate this independent arm.
        dependency = f"afterok:{audit_job},afterany:{CURRENT_CONTEXT_ENDPOINT}"
        for number, duration in ((109, "00:30:00"), (110, "03:00:00"), (111, "06:00:00")):
            job = int(run([
                "sbatch", "--clusters=htc", "--hold", "--parsable",
                f"--dependency={dependency}", f"--time={duration}",
                f"--job-name=NCM{number:03d}_sherlock_moth_{manifests[number]['stage']}",
                f"--export=ALL,NCM_MOTH_ID=NCM-{number:03d},NCM_MOTH_END_UPDATE=",
                "submit-jobs/sherlock_moth_ncm.sbatch",
            ]).split(";", 1)[0])
            jobs.append({"job_id": job, "experiment_id": f"NCM-{number:03d}",
                         "stage": manifests[number]["stage"], "afterok": dependency})
            dependency = f"afterok:{job}"
        for endpoint in manifests[112]["scheduler_segments"]["segment_end_updates"]:
            job = int(run([
                "sbatch", "--clusters=htc", "--hold", "--parsable",
                f"--dependency={dependency}", "--time=03:30:00",
                f"--job-name=NCM112_sherlock_moth_u{endpoint}",
                f"--export=ALL,NCM_MOTH_ID=NCM-112,NCM_MOTH_END_UPDATE={endpoint}",
                "submit-jobs/sherlock_moth_ncm.sbatch",
            ]).split(";", 1)[0])
            jobs.append({"job_id": job, "experiment_id": "NCM-112", "stage": "full60k",
                         "target_update": endpoint, "afterok": dependency})
            dependency = f"afterok:{job}"
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        receipt = {
            "campaign": "raw_meg_sherlock_moth_60k_v1",
            "qos": "standard",
            "new_gpu_lanes": 1,
            "starts_after_existing_context_endpoint": CURRENT_CONTEXT_ENDPOINT,
            "moth_validation_rows_used": 0,
            "moth_test26_opened": False,
            "jobs": jobs,
            "manifests": {f"NCM-{number:03d}": sha256(ROOT / f"experiment-manifests/NCM-{number:03d}.json")
                          for number in manifests},
            "released": False,
        }
        RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        run(["scontrol", "--clusters=htc", "release", ",".join(str(row["job_id"]) for row in jobs)])
        receipt["released"] = True
        RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        print(json.dumps(receipt, indent=2, sort_keys=True))
    except Exception:
        if jobs:
            print("Submitted jobs remain held: " + ",".join(str(row["job_id"]) for row in jobs))
        raise


if __name__ == "__main__":
    main()
