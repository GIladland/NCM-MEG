#!/usr/bin/env python3
"""Raise the active campaign cap to four GPU writers and remove cross-arm pacing."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from validate_sherlock_moth_ncm import sha256


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "campaign-status/four_lane_acceleration_20261031/registration.json"
FAST_FEATURES = "gpu_gen:Ampere|gpu_gen:Hopper|gpu_gen:Lovelace"


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def show(job: int) -> str:
    return run(["scontrol", "--clusters=htc", "show", "job", str(job), "-o"])


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError("four-lane acceleration already registered")
    jobs = (9209411, 9209412, 9211642, 9211657, 9211643, 9211658)
    before = {str(job): show(job) for job in jobs}
    if any("JobState=PENDING" not in state for state in before.values()):
        raise ValueError("a target allocation is no longer pending")
    marker = json.loads((ROOT / "artifacts/NCM-099/SEGMENT_EPOCH_010.json").read_text())
    if marker.get("status") != "SEGMENT_COMPLETE" or marker.get("epoch") != 10:
        raise ValueError("margin epoch10 endpoint is incomplete")

    controllers = []
    try:
        run(["scontrol", "--clusters=htc", "hold", ",".join(map(str, jobs))])
        run(["scontrol", "--clusters=htc", "update", "JobId=9209411",
             "Dependency=afterany:9209410", "TimeLimit=05:00:00"])
        run(["scontrol", "--clusters=htc", "update", "JobId=9209412",
             "Dependency=afterok:9209411", "TimeLimit=05:00:00"])
        for job in (9211642, 9211657):
            run(["scontrol", "--clusters=htc", "update", f"JobId={job}",
                 "TimeLimit=12:00:00", f"Features={FAST_FEATURES}"])
        run(["scontrol", "--clusters=htc", "update", "JobId=9211643",
             "Dependency=afterok:9211642", "TimeLimit=12:00:00",
             f"Features={FAST_FEATURES}"])
        run(["scontrol", "--clusters=htc", "update", "JobId=9211658",
             "Dependency=afterok:9211657", "TimeLimit=12:00:00",
             f"Features={FAST_FEATURES}"])

        for gate_id, gate_job, full_job in (
            ("NCM-115", 9211642, 9211643),
            ("NCM-119", 9211657, 9211658),
        ):
            controller = int(run([
                "sbatch", "--clusters=htc", "--hold", "--parsable",
                f"--dependency=afterany:{gate_job}",
                f"--job-name={gate_id.replace('-', '')}_capacity32_watch",
                f"--export=ALL,NCM_MOTH_GATE_ID={gate_id},NCM_MOTH_GATE_JOB={gate_job},NCM_MOTH_FULL_JOB={full_job}",
                "submit-jobs/recover_moth_capacity32_timeout.sbatch",
            ]).split(";", 1)[0])
            controllers.append({"experiment_id": gate_id, "job_id": controller,
                                "dependency": f"afterany:{gate_job}",
                                "downstream_job": full_job})

        record = {
            "registered_utc": datetime.now(timezone.utc).isoformat(),
            "authorization": "User explicitly raised the active campaign cap from two to four lanes and requested margin through epoch30 plus MOTH evidence today.",
            "maximum_concurrent_campaign_gpu_writers": 4,
            "scientific_change": False,
            "protected_panels_opened": False,
            "margin": {"epoch15_job": 9209411, "epoch20_job": 9209412,
                       "cross_arm_dependencies_removed": True},
            "moth": {"capacity32_jobs": [9211642, 9211657],
                     "first_full_segment_jobs": [9211643, 9211658],
                     "time_limit": "12:00:00", "preferred_features": FAST_FEATURES,
                     "gate_bypass": False},
            "controllers": controllers,
            "states_before": before,
            "source_hashes": {
                "scripts/recover_moth_capacity32_timeout.py": sha256(ROOT / "scripts/recover_moth_capacity32_timeout.py"),
                "submit-jobs/recover_moth_capacity32_timeout.sbatch": sha256(ROOT / "submit-jobs/recover_moth_capacity32_timeout.sbatch"),
                "scripts/raise_campaign_to_four_lanes.py": sha256(ROOT / "scripts/raise_campaign_to_four_lanes.py"),
            },
            "released": False,
        }
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        RECEIPT.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        run(["scontrol", "--clusters=htc", "release",
             ",".join(map(str, (*jobs, *(row["job_id"] for row in controllers))))])
        record["released"] = True
        record["released_utc"] = datetime.now(timezone.utc).isoformat()
        record["states_after"] = {str(job): show(job) for job in
                                  (*jobs, *(row["job_id"] for row in controllers))}
        RECEIPT.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        print(RECEIPT.read_text())
    except Exception:
        if controllers:
            print("New recovery controllers remain held: " +
                  ",".join(str(row["job_id"]) for row in controllers))
        raise


if __name__ == "__main__":
    main()

