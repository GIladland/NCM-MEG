#!/usr/bin/env python3
"""Restore the registered fast-GPU set after fixing MOTH job partitions."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from validate_sherlock_moth_ncm import sha256


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "campaign-status/four_lane_acceleration_20261031/fast_gpu_set.json"
FEATURES = "gpu_gen:Ampere|gpu_gen:Hopper|gpu_gen:Lovelace"
JOBS = (9211642, 9211657, 9211643, 9211658)


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def show(job: int) -> str:
    return run(["scontrol", "--clusters=htc", "show", "job", str(job), "-o"])


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError("fast GPU set already restored")
    before = {str(job): show(job) for job in JOBS}
    if any("JobState=PENDING" not in state for state in before.values()):
        raise ValueError("a target MOTH job is no longer pending")
    if any("Partition=short" not in state for state in before.values()):
        raise ValueError("partition correction is not present on every target job")
    run(["scontrol", "--clusters=htc", "hold", ",".join(map(str, JOBS))])
    for job in JOBS:
        run(["scontrol", "--clusters=htc", "update", f"JobId={job}", f"Features={FEATURES}"])
    record = {
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "registered hardware eligibility restoration",
        "scientific_change": False,
        "reason": (
            "after narrowing to short, the registered Ampere/Hopper/Lovelace "
            "expression is schedulable and adds the fast L40S pool while "
            "continuing to exclude RTX8000/Turing"
        ),
        "partition": "short",
        "features": FEATURES,
        "jobs": list(JOBS),
        "states_before": before,
        "recovery_controller_source_sha256": sha256(
            ROOT / "scripts/recover_moth_capacity32_timeout.py"
        ),
        "released": False,
    }
    RECEIPT.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    run(["scontrol", "--clusters=htc", "release", ",".join(map(str, JOBS))])
    record["released"] = True
    record["released_utc"] = datetime.now(timezone.utc).isoformat()
    record["states_after"] = {str(job): show(job) for job in JOBS}
    RECEIPT.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(RECEIPT.read_text())


if __name__ == "__main__":
    main()
