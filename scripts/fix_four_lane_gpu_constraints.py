#!/usr/bin/env python3
"""Replace an unschedulable GPU-generation expression with valid ARC features."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from validate_sherlock_moth_ncm import sha256


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "campaign-status/four_lane_acceleration_20261031/constraint_correction.json"
FEATURES = (
    "gpu_mem:40GB|gpu_mem:80GB|gpu_mem:94GB&"
    "os:redhat9&os_version:9.4&os_flavour:AlmaLinux"
)
JOBS = (9211642, 9211657, 9211643, 9211658)


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def show(job: int) -> str:
    return run(["scontrol", "--clusters=htc", "show", "job", str(job), "-o"])


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError("constraint correction already registered")
    before = {str(job): show(job) for job in JOBS}
    if "Reason=BadConstraints" not in before["9211642"]:
        raise ValueError("expected plain capacity32 BadConstraints state not present")
    if any("JobState=PENDING" not in state for state in before.values()):
        raise ValueError("a target MOTH job is no longer pending")
    run(["scontrol", "--clusters=htc", "hold", ",".join(map(str, JOBS))])
    for job in JOBS:
        run(["scontrol", "--clusters=htc", "update", f"JobId={job}", f"Features={FEATURES}"])
    record = {
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "scheduler constraint implementation correction",
        "scientific_change": False,
        "reason": "gpu_gen OR expression produced BadConstraints; use the project's known-valid gpu_mem/OS expression while excluding 48GB RTX8000 nodes",
        "features": FEATURES,
        "jobs": list(JOBS),
        "states_before": before,
        "recovery_controller_source_sha256": sha256(ROOT / "scripts/recover_moth_capacity32_timeout.py"),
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
