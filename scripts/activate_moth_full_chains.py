#!/usr/bin/env python3
"""Activate both MOTH capacity/full chains on the available GPU pool."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from validate_sherlock_moth_ncm import sha256


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "campaign-status/moth_full_chain_activation_20261031/registration.json"
PLAIN_CAPACITY = 9211642
INDICATOR_CAPACITY = 9211657
PLAIN_FULL = tuple(range(9211643, 9211655))
INDICATOR_FULL = tuple(range(9211658, 9211670))
FEATURES = (
    "gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB&"
    "os:redhat9&os_version:9.4&os_flavour:AlmaLinux"
)


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def show(job: int) -> str:
    return run(["scontrol", "--clusters=htc", "show", "job", str(job), "-o"])


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError("MOTH full-chain activation already registered")
    jobs = (PLAIN_CAPACITY, INDICATOR_CAPACITY, *PLAIN_FULL, *INDICATOR_FULL)
    before = {str(job): show(job) for job in jobs}
    if any("JobState=PENDING" not in state for state in before.values()):
        raise ValueError("a MOTH target job is no longer pending")
    run(["scontrol", "--clusters=htc", "hold", ",".join(map(str, jobs))])
    for job in jobs:
        run([
            "scontrol", "--clusters=htc", "update", f"JobId={job}",
            "Partition=interactive,short", f"Features={FEATURES}", "TimeLimit=12:00:00",
        ])
    run([
        "scontrol", "--clusters=htc", "update", f"JobId={PLAIN_CAPACITY}", "Dependency="
    ])
    run([
        "scontrol", "--clusters=htc", "update", f"JobId={INDICATOR_CAPACITY}", "Dependency="
    ])
    for chain, capacity in ((PLAIN_FULL, PLAIN_CAPACITY), (INDICATOR_FULL, INDICATOR_CAPACITY)):
        predecessor = capacity
        for job in chain:
            run([
                "scontrol", "--clusters=htc", "update", f"JobId={job}",
                f"Dependency=afterok:{predecessor}",
            ])
            predecessor = job
    record = {
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "user-directed MOTH full-chain scheduler activation",
        "scientific_change": False,
        "reason": (
            "both capacity32 jobs waited indefinitely for fast-pool priority while "
            "three eligible RTX8000 GPUs were idle on the healthy interactive node"
        ),
        "active_gpu_cap": 4,
        "partition": "interactive,short",
        "features": FEATURES,
        "excluded_node_preserved": "htc-g010",
        "time_limit": "12:00:00",
        "plain_capacity_job": PLAIN_CAPACITY,
        "indicator_capacity_job": INDICATOR_CAPACITY,
        "plain_full_jobs": list(PLAIN_FULL),
        "indicator_full_jobs": list(INDICATOR_FULL),
        "cross_arm_dependencies_removed": True,
        "same_arm_afterok_dependencies_preserved": True,
        "indicator_first_full_remains_held_for_corrected_capacity32_gate": True,
        "recovery_source_sha256": sha256(ROOT / "scripts/recover_moth_capacity32_timeout.py"),
        "states_before": before,
        "released": False,
    }
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    release = [PLAIN_CAPACITY, INDICATOR_CAPACITY, *PLAIN_FULL, *INDICATOR_FULL[1:]]
    run(["scontrol", "--clusters=htc", "release", ",".join(map(str, release))])
    record["released"] = True
    record["released_utc"] = datetime.now(timezone.utc).isoformat()
    record["states_after"] = {str(job): show(job) for job in jobs}
    RECEIPT.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(RECEIPT.read_text())


if __name__ == "__main__":
    main()
