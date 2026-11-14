#!/usr/bin/env python3
"""Repair the held T5 resource edge after the global graph exposed a branch."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
RECEIPT = ROOT / "campaign-status/clean_t5_control_20261108/execution.json"
FIRST = 9304440
TAILS = [9303890, 9294420, 9209426, 9303863]


def run(command: list[str]) -> str:
    return subprocess.check_output(command, text=True).strip()


def live(job: int) -> dict[str, str]:
    raw = run(["scontrol", "--clusters=htc", "show", "job", "-o", str(job)])
    return dict(field.split("=", 1) for field in raw.split() if "=" in field) | {"raw": raw}


def save(value: dict) -> None:
    temporary = RECEIPT.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(RECEIPT)


def main() -> None:
    from start_ncm204_early_transition import graph
    from validate_clean_t5 import sha

    receipt = json.loads(RECEIPT.read_text())
    if receipt.get("released") or len(receipt["new_jobs"]) != 30 or any(row["released"] for row in receipt["new_jobs"]):
        raise ValueError("held submission receipt changed")
    if receipt.get("submission_failure") != "ValueError('held graph exceeds four GPU lanes')":
        raise ValueError("unexpected prior failure")
    for row in receipt["new_jobs"]:
        state = live(int(row["job_id"]))
        if state["JobState"] != "PENDING" or state["RunTime"] != "00:00:00" or state["Reason"] != "JobHeldUser":
            raise ValueError("a T5 allocation is not safely held: " + str(row["job_id"]))
    terminal_states = {str(job): live(job) for job in TAILS}
    if any(state["JobState"] != "PENDING" or state["RunTime"] != "00:00:00" for state in terminal_states.values()):
        raise ValueError("an existing terminal resource path changed")
    before = live(FIRST)
    if before.get("Dependency") != "afterany:9303925(unfulfilled)":
        raise ValueError("first T5 dependency changed")
    dependency = "afterany:" + ":".join(map(str, TAILS))
    run(["scontrol", "--clusters=htc", "update", f"JobId={FIRST}", "Dependency=" + dependency])
    after_first = live(FIRST)
    if not all(str(job) in after_first.get("Dependency", "") for job in TAILS):
        raise ValueError("four-tail resource join was not installed")
    proof = graph()
    receipt["resource_dependency_repair"] = {
        "recorded_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_sha256": sha(ROOT / "scripts/repair_release_clean_t5.py"),
        "reason": "NCM233 terminal already fed the legacy suffix chain; avoid a fifth branch.",
        "first_job": FIRST, "before": before["Dependency"], "after": after_first["Dependency"],
        "existing_terminal_paths": terminal_states, "scientific_ancestry_changed": False,
    }
    receipt["graph_repaired"] = proof
    save(receipt)
    if proof["maximum_gpu_antichain"] > 4:
        receipt["repair_failure"] = "graph still exceeds width four"
        save(receipt)
        raise ValueError(receipt["repair_failure"])
    for row in receipt["new_jobs"]:
        run(["scontrol", "--clusters=htc", "release", str(row["job_id"])])
        row["released"] = True
        save(receipt)
    receipt["released"] = True
    receipt["released_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    receipt["final_test_opened"] = False
    save(receipt)
    print(json.dumps({"status": "RELEASED_AFTER_FOUR_TAIL_JOIN", "first_job": FIRST,
                      "terminal_job": receipt["terminal_job"], "jobs": len(receipt["new_jobs"]),
                      "maximum_gpu_antichain": proof["maximum_gpu_antichain"],
                      "final_test_opened": False}))


if __name__ == "__main__":
    main()
