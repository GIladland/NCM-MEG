#!/usr/bin/env python3
"""Move the unstarted clean T5 control onto the pooled768 resource lane."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "campaign-status/t5_expedite_20261109"
POOLED_RETRY = 9303911
POOLED_SUCCESSOR = 9303912
T5_FIRST = 9304440
T5_TERMINAL = 9304472
OLD_T5_PARENTS = {9303890, 9294420, 9209426, 9303863}
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from submit_prefix2s_best import graph_snapshot, live, run, save
from validate_clean_direct import sha


def parents(value: str) -> set[int]:
    return {int(x) for x in re.findall(r"afterany:(\d+)", value)}


def pending_zero(state: dict) -> bool:
    return state["JobState"] == "PENDING" and state["RunTime"] == "00:00:00"


def main() -> None:
    if str(ROOT) != "/data/engs-pnpl/glandau/BrainNCM":
        raise ValueError("ARC only")
    registration_path = OUT / "registration.json"
    registration = json.loads(registration_path.read_text())
    if sha(ROOT / "scripts/expedite_t5_control.py") != registration["source_sha256"]:
        raise ValueError("expedite source changed")
    execution_path = OUT / "execution.json"
    if execution_path.exists():
        raise FileExistsError("inspect existing expedite receipt; never duplicate")
    states = {job: live(job) for job in (POOLED_RETRY, POOLED_SUCCESSOR, T5_FIRST, T5_TERMINAL)}
    expected_names = {
        POOLED_RETRY: "NCM233_hybrid_45000_a2",
        POOLED_SUCCESSOR: "NCM233_hybrid_50000_a1",
        T5_FIRST: "NCM247_t5_2_a1",
        T5_TERMINAL: "NCM250_t5_60000_a2",
    }
    if any(not pending_zero(states[job]) or states[job]["JobName"] != expected_names[job]
           for job in states):
        raise ValueError("affected job identity/runtime changed")
    if parents(states[T5_FIRST].get("Dependency", "")) != OLD_T5_PARENTS:
        raise ValueError("T5 resource parents changed")
    if parents(states[POOLED_SUCCESSOR].get("Dependency", "")) != {POOLED_RETRY}:
        raise ValueError("pooled successor dependency changed")
    if any((ROOT / f"artifacts/NCM-{number}").exists() for number in range(247, 251)):
        raise FileExistsError("T5 control has already created an artifact root")

    receipt = {
        "registered_at_utc": registration["registered_at_utc"],
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "authorization": registration["authorization"],
        "source_sha256": registration["source_sha256"],
        "states_before": states,
        "new_t5_dependency": f"afterany:{POOLED_RETRY}",
        "new_pooled_successor_dependency": f"afterany:{POOLED_RETRY},afterany:{T5_TERMINAL}",
        "held": [], "released": [], "final_test_opened": False,
    }
    save(execution_path, receipt)

    def persist() -> None:
        save(execution_path, receipt)

    try:
        for job in (T5_FIRST, POOLED_SUCCESSOR):
            run(["scontrol", "--clusters=htc", "hold", str(job)])
            receipt["held"].append(job); persist()
        for job in (T5_FIRST, POOLED_SUCCESSOR):
            if not pending_zero(live(job)):
                raise ValueError("affected job started during hold")
        before = graph_snapshot()
        receipt["graph_before"] = before; persist()
        if before["maximum_gpu_antichain"] > 4:
            raise ValueError("existing GPU graph exceeds four lanes")

        run(["scontrol", "--clusters=htc", "update", f"JobId={T5_FIRST}",
             f"Dependency=afterany:{POOLED_RETRY}"])
        run(["scontrol", "--clusters=htc", "update", f"JobId={POOLED_SUCCESSOR}",
             f"Dependency=afterany:{POOLED_RETRY},afterany:{T5_TERMINAL}"])
        after_states = {job: live(job) for job in (POOLED_SUCCESSOR, T5_FIRST)}
        if parents(after_states[T5_FIRST]["Dependency"]) != {POOLED_RETRY}:
            raise ValueError("T5 expedite dependency did not stick")
        if parents(after_states[POOLED_SUCCESSOR]["Dependency"]) != {POOLED_RETRY, T5_TERMINAL}:
            raise ValueError("pooled pacing dependency did not stick")
        receipt["states_after_update"] = after_states; persist()
        after = graph_snapshot()
        receipt["graph_after_held"] = after; persist()
        if after["maximum_gpu_antichain"] > 4:
            raise ValueError("expedited graph exceeds four lanes")
        for job in (T5_FIRST, POOLED_SUCCESSOR):
            run(["scontrol", "--clusters=htc", "release", str(job)])
            receipt["released"].append(job); persist()
        receipt["states_after_release"] = {job: live(job) for job in (POOLED_SUCCESSOR, T5_FIRST)}
        receipt["completed_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        receipt["status"] = "T5_CONTROL_EXPEDITED_ON_POOLED768_RESOURCE_LANE"
        persist()
        print(json.dumps({"status": receipt["status"], "t5_first": T5_FIRST,
                          "t5_terminal": T5_TERMINAL,
                          "pooled_resume": POOLED_SUCCESSOR,
                          "maximum_gpu_antichain": after["maximum_gpu_antichain"],
                          "final_test_opened": False}))
    except Exception as error:
        receipt["failure"] = repr(error)
        receipt["held_for_inspection"] = sorted(set(receipt["held"]) - set(receipt["released"]))
        persist()
        raise


if __name__ == "__main__":
    main()
