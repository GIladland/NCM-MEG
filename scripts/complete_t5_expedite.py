#!/usr/bin/env python3
"""Complete the held T5 priority rewire without branching above four lanes."""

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
PREFIX2_TERMINAL = 9308227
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
    registration = json.loads((OUT / "recovery_registration.json").read_text())
    if sha(ROOT / "scripts/complete_t5_expedite.py") != registration["source_sha256"]:
        raise ValueError("recovery source changed")
    previous = json.loads((OUT / "execution.json").read_text())
    if previous.get("failure") != "ValueError('expedited graph exceeds four lanes')":
        raise ValueError("unexpected initial rewire state")
    output = OUT / "recovery_execution.json"
    if output.exists():
        raise FileExistsError("inspect existing recovery receipt; never duplicate")
    states = {job: live(job) for job in (POOLED_RETRY, POOLED_SUCCESSOR, T5_FIRST,
                                         T5_TERMINAL, PREFIX2_TERMINAL)}
    expected_names = {
        POOLED_RETRY: "NCM233_hybrid_45000_a2",
        POOLED_SUCCESSOR: "NCM233_hybrid_50000_a1",
        T5_FIRST: "NCM247_t5_2_a1",
        T5_TERMINAL: "NCM250_t5_60000_a2",
        PREFIX2_TERMINAL: "NCM256_prefix2_coarse_a2",
    }
    if any(not pending_zero(states[job]) or states[job]["JobName"] != expected_names[job]
           for job in states):
        raise ValueError("held recovery job identity/runtime changed")
    if states[T5_FIRST].get("JobReason") not in (None, "JobHeldUser") and "JobHeldUser" not in states[T5_FIRST]["raw"]:
        raise ValueError("T5 first job is not held")
    if parents(states[T5_FIRST]["Dependency"]) != {POOLED_RETRY}:
        raise ValueError("T5 priority edge changed")
    if parents(states[POOLED_SUCCESSOR]["Dependency"]) != {POOLED_RETRY, T5_TERMINAL}:
        raise ValueError("pooled held edge changed")
    if any((ROOT / f"artifacts/NCM-{number}").exists() for number in range(247, 251)):
        raise FileExistsError("T5 control started while held")

    receipt = {
        "registered_at_utc": registration["registered_at_utc"],
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "authorization": registration["authorization"],
        "source_sha256": registration["source_sha256"],
        "states_before": states,
        "new_pooled_successor_dependency": f"afterany:{POOLED_RETRY},afterany:{PREFIX2_TERMINAL}",
        "released": [], "final_test_opened": False,
    }
    save(output, receipt)

    def persist() -> None:
        save(output, receipt)

    try:
        run(["scontrol", "--clusters=htc", "update", f"JobId={POOLED_SUCCESSOR}",
             f"Dependency=afterany:{POOLED_RETRY},afterany:{PREFIX2_TERMINAL}"])
        changed = live(POOLED_SUCCESSOR)
        if not pending_zero(changed) or parents(changed["Dependency"]) != {POOLED_RETRY, PREFIX2_TERMINAL}:
            raise ValueError("serial recovery dependency did not stick")
        receipt["pooled_successor_after_update"] = changed; persist()
        graph = graph_snapshot()
        receipt["graph_after_serialization"] = graph; persist()
        if graph["maximum_gpu_antichain"] > 4:
            raise ValueError("serialized T5/prefix2/pooled graph still exceeds four lanes")
        for job in (T5_FIRST, POOLED_SUCCESSOR):
            run(["scontrol", "--clusters=htc", "release", str(job)])
            receipt["released"].append(job); persist()
        receipt["states_after_release"] = {job: live(job) for job in (T5_FIRST, POOLED_SUCCESSOR)}
        receipt["status"] = "T5_THEN_PREFIX2_THEN_POOLED_SERIALIZATION_RELEASED"
        receipt["completed_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        persist()
        print(json.dumps({"status": receipt["status"], "t5_first": T5_FIRST,
                          "t5_terminal": T5_TERMINAL, "prefix2_terminal": PREFIX2_TERMINAL,
                          "pooled_resume": POOLED_SUCCESSOR,
                          "maximum_gpu_antichain": graph["maximum_gpu_antichain"],
                          "final_test_opened": False}))
    except Exception as error:
        receipt["failure"] = repr(error); persist(); raise


if __name__ == "__main__":
    main()
