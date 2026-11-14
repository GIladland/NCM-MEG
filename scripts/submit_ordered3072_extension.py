#!/usr/bin/env python3
"""Append the registered NCM-257 continuation to the existing ordered3072 lane."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import re
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "campaign-status/ordered3072_extension92_20261109"
ANCHOR = 9303890
SUCCESSOR = 9294417
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from submit_prefix2s_best import graph_snapshot, live, run, save
from validate_clean_direct import sha


def clean_dependency(value: str) -> str:
    return "" if value == "(null)" else re.sub(r"\([^)]*\)", "", value)


def pending(state: dict) -> bool:
    return state["JobState"] == "PENDING" and state["RunTime"] == "00:00:00"


def main() -> None:
    if str(ROOT) != "/data/engs-pnpl/glandau/BrainNCM":
        raise ValueError("ARC only")
    from ordered3072_extension_support import ENDS, registration, validate

    execution_path = OUT / "execution.json"
    if execution_path.exists():
        raise FileExistsError("inspect existing extension receipt; never duplicate")
    record = registration()
    validate(ROOT / "experiment-manifests/NCM-257.json", pending=True)
    from run_ordered3072_extension import build_source
    build_source()
    if (ROOT / "artifacts/NCM-257").exists():
        raise FileExistsError("NCM-257 artifact root already exists")
    free = shutil.disk_usage(ROOT / "artifacts").free
    if free < 30 * 1024**3:
        raise ValueError("less than30GiB extension headroom")
    anchor = live(ANCHOR)
    successor = live(SUCCESSOR)
    if not pending(anchor) or anchor["JobName"] != "NCM241_hybrid_60000_a2":
        raise ValueError("NCM-241 terminal resource anchor changed")
    if not pending(successor) or str(ANCHOR) not in successor.get("Dependency", ""):
        raise ValueError("ordered3072 downstream successor changed")
    before = graph_snapshot()
    if before["maximum_gpu_antichain"] > 4:
        raise ValueError("existing GPU graph exceeds four lanes")
    receipt = {
        "registered_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "registration_sha256": sha(OUT / "registration.json"),
        "manifest_sha256": record["manifest_sha256"],
        "anchor": anchor, "successor_before": successor,
        "graph_before": before, "storage_free_bytes": free,
        "new_jobs": [], "rewired_successor": None, "released": False,
        "final_test_opened": False,
    }
    save(execution_path, receipt)

    def persist() -> None:
        save(execution_path, receipt)

    predecessor = ANCHOR
    held_successor = False
    try:
        run(["scontrol", "--clusters=htc", "hold", str(SUCCESSOR)])
        held_successor = True
        if not pending(live(SUCCESSOR)):
            raise ValueError("successor started during hold")
        for endpoint in ENDS[1:]:
            first = None
            for attempt in (1, 2):
                environment = f"ALL,NCM_ORDERED3072_EXT_END={endpoint}"
                if first is not None:
                    environment += f",NCM_ORDERED3072_EXT_PREVIOUS={first}"
                command = [
                    "sbatch", "--clusters=htc", "--hold", "--parsable", "--time=06:00:00",
                    "--job-name=NCM257_ordered3072_" + str(endpoint) + f"_a{attempt}",
                    "--export=" + environment, "--dependency=afterany:" + str(predecessor),
                    "submit-jobs/ordered3072_extension.sbatch",
                ]
                job = int(run(command).split(";")[0])
                row = {"job_id": job, "experiment_id": "NCM-257", "end_update": endpoint,
                       "attempt": attempt, "predecessor": predecessor, "retry_of": first,
                       "released": False}
                receipt["new_jobs"].append(row); persist()
                state = live(job)
                if not pending(state) or state["QOS"] != "standard" or "gres/gpu=1" not in state.get("TRES", ""):
                    raise ValueError("held extension allocation verification failed")
                row["held_audit"] = state; persist()
                first = first or job
                predecessor = job
        dependency = clean_dependency(successor["Dependency"])
        dependency = (dependency + "," if dependency else "") + "afterany:" + str(predecessor)
        run(["scontrol", "--clusters=htc", "update", f"JobId={SUCCESSOR}", "Dependency=" + dependency])
        receipt["rewired_successor"] = {"job_id": SUCCESSOR, "before": successor["Dependency"],
                                         "after": live(SUCCESSOR)["Dependency"]}
        receipt["terminal_job"] = predecessor; persist()
        after = graph_snapshot()
        receipt["graph_held"] = after; persist()
        if after["maximum_gpu_antichain"] > 4:
            raise ValueError("held extension graph exceeds four lanes")
        for row in receipt["new_jobs"]:
            run(["scontrol", "--clusters=htc", "release", str(row["job_id"])])
            row["released"] = True; persist()
        run(["scontrol", "--clusters=htc", "release", str(SUCCESSOR)])
        held_successor = False
        receipt["released"] = True
        receipt["completed_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        persist()
        print(json.dumps({"status": "RELEASED", "experiment": "NCM-257",
                          "segments": len(ENDS) - 1, "jobs": len(receipt["new_jobs"]),
                          "first_job": receipt["new_jobs"][0]["job_id"],
                          "terminal_job": predecessor, "target_epoch": 92,
                          "target_update": 130180,
                          "maximum_gpu_antichain": after["maximum_gpu_antichain"],
                          "final_test_opened": False}))
    except Exception as error:
        receipt["submission_failure"] = repr(error)
        receipt["successor_held_for_inspection"] = held_successor
        persist()
        raise


if __name__ == "__main__":
    main()
