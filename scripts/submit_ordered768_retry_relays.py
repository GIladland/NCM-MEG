#!/usr/bin/env python3
"""Queue CPU-only relays that skip unnecessary ordered768 GPU retries."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "campaign-status/ordered768_epoch60_acceleration_20261109"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from submit_prefix2s_best import live, run, save
from validate_clean_direct import sha


def main() -> None:
    if str(ROOT) != "/data/engs-pnpl/glandau/BrainNCM":
        raise ValueError("ARC only")
    registration = json.loads((OUT / "registration.json").read_text())
    for relative, digest in registration["source_sha256"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError("relay source changed: " + relative)
    output = OUT / "execution.json"
    if output.exists():
        raise FileExistsError("inspect existing relay submission receipt")
    observed = {}
    for row in registration["relays"]:
        primary, retry = int(row["primary"]), int(row["retry"])
        primary_state, retry_state = live(primary), live(retry)
        if primary_state["JobName"] != row["primary_name"] or retry_state["JobName"] != row["retry_name"]:
            raise ValueError("ordered768 job identity changed")
        if retry_state["JobState"] != "PENDING" or retry_state["RunTime"] != "00:00:00":
            raise ValueError("ordered768 retry already started")
        if set(map(int, re.findall(r"afterany:(\d+)", retry_state["Dependency"]))) != {primary}:
            raise ValueError("ordered768 retry dependency changed")
        observed[str(primary)] = {"primary": primary_state, "retry": retry_state}
    receipt = {
        "registered_at_utc": registration["registered_at_utc"],
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "registration_sha256": sha(OUT / "registration.json"),
        "observed": observed, "jobs": [], "released": False,
        "gpu_jobs_added": 0, "final_test_opened": False,
    }
    save(output, receipt)

    def persist() -> None:
        save(output, receipt)

    try:
        for row in registration["relays"]:
            primary = int(row["primary"])
            job = int(run([
                "sbatch", "--clusters=htc", "--hold", "--parsable",
                "--job-name=NCM_ordered768_retry_relay_" + str(row["endpoint"]),
                "--export=ALL,NCM_WATCH_PRIMARY=" + str(primary),
                "--dependency=afterany:" + str(primary),
                "submit-jobs/ordered768_retry_relay.sbatch",
            ]).split(";")[0])
            state = live(job)
            if (state["JobState"] != "PENDING" or state["RunTime"] != "00:00:00"
                    or "gres/gpu" in state.get("TRES", "")):
                raise ValueError("relay allocation is not held CPU-only")
            receipt["jobs"].append({"job_id": job, "primary": primary,
                                    "endpoint": row["endpoint"], "held_audit": state,
                                    "released": False}); persist()
        for row in receipt["jobs"]:
            run(["scontrol", "--clusters=htc", "release", str(row["job_id"])])
            row["released"] = True; persist()
        receipt["released"] = True
        receipt["completed_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        persist()
        print(json.dumps({"status": "ORDERED768_RETRY_RELAYS_RELEASED",
                          "relay_jobs": [row["job_id"] for row in receipt["jobs"]],
                          "gpu_jobs_added": 0, "final_test_opened": False}))
    except Exception as error:
        receipt["failure"] = repr(error); persist(); raise


if __name__ == "__main__":
    main()
