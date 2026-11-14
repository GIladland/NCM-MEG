#!/usr/bin/env python3
"""Cancel a now-unneeded pooled retry and activate the expedited T5 smoke."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "campaign-status/t5_expedite_20261109"
POOLED_PRIMARY = 9303910
POOLED_RETRY = 9303911
T5_FIRST = 9304440
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from submit_prefix2s_best import graph_snapshot, live, run, save
from validate_clean_direct import sha


def main() -> None:
    if str(ROOT) != "/data/engs-pnpl/glandau/BrainNCM":
        raise ValueError("ARC only")
    registration = json.loads((OUT / "activation_registration.json").read_text())
    if sha(ROOT / "scripts/activate_expedited_t5.py") != registration["source_sha256"]:
        raise ValueError("activation source changed")
    output = OUT / "activation_execution.json"
    if output.exists():
        raise FileExistsError("inspect existing activation receipt; never duplicate")
    primary = subprocess.check_output([
        "sacct", "--clusters=htc", "-X", "-j", str(POOLED_PRIMARY),
        "--format=JobIDRaw,JobName,State,ExitCode", "-n", "-P"], text=True).strip()
    if "NCM233_hybrid_45000_a1|COMPLETED|0:0" not in primary:
        raise ValueError("pooled45000 primary is not a clean completion")
    marker = ROOT / "artifacts/NCM-233/SEGMENT_045000.json"
    if not marker.is_file():
        raise FileNotFoundError("pooled45000 completion marker absent")
    marker_record = json.loads(marker.read_text())
    if marker_record.get("updates_completed") != 45000:
        raise ValueError("pooled45000 marker cursor changed")
    retry = live(POOLED_RETRY)
    t5 = live(T5_FIRST)
    if (retry["JobName"] != "NCM233_hybrid_45000_a2" or retry["JobState"] != "PENDING"
            or retry["RunTime"] != "00:00:00"):
        raise ValueError("pooled retry already started or changed")
    if (t5["JobName"] != "NCM247_t5_2_a1" or t5["JobState"] != "PENDING"
            or t5["RunTime"] != "00:00:00"
            or int(re.search(r"afterany:(\d+)", t5["Dependency"]).group(1)) != POOLED_RETRY):
        raise ValueError("T5 first job changed")
    receipt = {
        "registered_at_utc": registration["registered_at_utc"],
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "authorization": registration["authorization"],
        "source_sha256": registration["source_sha256"],
        "pooled_primary_accounting": primary,
        "pooled_marker": marker_record,
        "retry_before": retry, "t5_before": t5,
        "t5_held": False, "retry_cancelled": False, "t5_released": False,
        "final_test_opened": False,
    }
    save(output, receipt)

    def persist() -> None:
        save(output, receipt)

    try:
        run(["scontrol", "--clusters=htc", "hold", str(T5_FIRST)])
        receipt["t5_held"] = True; persist()
        held = live(T5_FIRST)
        if held["JobState"] != "PENDING" or held["RunTime"] != "00:00:00":
            raise ValueError("T5 started during activation hold")
        run(["scancel", "--clusters=htc", str(POOLED_RETRY)])
        receipt["retry_cancelled"] = True; persist()
        for _ in range(30):
            state = subprocess.check_output([
                "sacct", "--clusters=htc", "-X", "-j", str(POOLED_RETRY),
                "--format=State", "-n", "-P"], text=True).strip()
            if state.startswith("CANCELLED"):
                receipt["retry_final_state"] = state; persist(); break
            time.sleep(1)
        else:
            raise TimeoutError("pooled retry cancellation not visible")
        graph = graph_snapshot()
        receipt["graph_after_retry_cancel_held"] = graph; persist()
        if graph["maximum_gpu_antichain"] > 4:
            raise ValueError("activation graph exceeds four lanes")
        run(["scontrol", "--clusters=htc", "release", str(T5_FIRST)])
        receipt["t5_released"] = True
        receipt["t5_after_release"] = live(T5_FIRST)
        receipt["status"] = "EXPEDITED_T5_SMOKE_ACTIVATED"
        receipt["completed_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        persist()
        print(json.dumps({"status": receipt["status"], "cancelled_unused_retry": POOLED_RETRY,
                          "t5_first": T5_FIRST,
                          "maximum_gpu_antichain": graph["maximum_gpu_antichain"],
                          "final_test_opened": False}))
    except Exception as error:
        receipt["failure"] = repr(error); persist(); raise


if __name__ == "__main__":
    main()
