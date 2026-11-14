#!/usr/bin/env python3
"""Cancel one infrastructure retry only after its primary completed cleanly."""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "campaign-status/ordered768_epoch60_acceleration_20261109"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from submit_prefix2s_best import live, run, save
from validate_clean_direct import sha


def accounting(job: int) -> str:
    return subprocess.check_output([
        "sacct", "--clusters=htc", "-X", "-j", str(job),
        "--format=JobIDRaw,JobName,State,ExitCode", "-n", "-P"], text=True).strip()


def main() -> None:
    registration = json.loads((OUT / "registration.json").read_text())
    if sha(ROOT / "scripts/skip_completed_segment_retry.py") != registration["source_sha256"]["scripts/skip_completed_segment_retry.py"]:
        raise ValueError("retry relay source changed")
    primary = int(os.environ["NCM_WATCH_PRIMARY"])
    mapping = {int(row["primary"]): row for row in registration["relays"]}
    if primary not in mapping:
        raise ValueError("unregistered primary")
    row = mapping[primary]
    retry = int(row["retry"])
    receipt_path = OUT / f"watch_{primary}.json"
    if receipt_path.exists():
        raise FileExistsError("retry relay receipt already exists")
    primary_accounting = accounting(primary)
    receipt = {
        "observed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "registration_sha256": sha(OUT / "registration.json"),
        "relay": row, "primary_accounting": primary_accounting,
        "action": "KEEP_RETRY", "final_test_opened": False,
    }
    save(receipt_path, receipt)
    expected = f"{primary}|{row['primary_name']}|COMPLETED|0:0"
    if expected not in primary_accounting:
        receipt["reason"] = "primary did not complete cleanly; preserve infrastructure retry"
        save(receipt_path, receipt); print(json.dumps(receipt)); return
    marker = ROOT / f"artifacts/{row['experiment']}/SEGMENT_{int(row['endpoint']):06d}.json"
    if not marker.is_file():
        receipt["reason"] = "completion marker absent; preserve infrastructure retry"
        save(receipt_path, receipt); print(json.dumps(receipt)); return
    marker_record = json.loads(marker.read_text())
    if (marker_record.get("status") != "SEGMENT_COMPLETE"
            or marker_record.get("updates_completed") != int(row["endpoint"])
            or marker_record.get("manifest_sha256") != row["manifest_sha256"]):
        receipt["reason"] = "completion marker identity mismatch; preserve infrastructure retry"
        receipt["marker"] = marker_record
        save(receipt_path, receipt); print(json.dumps(receipt)); return
    receipt["marker"] = marker_record
    try:
        retry_state = live(retry)
    except subprocess.CalledProcessError:
        receipt["reason"] = "retry already left live scheduler"
        receipt["retry_accounting"] = accounting(retry)
        save(receipt_path, receipt); print(json.dumps(receipt)); return
    receipt["retry_before"] = retry_state
    if (retry_state["JobName"] != row["retry_name"] or retry_state["JobState"] != "PENDING"
            or retry_state["RunTime"] != "00:00:00"):
        receipt["reason"] = "retry is not an untouched pending allocation"
        save(receipt_path, receipt); print(json.dumps(receipt)); return
    run(["scancel", "--clusters=htc", str(retry)])
    for _ in range(30):
        state = accounting(retry)
        if "|CANCELLED" in state:
            receipt["retry_accounting"] = state
            receipt["action"] = "CANCELLED_UNUSED_INFRASTRUCTURE_RETRY"
            receipt["reason"] = "clean primary and exact segment marker already satisfy the segment"
            receipt["completed_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            save(receipt_path, receipt); print(json.dumps(receipt)); return
        time.sleep(1)
    raise TimeoutError("retry cancellation not visible")


if __name__ == "__main__":
    main()
