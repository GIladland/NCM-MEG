#!/usr/bin/env python3
"""Bind the user's epoch-30 minimum to the active NCM-298 lane ledger."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "campaign-status/noada_combined_epoch30_20261113"
REGISTRATION = OUT / "registration.json"
EXECUTION = OUT / "execution.json"
LANE = ROOT / "campaign-status/no_ada_20261111/lane_NAD_COMBINED.json"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def save(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    if EXECUTION.exists():
        raise ValueError("Epoch-30 floor already bound")
    registration = read(REGISTRATION)
    if registration["status"] != "REGISTERED_BEFORE_OPERATIONAL_LEDGER_UPDATE":
        raise ValueError("Epoch-30 floor is not registered")
    lane = read(LANE)
    if lane.get("family") != "NAD_COMBINED":
        raise ValueError("Wrong lane")
    latest = lane["jobs"][-1]
    if latest.get("experiment_id") != "NCM-298" or latest.get("end_update") != 20000:
        raise ValueError("Unexpected active NCM-298 request")
    detail = subprocess.check_output([
        "scontrol", "--clusters=htc", "show", "job", "-o", str(latest["job_id"])
    ], cwd=ROOT, text=True).strip()
    if "JobName=NAD_NAD_COMBINED_s82_full_20000_a1" not in detail:
        raise ValueError("Scheduler identity drift")

    lane["user_minimum_20261113"] = {
        "complete_epoch": 30,
        "exact_update": 41610,
        "required_segment_end_update": 45000,
        "continue_after_minimum_under_registered_full60": True,
        "do_not_pause_before_minimum": True,
        "registered_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "registration_sha256": hashlib.sha256(REGISTRATION.read_bytes()).hexdigest(),
    }
    save(LANE, lane)
    execution = {
        "status": "BOUND_TO_ACTIVE_LANE",
        "at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "active_job_id": latest["job_id"],
        "active_controller_job_id": latest["controller_job_id"],
        "active_request_end_update": latest["end_update"],
        "minimum": registration["minimum"],
        "scheduler_job": detail,
        "scientific_budget_changed": False,
        "confirmation_opened": False,
        "final_test_opened": False
    }
    save(EXECUTION, execution)
    print(json.dumps(execution, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
