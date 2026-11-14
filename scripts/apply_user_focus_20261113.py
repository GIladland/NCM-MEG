#!/usr/bin/env python3
"""Apply the user's 2026-11-13 no-ADA/contrastive scheduling decision.

This is an operational change only. It preserves every fitted artifact and
scientific result, stops the active POOLED allocation, holds TEMPORAL after its
current registered segment, and lets the existing guarded dispatcher fill the
freed slot with the already-registered contrastive-only COMBINED arm.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "campaign-status/user_focus_20261113"
REGISTRATION = OUT / "registration.json"
LANES = ROOT / "campaign-status/no_ada_20261111"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run(args: list[str], *, check: bool = True) -> str:
    completed = subprocess.run(
        args, cwd=ROOT, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=check,
    )
    return completed.stdout.strip()


def job(job_id: int) -> str:
    return run(["scontrol", "--clusters=htc", "show", "job", "-o", str(job_id)])


def queue() -> str:
    return run([
        "squeue", "--clusters=htc", "-u", "glandau", "-o",
        "%.18i %.10T %.42j %.10M %.28R",
    ])


def cancel(job_id: int, expected_name: str) -> str:
    detail = job(job_id)
    if f"JobName={expected_name}" not in detail:
        raise ValueError(f"Unexpected job identity for {job_id}: {detail}")
    if "JobState=COMPLETED" in detail or "JobState=CANCELLED" in detail:
        return detail
    run(["scancel", "--clusters=htc", str(job_id)])
    return detail


def update_lane(
    family: str,
    job_id: int,
    *,
    status: str,
    decision: dict,
    append_terminal_event: bool,
) -> dict:
    path = LANES / f"lane_{family}.json"
    ledger = read(path)
    if ledger["family"] != family or ledger["jobs"][-1]["job_id"] != job_id:
        raise ValueError(f"Lane identity drift for {family}")
    ledger["processed_job_id"] = job_id
    ledger["next_request"] = None
    ledger["status"] = status
    ledger["user_decision_20261113"] = decision
    if append_terminal_event and not any(
        event.get("job_id") == job_id and event.get("record_status") == status
        for event in ledger.get("events", [])
    ):
        ledger.setdefault("events", []).append({
            "job_id": job_id,
            "experiment_id": ledger["jobs"][-1]["experiment_id"],
            "state": "CANCELLED_BY_USER",
            "exitcode": "user_stop",
            "record_status": status,
            "at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        })
    save(path, ledger)
    return ledger


def main() -> None:
    registration = read(REGISTRATION)
    if registration["status"] != "REGISTERED_BEFORE_SCHEDULER_CHANGE":
        raise ValueError("Operational decision is not registered")

    pooled = registration["operations"]["NAD_POOLED"]
    temporal = registration["operations"]["NAD_TEMPORAL"]
    before = queue()

    # Stop callbacks first so afterany cannot race a user-requested stop/hold.
    pooled_controller_before = cancel(
        pooled["controller_job_id"], "PNT_noada_priority_v3"
    )
    temporal_controller_before = cancel(
        temporal["controller_job_id"], "PNT_noada_priority_v3"
    )
    pooled_job_before = cancel(
        pooled["job_id"], "NAD_NAD_POOLED_s82_full_15000_a1"
    )

    pooled_ledger = update_lane(
        "NAD_POOLED",
        pooled["job_id"],
        status="USER_STOPPED_NEGATIVE_RESULT",
        decision={
            "preserve_artifacts": True,
            "continue_seed82": False,
            "start_seed83": False,
            "reason": "User judged the validation generations noncompetitive.",
        },
        append_terminal_event=True,
    )
    temporal_ledger = update_lane(
        "NAD_TEMPORAL",
        temporal["job_id"],
        status="USER_REVIEW_HOLD_AFTER_UPDATE10000",
        decision={
            "preserve_running_job": True,
            "review_update": temporal["review_update"],
            "automatic_continuation": False,
            "reason": "Run a few more epochs, inspect lexical/collapse and loss health, then decide.",
        },
        append_terminal_event=False,
    )

    # The registered dispatcher is lock/identity guarded. With POOLED stopped
    # and TEMPORAL held, it can fill one free slot with NCM-321 only.
    dispatcher_output = run([
        "/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python",
        "scripts/dispatch_noada_priority_v3.py",
    ])

    execution = {
        "status": "APPLIED",
        "at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "registration_sha256": hashlib.sha256(REGISTRATION.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "queue_before": before,
        "queue_after": queue(),
        "pooled": {
            "job_before": pooled_job_before,
            "controller_before": pooled_controller_before,
            "lane_status": pooled_ledger["status"],
            "artifacts_preserved": True,
        },
        "temporal": {
            "controller_before": temporal_controller_before,
            "running_job_preserved": temporal["job_id"],
            "lane_status": temporal_ledger["status"],
        },
        "dispatcher_output": dispatcher_output,
        "confirmation_opened": False,
        "final_test_opened": False,
    }
    save(OUT / "execution.json", execution)
    print(json.dumps(execution, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
