#!/usr/bin/env python3
"""Defer zero-runtime DIRECT continuation so only no-ADA jobs compete."""

import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "campaign-status/no_ada_20261111"
LEDGER = ROOT / "campaign-status/principled_start_20261110/lane_DIRECT.json"
OUT = ROOT / "campaign-status/noada_priority_20261112"


def run(args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path); tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2) + "\n"); tmp.replace(path)


def detail(job):
    return run(["scontrol", "--clusters=htc", "show", "job", str(job), "-o"])


def main():
    receipt_path = OUT / "direct_deferral_for_noada_signal.json"
    if receipt_path.exists():
        if read(receipt_path)["status"] != "DEFERRED_VERIFIED":
            raise ValueError("Incomplete prior DIRECT deferral")
        print(receipt_path.read_text()); return
    with (COMMON / "dispatcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = read(LEDGER); prior = ledger["jobs"][-1]
        manifest = read(ROOT / f"experiment-manifests/{prior['experiment_id']}.json")
        if (manifest["family"], manifest["seed"], manifest["phase"], prior["end_update"], prior["attempt"]) != ("DIRECT", 82, "full", 45000, 1):
            raise ValueError("Unexpected DIRECT request")
        if ledger.get("processed_job_id") == prior["job_id"]:
            raise ValueError("DIRECT request already processed")
        job_info = detail(prior["job_id"]); controller_info = detail(prior["controller_job_id"])
        if ("JobState=PENDING " not in job_info or "RunTime=00:00:00 " not in job_info
                or "JobName=PNT_DIRECT_s82_full_45000_a1 " not in job_info):
            raise ValueError("DIRECT is no longer an unused pending job")
        if ("JobState=PENDING " not in controller_info or "RunTime=00:00:00 " not in controller_info
                or "Command=" + str(ROOT / "submit-jobs/noada_priority_v3.sbatch") + " " not in controller_info):
            raise ValueError("DIRECT controller changed or started")
        previous = 40000
        marker = read(Path(manifest["artifact_root"]) / f"SEGMENT_{previous:06d}.json")
        manifest_hash = hashlib.sha256((ROOT / f"experiment-manifests/{prior['experiment_id']}.json").read_bytes()).hexdigest()
        if marker["status"] != "SEGMENT_COMPLETE" or marker["update"] != previous or marker["manifest_sha256"] != manifest_hash:
            raise ValueError("DIRECT committed checkpoint mismatch")
        run(["scontrol", "--clusters=htc", "hold", str(prior["job_id"])])
        run(["scontrol", "--clusters=htc", "hold", str(prior["controller_job_id"])])
        request = {key: prior[key] for key in ("experiment_id", "end_update", "attempt")}
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        receipt = {"status": "PREPARED", "at_utc": now,
            "user_authorization": "2026-11-12: expedite no-ADA and obtain information by tomorrow",
            "deferred_DIRECT_job": prior["job_id"], "cancelled_unused_controller": prior["controller_job_id"],
            "last_committed_update": previous, "preserved_request": request,
            "retry_attempt_consumed": False, "running_jobs_cancelled": 0,
            "confirmation_opened": False,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "before_job": job_info, "before_controller": controller_info}
        save(receipt_path, receipt)
        ledger["processed_job_id"] = prior["job_id"]
        ledger["next_request"] = None
        ledger["paused_request"] = request
        ledger["status"] = "DEFERRED_USER_NOADA_SIGNAL_PRIORITY"
        prior["user_noada_signal_deferral"] = str(receipt_path)
        ledger["events"].append({"job_id": prior["job_id"], "experiment_id": prior["experiment_id"],
            "state": "ADMINISTRATIVE_ZERO_RUNTIME_DEFERRAL", "at_utc": now,
            "exact_request_preserved": request})
        save(LEDGER, ledger)
        run(["scancel", "--clusters=htc", str(prior["controller_job_id"])])
        run(["scancel", "--clusters=htc", str(prior["job_id"])])
        receipt["status"] = "DEFERRED_VERIFIED"
        save(receipt_path, receipt)
    print(json.dumps({"status": receipt["status"], "preserved_request": request,
                      "running_jobs_cancelled": 0}, indent=2))


if __name__ == "__main__":
    main()
