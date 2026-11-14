#!/usr/bin/env python3
"""Submit the registered read-only NCM-321/NCM-322 loss watcher once."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "campaign-status/contrastive_loss_watch_20261113"
REGISTRATION = OUT / "registration.json"
EXECUTION = OUT / "execution.json"
WATCHER = ROOT / "scripts/watch_contrastive_loss_20261113.py"
SBATCH = ROOT / "submit-jobs/contrastive_loss_watch_20261113.sbatch"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def save(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run(args: list[str]) -> str:
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if EXECUTION.exists():
        raise ValueError("Loss watcher already submitted")
    registration = read(REGISTRATION)
    if registration["status"] != "REGISTERED_BEFORE_MONITOR_SUBMISSION":
        raise ValueError("Loss watcher not registered")
    target = int(registration["capacity"]["job_id"])
    detail = run(["scontrol", "--clusters=htc", "show", "job", "-o", str(target)])
    if "JobName=NAD_NAD_CONTRASTIVE_s82_capacity32_10000_a1" not in detail:
        raise ValueError("NCM-321 scheduler identity drift")
    command = [
        "sbatch", "--clusters=htc", "--hold", "--parsable",
        f"--dependency=after:{target}+5",
        f"--export=ALL,WATCH_CAP_JOB={target}",
        "--job-name=NAD_contrastive_loss_watch",
        "submit-jobs/contrastive_loss_watch_20261113.sbatch",
    ]
    job_id = int(run(command).split(";")[0])
    submitted = run(["scontrol", "--clusters=htc", "show", "job", "-o", str(job_id)])
    run(["scontrol", "--clusters=htc", "release", str(job_id)])
    execution = {
        "status": "SUBMITTED",
        "at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "monitor_job_id": job_id,
        "target_capacity_job_id": target,
        "dependency": f"after:{target}+5",
        "command": command,
        "submitted_job": submitted,
        "registration_sha256": sha(REGISTRATION),
        "watcher_sha256": sha(WATCHER),
        "sbatch_sha256": sha(SBATCH),
        "read_only": True,
        "confirmation_opened": False,
        "final_test_opened": False,
    }
    save(EXECUTION, execution)
    print(json.dumps(execution, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
