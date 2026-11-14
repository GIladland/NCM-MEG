#!/usr/bin/env python3
"""Read-only health watcher for NCM-321 and early NCM-322 loss telemetry."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "campaign-status/contrastive_loss_watch_20261113"
REGISTRATION = OUT / "registration.json"
LANE = ROOT / "campaign-status/no_ada_20261111/lane_NAD_CONTRASTIVE.json"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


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


def job_state(job_id: int) -> str:
    raw = run([
        "sacct", "--clusters=htc", "-n", "-X", "-P", "-j", str(job_id),
        "--format=JobIDRaw,State,ExitCode",
    ], check=False)
    for line in raw.splitlines():
        fields = line.split("|")
        if fields[0] == str(job_id):
            return fields[1].split()[0].rstrip("+")
    return "UNKNOWN"


def mean(rows: list[dict], key: str) -> float | None:
    values = [float(row["complete_epoch_means"][key]) for row in rows]
    return statistics.fmean(values) if values else None


def artifact_snapshot(experiment_id: str, job_id: int) -> dict:
    folder = ROOT / f"artifacts/{experiment_id}"
    epochs = read_jsonl(folder / "training_epoch_means.jsonl")
    samples = read_jsonl(folder / "training_samples.jsonl")
    window = min(20, len(epochs))
    early = epochs[:window]
    recent = epochs[-window:] if window else []
    component_names = ("code_CE", "cosine", "contrastive", "strict_presence", "total")
    finite = all(
        math.isfinite(float(row["complete_epoch_means"][key]))
        for row in epochs for key in component_names
    )
    latest = epochs[-1] if epochs else None
    gradients = samples[-1].get("gradient_norms", {}) if samples else {}
    expected_groups = {"conformer", "bridge", "decoder", "head"}
    errors = []
    for path in (ROOT / "submit-jobs").glob(f"*-{job_id}.err"):
        for line in path.read_text(errors="replace").splitlines():
            if any(token in line for token in (
                "Traceback", "CUDA out of memory", "RuntimeError", "ValueError", "Exception"
            )):
                errors.append(line)
    trends = {}
    for key in ("code_CE", "contrastive", "total"):
        first, last = mean(early, key), mean(recent, key)
        trends[key] = {
            "early_mean": first,
            "recent_mean": last,
            "recent_not_above_early": (
                None if first is None or last is None else last <= first
            ),
        }
    return {
        "experiment_id": experiment_id,
        "job_id": job_id,
        "job_state": job_state(job_id),
        "complete_epochs": len(epochs),
        "latest": latest,
        "trends": trends,
        "health": {
            "finite_components": finite,
            "cosine_exactly_zero": all(
                float(row["complete_epoch_means"]["cosine"]) == 0.0
                and float(row["complete_epoch_means"]["weighted_cosine"]) == 0.0
                for row in epochs
            ),
            "positive_gradients_all_groups": (
                expected_groups <= gradients.keys()
                and all(float(gradients[group]) > 0 for group in expected_groups)
            ),
            "error_signatures": errors[-20:],
        },
    }


def full_job() -> int | None:
    if not LANE.exists():
        return None
    for entry in reversed(read(LANE).get("jobs", [])):
        if entry.get("experiment_id") == "NCM-322":
            return int(entry["job_id"])
    return None


def main() -> None:
    registration = read(REGISTRATION)
    expected_capacity_job = int(registration["capacity"]["job_id"])
    supplied_capacity_job = int(os.environ.get("WATCH_CAP_JOB", expected_capacity_job))
    if supplied_capacity_job != expected_capacity_job:
        raise ValueError("Capacity job identity drift")

    stage, experiment_id, job_id = "capacity32", "NCM-321", supplied_capacity_job
    last_signature = None
    while True:
        snapshot = artifact_snapshot(experiment_id, job_id)
        payload = {
            "status": "MONITORING",
            "at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "stage": stage,
            "snapshot": snapshot,
            "confirmation_opened": False,
            "final_test_opened": False,
        }
        signature = (experiment_id, snapshot["complete_epochs"], snapshot["job_state"])
        if signature != last_signature:
            with (OUT / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(payload, sort_keys=True) + "\n")
            last_signature = signature
        save(OUT / "status.json", payload)

        state = snapshot["job_state"]
        terminal = state in {
            "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL",
            "PREEMPTED", "BOOT_FAIL", "OUT_OF_MEMORY", "REVOKED",
        }
        if stage == "capacity32" and terminal:
            result_path = ROOT / "artifacts/NCM-321/result.json"
            passed = result_path.exists() and read(result_path).get("status") == "PASSED"
            if not passed:
                payload["status"] = "CAPACITY_DID_NOT_PASS"
                save(OUT / "status.json", payload)
                raise SystemExit(2)
            candidate = full_job()
            if candidate is not None:
                stage, experiment_id, job_id = "full", "NCM-322", candidate
                last_signature = None
        elif stage == "full" and snapshot["complete_epochs"] >= int(
            registration["full"]["review_after_complete_epochs"]
        ):
            payload["status"] = "INITIAL_FULL_LOSS_HEALTH_REVIEWED"
            save(OUT / "status.json", payload)
            print(json.dumps(payload, indent=2, sort_keys=True))
            return
        elif stage == "full" and terminal:
            payload["status"] = "FULL_TERMINATED_BEFORE_REVIEW_POINT"
            save(OUT / "status.json", payload)
            raise SystemExit(3)

        time.sleep(int(registration["monitor_policy"]["poll_seconds"]))


if __name__ == "__main__":
    main()
