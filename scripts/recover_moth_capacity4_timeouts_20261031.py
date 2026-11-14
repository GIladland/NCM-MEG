#!/usr/bin/env python3
"""Register and release exact continuations of the two timed-out MOTH gates."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from validate_dataset_indicator import sha256, validate


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = (
    ROOT
    / "campaign-status/sherlock_moth_indicator_v1"
    / "capacity4_timeout_recovery_20261031.json"
)

ARMS = {
    "plain": {
        "experiment_id": "NCM-114",
        "failed_job": 9211641,
        "lane_job": 9209417,
        "next_job": 9211642,
        "checkpoint_sha256": "9e16c6fb24377a476f5eab4a3daf9b077a6d3ec5a1f308bba82bb1542df9659c",
        "scalar_state": {"update": 1936, "epoch": 1936, "cursor": 0},
        "job_name": "NCM114_interleaved_capacity4_resume",
    },
    "indicator": {
        "experiment_id": "NCM-118",
        "failed_job": 9211656,
        "lane_job": 9209410,
        "next_job": 9211657,
        "checkpoint_sha256": "11c80db10104ed86bc2d22d67c32e81bf5258f850bfedafcc9527d7c30d90052",
        "scalar_state": {"update": 1948, "epoch": 1948, "cursor": 0},
        "job_name": "NCM118_indicator_capacity4_resume",
    },
}


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def job_state(job_id: int) -> str:
    return run(
        [
            "sacct",
            "--clusters=htc",
            "-X",
            "-j",
            str(job_id),
            "--format=State",
            "-n",
            "-P",
        ]
    ).splitlines()[0].strip()


def show_job(job_id: int) -> str:
    return run(["scontrol", "--clusters=htc", "show", "job", str(job_id), "-o"])


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(f"recovery already registered: {RECEIPT}")

    prepared: dict[str, dict] = {}
    for arm, record in ARMS.items():
        if job_state(record["failed_job"]) != "TIMEOUT":
            raise ValueError(f"{arm} predecessor is not a verified TIMEOUT")
        manifest_path = ROOT / "experiment-manifests" / f"{record['experiment_id']}.json"
        manifest = validate(manifest_path)
        if (
            manifest["stage"] != "2a-mixed-training-capacity4"
            or manifest["completion_gate"]["optimizer_updates"] != 5000
        ):
            raise ValueError(f"{arm} capacity gate changed")
        resume_path = ROOT / "artifacts" / record["experiment_id"] / "resume.pt"
        if sha256(resume_path) != record["checkpoint_sha256"]:
            raise ValueError(f"{arm} exact checkpoint changed")
        if (resume_path.parent / "PASSED_FITTED.json").exists():
            raise ValueError(f"{arm} gate already completed")
        lane = show_job(record["lane_job"])
        if "JobState=RUNNING" not in lane:
            raise ValueError(f"{arm} lane endpoint is no longer running")
        downstream = show_job(record["next_job"])
        if "JobState=PENDING" not in downstream:
            raise ValueError(f"{arm} downstream job is not pending")
        prepared[arm] = {
            **record,
            "manifest_sha256": sha256(manifest_path),
            "resume_path": str(resume_path),
            "predecessor_state": "TIMEOUT",
            "lane_state_before": lane,
            "downstream_state_before": downstream,
        }

    submitted: list[int] = []
    try:
        for arm, record in prepared.items():
            dependency = f"afterany:{record['lane_job']}"
            job_id = int(
                run(
                    [
                        "sbatch",
                        "--clusters=htc",
                        "--hold",
                        "--parsable",
                        "--time=06:00:00",
                        f"--dependency={dependency}",
                        f"--job-name={record['job_name']}",
                        f"--export=ALL,NCM_DATASET_ID={record['experiment_id']},NCM_DATASET_END_UPDATE=",
                        "submit-jobs/dataset_indicator.sbatch",
                    ]
                ).split(";", 1)[0]
            )
            submitted.append(job_id)
            record["recovery_job"] = job_id
            record["recovery_dependency"] = dependency

        receipt = {
            "registered_utc": datetime.now(timezone.utc).isoformat(),
            "authorization": "User requested that both MOTH arms start now.",
            "classification": "infrastructure exact-resume recovery",
            "scientific_change": False,
            "scientific_budget_extension": False,
            "completion_budget": 5000,
            "qos": "standard",
            "time_limit": "06:00:00",
            "same_wandb_identity": True,
            "protected_panels_opened": False,
            "lane_policy": "Each recovery waits for its currently running lane job; no third campaign GPU lane is created.",
            "released": False,
            "arms": prepared,
        }
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")

        for record in prepared.values():
            run(
                [
                    "scontrol",
                    "--clusters=htc",
                    "update",
                    f"JobId={record['next_job']}",
                    f"Dependency=afterok:{record['recovery_job']}",
                ]
            )
        run(
            [
                "scontrol",
                "--clusters=htc",
                "release",
                ",".join(str(job_id) for job_id in submitted),
            ]
        )

        for record in prepared.values():
            record["recovery_state_after"] = show_job(record["recovery_job"])
            record["downstream_state_after"] = show_job(record["next_job"])
        receipt["released"] = True
        receipt["released_utc"] = datetime.now(timezone.utc).isoformat()
        RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        print(json.dumps(receipt, indent=2, sort_keys=True))
    except Exception:
        if submitted:
            print("Submitted recovery jobs remain held: " + ",".join(map(str, submitted)))
        raise


if __name__ == "__main__":
    main()
