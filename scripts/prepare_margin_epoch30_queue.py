#!/usr/bin/env python3
"""Repair NCM-099 continuation and stage the registered epoch-30 handoff."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from margin_epoch30_extension_support import sha256


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "campaign-status/margin_epoch30_extension_v1/registration.json"


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def show(job_id: int) -> str:
    return run(["scontrol", "--clusters=htc", "show", "job", str(job_id), "-o"])


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError("margin epoch-30 queue already registered")
    marker = ROOT / "artifacts/NCM-099/SEGMENT_EPOCH_010.json"
    if not marker.is_file():
        raise FileNotFoundError("complete epoch-10 endpoint missing")
    endpoint = json.loads(marker.read_text())
    if endpoint.get("status") != "SEGMENT_COMPLETE" or endpoint.get("epoch") != 10:
        raise ValueError("invalid epoch-10 endpoint")
    before = {str(job): show(job) for job in (9209411, 9209412, 9217356, 9211657, 9211658)}
    if "JobState=PENDING" not in before["9209411"] or "JobState=PENDING" not in before["9209412"]:
        raise ValueError("existing margin continuation is not pending")

    submitted = []
    try:
        run(["scontrol", "--clusters=htc", "hold", "9209411,9209412"])
        run(["scontrol", "--clusters=htc", "update", "JobId=9209411",
             "Dependency=afterany:9211657", "TimeLimit=05:00:00"])
        run(["scontrol", "--clusters=htc", "update", "JobId=9209412",
             "Dependency=afterok:9209411,afterany:9211658", "TimeLimit=05:00:00"])

        controllers = []
        for phase, dependency in (("capacity4", 9217356), ("capacity32", 9211657)):
            job = int(run([
                "sbatch", "--clusters=htc", "--hold", "--parsable",
                f"--dependency=afterany:{dependency}",
                f"--job-name=NCM099_margin_{phase}_fallback",
                f"--export=ALL,NCM_MARGIN_CONTROLLER_PHASE={phase}",
                "submit-jobs/margin_lane_gate_controller.sbatch",
            ]).split(";", 1)[0])
            submitted.append(job)
            controllers.append({"phase": phase, "job_id": job,
                                "dependency": f"afterany:{dependency}"})
        registrar = int(run([
            "sbatch", "--clusters=htc", "--hold", "--parsable",
            "--dependency=afterany:9209412",
            "--job-name=NCM126_margin_extension_register",
            "submit-jobs/register_margin_epoch30_extension.sbatch",
        ]).split(";", 1)[0])
        submitted.append(registrar)

        receipt = {
            "registered_utc": datetime.now(timezone.utc).isoformat(),
            "authorization": "User requested continuing the margin arm through at least epoch30.",
            "epoch10_marker": endpoint,
            "epoch10_resume_sha256": sha256(ROOT / "artifacts/NCM-099/resume.pt"),
            "one_principal_change": "fixed total budget 20 -> 30 epochs",
            "same_wandb_identity": True,
            "protected_panels_opened": False,
            "existing_jobs": {"epoch15": 9209411, "epoch20": 9209412},
            "existing_job_states_before": before,
            "controllers": controllers,
            "extension_registrar": {"job_id": registrar, "dependency": "afterany:9209412"},
            "source_hashes": {
                str(path.relative_to(ROOT)): sha256(path) for path in [
                    ROOT / "experiment-manifests/margin_epoch30_extension_v1.contract.md",
                    ROOT / "scripts/margin_epoch30_extension_support.py",
                    ROOT / "scripts/train_margin_epoch30_extension.py",
                    ROOT / "scripts/margin_lane_gate_controller.py",
                    ROOT / "scripts/register_margin_epoch30_extension.py",
                    ROOT / "submit-jobs/margin_epoch30_extension.sbatch",
                    ROOT / "submit-jobs/margin_lane_gate_controller.sbatch",
                    ROOT / "submit-jobs/register_margin_epoch30_extension.sbatch",
                ]
            },
            "released": False,
        }
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        run(["scontrol", "--clusters=htc", "release", "9209411,9209412," +
             ",".join(map(str, submitted))])
        receipt["released"] = True
        receipt["released_utc"] = datetime.now(timezone.utc).isoformat()
        receipt["states_after"] = {str(job): show(job) for job in
                                   (9209411, 9209412, *submitted)}
        RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        print(RECEIPT.read_text())
    except Exception:
        if submitted:
            print("New controller/registrar jobs remain held: " + ",".join(map(str, submitted)))
        raise


if __name__ == "__main__":
    main()
