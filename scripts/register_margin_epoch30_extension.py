#!/usr/bin/env python3
"""Finalize NCM-126 from epoch 20, then submit through epoch 50."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from margin_epoch30_extension_support import BASE_MANIFEST_SHA256, sha256, validate


ROOT = Path(__file__).resolve().parents[1]
BASE_MANIFEST = ROOT / "experiment-manifests/NCM-099.json"
MANIFEST = ROOT / "experiment-manifests/NCM-126.json"
ARTIFACT = ROOT / "artifacts/NCM-126"
RECEIPT = ROOT / "campaign-status/margin_epoch50_extension_v3/extension_jobs.json"


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def source_record(relative: str) -> dict[str, str]:
    path = ROOT / relative
    return {"path": str(path), "sha256": sha256(path)}


def main() -> None:
    if MANIFEST.exists() or ARTIFACT.exists() or RECEIPT.exists():
        raise FileExistsError("NCM-126 extension already finalized")
    if sha256(BASE_MANIFEST) != BASE_MANIFEST_SHA256:
        raise ValueError("NCM-099 manifest changed")
    parent_root = ROOT / "artifacts/NCM-099"
    parent_resume = parent_root / "resume.pt"
    parent_result = parent_root / "result.json"
    if not parent_resume.is_file() or not parent_result.is_file():
        raise FileNotFoundError("epoch-20 parent is incomplete")
    result = json.loads(parent_result.read_text())
    if result.get("status") != "COMPLETED_EXPLORATORY":
        raise ValueError("NCM-099 epoch 20 did not complete")
    if (result.get("epoch_cursor"), result.get("update")) != (20, 28300):
        raise ValueError("wrong NCM-099 endpoint")

    parent_checkpoint_sha = sha256(parent_resume)
    parent_result_sha = sha256(parent_result)
    base = json.loads(BASE_MANIFEST.read_text())
    manifest = dict(base)
    manifest.update({
        "experiment_id": "NCM-126",
        "stage": "full50_extension",
        "status": "REGISTERED",
        "campaign": "margin_epoch50_extension_v3",
        "registration_date": datetime.now(timezone.utc).date().isoformat(),
        "question": "Does the registered MEG likelihood-margin arm recover or improve by a fixed epoch-50 endpoint?",
        "baseline": "Exact NCM-099 epoch-20 full-state endpoint; same arm and W&B trajectory.",
        "principal_change": "Extend the fixed total training budget from 20 to 50 epochs.",
        "artifact_root": "/data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-126",
        "completion_gate": {
            "updates": 70750,
            "early_stopping": False,
            "complete_epochs": 50,
            "evaluation_epochs": list(range(21, 51)),
        },
        "selection_rule": "Across completed epochs1-50, greatest strongest-control margin, then matched strict F1, then earliest epoch; also report fixed epoch50. WER remains secondary.",
        "user_override": {
            "request": "continue the margin run through epoch 50",
            "interpretation": "fixed exact-state diagnostic extension to epoch50; no recipe, control, panel or selection change",
        },
        "extension": {
            "parent_experiment_id": "NCM-099",
            "parent_manifest_sha256": BASE_MANIFEST_SHA256,
            "parent_checkpoint_path": str(parent_resume),
            "parent_checkpoint_sha256": parent_checkpoint_sha,
            "parent_result_path": str(parent_result),
            "parent_result_sha256": parent_result_sha,
            "parent_epoch": 20,
            "parent_update": 28300,
            "additional_updates": 42450,
            "resume_state": ["models", "optimizer", "scheduler", "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "sampler_order", "cursor"],
        },
        "extension_sources": {
            name: source_record(path) for name, path in {
                "contract": "experiment-manifests/margin_epoch50_extension_v3.contract.md",
                "support": "scripts/margin_epoch30_extension_support.py",
                "trainer": "scripts/train_margin_epoch30_extension.py",
                "launcher": "submit-jobs/margin_epoch30_extension.sbatch",
            }.items()
        },
    })
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    manifest_hash = sha256(MANIFEST)
    ARTIFACT.mkdir(parents=True)
    os.link(parent_resume, ARTIFACT / "resume.pt")
    (ARTIFACT / "SEGMENT_EPOCH_020.json").write_text(json.dumps({
        "status": "EXACT_EXTENSION_HANDOFF",
        "epoch": 20,
        "update": 28300,
        "manifest_sha256": manifest_hash,
        "parent_manifest_sha256": BASE_MANIFEST_SHA256,
        "parent_checkpoint_sha256": parent_checkpoint_sha,
    }, indent=2, sort_keys=True) + "\n")
    validate(MANIFEST)

    jobs = []
    try:
        dependency = None
        for epoch in (25, 30, 35, 40, 45, 50):
            command = ["sbatch", "--clusters=htc", "--hold", "--parsable",
                       "--time=06:00:00"]
            if dependency is not None:
                command.append(f"--dependency=afterok:{dependency}")
            command.extend([
                f"--job-name=NCM126_margin_e{epoch}",
                f"--export=ALL,NCM_MARGIN_END_EPOCH={epoch}",
                "submit-jobs/margin_epoch30_extension.sbatch",
            ])
            job_id = int(run(command).split(";", 1)[0])
            jobs.append({"job_id": job_id, "target_epoch": epoch,
                         "dependency": None if dependency is None else f"afterok:{dependency}"})
            dependency = job_id
        receipt = {
            "registered_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_id": "NCM-126",
            "manifest_sha256": manifest_hash,
            "parent_checkpoint_sha256": parent_checkpoint_sha,
            "same_wandb_identity": True,
            "scientific_change": "fixed total budget 20 -> 50 epochs only",
            "protected_panels_opened": False,
            "jobs": jobs,
            "released": False,
        }
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        run(["scontrol", "--clusters=htc", "release",
             ",".join(str(job["job_id"]) for job in jobs)])
        receipt["released"] = True
        receipt["released_utc"] = datetime.now(timezone.utc).isoformat()
        RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        print(RECEIPT.read_text())
    except Exception:
        if jobs:
            print("Extension jobs remain held: " + ",".join(str(x["job_id"]) for x in jobs))
        raise


if __name__ == "__main__":
    main()

