#!/usr/bin/env python3
"""Register exact NCM-087 recovered pooled bilateral-5s continuation through epoch 50."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/data/engs-pnpl/glandau/BrainNCM")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def local_parent(relative: str) -> dict:
    return {"path": str(REMOTE / relative), "sha256": sha256(ROOT / relative), "required_now": True}


def main() -> None:
    destination = ROOT / "experiment-manifests/NCM-088.json"
    if destination.exists():
        raise FileExistsError(destination)
    parent_manifest_path = ROOT / "experiment-manifests/NCM-087.json"
    parent = json.loads(parent_manifest_path.read_text())
    parent_result_path = ROOT / "artifacts/NCM-087/result.json"
    parent_resume_path = ROOT / "artifacts/NCM-087/resume.pt"
    if not parent_result_path.is_file() or not parent_resume_path.is_file():
        raise FileNotFoundError("NCM-087 endpoint is not complete")
    result = json.loads(parent_result_path.read_text())
    if result.get("status") != "COMPLETED_EXPLORATORY" or result.get("epoch_cursor") != 2 or result.get("update") != 2830:
        raise ValueError("NCM-087 endpoint prerequisite failed")
    parents = dict(parent["parents"])
    parents.update({
        "ncm087_manifest": {
            "path": str(REMOTE / "experiment-manifests/NCM-087.json"),
            "sha256": sha256(parent_manifest_path), "required_now": True,
        },
        "ncm087_resume": {
            "path": str(REMOTE / "artifacts/NCM-087/resume.pt"),
            "sha256": sha256(parent_resume_path), "required_now": True,
        },
        "ncm087_result": {
            "path": str(REMOTE / "artifacts/NCM-087/result.json"),
            "sha256": sha256(parent_result_path), "required_now": True,
        },
        "continuation_registration": local_parent("scripts/register_pooled_bilateral5s_recovery_epoch50.py"),
        "continuation_trainer": local_parent("scripts/train_pooled_bilateral5s_recovery_epoch50.py"),
        "continuation_submitter": local_parent("scripts/submit_pooled_bilateral5s_recovery_epoch50.py"),
        "continuation_launcher": local_parent("submit-jobs/pooled_bilateral5s_recovery_epoch50.sbatch"),
        "controller_launcher": local_parent("submit-jobs/register_submit_pooled_bilateral5s_recovery_epoch50.sbatch"),
    })
    segments = [5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47, 50]
    manifest = {
        "schema": "brainncm_experiment_v1",
        "experiment_id": "NCM-088",
        "registration_date": "2026-10-29",
        "status": "REGISTERED",
        "stage": "3-pooled-bilateral5s-continuation",
        "campaign": "pooled_bilateral5s_epoch50_recovery_v1",
        "question": "How does the pooled bilateral-5s MEG trajectory behave through the fixed epoch-50 endpoint?",
        "baseline": "NCM-087 pooled bilateral-5s epoch2/update2830 full-state endpoint",
        "principal_change": "Duration only: exact full-state continuation from 2 to 50 complete epochs; architecture, MEG crop, optimizer, schedule, controls and seeds are unchanged.",
        "evidence_label": "HISTORICALLY_EXPOSED_POOLED_BILATERAL5S_EPOCH50_CONTINUATION",
        "representation_source": parent["representation_source"],
        "no_exact_generation": True,
        "text_exposure_policy": parent["text_exposure_policy"],
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "parents": parents,
        "prerequisites": {
            "ncm087_result": str(REMOTE / "artifacts/NCM-087/result.json"),
            "required_status": "COMPLETED_EXPLORATORY",
            "required_epoch": 2,
            "required_update": 2830,
            "capacity_lineage": "NCM-085 and NCM-086 passed fixed fitted gates before NCM-087; capacity-fitted weights were not promoted.",
        },
        "warm_start": parent["warm_start"],
        "architecture": parent["architecture"],
        "data": {
            **parent["data"],
            "train_rows": 11315,
            "validation_rows": 400,
            "validation_use": "Observation-only historically exposed trajectory at every completed epoch3-50; no recipe change or test promotion.",
            "final_test": "closed and unavailable",
        },
        "controls": parent["controls"],
        "primary_metric": {
            "name": "core_lexical_v1 row-macro strict content-word F1",
            "binding_margin": "matched minus maximum of circular, shuffled, absent, mean_prediction and frequency_prior",
            "permutation_eligibility": "matched must exceed both circular and shuffled strict F1",
            "selection": "among permutation-eligible epochs, greatest binding margin; then matched F1; then earliest epoch",
            "reporting": "all controls, separate circular/shuffled uplifts, exact hit count/rate, per-recording operands, WER/all-word/collapse metrics, complete generations and fixed good/median/bad examples",
        },
        "completion_gate": {
            "start_complete_epoch": 2,
            "start_update": 2830,
            "target_complete_epoch": 50,
            "target_update": 70750,
            "evaluation_epochs": list(range(3, 51)),
            "early_stopping": False,
        },
        "selection_rule": "No outcome-dependent stopping. Preserve every epoch. Report no eligible checkpoint if no epoch beats both circular and shuffled; strongest-control margin remains the binding selector.",
        "scheduler_segments": segments,
        "scheduler_policy": {
            "qos": "standard",
            "partition": "interactive",
            "time_per_segment": "04:00:00",
            "host_memory_gb": 24,
            "dependency": "afterok chain",
            "failure_policy": "stop chain and resume exact atomic state; never warm-start or skip an epoch",
        },
        "optimizer": parent["optimizer"],
        "seeds": parent["seeds"],
        "trainable_parameters": parent["trainable_parameters"],
        "frozen_parameters": parent["frozen_parameters"],
        "checkpoint_policy": "Atomic model/optimizer/scheduler/Python/NumPy/CPU-CUDA RNG/order/cursor state every250 updates and each epoch; exact epoch-boundary scheduler segments.",
        "artifact_root": str(REMOTE / "artifacts/NCM-088"),
        "environment": parent["environment"],
        "wandb": {
            "project": "Principled_BrainNCM",
            "group": "pooled_bilateral5s_epoch50_recovery_v1",
            "run_id": "ncm088-pooled-bilateral5s-epoch50-s82",
            "run_name": "NCM-088 pooled bilateral5s exact continuation to epoch50",
            "resume": "allow across exact scheduler segments",
        },
        "success_gate": {
            "diagnostic_only": True,
            "formal_stage3_pass": False,
            "reason": "Warm-start architecture diagnostic uses in-sample predicted training conditions and an exposed validation panel.",
        },
        "user_authorization": {
            "request": "Run pooled conditioning with five extra MEG seconds on both sides, 60k schedule, only through epoch50; expedite if needed.",
            "qos": "standard only; no priority",
        },
    }
    destination.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(destination)
    print(sha256(destination))


if __name__ == "__main__":
    main()
