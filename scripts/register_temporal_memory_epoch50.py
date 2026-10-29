#!/usr/bin/env python3
"""Register the exact NCM-064 temporal continuation through epoch 50."""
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


def source_parent(relative: str) -> dict:
    local = ROOT / relative
    return {"path": str(REMOTE / relative), "sha256": sha256(local), "required_now": True}


def main() -> None:
    destination = ROOT / "experiment-manifests" / "NCM-075.json"
    if destination.exists():
        raise FileExistsError(destination)
    parent_manifest_path = ROOT / "experiment-manifests" / "NCM-064.json"
    parent = json.loads(parent_manifest_path.read_text())
    parents = dict(parent["parents"])
    parents.update({
        "ncm064_manifest": {
            "path": str(REMOTE / "experiment-manifests/NCM-064.json"),
            "sha256": sha256(parent_manifest_path), "required_now": True,
        },
        "ncm064_resume": {
            "path": str(REMOTE / "artifacts/NCM-064/resume.pt"),
            "sha256": "a45469e0e79674f6ad2e75cdc4b3b31c5e2f24fa021905c6026d6386c9771048",
            "required_now": True,
        },
        "ncm064_result": {
            "path": str(REMOTE / "artifacts/NCM-064/result.json"),
            "sha256": "e19b7650f70a2cfa3b16863b7929dfcb2227170c52c54de7e65f29eeadae55a2",
            "required_now": True,
        },
        "continuation_registration": source_parent("scripts/register_temporal_memory_epoch50.py"),
        "continuation_trainer": source_parent("scripts/train_temporal_memory_epoch50.py"),
        "continuation_launcher": source_parent("submit-jobs/temporal_memory_epoch50.sbatch"),
    })
    manifest = {
        "schema": "brainncm_experiment_v1",
        "experiment_id": "NCM-075",
        "registration_date": "2026-10-29",
        "status": "REGISTERED",
        "stage": "3-temporal-continuation",
        "campaign": "temporal_meg_memory_epoch50_v1",
        "question": "How does the registered temporal-MEG cross-attention trajectory behave through the fixed epoch-50 endpoint?",
        "baseline": "NCM-064 temporal epoch-2/update-2830 full-state endpoint",
        "principal_change": "Duration only: exact full-state continuation from 2 to 50 complete epochs; architecture, data, optimizer, schedule, controls and seeds are unchanged.",
        "evidence_label": "HISTORICALLY_EXPOSED_TEMPORAL_EPOCH50_CONTINUATION",
        "representation_source": parent["representation_source"],
        "no_exact_generation": True,
        "text_exposure_policy": parent["text_exposure_policy"],
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "parents": parents,
        "prerequisites": {
            "ncm064_result": str(REMOTE / "artifacts/NCM-064/result.json"),
            "required_status": "COMPLETED_EXPLORATORY",
            "required_epoch": 2,
            "required_update": 2830,
            "capacity_lineage": "NCM-062 and NCM-063 passed fitted gates before NCM-064; no capacity-fitted weights were promoted.",
        },
        "warm_start": parent["warm_start"],
        "architecture": parent["architecture"],
        "data": {
            **parent["data"],
            "train_rows": 11315,
            "validation_rows": 400,
            "validation_use": "Observation-only historically exposed trajectory at every completed epoch 3-50; no early stopping or recipe change.",
            "final_test": "closed and unavailable",
        },
        "controls": parent["controls"],
        "primary_metric": {
            "name": "core_lexical_v1 row-macro strict content-word F1",
            "margin": "matched minus maximum of all five registered controls",
            "reporting": "all conditions, exact nonzero-hit count/rate, per-recording operands, word metrics, collapse metrics and fixed good/median/bad examples",
        },
        "completion_gate": {
            "start_complete_epoch": 2,
            "start_update": 2830,
            "target_complete_epoch": 50,
            "target_update": 70750,
            "evaluation_epochs": list(range(3, 51)),
            "early_stopping": False,
        },
        "selection_rule": "No outcome-dependent selection or stopping. Preserve every epoch and report the fixed epoch-50 endpoint plus the complete trajectory; descriptive best epochs do not become formal selections.",
        "scheduler_segments": [7, 12, 17, 22, 27, 32, 37, 42, 47, 50],
        "scheduler_policy": {
            "qos": "standard",
            "partition": "interactive",
            "time_per_segment": "04:00:00",
            "host_memory_gb": 24,
            "dependency": "afterok chain",
            "failure_policy": "stop chain and resume exact saved state; never warm-start or skip an epoch",
        },
        "optimizer": parent["optimizer"],
        "seeds": parent["seeds"],
        "trainable_parameters": parent["trainable_parameters"],
        "frozen_parameters": parent["frozen_parameters"],
        "checkpoint_policy": "Atomic full model/optimizer/scheduler/Python/NumPy/CPU-CUDA RNG/order/cursor state every 250 updates and each epoch; exact epoch-boundary scheduler segments.",
        "artifact_root": str(REMOTE / "artifacts/NCM-075"),
        "environment": parent["environment"],
        "wandb": {
            "project": "Principled_BrainNCM",
            "group": "temporal_meg_memory_epoch50_v1",
            "run_id": "ncm075-temporal-epoch50-s82",
            "run_name": "NCM-075 temporal MEG memory exact continuation to epoch50",
            "resume": "allow across exact scheduler segments",
        },
        "success_gate": {
            "diagnostic_only": True,
            "formal_stage3_pass": False,
            "reason": "Warm-start architecture pilot uses in-sample predicted training conditions and an exposed validation panel; duration does not repair that evidence boundary.",
        },
        "user_authorization": {
            "request": "continue the temporal run to epoch 50, using stages if compute-bound",
            "scope": "NCM-064 temporal arm only; no pooled-arm continuation and therefore no new clean paired temporal-versus-pooled claim",
        },
    }
    destination.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(destination)
    print(sha256(destination))


if __name__ == "__main__":
    main()
