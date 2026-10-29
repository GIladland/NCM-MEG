#!/usr/bin/env python3
"""Freeze NCM-034 as a full-state continuation of the completed NCM-033."""

import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_legacy56_corpus import atomic_json
from register_capacity import parent
from validate_legacy56_epoch20 import BUDGET, validate


def main():
    destination = ROOT / "experiment-manifests/NCM-034.json"
    if destination.exists() or (ROOT / "artifacts/NCM-034").exists():
        raise FileExistsError("NCM-034 lineage already exists")
    origin = ROOT / "experiment-manifests/NCM-033.json"
    m = copy.deepcopy(json.loads(origin.read_text()))
    for key, path in {
        "parent_manifest": origin,
        "parent_resume": ROOT / "artifacts/NCM-033/resume.pt",
        "parent_result": ROOT / "artifacts/NCM-033/result.json",
        "parent_artifact_index": ROOT / "artifacts/NCM-033/artifact_hashes.json",
        "epoch20_contract": ROOT / "experiment-manifests/legacy56_epoch20_v1.contract.md",
        "epoch20_trainer": ROOT / "scripts/train_legacy56_epoch20.py",
        "epoch20_validator": ROOT / "scripts/validate_legacy56_epoch20.py",
        "epoch20_registration": ROOT / "scripts/register_legacy56_epoch20.py",
        "epoch20_scheduler": ROOT / "scripts/submit_legacy56_epoch20.py",
        "epoch20_launcher": ROOT / "submit-jobs/train_ncm034_legacy56_epoch20.sbatch",
    }.items():
        m["parents"][key] = parent(path)
    m.update({
        "experiment_id": "NCM-034", "campaign": "legacy56_epoch20_v1",
        "stage": "3-pilot-legacy56-epoch20", "status": "PLANNED",
        "question": "Does full-state continuation of NCM-033 to 20 total epochs improve generated strict content F1 beyond every control on the same development recordings?",
        "baseline": "Completed NCM-033 epoch-one full-state checkpoint; its fixed negative endpoint remains preserved.",
        "principal_change": "Extend optimization from one to 20 total epochs, preserving the model, optimizer, data, and RNG lineage.",
        "completion_gate": BUDGET,
        "selection_rule": "Fixed epoch-20 endpoint; intermediate evaluations are descriptive only.",
        "checkpoint_interval_updates": 500,
        "checkpoint_policy": "Atomic full model/optimizer/RNG/order/cursor every 500 updates and completed epoch; model snapshots at scoring epochs; fixed epoch-20 best/last and full-state replay.",
        "artifact_root": str(ROOT / "artifacts/NCM-034"),
        "wandb": {"project": "Principled_BrainNCM", "group": "legacy56_epoch20_v1",
                  "run_name": "NCM-034 legacy56 predicted MEG exact continuation to epoch20",
                  "run_id": "ncm034-legacy56-epoch20-s82"},
        "continuation": {"experiment_id": "NCM-033", "start_epoch": 1,
                         "start_global_step": 4076, "mode": "full_model_optimizer_rng_sampler_cursor",
                         "checkpoint": m["parents"]["parent_resume"]["path"],
                         "manifest_sha256": m["parents"]["parent_manifest"]["sha256"]},
        "user_override": {"request": "ok, shall we see where are after 20 epochs? expedite if needed?",
                          "budget": "20 total epochs",
                          "pending_32_row_gate": "explicit exploratory extension of NCM-033 only",
                          "scope": "NCM-034 only; no final-test access or formal gate promotion."},
        "scheduler_budget": {"maximum_segments": 4, "hours_per_segment": 12,
                             "retry_states": ["TIMEOUT", "NODE_FAIL", "PREEMPTED"]},
    })
    m["prerequisites"]["parent_completed"] = {"required": True,
        "marker": str(ROOT / "artifacts/NCM-033/COMPLETED.json"), "allowed_status": ["INCOMPLETE"]}
    atomic_json(destination, m)
    print(json.dumps(validate(destination, ROOT / "submit-jobs/train_ncm034_legacy56_epoch20.sbatch"), indent=2), flush=True)


if __name__ == "__main__":
    main()
