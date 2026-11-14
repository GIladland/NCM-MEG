#!/usr/bin/env python3
"""Register NCM-257 before extending ordered3072 beyond its fixed60k endpoint."""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/data/engs-pnpl/glandau/BrainNCM"
OUT = ROOT / "campaign-status/ordered3072_extension92_20261109"


def sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path: Path, value: object) -> None:
    if path.exists():
        raise FileExistsError("immutable registration exists: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    target = ROOT / "experiment-manifests/NCM-257.json"
    contract_path = ROOT / "experiment-manifests/ordered3072_extension92_v1.contract.json"
    if target.exists() or contract_path.exists():
        raise FileExistsError("NCM-257 already registered")
    parent_path = ROOT / "experiment-manifests/NCM-241.json"
    parent = json.loads(parent_path.read_text())
    if parent["wandb"]["run_name"] != "Sherlock | hybrid ordered3072 | clean released XSum | seed82":
        raise ValueError("wrong ordered3072 parent")
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    authorization = (
        "2026-11-09: user says the ordered3072 run definitely needs 50 more epochs to be evaluated properly and requests continue."
    )
    contract = {
        "schema": "ordered3072_extension92_v1",
        "registered_at_utc": now,
        "authorization": authorization,
        "experiment": "NCM-257",
        "parent": "NCM-241 fixed60000",
        "parent_complete_epochs": 42,
        "additional_complete_epochs": 50,
        "completed_epoch_target": 92,
        "updates_per_complete_epoch": 1415,
        "absolute_endpoint": 130180,
        "additional_updates": 70180,
        "learning_rate_policy": "Preserve original60000 cosine trajectory; hold minimum ratio0.1 after60000; no restart or retrospective stretching.",
        "selection": "No early stopping or favorable checkpoint selection; preserve every complete epoch and fixed92-epoch endpoint.",
        "reporting": "At each complete historical400 epoch lead with matched/shuffled strict-content and all-word F1/uplift, raw and normalized repeated-sentence concentration, top1/top5/top10, shared rows, uniques/modes, repetition, recovered vocabulary and hit rows/tokens/types; compare fixed varsity points separately.",
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "final_test_opened": False,
    }
    save(contract_path, contract)
    sources = copy.deepcopy(parent["sources"])
    additions = [
        "scripts/ordered3072_extension_support.py", "scripts/run_ordered3072_extension.py",
        "scripts/register_ordered3072_extension.py", "scripts/submit_ordered3072_extension.py",
        "submit-jobs/ordered3072_extension.sbatch", "tests/test_ordered3072_extension.py",
        "scripts/run_ordered_prefix.py", "scripts/validate_ordered_prefix.py",
        "scripts/submit_prefix2s_best.py", "experiment-manifests/ordered3072_extension92_v1.contract.json",
        "experiment-manifests/NCM-241.json",
    ]
    for relative in additions:
        sources[relative] = sha(ROOT / relative)
    manifest = copy.deepcopy(parent)
    manifest.update({
        "experiment_id": "NCM-257", "campaign": "ordered3072_extension92_v1",
        "status": "REGISTERED", "registration_date": now,
        "user_authorization": authorization,
        "stage": "3-ordered3072-extension92epochs",
        "principal_change": "Continue the exact NCM-241 update60000 state through 50 additional complete epochs, ending at epoch92/update130180; no other recipe change.",
        "baseline": "Preserved NCM-241 fixed60000 endpoint; NCM-241 remains immutable.",
        "sources": sources,
        "initialization": {
            "kind": "exact_full_state_continuation",
            "parent": "NCM-241 completed60000-update state",
            "ancestral_initialization": parent["initialization"],
            "foreign_fitted_ancestors_allowed": False,
        },
        "lineage_parent": {
            "experiment_id": "NCM-241", "manifest": REMOTE + "/experiment-manifests/NCM-241.json",
            "manifest_sha256": sha(parent_path), "resume": REMOTE + "/artifacts/NCM-241/resume.pt",
            "result": REMOTE + "/artifacts/NCM-241/result.json",
        },
        "runtime_prerequisite": {
            "experiment_id": "NCM-241", "marker": REMOTE + "/artifacts/NCM-241/result.json",
            "allowed_status": ["COMPLETED_HISTORICAL_DIAGNOSTIC"], "required_update": 60000,
        },
        "completion_gate": {"optimizer_updates": 130180, "early_stopping": False, "evaluation_updates": []},
        "scheduler_segments": {"segment_end_updates": [*range(65000, 130001, 5000), 130180],
                               "qos": "standard", "max_campaign_gpus": 4},
        "extension": {
            "original_cosine_horizon_updates": 60000,
            "parent_endpoint_updates": 60000,
            "parent_complete_epochs": 42,
            "additional_complete_epochs": 50,
            "completed_epoch_target": 92,
            "updates_per_complete_epoch": 1415,
            "additional_updates": 70180,
            "absolute_endpoint": 130180,
            "post60000_lr_policy": "Hold original minimum ratio0.1; never restart or stretch original cosine schedule.",
            "checkpoint_fingerprint_policy": "Seal exact NCM-241 parent bytes before the first continuation update; preserve parent with hardlink and atomic child writes.",
            "original60000_endpoint_preserved": True,
            "independent_replication": False,
            "same_wandb_arm_continuation": True,
            "beyond92_epochs_authorized": False,
        },
        "artifact_root": REMOTE + "/artifacts/NCM-257",
    })
    save(target, manifest)
    source_sha = {relative: sha(ROOT / relative) for relative in additions[:-2]}
    receipt = {
        "status": "REGISTERED_BEFORE_CONTINUATION_SUBMISSION",
        "registered_at_utc": now,
        "authorization": authorization,
        "experiment_id": "NCM-257",
        "manifest_sha256": sha(target),
        "parent_manifest_sha256": sha(parent_path),
        "contract_sha256": sha(contract_path),
        "source_sha256": source_sha,
        "parent_endpoint": 60000,
        "parent_complete_epochs": 42,
        "target_complete_epochs": 92,
        "target_update": 130180,
        "additional_complete_epochs": 50,
        "additional_updates": 70180,
        "scientific_updates_before_registration": 0,
        "final_test_opened": False,
    }
    save(OUT / "registration.json", receipt)
    print(json.dumps({"status": "REGISTERED", "experiment": "NCM-257",
                      "target_complete_epochs": 92, "target_update": 130180,
                      "manifest_sha256": receipt["manifest_sha256"]}))


if __name__ == "__main__":
    main()
