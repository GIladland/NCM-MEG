#!/usr/bin/env python3
"""Create the immutable manifests for the Sherlock + clean MOTH NCM arm."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/data/engs-pnpl/glandau/BrainNCM")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parent(local: Path, remote: Path | None = None):
    return {"path": str(remote or local), "sha256": sha256(local), "required_now": True}


def main():
    paths = [ROOT / f"experiment-manifests/NCM-{number:03d}.json" for number in range(108, 113)]
    if any(path.exists() for path in paths):
        raise FileExistsError("refusing to overwrite a registered MOTH manifest")
    # This small upstream receipt is read from the shared ARC path and its known
    # hash is supplied through the checked-in registration input below.
    moth_audit_remote = Path("/data/engs-pnpl/glandau/elf-cache/clean_sherlock_moth_meg2sem_20261007/audit.json")
    moth_audit_sha = "b7a0d7195bc80d1044499f2e52b6b71415f538e48a5a3a71e46b5e892886b122"
    moth_source_sha = "dea3c22031aea7a0e7c10dfbf2216b362f5c56b87e4657a8ef51a0db2d9f0b39"

    source_parents = {
        "trainer": parent(ROOT / "scripts/train_sherlock_moth_ncm_60k.py", REMOTE / "scripts/train_sherlock_moth_ncm_60k.py"),
        "validator": parent(ROOT / "scripts/validate_sherlock_moth_ncm.py", REMOTE / "scripts/validate_sherlock_moth_ncm.py"),
        "registration": parent(ROOT / "scripts/register_sherlock_moth_ncm.py", REMOTE / "scripts/register_sherlock_moth_ncm.py"),
        "dataset_adapter": parent(ROOT / "brainncm/mixed_moth_dataset.py", REMOTE / "brainncm/mixed_moth_dataset.py"),
        "launcher": parent(ROOT / "submit-jobs/sherlock_moth_ncm.sbatch", REMOTE / "submit-jobs/sherlock_moth_ncm.sbatch"),
        "strict_metric": parent(ROOT / "brainncm/strict_content_words.py", REMOTE / "brainncm/strict_content_words.py"),
        "soft_prefix": parent(ROOT / "brainncm/soft_prefix.py", REMOTE / "brainncm/soft_prefix.py"),
        "generation_diagnostics": parent(ROOT / "brainncm/generation_diagnostics.py", REMOTE / "brainncm/generation_diagnostics.py"),
        "collapse_diagnostics": parent(ROOT / "brainncm/collapse_diagnostics.py", REMOTE / "brainncm/collapse_diagnostics.py"),
        "capacity_helpers": parent(ROOT / "scripts/train_capacity.py", REMOTE / "scripts/train_capacity.py"),
        "evaluation_helpers": parent(ROOT / "scripts/train_validation_pilot.py", REMOTE / "scripts/train_validation_pilot.py"),
        "unified_metric_schema": parent(ROOT / "scripts/sync_ncm_unified_validation_wandb.py", REMOTE / "scripts/sync_ncm_unified_validation_wandb.py"),
        "baseline_manifest": parent(ROOT / "experiment-manifests/NCM-055.json", REMOTE / "experiment-manifests/NCM-055.json"),
        "conformer_source": {
            "path": "/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM/brainmagick/brain_model.py",
            "sha256": "130b5ff689fb0e567eb44ea6b7f68f21c276a2ac27c4e6469e3c49b295baba4d",
            "required_now": True,
        },
        "ncm034_epoch20": {
            "path": "/data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-034/epoch_020.pt",
            "sha256": "909f2301b4b93c68fa0126fda3af6f1d3648a9a90ba71bed9e4ea58e26abd820",
            "required_now": True,
        },
        "moth_clean_audit": {"path": str(moth_audit_remote), "sha256": moth_audit_sha, "required_now": True},
        "sherlock_source_audit": {
            "path": "/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018/audit.json",
            "sha256": "44004812655eace435660a9c5740c71a60dd1e75ebc6adfe77483b149196ddcf",
            "required_now": True,
        },
        "sherlock_selection_ready": {
            "path": "/data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-046/READY.json",
            "sha256": "99a6ebf5f3bd0d22e5d0fe73db4dfb98f02addc79fc7d1fa99f747a9876bd504",
            "required_now": True,
        },
        "xsum_manifest": {
            "path": "/data/engs-pnpl/glandau/BrainNCM/artifacts/xsum/manifest.json",
            "sha256": "3289533d75e6422343ac03b0ca5222e00194e2371f62b49d8b3248029d47717a",
            "required_now": True,
        },
    }
    base = {
        "campaign": "raw_meg_sherlock_moth_60k_v1",
        "registration_date": "2026-10-30",
        "question": "Does adding clean MOTH training-only raw MEG improve Sherlock400 literal content and diversity over the direct 60k baseline?",
        "baseline": "NCM-069 corrected deterministic direct60k trajectory, user-designated epoch44 development baseline.",
        "principal_change": "Add all 2,652 leakage-audited clean MOTH training rows to the 11,315 Sherlock training rows as a natural union.",
        "no_exact_generation": True,
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "text_exposure_policy": "MOTH train and Sherlock train text supply teacher-forced labels only; MOTH val110 and test26 are excluded; Sherlock400 text is scorer-only.",
        "data": {
            "sherlock_assets": "/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018",
            "moth_assets": "/data/engs-pnpl/glandau/elf-cache/clean_sherlock_moth_meg2sem_20261007",
            "selection_root": "/data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-108",
            "sherlock_train_rows": 11315,
            "moth_train_rows": 2652,
            "combined_train_rows": 13967,
            "validation_rows": 400,
            "moth_validation_rows_used": 0,
            "moth_test26_opened": False,
            "moth_source_npz_sha256": moth_source_sha,
            "normalization": "Domain-specific existing training-only normalization; held rows excluded.",
            "token_rule": "GPT-2 tokens including EOS <=48",
        },
        "controls": ["matched", "within_recording_circular", "within_recording_shuffled",
                     "absent", "train_prediction_mean", "frequency_prior"],
        "primary_metric": {"name": "core_lexical_v1 row-macro strict content-word F1",
                           "margin": "matched minus strongest registered control"},
        "initialization": "Fresh seed82 PBD-038 conformer architecture plus fixed NCM-034 epoch20 bridge/NCM state; no fitted-gate weights promoted.",
        "optimizer": {"name": "AdamW", "batch_size": 8, "eval_batch_size": 16, "num_workers": 4,
                      "conformer_learning_rate": 1e-4, "bridge_learning_rate": 3e-5,
                      "ncm_learning_rate": 1e-6, "weight_decay": .01, "gradient_clip_norm": 1.0,
                      "minimum_lr_ratio": .1, "condition_dropout": .1,
                      "semantic_cosine_weight": 3.0, "semantic_contrastive_weight": 2.0,
                      "contrastive_temperature": .07, "schedule": "cosine over 60000 updates"},
        "seeds": {"parameter_seed": 82, "permutation_seed": 82, "bootstrap_seed": 82},
        "trainable_parameters": ["fresh conformer", "NCM-034 bridge", "complete NCM transformer"],
        "frozen_parameters": ["VQ text autoencoder", "VQ codebooks", "GPT-2 tokenizer"],
        "checkpoint_interval_updates": 250,
        "parents": source_parents,
        "wandb": {"project": "Principled_BrainNCM", "group": "ncm095-unified-validation-trajectories"},
        "artifact_root": "",
    }
    stage_specs = {
        108: ("0-mixed-training-audit", 0, []),
        109: ("1-mixed-training-smoke", 2, [2]),
        110: ("2a-mixed-training-capacity4", 5000, list(range(500, 5001, 500))),
        111: ("2b-mixed-training-capacity32", 10000, list(range(1000, 10001, 1000))),
        112: ("3-mixed-training-fixed60k", 60000, []),
    }
    prerequisite = {
        109: ("NCM-108", "READY.json", ["PASSED"]),
        110: ("NCM-109", "SMOKE_PASSED.json", ["SMOKE_PASSED"]),
        111: ("NCM-110", "PASSED.json", ["PASSED_FITTED"]),
        112: ("NCM-111", "PASSED.json", ["PASSED_FITTED"]),
    }
    for number, (stage, updates, evaluations) in stage_specs.items():
        manifest = copy.deepcopy(base)
        manifest["experiment_id"] = f"NCM-{number:03d}"
        manifest["stage"] = stage
        manifest["artifact_root"] = f"/data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-{number:03d}"
        manifest["completion_gate"] = {"optimizer_updates": updates, "evaluation_updates": evaluations,
                                        "early_stopping": False}
        manifest["wandb"].update({"run_id": f"ncm{number:03d}-sherlock-moth-s82",
                                  "run_name": f"NCM-{number:03d} Sherlock+MOTH {stage}"})
        if number == 108:
            manifest["parents"] = copy.deepcopy(source_parents)
            manifest["parents"]["stage0_preparer"] = parent(
                ROOT / "scripts/prepare_sherlock_moth_ncm.py", REMOTE / "scripts/prepare_sherlock_moth_ncm.py")
            manifest["parents"]["stage0_launcher"] = parent(
                ROOT / "submit-jobs/sherlock_moth_stage0.sbatch", REMOTE / "submit-jobs/sherlock_moth_stage0.sbatch")
            manifest["wandb"].update({"run_id": "none-stage0-audit", "run_name": "NCM-108 asset audit"})
        else:
            pred_id, marker, statuses = prerequisite[number]
            manifest["runtime_prerequisite"] = {
                "experiment_id": pred_id,
                "marker": f"/data/engs-pnpl/glandau/BrainNCM/artifacts/{pred_id}/{marker}",
                "allowed_status": statuses,
            }
        if number == 110:
            manifest["success_gate"] = {"matched_strict_f1_min": .8, "worst_control_margin_min": .5}
        if number == 111:
            manifest["success_gate"] = {"matched_strict_f1_min": .5, "worst_control_margin_min": .25}
        if number == 112:
            manifest["scheduler_segments"] = {"segment_end_updates": list(range(5000, 60001, 5000))}
            manifest["selection_rule"] = "Fixed update-60000 endpoint; per-epoch Sherlock400/94 diagnostics never select, stop, or alter training."
            manifest["held_diagnostic"] = {"full_rows": 400, "subset_rows": 94,
                "schedule": "after every complete epoch and update60000",
                "selection_role": "diagnostic_only_never_selects_or_stops"}
        paths[number - 108].write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({path.stem: sha256(path) for path in paths}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
