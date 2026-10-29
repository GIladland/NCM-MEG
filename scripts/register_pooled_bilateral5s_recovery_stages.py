#!/usr/bin/env python3
"""Register NCM-083--087 recovered pooled bilateral-5s stage gates."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/data/engs-pnpl/glandau/BrainNCM")
SOURCE_ASSET = Path("/data/engs-pnpl/glandau/elf-cache/pbd017_bilateral5s_meg_20261019")
BASE_ASSET = Path("/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def local_parent(relative: str) -> dict:
    return {"path": str(REMOTE / relative), "sha256": sha256(ROOT / relative), "required_now": True}


def main() -> None:
    destinations = [ROOT / "experiment-manifests" / f"NCM-{number:03d}.json" for number in range(83, 88)]
    existing = [path for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(existing)
    parent = json.loads((ROOT / "experiment-manifests/NCM-067.json").read_text())
    snapshot = json.loads((ROOT / "artifacts/temporal_xattn_parent_v1/snapshot.json").read_text())
    common_parents = copy.deepcopy(parent["parents"])
    common_parents.update({
        "pooled_baseline_manifest": local_parent("experiment-manifests/NCM-067.json"),
        "campaign_contract": local_parent("experiment-manifests/pooled_bilateral5s_recovery_v1.contract.md"),
        "registration_source": local_parent("scripts/register_pooled_bilateral5s_recovery_stages.py"),
        "asset_audit_source": local_parent("scripts/prepare_pooled_bilateral5s_recovery.py"),
        "stage_wrapper": local_parent("scripts/train_pooled_bilateral5s_recovery_stages.py"),
        "shared_stage_trainer": local_parent("scripts/train_temporal_memory_pilot.py"),
        "audit_launcher": local_parent("submit-jobs/pooled_bilateral5s_recovery_audit.sbatch"),
        "stage_launcher": local_parent("submit-jobs/pooled_bilateral5s_recovery_stage.sbatch"),
        "failed_audit_manifest": local_parent("experiment-manifests/NCM-077.json"),
        "failed_smoke_manifest": local_parent("experiment-manifests/NCM-078.json"),
        "bilateral_source_signals": {
            "path": str(SOURCE_ASSET / "signals.json"),
            "sha256": "5065bf33714b12ec1c26281cbf4c1a5b29a437a059af301a17b58c8afadc9801",
            "required_now": True,
        },
        "bilateral_source_metadata": {
            "path": str(SOURCE_ASSET / "metadata.npz"),
            "sha256": "ec857fb37236c60b1502fcd74ff9a571b85548432ec0fc13e81432ee811b9daa",
            "required_now": True,
        },
        "bilateral_source_audit": {
            "path": str(SOURCE_ASSET / "audit.json"),
            "sha256": "6ea98cee117031acda2b63f237141200199be28f2814fc491488f2a539a7ee9e",
            "required_now": True,
        },
    })
    stages = [
        (83, "audit", None),
        (84, "smoke", 83),
        (85, "capacity4", 84),
        (86, "capacity32", 85),
        (87, "pilot", 86),
    ]
    written: dict[int, str] = {}
    architecture = parent["architecture"]
    controls = ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
    window = {
        "sample_frequency": 250,
        "added_prefix_seconds": 5.0,
        "added_suffix_seconds": 5.0,
        "total_prefix_seconds": 5.5,
        "total_extra_tail_seconds": 6.0,
        "padded_seconds": 23.0,
        "padded_samples": 5750,
    }
    for number, stage, previous in stages:
        experiment_id = f"NCM-{number:03d}"
        parents = copy.deepcopy(common_parents)
        if number > 83:
            parents["long_context_audit_manifest"] = {
                "path": str(REMOTE / "experiment-manifests/NCM-083.json"),
                "sha256": written[83], "required_now": True,
            }
        manifest = {
            "schema": "brainncm_experiment_v1",
            "experiment_id": experiment_id,
            "registration_date": "2026-10-29",
            "status": "REGISTERED",
            "stage": stage,
            "campaign": "pooled_bilateral5s_cross_attention_recovery_v1",
            "question": "Does adding five seconds of raw MEG before and after the sentence crop improve pooled cross-attention content generation?",
            "baseline": "NCM-067 pooled-memory cross-attention recipe and sealed NCM-055 epoch14/update19810 model weights",
            "principal_change": "MEG crop only: add five seconds before and five seconds after the existing crop; pooled conditioning architecture and all optimization science remain fixed.",
            "evidence_label": "HISTORICALLY_EXPOSED_POOLED_BILATERAL5S_PILOT",
            "representation_source": "The conformer's attention-pooled state from the audited bilateral-5s raw MEG crop; no fitted ELF artifact or exact text representation.",
            "no_exact_generation": True,
            "text_exposure_policy": "Historical development targets are scorer-only. Training target codes and ADA are labels only. Free generation accepts pooled MEG memory or registered controls, never target text/code/ADA/length or retrieval.",
            "test_lock_state": "LOCKED_UNAVAILABLE",
            "parents": parents,
            "prerequisites": {},
            "warm_start": {**snapshot, "mode": "model weights only; every optimizer-bearing stage restarts independently with fresh optimizer and conditioning modules"},
            "architecture": architecture,
            "arms": [] if stage == "audit" else ["pooled"],
            "data": {
                "source_assets": str(SOURCE_ASSET),
                "base_assets": str(BASE_ASSET),
                "assets": str(REMOTE / "artifacts/NCM-083/assets"),
                "selection_root": str(REMOTE / "artifacts/NCM-083"),
                "original_stage0": str(REMOTE / "artifacts/NCM-046"),
                "train_rows": 11315,
                "validation_rows": 400,
                "selected_training_rows": 11315 if stage == "pilot" else 32 if stage == "capacity32" else 4 if stage in {"capacity4", "smoke"} else 0,
                "window": window,
                "historical_development_groups": ["0:11:Sherlock1:2", "0:12:Sherlock1:2", "0:6:Sherlock8:1"],
                "protected_confirmation_and_final_test": "closed; no signals, targets, generations, metrics, normalization, calibration or selection",
            },
            "controls": controls,
            "control_definitions": {
                "matched": "own pooled prediction from the bilateral-5s MEG crop",
                "circular": "fixed acquisition-order within-recording circular pooled-memory reassignment",
                "shuffled": "seed82 within-recording pooled-memory derangement",
                "absent": "learned null memory trained with10% training-only dropout",
                "mean_prediction": "mean pooled memory computed from training rows only",
                "frequency_prior": "deterministic training-frequency lexical baseline",
            },
            "primary_metric": {
                "name": "core_lexical_v1 row-macro strict content-word F1",
                "binding_margin": "matched minus maximum of circular, shuffled, absent, mean_prediction and frequency_prior",
                "permutation_eligibility": "matched must exceed both circular and shuffled",
                "selection": "among permutation-eligible checkpoints, greatest binding margin; then matched F1; then earliest epoch",
            },
            "selection_rule": "Fitted stages use the fixed endpoint only. The two-epoch pilot preserves both epochs; no outcome-dependent stop or recipe change. If neither epoch beats both permutation controls, report no eligible checkpoint.",
            "completion_gate": (
                {"updates": 2830, "complete_epochs": 2, "evaluation_epochs": [1, 2], "early_stopping": False}
                if stage == "pilot" else
                {"updates": {"audit": 0, "smoke": 2, "capacity4": 5000, "capacity32": 10000}[stage], "early_stopping": False}
            ),
            "success_gate": (
                {"matched_strict_f1_min": 0.8 if stage == "capacity4" else 0.5,
                 "worst_control_margin_min": 0.5 if stage == "capacity4" else 0.25}
                if stage in {"capacity4", "capacity32"} else
                {"diagnostic_only": True, "formal_stage3_pass": False}
            ),
            "optimizer": {
                "name": "AdamW", "conformer_learning_rate": 1e-4,
                "ncm_learning_rate": 1e-6, "conditioning_learning_rate": 3e-4,
                "weight_decay": 0.01, "batch_size": 8, "eval_batch_size": 16,
                "num_workers": 4 if stage == "pilot" else 0,
                "gradient_clip_norm": 1.0, "condition_dropout": 0.1,
                "amp": False, "schedule": "fresh cosine horizon60000; minimum ratio0.1",
                "semantic_cosine_weight": 3.0, "semantic_contrastive_weight": 2.0,
                "contrastive_temperature": 0.07,
            },
            "seeds": {"parameter_seed": 82, "permutation_seed": 82, "bootstrap_seed": 82, "decoding": "greedy, CFG off"},
            "trainable_parameters": [] if stage == "audit" else [
                "all warm-start conformer parameters", "all warm-start base NCM parameters",
                "new two-layer pooled-MEG resampler and learned null memory/prefix",
                "new gated cross-attention adapters after blocks3/6/9/12",
            ],
            "frozen_parameters": ["entire VQ text autoencoder", "VQ codebooks", "GPT-2 tokenizer"],
            "checkpoint_policy": "Atomic complete model/optimizer/scheduler/Python/NumPy/CPU-CUDA RNG/order/cursor state every250 updates and each complete epoch.",
            "artifact_root": str(REMOTE / "artifacts" / experiment_id),
            "environment": parent["environment"],
            "wandb": {
                "project": "Principled_BrainNCM", "group": "pooled_bilateral5s_cross_attention_recovery_v1",
                "run_ids": {} if stage == "audit" else {"pooled": f"ncm{number:03d}-pooled-bilateral5s-{stage}-s82"},
                "run_names": {} if stage == "audit" else {"pooled": f"{experiment_id} pooled bilateral5s {stage}"},
                "logging": "online for GPU stages; manifest-bound JSON for audit",
            },
            "user_authorization": {
                "request": "Try a pooled run with five seconds of MEG prefix and suffix, 60k training schedule, at most50 epochs; expedite if needed.",
                "qos": "standard only; no priority",
            },
        }
        if number > 83:
            manifest["prerequisites"]["audit"] = {
                "marker": str(REMOTE / "artifacts/NCM-083/READY.json"), "allowed_status": ["PASSED"]
            }
        if previous and previous > 83:
            marker = "SMOKE_PASSED.json" if previous == 84 else "PASSED_FITTED.json"
            allowed = ["SMOKE_PASSED"] if previous == 84 else ["PASSED_FITTED"]
            manifest["prerequisites"]["previous_gate"] = {
                "marker": str(REMOTE / f"artifacts/NCM-{previous:03d}" / marker), "allowed_status": allowed,
            }
        destination = ROOT / "experiment-manifests" / f"{experiment_id}.json"
        destination.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        written[number] = sha256(destination)
        print(experiment_id, written[number])


if __name__ == "__main__":
    main()
