#!/usr/bin/env python3
"""Register NCM-091--094 temporal-MEG soft-prefix stages."""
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
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_parent(relative: str) -> dict:
    return {"path": str(REMOTE / relative), "sha256": sha256(ROOT / relative), "required_now": True}


def main() -> None:
    destinations = [ROOT / "experiment-manifests" / f"NCM-{number:03d}.json" for number in range(91, 95)]
    existing = [path for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(existing)
    temporal = json.loads((ROOT / "experiment-manifests/NCM-064.json").read_text())
    snapshot = json.loads((ROOT / "artifacts/temporal_xattn_parent_v1/snapshot.json").read_text())
    inherited_parent_names = [
        "ncm034_epoch20", "ncm034_manifest", "raw_asset_audit", "raw_metadata",
        "raw_signals_manifest", "raw_train_indices", "raw_validation_indices",
        "stage0_audit", "stage0_ready", "xsum_manifest", "conformer_source",
    ]
    common_parents = {name: copy.deepcopy(temporal["parents"][name]) for name in inherited_parent_names}
    common_parents.update({
        "warm_snapshot": {
            "path": str(REMOTE / "artifacts/temporal_xattn_parent_v1/resume.pt"),
            "sha256": snapshot["snapshot_sha256"], "required_now": True,
        },
        "source_manifest": local_parent("experiment-manifests/NCM-055.json"),
        "selection_manifest": local_parent("experiment-manifests/NCM-060.json"),
        "campaign_contract": local_parent("experiment-manifests/temporal_meg_soft_prefix_epoch50_v1.contract.md"),
        "registration_source": local_parent("scripts/register_temporal_prefix.py"),
        "trainer_source": local_parent("scripts/train_temporal_prefix.py"),
        "temporal_prefix_source": local_parent("brainncm/temporal_prefix.py"),
        "resampler_source": local_parent("brainncm/temporal_memory.py"),
        "soft_prefix_source": local_parent("brainncm/soft_prefix.py"),
        "strict_metric_source": local_parent("brainncm/strict_content_words.py"),
        "launcher": local_parent("submit-jobs/temporal_prefix.sbatch"),
    })
    stages = [(91, "smoke", None), (92, "capacity4", 91), (93, "capacity32", 92), (94, "full50", 93)]
    written = {}
    architecture = {
        "active_prefix_tokens": 32, "prefix_len": 512, "prefix_dim": 384,
        "resampler_dim": 256, "resampler_layers": 2, "source_dim": 192,
        "positional_encoding": "sinusoidal relative position within the MEG window",
        "conditioning": "mask-aware temporal MEG tokens projected into NCM soft-prefix space; no cross-attention and no row-specific ADA prefix",
    }
    controls = ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
    for number, stage, previous in stages:
        experiment_id = f"NCM-{number:03d}"
        parents = copy.deepcopy(common_parents)
        if number > 91:
            parents["smoke_manifest"] = {
                "path": str(REMOTE / "experiment-manifests/NCM-091.json"),
                "sha256": written[91], "required_now": True,
            }
        manifest = {
            "schema": "brainncm_experiment_v1",
            "experiment_id": experiment_id,
            "registration_date": "2026-10-29",
            "status": "REGISTERED",
            "stage": stage,
            "campaign": "temporal_meg_soft_prefix_epoch50_v1",
            "question": "How well does mask-aware temporal MEG conditioning work when injected through NCM's native soft-prefix interface through 50 epochs?",
            "baseline": "NCM-064/NCM-075 temporal-MEG cross-attention arm with the same sealed NCM-055 epoch14/update19810 model-weight warm start",
            "principal_change": "Conditioning interface only: project the same 32-token temporal resampler output into the native 384-D NCM soft prefix instead of separate 768-D cross-attention memory.",
            "evidence_label": "HISTORICALLY_EXPOSED_WARM_START_TEMPORAL_PREFIX_DIAGNOSTIC",
            "representation_source": "Raw-MEG conformer states before attention pooling, with the inherited true-length mask; no exact text representation.",
            "no_exact_generation": True,
            "text_exposure_policy": "Targets/code labels are teacher-forced training or scorer inputs only. Generation receives temporal MEG prefix tokens or registered controls, never target text/code/ADA/length, exact ADA, retrieval, sentence identity or acquisition time.",
            "test_lock_state": "LOCKED_UNAVAILABLE",
            "parents": parents,
            "prerequisites": {
                "selection_audit": {"marker": str(REMOTE / "artifacts/NCM-060/READY.json"), "allowed_status": ["PASSED"]},
            },
            "warm_start": {**snapshot, "mode": "model weights only; every stage starts independently with a fresh optimizer and fresh prefix module; capacity weights are never promoted"},
            "architecture": architecture,
            "data": {
                "assets": "/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018",
                "selection_root": str(REMOTE / "artifacts/NCM-060"),
                "original_stage0": str(REMOTE / "artifacts/NCM-046"),
                "train_rows": 11315, "validation_rows": 400,
                "selected_training_rows": 11315 if stage == "full50" else 32 if stage == "capacity32" else 4,
                "historical_development_groups": ["0:11:Sherlock1:2", "0:12:Sherlock1:2", "0:6:Sherlock8:1"],
                "held94": "exact Sherlock1 sessions11/12 slice from the same full400 generation pass",
                "prospective_final_test": "closed and unavailable",
            },
            "controls": controls,
            "control_definitions": {
                "matched": "own temporal-MEG soft prefix",
                "circular": "fixed acquisition-order within-recording circular temporal-prefix reassignment",
                "shuffled": "seed82 within-recording temporal-prefix derangement",
                "absent": "learned null prefix trained with10% training-only dropout",
                "mean_prediction": "mean active prefix computed from current training rows only",
                "frequency_prior": "deterministic training-frequency lexical baseline",
            },
            "primary_metric": {
                "name": "core_lexical_v1 row-macro strict content-word F1",
                "margin": "matched minus maximum of all five registered controls",
                "reporting": "exact nonzero-content count/rate, all controls, word metrics, WER, collapse, per-recording operands and complete strings",
            },
            "selection_rule": "No outcome-dependent stop or recipe change. Fitted gates use fixed endpoints; NCM-094 preserves every epoch and reports the fixed epoch50 endpoint.",
            "completion_gate": (
                {"target_complete_epoch": 50, "target_update": 70750, "evaluation_epochs": list(range(1, 51)), "early_stopping": False}
                if stage == "full50" else
                {"updates": {"smoke": 2, "capacity4": 5000, "capacity32": 10000}[stage], "early_stopping": False}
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
                "num_workers": 4 if stage == "full50" else 0,
                "gradient_clip_norm": 1.0, "condition_dropout": 0.1,
                "amp": False, "schedule": "fresh cosine horizon60000; minimum ratio0.1",
                "semantic_cosine_weight": 3.0, "semantic_contrastive_weight": 2.0,
                "contrastive_temperature": 0.07,
            },
            "seeds": {"parameter_seed": 82, "permutation_seed": 82, "bootstrap_seed": 82, "decoding": "greedy, CFG off, eval mode"},
            "trainable_parameters": ["all warm-start conformer parameters", "all warm-start base NCM parameters", "new two-layer temporal resampler, 384-D output projection and learned null prefix"],
            "frozen_parameters": ["entire VQ text autoencoder", "VQ codebooks", "GPT-2 tokenizer"],
            "checkpoint_policy": "Atomic complete model/optimizer/scheduler/Python/NumPy/CPU-CUDA RNG/order/cursor state every250 updates and each complete epoch.",
            "artifact_root": str(REMOTE / "artifacts" / experiment_id),
            "environment": temporal["environment"],
            "wandb": {
                "project": "Principled_BrainNCM", "group": "temporal_meg_soft_prefix_epoch50_v1",
                "run_id": f"ncm{number:03d}-temporal-prefix-{stage}-s82",
                "run_name": f"{experiment_id} temporal MEG soft prefix {stage}",
                "resume": "allow only for exact full-state scheduler continuation",
            },
            "user_authorization": {
                "request": "Run the temporal-prefix arm and see how good it gets in 50 epochs.",
                "qos": "standard only; no priority",
            },
        }
        if previous is not None:
            marker = "SMOKE_PASSED.json" if previous == 91 else "PASSED_FITTED.json"
            allowed = ["SMOKE_PASSED"] if previous == 91 else ["PASSED_FITTED"]
            manifest["prerequisites"]["previous_gate"] = {
                "marker": str(REMOTE / f"artifacts/NCM-{previous:03d}" / marker),
                "allowed_status": allowed,
            }
        if stage == "full50":
            manifest["scheduler_segments"] = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
            manifest["scheduler_policy"] = {
                "qos": "standard", "partition": "interactive", "time_per_segment": "04:00:00",
                "dependency": "afterok chain", "failure_policy": "stop and exact-resume; never bypass a gate or warm-start",
            }
        destination = ROOT / "experiment-manifests" / f"{experiment_id}.json"
        destination.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        written[number] = sha256(destination)
        print(experiment_id, written[number])


if __name__ == "__main__":
    main()
