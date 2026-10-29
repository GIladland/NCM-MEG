#!/usr/bin/env python3
"""Register the NCM-005 exploratory 400-row validation pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from register_capacity import parent, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = project / "experiment-manifests" / "NCM-005.json"
    if output.exists():
        raise FileExistsError(f"refusing to alter registered manifest: {output}")
    prior = project / "artifacts" / "NCM-004" / "PASSED.json"
    if json.loads(prior.read_text()).get("status") != "PASSED_FITTED":
        raise RuntimeError("NCM-004 fitted-capacity gate has not passed")
    audit_path = project / "artifacts" / "NCM-001" / "audit.json"
    audit = json.loads(audit_path.read_text())
    predicted = Path("/data/engs-pnpl/glandau/elf-cache/pbd051_pbd038_held_predictions_20261024/predicted_ada_matched.npz")
    pbd = Path("/data/engs-pnpl/glandau/elf-runs/pbd038_pbd033_cosine3_20261023/run_9155498/checkpoints/content/PBD-038 | PBD033 cosine weight 3 | short Sherlock-epoch=24-epoch_content_set_ndcg_margin_worst_control=-0.0628.ckpt")
    source = Path("/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018")
    xsum = project / "artifacts" / "xsum"
    parents = {
        "stage0_audit": parent(audit_path),
        "ncm004_result": parent(project / "artifacts" / "NCM-004" / "result.json"),
        "predicted_ada": parent(predicted),
        "pbd038_checkpoint": parent(pbd),
        "train_indices": parent(source / "train_indices.npy"),
        "validation_indices": parent(source / "validation_indices.npy"),
        "brainncm_soft_prefix": parent(project / "brainncm" / "soft_prefix.py"),
        "brainncm_train_capacity": parent(project / "scripts" / "train_capacity.py"),
        "brainncm_train_validation_pilot": parent(project / "scripts" / "train_validation_pilot.py"),
        "brainncm_validator": parent(project / "scripts" / "validate_experiment.py"),
        "strict_metric": parent(project / "brainncm" / "strict_content_words.py"),
        "ncm_source": parent(project / "vendor" / "ncm" / "models" / "next_concept.py"),
        "xsum_manifest": parent(xsum / "manifest.json"),
    }
    for name in sorted(json.loads((xsum / "manifest.json").read_text())["files"]):
        parents[f"xsum_{name.replace('/', '_')}"] = parent(xsum / name)
    manifest = {
        "schema": "brainncm_experiment_v1",
        "experiment_id": "NCM-005",
        "stage": "3-pilot",
        "status": "PLANNED",
        "question": "Does a fresh predicted-ADA soft-prefix bridge show any row-specific generation signal on the 400 development MEG rows never fitted by the bridge?",
        "baseline": "Frozen released XSum NCM with a newly initialized ADA soft-prefix bridge.",
        "principal_change": "Scale bridge training from 32 fitted rows to all 11,315 training rows and evaluate on the full 400-row development panel.",
        "representation_source": "PBD-038 predicted ADA for training and validation; training predictions are in-sample, so this is an exploratory pilot and cannot satisfy formal Stage 3.",
        "no_exact_generation": True,
        "text_exposure_policy": "Training text supplies teacher-forced VQ labels only. Validation text is available only to the scorer after free generation; it never enters the bridge, NCM, retrieval, prompts, or decoding.",
        "parents": parents,
        "trainable_parameters": [
            "ADASoftPrefix LayerNorm",
            "ADASoftPrefix 1536x1536 hidden projection",
            "ADASoftPrefix 1536-to-16x384 output projection",
            "ADASoftPrefix learned null tokens",
        ],
        "frozen_parameters": [
            "PBD-038 MEG2SEM",
            "released XSum VQ-VAE tokenizer",
            "released XSum next-concept transformer",
            "GPT-2 pre-tokenizer",
        ],
        "source_revision": {"ncm_git_commit": "c70274273f489abc73832b2b98584a8483b6b203", "metric_version": "core_lexical_v1"},
        "data": {
            "train_rows": 11315,
            "validation_rows": 400,
            "test_path": None,
            "split_audit_path": str(audit_path),
            "train_rows_fingerprint": audit["train_rows_fingerprint"],
            "validation_rows_fingerprint": audit["validation_rows_fingerprint"],
            "prediction_provenance": "in_sample_training_prediction_pilot",
            "grouping": "recording",
            "validation_groups": audit["validation_groups"],
            "exact_train_validation_text_overlap": 0,
            "length_policy": "GPT-2 tokens plus EOS fit 48 positions for every registered row",
        },
        "controls": [
            "matched predicted ADA",
            "within-recording circular predicted ADA",
            "seeded within-recording deranged predicted ADA",
            "learned absent/null prefix",
            "training-mean predicted ADA",
            "deterministic training-frequency lexical prior",
        ],
        "primary_metric": {
            "name": "core_lexical_v1 row-macro strict content-word F1",
            "margin": "matched minus maximum F1 across every registered control",
            "metric_sha256": parents["strict_metric"]["sha256"],
        },
        "selection_rule": "Greatest development worst-control margin, then greatest matched strict F1, then earliest registered evaluation epoch.",
        "success_gate": {
            "diagnostic_only": True,
            "stage3_point_signal": {"matched_strict_f1_min": 0.05, "worst_control_margin_min": 0.02, "positive_margin_recording_majority": True},
            "formal_stage3_pass": False,
        },
        "completion_gate": {"epochs": 10, "evaluation_epochs": [1, 3, 5, 10], "early_stopping": False},
        "seeds": {"parameter_seed": 82, "permutation_seed": 82, "minibatch_seed": 82, "decoding": "greedy"},
        "optimizer": {"name": "AdamW", "learning_rate": 0.0003, "weight_decay": 0.01, "batch_size": 32, "condition_dropout": 0.10, "amp": False},
        "diagnostics": ["per-recording strict F1 and margins", "fixed content-length buckets", "empty and repeated output rates", "output diversity", "nearest-training predicted-ADA cosine versus row F1", "teacher-forced train and validation losses", "full generation tables"],
        "wandb": {"project": "Principled_BrainNCM", "group": "NCM-005_validation_pilot", "run_name": "NCM-005 predicted-ADA 400-row validation pilot seed82", "run_id": "ncm005-s82"},
        "artifact_root": str(project / "artifacts" / "NCM-005"),
        "checkpoint_policy": "save selected, last, and epoch-boundary resumable state; require identical selected-checkpoint greedy replay",
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "prerequisites": {
            "stage0": {"required": True, "marker": str(project / "artifacts" / "NCM-001" / "PASSED.json"), "allowed_status": ["passed"]},
            "stage2b": {"required": True, "marker": str(prior), "allowed_status": ["PASSED_FITTED"]},
        },
    }
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"registered {output} sha256={sha256(output)}")


if __name__ == "__main__":
    main()
