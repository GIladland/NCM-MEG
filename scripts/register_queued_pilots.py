#!/usr/bin/env python3
"""Register the bridge-30, LoRA, and full-NCM exploratory pilots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from register_capacity import parent, sha256


PREDICTED = Path("/data/engs-pnpl/glandau/elf-cache/pbd051_pbd038_held_predictions_20261024/predicted_ada_matched.npz")


def base_manifest(project: Path, audit: dict, experiment_id: str) -> dict[str, object]:
    xsum = project / "artifacts" / "xsum"
    parents = {
        "stage0_audit": parent(project / "artifacts" / "NCM-001" / "audit.json"),
        "ncm005_result": parent(project / "artifacts" / "NCM-005" / "result.json"),
        "predicted_ada": parent(PREDICTED),
        "soft_prefix": parent(project / "brainncm" / "soft_prefix.py"),
        "train_capacity": parent(project / "scripts" / "train_capacity.py"),
        "validation_runner": parent(project / "scripts" / "train_validation_pilot.py"),
        "strict_metric": parent(project / "brainncm" / "strict_content_words.py"),
        "ncm_source": parent(project / "vendor" / "ncm" / "models" / "next_concept.py"),
        "xsum_manifest": parent(xsum / "manifest.json"),
    }
    for name in sorted(json.loads((xsum / "manifest.json").read_text())["files"]):
        parents[f"xsum_{name.replace('/', '_')}"] = parent(xsum / name)
    return {
        "schema": "brainncm_experiment_v1",
        "experiment_id": experiment_id,
        "status": "PLANNED",
        "baseline": "NCM-005 frozen-XSum bridge pilot.",
        "representation_source": "PBD-038 predicted ADA for training and development; training predictions are in-sample, so this is exploratory only.",
        "no_exact_generation": True,
        "text_exposure_policy": "Training text supplies teacher-forced VQ labels only. Development text is available only to the scorer after free generation.",
        "parents": parents,
        "frozen_parameters": ["PBD-038 MEG2SEM", "released XSum VQ-VAE tokenizer", "GPT-2 pre-tokenizer"],
        "source_revision": {"ncm_git_commit": "c70274273f489abc73832b2b98584a8483b6b203", "metric_version": "core_lexical_v1"},
        "data": {
            "train_rows": 11315, "validation_rows": 400, "test_path": None,
            "split_audit_path": str(project / "artifacts" / "NCM-001" / "audit.json"),
            "train_rows_fingerprint": audit["train_rows_fingerprint"],
            "validation_rows_fingerprint": audit["validation_rows_fingerprint"],
            "prediction_provenance": "in_sample_training_prediction_pilot",
            "exact_train_validation_text_overlap": 0,
        },
        "controls": ["matched predicted ADA", "within-recording circular predicted ADA", "seeded within-recording deranged predicted ADA", "learned absent/null prefix", "training-mean predicted ADA", "deterministic training-frequency lexical prior"],
        "primary_metric": {"name": "core_lexical_v1 row-macro strict content-word F1", "margin": "matched minus strongest registered control", "metric_sha256": parents["strict_metric"]["sha256"]},
        "selection_rule": "Greatest development worst-control margin, then greatest matched strict F1, then earliest registered evaluation epoch.",
        "success_gate": {"diagnostic_only": True, "formal_stage3_pass": False, "stage3_point_signal": {"matched_strict_f1_min": 0.05, "worst_control_margin_min": 0.02, "positive_margin_recording_majority": True}},
        "seeds": {"parameter_seed": 82, "permutation_seed": 82, "minibatch_seed": 82, "decoding": "greedy"},
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "prerequisites": {"stage0": {"required": True, "marker": str(project / "artifacts" / "NCM-001" / "PASSED.json"), "allowed_status": ["passed"]}},
    }


def write_manifest(path: Path, manifest: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to alter registered manifest: {path}")
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"registered {path} sha256={sha256(path)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve()
    audit = json.loads((project / "artifacts" / "NCM-001" / "audit.json").read_text())
    ncm005 = json.loads((project / "artifacts" / "NCM-005" / "result.json").read_text())
    if ncm005.get("pilot_outcome") != "NO_STAGE3_POINT_SIGNAL" or not ncm005.get("checkpoint_reload_identical"):
        raise RuntimeError("sealed negative NCM-005 result required")

    ncm007 = base_manifest(project, audit, "NCM-007")
    ncm007.update({
        "stage": "3-pilot", "question": "Does exact continuation of bridge-only optimization from 10 to 30 epochs rescue development generation?",
        "principal_change": "Continue the exact NCM-005 optimizer and RNG state from epoch 10 through epoch 30.",
        "trainable_parameters": ["ADASoftPrefix LayerNorm", "ADASoftPrefix hidden projection", "ADASoftPrefix output projection", "ADASoftPrefix learned null tokens"],
        "completion_gate": {"epochs": 30, "evaluation_epochs": [15, 20, 25, 30], "early_stopping": False},
        "optimizer": {"name": "AdamW", "learning_rate": 0.0003, "weight_decay": 0.01, "batch_size": 32, "condition_dropout": 0.1, "amp": False},
        "diagnostics": ["all registered generation controls", "per-recording margins", "output diversity", "teacher-forced validation loss"],
        "wandb": {"project": "Principled_BrainNCM", "group": "NCM-007_bridge30", "run_name": "NCM-007 bridge-only exact continuation to 30 epochs", "run_id": "ncm007-s82"},
        "artifact_root": str(project / "artifacts" / "NCM-007"),
        "checkpoint_policy": "copy sealed NCM-005 epoch-10 resume and selected state, then continue exact optimizer/RNG lineage",
    })
    ncm007["parents"].update({
        "ncm005_resume": parent(project / "artifacts" / "NCM-005" / "resume.pt"),
        "ncm005_best": parent(project / "artifacts" / "NCM-005" / "best.pt"),
        "postprocessor": parent(project / "scripts" / "postprocess_bridge30.py"),
    })
    write_manifest(project / "experiment-manifests" / "NCM-007.json", ncm007)

    targets = []
    for index in range(12):
        targets.extend([
            f"transformer.blocks.{index}.attn.c_attn", f"transformer.blocks.{index}.attn.c_proj",
            f"transformer.blocks.{index}.mlp.c_fc", f"transformer.blocks.{index}.mlp.c_proj",
        ])
    for experiment_id, mode, epochs, evaluations, batch_size, ncm_lr, ncm_count in (
        ("NCM-008", "lora", 10, [1, 5, 10], 16, 1e-4, 1179648),
        ("NCM-009", "full_ncm", 5, [1, 3, 5], 8, 1e-5, None),
    ):
        manifest = base_manifest(project, audit, experiment_id)
        manifest["parents"].update({
            "adaptation_runner": parent(project / "scripts" / "train_adaptation_pilot.py"),
            "lora_implementation": parent(project / "brainncm" / "lora.py"),
        })
        label = "rank-8 LoRA adapters in every NCM attention/MLP projection" if mode == "lora" else "every NCM next-concept-transformer parameter"
        manifest.update({
            "stage": "3-pilot-adaptation",
            "question": f"Does jointly training the ADA bridge and {label} recover development generation signal?",
            "principal_change": f"Relative to NCM-005, jointly train {label} with a fresh bridge.",
            "trainable_parameters": ["all ADASoftPrefix parameters", label],
            "completion_gate": {"epochs": epochs, "evaluation_epochs": evaluations, "early_stopping": False},
            "optimizer": {"name": "AdamW", "bridge_learning_rate": 3e-4, "ncm_learning_rate": ncm_lr, "weight_decay": 0.01, "batch_size": batch_size, "condition_dropout": 0.1, "amp": False, "gradient_clip_norm": 1.0},
            "adaptation": {"mode": mode, "trainable_ncm_parameters": ncm_count, "lora_rank": 8 if mode == "lora" else None, "lora_alpha": 16.0 if mode == "lora" else None, "lora_dropout": 0.05 if mode == "lora" else None, "lora_target_modules": targets if mode == "lora" else []},
            "diagnostics": ["first bridge and NCM gradient norms", "all registered generation controls", "per-recording margins", "output diversity", "selected-checkpoint replay"],
            "wandb": {"project": "Principled_BrainNCM", "group": f"{experiment_id}_{mode}", "run_name": f"{experiment_id} bridge plus {mode} predicted-ADA pilot", "run_id": f"{experiment_id.lower().replace('-', '')}-s82"},
            "artifact_root": str(project / "artifacts" / experiment_id),
            "checkpoint_policy": "save selected trainable state and require identical selected-checkpoint greedy replay",
        })
        write_manifest(project / "experiment-manifests" / f"{experiment_id}.json", manifest)


if __name__ == "__main__":
    main()
