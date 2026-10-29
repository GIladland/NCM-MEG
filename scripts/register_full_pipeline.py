#!/usr/bin/env python3
"""Register full-NCM-pipeline smoke and exploratory training pilots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from register_capacity import parent, sha256


def common(project: Path, audit: dict, experiment_id: str) -> dict[str, object]:
    predicted = Path("/data/engs-pnpl/glandau/elf-cache/pbd051_pbd038_held_predictions_20261024/predicted_ada_matched.npz")
    xsum = project / "artifacts" / "xsum"
    parents = {
        "stage0_audit": parent(project / "artifacts" / "NCM-001" / "audit.json"),
        "ncm005_result": parent(project / "artifacts" / "NCM-005" / "result.json"),
        "ncm009_manifest": parent(project / "experiment-manifests" / "NCM-009.json"),
        "predicted_ada": parent(predicted),
        "full_pipeline_runner": parent(project / "scripts" / "train_full_ncm_pipeline.py"),
        "soft_prefix": parent(project / "brainncm" / "soft_prefix.py"),
        "validation_runner": parent(project / "scripts" / "train_validation_pilot.py"),
        "train_capacity": parent(project / "scripts" / "train_capacity.py"),
        "strict_metric": parent(project / "brainncm" / "strict_content_words.py"),
        "vqvae_source": parent(project / "vendor" / "ncm" / "models" / "vqvae.py"),
        "quantizer_source": parent(project / "vendor" / "ncm" / "models" / "quant.py"),
        "ncm_source": parent(project / "vendor" / "ncm" / "models" / "next_concept.py"),
        "xsum_manifest": parent(xsum / "manifest.json"),
    }
    for name in sorted(json.loads((xsum / "manifest.json").read_text())["files"]):
        parents[f"xsum_{name.replace('/', '_')}" ] = parent(xsum / name)
    return {
        "schema": "brainncm_experiment_v1", "experiment_id": experiment_id,
        "status": "PLANNED",
        "baseline": "Released XSum NCM initialized exactly from its registered checkpoint, with a fresh predicted-ADA bridge.",
        "representation_source": "PBD-038 predicted ADA only; the MEG2SEM checkpoint remains frozen.",
        "no_exact_generation": True,
        "text_exposure_policy": "Training text supplies reconstruction and teacher-forced VQ-code labels. Development text is available only to the scorer after free generation.",
        "parents": parents,
        "trainable_parameters": ["all ADASoftPrefix parameters", "all next-concept transformer parameters", "VQ-VAE encoder and decoder", "VQ residual sampling modules", "VQ codebooks through their registered EMA updates"],
        "frozen_parameters": ["PBD-038 MEG2SEM", "GPT-2 pre-tokenizer"],
        "data": {"train_rows": 11315, "validation_rows": 400, "test_path": None, "split_audit_path": str(project / "artifacts" / "NCM-001" / "audit.json"), "train_rows_fingerprint": audit["train_rows_fingerprint"], "validation_rows_fingerprint": audit["validation_rows_fingerprint"], "prediction_provenance": "in_sample_training_prediction_pilot", "exact_train_validation_text_overlap": 0},
        "controls": ["matched predicted ADA", "within-recording circular predicted ADA", "seeded within-recording deranged predicted ADA", "learned absent/null prefix", "training-mean predicted ADA", "deterministic training-frequency lexical prior"],
        "primary_metric": {"name": "core_lexical_v1 row-macro strict content-word F1", "margin": "matched minus strongest registered control", "metric_sha256": parents["strict_metric"]["sha256"]},
        "selection_rule": "Greatest development worst-control margin, then greatest matched strict F1, then earliest registered evaluation epoch.",
        "success_gate": {"diagnostic_only": True, "formal_stage3_pass": False},
        "seeds": {"parameter_seed": 82, "permutation_seed": 82, "minibatch_seed": 82, "decoding": "greedy"},
        "optimizer": {"name": "AdamW", "bridge_learning_rate": 3e-4, "ncm_learning_rate": 1e-5, "vqvae_learning_rate": 1e-6, "weight_decay": 0.01, "batch_size": 8, "amp": False, "gradient_clip_norm": 1.0},
        "objective": {"ncm_code_cross_entropy_weight": 1.0, "non_padding_text_reconstruction_cross_entropy_weight": 1.0, "vq_commitment_codebook_weight": 1.0, "codebook_update": "registered EMA"},
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "prerequisites": {"stage0": {"required": True, "marker": str(project / "artifacts" / "NCM-001" / "PASSED.json"), "allowed_status": ["passed"]}},
    }


def write(path: Path, payload: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to alter registered manifest: {path}")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"registered {path} sha256={sha256(path)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve()
    audit = json.loads((project / "artifacts" / "NCM-001" / "audit.json").read_text())

    smoke = common(project, audit, "NCM-010")
    smoke.update({
        "stage": "1-full-pipeline-smoke",
        "question": "Can every intended full-pipeline parameter group receive finite gradients and reproduce train-only predicted-ADA generations after checkpoint reload?",
        "principal_change": "Unfreeze the entire NCM pipeline for two train-only updates.",
        "selection_rule": "None; complete both fixed train-only updates and checkpoint replay.",
        "completion_gate": {"updates": 2, "train_rows": 4, "checkpoint_reload_identical": True},
        "diagnostics": ["bridge, NCM, and VQ-VAE gradient norms", "all predicted-ADA generation control routes", "checkpoint reload"],
        "wandb": {"project": "Principled_BrainNCM", "group": "NCM-010_full_pipeline_smoke", "run_name": "NCM-010 entire NCM pipeline train-only smoke", "run_id": "ncm010-s82"},
        "artifact_root": str(project / "artifacts" / "NCM-010"),
        "checkpoint_policy": "save all bridge, NCM, VQ-VAE, quantizer parameters and buffers; require identical greedy replay",
    })
    smoke["optimizer"] = dict(smoke["optimizer"])
    smoke["optimizer"]["batch_size"] = 4
    write(project / "experiment-manifests" / "NCM-010.json", smoke)

    full = common(project, audit, "NCM-011")
    full.update({
        "stage": "3-pilot-full-pipeline",
        "question": "Can joint adaptation of the entire NCM stack recover content from unseen development MEG-predicted ADA?",
        "principal_change": "Relative to NCM-009, also train the VQ-VAE encoder, decoder, residual quantizer modules, and EMA codebooks under reconstruction and VQ losses.",
        "completion_gate": {"epochs": 3, "evaluation_epochs": [1, 3], "early_stopping": False},
        "diagnostics": ["component losses", "bridge, NCM, and VQ-VAE gradient norms", "all generation controls", "per-recording margins", "selected-checkpoint replay"],
        "wandb": {"project": "Principled_BrainNCM", "group": "NCM-011_full_pipeline", "run_name": "NCM-011 entire NCM pipeline predicted-ADA pilot", "run_id": "ncm011-s82"},
        "artifact_root": str(project / "artifacts" / "NCM-011"),
        "checkpoint_policy": "save selected full pipeline state including quantizer EMA buffers; require identical greedy replay",
        "runtime_prerequisite": {"experiment_id": "NCM-010", "marker": str(project / "artifacts" / "NCM-010" / "PASSED.json"), "allowed_status": "SMOKE_PASSED"},
    })
    write(project / "experiment-manifests" / "NCM-011.json", full)


if __name__ == "__main__":
    main()
