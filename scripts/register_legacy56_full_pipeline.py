#!/usr/bin/env python3
"""Register 30-epoch full-NCM training on cached 56xy56zr predicted ADA."""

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
    output = project / "experiment-manifests" / "NCM-019.json"
    if output.exists():
        raise FileExistsError(f"refusing to alter registered manifest: {output}")
    asset = project / "artifacts" / "NCM-017"
    smoke = project / "artifacts" / "NCM-018"
    audit = json.loads((asset / "audit.json").read_text())
    if json.loads((smoke / "PASSED.json").read_text()).get("status") != "SMOKE_PASSED":
        raise RuntimeError("NCM-018 full-pipeline smoke has not passed")
    xsum = project / "artifacts" / "xsum"
    parents = {
        "ncm017_manifest": parent(project / "experiment-manifests" / "NCM-017.json"),
        "ncm017_audit": parent(asset / "audit.json"),
        "predicted_ada": parent(asset / "predicted_ada_matched.npz"),
        "ncm018_manifest": parent(project / "experiment-manifests" / "NCM-018.json"),
        "ncm018_result": parent(smoke / "result.json"),
        "runner": parent(project / "scripts" / "train_legacy_full_ncm_pipeline.py"),
        "soft_prefix": parent(project / "brainncm" / "soft_prefix.py"),
        "strict_metric": parent(project / "brainncm" / "strict_content_words.py"),
        "ncm_source": parent(project / "vendor" / "ncm" / "models" / "next_concept.py"),
        "vqvae_source": parent(project / "vendor" / "ncm" / "models" / "vqvae.py"),
        "quantizer_source": parent(project / "vendor" / "ncm" / "models" / "quant.py"),
        "xsum_manifest": parent(xsum / "manifest.json"),
    }
    for name in sorted(json.loads((xsum / "manifest.json").read_text())["files"]):
        parents[f"xsum_{name.replace('/', '_')}"] = parent(xsum / name)
    manifest = {
        "schema": "brainncm_experiment_v1",
        "experiment_id": "NCM-019",
        "stage": "3-pilot-full-pipeline",
        "status": "PLANNED",
        "question": "Are the high-cosine 56xy56zr predicted ADA vectors materially easier for a fully adapted NCM pipeline to convert into row-specific Sherlock text?",
        "baseline": "NCM-016 full-pipeline pilot on lower-quality PBD-038 predicted ADA, which produced no row-specific signal.",
        "principal_change": "Train a fresh full NCM pipeline for 30 epochs on the registered 340/85 legacy sentence-grouped corpus.",
        "representation_source": "Cached 56xy56zr epoch-152 MEG-predicted ADA only; mean paired cosine 0.8192.",
        "evidence_label": "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
        "no_exact_generation": True,
        "text_exposure_policy": "Training text supplies reconstruction and teacher-forced code labels. Development text is used only after free generation for scoring. Target-derived ADA is unavailable to the runner.",
        "parents": parents,
        "trainable_parameters": ["all ADASoftPrefix parameters", "all next-concept transformer parameters", "VQ-VAE encoder and decoder", "VQ residual sampling modules", "VQ codebooks through registered EMA updates"],
        "frozen_parameters": ["56xy56zr MEG2SEM", "GPT-2 pre-tokenizer"],
        "data": {
            "train_rows": int(audit["train_rows"]),
            "validation_rows": int(audit["validation_rows"]),
            "test_path": None,
            "split_audit_path": str(asset / "audit.json"),
            "prediction_provenance": "legacy_56xy56zr_session11_exposure_affected",
            "grouping": "exact target sentence for split; single source recording for controls",
            "exact_train_validation_text_overlap": 0,
        },
        "controls": ["matched predicted ADA", "within-recording circular predicted ADA", "seeded within-recording deranged predicted ADA", "learned absent/null prefix", "training-mean predicted ADA", "deterministic training-frequency lexical prior"],
        "primary_metric": {"name": "core_lexical_v1 row-macro strict content-word F1", "margin": "matched minus strongest registered control", "metric_sha256": parents["strict_metric"]["sha256"]},
        "selection_rule": "Greatest development worst-control margin, then greatest matched strict F1, then earliest registered evaluation epoch.",
        "success_gate": {"diagnostic_only": True, "formal_stage3_pass": False, "point_signal": {"matched_strict_f1_min": 0.05, "worst_control_margin_min": 0.02, "positive_margin_recording_majority": True}},
        "completion_gate": {"epochs": 30, "evaluation_epochs": [1, 3, 5, 10, 15, 20, 25, 30], "early_stopping": False},
        "seeds": {"parameter_seed": 82, "minibatch_seed": 82, "permutation_seed": 82, "decoding": "greedy"},
        "optimizer": {"name": "AdamW", "batch_size": 8, "bridge_learning_rate": 0.0003, "ncm_learning_rate": 0.00001, "vqvae_learning_rate": 0.000001, "condition_dropout": 0.1, "weight_decay": 0.01, "gradient_clip_norm": 1.0, "amp": False},
        "objective": {"ncm_code_cross_entropy_weight": 1.0, "non_padding_text_reconstruction_cross_entropy_weight": 1.0, "vq_commitment_codebook_weight": 1.0, "codebook_update": "registered EMA"},
        "diagnostics": ["component losses", "gradient norms", "all generation controls", "full generation tables", "selected-checkpoint replay"],
        "wandb": {"project": "Principled_BrainNCM", "group": "NCM-019_legacy56_full", "run_name": "NCM-019 full NCM on cached 56xy56zr predicted ADA", "run_id": "ncm019-legacy-full"},
        "artifact_root": str(project / "artifacts" / "NCM-019"),
        "checkpoint_policy": "save selected full pipeline state including quantizer EMA buffers; require identical greedy replay",
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "runtime_prerequisite": {"experiment_id": "NCM-018", "marker": str(smoke / "PASSED.json"), "allowed_status": "SMOKE_PASSED"},
        "prerequisites": {"legacy_pack": {"required": True, "marker": str(asset / "PASSED.json"), "allowed_status": ["PASSED"]}, "full_pipeline_smoke": {"required": True, "marker": str(smoke / "PASSED.json"), "allowed_status": ["SMOKE_PASSED"]}},
    }
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"registered {output} sha256={sha256(output)}")


if __name__ == "__main__":
    main()
