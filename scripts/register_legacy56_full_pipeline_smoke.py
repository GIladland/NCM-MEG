#!/usr/bin/env python3
"""Register the full-NCM smoke on the cached 56xy56zr corpus."""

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
    output = project / "experiment-manifests" / "NCM-018.json"
    if output.exists():
        raise FileExistsError(f"refusing to alter registered manifest: {output}")
    asset = project / "artifacts" / "NCM-017"
    audit = json.loads((asset / "audit.json").read_text())
    passed = json.loads((asset / "PASSED.json").read_text())
    if passed.get("status") != "PASSED":
        raise RuntimeError("NCM-017 has not passed")
    xsum = project / "artifacts" / "xsum"
    parents = {
        "ncm017_manifest": parent(project / "experiment-manifests" / "NCM-017.json"),
        "ncm017_audit": parent(asset / "audit.json"),
        "predicted_ada": parent(asset / "predicted_ada_matched.npz"),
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
        "experiment_id": "NCM-018",
        "stage": "1-full-pipeline-smoke",
        "status": "PLANNED",
        "question": "Can every full-NCM parameter group train on cached 56xy56zr predicted ADA and replay identical greedy generations after reload?",
        "baseline": "Released XSum NCM and a fresh ADA bridge.",
        "principal_change": "Use four train rows from the registered legacy corpus for two joint bridge, NCM-transformer, and VQ-VAE updates.",
        "representation_source": "Cached 56xy56zr epoch-152 MEG-predicted ADA only.",
        "evidence_label": "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
        "no_exact_generation": True,
        "text_exposure_policy": "Training text supplies reconstruction and teacher-forced code labels. Target-derived ADA is unavailable to this runner.",
        "parents": parents,
        "trainable_parameters": ["all ADASoftPrefix parameters", "all next-concept transformer parameters", "VQ-VAE encoder and decoder", "VQ residual sampling modules", "VQ codebooks through registered EMA updates"],
        "frozen_parameters": ["56xy56zr MEG2SEM", "GPT-2 pre-tokenizer"],
        "data": {
            "train_rows": int(audit["train_rows"]),
            "validation_rows": int(audit["validation_rows"]),
            "test_path": None,
            "split_audit_path": str(asset / "audit.json"),
            "prediction_provenance": "legacy_56xy56zr_session11_exposure_affected",
            "exact_train_validation_text_overlap": 0,
        },
        "controls": ["matched predicted ADA", "circular predicted ADA", "seeded deranged predicted ADA", "learned absent prefix", "training-mean predicted ADA"],
        "primary_metric": {"name": "finite losses and gradients plus checkpoint-identical greedy replay", "generation_claim": None},
        "selection_rule": "None; complete both fixed updates.",
        "success_gate": {"diagnostic_only": True, "all_gradient_groups_positive_finite": True, "checkpoint_reload_identical": True},
        "completion_gate": {"updates": 2, "train_rows": 4, "checkpoint_reload_identical": True},
        "seeds": {"parameter_seed": 82, "minibatch_seed": 82, "permutation_seed": 82, "decoding": "greedy"},
        "optimizer": {"name": "AdamW", "batch_size": 4, "bridge_learning_rate": 0.0003, "ncm_learning_rate": 0.00001, "vqvae_learning_rate": 0.000001, "weight_decay": 0.01, "gradient_clip_norm": 1.0, "amp": False},
        "wandb": {"project": "Principled_BrainNCM", "group": "NCM-018_legacy56_full_smoke", "run_name": "NCM-018 full NCM smoke on cached 56xy56zr ADA", "run_id": "ncm018-legacy-smoke"},
        "artifact_root": str(project / "artifacts" / "NCM-018"),
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "prerequisites": {"legacy_pack": {"required": True, "marker": str(asset / "PASSED.json"), "allowed_status": ["PASSED"]}},
    }
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"registered {output} sha256={sha256(output)}")


if __name__ == "__main__":
    main()
