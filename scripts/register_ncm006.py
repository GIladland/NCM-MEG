#!/usr/bin/env python3
"""Register the NCM-006 localization diagnostic after negative NCM-005."""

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
    output = project / "experiment-manifests" / "NCM-006.json"
    if output.exists():
        raise FileExistsError(f"refusing to alter registered manifest: {output}")
    ncm005_dir = project / "artifacts" / "NCM-005"
    ncm005_result = json.loads((ncm005_dir / "result.json").read_text())
    if ncm005_result.get("pilot_outcome") != "NO_STAGE3_POINT_SIGNAL":
        raise RuntimeError("NCM-005 did not complete as a negative pilot")
    if not ncm005_result.get("checkpoint_reload_identical"):
        raise RuntimeError("NCM-005 selected-checkpoint replay was not verified")

    source = Path("/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018")
    predicted = Path("/data/engs-pnpl/glandau/elf-cache/pbd051_pbd038_held_predictions_20261024/predicted_ada_matched.npz")
    xsum = project / "artifacts" / "xsum"
    parents = {
        "ncm005_manifest": parent(project / "experiment-manifests" / "NCM-005.json"),
        "ncm005_result": parent(ncm005_dir / "result.json"),
        "ncm005_selected_checkpoint": parent(ncm005_dir / "best.pt"),
        "stage0_audit": parent(project / "artifacts" / "NCM-001" / "audit.json"),
        "predicted_ada": parent(predicted),
        "exact_ada_diagnostic_reference": parent(source / "embeddings_ada.npy"),
        "diagnostic_runner": parent(project / "scripts" / "diagnose_ncm005.py"),
        "soft_prefix": parent(project / "brainncm" / "soft_prefix.py"),
        "validation_runner": parent(project / "scripts" / "train_validation_pilot.py"),
        "capacity_runner": parent(project / "scripts" / "train_capacity.py"),
        "strict_metric": parent(project / "brainncm" / "strict_content_words.py"),
        "ncm_source": parent(project / "vendor" / "ncm" / "models" / "next_concept.py"),
        "xsum_manifest": parent(xsum / "manifest.json"),
    }
    for name in sorted(json.loads((xsum / "manifest.json").read_text())["files"]):
        parents[f"xsum_{name.replace('/', '_')}"] = parent(xsum / name)

    manifest = {
        "schema": "brainncm_experiment_v1",
        "experiment_id": "NCM-006",
        "stage": "3-pilot-diagnostic",
        "status": "PLANNED",
        "question": "Did NCM-005 fail because its bridge underfit the 11,315 training rows, because predicted ADA lost target information on development, or because free decoding amplified a smaller teacher-forced mismatch?",
        "baseline": "The frozen NCM-005 selected epoch-1 predicted-ADA bridge and released XSum NCM.",
        "principal_change": "Freeze the NCM-005 selected bridge and measure in-sample train generation plus matched-versus-control teacher-forced losses; perform predicted-versus-exact ADA geometry only after generation as a diagnostic.",
        "representation_source": "PBD-038 predicted ADA for every NCM input; exact ADA is a post-generation geometry reference only.",
        "no_exact_generation": True,
        "exact_ada_policy": "Exact ADA is used only for post-generation representation geometry. It is never passed to the bridge, NCM, retrieval, prompts, or decoding.",
        "text_exposure_policy": "Training and development text supply fixed VQ labels for teacher-forced loss, and the 128 training targets supply scorer labels after free generation. Text never enters free-generation inputs.",
        "parents": parents,
        "trainable_parameters": [],
        "frozen_parameters": [
            "NCM-005 selected epoch bridge",
            "released XSum VQ-VAE tokenizer",
            "released XSum next-concept transformer",
            "GPT-2 pre-tokenizer",
        ],
        "data": {
            "train_rows": 11315,
            "validation_rows": 400,
            "train_generation_rows": 128,
            "train_generation_selection": "round-robin over sorted training recording IDs, preserving source order within recording",
            "prediction_provenance": "PBD-038; training predictions are in-sample",
            "split_audit_path": str(project / "artifacts" / "NCM-001" / "audit.json"),
            "test_path": None,
        },
        "controls": [
            "matched predicted ADA",
            "within-recording circular predicted ADA",
            "seeded within-recording deranged predicted ADA",
            "learned absent/null prefix",
            "training-mean predicted ADA",
            "deterministic training-frequency lexical prior for free generation",
        ],
        "diagnostics": {
            "train_free_generation": "128 preregistered fitted rows under all generation controls",
            "train_teacher_forced": "all 11,315 rows under matched, circular, shuffled, absent, and mean routes",
            "validation_teacher_forced": "all 400 development-exposed rows under matched, circular, shuffled, absent, and mean routes",
            "ada_geometry": "training-mean-centered predicted-versus-exact ADA cosine on train and validation, with a within-split shuffled baseline",
        },
        "interpretation_rule": [
            "Poor train free generation indicates scale-level bridge underfitting or insufficient optimization.",
            "Strong train generation with no validation teacher-forced advantage indicates representation/domain transfer failure.",
            "A validation teacher-forced advantage with failed validation free generation indicates decoding amplification or exposure mismatch.",
        ],
        "primary_metric": {
            "name": "diagnostic vector: train generated strict F1 margin and matched teacher-forced loss advantage on train and validation",
            "selection": "none; checkpoint is frozen from NCM-005",
        },
        "selection_rule": "None; use the immutable NCM-005 selected checkpoint and report every registered diagnostic.",
        "success_gate": {"diagnostic_only": True, "formal_stage3_pass": False},
        "completion_gate": {"train_generation_rows": 128, "train_teacher_forced_rows": 11315, "validation_teacher_forced_rows": 400},
        "seeds": {"panel_and_permutation_seed": 82, "decoding": "greedy"},
        "optimizer": {"name": None, "reason": "No optimization; all parameters are frozen."},
        "wandb": {
            "project": "Principled_BrainNCM",
            "group": "NCM-006_failure_localization",
            "run_name": "NCM-006 NCM-005 failure localization seed82",
            "run_id": "ncm006-s82",
        },
        "artifact_root": str(project / "artifacts" / "NCM-006"),
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "evidence_label": "POSTHOC_LOCALIZATION_ON_DEVELOPMENT_EXPOSED_DATA",
        "prerequisites": {
            "ncm005": {
                "required": True,
                "marker": str(ncm005_dir / "COMPLETED.json"),
                "allowed_status": ["INCOMPLETE"],
            }
        },
    }
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"registered {output} sha256={sha256(output)}")


if __name__ == "__main__":
    main()
