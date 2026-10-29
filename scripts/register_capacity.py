#!/usr/bin/env python3
"""Freeze NCM-002 and NCM-003 manifests from the passed Stage-0 audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parent(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha256(path), "required_now": True}


def manifest(
    *,
    project: Path,
    experiment_id: str,
    stage: str,
    updates: int,
    capacity: int,
    success_gate: dict[str, object],
    prereq: dict[str, object],
    parents: dict[str, object],
    audit: dict[str, object],
) -> dict[str, object]:
    return {
        "schema": "brainncm_experiment_v1",
        "experiment_id": experiment_id,
        "stage": stage,
        "status": "PLANNED",
        "question": (
            "Can a learned continuous prefix make the frozen XSum NCM produce the "
            f"correct one of {capacity} short Sherlock training sentences from row-specific "
            "PBD-038-predicted ADA?"
        ),
        "baseline": "Frozen released XSum NCM with an untrained ADA soft-prefix bridge.",
        "principal_change": (
            "Train only a 1536-to-16x384 continuous-prefix MLP from normalized "
            "PBD-038-predicted ADA."
        ),
        "representation_source": (
            "PBD-051 audited PBD-038 predicted-ADA pack; training rows are in-sample "
            "and this stage is fitted capacity evidence only."
        ),
        "no_exact_generation": True,
        "text_exposure_policy": (
            "Training text supplies teacher-forced VQ labels only. Free generation receives "
            "predicted ADA or a registered negative control and no target-derived code or text."
        ),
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
        "source_revision": {
            "ncm_git_commit": "c70274273f489abc73832b2b98584a8483b6b203",
            "metric_version": "core_lexical_v1",
        },
        "data": {
            "train_rows": 11315,
            "validation_rows": 400,
            "test_path": None,
            "capacity_rows": capacity,
            "capacity_rows_path": str(project / "artifacts" / "NCM-001" / f"capacity{capacity}_source_rows.npy"),
            "split_audit_path": str(project / "artifacts" / "NCM-001" / "audit.json"),
            "train_rows_fingerprint": audit["train_rows_fingerprint"],
            "validation_rows_fingerprint": audit["validation_rows_fingerprint"],
            "prediction_provenance": "in_sample_capacity_only",
            "grouping": "recording",
            "length_policy": "GPT-2 tokens plus EOS must fit 48 positions",
        },
        "controls": [
            "matched predicted ADA",
            "fixed circular predicted ADA",
            "seeded deranged predicted ADA",
            "learned absent/null prefix",
            "training-mean predicted ADA",
            "deterministic training-frequency lexical prior",
        ],
        "primary_metric": {
            "name": "core_lexical_v1 row-macro strict content-word F1",
            "margin": "matched minus the maximum F1 across every registered control",
            "metric_sha256": parents["strict_metric"]["sha256"],
        },
        "selection_rule": (
            "Greatest fitted matched-minus-worst-control margin, then greatest matched "
            "strict F1, then earliest completed update."
        ),
        "success_gate": success_gate,
        "completion_gate": {"optimizer_updates": updates, "early_stopping": False},
        "seeds": {"parameter_seed": 82, "permutation_seed": 82, "decoding": "greedy"},
        "optimizer": {
            "name": "AdamW",
            "learning_rate": 0.0003,
            "weight_decay": 0.01,
            "batch": "full capacity panel",
            "condition_dropout": 0.10,
            "amp": False,
        },
        "wandb": {
            "project": "Principled_BrainNCM",
            "group": f"{experiment_id}_capacity",
            "run_name": f"{experiment_id} predicted-ADA soft-prefix capacity{capacity} seed82",
            "run_id": f"{experiment_id.lower().replace('-', '')}-s82",
        },
        "artifact_root": str(project / "artifacts" / experiment_id),
        "checkpoint_policy": "save selected and last; require identical greedy outputs after selected reload",
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "prerequisites": prereq,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve()
    audit_path = project / "artifacts" / "NCM-001" / "audit.json"
    marker = project / "artifacts" / "NCM-001" / "PASSED.json"
    audit = json.loads(audit_path.read_text())
    if audit.get("status") != "passed" or json.loads(marker.read_text()).get("status") != "passed":
        raise RuntimeError("Stage 0 has not passed")
    source = Path("/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018")
    predicted = Path("/data/engs-pnpl/glandau/elf-cache/pbd051_pbd038_held_predictions_20261024/predicted_ada_matched.npz")
    pbd = Path("/data/engs-pnpl/glandau/elf-runs/pbd038_pbd033_cosine3_20261023/run_9155498/checkpoints/content/PBD-038 | PBD033 cosine weight 3 | short Sherlock-epoch=24-epoch_content_set_ndcg_margin_worst_control=-0.0628.ckpt")
    xsum = project / "artifacts" / "xsum"
    common = {
        "stage0_audit": parent(audit_path),
        "predicted_ada": parent(predicted),
        "pbd038_checkpoint": parent(pbd),
        "train_indices": parent(source / "train_indices.npy"),
        "validation_indices": parent(source / "validation_indices.npy"),
        "confirmation_indices": parent(source / "confirmation_indices.npy"),
        "brainncm_soft_prefix": parent(project / "brainncm" / "soft_prefix.py"),
        "brainncm_train_capacity": parent(project / "scripts" / "train_capacity.py"),
        "brainncm_validator": parent(project / "scripts" / "validate_experiment.py"),
        "brainncm_runtime_requirements": parent(project / "requirements-runtime.txt"),
        "strict_metric": parent(project / "brainncm" / "strict_content_words.py"),
        "ncm_source": parent(project / "vendor" / "ncm" / "models" / "next_concept.py"),
        "xsum_manifest": parent(xsum / "manifest.json"),
    }
    xsum_manifest = json.loads((xsum / "manifest.json").read_text())
    for name in sorted(xsum_manifest["files"]):
        common[f"xsum_{name.replace('/', '_')}"] = parent(xsum / name)

    output = project / "experiment-manifests"
    output.mkdir(exist_ok=True)
    specifications = [
        manifest(
            project=project,
            experiment_id="NCM-002",
            stage="1",
            updates=2,
            capacity=4,
            success_gate={
                "finite_loss": True,
                "nonzero_finite_bridge_gradients": True,
                "all_nine_levels": True,
                "all_registered_generation_routes": True,
                "checkpoint_reload_identical": True,
                "lexical_claim": False,
            },
            prereq={
                "stage0": {"required": True, "marker": str(marker), "allowed_status": ["passed"]}
            },
            parents=dict(common),
            audit=audit,
        ),
        manifest(
            project=project,
            experiment_id="NCM-003",
            stage="2a",
            updates=5000,
            capacity=4,
            success_gate={"matched_strict_f1_min": 0.80, "worst_control_margin_min": 0.50},
            prereq={
                "stage0": {"required": True, "marker": str(marker), "allowed_status": ["passed"]},
                "stage1": {
                    "required": True,
                    "marker": str(project / "artifacts" / "NCM-002" / "PASSED.json"),
                    "allowed_status": ["SMOKE_PASSED"],
                },
            },
            parents=dict(common),
            audit=audit,
        ),
    ]
    for specification in specifications:
        path = output / f"{specification['experiment_id']}.json"
        if path.exists():
            raise FileExistsError(f"refusing to alter registered manifest: {path}")
        path.write_text(json.dumps(specification, indent=2, sort_keys=True) + "\n")
        print(f"registered {path} sha256={sha256(path)}")


if __name__ == "__main__":
    main()
