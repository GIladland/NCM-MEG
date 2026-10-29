#!/usr/bin/env python3
"""Register one immutable stage of contrastive-condition NCM training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from audit_legacy56_corpus import atomic_json
from register_capacity import parent
from validate_legacy56_contrastive import validate


IDS = ["NCM-039", "NCM-040", "NCM-041", "NCM-042"]
STAGES = ["1-legacy56-contrastive", "2a-legacy56-contrastive",
          "2b-legacy56-contrastive", "3-pilot-legacy56-contrastive"]


def register(project: Path, inventory: Path, stage_index: int) -> Path:
    experiment_id, stage = IDS[stage_index], STAGES[stage_index]
    destination = project / "experiment-manifests" / f"{experiment_id}.json"
    if destination.exists() or (project / "artifacts" / experiment_id).exists():
        raise FileExistsError(f"refusing to reuse {experiment_id}")
    audit_path = project / "artifacts/NCM-020/audit.json"
    audit = json.loads(audit_path.read_text())
    if audit.get("status") != "passed" or audit.get("excluded_recordings_opened"):
        raise ValueError("source audit did not pass")
    parents = {
        "split_audit": parent(audit_path),
        "export_manifest": parent(project / "experiment-manifests/NCM-020.json"),
        "export_marker": parent(project / "artifacts/NCM-020/PASSED.json"),
        "predicted_pack": parent(project / "artifacts/NCM-020/predicted_ada_matched.npz"),
        "xsum_manifest": parent(project / "artifacts/xsum/manifest.json"),
        "strict_metric": parent(project / "brainncm/strict_content_words.py"),
        "collapse_diagnostics": parent(project / "brainncm/collapse_diagnostics.py"),
        "prefix": parent(project / "brainncm/soft_prefix.py"),
        "trainer": parent(project / "scripts/train_legacy56_contrastive.py"),
        "validator": parent(project / "scripts/validate_legacy56_contrastive.py"),
        "registration": parent(project / "scripts/register_legacy56_contrastive.py"),
        "queue_workflow": parent(project / "scripts/queue_legacy56_contrastive.py"),
        "launcher_template": parent(project / "submit-jobs/legacy56_contrastive_gate.template"),
        "contract": parent(project / "experiment-manifests/legacy56_contrastive_v1.contract.md"),
    }
    xsum_root = project / "artifacts/xsum"
    for filename in json.loads((xsum_root / "manifest.json").read_text())["files"]:
        parents[f"xsum_{filename.replace('/', '_')}"] = parent(xsum_root / filename)
    for filename in ("models/next_concept.py", "models/vqvae.py", "models/quant.py"):
        parents[f"ncm_{filename.replace('/', '_')}"] = parent(project / "vendor/ncm" / filename)
    prerequisites = {"export": {"required": True,
        "marker": str(project / "artifacts/NCM-020/PASSED.json"), "allowed_status": ["PASSED"]}}
    if stage_index:
        previous = IDS[stage_index - 1]
        prerequisites["previous_gate"] = {"required": True,
            "marker": str(project / "artifacts" / previous / "PASSED.json"),
            "allowed_status": ["SMOKE_PASSED" if stage_index == 1 else "PASSED_FITTED"]}
        for index in range(stage_index):
            prior = IDS[index]
            parents[f"gate_{prior}"] = parent(project / "artifacts" / prior / "PASSED.json")
            parents[f"manifest_{prior}"] = parent(project / "experiment-manifests" / f"{prior}.json")
    updates = [2, 5000, 10000, None][stage_index]
    if updates is None:
        budget = {"minimum_epochs": 30, "maximum_epochs": 60,
                  "evaluation_every_completed_epoch": True, "saturation_window": 5,
                  "margin_improvement": .002, "relative_code_loss_improvement": .001,
                  "unsaturated_at_60": "INCOMPLETE"}
    else:
        budget = {"optimizer_updates": updates, "early_stopping": False,
                  "evaluation_updates": sorted({value for value in
                      [1, 2, 10, 50, 100, 250, 500, 1000, 2000, 3000, 4000, updates]
                      if value <= updates})}
    if stage.startswith("2a"):
        success = {"matched_strict_f1_min": .80, "worst_control_margin_min": .50}
    elif stage.startswith("2b"):
        success = {"matched_strict_f1_min": .50, "worst_control_margin_min": .25}
    else:
        success = {"formal_stage3_pass": False, "diagnostic_only": True,
                   "point_signal": {"matched_strict_f1_min": .05,
                       "worst_control_margin_min": .02, "positive_recording_majority": True}}
    data = {"train_rows": audit["train_rows"], "validation_rows": audit["validation_rows"],
        "test_path": None, "split_audit_path": str(audit_path),
        "predicted_pack": str(project / "artifacts/NCM-020/predicted_ada_matched.npz"),
        "grouping": "complete recording; one seed-82 SHA-selected development recording per book",
        "prediction_provenance": "legacy_encoder_in_sample_training_recordings",
        "excluded_sherlock1_sessions": [11, 12],
        "excluded_sessions_access": "closed in this campaign; historically exposed",
        "rows_fingerprint": audit["files"]["rows.json"],
        "eligibility": "GPT-2 tokens including EOS <=48; no target truncation",
        "text_overlap_policy": audit["text_overlap_policy"]}
    if stage_index < 3:
        count = 32 if stage_index == 2 else 4
        selection = inventory / f"capacity{count}_source_rows.npy"
        data["capacity_rows_path"] = str(selection)
        parents["capacity_rows"] = parent(selection)
    manifest = {"schema": "brainncm_experiment_v1", "campaign": "legacy56_contrastive_v1",
        "experiment_id": experiment_id, "stage": stage, "status": "PLANNED",
        "question": "Does explicit matched-versus-shuffled likelihood ranking reduce NCM collapse and improve row-specific generation?",
        "baseline": "Released XSum NCM plus fresh ADA bridge, with the same full-transformer adaptation recipe as NCM-033/034.",
        "principal_change": "Add a fixed hinge ranking loss requiring matched predicted ADA to yield lower target-code NLL than a seeded shuffled predicted ADA.",
        "representation_source": "56xy56zr epoch152 MEG-predicted ADA only",
        "no_exact_generation": True, "evidence_label": "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
        "text_exposure_policy": "Training text supplies teacher-forced VQ-code labels only. Development targets are scorer-only. Exact ADA is unavailable.",
        "parents": parents,
        "trainable_parameters": ["all ADASoftPrefix parameters", "all NCM next-concept transformer parameters"],
        "frozen_parameters": ["56xy56zr MEG encoder", "GPT-2 pre-tokenizer", "entire VQ text autoencoder and codebooks"],
        "data": data, "adaptation": {"mode": "transformer_contrastive"},
        "contrastive_objective": {"negative": "fixed seed-82 within-recording shuffled predicted ADA",
            "loss": "relu(0.20 + matched_token_nll - shuffled_token_nll)",
            "loss_margin": .20, "weight": .20, "apply_to_condition_dropped_rows": False},
        "controls": ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"],
        "primary_metric": {"name": "core_lexical_v1 row-macro strict content-word F1",
            "margin": "matched minus max of every registered control", "metric_sha256": parents["strict_metric"]["sha256"]},
        "collapse_diagnostics": {"required_each_evaluation": True,
            "measures": ["unique_output_fraction", "effective_modes", "top_mode_concentration", "adjacent_repetition"]},
        "selection_rule": "Greatest worst-control margin, then matched strict F1, then earliest completed cursor; no fitted weights carried between stages.",
        "success_gate": success, "completion_gate": budget,
        "seeds": {"parameter_seed": 82, "permutation_seed": 82,
                  "contrastive_permutation_seed": 82, "decoding": "greedy, CFG off"},
        "optimizer": {"name": "AdamW", "inference_batch_size": 45, "batch_size": 8,
            "eval_batch_size": 16, "bridge_learning_rate": 3e-4, "ncm_learning_rate": 1e-5,
            "weight_decay": .01, "condition_dropout": .1, "gradient_clip_norm": 1.0,
            "amp": False, "capacity_accumulation": "full panel per optimizer update via microbatches of 8"},
        "checkpoint_interval_updates": 500,
        "checkpoint_policy": "Atomic full model/optimizer/RNG/order/cursor state every 500 updates and evaluation; selected and last retained.",
        "wandb": {"project": "Principled_BrainNCM", "group": "legacy56_contrastive_v1",
            "run_name": f"{experiment_id} contrastive predicted-MEG NCM {stage}",
            "run_id": f"{experiment_id.lower().replace('-', '')}-legacy56-contrastive-s82"},
        "artifact_root": str(project / "artifacts" / experiment_id),
        "source_revision": {"ncm": "c70274273f489abc73832b2b98584a8483b6b203", "source_hashes": "parents"},
        "test_lock_state": "LOCKED_UNAVAILABLE", "prerequisites": prerequisites}
    atomic_json(destination, manifest)
    print(json.dumps(validate(destination), indent=2), flush=True)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--stage-index", type=int, choices=range(4), required=True)
    args = parser.parse_args()
    register(args.project_root.resolve(), args.inventory.resolve(), args.stage_index)
