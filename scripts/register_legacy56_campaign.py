#!/usr/bin/env python3
"""Register immutable full-corpus legacy56 exports and staged adaptation arms."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from register_capacity import parent
from audit_legacy56_corpus import atomic_json


def register(project, inventory, phase, arm=None, stage_index=None):
    if phase == "export":
        experiment_id, stage = "NCM-020", "0-legacy56-export"
        audit_path = inventory / "audit.json"
    else:
        offset = {"bridge": 21, "transformer": 25, "full_stack": 29}[arm]
        experiment_id = f"NCM-{offset + stage_index:03d}"
        stage = ["1-legacy56", "2a-legacy56", "2b-legacy56", "3-pilot-legacy56"][stage_index]
        audit_path = project / "artifacts/NCM-020/audit.json"
    destination = project / "experiment-manifests" / f"{experiment_id}.json"
    if destination.exists():
        raise FileExistsError(f"refusing to rewrite {destination}")
    audit = json.loads(audit_path.read_text())
    if audit["status"] != "passed" or audit["excluded_recordings_opened"]:
        raise ValueError("source audit did not pass")
    parents = {"split_audit": parent(audit_path), "policy": parent(project / "brainncm/legacy56_policy.py"),
               "strict_metric": parent(project / "brainncm/strict_content_words.py"),
               "validator": parent(project / "scripts/validate_experiment.py"),
               "registration": parent(project / "scripts/register_legacy56_campaign.py"),
               "queue_workflow": parent(project / "scripts/queue_legacy56_campaign.py"),
               "launcher_template": parent(project / "submit-jobs/legacy56_gate.template"),
               "scientific_contract": parent(project / "experiment-manifests/legacy56_full_corpus_v1.contract.md")}
    checkpoint = Path("/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM/wandb/56xy56zr/checkpoints/ctrl_nohard_seed49-epoch=152-val_loss=15.24.ckpt")
    source = Path("/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM")
    prereq = {}
    if phase == "export":
        parents.update({"checkpoint": parent(checkpoint), "exporter": parent(project / "scripts/export_legacy56_training.py")})
        # Bind the future arm implementation before starting corpus inference.
        for name in ("train_legacy56_campaign.py", "audit_legacy56_corpus.py", "train_capacity.py",
                     "train_validation_pilot.py", "train_legacy_full_ncm_pipeline.py"):
            parents[name] = parent(project / "scripts" / name)
        for name in ("soft_prefix.py", "generation_diagnostics.py"):
            parents[name] = parent(project / "brainncm" / name)
        for name in ("rows.json", "recordings.json", "normalization.json"):
            parents[name] = parent(inventory / name)
        for name in ("semantic_decoder.py", "brainmagick/brain_model.py", "brainmagick/conformer.py", "augmentation.py", "losses.py", "contrastive.py", "evaluating_model.py"):
            if (source / name).is_file():
                parents[f"encoder_{name.replace('/', '_')}"] = parent(source / name)
        budget = {"complete_recordings": audit["recordings"], "complete_rows": audit["inventory_rows"],
                  "resume_unit": "completed recording with manifest-bound chunk", "no_generation": True}
        trainable = []
        frozen = ["all 56xy56zr epoch-152 weights and buffers in eval mode"]
        principal = "Export all original Sherlock1-8 training recordings, excluding Sherlock1 sessions 11/12, with the frozen retained 56x encoder."
    else:
        if not audit.get("export_complete"):
            raise ValueError("full export is incomplete")
        for name in ("train_legacy56_campaign.py", "train_capacity.py", "train_validation_pilot.py", "train_legacy_full_ncm_pipeline.py"):
            parents[name] = parent(project / "scripts" / name)
        parents["prefix"] = parent(project / "brainncm/soft_prefix.py")
        parents["secondary_metrics"] = parent(project / "brainncm/generation_diagnostics.py")
        parents["predicted_pack"] = parent(project / "artifacts/NCM-020/predicted_ada_matched.npz")
        parents["export_manifest"] = parent(project / "experiment-manifests/NCM-020.json")
        xsum = project / "artifacts/xsum"
        parents["xsum_manifest"] = parent(xsum / "manifest.json")
        for name in json.loads((xsum / "manifest.json").read_text())["files"]:
            parents[f"xsum_{name.replace('/', '_')}"] = parent(xsum / name)
        for name in ("models/next_concept.py", "models/vqvae.py", "models/quant.py"):
            parents[f"ncm_{name.replace('/', '_')}"] = parent(project / "vendor/ncm" / name)
        prereq["export"] = {"required": True, "marker": str(project / "artifacts/NCM-020/PASSED.json"), "allowed_status": ["PASSED"]}
        if stage_index > 0:
            previous = f"NCM-{offset + stage_index - 1:03d}"
            prereq["previous_gate"] = {"required": True, "marker": str(project / "artifacts" / previous / "PASSED.json"),
                                      "allowed_status": ["SMOKE_PASSED" if stage_index == 1 else "PASSED_FITTED"]}
            # Hash all earlier gate evidence; an affected gate cannot be silently skipped.
            for i in range(stage_index):
                run_id = f"NCM-{offset+i:03d}"
                parents[f"gate_{run_id}"] = parent(project / "artifacts" / run_id / "PASSED.json")
                parents[f"manifest_{run_id}"] = parent(project / "experiment-manifests" / f"{run_id}.json")
        updates = [2, 5000, 10000, None][stage_index]
        if updates is not None:
            budget = {"optimizer_updates": updates, "early_stopping": False,
                      "evaluation_updates": sorted({i for i in [1, 2, 10, 50, 100, 250, 500, 1000, 2000, 3000, 4000, updates] if i <= updates})}
        else:
            budget = {"minimum_epochs": 30, "maximum_epochs": 60,
                      "evaluation_every_completed_epoch": True, "saturation_window": 5,
                      "margin_improvement": .002, "relative_code_loss_improvement": .001,
                      "unsaturated_at_60": "INCOMPLETE"}
        trainable = ["all ADASoftPrefix parameters"]
        frozen = ["56xy56zr MEG encoder", "GPT-2 pre-tokenizer"]
        if arm in ("transformer", "full_stack"):
            trainable.append("all NCM next-concept transformer parameters")
        else:
            frozen.append("NCM next-concept transformer")
        if arm == "full_stack":
            trainable.extend(["VQ-VAE encoder and decoder", "VQ residual sampling modules", "codebooks through EMA updates"])
        else:
            frozen.append("entire VQ text autoencoder and codebooks")
        principal = {"bridge": "Train a fresh bridge with released XSum NCM and VQ text model frozen.",
                     "transformer": "Unfreeze the NCM transformer relative to bridge-only; keep the VQ text model frozen.",
                     "full_stack": "Adapt the VQ text model and EMA codebooks relative to bridge-plus-transformer."}[arm]
    if stage.startswith("2a"):
        gate = {"matched_strict_f1_min": .80, "worst_control_margin_min": .50}
    elif stage.startswith("2b"):
        gate = {"matched_strict_f1_min": .50, "worst_control_margin_min": .25}
    else:
        gate = {"formal_stage3_pass": False, "diagnostic_only": True,
                "point_signal": {"matched_strict_f1_min": .05, "worst_control_margin_min": .02, "positive_recording_majority": True}}
    data = {"train_rows": audit["train_rows"], "validation_rows": audit["validation_rows"],
            "test_path": None, "split_audit_path": str(audit_path),
            "grouping": "complete recording; one seed-82 SHA-selected development recording per book",
            "prediction_provenance": "legacy_encoder_in_sample_training_recordings",
            "excluded_sherlock1_sessions": [11, 12], "excluded_sessions_access": "closed in this campaign; historically exposed, no untouched claim",
            "rows_fingerprint": audit["files"]["rows.json"],
            "eligibility": "GPT-2 tokens including EOS <=48; all full-corpus predictions retained separately",
            "text_overlap_policy": audit["text_overlap_policy"]}
    if phase != "export":
        data["predicted_pack"] = str(project / "artifacts/NCM-020/predicted_ada_matched.npz")
        if stage_index < 3:
            capacity = 32 if stage_index == 2 else 4
            path = inventory / f"capacity{capacity}_source_rows.npy"
            data["capacity_rows_path"] = str(path)
            parents["capacity_rows"] = parent(path)
    manifest = {"schema": "brainncm_experiment_v1", "campaign": "legacy56_full_corpus_v1",
        "experiment_id": experiment_id, "stage": stage, "status": "PLANNED",
        "question": "Can direct MEG-predicted ADA from the original 56x corpus support readable, row-specific NCM text beyond every registered control?",
        "baseline": "Released XSum tokenizer/generator pair, fresh bridge each stage; no NCM-019 or 11k fitted weights reused.",
        "principal_change": principal, "representation_source": "56xy56zr epoch152 MEG-predicted ADA only",
        "no_exact_generation": True, "evidence_label": "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
        "text_exposure_policy": "Training text supplies teacher-forced code/reconstruction labels. Development targets are scorer-only. No target ADA is exported or passed to generation.",
        "parents": parents, "trainable_parameters": trainable, "frozen_parameters": frozen,
        "data": data, "controls": ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"],
        "primary_metric": {"name": "core_lexical_v1 row-macro strict content-word F1", "margin": "matched minus max of every registered control", "metric_sha256": parents["strict_metric"]["sha256"]},
        "selection_rule": "Greatest worst-control margin, then matched strict F1, then earliest completed cursor; no fitted weights carried between stages.",
        "success_gate": gate, "completion_gate": budget,
        "seeds": {"parameter_seed": 82, "permutation_seed": 82, "decoding": "greedy, CFG off"},
        "optimizer": {"name": "AdamW", "inference_batch_size": 45, "batch_size": 8, "eval_batch_size": 16,
                      "bridge_learning_rate": 3e-4, "ncm_learning_rate": 1e-5, "vqvae_learning_rate": 1e-6,
                      "weight_decay": .01, "condition_dropout": .1, "gradient_clip_norm": 1., "amp": False,
                      "capacity_accumulation": "full panel per optimizer update via microbatches of 8"},
        "wandb": {"project": "Principled_BrainNCM", "group": "legacy56_full_corpus_v1",
                  "run_name": f"{experiment_id} legacy56 {arm or 'prediction-export'} {stage}",
                  "run_id": f"{experiment_id.lower().replace('-', '')}-legacy56-s82"},
        "artifact_root": str(project / "artifacts" / experiment_id),
        "checkpoint_policy": "Atomic full model/optimizer/RNG/sampler resume every 100 updates and every evaluation; selected and last states retained; no warm starts.",
        "source_revision": {"ncm": "c70274273f489abc73832b2b98584a8483b6b203", "source_hashes": "parents"},
        "test_lock_state": "LOCKED_UNAVAILABLE", "prerequisites": prereq}
    if phase != "export":
        manifest["adaptation"] = {"mode": arm}
    atomic_json(destination, manifest)
    print(destination, flush=True)
    return destination


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--phase", choices=["export", "arm"], required=True)
    p.add_argument("--arm", choices=["bridge", "transformer", "full_stack"])
    p.add_argument("--stage-index", type=int, choices=range(4))
    a = p.parse_args()
    register(a.project_root.resolve(), a.inventory.resolve(), a.phase, a.arm, a.stage_index)
