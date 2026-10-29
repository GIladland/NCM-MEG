#!/usr/bin/env python3
"""Register the fixed epoch 1/5/10/15 Sherlock1 sessions 11/12 evaluation."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_legacy56_corpus import atomic_json, sha256
from validate_legacy56_sherlock12 import validate

REMOTE = Path("/data/engs-pnpl/glandau/BrainNCM")


def remote_parent(path: Path, digest: str) -> dict[str, object]:
    return {"path": str(path), "sha256": digest, "required_now": False, "required_on_cluster": True}


def project_parent(relative: str) -> dict[str, object]:
    return remote_parent(REMOTE / relative, sha256(ROOT / relative))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel_sha", "panel_audit_sha", "panel_marker_sha", "epoch1_sha", "epoch5_sha", "epoch10_sha", "epoch15_sha"):
        parser.add_argument(f"--{name.replace('_', '-')}", required=True)
    args = parser.parse_args()
    destination = ROOT / "experiment-manifests/NCM-044.json"
    if destination.exists() or (ROOT / "artifacts/NCM-044").exists():
        raise FileExistsError("NCM-044 already exists")
    ncm033 = json.loads((ROOT / "experiment-manifests/NCM-033.json").read_text())
    ncm034 = json.loads((ROOT / "experiment-manifests/NCM-034.json").read_text())
    source_sha = {1: sha256(ROOT / "experiment-manifests/NCM-033.json"),
                  5: sha256(ROOT / "experiment-manifests/NCM-034.json"),
                  10: sha256(ROOT / "experiment-manifests/NCM-034.json"),
                  15: sha256(ROOT / "experiment-manifests/NCM-034.json")}
    checkpoint_paths = {1: REMOTE / "artifacts/NCM-033/best.pt",
                        5: REMOTE / "artifacts/NCM-034/epoch_005.pt",
                        10: REMOTE / "artifacts/NCM-034/epoch_010.pt",
                        15: REMOTE / "artifacts/NCM-034/epoch_015.pt"}
    checkpoint_hashes = {1: args.epoch1_sha, 5: args.epoch5_sha, 10: args.epoch10_sha, 15: args.epoch15_sha}
    checkpoints = {str(epoch): {"path": str(checkpoint_paths[epoch]), "sha256": checkpoint_hashes[epoch],
                                "source_manifest_sha256": source_sha[epoch]} for epoch in (1, 5, 10, 15)}
    parents = {
        "scientific_contract": project_parent("experiment-manifests/legacy56_sherlock12_fixed_eval_v1.contract.md"),
        "evaluator": project_parent("scripts/evaluate_legacy56_sherlock12.py"),
        "validator": project_parent("scripts/validate_legacy56_sherlock12.py"),
        "registration": project_parent("scripts/register_legacy56_sherlock12_eval.py"),
        "launcher": project_parent("submit-jobs/evaluate_ncm044_sherlock12.sbatch"),
        "strict_metric": project_parent("brainncm/strict_content_words.py"),
        "collapse_diagnostics": project_parent("brainncm/collapse_diagnostics.py"),
        "secondary_metrics": project_parent("brainncm/generation_diagnostics.py"),
        "soft_prefix": project_parent("brainncm/soft_prefix.py"),
        "train_capacity": project_parent("scripts/train_capacity.py"),
        "train_validation_evaluator": project_parent("scripts/train_validation_pilot.py"),
        "panel_manifest": project_parent("experiment-manifests/NCM-043.json"),
        "panel": remote_parent(REMOTE / "artifacts/NCM-043/predicted_ada_matched.npz", args.panel_sha),
        "panel_audit": remote_parent(REMOTE / "artifacts/NCM-043/audit.json", args.panel_audit_sha),
        "panel_marker": remote_parent(REMOTE / "artifacts/NCM-043/PASSED.json", args.panel_marker_sha),
        "training_pack": remote_parent(Path(ncm034["parents"]["predicted_pack"]["path"]),
                                       ncm034["parents"]["predicted_pack"]["sha256"]),
        "ncm033_manifest": project_parent("experiment-manifests/NCM-033.json"),
        "ncm034_manifest": project_parent("experiment-manifests/NCM-034.json"),
    }
    for name, record in ncm034["parents"].items():
        if name.startswith("xsum_"):
            parents[name] = remote_parent(Path(record["path"]), record["sha256"])
    for epoch, record in checkpoints.items():
        parents[f"epoch_{int(epoch):03d}_checkpoint"] = remote_parent(Path(record["path"]), record["sha256"])
    manifest = {
        "schema": "brainncm_experiment_v1",
        "experiment_id": "NCM-044",
        "campaign": "legacy56_sherlock12_fixed_eval_v1",
        "stage": "historical-sherlock12-fixed-eval",
        "status": "PLANNED",
        "question": "Across fixed epochs 1, 5, 10, and 15, do current NCM generations from encoder-unseen sessions 11/12 improve in content and collapse without exceeding registered controls?",
        "baseline": "The same current NCM-033/034 lineage; all checkpoints and both sessions are fixed before evaluation.",
        "principal_change": "Evaluate four frozen training epochs on the corrected 425-row sessions 11/12 predicted-MEG panel.",
        "representation_source": "Frozen 56xy56zr epoch-152 MEG-predicted ADA on Sherlock1 sessions 11/12 only.",
        "no_exact_generation": True,
        "text_exposure_policy": "Panel target text is used only for scoring and target-code teacher-forced loss; generation inputs are predicted ADA or registered controls.",
        "parents": parents,
        "checkpoints": checkpoints,
        "trainable_parameters": [],
        "frozen_parameters": ["NCM bridge", "next-concept transformer", "VQ-VAE", "56xy56zr predictions"],
        "data": {"train_rows": 32602, "validation_rows": 425,
                 "panel_path": str(REMOTE / "artifacts/NCM-043/predicted_ada_matched.npz"),
                 "training_pack": ncm034["data"]["predicted_pack"],
                 "split_audit_path": str(REMOTE / "artifacts/NCM-043/audit.json"), "test_path": None,
                 "session_rows": {"11": 217, "12": 208},
                 "prediction_provenance": "encoder_unseen_historically_exposed",
                 "training_exclusion": "NCM-033/034 training pack contains no Sherlock1 session 11 or 12 rows",
                 "grouping": "within Sherlock1 session", "text_overlap_report": "all rows and exact-training-text-disjoint subset"},
        "controls": ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"],
        "primary_metric": {"name": "core_lexical_v1 row-macro strict content-word F1",
                           "margin": "matched minus maximum registered control", "metric_sha256": parents["strict_metric"]["sha256"]},
        "selection_rule": "No selection; report all fixed checkpoints in epoch order.",
        "success_gate": {"diagnostic_only": True, "formal_held_meg_claim": False, "threshold": None},
        "completion_gate": {"checkpoint_epochs": [1, 5, 10, 15], "panel_rows": 425},
        "seeds": {"parameter_seed": 82, "permutation_seed": 82, "bootstrap_seed": 82, "decoding": "greedy, CFG off"},
        "optimizer": {"name": None, "eval_batch_size": 16, "reason": "frozen checkpoint evaluation"},
        "wandb": {"project": "Principled_BrainNCM", "group": "legacy56_sherlock12_fixed_eval_v1",
                  "run_name": "NCM-044 fixed epochs 1 5 10 15 on Sherlock1 sessions 11 12",
                  "run_id": "ncm044-sherlock12-e1-e15-s82"},
        "artifact_root": str(REMOTE / "artifacts/NCM-044"),
        "test_lock_state": "OPENED_HISTORICAL_DIAGNOSTIC",
        "evidence_label": "ENCODER_UNSEEN_HISTORICALLY_EXPOSED_DIAGNOSTIC",
        "prerequisites": {},
        "user_override": {"date": "2026-10-27", "request": "ok, so let's see the results on sherlock1 sessions 11/12 from epoch 1 to 15 please",
                          "scope": "Fixed epochs 1,5,10,15; no training, tuning, selection, or untouched-test claim."},
    }
    atomic_json(destination, manifest)
    print(json.dumps(validate(destination, ROOT / "submit-jobs/evaluate_ncm044_sherlock12.sbatch"), indent=2), flush=True)


if __name__ == "__main__":
    main()
