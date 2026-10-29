#!/usr/bin/env python3
"""Register the authorized post-hoc epoch-20 Sherlock1 sessions 11/12 diagnostic."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_legacy56_corpus import atomic_json, sha256
from validate_legacy56_sherlock12_epoch20 import validate

REMOTE = Path("/data/engs-pnpl/glandau/BrainNCM")


def remote_parent(path: Path, digest: str) -> dict[str, object]:
    return {"path": str(path), "sha256": digest, "required_now": False, "required_on_cluster": True}


def project_parent(relative: str) -> dict[str, object]:
    return remote_parent(REMOTE / relative, sha256(ROOT / relative))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel_sha", "panel_audit_sha", "panel_marker_sha", "epoch20_sha", "prior_result_sha"):
        parser.add_argument(f"--{name.replace('_', '-')}", required=True)
    args = parser.parse_args()
    destination = ROOT / "experiment-manifests/NCM-045.json"
    if destination.exists() or (ROOT / "artifacts/NCM-045").exists():
        raise FileExistsError("NCM-045 already exists")

    ncm034 = json.loads((ROOT / "experiment-manifests/NCM-034.json").read_text())
    source_manifest_sha = sha256(ROOT / "experiment-manifests/NCM-034.json")
    checkpoint_path = REMOTE / "artifacts/NCM-034/epoch_020.pt"
    checkpoint = {"path": str(checkpoint_path), "sha256": args.epoch20_sha,
                  "source_manifest_sha256": source_manifest_sha}
    parents = {
        "scientific_contract": project_parent("experiment-manifests/legacy56_sherlock12_epoch20_posthoc_v1.contract.md"),
        "evaluator": project_parent("scripts/evaluate_legacy56_sherlock12_epoch20.py"),
        "validator": project_parent("scripts/validate_legacy56_sherlock12_epoch20.py"),
        "registration": project_parent("scripts/register_legacy56_sherlock12_epoch20.py"),
        "launcher": project_parent("submit-jobs/evaluate_ncm045_sherlock12_epoch20.sbatch"),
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
        "ncm034_manifest": project_parent("experiment-manifests/NCM-034.json"),
        "epoch_020_checkpoint": remote_parent(checkpoint_path, args.epoch20_sha),
        "prior_opened_panel_result": remote_parent(REMOTE / "artifacts/NCM-044/result.json", args.prior_result_sha),
    }
    for name, record in ncm034["parents"].items():
        if name.startswith("xsum_"):
            parents[name] = remote_parent(Path(record["path"]), record["sha256"])

    manifest = {
        "schema": "brainncm_experiment_v1",
        "experiment_id": "NCM-045",
        "campaign": "legacy56_sherlock12_epoch20_posthoc_v1",
        "stage": "historical-sherlock12-posthoc-epoch20",
        "status": "PLANNED",
        "question": "At the already trained epoch-20 checkpoint, what are content and collapse outcomes on Sherlock1 sessions 11/12?",
        "baseline": "NCM-044 fixed epochs 1/5/10/15 on the identical 425-row panel; epoch 10 had the highest previously observed matched F1.",
        "principal_change": "Evaluate only the pre-existing NCM-034 epoch-20 checkpoint on the already opened sessions 11/12 panel.",
        "representation_source": "Frozen 56xy56zr epoch-152 MEG-predicted ADA on Sherlock1 sessions 11/12 only.",
        "no_exact_generation": True,
        "text_exposure_policy": "Panel target text is used only for scoring and target-code teacher-forced loss; generation inputs are predicted ADA or registered controls.",
        "parents": parents,
        "checkpoints": {"20": checkpoint},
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
        "selection_rule": "Evaluate and report only the user-requested pre-existing epoch-20 checkpoint; no selection or tuning.",
        "success_gate": {"diagnostic_only": True, "formal_held_meg_claim": False, "threshold": None},
        "completion_gate": {"checkpoint_epochs": [20], "panel_rows": 425},
        "seeds": {"parameter_seed": 82, "permutation_seed": 82, "bootstrap_seed": 82, "decoding": "greedy, CFG off"},
        "optimizer": {"name": None, "eval_batch_size": 16, "reason": "frozen checkpoint evaluation"},
        "wandb": {"project": "Principled_BrainNCM", "group": "legacy56_sherlock12_epoch20_posthoc_v1",
                  "run_name": "NCM-045 post-hoc epoch 20 on Sherlock1 sessions 11 12",
                  "run_id": "ncm045-sherlock12-e20-posthoc-s82"},
        "artifact_root": str(REMOTE / "artifacts/NCM-045"),
        "test_lock_state": "REOPENED_HISTORICAL_DIAGNOSTIC_POSTHOC",
        "evidence_label": "ENCODER_UNSEEN_HISTORICALLY_EXPOSED_POSTHOC_DIAGNOSTIC",
        "posthoc_after_prior_panel_results": True,
        "reporting_rule": "For legacy and 56x work, foreground sessions 11/12 held-out diagnostics with pooled, per-session, control, uncertainty, and collapse details.",
        "prerequisites": {},
        "user_override": {"date": "2026-10-27",
                          "request": "please give me sessions 11/12 to for epoch-20. and whenever we are doing legacy , such as 56x run , only heldout is 11/12, give me the deets thanks",
                          "scope": "One fixed post-hoc epoch-20 evaluation; no training, tuning, selection, or untouched-test claim."},
    }
    atomic_json(destination, manifest)
    print(json.dumps(validate(destination, ROOT / "submit-jobs/evaluate_ncm045_sherlock12_epoch20.sbatch"), indent=2), flush=True)


if __name__ == "__main__":
    main()
