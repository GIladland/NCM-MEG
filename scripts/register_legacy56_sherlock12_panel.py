#!/usr/bin/env python3
"""Register the corrected, user-authorized Sherlock1 sessions 11/12 panel."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_legacy56_corpus import atomic_json, sha256
from register_capacity import parent
from validate_legacy56_sherlock12 import validate

REMOTE = Path("/data/engs-pnpl/glandau")


def remote_parent(path: Path, digest: str) -> dict[str, object]:
    return {"path": str(path), "sha256": digest, "required_now": False, "required_on_cluster": True}


def project_parent(relative: str) -> dict[str, object]:
    return remote_parent(REMOTE / "BrainNCM" / relative, sha256(ROOT / relative))


def main() -> None:
    destination = ROOT / "experiment-manifests/NCM-043.json"
    if destination.exists() or (ROOT / "artifacts/NCM-043").exists():
        raise FileExistsError("NCM-043 already exists")
    old = json.loads((ROOT / "experiment-manifests/NCM-017.json").read_text())
    source_dir = REMOTE / "MEG2SEM/MEG2SEM/utils/models_evaluation/models_outputs/56xy56zr_ep152"
    event_dir = REMOTE / "MEG2SEM/LibriBrain/Sherlock1/derivatives/events"
    parents = {
        "scientific_contract": project_parent("experiment-manifests/legacy56_sherlock12_fixed_eval_v1.contract.md"),
        "panel_builder": project_parent("scripts/prepare_legacy56_sherlock12_panel.py"),
        "validator": project_parent("scripts/validate_legacy56_sherlock12.py"),
        "registration": project_parent("scripts/register_legacy56_sherlock12_panel.py"),
        "launcher": project_parent("submit-jobs/prepare_ncm043_sherlock12.sbatch"),
        "gpt2_tokenizer": remote_parent(
            REMOTE / "BrainNCM/artifacts/xsum/gpt2/tokenizer.json",
            old["parents"]["gpt2_tokenizer"]["sha256"],
        ),
        "strict_metric": project_parent("brainncm/strict_content_words.py"),
        "legacy_checkpoint": remote_parent(
            REMOTE / "MEG2SEM/MEG2SEM/wandb/56xy56zr/checkpoints/ctrl_nohard_seed49-epoch=152-val_loss=15.24.ckpt",
            "1709db9d807dfb522da5a8b40e4a0f61229ee3cc85431a80a6cc6b4f29fbf74e",
        ),
        "session11_events": remote_parent(
            event_dir / "sub-0_ses-11_task-Sherlock1_run-2_semantic_vectors.npz",
            "ee54297d2f0128845d289f3fdd51107fb9c38188706055f733c8d70452494f5f",
        ),
        "session12_events": remote_parent(
            event_dir / "sub-0_ses-12_task-Sherlock1_run-2_semantic_vectors.npz",
            "c2d70ff45a7867bc34385cfd8e6ab06d0e7986de58a90d575b24eb3d9c367497",
        ),
    }
    for part in range(10):
        record = old["parents"][f"semantic_vectors_{part}"]
        parents[f"semantic_vectors_{part}"] = remote_parent(source_dir / f"semantic_vectors_{part}.csv", record["sha256"])
    manifest = {
        "schema": "brainncm_experiment_v1",
        "experiment_id": "NCM-043",
        "campaign": "legacy56_sherlock12_fixed_eval_v1",
        "stage": "0-sherlock12-panel",
        "status": "PLANNED",
        "question": "Does the historical 425-row cache exactly represent Sherlock1 sessions 11/12 and provide a predicted-only fixed evaluation panel?",
        "baseline": "The preserved 56xy56zr epoch-152 prediction cache, previously mislabeled as session 11 only.",
        "principal_change": "Correct the immutable cached rows to 217 session-11 and 208 session-12 scorer rows by exact sentence membership.",
        "representation_source": "Frozen 56xy56zr epoch-152 MEG-predicted ADA on encoder-unseen Sherlock1 sessions 11/12.",
        "no_exact_generation": True,
        "text_exposure_policy": "Target sentences are scorer labels only. Cached target ADA is never parsed or exported.",
        "parents": parents,
        "trainable_parameters": [],
        "frozen_parameters": ["56xy56zr epoch-152 encoder and all cached predictions"],
        "data": {
            "train_rows": 0,
            "validation_rows": 425,
            "session_rows": {"11": 217, "12": 208},
            "split_audit_path": str(REMOTE / "BrainNCM/artifacts/NCM-043/audit.json"),
            "test_path": None,
            "prediction_provenance": "encoder_unseen_historically_exposed",
            "grouping": "Sherlock1 session",
            "length_policy": "GPT-2 tokens including EOS <=48; no truncation",
        },
        "controls": ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"],
        "primary_metric": {"name": "asset integrity", "future_generation_metric": "core_lexical_v1 row-macro strict content-word F1"},
        "selection_rule": "No selection; deterministic source-to-session correction.",
        "success_gate": {"exact_425_row_multiset": True, "target_ada_absent": True},
        "completion_gate": {"rows": 425, "session_rows": {"11": 217, "12": 208}},
        "seeds": {"parameter_seed": None, "permutation_seed": 82, "decoding": "greedy"},
        "optimizer": {"name": None, "reason": "deterministic asset preparation"},
        "wandb": {"project": "Principled_BrainNCM", "group": "legacy56_sherlock12_fixed_eval_v1",
                  "run_name": "NCM-043 corrected Sherlock1 sessions 11/12 panel",
                  "run_id": "ncm043-sherlock12-panel"},
        "artifact_root": str(REMOTE / "BrainNCM/artifacts/NCM-043"),
        "test_lock_state": "OPENED_HISTORICAL_DIAGNOSTIC",
        "evidence_label": "ENCODER_UNSEEN_HISTORICALLY_EXPOSED_DIAGNOSTIC",
        "prerequisites": {},
        "user_override": {"date": "2026-10-27", "request": "ok, so let's see the results on sherlock1 sessions 11/12 from epoch 1 to 15 please",
                          "scope": "Fixed epochs 1,5,10,15; no training, tuning, selection, or untouched-test claim."},
    }
    atomic_json(destination, manifest)
    checked = validate(destination, ROOT / "submit-jobs/prepare_ncm043_sherlock12.sbatch")
    print(json.dumps(checked, indent=2), flush=True)


if __name__ == "__main__":
    main()
