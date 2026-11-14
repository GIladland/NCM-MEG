#!/usr/bin/env python3
"""Freeze NCM-247--250 after the complete clean-T5 implementation is present."""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/data/engs-pnpl/glandau/BrainNCM"


def read(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text())


def sha(relative: str | Path) -> str:
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def save(relative: str, value: dict) -> None:
    path = ROOT / relative
    if path.exists():
        raise FileExistsError("immutable registration exists: " + str(path))
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    ids = ["NCM-247", "NCM-248", "NCM-249", "NCM-250"]
    if any((ROOT / "experiment-manifests" / f"{experiment}.json").exists() for experiment in ids):
        raise FileExistsError("clean T5 lineage already registered")
    contract = read("experiment-manifests/clean_t5_control_v1.contract.json")
    base = read("experiment-manifests/NCM-192.json")
    old_t5 = read("experiment-manifests/NCM-035.json")
    ready = read("artifacts/NCM-188/READY.json")
    audit = read("artifacts/NCM-188/audit.json")
    if ready["status"] != "PASSED" or audit["final_test_opened"]:
        raise ValueError("NCM-188 data contract failed")
    sources = [
        "scripts/train_clean_t5.py", "scripts/validate_clean_t5.py",
        "scripts/dispatch_clean_t5.py", "scripts/register_clean_t5.py",
        "scripts/train_dataset_indicator.py", "scripts/train_capacity.py",
        "scripts/train_validation_pilot.py", "scripts/audit_legacy56_corpus.py",
        "brainncm/t5_prefix.py", "brainncm/t5_collapse.py",
        "brainncm/content_word_auxiliary.py", "brainncm/checkpoint_io.py",
        "brainncm/strict_content_words.py", "brainncm/generation_diagnostics.py",
        "brainncm/collapse_diagnostics.py", "brainncm/wandb_validation_contract.py",
        "submit-jobs/clean_t5.sbatch", "experiment-manifests/clean_t5_control_v1.contract.json",
        "experiment-manifests/NCM-188.json", "tests/test_t5_collapse.py",
    ]
    source_hashes = {relative: sha(relative) for relative in sources}
    parent_names = [
        "conformer_source", "raw_asset_audit", "raw_metadata", "raw_signals_manifest",
        "raw_train_indices", "raw_validation_indices", "normalization_preparation_source",
    ]
    parents = {name: copy.deepcopy(base["parents"][name]) for name in parent_names}
    for name, record in base["parents"].items():
        if name.startswith("audit188_"):
            parents[name] = copy.deepcopy(record)
    for name, record in old_t5["parents"].items():
        if name.startswith("t5_") and name != "t5_prefix":
            parents["released_" + name] = copy.deepcopy(record)
    parents["duration_control"] = copy.deepcopy(base["parents"]["duration_control"])
    optimizer = copy.deepcopy(base["optimizer"])
    optimizer["t5_learning_rate"] = optimizer.pop("ncm_learning_rate")
    optimizer["microbatch_size"] = 8
    registration_time = datetime.datetime.now(datetime.timezone.utc).isoformat()
    stages = ["1-clean-t5-smoke", "2a-clean-t5-capacity4", "2b-clean-t5-capacity32", "3-clean-t5-fixed60k"]
    budgets = [2, 5000, 10000, 60000]
    for index, experiment in enumerate(ids):
        phase = ["smoke", "capacity4", "capacity32", "full"][index]
        predecessor = "NCM-188" if index == 0 else ids[index - 1]
        marker_name = ["READY.json", "SMOKE_PASSED.json", "PASSED_FITTED.json", "PASSED_FITTED.json"][index]
        required_status = ["PASSED", "SMOKE_PASSED", "PASSED_FITTED", "PASSED_FITTED"][index]
        wandb = {"entry_role": "disabled", "phase": phase, "schema": "validation400_simple_v1",
                 "reason": "Independent technical/fitted gate; no W&B trajectory entry."}
        if index == 3:
            wandb = {
                "entry_role": "shared_experiment_run", "entity": "giladland-university-of-oxford",
                "project": "Principled_BrainNCM", "group": "ncm095-unified-validation-trajectories",
                "experiment_key": "ncm250-clean-t5-control-s82", "run_id": "ncm250-clean-t5-control-s82",
                "run_name": "Sherlock | clean T5 decoder control | seed82",
                "schema": "validation400_simple_v1", "phase": "full",
                "resume": "allow_exact_identity_only", "trajectory_panel": "validation400",
                "trajectory_frequency": "every_complete_epoch",
            }
        manifest = {
            "schema": "brainncm_experiment_v1", "experiment_id": experiment,
            "campaign": "clean_t5_control_v1", "status": "REGISTERED",
            "registration_date": registration_time, "user_authorization": contract["authorization"],
            "stage": stages[index], "scientific_question": contract["scientific_question"],
            "principal_change": contract["principal_change"], "baseline": "NCM-192 clean strict-word recipe",
            "sources": source_hashes, "parents": copy.deepcopy(parents),
            "data": {
                "assets": base["data"]["assets"], "selection_root": REMOTE + "/artifacts/NCM-188",
                "vocabulary_path": REMOTE + "/artifacts/NCM-188/vocabulary.json",
                "train_rows": audit["train_rows"], "validation_rows": 400, "moth_rows": 0,
                "normalization_source": "105 original training recordings only",
                "text_overlap_audit": base["data"]["text_overlap_audit"], "final_test_path": None,
            },
            "initialization": contract["initialization"],
            "model": {"name": "t5-small", "revision": contract["initialization"]["t5"].split("revision ")[1].split(";")[0],
                      "model_dim": 512, "prefix_tokens": 16, "maximum_target_tokens": 128,
                      "maximum_generation_tokens": 128, "decoding": "greedy_one_beam_no_target_length"},
            "objective": {"teacher_forced_t5_weight": 1.0, "semantic_cosine_weight": 3.0,
                          "semantic_contrastive_weight": 2.0, "strict_word_weight": 0.2,
                          "strict_word_head_generation_access": False},
            "optimizer": {**optimizer, "batch_size": [4, 4, 32, 8][index],
                          "microbatch_size": min(8, [4, 4, 32, 8][index])},
            "seeds": {**base["seeds"], "decoding": "greedy_one_beam_no_target_length"},
            "controls": contract["controls"],
            "trainable_parameters": ["fresh conformer", "fresh ADAT5Prefix bridge", "released T5-small encoder-decoder", "training-only strict-word head"],
            "frozen_parameters": [],
            "completion_gate": {"optimizer_updates": budgets[index], "early_stopping": False,
                                "evaluation_updates": [[2], list(range(500, 5001, 500)), list(range(500, 10001, 500)), []][index]},
            "success_gate": ({"matched_strict_f1_min": [0.8, 0.5][index - 1],
                              "worst_control_margin_min": [0.5, 0.25][index - 1]} if index in {1, 2} else {"diagnostic_only": True}),
            "primary_metric": contract["primary_metric"], "collapse_priority": contract["collapse_priority"],
            "selection_rule": "Fixed registered endpoint; preserve all epochs, controls, failures, and sentence-collapse outputs; no outcome-dependent stopping.",
            "checkpoint_interval_updates": 250,
            "scheduler_segments": {"segment_end_updates": list(range(5000, 60001, 5000)) if index == 3 else [],
                                   "qos": "standard", "max_campaign_gpus": 4},
            "runtime_prerequisite": {"marker": REMOTE + f"/artifacts/{predecessor}/{marker_name}",
                                     "experiment_id": predecessor, "allowed_status": [required_status]},
            "artifact_root": REMOTE + f"/artifacts/{experiment}", "wandb": wandb,
            "no_exact_generation": True, "teacher_forced_labels_are_generation_inputs": False,
            "test_lock_state": "LOCKED_UNAVAILABLE", "final_test_opened": False,
            "evidence_label": "ADAPTATION_DISJOINT_DEVELOPMENT_EXPOSED_PUBLIC_T5_PRETRAINING_UNKNOWN",
        }
        save(f"experiment-manifests/{experiment}.json", manifest)
    print("REGISTERED NCM-247--250; no job launched; final test closed")


if __name__ == "__main__":
    main()
