#!/usr/bin/env python3
"""Register NCM-251--256 before preparing or fitting the +2 s prefix arm."""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/data/engs-pnpl/glandau/BrainNCM"
BASE = "/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018"


def read(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text())


def sha(relative: str | Path) -> str:
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def save(relative: str, value: object) -> None:
    path = ROOT / relative
    if path.exists():
        raise FileExistsError("immutable registration exists: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    ids = [f"NCM-{number}" for number in range(251, 257)]
    if any((ROOT / f"experiment-manifests/{name}.json").exists() for name in ids):
        raise FileExistsError("prefix2s lineage already registered")
    ready = read("artifacts/NCM-188/READY.json")
    audit = read("artifacts/NCM-188/audit.json")
    if ready["status"] != "PASSED" or ready["manifest_sha256"] != sha("experiment-manifests/NCM-188.json"):
        raise ValueError("NCM-188 provenance audit failed")
    if audit["current_row_overlap"] or audit["current_recording_overlap"] or audit["remaining_exact_or_strong_text_overlap"]:
        raise ValueError("NCM-188 overlap remains")

    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    authorization = (
        "2026-11-09: user authorizes queueing the proposed best-model duration arm and adding it to the register."
    )
    direct = read("experiment-manifests/NCM-204.json")
    coarse = read("experiment-manifests/NCM-206.json")
    objective = copy.deepcopy(direct["objective"])
    initialization = copy.deepcopy(direct["initialization"])
    optimizer = copy.deepcopy(direct["optimizer"])
    optimizer["batch_size"] = 8
    contract = {
        "schema": "prefix2s_best_contract_v1",
        "registered_at_utc": now,
        "authorization": authorization,
        "experiments": ids,
        "scientific_question": "Does preserving the canonical sentence crop while adding exactly two causal pre-onset MEG seconds improve generated lexical uplift and whole-sentence uniqueness, especially on the frozen scorer-only persistent71 subgroup?",
        "principal_change": "Relative to the clean NCM-204 to NCM-206 recipe, change only the raw MEG window start by -2.0 seconds. Preserve the canonical end, labels, normalization, training recipe, controls, budgets and fixed twelve-candidate decoder.",
        "window": {
            "prefix_seconds": 2.0,
            "extra_tail_seconds": 0.0,
            "padded_seconds": 12.0,
            "canonical_end_unchanged": True,
        },
        "objective": objective,
        "initialization": initialization,
        "optimizer": optimizer,
        "controls": direct["controls"] + [direct["additional_control"]],
        "persistent71_role": "Frozen scorer-only subgroup from NCM-138; never training, weighting, calibration, retrieval, prompting or model selection.",
        "primary_metric": "Full400 generated strict content-word F1 relative to the strongest registered control; collapse is interpreted jointly and persistent71 is descriptive only.",
        "final_test_opened": False,
    }
    save("experiment-manifests/prefix2s_best_v1.contract.json", contract)

    common_source_paths = [
        "scripts/prepare_prefix2s_best.py", "scripts/run_prefix2s_best.py",
        "scripts/dispatch_prefix2s_best.py", "scripts/validate_prefix2s_best.py",
        "scripts/register_prefix2s_best.py", "scripts/submit_prefix2s_best.py",
        "scripts/evaluate_prefix2s_coarse.py",
        "scripts/evaluate_clean_coarse.py", "scripts/run_clean_direct.py",
        "scripts/train_content_word_auxiliary.py", "scripts/validate_no_meg_leak.py",
        "submit-jobs/prepare_prefix2s_best.sbatch", "submit-jobs/prefix2s_best.sbatch",
        "submit-jobs/prefix2s_coarse.sbatch", "experiment-manifests/prefix2s_best_v1.contract.json",
        "experiment-manifests/NCM-188.json", "experiment-manifests/NCM-204.json",
        "experiment-manifests/NCM-206.json",
    ]
    for relative in direct["sources"]:
        if (ROOT / relative).is_file() and relative not in common_source_paths:
            common_source_paths.append(relative)
    for relative in coarse["sources"]:
        if (ROOT / relative).is_file() and relative not in common_source_paths:
            common_source_paths.append(relative)
    sources = {relative: sha(relative) for relative in common_source_paths}

    base_files = {
        "audit.json": "44004812655eace435660a9c5740c71a60dd1e75ebc6adfe77483b149196ddcf",
        "signals.json": "f468cf391250d9b797505d0357c55b9c8f5d06423e87b2ea39fce2b4b7c9f8be",
        "metadata.npz": "ec857fb37236c60b1502fcd74ff9a571b85548432ec0fc13e81432ee811b9daa",
        "validation_indices.npy": "8532e9df02c862af231adac067f729dd4ec5c489ab0ec1972bb944e7d8581beb",
    }
    asset_parents = {
        "base_asset_audit": {"path": BASE + "/audit.json", "sha256": base_files["audit.json"]},
        "base_signals_manifest": {"path": BASE + "/signals.json", "sha256": base_files["signals.json"]},
        "base_metadata": {"path": BASE + "/metadata.npz", "sha256": base_files["metadata.npz"]},
        "base_validation_indices": {"path": BASE + "/validation_indices.npy", "sha256": base_files["validation_indices.npy"]},
        "audit188_ready": {"path": REMOTE + "/artifacts/NCM-188/READY.json", "sha256": sha("artifacts/NCM-188/READY.json")},
    }
    stage0 = {
        "schema": "brainncm_experiment_v1", "experiment_id": "NCM-251",
        "campaign": "prefix2s_best_v1", "status": "REGISTERED", "registration_date": now,
        "user_authorization": authorization, "stage": "0-prefix2s-asset-audit",
        "scientific_question": contract["scientific_question"],
        "principal_change": contract["principal_change"], "baseline": "Canonical clean NCM-204/NCM-206 MEG window.",
        "window": contract["window"], "sources": sources, "parents": asset_parents,
        "data": {"base_assets": BASE, "base_file_sha256": base_files,
                 "selection_root": REMOTE + "/artifacts/NCM-188", "train_rows": 11315,
                 "validation_rows": 400, "final_test_path": None},
        "controls": ["not applicable: provenance/window audit only"],
        "trainable_parameters": [], "frozen_parameters": [],
        "completion_gate": "Exact -2.0s start shift, unchanged end/rows/targets/normalization, zero clipping and zero canonical recording overlap.",
        "primary_metric": "Provenance and window eligibility only; no performance metric.",
        "artifact_root": REMOTE + "/artifacts/NCM-251", "no_exact_generation": True,
        "test_lock_state": "LOCKED_UNAVAILABLE", "final_test_opened": False,
        "wandb": {"entry_role": "disabled", "reason": "Asset audit only; no model fit or generation."},
        "evidence_label": "ADAPTATION_DISJOINT_DEVELOPMENT_EXPOSED_PUBLIC_PRETRAINING_UNKNOWN",
    }
    save("experiment-manifests/NCM-251.json", stage0)

    training_ids = ids[1:5]
    stages = ["1-prefix2s-smoke", "2a-prefix2s-capacity4", "2b-prefix2s-capacity32", "3-prefix2s-fixed60k"]
    budgets = [2, 5000, 10000, 60000]
    batches = [4, 4, 32, 8]
    predecessors = ["NCM-251", "NCM-252", "NCM-253", "NCM-254"]
    markers = ["assets/READY.json", "SMOKE_PASSED.json", "PASSED_FITTED.json", "PASSED_FITTED.json"]
    statuses = ["PASSED", "SMOKE_PASSED", "PASSED_FITTED", "PASSED_FITTED"]
    training_manifests = []
    for index, experiment in enumerate(training_ids):
        phase = ["smoke", "capacity4", "capacity32", "full"][index]
        parents = copy.deepcopy(direct["parents"])
        parents.update(asset_parents)
        wandb = {"entry_role": "disabled", "phase": phase, "schema": "validation400_simple_v1",
                 "reason": "Independent technical/fitted gate; no W&B trajectory entry."}
        if index == 3:
            wandb = {
                "entry_role": "shared_experiment_run", "entity": "giladland-university-of-oxford",
                "project": "Principled_BrainNCM", "group": "ncm095-unified-validation-trajectories",
                "experiment_key": "ncm255-prefix2s-direct-s82", "run_id": "ncm255-prefix2s-direct-s82",
                "run_name": "Sherlock | clean direct +2s causal prefix | seed82",
                "schema": "validation400_simple_v1", "phase": "full", "resume": "allow_exact_identity_only",
                "trajectory_panel": "validation400", "trajectory_frequency": "every_complete_epoch",
            }
        manifest = {
            "schema": "brainncm_experiment_v1", "experiment_id": experiment,
            "campaign": "prefix2s_best_v1", "status": "REGISTERED", "registration_date": now,
            "user_authorization": authorization, "stage": stages[index],
            "scientific_question": contract["scientific_question"], "principal_change": contract["principal_change"],
            "baseline": "NCM-204 clean direct training with NCM-206 fixed decoder policy at endpoint.",
            "window": contract["window"], "sources": sources, "parents": parents,
            "data": {"assets": REMOTE + "/artifacts/NCM-251/assets", "base_assets": BASE,
                     "selection_root": REMOTE + "/artifacts/NCM-188",
                     "vocabulary_path": REMOTE + "/artifacts/NCM-188/vocabulary.json",
                     "train_rows": 11315, "validation_rows": 400, "moth_rows": 0,
                     "normalization_source": "unchanged 105 original training recordings only",
                     "text_overlap_audit": direct["data"]["text_overlap_audit"], "final_test_path": None},
            "objective": objective, "initialization": initialization,
            "optimizer": {**optimizer, "batch_size": batches[index]}, "seeds": direct["seeds"],
            "controls": direct["controls"], "additional_control": direct["additional_control"],
            "trainable_parameters": copy.deepcopy(direct["trainable_parameters"]),
            "frozen_parameters": copy.deepcopy(direct["frozen_parameters"]),
            "completion_gate": {"optimizer_updates": budgets[index], "early_stopping": False,
                                "evaluation_updates": [[2], list(range(500, 5001, 500)), list(range(500, 10001, 500)), []][index]},
            "success_gate": ({"matched_strict_f1_min": [0.80, 0.50][index - 1],
                              "worst_control_margin_min": [0.50, 0.25][index - 1]}
                             if index in {1, 2} else {"diagnostic_only": True}),
            "primary_metric": contract["primary_metric"],
            "collapse_priority": "Lead with repeated sentences/counts, raw and case-whitespace normalized top1/top5/top10 shares and shared-row fraction; then uniques/effective modes. Judge jointly with strict/all-word uplift.",
            "selection_rule": "Fixed registered endpoint; preserve all epochs, controls and failures; persistent71 never selects or stops.",
            "checkpoint_interval_updates": 250,
            "scheduler_segments": {"segment_end_updates": list(range(5000, 60001, 5000)) if index == 3 else [],
                                   "qos": "standard", "max_campaign_gpus": 4},
            "runtime_prerequisite": {"marker": REMOTE + f"/artifacts/{predecessors[index]}/{markers[index]}",
                                     "experiment_id": predecessors[index], "allowed_status": [statuses[index]]},
            "artifact_root": REMOTE + f"/artifacts/{experiment}", "wandb": wandb,
            "no_exact_generation": True, "test_lock_state": "LOCKED_UNAVAILABLE", "final_test_opened": False,
            "evidence_label": "ADAPTATION_DISJOINT_DEVELOPMENT_EXPOSED_PUBLIC_PRETRAINING_UNKNOWN",
        }
        save(f"experiment-manifests/{experiment}.json", manifest)
        training_manifests.append(manifest)

    parent_manifest_hash = sha("experiment-manifests/NCM-255.json")
    decoder = copy.deepcopy(coarse)
    decoder.update({
        "experiment_id": "NCM-256", "campaign": "prefix2s_best_v1", "status": "REGISTERED",
        "registration_date": now, "user_authorization": authorization,
        "scientific_question": contract["scientific_question"],
        "principal_change": contract["principal_change"],
        "baseline": "NCM-206 fixed twelve-candidate decoder on NCM-204/u60000.",
        "sources": sources, "parents": {**copy.deepcopy(coarse["parents"]), **asset_parents},
        "data": copy.deepcopy(training_manifests[-1]["data"]),
        "parent_snapshot": {
            "experiment_id": "NCM-255", "manifest_sha256": parent_manifest_hash, "update": 60000,
            "checkpoint": REMOTE + "/artifacts/NCM-255/resume.pt",
            "checkpoint_sha256": "DEFERRED_REQUIRED_RUNTIME_SEAL",
            "result": REMOTE + "/artifacts/NCM-255/result.json",
            "native_panel": REMOTE + "/artifacts/NCM-255/held_full_400.json",
        },
        "persistent71": {
            "role": contract["persistent71_role"],
            "audit_path": REMOTE + "/artifacts/NCM-138/result.json",
            "audit_sha256": sha("artifacts/NCM-138/result.json"), "rows": 71,
        },
        "runtime_prerequisite": {"marker": REMOTE + "/artifacts/NCM-255/result.json",
                                 "experiment_id": "NCM-255", "allowed_status": ["COMPLETED_HISTORICAL_DIAGNOSTIC"]},
        "artifact_root": REMOTE + "/artifacts/NCM-256",
        "selection_rule": "Fixed NCM-255/u60000 parent and unchanged NCM-206 proposal/ranking policy; persistent71 scorer-only.",
        "wandb": {
            "entity": "giladland-university-of-oxford", "entry_role": "shared_experiment_run",
            "experiment_key": "ncm256-prefix2s-coarse-s82", "group": "ncm095-unified-validation-trajectories",
            "phase": "frozen_decoding_snapshots", "project": "Principled_BrainNCM",
            "publish_gate_trajectory": False, "resume": "allow_exact_identity_only",
            "run_id": "ncm256-prefix2s-coarse-s82",
            "run_name": "Sherlock | clean coarse code_repeat +2s prefix | seed82",
            "schema": "validation400_simple_v1", "step_metric": "checkpoint_update",
            "trajectory_frequency": "fixed_checkpoint_updates", "trajectory_panel": "validation400",
        },
        "test_lock_state": "LOCKED_UNAVAILABLE", "final_test_opened": False,
        "evidence_label": "ADAPTATION_DISJOINT_DEVELOPMENT_EXPOSED_PUBLIC_PRETRAINING_UNKNOWN",
    })
    save("experiment-manifests/NCM-256.json", decoder)
    save("campaign-status/prefix2s_best_20261109/registration.json", {
        "status": "REGISTERED_BEFORE_ASSET_PREPARATION_OR_FITTING", "registered_at_utc": now,
        "experiments": ids, "manifest_sha256": {name: sha(f"experiment-manifests/{name}.json") for name in ids},
        "contract_sha256": sha("experiment-manifests/prefix2s_best_v1.contract.json"),
        "persistent71_role": contract["persistent71_role"], "final_test_opened": False,
    })
    print("REGISTERED NCM-251--256; no asset prepared and no job launched")


if __name__ == "__main__":
    main()
