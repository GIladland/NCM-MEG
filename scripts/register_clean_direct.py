#!/usr/bin/env python3
"""Register NCM-201--204: fresh-XSum clean direct retraining."""

import copy
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/data/engs-pnpl/glandau/BrainNCM"


def read(relative):
    return json.loads((ROOT / relative).read_text())


def sha(relative):
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def save(relative, value):
    path = ROOT / relative
    if path.exists():
        raise FileExistsError("Immutable registration exists: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def main() -> None:
    experiments = [f"NCM-{number}" for number in range(201, 205)]
    if any((ROOT / f"experiment-manifests/{name}.json").exists() for name in experiments):
        raise FileExistsError("Clean-direct lineage already registered")
    ready = read("artifacts/NCM-188/READY.json")
    audit = read("artifacts/NCM-188/audit.json")
    if ready["status"] != "PASSED" or ready["manifest_sha256"] != sha(
        "experiment-manifests/NCM-188.json"
    ):
        raise ValueError("NCM-188 audit failed")
    for relative, expected in ready["files"].items():
        if sha("artifacts/NCM-188/" + relative) != expected:
            raise ValueError("Changed NCM-188 audit asset: " + relative)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    authorization = (
        "User: yes, retrain the best models from scratch without the inherited leak "
        "and see where we are."
    )
    initialization = {
        "ncm_vq": "Released XSum matching generator/tokenizer pair only; pinned original release bytes.",
        "conformer_bridge": "Fresh parameter seed82 every stage; no fitted local checkpoint.",
        "public_pretraining_sherlock_exposure": "UNKNOWN; local adaptation exclusions do not establish absence from public pretraining.",
    }
    objective = {
        "kind": "raw_meg_code_semantic_direct",
        "teacher_forced_code_weight": 1.0,
        "semantic_cosine_weight": 3.0,
        "semantic_contrastive_weight": 2.0,
        "lexical_auxiliary_weight": 0.0,
        "meg_margin_weight": 0.0,
    }
    reference = read("experiment-manifests/NCM-192.json")
    optimizer = copy.deepcopy(reference["optimizer"])
    optimizer["batch_size"] = 8
    contract = {
        "registered_at_utc": now,
        "authorization": authorization,
        "experiments": experiments,
        "baseline": "Historical NCM-069 direct recipe; its inherited NCM-034 results are descriptive only.",
        "principal_change": "Restart the direct raw-MEG recipe from released XSum plus fresh conformer/bridge, with no locally fitted ancestor.",
        "initialization": initialization,
        "objective": objective,
        "optimizer": optimizer,
        "data_audit": "NCM-188 PASSED",
        "data_audit_ready_sha256": sha("artifacts/NCM-188/READY.json"),
        "gates": {
            "smoke_updates": 2,
            "capacity4_updates": 5000,
            "capacity4_f1_min": 0.80,
            "capacity4_margin_min": 0.50,
            "capacity32_updates": 10000,
            "capacity32_f1_min": 0.50,
            "capacity32_margin_min": 0.25,
            "full_updates": 60000,
            "independent_restart_each_stage": True,
            "capacity_entire_panel_per_update": True,
            "waivers": False,
        },
        "controls": reference["controls"] + ["duration_matched_on_frozen_NCM172_mapping"],
        "formal_primary": "Generated strict content F1 relative to the strongest registered control.",
        "evidence": "Adaptation-disjoint but development-exposed400; public pretraining exposure unknown; no final-test claim.",
        "execution": {
            "serial_after_existing_clean_content_lane": True,
            "max_infrastructure_retries_per_allocation": 1,
            "retry_states": ["TIMEOUT", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"],
            "fixed_5000_update_segments": True,
        },
        "final_test_opened": False,
    }
    save("experiment-manifests/clean_direct_retrain_v1.contract.json", contract)

    new_sources = [
        "scripts/run_clean_direct.py",
        "scripts/validate_clean_direct.py",
        "scripts/dispatch_clean_direct.py",
        "scripts/register_clean_direct.py",
        "scripts/submit_clean_direct.py",
        "brainncm/clean_direct_objective.py",
        "submit-jobs/clean_direct.sbatch",
        "tests/test_clean_direct.py",
        "experiment-manifests/clean_direct_retrain_v1.contract.json",
    ]
    inherited_sources = [
        relative
        for relative in reference["sources"]
        if relative
        not in {
            "scripts/run_joint_lexical.py",
            "scripts/validate_joint_lexical.py",
            "scripts/dispatch_joint_lexical.py",
            "scripts/register_joint_lexical.py",
            "scripts/submit_joint_lexical.py",
            "brainncm/joint_lexical_objective.py",
            "submit-jobs/joint_lexical.sbatch",
            "experiment-manifests/joint_lexical_v1.contract.json",
            "tests/test_joint_lexical_objective.py",
        }
    ]
    # The direct runner imports LocalGateRun and the complete validation row only.
    inherited_sources.append("brainncm/joint_lexical_objective.py")
    sources = {relative: sha(relative) for relative in [*new_sources, *inherited_sources]}
    parents = copy.deepcopy(reference["parents"])
    data = copy.deepcopy(reference["data"])
    data["text_overlap_audit"]["policy"] = (
        "Reuse passed NCM-188 pre-fitting audit: zero row/recording/exact/registered-strong "
        "overlap; preserve all400 development rows."
    )
    stages = [
        "1-direct-smoke",
        "2a-direct-capacity4",
        "2b-direct-capacity32",
        "3-direct-fixed60k",
    ]
    budgets = [2, 5000, 10000, 60000]
    batches = [4, 4, 32, 8]
    evaluations = [[2], list(range(500, 5001, 500)), list(range(500, 10001, 500)), []]
    predecessor = ["NCM-188", "NCM-201", "NCM-202", "NCM-203"]
    marker = ["READY.json", "SMOKE_PASSED.json", "PASSED_FITTED.json", "PASSED_FITTED.json"]
    allowed = ["PASSED", "SMOKE_PASSED", "PASSED_FITTED", "PASSED_FITTED"]
    for index, experiment_id in enumerate(experiments):
        phase = ["smoke", "capacity4", "capacity32", "full"][index]
        wandb = {
            "entry_role": "disabled",
            "reason": "Training-only gate; no W&B entry.",
            "phase": phase,
            "schema": "validation400_simple_v1",
        }
        if index == 3:
            run_id = "ncm204-clean-direct-s82"
            wandb = {
                "entry_role": "shared_experiment_run",
                "entity": "giladland-university-of-oxford",
                "project": "Principled_BrainNCM",
                "group": "ncm095-unified-validation-trajectories",
                "experiment_key": run_id,
                "run_id": run_id,
                "run_name": "Sherlock | clean direct | released XSum | seed82",
                "schema": "validation400_simple_v1",
                "phase": "full",
                "resume": "allow_exact_identity_only",
                "trajectory_panel": "validation400",
                "trajectory_frequency": "every_complete_epoch",
            }
        manifest = {
            "schema": "brainncm_experiment_v1",
            "experiment_id": experiment_id,
            "campaign": "clean_direct_retrain_v1",
            "status": "REGISTERED",
            "registration_date": now,
            "user_authorization": authorization,
            "stage": stages[index],
            "principal_change": contract["principal_change"],
            "baseline": contract["baseline"],
            "objective": objective,
            "initialization": initialization,
            "sources": sources,
            "parents": parents,
            "data": data,
            "optimizer": {**optimizer, "batch_size": batches[index]},
            "seeds": reference["seeds"],
            "controls": reference["controls"],
            "additional_control": reference["additional_control"],
            "trainable_parameters": [
                "fresh conformer",
                "fresh bridge",
                "released XSum NCM transformer",
            ],
            "frozen_parameters": reference["frozen_parameters"],
            "completion_gate": {
                "optimizer_updates": budgets[index],
                "early_stopping": False,
                "evaluation_updates": evaluations[index],
            },
            "success_gate": (
                {
                    "matched_strict_f1_min": [0.80, 0.50][index - 1],
                    "worst_control_margin_min": [0.50, 0.25][index - 1],
                }
                if index in {1, 2}
                else {"diagnostic_only": True}
            ),
            "primary_metric": contract["formal_primary"],
            "selection_rule": "Fixed endpoint; preserve every epoch and condition; no post-hoc checkpoint selection.",
            "checkpoint_interval_updates": 250,
            "scheduler_segments": {
                "segment_end_updates": list(range(5000, 60001, 5000)) if index == 3 else [],
                "qos": "standard",
                "resource_lane": "serial_after_NCM192",
            },
            "runtime_prerequisite": {
                "marker": f"{REMOTE}/artifacts/{predecessor[index]}/{marker[index]}",
                "experiment_id": predecessor[index],
                "allowed_status": [allowed[index]],
            },
            "artifact_root": f"{REMOTE}/artifacts/{experiment_id}",
            "wandb": wandb,
            "no_exact_generation": True,
            "test_lock_state": "LOCKED_UNAVAILABLE",
            "final_test_opened": False,
            "evidence_label": "ADAPTATION_DISJOINT_DEVELOPMENT_EXPOSED_PUBLIC_PRETRAINING_UNKNOWN",
        }
        save(f"experiment-manifests/{experiment_id}.json", manifest)
    receipt = {
        "status": "REGISTERED_CLEAN_DIRECT_BEFORE_GPU_LAUNCH",
        "registered_at_utc": now,
        "experiments": experiments,
        "manifest_sha256": {
            name: sha(f"experiment-manifests/{name}.json") for name in experiments
        },
        "contract_sha256": sha("experiment-manifests/clean_direct_retrain_v1.contract.json"),
        "audit_result": audit,
        "final_test_opened": False,
    }
    save("campaign-status/clean_direct_retrain_20261105/registration.json", receipt)
    print("REGISTERED NCM-201--204 clean-direct lineage; no GPU job launched")


if __name__ == "__main__":
    main()
