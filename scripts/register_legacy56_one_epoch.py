#!/usr/bin/env python3
"""Register NCM-033 without modifying the original legacy56 campaign."""

import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_legacy56_corpus import atomic_json
from register_capacity import parent
from validate_legacy56_one_epoch import validate


def main():
    destination = ROOT / "experiment-manifests/NCM-033.json"
    if destination.exists() or (ROOT / "artifacts/NCM-033").exists():
        raise FileExistsError("NCM-033 already exists; do not replace its lineage")
    origin = ROOT / "experiment-manifests/NCM-026.json"
    m = copy.deepcopy(json.loads(origin.read_text()))
    m.update({
        "experiment_id": "NCM-033", "campaign": "legacy56_one_epoch_v1",
        "stage": "3-pilot-legacy56-one-epoch", "status": "PLANNED",
        "question": "After one full training epoch, does matched MEG-predicted ADA yield greater strict content F1 than every control on the reserved NCM development recordings?",
        "baseline": "Released XSum pair and fresh seed-82 bridge; no capacity-fitted weights.",
        "principal_change": "One full 32,602-row epoch with bridge and NCM transformer trainable, followed by all 3,403 development rows, under the explicit user exception.",
        "completion_gate": {"minimum_epochs": 1, "maximum_epochs": 1,
                            "evaluation_every_completed_epoch": True,
                            "expected_optimizer_updates": 4076, "early_stopping": False},
        "success_gate": {"formal_stage3_pass": False, "diagnostic_only": True,
                         "point_signal": {"matched_strict_f1_min": .05,
                                          "worst_control_margin_min": .02,
                                          "positive_recording_majority": True}},
        "selection_rule": "Fixed epoch-one endpoint; no checkpoint selection or automatic continuation.",
        "artifact_root": str(ROOT / "artifacts/NCM-033"),
        "wandb": {"project": "Principled_BrainNCM", "group": "legacy56_one_epoch_v1",
                  "run_name": "NCM-033 legacy56 32k one epoch bridge + transformer predicted MEG",
                  "run_id": "ncm033-legacy56-one-epoch-s82"},
        "user_override": {
            "date": "2026-10-26",
            "request": "ok, can you please expedite even one epoch of training on 32k and testing on holdout? (predicted meg)",
            "pending_32_row_gate": "explicitly waived for this pilot only",
            "budget": "exactly one epoch",
            "evaluation_population": "Existing 3,403-row NCM development panel; legacy-encoder-fitted recordings; not final test.",
            "scope": "NCM-033 only; original gates and protected data boundaries unchanged.",
        },
    })
    m["data"].pop("capacity_rows_path", None)
    m["data"]["evaluation_role"] = "development only; not independent held-MEG evidence"
    m["parents"].pop("capacity_rows", None)
    m["parents"]["origin_capacity_manifest"] = parent(origin)
    for key, path in {
        "one_epoch_contract": "experiment-manifests/legacy56_one_epoch_v1.contract.md",
        "one_epoch_trainer": "scripts/train_legacy56_one_epoch.py",
        "one_epoch_validator": "scripts/validate_legacy56_one_epoch.py",
        "one_epoch_registration": "scripts/register_legacy56_one_epoch.py",
        "one_epoch_launcher": "submit-jobs/train_ncm033_legacy56_one_epoch.sbatch",
        "artifact_finalizer": "scripts/finalize_artifacts.py",
        "capacity4_evidence": "artifacts/NCM-026/PASSED.json",
    }.items():
        m["parents"][key] = parent(ROOT / path)
    m["prerequisites"] = {
        name: {"required": True, "marker": str(ROOT / f"artifacts/{run}/PASSED.json"),
               "allowed_status": [status]}
        for name, run, status in (("export", "NCM-020", "PASSED"),
                                  ("smoke", "NCM-025", "SMOKE_PASSED"),
                                  ("capacity4", "NCM-026", "PASSED_FITTED"))
    }
    atomic_json(destination, m)
    checked = validate(destination, ROOT / "submit-jobs/train_ncm033_legacy56_one_epoch.sbatch")
    print(json.dumps(checked, indent=2), flush=True)


if __name__ == "__main__":
    main()
