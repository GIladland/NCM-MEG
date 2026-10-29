#!/usr/bin/env python3
"""Register NCM-051, the raw-MEG 60k per-epoch historical diagnostic."""

import argparse, hashlib, json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parent(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": digest(path), "required_now": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()
    root = args.project
    manifests, artifacts = root / "experiment-manifests", root / "artifacts"
    old = json.loads((manifests / "NCM-049.json").read_text())
    parents = dict(old["parents"])
    parents.update({
        "per_epoch_contract": parent(manifests / "raw_meg_conformer_ncm_60k_per_epoch_v1.contract.md"),
        "per_epoch_trainer": parent(root / "scripts/train_raw_meg_ncm_60k_per_epoch.py"),
        "per_epoch_validator": parent(root / "scripts/validate_raw_meg_ncm_60k_per_epoch.py"),
        "per_epoch_launcher": parent(root / "submit-jobs/train_ncm051_raw_meg_60k_per_epoch.sbatch"),
        "per_epoch_registration": parent(root / "scripts/register_raw_meg_ncm051.py"),
        "scope_change_predecessor_manifest": parent(manifests / "NCM-049.json"),
        "capacity32_pass": parent(artifacts / "NCM-048/PASSED.json"),
        "collapse_diagnostics": parent(root / "brainncm/collapse_diagnostics.py"),
    })
    m = dict(old)
    m.update({
        "experiment_id": "NCM-051",
        "campaign": "raw_meg_conformer_ncm_60k_per_epoch_v1",
        "stage": "3-raw-meg-fixed60k-per-epoch-diagnostic",
        "status": "PLANNED",
        "question": "Across raw-MEG training epochs, do sessions11/12 content and collapse improve before the fixed 60k endpoint?",
        "principal_change": "Restart the same fixed 60k initialization and score the historically exposed sessions11/12 panel after every complete epoch.",
        "artifact_root": str(artifacts / "NCM-051"),
        "parents": parents,
        "selection_rule": "Fixed update-60000 endpoint; per-epoch sessions11/12 diagnostics never select, stop, or alter training.",
        "held_diagnostic": {
            "schedule": "after_every_complete_epoch_and_update_60000",
            "rows": 94,
            "session_rows": {"11": 55, "12": 39},
            "selection_role": "diagnostic_only_never_selects_or_stops",
            "evidence_label": "HISTORICALLY_EXPOSED_POSTHOC_EPOCH_TRAJECTORY",
            "required_outputs": ["all_registered_controls", "pooled_and_per_session_strict_f1",
                "bootstrap_uncertainty", "full_generations", "secondary_metrics", "collapse_diagnostics"],
            "rng_isolation": ["python", "numpy", "torch_cpu", "torch_cuda"],
        },
        "scheduler_segments": {**old["scheduler_segments"], "hours_per_segment": 12, "partition": "short"},
        "runtime_prerequisite": {"marker": str(artifacts / "NCM-048/PASSED.json"),
                                 "required_status": "PASSED_FITTED"},
        "prerequisites": {"capacity32_gate": {"required": True,
            "marker": str(artifacts / "NCM-048/PASSED.json"), "allowed_status": ["PASSED_FITTED"]}},
        "wandb": {"project": "Principled_BrainNCM", "group": "raw_meg_conformer_ncm_60k_per_epoch_v1",
                  "run_id": "ncm-051-raw-meg-epoch-s82",
                  "run_name": "NCM-051 raw-MEG fixed60k per-epoch diagnostic"},
        "supersedes": {"experiment_id": "NCM-049", "last_update": 3750,
            "held_panel_opened": False, "reason": "User requested a complete per-epoch diagnostic trajectory."},
        "user_override": {"request": "create a validation on holdout for it in each epoch",
            "interpretation": "Historically exposed diagnostic validation after every complete epoch; never used for selection or stopping."},
        "registration_date": "2026-10-28",
    })
    # The predecessor's corrections and recovery records describe NCM-049 only.
    m.pop("registration_correction", None)
    m.pop("recovery_history", None)
    out = manifests / "NCM-051.json"
    if out.exists() and json.loads(out.read_text()) != m:
        raise FileExistsError(out)
    out.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
    print(out)
    print(digest(out))


if __name__ == "__main__":
    main()
