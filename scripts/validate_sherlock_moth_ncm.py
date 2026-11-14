#!/usr/bin/env python3
"""Fail-closed preflight for the Sherlock + clean MOTH raw-MEG NCM arm."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


CAMPAIGN = "raw_meg_sherlock_moth_60k_v1"
STAGES = {
    "NCM-108": ("0-mixed-training-audit", 0),
    "NCM-109": ("1-mixed-training-smoke", 2),
    "NCM-110": ("2a-mixed-training-capacity4", 5000),
    "NCM-111": ("2b-mixed-training-capacity32", 10000),
    "NCM-112": ("3-mixed-training-fixed60k", 60000),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def validate(path: Path, pending: bool = False):
    manifest = json.loads(path.read_text())
    experiment_id = manifest.get("experiment_id")
    require(experiment_id in STAGES, "unregistered experiment ID")
    stage, budget = STAGES[experiment_id]
    require((manifest.get("campaign"), manifest.get("stage")) == (CAMPAIGN, stage), "wrong campaign/stage")
    require(manifest.get("no_exact_generation") is True, "exact generation not prohibited")
    require(manifest.get("test_lock_state") == "LOCKED_UNAVAILABLE", "test is not locked")
    require(manifest["data"]["sherlock_train_rows"] == 11315, "Sherlock training population changed")
    require(manifest["data"]["moth_train_rows"] == 2652, "MOTH training population changed")
    require(manifest["data"]["combined_train_rows"] == 13967, "combined population changed")
    require(manifest["data"]["validation_rows"] == 400, "Sherlock validation population changed")
    require(manifest["data"]["moth_validation_rows_used"] == 0, "MOTH validation cannot enter this arm")
    require(manifest["data"]["moth_test26_opened"] is False, "protected MOTH test opened")
    require(manifest["completion_gate"]["optimizer_updates"] == budget, "optimization budget changed")
    require(manifest["controls"] == ["matched", "within_recording_circular", "within_recording_shuffled",
                                      "absent", "train_prediction_mean", "frequency_prior"], "controls changed")
    if stage.startswith("2a"):
        require(manifest["success_gate"] == {"matched_strict_f1_min": .8, "worst_control_margin_min": .5},
                "capacity4 gate changed")
    if stage.startswith("2b"):
        require(manifest["success_gate"] == {"matched_strict_f1_min": .5, "worst_control_margin_min": .25},
                "capacity32 gate changed")
    if stage.startswith("3-"):
        require(manifest["scheduler_segments"]["segment_end_updates"] == list(range(5000, 60001, 5000)),
                "full-run scheduler segmentation changed")
        require(manifest["selection_rule"].startswith("Fixed update-60000 endpoint"), "full endpoint changed")

    for name, record in manifest["parents"].items():
        source = Path(record["path"])
        require(source.is_file(), f"missing parent {name}: {source}")
        require(sha256(source) == record["sha256"], f"parent changed: {name}")
    moth_audit = json.loads(Path(manifest["parents"]["moth_clean_audit"]["path"]).read_text())
    require(moth_audit.get("moth_train_rows") == 2652, "MOTH audit count changed")
    require(moth_audit.get("moth_test26_opened") is False, "MOTH audit opened test26")
    require(moth_audit.get("moth_train_sha256") == manifest["data"]["moth_source_npz_sha256"],
            "MOTH source fingerprint changed")

    if experiment_id != "NCM-108":
        selection = Path(manifest["data"]["selection_root"])
        ready_path = selection / "READY.json"
        if not ready_path.is_file():
            require(pending, "stage-0 selection is missing")
        else:
            ready = json.loads(ready_path.read_text())
            require(ready.get("status") == "PASSED", "stage-0 selection did not pass")
            for name, digest in ready["files"].items():
                require(sha256(selection / name) == digest, f"stage-0 file changed: {name}")
        prerequisite = manifest.get("runtime_prerequisite")
        if prerequisite:
            marker = Path(prerequisite["marker"])
            if not marker.is_file():
                require(pending, f"missing prerequisite: {marker}")
            else:
                require(json.loads(marker.read_text()).get("status") in prerequisite["allowed_status"],
                        f"failed prerequisite: {marker}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pending", action="store_true")
    args = parser.parse_args()
    manifest = validate(args.manifest, pending=args.pending)
    print(json.dumps({"status": "VALID", "experiment_id": manifest["experiment_id"],
                      "manifest_sha256": sha256(args.manifest)}))


if __name__ == "__main__":
    main()
