#!/usr/bin/env python3
"""Fail-closed validator for BrainNCM experiment manifests and launchers."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


class PreflightError(RuntimeError):
    pass


REQUIRED = {
    "schema",
    "experiment_id",
    "stage",
    "status",
    "question",
    "baseline",
    "principal_change",
    "representation_source",
    "no_exact_generation",
    "text_exposure_policy",
    "parents",
    "trainable_parameters",
    "frozen_parameters",
    "data",
    "controls",
    "primary_metric",
    "selection_rule",
    "success_gate",
    "completion_gate",
    "seeds",
    "optimizer",
    "wandb",
    "artifact_root",
    "test_lock_state",
    "prerequisites",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_legacy56_campaign(manifest, audit):
    """Additional safeguards for the newly registered, training-only legacy campaign."""
    if manifest.get("campaign") != "legacy56_full_corpus_v1":
        return
    data = manifest["data"]
    if data.get("excluded_sherlock1_sessions") != [11, 12]:
        raise PreflightError("both Sherlock1 sessions 11/12 must be excluded")
    if audit.get("excluded_recordings_opened") is not False:
        raise PreflightError("excluded recordings were opened")
    if data.get("rows_fingerprint") != audit.get("files", {}).get("rows.json"):
        raise PreflightError("recording inventory fingerprint changed")
    if data.get("train_rows") != audit.get("train_rows") or data.get("validation_rows") != audit.get("validation_rows"):
        raise PreflightError("campaign split counts changed")
    if manifest.get("evidence_label") != "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC":
        raise PreflightError("legacy in-sample campaign cannot claim formal held-MEG evidence")
    if manifest["stage"] == "0-legacy56-export":
        if manifest["trainable_parameters"]:
            raise PreflightError("prediction exporter cannot train parameters")
        return
    if not audit.get("export_complete"):
        raise PreflightError("prediction export is incomplete")
    stage = manifest["stage"]
    allowed = {"1-legacy56": 2, "2a-legacy56": 5000, "2b-legacy56": 10000}
    budget = manifest["completion_gate"]
    if stage in allowed:
        if budget.get("optimizer_updates") != allowed[stage] or budget.get("early_stopping") is not False:
            raise PreflightError("capacity/smoke budget changed")
    elif stage == "3-pilot-legacy56":
        if budget.get("minimum_epochs") != 30 or budget.get("maximum_epochs") != 60 or budget.get("saturation_window") != 5:
            raise PreflightError("full-training budget changed")
    else:
        raise PreflightError("unregistered legacy56 stage")
    if stage in ("2a-legacy56", "2b-legacy56", "3-pilot-legacy56"):
        if not manifest["prerequisites"].get("previous_gate", {}).get("required"):
            raise PreflightError("missing required previous gate")
    if stage in ("2a-legacy56", "2b-legacy56"):
        expected = (.8, .5) if stage == "2a-legacy56" else (.5, .25)
        gate = manifest["success_gate"]
        if (gate.get("matched_strict_f1_min"), gate.get("worst_control_margin_min")) != expected:
            raise PreflightError("capacity thresholds changed")
    expected_controls = {"matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"}
    if set(manifest["controls"]) != expected_controls:
        raise PreflightError("registered controls changed")


def validate(manifest_path: Path, launcher_path: Path | None = None) -> dict[str, object]:
    if not manifest_path.is_file():
        raise PreflightError(f"manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    missing = sorted(REQUIRED - set(manifest))
    if missing:
        raise PreflightError(f"missing manifest fields: {missing}")
    experiment_id = str(manifest["experiment_id"])
    if not re.fullmatch(r"NCM-\d{3,}", experiment_id):
        raise PreflightError(f"invalid experiment ID: {experiment_id}")
    if manifest["no_exact_generation"] is not True:
        raise PreflightError("no_exact_generation must be true")
    if str(manifest["test_lock_state"]) != "LOCKED_UNAVAILABLE":
        raise PreflightError("test data must remain LOCKED_UNAVAILABLE")
    data = manifest["data"]
    if data.get("test_path") not in (None, ""):
        raise PreflightError("development manifests may not contain a test path")
    split_audit = Path(data["split_audit_path"])
    if not split_audit.is_file():
        raise PreflightError(f"split audit not found: {split_audit}")
    audit = json.loads(split_audit.read_text())
    if audit.get("status") != "passed" or audit.get("split_overlap_rows") != 0:
        raise PreflightError("split audit is absent, failed, or records overlap")
    validate_legacy56_campaign(manifest, audit)
    legacy_diagnostic = manifest.get("evidence_label") == "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC"
    if legacy_diagnostic:
        if audit.get("test_session12_opened") is not False:
            raise PreflightError("legacy Sherlock1 session12 test must remain unopened")
        allowed_validation_counts = {
            audit.get("full_validation_rows"),
            audit.get("eligible_validation_rows"),
            audit.get("validation_rows"),
        }
        if data.get("validation_rows") not in allowed_validation_counts:
            raise PreflightError("legacy validation count disagrees with its registered audit")
    else:
        if data.get("validation_rows") != 400:
            raise PreflightError("the registered historical validation panel has 400 rows")
        if audit.get("opened_confirmation_rows_excluded") != 188:
            raise PreflightError("the 188 opened confirmation rows must be excluded")
    if manifest["stage"] in ("3", "4", "5"):
        if data.get("prediction_provenance") != "recording_out_of_fold":
            raise PreflightError("Stages 3-5 require recording-out-of-fold predictions")
        if not data.get("oof_provenance_path"):
            raise PreflightError("Stages 3-5 require an out-of-fold provenance artifact")
    forbidden = json.dumps(manifest).lower()
    for phrase in ("retrieved exact ada", "target-code generation", "exact-ada replay"):
        if phrase in forbidden:
            raise PreflightError(f"forbidden generation route in manifest: {phrase}")
    parents = manifest["parents"]
    for name, record in parents.items():
        path = Path(record["path"])
        expected = record["sha256"]
        if record.get("required_now", True):
            if not path.is_file():
                raise PreflightError(f"missing parent {name}: {path}")
            if sha256(path) != expected:
                raise PreflightError(f"parent hash mismatch: {name}")
    for prereq, record in manifest["prerequisites"].items():
        if record.get("required", False):
            marker = Path(record["marker"])
            if not marker.is_file():
                raise PreflightError(f"missing prerequisite {prereq}: {marker}")
            payload = json.loads(marker.read_text())
            if payload.get("status") not in record.get("allowed_status", ["passed"]):
                raise PreflightError(f"prerequisite {prereq} did not pass")
    launcher_sha = None
    if launcher_path is not None:
        if not launcher_path.is_file():
            raise PreflightError(f"launcher not found: {launcher_path}")
        launch = launcher_path.read_text()
        for required in (
            "set -euo pipefail",
            experiment_id,
            "WANDB_PROJECT=Principled_BrainNCM",
            "scripts/validate_experiment.py",
        ):
            if required not in launch:
                raise PreflightError(f"launcher missing {required!r}")
        launcher_sha = sha256(launcher_path)
    return {
        "status": "passed",
        "experiment_id": experiment_id,
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "launcher_sha256": launcher_sha,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--launcher", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.manifest, args.launcher), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

