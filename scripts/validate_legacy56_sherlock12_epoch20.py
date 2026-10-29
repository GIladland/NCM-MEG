#!/usr/bin/env python3
"""Fail-closed validation for the post-hoc sessions 11/12 epoch-20 look."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit_legacy56_corpus import sha256


class PreflightError(RuntimeError):
    pass


EXPECTED_CONTROLS = ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
EXPECTED_LABEL = "ENCODER_UNSEEN_HISTORICALLY_EXPOSED_POSTHOC_DIAGNOSTIC"


def validate(manifest_path: Path, launcher_path: Path | None = None) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text())
    required = {"schema", "experiment_id", "stage", "status", "question", "baseline",
                "principal_change", "representation_source", "no_exact_generation",
                "text_exposure_policy", "parents", "trainable_parameters", "frozen_parameters",
                "data", "controls", "primary_metric", "selection_rule", "success_gate",
                "completion_gate", "seeds", "optimizer", "wandb", "artifact_root",
                "test_lock_state", "prerequisites", "evidence_label", "user_override",
                "posthoc_after_prior_panel_results", "reporting_rule"}
    if required - manifest.keys():
        raise PreflightError(f"missing fields: {sorted(required - manifest.keys())}")
    if (manifest["experiment_id"], manifest["stage"]) != ("NCM-045", "historical-sherlock12-posthoc-epoch20"):
        raise PreflightError("wrong experiment identity")
    if manifest["evidence_label"] != EXPECTED_LABEL or manifest["no_exact_generation"] is not True:
        raise PreflightError("wrong evidence label or generation route")
    if manifest["test_lock_state"] != "REOPENED_HISTORICAL_DIAGNOSTIC_POSTHOC":
        raise PreflightError("post-hoc reopening must be explicit")
    if manifest["posthoc_after_prior_panel_results"] is not True:
        raise PreflightError("prior exposure must be explicit")
    if manifest["trainable_parameters"] or manifest["controls"] != EXPECTED_CONTROLS:
        raise PreflightError("training or control-set change is forbidden")
    if manifest["completion_gate"] != {"checkpoint_epochs": [20], "panel_rows": 425}:
        raise PreflightError("fixed epoch-20 completion gate changed")
    if manifest["selection_rule"] != "Evaluate and report only the user-requested pre-existing epoch-20 checkpoint; no selection or tuning.":
        raise PreflightError("selection rule changed")
    request = manifest["user_override"].get("request", "").casefold()
    if "sessions 11/12" not in request or "epoch-20" not in request:
        raise PreflightError("explicit user authorization is not recorded")
    checkpoint = manifest.get("checkpoints", {}).get("20")
    if not checkpoint or int(Path(checkpoint["path"]).stem.split("_")[-1]) != 20:
        raise PreflightError("epoch-20 checkpoint is not uniquely fixed")
    for name, record in manifest["parents"].items():
        path = Path(record["path"])
        required_here = record.get("required_now", True) or (
            record.get("required_on_cluster", False) and Path("/data/engs-pnpl/glandau").exists()
        )
        if required_here and (not path.is_file() or sha256(path) != record["sha256"]):
            raise PreflightError(f"missing or changed parent: {name}")
    for name, record in manifest["prerequisites"].items():
        if record.get("required"):
            marker = Path(record["marker"])
            if not marker.is_file() or json.loads(marker.read_text()).get("status") not in record["allowed_status"]:
                raise PreflightError(f"failed prerequisite: {name}")
    launcher_sha = None
    if launcher_path:
        launch = launcher_path.read_text()
        for token in ("set -euo pipefail", "NCM-045", "WANDB_PROJECT=Principled_BrainNCM",
                      "validate_legacy56_sherlock12_epoch20.py"):
            if token not in launch:
                raise PreflightError(f"launcher missing {token}")
        launcher_sha = sha256(launcher_path)
    return {"status": "passed", "experiment_id": manifest["experiment_id"],
            "manifest": str(manifest_path.resolve()), "manifest_sha256": sha256(manifest_path),
            "launcher_sha256": launcher_sha}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--launcher", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.manifest, args.launcher), indent=2), flush=True)
