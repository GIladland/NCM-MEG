#!/usr/bin/env python3
"""Fail-closed validation for the authorized sessions 11/12 panel and evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit_legacy56_corpus import sha256


class PreflightError(RuntimeError):
    pass


EXPECTED_CONTROLS = ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
EXPECTED_LABEL = "ENCODER_UNSEEN_HISTORICALLY_EXPOSED_DIAGNOSTIC"


def validate(manifest_path: Path, launcher_path: Path | None = None) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text())
    required = {"schema", "experiment_id", "stage", "status", "question", "baseline",
                "principal_change", "representation_source", "no_exact_generation",
                "text_exposure_policy", "parents", "trainable_parameters", "frozen_parameters",
                "data", "controls", "primary_metric", "selection_rule", "success_gate",
                "completion_gate", "seeds", "optimizer", "wandb", "artifact_root",
                "test_lock_state", "prerequisites", "evidence_label", "user_override"}
    if required - manifest.keys():
        raise PreflightError(f"missing fields: {sorted(required - manifest.keys())}")
    if manifest["evidence_label"] != EXPECTED_LABEL or manifest["no_exact_generation"] is not True:
        raise PreflightError("wrong evidence label or generation route")
    if manifest["test_lock_state"] != "OPENED_HISTORICAL_DIAGNOSTIC":
        raise PreflightError("the opened historical panel must be labeled explicitly")
    if manifest["trainable_parameters"]:
        raise PreflightError("this diagnostic cannot train parameters")
    if manifest["controls"] != EXPECTED_CONTROLS:
        raise PreflightError("registered controls changed")
    request = manifest["user_override"].get("request", "").casefold()
    if "sherlock1 sessions 11/12" not in request or "epoch 1 to 15" not in request:
        raise PreflightError("explicit user authorization is not recorded")
    if manifest["stage"] == "0-sherlock12-panel":
        if manifest["experiment_id"] != "NCM-043" or manifest["completion_gate"] != {"rows": 425, "session_rows": {"11": 217, "12": 208}}:
            raise PreflightError("panel contract changed")
    elif manifest["stage"] == "historical-sherlock12-fixed-eval":
        if manifest["experiment_id"] != "NCM-044" or manifest["completion_gate"] != {"checkpoint_epochs": [1, 5, 10, 15], "panel_rows": 425}:
            raise PreflightError("fixed evaluation schedule changed")
        if manifest["selection_rule"] != "No selection; report all fixed checkpoints in epoch order.":
            raise PreflightError("outcome-dependent selection is forbidden")
    else:
        raise PreflightError("unregistered stage")
    for name, record in manifest["parents"].items():
        path = Path(record["path"])
        required_here = record.get("required_now", True) or (
            record.get("required_on_cluster", False) and Path("/data/engs-pnpl/glandau").exists()
        )
        if required_here:
            if not path.is_file() or sha256(path) != record["sha256"]:
                raise PreflightError(f"missing or changed parent: {name}")
    for name, record in manifest["prerequisites"].items():
        if record.get("required"):
            marker = Path(record["marker"])
            if not marker.is_file() or json.loads(marker.read_text()).get("status") not in record["allowed_status"]:
                raise PreflightError(f"failed prerequisite: {name}")
    launcher_sha = None
    if launcher_path:
        launch = launcher_path.read_text()
        for token in ("set -euo pipefail", manifest["experiment_id"],
                      "WANDB_PROJECT=Principled_BrainNCM", "validate_legacy56_sherlock12.py"):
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
