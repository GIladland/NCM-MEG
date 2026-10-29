#!/usr/bin/env python3
"""Fail-closed validation for the staged predicted-MEG direct-T5 branch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from validate_experiment import PreflightError, validate as validate_base


STAGES = {
    "1-legacy56-t5": (2, None),
    "2a-legacy56-t5": (5000, (.80, .50)),
    "2b-legacy56-t5": (10000, (.50, .25)),
    "3-pilot-legacy56-t5": (None, None),
}


def validate_policy(manifest: dict, audit: dict) -> None:
    def require(value, message):
        if not value:
            raise PreflightError(message)

    require(manifest.get("campaign") == "legacy56_t5_v1", "wrong T5 campaign")
    stage = manifest.get("stage")
    require(stage in STAGES, "unregistered T5 stage")
    require(manifest.get("representation_source") == "56xy56zr epoch152 MEG-predicted ADA only",
            "T5 conditioning must be MEG-predicted ADA")
    require(manifest.get("no_exact_generation") is True, "exact generation forbidden")
    require(manifest.get("test_lock_state") == "LOCKED_UNAVAILABLE", "test must remain locked")
    require(manifest.get("controls") == ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"],
            "T5 controls changed")
    require(manifest.get("model") == {
        "name": "t5-small", "revision": "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
        "prefix_tokens": 16, "model_dim": 512, "maximum_target_tokens": 128,
        "maximum_generation_tokens": 128, "decoding": "greedy",
    }, "T5 architecture or decoding changed")
    require(manifest.get("trainable_parameters") == ["all ADAT5Prefix parameters", "all T5-small parameters"],
            "T5 trainable groups changed")
    require(manifest.get("frozen_parameters") == ["56xy56zr MEG encoder"],
            "T5 frozen groups changed")
    require(manifest.get("evidence_label") == "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
            "T5 branch cannot claim held-MEG evidence")
    require(manifest["data"].get("excluded_sherlock1_sessions") == [11, 12],
            "excluded recordings changed")
    require(audit.get("excluded_recordings_opened") is False and audit.get("test_session12_opened") is False,
            "excluded recordings were opened")
    require(manifest["data"].get("train_rows") == audit.get("train_rows") and
            manifest["data"].get("validation_rows") == audit.get("validation_rows"),
            "split counts changed")
    updates, thresholds = STAGES[stage]
    budget = manifest.get("completion_gate", {})
    if updates is not None:
        require(budget.get("optimizer_updates") == updates and budget.get("early_stopping") is False,
                "T5 smoke/capacity budget changed")
    else:
        require(budget.get("minimum_epochs") == 30 and budget.get("maximum_epochs") == 60 and
                budget.get("saturation_window") == 5 and budget.get("evaluation_every_completed_epoch") is True,
                "T5 full budget changed")
    if thresholds is not None:
        gate = manifest.get("success_gate", {})
        require((gate.get("matched_strict_f1_min"), gate.get("worst_control_margin_min")) == thresholds,
                "T5 capacity threshold changed")
    if stage != "1-legacy56-t5":
        require(manifest.get("prerequisites", {}).get("previous_gate", {}).get("required") is True,
                "T5 previous stage gate missing")
    optimizer = manifest.get("optimizer", {})
    require(optimizer == {
        "name": "AdamW", "batch_size": 8, "eval_batch_size": 16,
        "bridge_learning_rate": 3e-4, "t5_learning_rate": 1e-5,
        "weight_decay": .01, "condition_dropout": .1,
        "gradient_clip_norm": 1.0, "amp": False,
        "capacity_accumulation": "full panel per optimizer update via microbatches of 8",
    }, "T5 optimizer recipe changed")
    require(manifest.get("checkpoint_interval_updates") == 500, "T5 checkpoint spacing changed")
    require(manifest.get("collapse_diagnostics", {}).get("required_each_evaluation") is True,
            "collapse trajectory diagnostics missing")


def validate(manifest_path: Path, launcher_path: Path | None = None):
    manifest = json.loads(Path(manifest_path).read_text())
    audit = json.loads(Path(manifest["data"]["split_audit_path"]).read_text())
    validate_policy(manifest, audit)
    return validate_base(Path(manifest_path), Path(launcher_path) if launcher_path else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--launcher", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.manifest, args.launcher), indent=2, sort_keys=True))
