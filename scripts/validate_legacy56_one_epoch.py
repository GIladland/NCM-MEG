#!/usr/bin/env python3
"""Fail-closed validation for the explicit one-epoch diagnostic exception."""

import argparse
import json
from pathlib import Path

from validate_experiment import PreflightError, validate as validate_base


def validate_policy(m, audit):
    def require(value, message):
        if not value:
            raise PreflightError(message)

    require(m.get("experiment_id") == "NCM-033" and
            m.get("campaign") == "legacy56_one_epoch_v1" and
            m.get("stage") == "3-pilot-legacy56-one-epoch", "wrong one-epoch lineage")
    require(m.get("evidence_label") == "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
            "legacy exposure label required")
    require(m.get("no_exact_generation") is True and
            m.get("test_lock_state") == "LOCKED_UNAVAILABLE", "predicted-only and test lock required")
    override = m.get("user_override", {})
    require(override.get("pending_32_row_gate") == "explicitly waived for this pilot only" and
            override.get("budget") == "exactly one epoch" and bool(override.get("request")),
            "explicit scoped user exception required")
    data = m["data"]
    require(data.get("test_path") is None and data.get("excluded_sherlock1_sessions") == [11, 12],
            "protected recordings must stay closed")
    require(audit.get("excluded_recordings_opened") is False and audit.get("export_complete") is True,
            "export incomplete or excluded recordings opened")
    require((data.get("train_rows"), data.get("validation_rows")) == (32602, 3403) ==
            (audit.get("train_rows"), audit.get("validation_rows")), "full audited split required")
    require(data.get("rows_fingerprint") == audit.get("files", {}).get("rows.json"),
            "row inventory changed")
    require(data.get("prediction_provenance") == "legacy_encoder_in_sample_training_recordings",
            "predicted-MEG provenance required")
    require("capacity_rows_path" not in data, "capacity subset forbidden for full-data epoch")
    require(m.get("completion_gate") == {"minimum_epochs": 1, "maximum_epochs": 1,
            "evaluation_every_completed_epoch": True, "expected_optimizer_updates": 4076,
            "early_stopping": False}, "one full epoch and complete evaluation required")
    require(m.get("adaptation") == {"mode": "transformer"}, "transformer-only adaptation required")
    require(m.get("trainable_parameters") == ["all ADASoftPrefix parameters",
            "all NCM next-concept transformer parameters"], "trainable groups changed")
    require("entire VQ text autoencoder and codebooks" in m.get("frozen_parameters", []),
            "VQ must remain frozen")
    require(m.get("success_gate", {}).get("formal_stage3_pass") is False,
            "one epoch cannot pass the main gate")
    require(set(m.get("controls", [])) == {"matched", "circular", "shuffled", "absent",
            "mean_prediction", "frequency_prior"}, "all controls required")
    for name in ("export", "smoke", "capacity4"):
        require(m.get("prerequisites", {}).get(name, {}).get("required") is True,
                f"missing prerequisite: {name}")
    expected = {"batch_size": 8, "eval_batch_size": 16, "bridge_learning_rate": 3e-4,
                "ncm_learning_rate": 1e-5, "vqvae_learning_rate": 1e-6,
                "weight_decay": .01, "condition_dropout": .1, "gradient_clip_norm": 1., "amp": False}
    require(all(m["optimizer"].get(k) == v for k, v in expected.items()), "optimizer changed")
    require(m.get("seeds") == {"parameter_seed": 82, "permutation_seed": 82,
            "decoding": "greedy, CFG off"}, "seeds or decoding changed")


def validate(manifest_path, launcher_path=None):
    m = json.loads(Path(manifest_path).read_text())
    audit = json.loads(Path(m["data"]["split_audit_path"]).read_text())
    validate_policy(m, audit)
    return validate_base(Path(manifest_path), Path(launcher_path) if launcher_path else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--launcher", type=Path)
    a = p.parse_args()
    print(json.dumps(validate(a.manifest, a.launcher), indent=2), flush=True)
