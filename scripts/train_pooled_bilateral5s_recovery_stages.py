#!/usr/bin/env python3
"""Recovered stage-gated pooled-memory training on bilateral-5s MEG."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor" / "ncm")]

import train_temporal_memory_pilot as base


EXPECTED_ARCHITECTURE = {
    "memory_tokens": 32,
    "memory_dim": 256,
    "memory_layers": 2,
    "source_dim": 192,
    "generator_dim": 768,
    "cross_attention_blocks": [2, 5, 8, 11],
    "gate_init": 0.01,
    "memory_dropout": 0.0,
    "conditioning": "MEG memory only; shared learned null prefix; no row-specific ADA prefix",
}
EXPECTED_CONTROLS = [
    "matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"
]


def validate(path: Path, pending: bool = False) -> dict:
    manifest = json.loads(Path(path).read_text())
    required = {
        "experiment_id", "stage", "campaign", "question", "baseline",
        "principal_change", "parents", "data", "controls", "primary_metric",
        "completion_gate", "optimizer", "seeds", "wandb", "artifact_root",
        "trainable_parameters", "frozen_parameters", "text_exposure_policy",
        "no_exact_generation", "test_lock_state", "prerequisites", "architecture",
    }
    if required - manifest.keys():
        raise ValueError(f"missing fields: {sorted(required - manifest.keys())}")
    if manifest["campaign"] != "pooled_bilateral5s_cross_attention_recovery_v1":
        raise ValueError("wrong campaign")
    if manifest["experiment_id"] not in {"NCM-084", "NCM-085", "NCM-086", "NCM-087"}:
        raise ValueError("wrong experiment")
    if manifest["stage"] not in {"smoke", "capacity4", "capacity32", "pilot"}:
        raise ValueError("wrong stage")
    if manifest.get("arms") != ["pooled"]:
        raise ValueError("only the pooled arm is registered")
    if not manifest["no_exact_generation"] or manifest["test_lock_state"] != "LOCKED_UNAVAILABLE":
        raise ValueError("forbidden generation input or test route")
    if manifest["architecture"] != EXPECTED_ARCHITECTURE:
        raise ValueError("architecture changed")
    if manifest["controls"] != EXPECTED_CONTROLS:
        raise ValueError("controls changed")
    data = manifest["data"]
    if data["train_rows"] != 11315 or data["validation_rows"] != 400:
        raise ValueError("population changed")
    if data["window"] != {
        "sample_frequency": 250,
        "added_prefix_seconds": 5.0,
        "added_suffix_seconds": 5.0,
        "total_prefix_seconds": 5.5,
        "total_extra_tail_seconds": 6.0,
        "padded_seconds": 23.0,
        "padded_samples": 5750,
    }:
        raise ValueError("MEG crop changed")
    expected_updates = {"smoke": 2, "capacity4": 5000, "capacity32": 10000, "pilot": 2830}
    if manifest["completion_gate"].get("updates") != expected_updates[manifest["stage"]]:
        raise ValueError("stage budget changed")
    if manifest["stage"] == "pilot" and manifest["completion_gate"] != {
        "updates": 2830, "complete_epochs": 2,
        "evaluation_epochs": [1, 2], "early_stopping": False,
    }:
        raise ValueError("pilot budget changed")
    if manifest["stage"] in {"capacity4", "capacity32"}:
        expected_gate = (0.8, 0.5) if manifest["stage"] == "capacity4" else (0.5, 0.25)
        gate = manifest["success_gate"]
        if (gate["matched_strict_f1_min"], gate["worst_control_margin_min"]) != expected_gate:
            raise ValueError("fitted gate changed")
    optimizer = manifest["optimizer"]
    expected_workers = 4 if manifest["stage"] == "pilot" else 0
    if (
        optimizer["conformer_learning_rate"] != 1e-4
        or optimizer["ncm_learning_rate"] != 1e-6
        or optimizer["conditioning_learning_rate"] != 3e-4
        or optimizer["batch_size"] != 8
        or optimizer["num_workers"] != expected_workers
        or optimizer["condition_dropout"] != 0.1
    ):
        raise ValueError("optimizer changed")
    if manifest["parents"]["warm_snapshot"]["sha256"] != "7b778f6eca7e16c4cde7f19779238241538aa2c4370e1b9e634bf5e5359febac":
        raise ValueError("warm snapshot changed")
    for name, record in manifest["parents"].items():
        parent = Path(record["path"])
        if not parent.is_file() or base.sha(parent) != record["sha256"]:
            raise ValueError(f"parent changed: {name}")
    for record in manifest["prerequisites"].values():
        marker = Path(record["marker"])
        if not marker.exists():
            if pending:
                continue
            raise ValueError(f"missing prerequisite: {marker}")
        result = json.loads(marker.read_text())
        if result.get("status") not in record["allowed_status"]:
            raise ValueError(f"failed prerequisite: {marker}")
    ready = Path(data["selection_root"]) / "READY.json"
    if not ready.exists():
        if pending:
            return manifest
        raise ValueError("long-context asset audit missing")
    receipt = json.loads(ready.read_text())
    for relative, digest in receipt["files"].items():
        if base.sha(ready.parent / relative) != digest:
            raise ValueError(f"audited long-context asset changed: {relative}")
    return manifest


base.validate = validate


if __name__ == "__main__":
    base.main()
