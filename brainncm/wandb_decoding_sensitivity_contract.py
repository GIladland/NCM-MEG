"""W&B contract for fixed-grid decoding sensitivity experiments."""

from __future__ import annotations

from typing import Any, Mapping

from .wandb_validation_contract import PROJECT, SCHEMA, TRAJECTORY_GROUP


def validate_decoding_manifest(manifest: Mapping[str, Any]) -> None:
    experiment_id = str(manifest.get("experiment_id", ""))
    wandb = manifest.get("wandb")
    if not isinstance(wandb, Mapping):
        raise ValueError(f"{experiment_id}: missing decoding W&B contract")
    required = {
        "project", "group", "experiment_key", "run_id", "run_name", "schema",
        "phase", "resume", "entry_role", "trajectory_panel", "trajectory_frequency",
    }
    missing = sorted(required - set(wandb))
    if missing:
        raise ValueError(f"{experiment_id}: missing W&B fields {missing}")
    if wandb["project"] != PROJECT or wandb["group"] != TRAJECTORY_GROUP:
        raise ValueError(f"{experiment_id}: wrong W&B project/group")
    if wandb["schema"] != SCHEMA:
        raise ValueError(f"{experiment_id}: wrong W&B metric schema")
    if wandb["entry_role"] != "shared_experiment_run":
        raise ValueError(f"{experiment_id}: wrong W&B entry role")
    if wandb["resume"] != "allow_exact_identity_only":
        raise ValueError(f"{experiment_id}: W&B resume policy is not fail-closed")
    if wandb["phase"] != "decoding_sensitivity":
        raise ValueError(f"{experiment_id}: wrong decoding phase")
    if wandb["trajectory_panel"] != "validation400":
        raise ValueError(f"{experiment_id}: decoding sensitivity must use validation400")
    if wandb["trajectory_frequency"] != "fixed_cfg_scale_grid":
        raise ValueError(f"{experiment_id}: invalid decoding sensitivity axis")
