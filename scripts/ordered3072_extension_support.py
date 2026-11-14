#!/usr/bin/env python3
"""Exact NCM-241 continuation from 60k to 92 complete epochs."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from validate_clean_direct import sha
from submit_joint_lexical import save
from supervise_registered_overnight import checkpoint_cursor

OUT = ROOT / "campaign-status/ordered3072_extension92_20261109"
ENDS = [60000, *range(65000, 130001, 5000), 130180]
UNCHANGED = (
    "arm", "architecture", "objective", "parents", "data", "optimizer", "seeds",
    "controls", "additional_control", "trainable_parameters", "frozen_parameters",
    "primary_metric", "checkpoint_interval_updates", "wandb", "no_exact_generation",
    "test_lock_state", "final_test_opened", "parameter_group_details", "evidence_label",
)


def original_schedule_ratio(step: int, minimum: float = 0.1) -> float:
    return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * min(step, 60000) / 60000))


def previous_endpoint(end: int) -> int:
    if end not in ENDS[1:]:
        raise ValueError("unregistered ordered3072 extension segment")
    return ENDS[ENDS.index(end) - 1]


def registration() -> dict:
    record = json.loads((OUT / "registration.json").read_text())
    for relative, digest in record["source_sha256"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError("extension source changed: " + relative)
    return record


def validate(path: str | Path, pending: bool = False) -> dict:
    from brainncm.wandb_validation_contract import validate_manifest
    from validate_ordered_prefix import audit as audit_parent

    path = Path(path)
    manifest = json.loads(path.read_text())
    record = registration()
    if sha(path) != record["manifest_sha256"]:
        raise ValueError("extension manifest changed")
    parent_path = ROOT / "experiment-manifests/NCM-241.json"
    if sha(parent_path) != record["parent_manifest_sha256"]:
        raise ValueError("NCM-241 manifest changed")
    parent = json.loads(parent_path.read_text())
    audit_parent(parent_path, pending=True)
    expected_lineage = {
        "experiment_id": "NCM-241",
        "manifest": str(parent_path),
        "manifest_sha256": record["parent_manifest_sha256"],
        "resume": str(Path(parent["artifact_root"]) / "resume.pt"),
        "result": str(Path(parent["artifact_root"]) / "result.json"),
    }
    if manifest["lineage_parent"] != expected_lineage:
        raise ValueError("continuation parent changed")
    if manifest["artifact_root"] != str(ROOT / "artifacts/NCM-257"):
        raise ValueError("extension output root changed")
    expected_initialization = {
        "kind": "exact_full_state_continuation",
        "parent": "NCM-241 completed60000-update state",
        "ancestral_initialization": parent["initialization"],
        "foreign_fitted_ancestors_allowed": False,
    }
    if manifest["initialization"] != expected_initialization:
        raise ValueError("continuation initialization changed")
    for key in UNCHANGED:
        if manifest[key] != parent[key]:
            raise ValueError("ordered3072 recipe changed: " + key)
    for relative, digest in manifest["sources"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError("scientific source changed: " + relative)
    expected_gate = {"optimizer_updates": 130180, "early_stopping": False, "evaluation_updates": []}
    extension = manifest["extension"]
    if (
        manifest["experiment_id"] != "NCM-257"
        or manifest["campaign"] != "ordered3072_extension92_v1"
        or manifest["stage"] != "3-ordered3072-extension92epochs"
        or manifest["completion_gate"] != expected_gate
        or manifest["scheduler_segments"]["segment_end_updates"] != ENDS[1:]
        or extension["original_cosine_horizon_updates"] != 60000
        or extension["parent_endpoint_updates"] != 60000
        or extension["parent_complete_epochs"] != 42
        or extension["additional_complete_epochs"] != 50
        or extension["completed_epoch_target"] != 92
        or extension["updates_per_complete_epoch"] != 1415
        or extension["additional_updates"] != 70180
        or extension["absolute_endpoint"] != 130180
        or math.ceil(manifest["data"]["train_rows"] / manifest["optimizer"]["batch_size"]) * 92 != 130180
    ):
        raise ValueError("extension budget/schedule identity changed")
    validate_manifest(manifest)
    if not pending:
        audit_parent(parent_path, pending=False)
        result = json.loads(Path(manifest["lineage_parent"]["result"]).read_text())
        if (
            result.get("status") != "COMPLETED_HISTORICAL_DIAGNOSTIC"
            or result.get("updates_completed") != 60000
            or result.get("manifest_sha256") != record["parent_manifest_sha256"]
        ):
            raise ValueError("NCM-241 fixed60k endpoint not complete")
        cursor = checkpoint_cursor(
            Path(manifest["lineage_parent"]["resume"]), record["parent_manifest_sha256"], 60000, "updates"
        )
        if cursor["update"] != 60000:
            raise ValueError("parent checkpoint is not exact update60000")
    return manifest


def seal_parent_checkpoint(parent: str | Path, output: str | Path, parent_hash: str, extension_hash: str) -> dict:
    parent, output = Path(parent), Path(output)
    cursor = checkpoint_cursor(parent, parent_hash, 60000, "updates")
    if cursor["update"] != 60000:
        raise ValueError("incomplete parent checkpoint")
    digest = sha(parent)
    output.mkdir(parents=True, exist_ok=True)
    seal_path = output / "parent_seal.json"
    destination = output / "resume.pt"
    if seal_path.exists():
        seal = json.loads(seal_path.read_text())
        if (
            seal["parent_checkpoint_sha256"] != digest
            or seal["parent_manifest_sha256"] != parent_hash
            or seal["extension_manifest_sha256"] != extension_hash
        ):
            raise ValueError("parent seal changed")
        try:
            child = checkpoint_cursor(destination, parent_hash, 60000, "updates")
        except ValueError:
            child = checkpoint_cursor(destination, extension_hash, 130180, "updates")
            if child["update"] < 60000:
                raise ValueError("continuation cursor regressed")
        else:
            if child["update"] != 60000 or sha(destination) != digest:
                raise ValueError("initial continuation state changed")
    else:
        if not destination.exists():
            os.link(parent, destination)
        if sha(destination) != digest or sha(parent) != digest:
            raise ValueError("parent handoff changed")
        seal = {
            "parent_checkpoint": str(parent),
            "parent_checkpoint_sha256": digest,
            "parent_manifest_sha256": parent_hash,
            "extension_manifest_sha256": extension_hash,
            "source_cursor": cursor,
            "mode": "Exact bytes; no model/optimizer/scheduler/RNG/order/cursor transform",
            "final_test_opened": False,
        }
        save(seal_path, seal)
    marker = output / "SEGMENT_060000.json"
    if not marker.exists():
        save(marker, {"status": "SEGMENT_COMPLETE", "updates_completed": 60000,
                      "manifest_sha256": extension_hash, "parent_checkpoint_sha256": digest,
                      "handoff_only": True, "final_test_opened": False})
    else:
        value = json.loads(marker.read_text())
        if value["manifest_sha256"] != extension_hash or value["updates_completed"] != 60000:
            raise ValueError("extension handoff marker changed")
    return seal


def validate_resume_payload(state: dict, manifest_hash: str, manifest: dict) -> None:
    required = {
        "conformer", "bridge", "ncm", "content_head", "optimizer", "scheduler",
        "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "order", "cursor",
        "update", "epoch", "word_vocabulary",
    }
    if not required <= state.keys() or not state["optimizer"].get("state"):
        raise ValueError("incomplete exact-state continuation")
    own = state.get("manifest_sha256") == manifest_hash and 60000 <= state["update"] <= 130180
    parent = (
        state.get("manifest_sha256") == manifest["lineage_parent"]["manifest_sha256"]
        and state["update"] == 60000
    )
    if not (own or parent):
        raise ValueError("wrong ordered3072 continuation lineage/cursor")
