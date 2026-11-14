#!/usr/bin/env python3
"""Fail-closed validator for NCM-251--256 +2 s prefix lineage."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IDS = [f"NCM-{number}" for number in range(251, 257)]
TRAINING_IDS = IDS[1:5]
RELEASED = {
    "generator.pt": "f152f390253de886e46303654f01b9e7a2586e609ba3d6b5e86d5969903b1fd4",
    "tokenizer.pt": "1f806ddaf8e023d1933e95efeabcaaf99f795576c0a05045f1a0f9389ab34fa7",
}


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def registration() -> dict:
    return json.loads((ROOT / "experiment-manifests/prefix2s_best_v1.contract.json").read_text())


def _sources(manifest: dict) -> None:
    for relative, expected in manifest["sources"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError("scientific source changed: " + relative)


def _parents(manifest: dict) -> None:
    for key, record in manifest["parents"].items():
        if record.get("required_now", True) and sha(record["path"]) != record["sha256"]:
            raise ValueError("parent/input changed: " + key)


def _initialization(manifest: dict) -> None:
    observed = {}
    for record in manifest["parents"].values():
        path = Path(record["path"])
        if path.suffix.lower() in {".pt", ".pth", ".ckpt", ".safetensors", ".bin"}:
            if path.name not in RELEASED or path.parent.name != "xsum" or record["sha256"] != RELEASED[path.name]:
                raise ValueError("unapproved fitted ancestor: " + str(path))
            observed[path.name] = record["sha256"]
    if manifest["experiment_id"] in TRAINING_IDS and observed != RELEASED:
        raise ValueError("incomplete released XSum initialization")


def _asset(manifest: dict, pending: bool) -> None:
    import numpy as np

    asset = Path(manifest["data"]["assets"])
    ready_path = asset / "READY.json"
    if not ready_path.exists():
        if pending:
            return
        raise ValueError("prefix asset is not ready")
    ready = json.loads(ready_path.read_text())
    if ready.get("status") != "PASSED" or ready.get("experiment_id") != "NCM-251":
        raise ValueError("prefix asset readiness changed")
    for name, expected in ready["files"].items():
        if sha(asset / name) != expected:
            raise ValueError("prefix asset file changed: " + name)
    signals = json.loads((asset / "signals.json").read_text())
    window = signals.get("window_contract", {})
    if window != {
        "base_assets": "/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018",
        "base_signals_sha256": "f468cf391250d9b797505d0357c55b9c8f5d06423e87b2ea39fce2b4b7c9f8be",
        "prefix_seconds": 2.0,
        "extra_tail_seconds": 0.0,
        "padded_seconds": 12.0,
        "canonical_end_unchanged": True,
        "row_order_targets_normalization_unchanged": True,
    }:
        raise ValueError("window contract changed")
    audit = json.loads((asset / "audit.json").read_text())
    if any(audit[key] for key in (
        "prefix_boundary_clipped_rows", "train_development_row_overlap",
        "train_development_recording_group_overlap", "train_development_canonical_recording_overlap",
    )):
        raise ValueError("prefix asset overlap or clipping")
    if audit["normalization_recomputed"] or audit["final_test_opened"]:
        raise ValueError("normalization/test boundary changed")
    selection = Path(manifest["data"]["selection_root"])
    with np.load(asset / "metadata.npz", allow_pickle=True) as metadata:
        groups = np.asarray(metadata["group"]).astype(str)
    train = np.load(selection / "train_indices.npy").astype(np.int64)
    development = np.load(asset / "validation_indices.npy").astype(np.int64)
    if len(train) != 11315 or len(development) != 400 or set(train.tolist()) & set(development.tolist()):
        raise ValueError("worker row membership audit failed")
    if set(groups[train].tolist()) & set(groups[development].tolist()):
        raise ValueError("worker recording-group audit failed")

    def identities(indices: np.ndarray) -> set[tuple[int, int]]:
        values = set()
        for index in indices:
            path = Path(signals["rows"][int(index)]["h5"]).resolve(strict=True)
            stat = path.stat()
            values.add((stat.st_dev, stat.st_ino))
        return values

    if identities(train) & identities(development):
        raise ValueError("worker canonical-recording alias audit failed")
    for name, count in (("capacity4", 4), ("capacity32", 32)):
        probe = np.load(selection / f"{name}_indices.npy").astype(np.int64)
        if len(probe) != count or not set(probe.tolist()) <= set(train.tolist()):
            raise ValueError("capacity probe left audited training membership")


def validate(path: str | Path, pending: bool = False, sources_only: bool = False) -> dict:
    from brainncm.wandb_validation_contract import validate_manifest

    manifest = json.loads(Path(path).read_text())
    if manifest["experiment_id"] not in IDS:
        raise ValueError("unregistered prefix2s experiment")
    validate_manifest(manifest)
    contract = registration()
    if manifest["campaign"] != "prefix2s_best_v1":
        raise ValueError("wrong campaign")
    if manifest["final_test_opened"] or manifest["test_lock_state"] != "LOCKED_UNAVAILABLE":
        raise ValueError("final-test boundary changed")
    _sources(manifest)
    if sources_only:
        return manifest
    _parents(manifest)
    if manifest["experiment_id"] == "NCM-251":
        return manifest
    _asset(manifest, pending)
    if manifest["experiment_id"] in TRAINING_IDS:
        index = TRAINING_IDS.index(manifest["experiment_id"])
        if manifest["objective"] != contract["objective"]:
            raise ValueError("objective changed")
        if manifest["initialization"] != contract["initialization"]:
            raise ValueError("initialization changed")
        if manifest["completion_gate"]["optimizer_updates"] != [2, 5000, 10000, 60000][index]:
            raise ValueError("budget changed")
        expected = {**contract["optimizer"], "batch_size": [4, 4, 32, 8][index]}
        if manifest["optimizer"] != expected:
            raise ValueError("optimizer changed")
        _initialization(manifest)
    marker = Path(manifest["runtime_prerequisite"]["marker"])
    if marker.exists():
        record = json.loads(marker.read_text())
        if record.get("status") not in manifest["runtime_prerequisite"]["allowed_status"]:
            raise ValueError("failed prerequisite status")
        parent_id = manifest["runtime_prerequisite"]["experiment_id"]
        parent = ROOT / f"experiment-manifests/{parent_id}.json"
        if record.get("manifest_sha256") != sha(parent):
            raise ValueError("prerequisite lineage changed")
    elif not pending:
        raise ValueError("missing prerequisite")
    return manifest


def validate_decoder(path: str | Path, pending: bool = False):
    manifest = validate(path, pending=pending)
    if manifest["experiment_id"] != "NCM-256":
        raise ValueError("wrong decoder ID")
    checkpoint = Path(manifest["parent_snapshot"]["checkpoint"])
    result = Path(manifest["parent_snapshot"]["result"])
    panel = Path(manifest["parent_snapshot"]["native_panel"])
    if not all(path.exists() for path in (checkpoint, result, panel)):
        if pending:
            return manifest, {"status": "PENDING_PARENT"}
        raise ValueError("prefix2s parent endpoint absent")
    if sha(ROOT / "artifacts/NCM-138/result.json") != manifest["persistent71"]["audit_sha256"]:
        raise ValueError("persistent71 membership source changed")
    return manifest, {
        "status": "PASSED",
        "parent_checkpoint_sha256": sha(checkpoint),
        "parent_result_sha256": sha(result),
        "parent_panel_sha256": sha(panel),
        "final_test_opened": False,
    }
