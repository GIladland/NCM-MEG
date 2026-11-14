"""Fail-closed validation for the exact NCM-099 epoch-50 extension."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from overnight_ncm_support import validate as validate_base


ROOT = Path(__file__).resolve().parents[1]
BASE_MANIFEST = ROOT / "experiment-manifests/NCM-099.json"
BASE_MANIFEST_SHA256 = "36da979b0eb6b9758c5dd46414bfd1ecfcc24e6e89948973a990b6307c675377"
BASE_TRAINER_SHA256 = "d7eab4565ab20a6f5cc8ced85a20a0566ef9294cf81a6318d5ff9aa750168696"


def sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate(path: Path | str, pending: bool = False) -> dict:
    path = Path(path)
    require(path.name == "NCM-126.json", "wrong extension manifest")
    require(sha256(BASE_MANIFEST) == BASE_MANIFEST_SHA256, "NCM-099 manifest changed")
    base = validate_base(BASE_MANIFEST, pending=pending)
    manifest = json.loads(path.read_text())

    require(manifest["experiment_id"] == "NCM-126", "wrong experiment ID")
    require(manifest["stage"] == "full50_extension", "wrong extension stage")
    require(manifest["artifact_root"].endswith("/artifacts/NCM-126"), "wrong artifact root")
    require(manifest["test_lock_state"] == "LOCKED_UNAVAILABLE", "test route changed")
    require(manifest["no_exact_generation"] is True, "forbidden generation route")
    require(manifest["completion_gate"] == {
        "updates": 70750,
        "early_stopping": False,
        "complete_epochs": 50,
        "evaluation_epochs": list(range(21, 51)),
    }, "epoch-50 budget changed")
    require(manifest["extension"]["parent_manifest_sha256"] == BASE_MANIFEST_SHA256,
            "wrong parent manifest")
    require(manifest["extension"]["parent_epoch"] == 20, "wrong parent epoch")
    require(manifest["extension"]["parent_update"] == 28300, "wrong parent update")
    require(manifest["extension"]["additional_updates"] == 42450,
            "wrong extension updates")

    unchanged = (
        "architecture", "arms", "control_definitions", "controls", "data",
        "environment", "frozen_parameters", "no_exact_generation", "objective",
        "optimizer", "primary_metric", "representation_source", "seeds",
        "test_lock_state", "text_exposure_policy", "trainable_parameters",
        "warm_start", "wandb",
    )
    for key in unchanged:
        require(manifest[key] == base[key], f"extension changed {key}")
    require(manifest["wandb"]["run_ids"] == base["wandb"]["run_ids"],
            "W&B identity changed")

    for name, record in manifest["extension_sources"].items():
        source = Path(record["path"])
        require(source.is_file(), f"missing extension source {name}")
        require(sha256(source) == record["sha256"], f"changed extension source {name}")
    require(sha256(ROOT / "scripts/train_overnight_content20.py") == BASE_TRAINER_SHA256,
            "base trainer changed")

    parent_resume = Path(manifest["extension"]["parent_checkpoint_path"])
    parent_result = Path(manifest["extension"]["parent_result_path"])
    require(parent_resume.is_file() and parent_result.is_file(), "missing epoch-20 parent")
    require(sha256(parent_resume) == manifest["extension"]["parent_checkpoint_sha256"],
            "epoch-20 checkpoint changed")
    require(sha256(parent_result) == manifest["extension"]["parent_result_sha256"],
            "epoch-20 result changed")
    result = json.loads(parent_result.read_text())
    require(result["status"] == "COMPLETED_EXPLORATORY", "epoch 20 incomplete")
    require(result["epoch_cursor"] == 20 and result["update"] == 28300,
            "wrong epoch-20 endpoint")

    root = Path(manifest["artifact_root"])
    resume = root / "resume.pt"
    marker = root / "SEGMENT_EPOCH_020.json"
    require(resume.is_file() and marker.is_file(), "missing exact handoff")
    handoff = json.loads(marker.read_text())
    manifest_hash = sha256(path)
    require(handoff["manifest_sha256"] == manifest_hash, "handoff manifest mismatch")
    require(handoff["parent_checkpoint_sha256"] ==
            manifest["extension"]["parent_checkpoint_sha256"], "handoff checkpoint mismatch")
    if not (root / "SEGMENT_EPOCH_025.json").is_file():
        require(sha256(resume) == manifest["extension"]["parent_checkpoint_sha256"],
                "initial exact-resume copy changed")

    runtime = copy.deepcopy(manifest)
    runtime["stage"] = "full20"  # Reuse the frozen full-panel route; budget is patched by the wrapper.
    return runtime


def validate_resume_state(state: dict, manifest_hash: str, manifest: dict, mode: str) -> bool:
    if state.get("mode") != mode:
        return False
    if state.get("manifest_sha256") == manifest_hash:
        return True
    extension = manifest["extension"]
    return (
        state.get("manifest_sha256") == extension["parent_manifest_sha256"]
        and state.get("update") == 28300
        and state.get("epoch") == 20
        and state.get("cursor") == len(state.get("order", [])) == 11315
    )

