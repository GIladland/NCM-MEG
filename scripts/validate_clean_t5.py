#!/usr/bin/env python3
"""Fail-closed identity, ancestry, asset, data, and gate checks for NCM-247--250."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REMOTE = "/data/engs-pnpl/glandau/BrainNCM"
IDS = ["NCM-247", "NCM-248", "NCM-249", "NCM-250"]
STAGES = ["1-clean-t5-smoke", "2a-clean-t5-capacity4", "2b-clean-t5-capacity32", "3-clean-t5-fixed60k"]
BUDGETS = [2, 5000, 10000, 60000]


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_path(path: str | Path) -> Path:
    value = str(path)
    if value.startswith(REMOTE + "/"):
        return ROOT / value[len(REMOTE) + 1:]
    return Path(value)


def validate(path: str | Path, *, pending: bool = False, sources_only: bool = False) -> dict:
    from brainncm.wandb_validation_contract import validate_manifest

    manifest = json.loads(Path(path).read_text())
    validate_manifest(manifest)
    if manifest.get("campaign") != "clean_t5_control_v1" or manifest.get("experiment_id") not in IDS:
        raise ValueError("unregistered clean T5 experiment")
    index = IDS.index(manifest["experiment_id"])
    if manifest.get("stage") != STAGES[index] or manifest["completion_gate"]["optimizer_updates"] != BUDGETS[index]:
        raise ValueError("stage or budget changed")
    if not manifest.get("no_exact_generation") or manifest.get("final_test_opened") or manifest.get("test_lock_state") != "LOCKED_UNAVAILABLE":
        raise ValueError("generation/test boundary changed")
    expected_objective = {
        "teacher_forced_t5_weight": 1.0,
        "semantic_cosine_weight": 3.0,
        "semantic_contrastive_weight": 2.0,
        "strict_word_weight": 0.2,
        "strict_word_head_generation_access": False,
    }
    if manifest.get("objective") != expected_objective:
        raise ValueError("objective changed")
    expected_model = {
        "name": "t5-small", "revision": "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
        "model_dim": 512, "prefix_tokens": 16, "maximum_target_tokens": 128,
        "maximum_generation_tokens": 128, "decoding": "greedy_one_beam_no_target_length",
    }
    if manifest.get("model") != expected_model:
        raise ValueError("T5 model or generation recipe changed")
    optimizer = manifest["optimizer"]
    expected_batch = [4, 4, 32, 8][index]
    if optimizer["batch_size"] != expected_batch or optimizer["microbatch_size"] != min(8, expected_batch):
        raise ValueError("logical batch/microbatch changed")
    if any("ncm034" in name.casefold() or "resume.pt" in str(record["path"]) for name, record in manifest["parents"].items()):
        raise ValueError("forbidden fitted ancestor")
    for relative, digest in manifest["sources"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError("source changed: " + relative)
    if sources_only:
        return manifest
    for name, record in manifest["parents"].items():
        if sha(local_path(record["path"])) != record["sha256"]:
            raise ValueError("parent/input changed: " + name)
    stage0 = local_path(manifest["data"]["selection_root"])
    ready = json.loads((stage0 / "READY.json").read_text())
    if ready["status"] != "PASSED" or ready["manifest_sha256"] != sha(ROOT / "experiment-manifests/NCM-188.json"):
        raise ValueError("NCM-188 audit not passed")
    for relative, digest in ready["files"].items():
        if sha(stage0 / relative) != digest:
            raise ValueError("NCM-188 asset changed: " + relative)
    audit = json.loads((stage0 / "audit.json").read_text())
    if audit["current_row_overlap"] or audit["current_recording_overlap"] or audit["remaining_exact_or_strong_text_overlap"]:
        raise ValueError("unresolved row/recording/text overlap")
    if audit["train_rows"] != 11315 or audit["development_rows"] != 400 or audit["train_recordings"] != 105:
        raise ValueError("audited population changed")
    vocabulary = json.loads(local_path(manifest["data"]["vocabulary_path"]).read_text())
    if vocabulary["validation_used_for_vocabulary"] or vocabulary["test_opened"] or vocabulary["training_rows"] != 11315:
        raise ValueError("strict-word vocabulary provenance failed")
    prerequisite = manifest["runtime_prerequisite"]
    marker = local_path(prerequisite["marker"])
    if marker.exists():
        receipt = json.loads(marker.read_text())
        parent_manifest = ROOT / "experiment-manifests" / f"{prerequisite['experiment_id']}.json"
        if receipt["status"] not in prerequisite["allowed_status"] or receipt.get("manifest_sha256") != sha(parent_manifest):
            raise ValueError("gate lineage/status changed")
    elif not pending:
        raise ValueError("missing scientific prerequisite: " + str(marker))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pending", action="store_true")
    parser.add_argument("--sources-only", action="store_true")
    arguments = parser.parse_args()
    value = validate(arguments.manifest, pending=arguments.pending, sources_only=arguments.sources_only)
    print("VALID " + value["experiment_id"])
