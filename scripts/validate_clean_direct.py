#!/usr/bin/env python3
"""Fail-closed validator for the fresh-XSum clean direct lineage."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REMOTE = "/data/engs-pnpl/glandau/BrainNCM"


def sha(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate(path, pending=False, sources_only=False):
    from brainncm.wandb_validation_contract import validate_manifest

    manifest = json.loads(Path(path).read_text())
    validate_manifest(manifest)
    contract = json.loads(
        (ROOT / "experiment-manifests/clean_direct_retrain_v1.contract.json").read_text()
    )
    experiments = contract["experiments"]
    if manifest["experiment_id"] not in experiments:
        raise ValueError("Unregistered clean-direct experiment")
    index = experiments.index(manifest["experiment_id"])
    if manifest["campaign"] != "clean_direct_retrain_v1":
        raise ValueError("Wrong campaign")
    if manifest["objective"] != contract["objective"]:
        raise ValueError("Direct objective changed")
    if manifest["initialization"] != contract["initialization"]:
        raise ValueError("Initialization changed")
    if manifest["completion_gate"]["optimizer_updates"] != [2, 5000, 10000, 60000][index]:
        raise ValueError("Budget changed")
    expected_optimizer = {**contract["optimizer"], "batch_size": [4, 4, 32, 8][index]}
    if manifest["optimizer"] != expected_optimizer:
        raise ValueError("Optimizer changed")
    if (
        not manifest["no_exact_generation"]
        or manifest["final_test_opened"]
        or manifest["test_lock_state"] != "LOCKED_UNAVAILABLE"
    ):
        raise ValueError("Input or final-test boundary changed")
    if any(
        "ncm034" in key.lower() or "resume.pt" in record["path"]
        for key, record in manifest["parents"].items()
    ):
        raise ValueError("Fitted initialization parent forbidden")
    for relative, expected in manifest["sources"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError("Source changed: " + relative)
    if sources_only:
        return manifest
    for key, record in manifest["parents"].items():
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Parent/input changed: " + key)
    stage0 = Path(manifest["data"]["selection_root"])
    ready = json.loads((stage0 / "READY.json").read_text())
    if ready["status"] != "PASSED" or ready["manifest_sha256"] != sha(
        ROOT / "experiment-manifests/NCM-188.json"
    ):
        raise ValueError("Unpassed provenance audit")
    for relative, expected in ready["files"].items():
        if sha(stage0 / relative) != expected:
            raise ValueError("Purged audit asset changed: " + relative)
    audit = json.loads((stage0 / "audit.json").read_text())
    if (
        audit["current_row_overlap"]
        or audit["current_recording_overlap"]
        or audit["remaining_exact_or_strong_text_overlap"]
    ):
        raise ValueError("Unresolved adaptation overlap")
    if manifest["data"]["train_rows"] != audit["train_rows"] or manifest["data"]["validation_rows"] != 400:
        raise ValueError("Population changed")
    prerequisite = manifest["runtime_prerequisite"]
    marker = Path(prerequisite["marker"])
    if marker.exists():
        record = json.loads(marker.read_text())
        parent = ROOT / f"experiment-manifests/{prerequisite['experiment_id']}.json"
        if record["status"] not in prerequisite["allowed_status"] or record.get(
            "manifest_sha256"
        ) != sha(parent):
            raise ValueError("Gate lineage/status failed")
    elif not pending:
        raise ValueError("Missing scientific prerequisite: " + str(marker))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pending", action="store_true")
    parser.add_argument("--sources-only", action="store_true")
    args = parser.parse_args()
    checked = validate(args.manifest, pending=args.pending, sources_only=args.sources_only)
    print("VALID " + checked["experiment_id"])
