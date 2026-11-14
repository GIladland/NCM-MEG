#!/usr/bin/env python3
"""Fail-closed metadata-only manifest-hash migration for an interrupted checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from brainncm.checkpoint_io import atomic_checkpoint


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--old-manifest-sha256", required=True)
    parser.add_argument("--new-manifest", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    if args.receipt.exists():
        raise FileExistsError(args.receipt)
    new_hash = sha256(args.new_manifest)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if state.get("manifest_sha256") != args.old_manifest_sha256:
        raise ValueError("checkpoint does not have the registered pre-migration hash")
    required = {
        "conformer", "bridge", "ncm", "content_head", "optimizer",
        "scheduler", "python_rng", "numpy_rng", "torch_rng", "cuda_rng",
        "update", "epoch", "manifest_sha256",
    }
    missing = sorted(required - set(state))
    if missing:
        raise ValueError(f"checkpoint is incomplete: {missing}")

    before_hash = sha256(args.checkpoint)
    before_keys = sorted(state)
    update = int(state["update"])
    epoch = int(state["epoch"])
    state["manifest_sha256"] = new_hash
    atomic_checkpoint(state, args.checkpoint)

    migrated = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if migrated.get("manifest_sha256") != new_hash:
        raise ValueError("migrated checkpoint did not retain the new manifest hash")
    if sorted(migrated) != before_keys:
        raise ValueError("checkpoint structure changed during metadata migration")
    if int(migrated["update"]) != update or int(migrated["epoch"]) != epoch:
        raise ValueError("optimization cursor changed during metadata migration")

    receipt = {
        "classification": "METADATA_ONLY_EXACT_LINEAGE_MIGRATION",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256_before": before_hash,
        "checkpoint_sha256_after": sha256(args.checkpoint),
        "old_manifest_sha256": args.old_manifest_sha256,
        "new_manifest_sha256": new_hash,
        "optimizer_update": update,
        "epoch": epoch,
        "top_level_keys": before_keys,
        "scientific_change": False,
        "weights_optimizer_scheduler_rng_changed": False,
        "final_test_opened": False,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
