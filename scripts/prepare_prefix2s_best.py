#!/usr/bin/env python3
"""Build the registered canonical-crop plus 2 s causal-prefix MEG asset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    from validate_prefix2s_best import validate

    manifest = validate(args.manifest, pending=True, sources_only=True)
    if manifest["experiment_id"] != "NCM-251":
        raise ValueError("asset preparation is registered only for NCM-251")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    spec = manifest["window"]
    base = Path(manifest["data"]["base_assets"])
    selection = Path(manifest["data"]["selection_root"])
    for name, expected in manifest["data"]["base_file_sha256"].items():
        if sha(base / name) != expected:
            raise ValueError("base asset changed: " + name)
    ready = json.loads((selection / "READY.json").read_text())
    if ready.get("status") != "PASSED":
        raise ValueError("NCM-188 selection audit is not passed")

    source = json.loads((base / "signals.json").read_text())
    frequency = int(source["sample_frequency"])
    prefix_samples = int(round(float(spec["prefix_seconds"]) * frequency))
    padded_samples = int(round(float(spec["padded_seconds"]) * frequency))
    if prefix_samples != 500 or padded_samples != 3000:
        raise ValueError("registered 250 Hz window contract changed")

    rows = []
    clipped = 0
    for old in source["rows"]:
        old_start = int(old["start_sample"])
        old_end = int(old["end_sample"])
        start = max(0, old_start - prefix_samples)
        clipped += int(start != old_start - prefix_samples)
        if not 0 < old_end - start <= padded_samples:
            raise ValueError("extended window exceeds registered padding")
        rows.append({
            **old,
            "base_start_sample": old_start,
            "base_end_sample": old_end,
            "start_sample": start,
            "end_sample": old_end,
            "window_pre_samples": old_start - start,
            "window_extra_tail_samples": 0,
        })
    if clipped:
        raise ValueError(f"{clipped} rows require prefix boundary clipping")

    groups = np.load(base / "metadata.npz", allow_pickle=True)["group"].astype(str)
    train = np.load(selection / "train_indices.npy").astype(np.int64)
    development = np.load(base / "validation_indices.npy").astype(np.int64)
    if len(rows) != len(groups) or len(train) != 11315 or len(development) != 400:
        raise ValueError("population changed")
    if set(train.tolist()) & set(development.tolist()):
        raise ValueError("row overlap")
    if set(groups[train].tolist()) & set(groups[development].tolist()):
        raise ValueError("recording-group overlap")

    def recording_identities(indices: np.ndarray) -> set[tuple[int, int]]:
        values = set()
        for index in indices:
            path = Path(rows[int(index)]["h5"]).resolve(strict=True)
            stat = path.stat()
            values.add((stat.st_dev, stat.st_ino))
        return values

    if recording_identities(train) & recording_identities(development):
        raise ValueError("canonical recording alias across train/development")

    output_manifest = {
        **source,
        "rows": rows,
        "padded_samples": padded_samples,
        "window_contract": {
            "base_assets": str(base),
            "base_signals_sha256": sha(base / "signals.json"),
            "prefix_seconds": 2.0,
            "extra_tail_seconds": 0.0,
            "padded_seconds": 12.0,
            "canonical_end_unchanged": True,
            "row_order_targets_normalization_unchanged": True,
        },
    }
    audit = {
        "schema": "brainncm_prefix2s_asset_v1",
        "experiment_id": "NCM-251",
        "manifest_sha256": sha(args.manifest),
        "base_assets": str(base),
        "base_signals_sha256": sha(base / "signals.json"),
        "base_metadata_sha256": sha(base / "metadata.npz"),
        "base_validation_indices_sha256": sha(base / "validation_indices.npy"),
        "rows": len(rows),
        "train_rows": len(train),
        "development_rows": len(development),
        "sample_frequency": frequency,
        "prefix_seconds": 2.0,
        "extra_tail_seconds": 0.0,
        "padded_seconds": 12.0,
        "prefix_boundary_clipped_rows": clipped,
        "canonical_end_unchanged": True,
        "row_order_targets_normalization_unchanged": True,
        "train_development_row_overlap": 0,
        "train_development_recording_group_overlap": 0,
        "train_development_canonical_recording_overlap": 0,
        "normalization_recomputed": False,
        "normalization_source": "unchanged 105 original training recordings",
        "confirmation_used_for_fitting": False,
        "confirmation_used_for_selection": False,
        "raw_signal_values_read_by_audit": False,
        "final_test_opened": False,
    }

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="NCM-251-assets-", dir=args.output_dir.parent))
    try:
        save(temporary / "signals.json", output_manifest)
        shutil.copy2(base / "metadata.npz", temporary / "metadata.npz")
        shutil.copy2(base / "validation_indices.npy", temporary / "validation_indices.npy")
        save(temporary / "audit.json", audit)
        ready_record = {
            "status": "PASSED",
            "experiment_id": "NCM-251",
            "manifest_sha256": sha(args.manifest),
            "files": {
                name: sha(temporary / name)
                for name in ("signals.json", "metadata.npz", "validation_indices.npy", "audit.json")
            },
            "final_test_opened": False,
        }
        save(temporary / "READY.json", ready_record)
        os.replace(temporary, args.output_dir)
    finally:
        if temporary.exists():
            temporary.rmdir()
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
