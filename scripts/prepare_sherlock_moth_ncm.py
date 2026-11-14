#!/usr/bin/env python3
"""Audit and freeze the training-only Sherlock + clean MOTH NCM dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def grams(text: str, width: int = 8) -> set[tuple[str, ...]]:
    words = normalized(text).split()
    return {tuple(words[i:i + width]) for i in range(max(0, len(words) - width + 1))}


def choose_pairs(indices, groups, texts, count, seed):
    """Choose deterministic pairs so every represented group can be deranged."""
    by_group = {}
    for index in indices:
        by_group.setdefault(str(groups[index]), []).append(int(index))
    rank = lambda value: hashlib.sha256(f"{seed}:{value}:{texts[value]}".encode()).hexdigest()
    pairs = []
    for group in sorted(by_group, key=lambda value: hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()):
        values = sorted(by_group[group], key=rank)
        for offset in range(0, len(values) - 1, 2):
            if normalized(texts[values[offset]]) != normalized(texts[values[offset + 1]]):
                pairs.append(values[offset:offset + 2])
    chosen = [value for pair in pairs for value in pair][:count]
    if len(chosen) != count:
        raise RuntimeError(f"could not select {count} paired rows")
    return np.asarray(chosen, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sherlock-assets", type=Path, required=True)
    parser.add_argument("--sherlock-selection", type=Path, required=True)
    parser.add_argument("--moth-assets", type=Path, required=True)
    parser.add_argument("--xsum-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    if (manifest.get("experiment_id"), manifest.get("campaign"), manifest.get("stage")) != (
            "NCM-108", "raw_meg_sherlock_moth_60k_v1", "0-mixed-training-audit"):
        raise ValueError("wrong stage-0 manifest")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if Path(manifest["artifact_root"]) != args.output_dir:
        raise ValueError("artifact root disagrees with manifest")

    moth_audit_path = args.moth_assets / "audit.json"
    moth_audit = json.loads(moth_audit_path.read_text())
    if moth_audit.get("moth_train_rows") != 2652 or moth_audit.get("moth_test26_opened") is not False:
        raise ValueError("clean MOTH training contract changed")
    if sha256(moth_audit_path) != manifest["parents"]["moth_clean_audit"]["sha256"]:
        raise ValueError("MOTH audit hash changed")
    if moth_audit.get("moth_train_sha256") != manifest["data"]["moth_source_npz_sha256"]:
        raise ValueError("MOTH source fingerprint changed")

    moth_meg = np.load(args.moth_assets / "moth_train_meg_fp16.npy", mmap_mode="r")
    moth_targets = np.load(args.moth_assets / "moth_train_targets_ada_fp32.npy", mmap_mode="r")
    moth_lengths = np.load(args.moth_assets / "moth_train_lengths_int32.npy", mmap_mode="r")
    with np.load(args.moth_assets / "moth_train_metadata.npz", allow_pickle=True) as archive:
        moth_text = np.asarray(archive["sentence"]).astype(str)
        moth_fields = [np.asarray(archive[name]).astype(str) for name in
                       ("subject", "session", "task", "run")]
    moth_groups = np.asarray(["moth:" + ":".join(row) for row in zip(*moth_fields)])
    if moth_meg.shape != (2652, 306, 2500) or moth_meg.dtype != np.float16:
        raise ValueError(f"MOTH MEG shape/dtype changed: {moth_meg.shape}/{moth_meg.dtype}")
    if moth_targets.shape != (2652, 1536) or moth_lengths.shape != (2652,):
        raise ValueError("MOTH target/length shape changed")
    norms = np.linalg.norm(np.asarray(moth_targets), axis=1)
    if not np.isfinite(norms).all() or not np.allclose(norms, 1.0, atol=2e-4):
        raise ValueError("MOTH targets are not finite unit ADA labels")
    if np.any(moth_lengths <= 0) or np.any(moth_lengths > 2500):
        raise ValueError("invalid MOTH true lengths")
    # Fail cheaply on corruption without loading the full 3.8-GiB array.
    probe = np.asarray(moth_meg[[0, len(moth_meg) // 2, len(moth_meg) - 1]], dtype=np.float32)
    if not np.isfinite(probe).all():
        raise ValueError("nonfinite MOTH MEG probe")

    with np.load(args.sherlock_assets / "metadata.npz", allow_pickle=True) as archive:
        sherlock_text = np.asarray(archive["sentence"]).astype(str)
        sherlock_groups = np.asarray(archive["group"]).astype(str)
    sherlock_train = np.asarray(np.load(args.sherlock_selection / "train_indices.npy"), dtype=np.int64)
    sherlock_val = np.asarray(np.load(args.sherlock_assets / "validation_indices.npy"), dtype=np.int64)
    if len(sherlock_train) != 11315 or len(sherlock_val) != 400:
        raise ValueError("Sherlock population changed")
    if set(sherlock_train.tolist()) & set(sherlock_val.tolist()):
        raise ValueError("Sherlock train/validation overlap")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.xsum_dir / "gpt2", local_files_only=True)
    moth_eligible = np.asarray([
        index for index, text in enumerate(moth_text)
        if len(tokenizer.encode(text)) + 1 <= 48
    ], dtype=np.int64)
    if len(moth_eligible) != 2652:
        raise ValueError(f"MOTH token schedule excludes {2652 - len(moth_eligible)} rows; revise registration")

    held_norm = {normalized(sherlock_text[index]) for index in sherlock_val}
    held_grams = set().union(*(grams(sherlock_text[index]) for index in sherlock_val))
    exact_overlap = [index for index in moth_eligible if normalized(moth_text[index]) in held_norm]
    gram_overlap = [index for index in moth_eligible if grams(moth_text[index]) & held_grams]
    if exact_overlap or gram_overlap:
        raise ValueError(f"MOTH overlaps Sherlock400: exact={exact_overlap} eightgram={gram_overlap}")

    cap4_sherlock = choose_pairs(sherlock_train, sherlock_groups, sherlock_text, 2, 82)
    cap4_moth = choose_pairs(moth_eligible, moth_groups, moth_text, 2, 82)
    cap32_sherlock = choose_pairs(sherlock_train, sherlock_groups, sherlock_text, 26, 82)
    cap32_moth = choose_pairs(moth_eligible, moth_groups, moth_text, 6, 82)

    args.output_dir.mkdir(parents=True)
    arrays = {
        "train_sherlock_indices.npy": sherlock_train,
        "train_moth_indices.npy": moth_eligible,
        "capacity4_sherlock_indices.npy": cap4_sherlock,
        "capacity4_moth_indices.npy": cap4_moth,
        "capacity32_sherlock_indices.npy": cap32_sherlock,
        "capacity32_moth_indices.npy": cap32_moth,
    }
    for name, values in arrays.items():
        np.save(args.output_dir / name, values)
    report = {
        "schema": "raw_meg_sherlock_moth_60k_stage0_v1",
        "status": "PASSED",
        "sherlock_train_rows": len(sherlock_train),
        "moth_train_rows": len(moth_eligible),
        "combined_train_rows": len(sherlock_train) + len(moth_eligible),
        "sherlock_validation_rows": len(sherlock_val),
        "moth_validation_rows_used": 0,
        "moth_test26_opened": False,
        "moth_fraction_natural_union": len(moth_eligible) / (len(sherlock_train) + len(moth_eligible)),
        "moth_meg_shape": list(moth_meg.shape),
        "moth_target_shape": list(moth_targets.shape),
        "moth_source_npz_sha256": moth_audit["moth_train_sha256"],
        "moth_clean_audit_sha256": sha256(moth_audit_path),
        "normalization": moth_audit["normalization_contract"],
        "sherlock400_overlap": {"exact_rows": 0, "eightgram_rows": 0},
        "token_rule": "GPT-2 tokens including EOS <=48",
        "generation_inputs": "raw-MEG conformer predictions or registered negative controls only",
        "training_labels": "ADA and target VQ codes are supervised labels only, never generation inputs",
        "manifest_sha256": sha256(args.manifest),
    }
    (args.output_dir / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    files = {path.name: sha256(path) for path in sorted(args.output_dir.iterdir()) if path.is_file()}
    (args.output_dir / "READY.json").write_text(json.dumps(
        {"status": "PASSED", "files": files}, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
