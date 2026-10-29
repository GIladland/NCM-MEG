#!/usr/bin/env python3
"""Stage-0 provenance, split, tokenizer-length, and capacity-row audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from brainncm.strict_content_words import strict_content_tokens


EXPECTED = {
    "train_indices.npy": "9e7f1a533144244a044a5ea265427b46e16ba2dc645d5a2bc69d5c0fe8def36b",
    "validation_indices.npy": "8532e9df02c862af231adac067f729dd4ec5c489ab0ec1972bb944e7d8581beb",
    "confirmation_indices.npy": "eea1d8c0fc339f961472e331dd2431380f8a2ad0772b83f211b0993e89556a63",
    "metadata.npz": "ec857fb37236c60b1502fcd74ff9a571b85548432ec0fc13e81432ee811b9daa",
    "embeddings_ada.npy": "233a2ef316b480b1fef040aea72051a6af3d1faa88fa59c1ae3c666b92ab1a94",
    "signals.json": "f468cf391250d9b797505d0357c55b9c8f5d06423e87b2ea39fce2b4b7c9f8be",
}
PREDICTED_SHA = "2314ef75f71c06cefeae8454463e9b45788276f781ce2f7327e8575eab2fc0a7"
PBD038_SHA = "6aac365a1b20825efff61760c58a853826578cbc87e1732f303b7c062d242c82"
LEVELS = [4, 6, 10, 14, 20, 26, 32, 40, 48]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_fingerprint(values: np.ndarray) -> str:
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode())
    digest.update(str(values.shape).encode())
    digest.update(values.view(np.uint8))
    return digest.hexdigest()


def is_narrative(text: str) -> bool:
    normalized = " ".join(re.findall(r"[A-Za-z]+", text.lower()))
    forbidden = ("chapter", "book", "adventure of", "the end", "sir arthur conan doyle")
    words = normalized.split()
    return 5 <= len(words) <= 18 and not any(term in normalized for term in forbidden) and len(strict_content_tokens(text)) >= 2


def select_capacity_rows(
    train_rows: np.ndarray,
    sentences: np.ndarray,
    groups: np.ndarray,
) -> tuple[list[int], list[int]]:
    candidates = [int(row) for row in train_rows if is_narrative(str(sentences[int(row)]))]
    by_group: dict[str, list[int]] = defaultdict(list)
    for row in candidates:
        by_group[str(groups[row])].append(row)
    group4 = min((g for g, rows in by_group.items() if len(rows) >= 4), key=lambda g: (g, by_group[g][0]))
    rows4 = by_group[group4][:4]
    rows32: list[int] = []
    group_names = sorted(by_group)
    cursor = 0
    while len(rows32) < 32:
        made_progress = False
        for group in group_names:
            if cursor < len(by_group[group]):
                rows32.append(by_group[group][cursor])
                made_progress = True
                if len(rows32) == 32:
                    break
        if not made_progress:
            raise RuntimeError("not enough narrative rows for the 32-row capacity panel")
        cursor += 1
    if len(set(rows4)) != 4 or len(set(rows32)) != 32:
        raise AssertionError("capacity selection contains duplicate rows")
    return rows4, rows32


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--predicted-pack", type=Path, required=True)
    parser.add_argument("--pbd038-checkpoint", type=Path, required=True)
    parser.add_argument("--xsum-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to reuse {args.output_dir}")

    source_hashes = {}
    for name, expected in EXPECTED.items():
        path = args.source_dir / name
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"source hash mismatch for {name}: {actual}")
        source_hashes[name] = actual
    if sha256(args.predicted_pack) != PREDICTED_SHA:
        raise ValueError("predicted-ADA pack hash mismatch")
    if sha256(args.pbd038_checkpoint) != PBD038_SHA:
        raise ValueError("PBD-038 checkpoint hash mismatch")
    xsum_manifest = json.loads((args.xsum_dir / "manifest.json").read_text())
    for name, record in xsum_manifest["files"].items():
        if sha256(args.xsum_dir / name) != record["sha256"]:
            raise ValueError(f"XSum checkpoint hash mismatch for {name}")

    train = np.asarray(np.load(args.source_dir / "train_indices.npy"), dtype=np.int64)
    validation = np.asarray(np.load(args.source_dir / "validation_indices.npy"), dtype=np.int64)
    confirmation = np.asarray(np.load(args.source_dir / "confirmation_indices.npy"), dtype=np.int64)
    if (len(train), len(validation), len(confirmation)) != (11315, 400, 188):
        raise ValueError("locked split counts changed")
    if np.intersect1d(train, validation).size or np.intersect1d(train, confirmation).size or np.intersect1d(validation, confirmation).size:
        raise ValueError("locked split overlap")
    with np.load(args.source_dir / "metadata.npz", allow_pickle=False) as meta:
        sentences = np.asarray(meta["sentence"], dtype=str)
        groups = np.asarray(meta["group"], dtype=str)
    with np.load(args.predicted_pack, allow_pickle=False) as pack:
        predicted = np.asarray(pack["input_embeddings"], dtype=np.float32)
        pack_rows = np.asarray(pack["source_row"], dtype=np.int64)
        pack_split = np.asarray(pack["split"], dtype=str)
        pack_sentences = np.asarray(pack["sentence"], dtype=str)
        pack_groups = np.asarray(pack["group"], dtype=str)
    expected_rows = np.concatenate([train, validation])
    if predicted.shape != (11715, 1536) or not np.array_equal(pack_rows, expected_rows):
        raise ValueError("predicted pack row order or shape changed")
    if not np.array_equal(pack_split, np.asarray(["train"] * 11315 + ["validation"] * 400)):
        raise ValueError("predicted pack split labels changed")
    if not np.array_equal(pack_sentences, sentences[expected_rows]) or not np.array_equal(pack_groups, groups[expected_rows]):
        raise ValueError("predicted pack metadata mismatch")
    norms = np.linalg.norm(predicted, axis=1)
    if not np.isfinite(predicted).all() or float(np.max(np.abs(norms - 1.0))) > 2e-4:
        raise ValueError("predicted ADA is not finite and L2 normalized")

    tokenizer = Tokenizer.from_file(str(args.xsum_dir / "gpt2" / "tokenizer.json"))
    lengths = np.asarray(
        [len(tokenizer.encode(text).ids) + 1 for text in sentences[expected_rows]],
        dtype=np.int64,
    )
    over = lengths > 48
    rows4, rows32 = select_capacity_rows(train, sentences, groups)
    train_group_counts = Counter(groups[train].tolist())
    validation_group_counts = Counter(groups[validation].tolist())

    args.output_dir.mkdir(parents=True)
    np.save(args.output_dir / "capacity4_source_rows.npy", np.asarray(rows4, dtype=np.int64))
    np.save(args.output_dir / "capacity32_source_rows.npy", np.asarray(rows32, dtype=np.int64))
    audit = {
        "schema": "brainncm_stage0_audit_v1",
        "status": "passed",
        "source_hashes": source_hashes,
        "predicted_pack_sha256": PREDICTED_SHA,
        "pbd038_checkpoint_sha256": PBD038_SHA,
        "xsum": xsum_manifest,
        "ncm_levels": LEVELS,
        "ncm_target_tokens": 48,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "opened_confirmation_rows_excluded": int(len(confirmation)),
        "split_overlap_rows": 0,
        "train_rows_fingerprint": array_fingerprint(train),
        "validation_rows_fingerprint": array_fingerprint(validation),
        "confirmation_rows_fingerprint": array_fingerprint(confirmation),
        "train_groups": dict(sorted(train_group_counts.items())),
        "validation_groups": dict(sorted(validation_group_counts.items())),
        "predicted_norm_max_abs_error": float(np.max(np.abs(norms - 1.0))),
        "token_length": {
            "min": int(lengths.min()),
            "median": float(np.median(lengths)),
            "max": int(lengths.max()),
            "fits_48": int((~over).sum()),
            "exceeds_48": int(over.sum()),
            "policy": "append EOS; exclude >48 from initial NCM adaptation before generation",
        },
        "capacity4_source_rows": rows4,
        "capacity4_groups": [str(groups[row]) for row in rows4],
        "capacity4_sentences": [str(sentences[row]) for row in rows4],
        "capacity32_source_rows": rows32,
        "capacity32_group_count": len({str(groups[row]) for row in rows32}),
        "no_exact_generation": True,
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "notes": [
            "The historical validation panel contains exactly 400 rows and remains development-exposed.",
            "The old 188-row confirmation population is excluded from this campaign.",
            "PBD-051 training predictions are in-sample and capacity-only until out-of-fold predictions exist.",
        ],
    }
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "PASSED.json").write_text(
        json.dumps({"status": "passed", "audit_sha256": sha256(args.output_dir / "audit.json")}, sort_keys=True) + "\n"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

