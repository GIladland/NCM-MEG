#!/usr/bin/env python3
"""Build a predicted-ADA NCM pack from the cached 56xy56zr epoch-152 table."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--split-seed", type=int, default=82)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("non-finite or zero semantic vector")
    return values / norms


def load_rows(source_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sentences, predicted, exact, source_files = [], [], [], []
    for part in range(10):
        path = source_dir / f"semantic_vectors_{part}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        source_files.append(str(path))
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["Sentence", "Predicted Vector", "Target Vector"]:
                raise ValueError(f"unexpected columns in {path}: {reader.fieldnames}")
            for row in reader:
                sentences.append(row["Sentence"])
                predicted.append(ast.literal_eval(row["Predicted Vector"]))
                exact.append(ast.literal_eval(row["Target Vector"]))
    predicted_array = normalize(np.asarray(predicted, dtype=np.float32))
    exact_array = normalize(np.asarray(exact, dtype=np.float32))
    if predicted_array.shape != exact_array.shape or predicted_array.shape[1] != 1536:
        raise ValueError(f"unexpected vector shapes: {predicted_array.shape}, {exact_array.shape}")
    return np.asarray(sentences, dtype=str), predicted_array, exact_array, np.asarray(source_files, dtype=str)


def token_lengths(tokenizer_dir: Path, sentences: np.ndarray) -> np.ndarray:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    return np.asarray(
        [len(encoding.ids) + 1 for encoding in tokenizer.encode_batch(sentences.tolist())],
        dtype=np.int64,
    )


def sentence_split(sentences: np.ndarray, validation_fraction: float, seed: int) -> np.ndarray:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation fraction must be between zero and one")
    unique = sorted(set(sentences.tolist()))
    ordered = sorted(
        unique,
        key=lambda sentence: hashlib.sha256(f"{seed}\0{sentence}".encode()).hexdigest(),
    )
    validation_count = max(1, int(round(len(ordered) * validation_fraction)))
    validation_sentences = set(ordered[:validation_count])
    split = np.asarray(
        ["validation" if sentence in validation_sentences else "train" for sentence in sentences],
        dtype=str,
    )
    if set(sentences[split == "train"].tolist()) & set(sentences[split == "validation"].tolist()):
        raise AssertionError("sentence-grouped split leaked target text")
    return split


def analyze(source_dir: Path, tokenizer_dir: Path, validation_fraction: float, split_seed: int):
    sentences, predicted, exact, source_files = load_rows(source_dir)
    lengths = token_lengths(tokenizer_dir, sentences)
    eligible = lengths <= 48
    eligible_sentences = sentences[eligible]
    split = sentence_split(eligible_sentences, validation_fraction, split_seed)
    paired = np.sum(predicted * exact, axis=1)
    return {
        "sentences": sentences,
        "predicted": predicted,
        "exact": exact,
        "source_files": source_files,
        "lengths": lengths,
        "eligible": eligible,
        "eligible_sentences": eligible_sentences,
        "split": split,
        "paired": paired,
    }


def audit_payload(values: dict, validation_fraction: float, split_seed: int) -> dict:
    eligible = values["eligible"]
    split = values["split"]
    sentences = values["sentences"]
    paired = values["paired"]
    eligible_paired = paired[eligible]
    return {
        "schema": "brainncm_legacy56_cached425_v1",
        "status": "passed",
        "evidence_label": "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
        "source_run_id": "56xy56zr",
        "source_epoch": 152,
        "source_recording": "0:11:Sherlock1:2",
        "source_rows": int(len(sentences)),
        "source_unique_sentences": int(len(set(sentences.tolist()))),
        "eligible_rows": int(eligible.sum()),
        "eligible_unique_sentences": int(len(set(values["eligible_sentences"].tolist()))),
        "train_rows": int(np.sum(split == "train")),
        "validation_rows": int(np.sum(split == "validation")),
        "train_unique_sentences": int(len(set(values["eligible_sentences"][split == "train"].tolist()))),
        "validation_unique_sentences": int(len(set(values["eligible_sentences"][split == "validation"].tolist()))),
        "ineligible_over_48_tokens": int((~eligible).sum()),
        "maximum_tokens_with_eos": int(values["lengths"].max()),
        "train_validation_exact_text_overlap_unique": 0,
        "split_overlap_rows": 0,
        "validation_fraction_by_unique_sentence": validation_fraction,
        "split_seed": split_seed,
        "all_paired_cosine_mean": float(paired.mean()),
        "all_paired_cosine_median": float(np.median(paired)),
        "eligible_train_paired_cosine_mean": float(eligible_paired[split == "train"].mean()),
        "eligible_validation_paired_cosine_mean": float(eligible_paired[split == "validation"].mean()),
        "predictions_l2_normalized": True,
        "no_exact_generation": True,
        "test_session12_opened": False,
    }


def main() -> None:
    args = arguments()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to reuse {args.output_dir}")
    values = analyze(
        args.source_dir, args.tokenizer_dir, args.validation_fraction, args.split_seed
    )
    eligible = values["eligible"]
    split = values["split"]
    count = int(eligible.sum())
    groups = np.full(count, "0:11:Sherlock1:2", dtype=str)
    args.output_dir.mkdir(parents=True)
    np.savez_compressed(
        args.output_dir / "predicted_ada_matched.npz",
        input_embeddings=values["predicted"][eligible],
        sentence=values["eligible_sentences"],
        subject=np.full(count, "0", dtype=str),
        group=groups,
        source_row=np.flatnonzero(eligible).astype(np.int64),
        split=split,
        gpt2_tokens_with_eos=values["lengths"][eligible],
        condition_source=np.full(
            count,
            "cached 56xy56zr epoch152 MEG-predicted ADA; original session11 evaluation",
            dtype=str,
        ),
    )
    # Exact vectors remain isolated in an audit-only file and are never accepted
    # by the NCM training or generation interface.
    np.savez_compressed(
        args.output_dir / "geometry_audit_only.npz",
        paired_cosine=values["paired"],
        eligible=eligible,
        token_lengths=values["lengths"],
    )
    audit = audit_payload(values, args.validation_fraction, args.split_seed)
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    result = {
        "status": "PASSED",
        "experiment_id": "NCM-017",
        "stage": "0-legacy-cached-pack",
        "train_rows": audit["train_rows"],
        "validation_rows": audit["validation_rows"],
        "no_exact_generation": True,
        "test_session12_opened": False,
    }
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "PASSED.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    (args.output_dir / "READY").write_text("ready\n")
    files = {}
    for path in sorted(args.output_dir.iterdir()):
        if path.is_file() and path.name != "artifact_hashes.json":
            files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    (args.output_dir / "artifact_hashes.json").write_text(
        json.dumps({"schema": "brainncm_asset_hashes_v1", "files": files}, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
