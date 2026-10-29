#!/usr/bin/env python3
"""Export 56xy56zr predictions on its original Sherlock books1-8 corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


CHECKPOINT_SHA256 = "1709db9d807dfb522da5a8b40e4a0f61229ee3cc85431a80a6cc6b4f29fbf74e"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meg2sem-root", type=Path, required=True)
    parser.add_argument("--libribrain-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke-rows-per-split", type=int, default=0)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def fingerprint_strings(values: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in np.asarray(values, dtype=str):
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("non-finite or zero semantic vector")
    return values / norms


def run_keys(book: int) -> list[tuple[str, str, str, str]]:
    if book == 8:
        sessions = range(1, 11)
    elif book == 7:
        sessions = range(1, 15)
    elif book == 6:
        sessions = [i for i in range(1, 14) if i not in (3, 10)]
    elif book == 5:
        sessions = range(1, 16)
    elif book == 4:
        sessions = [i for i in range(1, 13) if i not in (2, 9)]
    elif book in (2, 3):
        sessions = [i for i in range(1, 13) if i != 2]
    elif book == 1:
        sessions = range(1, 11)
    else:
        raise ValueError(book)
    return [("0", str(i), f"Sherlock{book}", "1") for i in sessions]


def register_run_keys(keys: list[tuple[str, str, str, str]]) -> None:
    import pnpl.datasets.libribrain2025.base as base
    import pnpl.datasets.libribrain2025.constants as constants

    merged = list(constants.RUN_KEYS)
    seen = set(merged)
    for key in keys:
        if key not in seen:
            merged.append(key)
            seen.add(key)
    constants.RUN_KEYS = merged
    base.RUN_KEYS = merged


def clean(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if torch.is_tensor(value) and value.numel() == 1:
        return str(value.item())
    return str(value)


def info_value(info: dict, *names: str, default: str = "") -> str:
    for name in names:
        if name in info and info[name] is not None:
            return clean(info[name])
    return default


def collate(batch):
    max_len = min(max(int(item[0].shape[1]) for item in batch), 2500)
    signals, labels, infos, lengths = [], [], [], []
    for data, label, info in batch:
        data = torch.as_tensor(data, dtype=torch.float32)
        length = min(int(data.shape[1]), max_len)
        data = data[:, :max_len]
        if data.shape[1] < max_len:
            data = torch.nn.functional.pad(data, (0, max_len - data.shape[1]))
        signals.append(data)
        labels.append(torch.as_tensor(label, dtype=torch.float32))
        infos.append(dict(info))
        lengths.append(length)
    return torch.stack(signals), torch.stack(labels), infos, lengths


def build_datasets(root: Path):
    from libribrain_semantic_dataset import LibriBrainSemanticVectorsFlexible

    all_keys = [key for book in range(1, 9) for key in run_keys(book)]
    validation_keys = [("0", "11", "Sherlock1", "2")]
    register_run_keys(all_keys + validation_keys)
    common = dict(
        data_path=str(root),
        preprocessing_str="bads+headpos+sss+notch+bp+ds",
        include_info=True,
        jitter_augmentation=False,
        set=["sentences"],
        embedding_type="ADA",
        segment_ms=None,
    )
    train_parts = []
    counts = {}
    for book in range(1, 9):
        dataset = LibriBrainSemanticVectorsFlexible(
            include_run_keys=run_keys(book), **common
        )
        train_parts.append(dataset)
        counts[f"Sherlock{book}"] = len(dataset)
        print(f"dataset Sherlock{book} rows={len(dataset)}", flush=True)
    validation = LibriBrainSemanticVectorsFlexible(
        include_run_keys=validation_keys, **common
    )
    print(f"dataset validation rows={len(validation)}", flush=True)
    return torch.utils.data.ConcatDataset(train_parts), validation, counts


def selected_dataset(train, validation, smoke_rows: int):
    if smoke_rows:
        n_train = min(smoke_rows, len(train))
        n_validation = min(smoke_rows, len(validation))
        return torch.utils.data.ConcatDataset(
            [torch.utils.data.Subset(train, range(n_train)), torch.utils.data.Subset(validation, range(n_validation))]
        ), np.asarray(["train"] * n_train + ["validation"] * n_validation), len(train), len(validation)
    return (
        torch.utils.data.ConcatDataset([train, validation]),
        np.asarray(["train"] * len(train) + ["validation"] * len(validation)),
        len(train),
        len(validation),
    )


def main() -> None:
    args = arguments()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to reuse {args.output_dir}")
    if sha256(args.checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("56xy56zr epoch-152 checkpoint fingerprint changed")
    sys.path.insert(0, str(args.meg2sem_root))

    train, validation, book_counts = build_datasets(args.libribrain_root)
    dataset, splits, full_train_rows, full_validation_rows = selected_dataset(
        train, validation, args.smoke_rows_per_split
    )

    from semantic_decoder import SemanticDecoder
    from transformers import AutoTokenizer

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.tokenizer_dir), local_files_only=True, use_fast=True
    )
    model = SemanticDecoder.load_from_checkpoint(
        str(args.checkpoint), map_location="cpu"
    ).to(device).eval()
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    predicted_parts, exact_parts = [], []
    sentences, subjects, sessions, tasks, runs, groups = [], [], [], [], [], []
    with torch.inference_mode():
        seen = 0
        for signals, exact, infos, lengths in loader:
            signals = signals.to(device)
            batch_subjects = torch.as_tensor(
                [int(info_value(info, "subject", default="0")) for info in infos],
                dtype=torch.long,
                device=device,
            )
            predicted = model._encode_brain(signals, lengths, batch_subjects)
            predicted_parts.append(predicted.float().cpu().numpy())
            exact_parts.append(exact.float().cpu().numpy())
            for info in infos:
                subject = info_value(info, "subject", default="0")
                session = info_value(info, "session")
                task = info_value(info, "task")
                run = info_value(info, "run")
                sentence = info_value(info, "sentence", "lexical_element", "text")
                if not sentence:
                    raise ValueError(f"missing sentence in info keys={sorted(info)}")
                sentences.append(sentence)
                subjects.append(subject)
                sessions.append(session)
                tasks.append(task)
                runs.append(run)
                groups.append(f"{subject}:{session}:{task}:{run}")
            seen += len(infos)
            if seen == len(infos) or seen == len(dataset) or seen % 500 < len(infos):
                print(f"predicted {seen}/{len(dataset)}", flush=True)

    predicted = normalize(np.concatenate(predicted_parts))
    exact = normalize(np.concatenate(exact_parts))
    sentences_array = np.asarray(sentences, dtype=str)
    token_lengths = np.asarray(
        [len(tokenizer.encode(sentence, add_special_tokens=False)) + 1 for sentence in sentences],
        dtype=np.int64,
    )
    eligible = token_lengths <= 48
    paired_cosine = np.sum(predicted * exact, axis=1)
    source_row = np.arange(len(dataset), dtype=np.int64)
    arrays = {
        "input_embeddings": predicted[eligible],
        "sentence": sentences_array[eligible],
        "subject": np.asarray(subjects, dtype=str)[eligible],
        "session": np.asarray(sessions, dtype=str)[eligible],
        "task": np.asarray(tasks, dtype=str)[eligible],
        "run": np.asarray(runs, dtype=str)[eligible],
        "group": np.asarray(groups, dtype=str)[eligible],
        "source_row": source_row[eligible],
        "split": splits[eligible],
        "gpt2_tokens_with_eos": token_lengths[eligible],
        "condition_source": np.full(
            int(eligible.sum()),
            "56xy56zr epoch152 MEG-predicted ADA on original books1-8 corpus",
            dtype=str,
        ),
    }
    args.output_dir.mkdir(parents=True)
    np.savez_compressed(args.output_dir / "predicted_ada_matched.npz", **arrays)
    np.savez_compressed(
        args.output_dir / "geometry_audit_only.npz",
        paired_cosine=paired_cosine,
        token_lengths=token_lengths,
        eligible=eligible,
        split=splits,
        source_row=source_row,
    )

    eligible_train = splits[eligible] == "train"
    eligible_validation = splits[eligible] == "validation"
    train_text = set(sentences_array[eligible][eligible_train].tolist())
    validation_text = set(sentences_array[eligible][eligible_validation].tolist())
    audit = {
        "schema": "brainncm_legacy56_original_corpus_v1",
        "status": "passed",
        "evidence_label": "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
        "checkpoint_run_id": "56xy56zr",
        "checkpoint_epoch": 152,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "original_invocation": {
            "books": list(range(1, 9)),
            "set": "sentences",
            "embedding_type": "ADA",
            "seed": 49,
            "validation_group": "0:11:Sherlock1:2",
        },
        "book_train_rows": book_counts,
        "full_train_rows": full_train_rows,
        "full_validation_rows": full_validation_rows,
        "exported_rows_before_length_filter": len(dataset),
        "eligible_train_rows": int(eligible_train.sum()),
        "eligible_validation_rows": int(eligible_validation.sum()),
        "ineligible_over_48_tokens": int((~eligible).sum()),
        "maximum_tokens_with_eos": int(token_lengths.max()),
        "train_validation_exact_text_overlap_unique": len(train_text & validation_text),
        "split_overlap_rows": 0,
        "train_sentence_fingerprint": fingerprint_strings(sentences_array[eligible][eligible_train]),
        "validation_sentence_fingerprint": fingerprint_strings(sentences_array[eligible][eligible_validation]),
        "train_paired_cosine_mean": float(paired_cosine[splits == "train"].mean()),
        "train_paired_cosine_median": float(np.median(paired_cosine[splits == "train"])),
        "validation_paired_cosine_mean": float(paired_cosine[splits == "validation"].mean()),
        "validation_paired_cosine_median": float(np.median(paired_cosine[splits == "validation"])),
        "predictions_l2_normalized": True,
        "no_exact_generation": True,
        "test_session12_opened": False,
        "smoke_rows_per_split": args.smoke_rows_per_split,
    }
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "READY").write_text("ready\n")
    if not args.smoke_rows_per_split:
        result = {
            "status": "PASSED",
            "experiment_id": "NCM-017",
            "stage": "0-legacy-original-corpus-export",
            "evidence_label": "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
            "eligible_train_rows": int(eligible_train.sum()),
            "eligible_validation_rows": int(eligible_validation.sum()),
            "validation_paired_cosine_mean": float(paired_cosine[splits == "validation"].mean()),
            "no_exact_generation": True,
            "test_session12_opened": False,
        }
        (args.output_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        (args.output_dir / "PASSED.json").write_text(json.dumps(result, sort_keys=True) + "\n")
        files = {}
        for path in sorted(args.output_dir.iterdir()):
            if path.is_file() and path.name != "artifact_hashes.json":
                files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
        (args.output_dir / "artifact_hashes.json").write_text(
            json.dumps({"schema": "brainncm_asset_hashes_v1", "files": files}, indent=2, sort_keys=True) + "\n"
        )
    print(json.dumps(audit, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
