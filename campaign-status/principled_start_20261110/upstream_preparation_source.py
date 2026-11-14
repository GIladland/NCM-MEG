#!/usr/bin/env python3
"""Build sentence-aligned MEG, ADA, and one-word targets for PBD-001."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from brainmosaic_sherlock_chunks import spans, tokens
from export_event_sentence_embeddings import STOP_WORDS
from prepare_sherlock_meg2sem_ada import api_key, embed


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--development-groups",
        nargs="+",
        default=[
            "0:11:Sherlock1:2",
            "0:12:Sherlock1:2",
            "0:6:Sherlock8:1",
        ],
    )
    parser.add_argument("--confirmation-group", default="0:12:Sherlock9:1")
    parser.add_argument("--sample-frequency", type=int, default=250)
    parser.add_argument("--tail-seconds", type=float, default=0.5)
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--min-train-word-frequency", type=int, default=5)
    parser.add_argument("--min-train-rows", type=int, default=8000)
    parser.add_argument("--model", default="text-embedding-ada-002")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--normalization-workers", type=int, default=1)
    return parser.parse_args()


def normalized(text: str) -> str:
    return " ".join(tokens(text))


def content_tokens(text: str) -> list[str]:
    return [
        word
        for word in tokens(text)
        if word not in STOP_WORDS and len(word.replace("'", "")) > 2
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def h5_for_events(path: Path) -> Path:
    name = path.name.removesuffix("_events.tsv") + "_proc-bads+headpos+sss+notch+bp+ds_meg.h5"
    return path.parent.parent / "serialised" / name


def sentence_times(path: Path) -> dict[str, tuple[str, float, float]]:
    grouped: dict[str, list[tuple[float, float, str]]] = {}
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if (row.get("kind") or "").strip() != "word":
                continue
            sentence_id = (row.get("sentenceidx") or "").strip()
            segment = (row.get("segment") or "").strip()
            if not sentence_id or not segment:
                continue
            try:
                start = float(row["timemeg"])
                duration = float(row["duration"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
                continue
            grouped.setdefault(sentence_id, []).append((start, duration, segment))
    result = {}
    for sentence_id, values in grouped.items():
        values.sort(key=lambda item: item[0])
        result[sentence_id] = (
            " ".join(item[2] for item in values),
            values[0][0],
            max(item[0] + item[1] for item in values),
        )
    return result


def choose_anchor_words(
    sentence_vectors: np.ndarray,
    candidates: list[list[str]],
    vocabulary: list[str],
    word_vectors: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Choose the most sentence-ADA-aligned eligible content word per row."""
    position = {word: index for index, word in enumerate(vocabulary)}
    chosen_indices, chosen_words = [], []
    for sentence, words in zip(sentence_vectors, candidates):
        eligible = sorted({position[word] for word in words if word in position})
        if not eligible:
            raise ValueError("row has no eligible content word")
        scores = word_vectors[eligible] @ sentence
        selected = eligible[int(np.argmax(scores))]
        chosen_indices.append(selected)
        chosen_words.append(vocabulary[selected])
    return np.asarray(chosen_indices, dtype=np.int64), chosen_words


def embed_batches(
    *,
    key: str,
    texts: list[str],
    model: str,
    batch_size: int,
    max_retries: int,
    output: Path,
) -> np.ndarray:
    values = np.lib.format.open_memmap(
        output, mode="w+", dtype=np.float32, shape=(len(texts), 1536)
    )
    prompt_tokens = 0
    for start in range(0, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        batch, used = embed(key, texts[start:end], model, max_retries)
        if batch.shape != (end - start, 1536) or not np.isfinite(batch).all():
            raise ValueError(f"invalid embedding batch {start}:{end}: {batch.shape}")
        values[start:end] = batch
        values.flush()
        prompt_tokens += used
        print(f"embedded {output.name} {end}/{len(texts)}", flush=True)
    return np.asarray(values)


def recording_channel_stats(data, *, chunk_samples: int = 25_000) -> tuple[np.ndarray, np.ndarray, str]:
    """Read cached stats when present, otherwise compute exact streamed moments."""
    if "channel_means" in data.attrs and "channel_stds" in data.attrs:
        mean = np.asarray(data.attrs["channel_means"], dtype=np.float64)
        std = np.asarray(data.attrs["channel_stds"], dtype=np.float64)
        source = "cached_h5_attributes"
    else:
        total = np.zeros(data.shape[0], dtype=np.float64)
        total_square = np.zeros(data.shape[0], dtype=np.float64)
        for start in range(0, data.shape[1], chunk_samples):
            block = np.asarray(data[:, start : start + chunk_samples], dtype=np.float64)
            total += block.sum(axis=1)
            total_square += np.square(block).sum(axis=1)
        mean = total / data.shape[1]
        variance = np.maximum(total_square / data.shape[1] - np.square(mean), 0.0)
        std = np.sqrt(variance)
        source = "streamed_full_recording_moments"
    if mean.shape != (306,) or std.shape != (306,) or np.any(std <= 0):
        raise ValueError("invalid recording channel statistics")
    return mean, std, source


def recording_path_stats(path: str) -> tuple[int, np.ndarray, np.ndarray, str]:
    """Compute one recording's moments in a worker process."""
    import h5py

    with h5py.File(path, "r") as source:
        data = source["data"]
        mean, std, stats_source = recording_channel_stats(data)
        return data.shape[1], mean, std, stats_source


def main() -> None:
    import h5py

    args = arguments()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to reuse {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    inventory = [json.loads(line) for line in args.inventory.read_text().splitlines() if line]
    timing_cache: dict[Path, dict[str, tuple[str, float, float]]] = {}
    prepared, drop = [], Counter()
    for source in inventory:
        event_path = Path(source["path"])
        if event_path not in timing_cache:
            timing_cache[event_path] = sentence_times(event_path)
        timing = timing_cache[event_path]
        item = timing.get(str(source["sentence_id"]))
        if item is None:
            drop["missing_timing"] += 1
            continue
        observed, start, word_end = item
        if normalized(observed) != normalized(str(source["sentence"])):
            drop["text_mismatch"] += 1
            continue
        end = word_end + args.tail_seconds
        if not 0 < end - start <= args.max_seconds:
            drop["duration"] += 1
            continue
        h5 = h5_for_events(event_path)
        if not h5.is_file():
            drop["missing_h5"] += 1
            continue
        group = f"{source['subject']}:{source['session']}:{source['task']}:{source['run']}"
        prepared.append(
            {
                **source,
                "domain": "sherlock",
                "group": group,
                "h5": str(h5),
                "start_seconds": start,
                "end_seconds": end,
                "start_sample": int(round(start * args.sample_frequency)),
                "end_sample": int(math.ceil(end * args.sample_frequency)),
            }
        )

    groups = np.asarray([row["group"] for row in prepared])
    sentences = np.asarray([row["sentence"] for row in prepared])
    if args.confirmation_group in args.development_groups:
        raise ValueError("confirmation group must not be a development group")
    development = np.flatnonzero(np.isin(groups, args.development_groups))
    confirmation = np.flatnonzero(groups == args.confirmation_group)
    if not len(development) or not len(confirmation):
        raise ValueError(
            f"held groups absent: development={len(development)} confirmation={len(confirmation)}"
        )
    held = np.concatenate([development, confirmation])
    held_text = {normalized(sentences[index]) for index in held}
    held_grams = set().union(*(spans(tokens(text)) for text in held_text))
    candidate_train = np.flatnonzero(
        ~np.isin(groups, args.development_groups + [args.confirmation_group])
    )
    train = np.asarray(
        [
            index
            for index in candidate_train
            if normalized(sentences[index]) not in held_text
            and not (spans(tokens(sentences[index])) & held_grams)
        ],
        dtype=np.int64,
    )

    frequency: Counter[str] = Counter()
    per_row_words = [content_tokens(sentence) for sentence in sentences]
    for index in train:
        frequency.update(set(per_row_words[int(index)]))
    vocabulary = sorted(
        word for word, count in frequency.items() if count >= args.min_train_word_frequency
    )
    allowed = set(vocabulary)
    keep = np.asarray(
        [bool(set(words) & allowed) for words in per_row_words], dtype=bool
    )
    old_to_new = np.full(len(prepared), -1, dtype=np.int64)
    kept_old = np.flatnonzero(keep)
    old_to_new[kept_old] = np.arange(len(kept_old))
    rows = [prepared[int(index)] for index in kept_old]
    sentences = sentences[kept_old]
    per_row_words = [per_row_words[int(index)] for index in kept_old]
    train = old_to_new[train[keep[train]]]
    development = old_to_new[development[keep[development]]]
    confirmation = old_to_new[confirmation[keep[confirmation]]]
    if len(train) < args.min_train_rows:
        raise RuntimeError(
            f"Only {len(train):,} training rows survive the full audit; "
            f"required at least {args.min_train_rows:,}."
        )

    recording_paths = sorted({rows[int(index)]["h5"] for index in train})
    counts, means, variances = [], [], []
    normalization_sources: Counter[str] = Counter()
    with ProcessPoolExecutor(max_workers=args.normalization_workers) as pool:
        for path, result in zip(recording_paths, pool.map(recording_path_stats, recording_paths)):
            try:
                count, mean, std, stats_source = result
            except ValueError as error:
                raise ValueError(f"invalid normalization metadata in {path}") from error
            counts.append(count)
            means.append(mean)
            variances.append(std**2)
            normalization_sources[stats_source] += 1
            print(f"normalization {len(counts)}/{len(recording_paths)} {stats_source} {path}", flush=True)
    count_array = np.asarray(counts, dtype=np.float64)
    means_array = np.stack(means)
    variances_array = np.stack(variances)
    pooled_mean = np.average(means_array, axis=0, weights=count_array)
    pooled_std = np.sqrt(
        np.average(
            variances_array + (means_array - pooled_mean) ** 2,
            axis=0,
            weights=count_array,
        )
    )

    key = api_key(args.api_key_file)
    sentence_vectors = embed_batches(
        key=key,
        texts=sentences.tolist(),
        model=args.model,
        batch_size=args.batch_size,
        max_retries=args.max_retries,
        output=args.output_dir / "embeddings_ada.npy",
    )
    word_vectors = embed_batches(
        key=key,
        texts=vocabulary,
        model=args.model,
        batch_size=args.batch_size,
        max_retries=args.max_retries,
        output=args.output_dir / "word_embeddings_ada.npy",
    )
    selected_word_indices, selected_words = choose_anchor_words(
        sentence_vectors, per_row_words, vocabulary, word_vectors
    )

    np.save(args.output_dir / "embedding_positions.npy", np.arange(len(rows), dtype=np.int64))
    np.save(args.output_dir / "train_indices.npy", train)
    np.save(args.output_dir / "validation_indices.npy", development)
    np.save(args.output_dir / "confirmation_indices.npy", confirmation)
    np.save(args.output_dir / "selected_word_indices.npy", selected_word_indices)
    np.savez_compressed(
        args.output_dir / "content_probe.npz",
        words=np.asarray(vocabulary),
        vectors=word_vectors.astype(np.float32),
        train_frequency=np.asarray([frequency[word] for word in vocabulary], dtype=np.int64),
        selected_word_indices=selected_word_indices,
        selected_words=np.asarray(selected_words),
    )
    np.savez_compressed(
        args.output_dir / "metadata.npz",
        sentence=sentences,
        domain=np.full(len(rows), "sherlock"),
        group=np.asarray([row["group"] for row in rows]),
    )
    manifest = {
        "rows": rows,
        "channel_means": pooled_mean.tolist(),
        "channel_stds": pooled_std.tolist(),
        "normalization": (
            "pooled recording statistics from training recordings only; excludes "
            f"{', '.join(args.development_groups)} and {args.confirmation_group}"
        ),
        "sample_frequency": args.sample_frequency,
        "padded_samples": int(round(args.max_seconds * args.sample_frequency)),
    }
    (args.output_dir / "signals.json").write_text(json.dumps(manifest) + "\n")
    audit = {
        "schema": "pbd001_simple_sentence_meg2sem_v1",
        "inventory": str(args.inventory),
        "inventory_sha256": sha256(args.inventory),
        "input_rows": len(inventory),
        "aligned_rows_before_word_filter": len(prepared),
        "rows": len(rows),
        "train_rows": int(len(train)),
        "development_rows": int(len(development)),
        "confirmation_rows": int(len(confirmation)),
        "development_groups": args.development_groups,
        "confirmation_group": args.confirmation_group,
        "word_vocabulary": len(vocabulary),
        "min_train_word_frequency": args.min_train_word_frequency,
        "target_rule": "eligible content word with maximum exact-sentence-ADA cosine",
        "embedding_model": args.model,
        "embedding_dimension": 1536,
        "normalization_recordings": len(recording_paths),
        "normalization_stat_sources": dict(normalization_sources),
        "drop_reasons": dict(drop),
        "confirmation_used_for_fitting": False,
        "confirmation_used_for_selection": False,
    }
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (args.output_dir / "READY").write_text("ready\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
