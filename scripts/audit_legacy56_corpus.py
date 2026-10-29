#!/usr/bin/env python3
"""Read-only inventory of the original training corpus; never opens sessions 11/12."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brainncm.legacy56_policy import (PREPROCESSING, allowed_keys, assert_allowed,
                                    assign_splits, development_groups, resolve_window)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def paths(root, key):
    assert_allowed(key)
    subject, session, task, run = key
    base = Path(root) / task / "derivatives"
    stem = f"sub-{subject}_ses-{session}_task-{task}_run-{run}"
    return (base / "events" / f"{stem}_semantic_vectors.npz",
            base / "serialised" / f"{stem}_proc-{PREPROCESSING}_meg.h5")


def inventory(root, output, tokenizer_dir):
    import h5py
    import numpy as np
    from tokenizers import Tokenizer
    output.mkdir(parents=True, exist_ok=False)
    # Tokenizer-only inventory must not import CUDA/torch on a login node.
    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    rows, recordings = [], []
    normalization = {}
    for key in allowed_keys():
        events, signal = paths(root, key)
        # Both paths must exist. No fallback, download, canonical-file writes, or missing-run skip.
        if not events.is_file() or not signal.is_file():
            raise FileNotFoundError(f"missing required training recording: {key}: {events}, {signal}")
        with np.load(events, allow_pickle=True) as z:
            sets = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in z["set"]])
            indices = np.flatnonzero(np.char.lower(sets) == "sentences")
            text = z["lexical_element"]
            start, end = z["start_times"], z["end_times"]
            # Exact ADA values are intentionally never loaded, even for geometry diagnostics.
            if not len(indices):
                raise ValueError(f"no sentence rows for {key}")
            with h5py.File(signal, "r") as f:
                data = f["data"]
                means = np.asarray(data.attrs["channel_means"])
                stds = np.asarray(data.attrs["channel_stds"])
                sfreq = float(f.attrs["sample_frequency"])
                shape = list(data.shape)
                if shape[0] != 306 or sfreq != 250 or not np.isfinite(means).all() or not np.isfinite(stds).all() or (stds <= 0).any():
                    raise ValueError(f"invalid signal metadata/statistics: {key}")
            group = ":".join(key)
            normalization[group] = {"mean": means.tolist(), "std": stds.tolist(), "samples": shape[1]}
            stat = signal.stat()
            recordings.append({"key": list(key), "group": group, "rows": len(indices),
                               "events_path": str(events), "events_sha256": sha256(events),
                               "signal_path": str(signal), "signal_bytes": stat.st_size,
                               "signal_mtime_ns": stat.st_mtime_ns, "signal_shape": shape,
                               "sfreq": sfreq, "signal_hash_scope": "metadata and saved statistics; not full raw-file SHA256"})
            for i in indices:
                sentence = text[i].decode() if isinstance(text[i], bytes) else str(text[i])
                onset, offset = int(np.rint(float(start[i]) * sfreq)), int(np.rint(float(end[i]) * sfreq))
                original_onset, original_offset = onset, offset
                onset, offset = resolve_window(onset, offset, shape[1])
                if not sentence.strip():
                    raise ValueError(f"empty sentence {key} row {i}")
                tokens = len(tokenizer.encode(sentence, add_special_tokens=False).ids) + 1
                rows.append({"source_row": len(rows), "event_row": int(i), "group": group,
                             "subject": key[0], "session": key[1], "task": key[2], "run": key[3],
                             "onset": onset, "offset": offset, "sentence": sentence,
                             "original_onset": original_onset, "original_offset": original_offset,
                             "window_adjusted": (onset, offset) != (original_onset, original_offset),
                             "gpt2_tokens_with_eos": tokens, "length_eligible": tokens <= 48})
        print(f"inventoried {group}: {len(indices)} sentence rows", flush=True)
    splits = assign_splits(rows)
    for row, split in zip(rows, splits):
        row["split"] = split
    # Freeze deterministic, narrative capacity rows from train only, before any predictions.
    candidates = [r for r in rows if r["split"] == "train" and r["length_eligible"]
                  and len(r["sentence"].split()) >= 8
                  and not any(t in r["sentence"].lower().split() for t in ("chapter", "volume", "contents"))]
    candidates.sort(key=lambda r: hashlib.sha256(f"82:{r['group']}:{r['event_row']}".encode()).hexdigest())
    selected, texts = [], set()
    # Round-robin across recordings to avoid one-recording-only capacity panels.
    groups = sorted({r["group"] for r in candidates})
    buckets = {g: [r for r in candidates if r["group"] == g] for g in groups}
    while len(selected) < 32:
        progress = False
        for g in groups:
            while buckets[g]:
                r = buckets[g].pop(0)
                if r["sentence"] not in texts:
                    selected.append(r["source_row"]); texts.add(r["sentence"]); progress = True
                    break
            if len(selected) == 32:
                break
        if not progress:
            raise ValueError("insufficient distinct narrative training rows")
    np.save(output / "capacity4_source_rows.npy", np.asarray(selected[:4], dtype=np.int64))
    np.save(output / "capacity32_source_rows.npy", np.asarray(selected, dtype=np.int64))
    atomic_json(output / "recordings.json", recordings)
    atomic_json(output / "rows.json", rows)
    atomic_json(output / "normalization.json", normalization)
    counts = Counter(r["split"] for r in rows)
    eligible = Counter(r["split"] for r in rows if r["length_eligible"])
    dev_counts = Counter(r["group"] for r in rows if r["split"] == "validation" and r["length_eligible"])
    if len(dev_counts) != 8 or min(dev_counts.values()) < 2:
        raise ValueError("development recording eligibility failed")
    audit = {"status": "passed", "schema": "brainncm_legacy56_training_inventory_v1",
             "split_overlap_rows": 0, "test_session12_opened": False,
             "excluded_sherlock1_sessions": [11, 12], "excluded_recordings_opened": False,
             "historical_exposure": {"session11": "development-exposed, including NCM-017/019",
                                     "session12": "older ELF records describe development exposure; no new access"},
             "inventory_rows": len(rows), "recordings": len(recordings),
             "by_book": dict(Counter(r["task"] for r in rows)), "split_rows": dict(counts),
             "length_eligible_split_rows": dict(eligible), "train_rows": eligible["train"],
             "validation_rows": eligible["validation"], "development_groups": development_groups(),
             "length_excluded_rows": sum(not r["length_eligible"] for r in rows),
             "legacy_boundary_adjusted_rows": sum(r["window_adjusted"] for r in rows),
             "legacy_signal_cap_2500_rows": sum(r["offset"] - r["onset"] > 2500 for r in rows),
             "length_policy": "Preserve all predictions; NCM uses <=48 GPT-2 tokens including EOS, no truncation",
             "text_overlap_policy": "Purge normalized exact text and >=.8 five-gram Jaccard (>=8 words) from training against development",
             "prediction_provenance": "original_encoder_in_sample_training_recordings",
             "evidence_label": "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
             "normalization": "Original per-book pooled original-training-recording saved H5 channel statistics; excludes Sherlock1 11/12. Includes encoder-fitted downstream-development recordings; diagnostic only.",
             "files": {n: sha256(output / n) for n in ("rows.json", "recordings.json", "normalization.json", "capacity4_source_rows.npy", "capacity32_source_rows.npy")}}
    atomic_json(output / "audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokenizer-dir", type=Path, required=True)
    a = p.parse_args()
    inventory(a.root, a.output, a.tokenizer_dir)
