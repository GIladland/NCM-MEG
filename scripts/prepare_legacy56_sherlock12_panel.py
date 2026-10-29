#!/usr/bin/env python3
"""Prepare the corrected 425-row Sherlock1 sessions 11/12 predicted-ADA panel."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from audit_legacy56_corpus import atomic_json, sha256  # noqa: E402


def load_event_sentences(path: Path) -> list[str]:
    """Read only sentence labels and set membership, never target embeddings."""
    with zipfile.ZipFile(path) as archive:
        with archive.open("set.npy") as handle:
            sets = np.load(handle, allow_pickle=True)
        with archive.open("lexical_element.npy") as handle:
            texts = np.load(handle, allow_pickle=True)
    return [
        value.decode() if isinstance(value, bytes) else str(value)
        for value, kind in zip(texts, sets)
        if (kind.decode() if isinstance(kind, bytes) else str(kind)).casefold() == "sentences"
    ]


def load_cached_predictions(source_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    sentences: list[str] = []
    predicted: list[list[float]] = []
    for part in range(10):
        path = source_dir / f"semantic_vectors_{part}.csv"
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["Sentence", "Predicted Vector", "Target Vector"]:
                raise ValueError(f"unexpected cached schema: {path}: {reader.fieldnames}")
            for row in reader:
                sentences.append(row["Sentence"])
                # Target Vector is deliberately never parsed or written.
                predicted.append(ast.literal_eval(row["Predicted Vector"]))
    values = np.asarray(predicted, dtype=np.float32)
    if values.shape != (425, 1536) or not np.isfinite(values).all():
        raise ValueError(f"invalid cached prediction matrix: {values.shape}")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("zero predicted ADA")
    return np.asarray(sentences, dtype=str), values / norms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--events-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if (manifest["experiment_id"], manifest["stage"]) != ("NCM-043", "0-sherlock12-panel"):
        raise ValueError("wrong registered panel preparation")

    from tokenizers import Tokenizer
    import wandb

    out = Path(manifest["artifact_root"])
    out.mkdir(parents=True, exist_ok=False)
    run = wandb.init(project=manifest["wandb"]["project"], group=manifest["wandb"]["group"],
                     name=manifest["wandb"]["run_name"], id=manifest["wandb"]["run_id"],
                     resume="never", config=manifest)
    event_paths = {
        session: args.events_dir / f"sub-0_ses-{session}_task-Sherlock1_run-2_semantic_vectors.npz"
        for session in (11, 12)
    }
    source = {session: load_event_sentences(path) for session, path in event_paths.items()}
    if {session: len(rows) for session, rows in source.items()} != {11: 217, 12: 208}:
        raise ValueError("registered session sentence counts changed")
    cached_sentences, predicted = load_cached_predictions(args.source_dir)
    source_counter = Counter(source[11]) + Counter(source[12])
    if Counter(cached_sentences.tolist()) != source_counter or len(source_counter) != 425:
        raise ValueError("cached predictions are not exactly the sessions 11/12 sentence multiset")
    if set(source[11]) & set(source[12]):
        raise ValueError("session assignment is ambiguous due to shared sentence text")
    session_by_sentence = {sentence: session for session, rows in source.items() for sentence in rows}
    sessions = np.asarray([session_by_sentence[text] for text in cached_sentences], dtype=np.int64)

    tokenizer = Tokenizer.from_file(str(args.tokenizer_dir / "tokenizer.json"))
    lengths = np.asarray([len(row.ids) + 1 for row in tokenizer.encode_batch(cached_sentences.tolist())], dtype=np.int64)
    if np.any(lengths > 48):
        raise ValueError("registered panel unexpectedly contains overlength targets")
    groups = np.asarray([f"0:{session}:Sherlock1:2" for session in sessions], dtype=str)
    np.savez_compressed(
        out / "predicted_ada_matched.npz",
        input_embeddings=predicted,
        sentence=cached_sentences,
        subject=np.full(425, "0", dtype=str),
        session=sessions.astype(str),
        task=np.full(425, "Sherlock1", dtype=str),
        run=np.full(425, "2", dtype=str),
        group=groups,
        source_row=np.arange(425, dtype=np.int64),
        split=np.full(425, "historical_diagnostic", dtype=str),
        gpt2_tokens_with_eos=lengths,
        condition_source=np.full(425, "56xy56zr_epoch152_MEG_predicted_ADA", dtype=str),
    )
    digest = sha256(args.manifest)
    audit = {
        "schema": "brainncm_legacy56_sherlock12_panel_v1",
        "status": "passed",
        "experiment_id": "NCM-043",
        "evidence_label": "ENCODER_UNSEEN_HISTORICALLY_EXPOSED_DIAGNOSTIC",
        "manifest_sha256": digest,
        "rows": 425,
        "session_rows": {"11": 217, "12": 208},
        "unique_sentences": 425,
        "split_overlap_rows": 0,
        "test_session12_opened": True,
        "opening_authorization": manifest["user_override"],
        "cached_multiset_matches_source_events": True,
        "shared_sentence_text_between_sessions": 0,
        "conditioning_pack_contains_target_ada": False,
        "target_ada_parsed": False,
        "no_exact_generation": True,
        "maximum_tokens_with_eos": int(lengths.max()),
        "predictions_l2_normalized": True,
        "source_event_sha256": {str(k): sha256(v) for k, v in event_paths.items()},
        "panel_sha256": sha256(out / "predicted_ada_matched.npz"),
        "wandb_url": run.url,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    atomic_json(out / "audit.json", audit)
    result = {"status": "PASSED", **{k: audit[k] for k in (
        "experiment_id", "evidence_label", "rows", "session_rows", "manifest_sha256",
        "panel_sha256", "no_exact_generation", "wandb_url", "slurm_job_id")}}
    atomic_json(out / "result.json", result)
    atomic_json(out / "PASSED.json", result)
    (out / "READY").write_text("ready\n")
    run.summary.update(result)
    run.finish()
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
