#!/usr/bin/env python3
"""Audit and freeze row selections for the raw-MEG → NCM 60k campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--assets-dir", type=Path, required=True)
    p.add_argument("--xsum-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=82)
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    if manifest.get("experiment_id") != "NCM-046" or manifest.get("stage") != "0-raw-meg-assets":
        raise ValueError("wrong stage-0 manifest")
    if Path(manifest["artifact_root"]) != a.output_dir:
        raise ValueError("artifact root disagrees with manifest")
    if a.output_dir.exists():
        raise FileExistsError(a.output_dir)
    required = ["READY", "audit.json", "signals.json", "metadata.npz",
                "embeddings_ada.npy", "embedding_positions.npy",
                "train_indices.npy", "validation_indices.npy"]
    for name in required:
        if not (a.assets_dir / name).is_file():
            raise FileNotFoundError(a.assets_dir / name)

    from transformers import AutoTokenizer
    pre_tokenizer = AutoTokenizer.from_pretrained(a.xsum_dir / "gpt2", local_files_only=True)

    with np.load(a.assets_dir / "metadata.npz", allow_pickle=True) as z:
        sentences = np.asarray(z["sentence"]).astype(str)
        groups = np.asarray(z["group"]).astype(str)
    train = np.asarray(np.load(a.assets_dir / "train_indices.npy"), dtype=np.int64)
    validation = np.asarray(np.load(a.assets_dir / "validation_indices.npy"), dtype=np.int64)
    held = np.asarray([i for i in validation if groups[i].split(":")[2] == "Sherlock1"
                       and groups[i].split(":")[1] in {"11", "12"}], dtype=np.int64)
    if not len(held) or set(train) & set(held):
        raise ValueError("sessions11/12 separation failed")
    if {groups[i].split(":")[1] for i in held} != {"11", "12"}:
        raise ValueError("both sessions11/12 are required")

    def short(index: int) -> bool:
        return len(pre_tokenizer.encode(sentences[index])) + 1 <= 48

    eligible_train = np.asarray([i for i in train if short(int(i))], dtype=np.int64)
    eligible_held = np.asarray([i for i in held if short(int(i))], dtype=np.int64)
    held_text = {normalized(sentences[i]) for i in eligible_held}
    overlaps = np.asarray([i for i in eligible_train if normalized(sentences[i]) in held_text], dtype=np.int64)
    overlap_set = set(overlaps.tolist())
    eligible_train = np.asarray([i for i in eligible_train if int(i) not in overlap_set], dtype=np.int64)
    if len(eligible_train) < 32 or len(eligible_held) < 2:
        raise ValueError("insufficient eligible rows")

    # Seeded hash order makes the capacity panels deterministic and independent
    # of array ordering. The 32-row set spans as many recordings as possible.
    def rank(index: int) -> str:
        return hashlib.sha256(f"{a.seed}:{index}:{sentences[index]}".encode()).hexdigest()
    ordered = sorted(eligible_train.tolist(), key=rank)
    by_group: dict[str, list[int]] = {}
    for i in ordered:
        by_group.setdefault(groups[i], []).append(i)
    group_order = sorted(by_group, key=lambda g: hashlib.sha256(f"{a.seed}:{g}".encode()).hexdigest())
    selected32: list[int] = []
    cursor = 0
    while len(selected32) < 32:
        progress = False
        for group in group_order:
            if cursor < len(by_group[group]) and len(selected32) < 32:
                selected32.append(by_group[group][cursor]); progress = True
        if not progress:
            raise RuntimeError("could not select 32 rows")
        cursor += 1
    selected4 = selected32[:4]

    a.output_dir.mkdir(parents=True)
    np.save(a.output_dir / "train_indices.npy", eligible_train)
    np.save(a.output_dir / "held_sherlock1_sessions11_12_indices.npy", eligible_held)
    np.save(a.output_dir / "capacity4_indices.npy", np.asarray(selected4, dtype=np.int64))
    np.save(a.output_dir / "capacity32_indices.npy", np.asarray(selected32, dtype=np.int64))
    source_audit = json.loads((a.assets_dir / "audit.json").read_text())
    audit = {
        "schema": "raw_meg_conformer_ncm_60k_stage0_v1",
        "seed": a.seed,
        "source_asset": str(a.assets_dir),
        "source_asset_audit_sha256": sha256(a.assets_dir / "audit.json"),
        "source_rows": len(sentences),
        "source_train_rows": len(train),
        "eligible_train_rows": len(eligible_train),
        "held_rows": len(eligible_held),
        "held_by_session": {s: int(sum(groups[i].split(":")[1] == s for i in eligible_held)) for s in ("11", "12")},
        "excluded_exact_text_overlap_rows": len(overlaps),
        "capacity4_indices": selected4,
        "capacity32_indices": selected32,
        "train_groups": len(set(groups[eligible_train].tolist())),
        "held_groups": sorted(set(groups[eligible_held].tolist())),
        "token_rule": "GPT-2 tokens including EOS <=48",
        "excluded_sessions": [11, 12],
        "generation_inputs": "raw-MEG conformer predictions or registered controls only",
        "source_normalization_recordings": source_audit.get("normalization_recordings"),
        "historical_exposure": "sessions11/12 were used by prior PBD model selection; diagnostic only",
        "manifest_sha256": sha256(a.manifest),
    }
    (a.output_dir / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    hashes = {q.name: sha256(q) for q in sorted(a.output_dir.iterdir()) if q.is_file()}
    (a.output_dir / "READY.json").write_text(json.dumps({"status": "PASSED", "files": hashes}, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
