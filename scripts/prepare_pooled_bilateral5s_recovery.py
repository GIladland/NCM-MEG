#!/usr/bin/env python3
"""Operational recovery: audit a complete bilateral-5s raw/label asset view."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainncm.strict_content_words import strict_content_tokens


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if (
        manifest.get("experiment_id") != "NCM-083"
        or manifest.get("campaign") != "pooled_bilateral5s_cross_attention_recovery_v1"
        or manifest.get("stage") != "audit"
    ):
        raise ValueError("wrong audit registration")
    if not manifest["no_exact_generation"] or manifest["test_lock_state"] != "LOCKED_UNAVAILABLE":
        raise ValueError("forbidden generation input or test route")
    for name, record in manifest["parents"].items():
        path = Path(record["path"])
        if not path.is_file() or sha256(path) != record["sha256"]:
            raise ValueError(f"parent changed: {name}")
    source = Path(manifest["data"]["source_assets"])
    base = Path(manifest["data"]["base_assets"])
    original = Path(manifest["data"]["original_stage0"])
    source_audit = json.loads((source / "audit.json").read_text())
    expected_audit = {
        "rows": 11903,
        "sample_frequency": 250,
        "pre_seconds": 5.5,
        "extra_tail_seconds": 6.0,
        "padded_seconds": 23.0,
        "padded_samples": 5750,
        "prefix_boundary_clipped_rows": 0,
        "tail_boundary_clipped_rows": 0,
        "row_order_and_targets_unchanged": True,
        "confirmation_used_for_fitting": False,
        "confirmation_used_for_selection": False,
    }
    if any(source_audit.get(key) != value for key, value in expected_audit.items()):
        raise ValueError("bilateral-5s source audit changed")
    if sha256(source / "metadata.npz") != sha256(base / "metadata.npz"):
        raise ValueError("long-context metadata/row order changed")
    if sha256(base / "embedding_positions.npy") != "b5f1b246babbb7401218610db9e596a90627f32c7cf5185fe546a565172c83cd":
        raise ValueError("embedding-position labels changed")
    if sha256(base / "embeddings_ada.npy") != "233a2ef316b480b1fef040aea72051a6af3d1faa88fa59c1ae3c666b92ab1a94":
        raise ValueError("teacher-label ADA array changed")
    base_signals = json.loads((base / "signals.json").read_text())
    long_signals = json.loads((source / "signals.json").read_text())
    if base_signals["padded_samples"] != 2500 or long_signals["padded_samples"] != 5750:
        raise ValueError("unexpected padded window")
    if base_signals["sample_frequency"] != 250 or long_signals["sample_frequency"] != 250:
        raise ValueError("sample rate changed")
    if base_signals["channel_means"] != long_signals["channel_means"] or base_signals["channel_stds"] != long_signals["channel_stds"]:
        raise ValueError("normalization changed")
    base_rows, long_rows = base_signals["rows"], long_signals["rows"]
    if len(base_rows) != 11903 or len(long_rows) != 11903:
        raise ValueError("row count changed")
    identity_keys = ("group", "sentence", "normalized_sentence", "h5", "subject", "session", "task", "run")
    for index, (short, long) in enumerate(zip(base_rows, long_rows)):
        if any(short[key] != long[key] for key in identity_keys):
            raise ValueError(f"row identity changed at {index}")
        if long["base_start_sample"] != short["start_sample"] or long["base_end_sample"] != short["end_sample"]:
            raise ValueError(f"base crop binding changed at {index}")
        if long["window_pre_samples"] != 1375 or long["window_extra_tail_samples"] != 1500:
            raise ValueError(f"long crop duration changed at {index}")

    train = np.load(original / "train_indices.npy")
    validation = np.load(base / "validation_indices.npy")
    with np.load(base / "metadata.npz", allow_pickle=True) as archive:
        sentences = np.asarray(archive["sentence"]).astype(str)
        groups = np.asarray(archive["group"]).astype(str)
    if (
        len(train) != 11315 or len(validation) != 400
        or set(map(int, train)) & set(map(int, validation))
        or set(groups[train]) & set(groups[validation])
    ):
        raise ValueError("training/validation split changed")
    if set(groups[validation]) != {"0:11:Sherlock1:2", "0:12:Sherlock1:2", "0:6:Sherlock8:1"}:
        raise ValueError("historical development groups changed")

    verbs = set("was were had said has have is are did do does could would will saw went came found took asked looked told felt seemed knew thought".split())
    header = re.compile(r"^(chapter\b|book\s+[ivxlcdm0-9]+\b|the adventure of\b|the adventures of\b|sherlock holmes\b)", re.I)

    def eligible(index: int) -> bool:
        words = re.findall(r"[a-z]+", sentences[index].lower())
        return len(words) >= 10 and len(strict_content_tokens(sentences[index])) >= 3 and bool(set(words) & verbs) and not header.search(sentences[index])

    rank = lambda index: hashlib.sha256(f"82:{index}:{sentences[index]}".encode()).hexdigest()
    by_group: dict[str, list[int]] = {}
    for index in sorted((int(i) for i in train if eligible(int(i))), key=rank):
        by_group.setdefault(groups[index], []).append(index)
    selected: list[int] = []
    used: set[str] = set()
    for group in sorted(by_group, key=lambda value: hashlib.sha256(("82:" + value).encode()).hexdigest()):
        pair: list[tuple[int, str]] = []
        for index in by_group[group]:
            key = " ".join(re.findall(r"[a-z0-9']+", sentences[index].lower()))
            if key not in used and key not in [value for _, value in pair]:
                pair.append((index, key))
            if len(pair) == 2:
                break
        if len(pair) == 2:
            selected.extend(index for index, _ in pair)
            used.update(value for _, value in pair)
        if len(selected) == 32:
            break
    if len(selected) != 32:
        raise ValueError("cannot construct fixed narrative capacity panels")

    if args.preflight_only:
        print("NCM-083 bilateral-5s recovery asset preflight passed", flush=True)
        return
    output = Path(manifest["artifact_root"])
    if output.exists():
        raise FileExistsError(output)
    assets = output / "assets"
    assets.mkdir(parents=True)
    for name in ("signals.json", "metadata.npz", "audit.json"):
        shutil.copy2(source / name, assets / name)
    for name in ("embedding_positions.npy", "embeddings_ada.npy"):
        shutil.copy2(base / name, assets / name)
    np.save(output / "train_indices.npy", train)
    np.save(output / "capacity4_indices.npy", np.asarray(selected[:4]))
    np.save(output / "capacity32_indices.npy", np.asarray(selected))
    np.save(assets / "validation_indices.npy", validation)
    audit = {
        "experiment_id": "NCM-083",
        "manifest_sha256": sha256(args.manifest),
        "source_asset": str(source),
        "source_asset_role": "audited raw-MEG crop metadata plus unchanged training-label lookup arrays; no fitted ELF model or prediction is reused",
        "operational_recovery": "Adds the two unchanged teacher-label lookup arrays omitted by the failed NCM-077 asset view; no scientific input, row, split, target, or model change.",
        "rows": 11903,
        "train_rows": 11315,
        "historical_development_rows": 400,
        "recording_overlap": 0,
        "added_prefix_seconds": 5.0,
        "added_suffix_seconds": 5.0,
        "total_prefix_seconds": 5.5,
        "total_extra_tail_seconds": 6.0,
        "padded_samples": 5750,
        "boundary_clipped_rows": 0,
        "row_order_and_targets_unchanged": True,
        "normalization_unchanged": True,
        "capacity4_rows": selected[:4],
        "capacity32_rows": selected,
        "confirmation_rows_read_for_model_or_scoring": 0,
        "prospective_test_opened": False,
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    files = {
        str(path.relative_to(output)): sha256(path)
        for path in sorted(output.rglob("*")) if path.is_file() and path.name != "READY.json"
    }
    (output / "READY.json").write_text(json.dumps({
        "status": "PASSED", "manifest_sha256": sha256(args.manifest), "files": files,
    }, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
