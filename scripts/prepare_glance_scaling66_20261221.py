"""Audit the frozen NCM-539 split for the existing GLANCE fixed-window recipe."""

from collections import Counter
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
IB2T = ROOT.parent / "IB2T"
OUTPUT = ROOT / "campaign-status/glance_scaling66_20261221"
BASELINE = "cdccf26fffbde6247733555aebaae821cebd6e2dfebff6ece09a80c00ba00400"
DEV_GROUPS = {"0:11:Sherlock1:2", "0:3:Sherlock9:1"}
HELD_GROUPS = {"0:12:Sherlock1:2", "0:6:Sherlock8:1", "0:11:Sherlock9:1"}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def checked(path, expected):
    payload = path.read_bytes()
    if sha(payload) != expected:
        raise ValueError(f"Frozen input changed: {path.name}")
    return payload


def split_view(asset, files, split, count):
    from ib2t.glance_fixed import fixed_windows
    from ib2t.glance_sherlock_data import SherlockSplit

    descriptor_path = asset / split / "signals.json"
    descriptor_hash = files[f"{split}/signals.json"]
    descriptor = json.loads(checked(descriptor_path, descriptor_hash))
    spans_path = asset / split / "source_spans.jsonl.gz"
    spans = gzip.decompress(checked(spans_path, files[f"{split}/source_spans.jsonl.gz"]))
    signals = descriptor["rows"]
    if len(signals) != count or descriptor["sample_frequency"] != 250:
        raise ValueError(f"Unexpected frozen {split} population or clock")
    role = "training" if split == "train" else "development"
    rows = []
    paths = set()
    for line, signal in zip(spans.splitlines(), signals, strict=True):
        span = json.loads(line)
        fields = ("group", "h5", "start_sample", "end_sample")
        if any(span[key] != signal[key] for key in fields):
            raise ValueError(f"Signal and transcript row identity disagree in {split}")
        group = signal["group"]
        start, end = signal["start_sample"], signal["end_sample"]
        speech_end = span["speech_end_sample"]
        text = span["exact_text"]
        if (group in HELD_GROUPS or (split == "train" and group in DEV_GROUPS)
                or signal["domain"] != "sherlock"
                or not 0 <= start < speech_end <= end
                or not isinstance(text, str) or not text.strip()):
            raise ValueError(f"Invalid or held-out {split} row")
        paths.add(Path(signal["h5"]))
        rows.append({"row_id": f"{role}:{span['span_id']}", "recording": group,
                     "role": role, "text": text, "crop_start_sample": start,
                     "crop_end_sample": end, "duration_seconds": (speech_end - start) / 250})
    if len({row["row_id"] for row in rows}) != count:
        raise ValueError(f"Duplicate span identifiers in {split}")
    normalizer = tuple(descriptor[key] for key in ("channel_means", "channel_stds", "normalization"))
    view = fixed_windows(SherlockSplit(role, descriptor_path, descriptor_hash, tuple(rows)))
    return view, normalizer, paths


def inodes(paths):
    return {(stat.st_dev, stat.st_ino) for stat in (path.stat() for path in paths)}


def encoded(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True) + "\n").encode()


def main():
    if not os.environ.get("SLURM_JOB_ID", "").isdecimal():
        raise ValueError("Run the cohort audit on an ARC CPU allocation")
    os.umask(0o077)
    sys.path.insert(0, str(IB2T / "src"))
    from ib2t.glance_fixed import FIXED_SAMPLES
    from ib2t.glance_retrieval import PROTOCOLS, build_candidate_protocol

    parent = json.loads(checked(ROOT / "experiment-manifests/NCM-539.json", BASELINE))
    asset = Path(parent["data_root"])
    ready = json.loads(checked(asset / "READY.json", parent["asset_ready_sha256"]))
    train, train_normalizer, train_paths = split_view(asset, ready["files"], "train", 66842)
    dev, dev_normalizer, dev_paths = split_view(asset, ready["files"], "validation", 1026)
    train_groups = {row["recording"] for row in train.split.rows}
    dev_groups = {row["recording"] for row in dev.split.rows}
    if (dev_groups != DEV_GROUPS or train_normalizer != dev_normalizer
            or train_groups & dev_groups or inodes(train_paths) & inodes(dev_paths)):
        raise ValueError("Frozen training and development normalizer or recording isolation changed")

    banks = {name: asdict(build_candidate_protocol(
        dev.rows, protocol=name, seed=82, candidate_count=50, allow_smaller=True,
        exclude_overlapping_crops=True)) for name in PROTOCOLS}
    selection = encoded({"training_positions": train.source_positions,
                         "development_positions": dev.source_positions, "candidate_banks": banks})
    receipt = {
        "status": "GLANCE_66K_FIXED_WINDOW_COHORT_AUDITED",
        "job_id": os.environ["SLURM_JOB_ID"], "baseline_manifest_sha256": BASELINE,
        "fixed_samples": FIXED_SAMPLES, "seed": 84,
        "splits": {view.split.role: {"source_rows": len(view.split.rows), "fixed_rows": len(view.rows),
                   "short_dropped": view.excluded_short, "overlap_dropped": view.excluded_overlap,
                   "recordings": len(Counter(row["recording"] for row in view.rows))}
                   for view in (train, dev)},
        "candidates": {name: {"queries": len(bank["queries"]), "sha256": sha(encoded(bank))}
                       for name, bank in banks.items()},
        "selection_sha256": sha(selection), "optimizer_updates": 0, "test_opened": False,
    }
    OUTPUT.mkdir(exist_ok=True)
    for name, content in (("fixed_cohort.private.json", selection), ("cohort_audit.json", encoded(receipt))):
        with (OUTPUT / name).open("xb") as stream:
            stream.write(content)
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
