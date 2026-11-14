#!/usr/bin/env python3
"""Collect existing seed82 loss telemetry without inference or protected data."""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FULL = [("O768", 265), ("O3072", 273), ("DIRECT", 281), ("T5O768", 289)]
ABLATIONS = {
    "NAD_COMBINED": [("smoke", 295), ("capacity4", 296), ("capacity32", 297), ("full60", 298)],
    "NAD_POOLED": [("smoke", 303), ("capacity4", 304), ("capacity32", 305), ("full60", 306)],
    "NAD_TEMPORAL": [("smoke", 311), ("capacity4", 312), ("capacity32", 313), ("full60", 314)],
    "NAD_CONTRASTIVE": [("smoke", 319), ("capacity4", 320), ("capacity32", 321), ("full60", 322)],
}


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_bytes().splitlines():
        try:
            rows.append(json.loads(line))
        except (UnicodeDecodeError, ValueError):
            pass
    return rows


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact_training(row):
    means = row["complete_epoch_means"]
    keep = [
        "code_CE", "token_CE", "cosine", "contrastive", "strict_presence",
        "weighted_code_CE", "weighted_cosine", "weighted_contrastive",
        "weighted_strict_presence", "total",
    ] + [f"level{i}_CE" for i in range(9)]
    return {
        "epoch": row["epoch"], "update": row["update"], "rows": row["rows"],
        "means": {key: means[key] for key in keep if key in means},
    }


def compact_loss(row):
    absolute = row["validation278"]["pooled"]["absolute_NLL"]
    return {
        "epoch": row["epoch"], "update": row["update"], "reduction": row["reduction"],
        "validation": {key: value["aggregate"] for key, value in absolute.items()},
        "training32_probe": row["training32_eval_probe"]["pooled"]["absolute_NLL"]["matched"]["aggregate"],
        "levels_or_token_row_mean": {
            key: value.get("levels_or_token_row_mean") for key, value in absolute.items()
        },
        "manifest_sha256": row["manifest_sha256"],
        "model_state_sha256": row["model_state_sha256"],
    }


def downsample(rows, maximum=1200):
    if len(rows) <= maximum:
        return rows
    indexes = {round(i * (len(rows) - 1) / (maximum - 1)) for i in range(maximum)}
    return [row for i, row in enumerate(rows) if i in indexes]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = {
        "observed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "new_inference": False,
        "confirmation_opened": False,
        "training_seed": 82,
        "seed83_deferred": True,
        "full_corpus": {},
        "ablations": {},
    }
    for name, eid in FULL:
        folder = ROOT / f"artifacts/NCM-{eid}"
        training_path = folder / "training_epoch_means.jsonl"
        training = read_jsonl(training_path)
        losses = [read_json(path) for path in sorted(folder.glob("loss_epoch_*.json"))]
        manifest_path = ROOT / f"experiment-manifests/NCM-{eid}.json"
        manifest = read_json(manifest_path)
        output["full_corpus"][name] = {
            "experiment": f"NCM-{eid}",
            "target_epochs": 60,
            "target_updates": manifest["updates"],
            "training": [compact_training(row) for row in training],
            "validation": [compact_loss(row) for row in losses],
            "training_source": str(training_path),
            "training_source_sha256": sha256(training_path),
            "manifest_sha256": sha256(manifest_path),
        }
    for family, stages in ABLATIONS.items():
        output["ablations"][family] = []
        for stage, eid in stages:
            folder = ROOT / f"artifacts/NCM-{eid}"
            training_path = folder / "training_epoch_means.jsonl"
            training = read_jsonl(training_path)
            result_path = folder / "result.json"
            result = read_json(result_path) if result_path.exists() else None
            output["ablations"][family].append({
                "stage": stage,
                "experiment": f"NCM-{eid}",
                "started": folder.exists(),
                "completed": result is not None,
                "result_status": result.get("status") if result else None,
                "training_records_total": len(training),
                "training": [compact_training(row) for row in downsample(training)],
                "training_source_sha256": sha256(training_path) if training_path.exists() else None,
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "observed_at_utc": output["observed_at_utc"],
        "full_latest_epochs": {
            key: value["training"][-1]["epoch"] for key, value in output["full_corpus"].items()
        },
        "ablation_latest": {
            key: next((stage["stage"] for stage in reversed(value) if stage["started"]), None)
            for key, value in output["ablations"].items()
        },
    }))


if __name__ == "__main__":
    main()
