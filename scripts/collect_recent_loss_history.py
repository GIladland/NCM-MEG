#!/usr/bin/env python3
"""Read existing development artifacts and W&B losses; never fit or infer.

Run from the ARC project root with its existing Python environment. JSON is
written to stdout so the caller can retain it locally without a remote write.
"""
import argparse
import collections
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", type=int,
                        choices=[192, 204, 205, 226, 233, 237, 241, 247, 248, 250],
                        default=[192, 204, 205, 226, 233, 237, 241, 247, 248, 250])
    parser.add_argument("--skip-wandb", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    ids = args.ids
    result = {"observed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "scope": "Read-only existing training/development records; no new inference or protected data",
              "runs": {}, "loss_diagnostics": {}}
    for eid in ids:
        folder = root / f"artifacts/NCM-{eid}"
        manifest = json.loads((root / f"experiment-manifests/NCM-{eid}.json").read_text())
        run = {"experiment_id": eid, "wandb": manifest.get("wandb"), "epochs": []}
        for path in sorted(folder.glob("held_full_400_epoch_*.json")):
            data = json.loads(path.read_text())
            if len(data["targets"]) != 400:
                raise ValueError(f"Incomplete development panel: {path}")
            outputs = data["outputs"].get("matched", [])
            normalized = collections.Counter(" ".join(s.casefold().split()) for s in outputs)
            counts = sorted(normalized.values(), reverse=True)
            run["epochs"].append({
                "epoch": data["epoch"], "update": data["update"],
                "panel": str(path.relative_to(root)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "validation_teacher_forced_loss": data.get("validation_teacher_forced_loss"),
                "strict_f1": data["strict_f1"],
                "secondary_metrics": data.get("secondary_metrics"),
                "collapse_diagnostics": data.get("collapse_diagnostics"),
                "normalized_sentence_concentration_matched": {
                    "top1": sum(counts[:1]) / 400, "top5": sum(counts[:5]) / 400,
                    "top10": sum(counts[:10]) / 400,
                    "shared_output_rows_fraction": sum(c for c in counts if c > 1) / 400,
                    "unique_outputs": len(counts), "most_common": normalized.most_common(10)},
            })
        for name in ["result.json", "SEGMENT_COMPLETE.json"]:
            path = folder / name
            if path.exists():
                data = json.loads(path.read_text())
                run[name] = {k: data.get(k) for k in ["status", "updates_completed", "update",
                    "epochs_traversed", "train_losses", "endpoint_metrics"] if k in data}
        result["runs"][str(eid)] = run
    try:
        if args.skip_wandb:
            raise ImportError("W&B collection disabled by caller")
        import wandb
        api = wandb.Api(timeout=45)
        cache = {}
        for spec in result["runs"].values():
            w = spec.get("wandb") or {}
            if not w.get("run_id"):
                continue
            identity = "/".join(w[k] for k in ["entity", "project", "run_id"])
            if identity not in cache:
                try:
                    remote = api.run(identity)
                    # Each is a sampled training minibatch, not an epoch mean.
                    keys = ["optimizer_update", "train/epoch", "train/total", "train/code",
                            "train/cosine", "train/contrastive", "train/lexical_auxiliary",
                            "train/direct_auxiliary", "train/teacher_forced_t5",
                            "train/content_word_presence"]
                    rows = list(remote.scan_history(page_size=1000))
                    cache[identity] = {"url": remote.url, "state": remote.state,
                        "training_minibatch_samples": [{k: row[k] for k in keys
                            if k in row and isinstance(row[k], (int, float))}
                            for row in rows if isinstance(row.get("train/total"), (int, float))]}
                except Exception as exc:
                    cache[identity] = {"error": str(exc)}
            spec["wandb_training"] = cache[identity]
    except ImportError as exc:
        result["wandb_error"] = str(exc)
    for path in (root / "artifacts/NCM-260").glob("*/result.json"):
        result["loss_diagnostics"][path.parent.name] = json.loads(path.read_text())
    jobs = "9320963,9320956,9320957,9320958,9320959"
    for name, cmd in {
        "diagnostic_accounting": ["sacct", "--clusters=htc", "-n", "-X", "-P", "-j", jobs,
                                  "--format=JobIDRaw,State,ExitCode,Elapsed"],
        "diagnostic_queue": ["squeue", "--clusters=htc", "-h", "-j", jobs, "-o", "%i|%T|%r"],
    }.items():
        proc = subprocess.run(cmd, text=True, capture_output=True)
        result[name] = {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
