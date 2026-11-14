#!/usr/bin/env python3
"""Read-only MEG2SEM checkpoint inventory and conservative retention proposal."""
import argparse
from collections import defaultdict
import datetime
import hashlib
import json
from pathlib import Path
import re


CKPT_SUFFIXES = {".ckpt", ".pt", ".pth", ".safetensors"}
TEXT_SUFFIXES = {".md", ".json", ".yaml", ".yml", ".py", ".sh", ".txt"}
PATH_RE = re.compile(r"/data/engs-pnpl/glandau/(?:MEG2SEM|elf-runs|BrainNCM)/[^\n\r\"`]+?\.(?:ckpt|pt|pth|safetensors)")
EPOCH_RE = re.compile(r"(?:epoch[=_-]?|_ep)(\d+)", re.I)
STEP_RE = re.compile(r"(?:step[=_-]?|update[=_-]?)(\d+)", re.I)
METRIC_RE = re.compile(r"-((?:val|epoch|held|train)_[A-Za-z0-9_./-]+)=(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\.ckpt$", re.I)
LOWER_IS_BETTER = ("loss", "mse", "mae", "wer", "error", "distance")
HIGHER_IS_BETTER = ("ndcg", "f1", "acc", "accuracy", "cos", "cosine", "margin", "recall", "precision", "bleu", "rouge")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scan_references(roots):
    references = defaultdict(set)
    skipped = []
    for root in roots:
        if not root.exists():
            skipped.append(str(root))
            continue
        candidates = list(root.glob("*"))
        for subdir in ("experiment-manifests", "outputs"):
            base = root / subdir
            if base.exists():
                candidates.extend(base.rglob("*"))
        for path in candidates:
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            try:
                if path.stat().st_size > 5_000_000:
                    continue
                text = path.read_text(errors="replace")
            except OSError:
                continue
            for match in PATH_RE.findall(text):
                references[match.rstrip(" )]}.,;'")].add(str(path))
    return references, skipped


def candidate_files(root):
    paths = []
    paths.extend((root / "wandb").glob("*/checkpoints/*"))
    paths.extend((root / "wandb" / "interpolated_checkpoints").glob("*"))
    paths.extend((root / "checkpoints").glob("*"))
    paths.extend((root / "runs").rglob("*"))
    seen = set()
    for path in paths:
        try:
            if not path.is_file() or path.suffix.lower() not in CKPT_SUFFIXES:
                continue
            stat = path.stat()
        except OSError:
            continue
        identity = (stat.st_dev, stat.st_ino)
        if identity in seen:
            continue
        seen.add(identity)
        yield path, stat


def position(path):
    name = path.name
    epochs = [int(value) for value in EPOCH_RE.findall(name)]
    steps = [int(value) for value in STEP_RE.findall(name)]
    if steps:
        return (2, max(steps))
    if epochs:
        return (1, max(epochs))
    return (0, 0)


def run_group(root, path):
    try:
        relative = path.relative_to(root / "wandb")
        if len(relative.parts) >= 3 and relative.parts[1] == "checkpoints":
            return "wandb/" + relative.parts[0]
        if relative.parts and relative.parts[0] == "interpolated_checkpoints":
            return "wandb/interpolated_checkpoints"
    except ValueError:
        pass
    try:
        relative = path.relative_to(root / "checkpoints")
        return "checkpoints/" + (path.name.split("_ep")[0] if "_ep" in path.name else relative.parts[0])
    except ValueError:
        return str(path.parent)


def metric(path):
    match = METRIC_RE.search(path.name)
    if not match:
        return None
    name, value = match.group(1), float(match.group(2))
    lower = name.lower()
    if any(token in lower for token in LOWER_IS_BETTER):
        direction = "min"
    elif any(token in lower for token in HIGHER_IS_BETTER):
        direction = "max"
    else:
        direction = "unknown"
    return name, value, direction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM"))
    parser.add_argument("--reference-root", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--hash-protected", action="store_true")
    args = parser.parse_args()
    reference_roots = args.reference_root or [
        Path("/data/engs-pnpl/glandau/BrainDiffusion/ELF"),
        Path("/data/engs-pnpl/glandau/BrainNCM"),
    ]
    references, skipped_refs = scan_references(reference_roots)
    files = []
    groups = defaultdict(list)
    for path, stat in candidate_files(args.root):
        item = {
            "path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "device": stat.st_dev, "inode": stat.st_ino, "nlink": stat.st_nlink,
            "group": run_group(args.root, path), "position": position(path),
            "metric": metric(path), "reasons": [], "decision": None,
        }
        files.append(item)
        groups[item["group"]].append(item)

    for item in files:
        if item["path"] in references:
            item["reasons"].append("exact_path_referenced_by_downstream_record")
        if item["path"].endswith("/last.ckpt"):
            item["reasons"].append("last_resume_checkpoint")

    for group, items in groups.items():
        latest = max(items, key=lambda item: (tuple(item["position"]), item["mtime_ns"]))
        latest["reasons"].append("latest_checkpoint_in_run")
        by_metric = defaultdict(list)
        for item in items:
            if item["metric"]:
                by_metric[item["metric"][0]].append(item)
        for metric_name, candidates in by_metric.items():
            direction = candidates[0]["metric"][2]
            if direction == "unknown":
                for item in candidates:
                    item["reasons"].append("unresolved_metric_direction_requires_review")
                continue
            chosen = (min if direction == "min" else max)(candidates, key=lambda item: item["metric"][1])
            chosen["reasons"].append(f"best_{direction}_{metric_name}")

    protected = []
    review_delete = []
    for item in files:
        if item["reasons"]:
            item["decision"] = "PROTECT"
            protected.append(item)
        else:
            item["decision"] = "REVIEW_DELETE_CANDIDATE"
            review_delete.append(item)
    if args.hash_protected:
        for item in protected:
            item["sha256"] = sha256(Path(item["path"]))

    total_bytes = sum(item["bytes"] for item in files)
    protected_bytes = sum(item["bytes"] for item in protected)
    review_bytes = sum(item["bytes"] for item in review_delete)
    external_refs = []
    for path, sources in sorted(references.items()):
        if not path.startswith(str(args.root) + "/"):
            external_refs.append({"path": path, "exists": Path(path).is_file(), "sources": sorted(sources)})
    report = {
        "schema": "meg2sem_checkpoint_inventory_v1",
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "read_only": True,
        "root": str(args.root),
        "reference_roots": [str(path) for path in reference_roots],
        "skipped_reference_roots": skipped_refs,
        "policy": {
            "protect": ["every exact downstream path reference", "last.ckpt", "latest epoch/update per run", "best filename-encoded value for every recognized metric"],
            "review_delete_candidate": "Unreferenced intermediate checkpoints only. This classification is not deletion authorization.",
            "before_deletion": "Resolve active jobs, unresolved metric directions, and the exact Sherlock-short-60k control; hash every protected file and freeze the inventory.",
        },
        "summary": {
            "groups": len(groups), "checkpoint_files": len(files), "bytes": total_bytes,
            "GiB": total_bytes / 2**30, "protected_files": len(protected),
            "protected_GiB": protected_bytes / 2**30,
            "review_delete_candidate_files": len(review_delete),
            "review_delete_candidate_GiB": review_bytes / 2**30,
        },
        "groups": {group: {
            "files": len(items), "GiB": sum(item["bytes"] for item in items) / 2**30,
            "protected": sum(item["decision"] == "PROTECT" for item in items),
            "review_delete_candidates": sum(item["decision"] == "REVIEW_DELETE_CANDIDATE" for item in items),
        } for group, items in sorted(groups.items())},
        "files": files,
        "external_referenced_checkpoints": external_refs,
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
