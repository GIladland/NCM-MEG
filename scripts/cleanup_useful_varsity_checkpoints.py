#!/usr/bin/env python3
"""Inventory and remove non-useful BrainNCM checkpoints with an audit receipt."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


ROOT = Path("/data/engs-pnpl/glandau/BrainNCM")
ARTIFACTS = ROOT / "artifacts"
OUT = ROOT / "campaign-status/checkpoint_cleanup_20261108"
EXTENSIONS = {".pt", ".pth", ".ckpt", ".safetensors"}

# Selected reusable states. NCM-206 itself is decoding-only; its exact varsity
# weight is the NCM-204 update-60000 resume checkpoint.
EXPLICIT_KEEP = {
    "artifacts/xsum/generator.pt": "released XSum generator initialization",
    "artifacts/xsum/tokenizer.pt": "released matching XSum VQ/tokenizer initialization",
    "artifacts/t5-small/model.safetensors": "retained external text-model asset, not a BrainNCM run checkpoint",
    "artifacts/NCM-192/resume.pt": "varsity NCM-192 retained available endpoint state",
    "artifacts/NCM-204/resume.pt": "exact NCM-206 varsity parent at update 60000",
    "artifacts/NCM-205/resume.pt": "varsity NCM-205 retained continuation endpoint",
    "artifacts/NCM-226/resume.pt": "retained useful epoch-80 extension endpoint",
}


def utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def signature(path: Path) -> dict[str, int]:
    stat = path.lstat()
    return {
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "inode": stat.st_ino,
        "device": stat.st_dev,
        "links": stat.st_nlink,
    }


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from strings(child)


def queue_snapshot() -> tuple[str, set[str], list[dict[str, str]]]:
    queue = subprocess.check_output(
        ["squeue", "--clusters=htc", "-u", "glandau", "-h", "-t", "RUNNING,PENDING",
         "-o", "%i|%T|%j|%R"],
        text=True,
    )
    protected: set[str] = set()
    zombies: list[dict[str, str]] = []
    for line in queue.splitlines():
        job_id, state, name, reason = line.split("|", 3)
        match = re.search(r"NCM[-_]?([0-9]{3})", name, re.IGNORECASE)
        if not match:
            continue
        experiment_id = "NCM-" + match.group(1)
        if "DependencyNeverSatisfied" in reason:
            zombies.append({"job_id": job_id, "experiment_id": experiment_id,
                            "name": name, "reason": reason})
        else:
            protected.add(experiment_id)
    return queue, protected, zombies


def checkpoint_files() -> list[Path]:
    result: list[Path] = []
    for directory, subdirs, files in os.walk(ARTIFACTS, followlinks=False):
        subdirs[:] = [name for name in subdirs if not (Path(directory) / name).is_symlink()]
        for name in files:
            path = Path(directory) / name
            if path.suffix not in EXTENSIONS or path.is_symlink():
                continue
            resolved = path.resolve()
            if resolved != path or ARTIFACTS not in path.parents:
                raise RuntimeError(f"unsafe checkpoint path: {path}")
            result.append(path)
    return sorted(result)


def active_parent_paths(active_ids: set[str]) -> dict[Path, list[str]]:
    protected: dict[Path, list[str]] = {}
    for experiment_id in sorted(active_ids):
        manifest = ROOT / "experiment-manifests" / f"{experiment_id}.json"
        if not manifest.is_file():
            continue
        data = json.loads(manifest.read_text())
        for value in strings(data):
            if not value.startswith(str(ARTIFACTS) + "/"):
                continue
            path = Path(value)
            if path.suffix in EXTENSIONS and path.is_file():
                protected.setdefault(path, []).append(
                    f"parent/input of active or runnable queued {experiment_id}"
                )
    return protected


def inventory() -> dict:
    queue, active_ids, zombies = queue_snapshot()
    keep_reasons: dict[Path, list[str]] = {}
    for relative, reason in EXPLICIT_KEEP.items():
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"required useful checkpoint is missing: {path}")
        keep_reasons.setdefault(path, []).append(reason)
    keep_reasons.update(active_parent_paths(active_ids))

    rows = []
    keep = []
    for path in checkpoint_files():
        relative = path.relative_to(ARTIFACTS)
        experiment_id = relative.parts[0] if relative.parts else ""
        reasons = list(keep_reasons.get(path, []))
        if experiment_id in active_ids:
            reasons.append(f"checkpoint belongs to active or runnable queued {experiment_id}")
        row = {"path": str(path), "relative": str(relative), **signature(path)}
        if reasons:
            row["reasons"] = sorted(set(reasons))
            keep.append(row)
        else:
            row["reason"] = (
                "Not varsity/useful, not an active/runnable queued experiment, and not an active parent. "
                "Scientific manifests/results/generations remain; only model-weight bytes are removed."
            )
            rows.append(row)

    inode_groups: dict[tuple[int, int], list[dict]] = {}
    for row in rows:
        inode_groups.setdefault((row["device"], row["inode"]), []).append(row)
    reclaim = 0
    for group in inode_groups.values():
        if len(group) == group[0]["links"]:
            reclaim += group[0]["bytes"]
    immutable_keep = [
        row for row in keep
        if not any("belongs to active" in reason for reason in row["reasons"])
    ]
    return {
        "schema": "brainncm_useful_varsity_checkpoint_cleanup_v1",
        "created_at_utc": utcnow(),
        "authorization": "User2026-11-08: clean checkpoints other than useful and varsity ones.",
        "scope": str(ARTIFACTS),
        "queue": queue,
        "active_or_runnable_experiment_ids": sorted(active_ids),
        "dependency_never_satisfied_jobs_not_treated_as_useful": zombies,
        "explicit_keep_policy": EXPLICIT_KEEP,
        "preserve": keep,
        "delete": rows,
        "delete_path_bytes": sum(row["bytes"] for row in rows),
        "expected_reclaimed_bytes_accounting_for_hardlinks": reclaim,
        "immutable_preserve_paths": [row["path"] for row in immutable_keep],
        "free_bytes_before": shutil.disk_usage(ROOT).free,
        "policy": (
            "Delete only exact inventoried checkpoint/model-weight files under BrainNCM/artifacts. "
            "Preserve selected reusable states, released model assets, every active/runnable job's own "
            "state and every checkpoint input named by its manifest. Preserve all nonweight artifacts, "
            "registrations, controls, failures, generations, metrics, data and adjacent projects."
        ),
    }


def same_planned_file(path: Path, planned: dict, deleted_same_inode: int = 0) -> bool:
    current = signature(path)
    return (
        current["bytes"] == planned["bytes"]
        and current["mtime_ns"] == planned["mtime_ns"]
        and current["inode"] == planned["inode"]
        and current["links"] == planned["links"] - deleted_same_inode
    )


def save(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plan_path = OUT / "plan.json"
    receipt_path = OUT / "receipt.json"
    source_hash = sha256(Path(__file__))

    if not args.apply:
        if plan_path.exists() or receipt_path.exists():
            raise FileExistsError("cleanup plan/receipt already exists; preserve it")
        plan = inventory()
        plan["source_sha256"] = source_hash
        save(plan_path, plan)
        print(json.dumps({
            "status": "PLANNED",
            "delete_files": len(plan["delete"]),
            "delete_path_GiB": plan["delete_path_bytes"] / 2**30,
            "expected_reclaimed_GiB": plan["expected_reclaimed_bytes_accounting_for_hardlinks"] / 2**30,
            "preserve_files": len(plan["preserve"]),
            "free_GiB_before": plan["free_bytes_before"] / 2**30,
            "plan": str(plan_path),
        }))
        return

    if receipt_path.exists():
        raise FileExistsError("cleanup already attempted; inspect receipt")
    plan = json.loads(plan_path.read_text())
    if plan["source_sha256"] != source_hash:
        raise ValueError("cleanup implementation changed after planning")
    fresh = inventory()
    fresh_delete = {row["path"]: row for row in fresh["delete"]}
    for row in plan["delete"]:
        if fresh_delete.get(row["path"]) != row:
            raise ValueError("checkpoint changed or became useful/active: " + row["path"])
    preserve_hashes = {
        path: sha256(Path(path)) for path in plan["immutable_preserve_paths"]
    }
    # Revalidate every operand after hashing and before deleting the first byte.
    fresh_again = {row["path"]: row for row in inventory()["delete"]}
    for row in plan["delete"]:
        if fresh_again.get(row["path"]) != row:
            raise ValueError("queue/file changed during pre-delete validation: " + row["path"])

    receipt = dict(plan)
    receipt.update({
        "applied": False,
        "apply_started_at_utc": utcnow(),
        "deleted": [],
        "immutable_preserve_sha256_before": preserve_hashes,
    })
    save(receipt_path, receipt)
    deleted_by_inode: dict[tuple[int, int], int] = {}
    for row in plan["delete"]:
        path = Path(row["path"])
        key = (row["device"], row["inode"])
        count = deleted_by_inode.get(key, 0)
        if not same_planned_file(path, row, count):
            raise ValueError("checkpoint changed before unlink: " + str(path))
        path.unlink()
        deleted_by_inode[key] = count + 1
        receipt["deleted"].append(str(path))
        save(receipt_path, receipt)

    preserve_after = {path: sha256(Path(path)) for path in preserve_hashes}
    if preserve_after != preserve_hashes:
        raise ValueError("a retained immutable checkpoint changed during cleanup")
    receipt.update({
        "applied": True,
        "completed_at_utc": utcnow(),
        "immutable_preserve_sha256_after": preserve_after,
        "free_bytes_after": shutil.disk_usage(ROOT).free,
        "df_after": subprocess.check_output(["df", "-h", str(ROOT)], text=True),
    })
    save(receipt_path, receipt)
    print(json.dumps({
        "status": "APPLIED",
        "deleted_files": len(receipt["deleted"]),
        "expected_reclaimed_GiB": plan["expected_reclaimed_bytes_accounting_for_hardlinks"] / 2**30,
        "free_GiB_after": receipt["free_bytes_after"] / 2**30,
        "immutable_preserve_hashes_unchanged": True,
        "receipt": str(receipt_path),
    }))


if __name__ == "__main__":
    main()
