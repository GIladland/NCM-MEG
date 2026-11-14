#!/usr/bin/env python3
"""Apply the user-authorized frozen MEG2SEM checkpoint cleanup ledger."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from inventory_meg2sem_checkpoints import scan_references

INVENTORY = ROOT / "campaign-status/meg2sem_checkpoint_cleanup_20261108/inventory.json"
OUT = ROOT / "campaign-status/meg2sem_checkpoint_cleanup_20261108"
EXPECTED_INVENTORY_SHA = "d2c8ac1192a00f3e07d6df5f5079fd78fd00378ccfd7f45457b418452c433fcb"
EXPECTED_DELETE_COUNT = 7587
EXPECTED_PROTECTED_COUNT = 684
ALLOWED_PREFIXES = (
    "/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM/wandb/",
    "/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM/checkpoints/",
    "/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM/runs/",
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def stat_matches(item):
    path = Path(item["path"])
    current = path.lstat()
    return (stat.S_ISREG(current.st_mode) and not path.is_symlink()
            and current.st_size == item["bytes"]
            and current.st_ino == item["inode"]
            and current.st_mtime_ns == item["mtime_ns"])


def active_job_text():
    ids = subprocess.check_output(
        ["squeue", "--clusters=htc", "-h", "-u", "glandau", "-o", "%A"],
        text=True).split()
    records = []
    for job_id in sorted(set(ids)):
        result = subprocess.run(["scontrol", "show", "job", "-dd", job_id],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        records.append(result.stdout)
    return "\n".join(records), sorted(set(ids))


def main():
    if digest(INVENTORY) != EXPECTED_INVENTORY_SHA:
        raise RuntimeError("Frozen inventory hash changed")
    data = json.loads(INVENTORY.read_text())
    candidates = [item for item in data["files"] if item["decision"] == "REVIEW_DELETE_CANDIDATE"]
    protected = [item for item in data["files"] if item["decision"] == "PROTECT"]
    if len(candidates) != EXPECTED_DELETE_COUNT or len(protected) != EXPECTED_PROTECTED_COUNT:
        raise RuntimeError("Frozen ledger counts changed")
    if any(not item["path"].startswith(ALLOWED_PREFIXES) for item in candidates):
        raise RuntimeError("Candidate outside exact MEG2SEM checkpoint roots")
    duplicate_paths = len({item["path"] for item in data["files"]}) != len(data["files"])
    duplicate_inodes = len({(item["device"], item["inode"]) for item in data["files"]}) != len(data["files"])
    if duplicate_paths or duplicate_inodes:
        raise RuntimeError("Inventory has duplicate path/inode identities")

    missing = []
    drifted = []
    for item in data["files"]:
        try:
            if not stat_matches(item):
                drifted.append(item["path"])
        except FileNotFoundError:
            missing.append(item["path"])
    if missing or drifted:
        raise RuntimeError(f"Inventory no longer exact: missing={len(missing)} drifted={len(drifted)}")

    current_refs, skipped = scan_references([Path(path) for path in data["reference_roots"]])
    newly_referenced = [item["path"] for item in candidates if item["path"] in current_refs]
    if skipped or newly_referenced:
        raise RuntimeError(f"Reference recheck failed: skipped={skipped}, newly_referenced={newly_referenced[:5]}")
    job_text, active_jobs = active_job_text()
    job_references = [item["path"] for item in candidates
        if item["path"] in job_text or Path(item["path"]).name in job_text]
    if job_references:
        raise RuntimeError("Active job references deletion candidates: " + repr(job_references[:5]))

    before = os.statvfs(str(INVENTORY.parent))
    free_before = before.f_bavail * before.f_frsize
    planned_bytes = sum(item["bytes"] for item in candidates)
    preflight = {
        "status": "PASSED_READY_TO_UNLINK_EXACT_LEDGER",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "authorization": "User2026-11-08 explicitly says delete the7587 marked checkpoints.",
        "inventory_sha256": EXPECTED_INVENTORY_SHA,
        "candidate_count": len(candidates), "candidate_bytes": planned_bytes,
        "protected_count": len(protected),
        "all_file_identities_match": True, "new_downstream_references": 0,
        "identity_fields": ["exact_path", "regular_not_symlink", "bytes", "inode", "mtime_ns"],
        "device_field_note": "ARC reported st_dev81 at deletion time versus st_dev76 during inventory; all8271 paths retained identical inode/size/mtime. st_dev was excluded as an unstable mount identifier.",
        "active_job_ids_checked": active_jobs, "active_job_candidate_references": 0,
        "free_bytes_before": free_before,
    }
    atomic_json(OUT / "deletion_preflight.json", preflight)

    journal_path = OUT / "deletion_journal.jsonl"
    if journal_path.exists():
        raise RuntimeError("Deletion journal already exists; manual recovery audit required")
    removed_bytes = 0
    with journal_path.open("x") as journal:
        for index, item in enumerate(candidates, start=1):
            path = Path(item["path"])
            if not stat_matches(item):
                raise RuntimeError("Identity changed during deletion: " + item["path"])
            os.unlink(path)
            removed_bytes += item["bytes"]
            journal.write(json.dumps({"index": index, "path": item["path"],
                "bytes": item["bytes"], "device": item["device"], "inode": item["inode"]}) + "\n")
            if index % 50 == 0:
                journal.flush()
                os.fsync(journal.fileno())
        journal.flush()
        os.fsync(journal.fileno())

    candidate_survivors = [item["path"] for item in candidates if Path(item["path"]).exists()]
    protected_missing = [item["path"] for item in protected if not Path(item["path"]).is_file()]
    protected_drift = [item["path"] for item in protected
        if Path(item["path"]).is_file() and not stat_matches(item)]
    if candidate_survivors or protected_missing or protected_drift:
        raise RuntimeError("Post-delete verification failed")
    after = os.statvfs(str(INVENTORY.parent))
    free_after = after.f_bavail * after.f_frsize
    receipt = {
        "status": "COMPLETED_EXACT_LEDGER_CLEANUP",
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "authorization": preflight["authorization"],
        "inventory_sha256": EXPECTED_INVENTORY_SHA,
        "deleted_files": len(candidates), "deleted_logical_bytes": removed_bytes,
        "deleted_GiB": removed_bytes / 2**30,
        "protected_files_verified": len(protected), "protected_missing": 0,
        "protected_drifted": 0, "candidate_survivors": 0,
        "free_bytes_before": free_before, "free_bytes_after": free_after,
        "physical_free_bytes_change": free_after - free_before,
        "journal": str(journal_path), "journal_sha256": digest(journal_path),
        "no_globs": True, "newly_discovered_files_deleted": 0,
        "scientific_records_deleted": 0, "final_test_opened": False,
    }
    atomic_json(OUT / "deletion_receipt.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
