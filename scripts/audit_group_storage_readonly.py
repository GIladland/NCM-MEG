#!/usr/bin/env python3
"""Read-only, incremental top-level storage accounting for the PNPL allocation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import json
from pathlib import Path
import subprocess
import time


def measure(path: Path, timeout_seconds: int) -> dict:
    started = time.time()
    try:
        process = subprocess.run(
            ["du", "-s", "-x", "-B1", str(path)],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"path": str(path), "name": path.name, "bytes": None,
                "status": "TIMEOUT", "error": f">{timeout_seconds}s",
                "elapsed_seconds": time.time() - started}
    size = None
    if process.stdout.strip():
        try:
            size = int(process.stdout.split()[0])
        except (ValueError, IndexError):
            pass
    errors = process.stderr.strip().splitlines()
    permission_errors = sum("Permission denied" in line for line in errors)
    other_errors = len(errors) - permission_errors
    status = "OK" if process.returncode == 0 and size is not None else (
        "PARTIAL" if size is not None else "FAILED"
    )
    return {
        "path": str(path),
        "name": path.name,
        "owner": path.stat().st_uid,
        "bytes": size,
        "status": status,
        "return_code": process.returncode,
        "permission_errors": permission_errors,
        "other_errors": other_errors,
        "elapsed_seconds": time.time() - started,
    }


def save(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/data/engs-pnpl"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    parser.add_argument("--skip-names", nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.root.is_dir() or not 1 <= args.workers <= 8:
        raise ValueError("invalid root/workers")
    skipped = set(args.skip_names)
    directories = sorted(path for path in args.root.iterdir()
        if path.is_dir() and not path.is_symlink() and path.name not in skipped)
    report = {
        "schema": "pnpl_top_level_storage_readonly_v1",
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "root": str(args.root),
        "workers": args.workers,
        "timeout_seconds_per_directory": args.timeout_seconds,
        "skipped_names": sorted(skipped),
        "directories": [str(path) for path in directories],
        "results": [],
        "complete": False,
        "method": "du -s -x -B1 independently on each top-level directory",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    save(args.output, report)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(measure, path, args.timeout_seconds): path
            for path in directories
        }
        for future in as_completed(futures):
            row = future.result()
            report["results"].append(row)
            report["results"].sort(
                key=lambda value: value["bytes"] if value["bytes"] is not None else -1,
                reverse=True,
            )
            save(args.output, report)
            print(json.dumps(row), flush=True)
    report["complete"] = True
    report["completed_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report["visible_bytes"] = sum(
        row["bytes"] for row in report["results"] if row["bytes"] is not None
    )
    save(args.output, report)
    print(json.dumps({"status": "COMPLETED", "output": str(args.output),
                      "directories": len(report["results"]),
                      "visible_bytes": report["visible_bytes"]}), flush=True)


if __name__ == "__main__":
    main()
