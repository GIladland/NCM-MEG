#!/usr/bin/env python3
"""Queue the preregistered twenty-epoch arms in two bounded GPU lanes."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import overnight_ncm_support as preflight
from overnight_ncm_support import sha, validate

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "campaign-status/overnight_content20_v1/jobs.json"


def run(args):
    return subprocess.run(args, check=True, text=True, capture_output=True).stdout.strip()


def main():
    if RECEIPT.exists():
        raise FileExistsError("overnight queue receipt already exists; never duplicate writers")
    # Within this submission-only process, hash shared immutable parents once.
    # Every on-node training startup still performs its full uncached preflight.
    cache = {}
    def cached_sha(path):
        source = Path(path)
        stat = source.stat()
        key = (str(source), stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if key not in cache:
            cache[key] = sha(source)
        return cache[key]
    preflight.sha = cached_sha
    manifests = {}
    for number in range(96, 108):
        path = ROOT / f"experiment-manifests/NCM-{number:03d}.json"
        manifests[number] = validate(path, pending=True)
    jobs = []
    prefix_endpoint = None
    try:
        for arm, first in (("meg_margin", 96), ("prefix10_only", 100), ("suffix10_only", 104)):
            dependency = prefix_endpoint if arm == "suffix10_only" else None
            for offset in range(4):
                number = first + offset
                manifest = manifests[number]
                endpoints = [5, 10, 15, 20] if offset == 3 else [None]
                for endpoint in endpoints:
                    command = ["sbatch", "--clusters=htc", "--hold", "--parsable"]
                    if dependency is not None:
                        command.append(f"--dependency=afterok:{dependency}")
                    duration = "00:30:00" if offset == 0 else "02:30:00" if offset == 1 else "04:00:00"
                    command.extend([
                        f"--time={duration}",
                        f"--job-name=NCM{number:03d}_{arm}_{'e'+str(endpoint) if endpoint else manifest['stage']}",
                        f"--export=ALL,NCM_OVERNIGHT_ID=NCM-{number:03d},NCM_OVERNIGHT_END_EPOCH={endpoint or ''}",
                        "submit-jobs/overnight_content20.sbatch",
                    ])
                    job = int(run(command).split(";", 1)[0])
                    jobs.append({"job_id": job, "experiment_id": f"NCM-{number:03d}",
                                 "arm": arm, "stage": manifest["stage"],
                                 "target_epoch": endpoint, "afterok": dependency})
                    dependency = job
            if arm == "prefix10_only":
                prefix_endpoint = dependency
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        receipt = {"campaign": "overnight_content20_v1", "qos": "standard",
                   "maximum_new_concurrent_gpu_jobs": 2,
                   "authorized_optimizer_updates": 129906,
                   "manifests": {f"NCM-{n:03d}": sha(ROOT / f"experiment-manifests/NCM-{n:03d}.json")
                                 for n in manifests},
                   "jobs": jobs, "released": False}
        RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        run(["scontrol", "--clusters=htc", "release", ",".join(str(row["job_id"]) for row in jobs)])
        receipt["released"] = True
        RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)
    except Exception:
        if jobs:
            print("Jobs remain held after submission failure: " + ",".join(str(row["job_id"]) for row in jobs), flush=True)
        raise


if __name__ == "__main__":
    main()
