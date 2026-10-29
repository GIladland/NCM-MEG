#!/usr/bin/env python3
"""Broaden pending legacy56 allocations without changing scientific manifests.

Run on ARC. Preserve the original submissions, hold replacements until the
originals are cancelled, and propagate GPU eligibility to automatic successors.
"""

import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from validate_experiment import validate


def command(*args, env=None):
    return subprocess.run(args, check=True, capture_output=True, text=True, env=env).stdout.strip()


def main():
    os.chdir(ROOT)
    records = ROOT / "campaign-status/legacy56_full_corpus_v1"
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    audit = records / f"expedite_{stamp}"
    audit.mkdir()
    overrides = {
        "SBATCH_GRES": "gpu:1",
        "SBATCH_CONSTRAINT": "gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB",
        "SBATCH_EXCLUDE": "htc-g010",
    }
    env = {**os.environ, **overrides}
    for experiment_id in ("NCM-029", "NCM-026", "NCM-022"):
        record_path = records / f"{experiment_id}.json"
        original_text = record_path.read_text()
        original = json.loads(original_text)
        old_id = original["job_id"].split(";")[0]
        state = command("squeue", "-M", "htc", "-h", "-j", old_id, "-o", "%T")
        if state != "PENDING":
            print(f"{experiment_id}: leaving {old_id} in state {state!r}", flush=True)
            continue
        manifest = ROOT / "experiment-manifests" / f"{experiment_id}.json"
        launcher = ROOT / "submit-jobs" / f"train_{experiment_id.lower().replace('-', '')}_legacy56.sbatch"
        checked = validate(manifest, launcher)
        if Path(json.loads(manifest.read_text())["artifact_root"]).exists():
            raise RuntimeError(f"refusing fresh submission after model initialization: {experiment_id}")
        (audit / f"{experiment_id}.original.json").write_text(original_text)
        command("scontrol", "-M", "htc", "hold", old_id)
        try:
            # Recheck after holding; a running lineage must never be replaced.
            if command("squeue", "-M", "htc", "-h", "-j", old_id, "-o", "%T") != "PENDING":
                raise RuntimeError(f"state changed while holding {old_id}")
            new_submission = command(
                "sbatch", "--parsable", "--hold", "--export=ALL",
                "--partition=short,interactive", str(launcher), env=env,
            )
        except BaseException:
            command("scontrol", "-M", "htc", "release", old_id)
            raise
        new_id = new_submission.split(";")[0]
        replacement = {
            **original, **checked, "job_id": new_submission,
            "previous_job_id": original["job_id"],
            "resource_overrides": overrides,
            "initial_partitions": ["short", "interactive"],
            "reason": "User requested expedited full-corpus training; broaden GPU eligibility only.",
            "scientific_manifest_unchanged": True,
            "original_submission": str(audit / f"{experiment_id}.original.json"),
        }
        # Save the recovery information before cancelling the original.
        (audit / f"{experiment_id}.replacement.json").write_text(json.dumps(replacement, indent=2) + "\n")
        command("scancel", "-M", "htc", old_id)
        record_path.write_text(json.dumps(replacement, indent=2) + "\n")
        command("scontrol", "-M", "htc", "release", new_id)
        print(json.dumps({"experiment_id": experiment_id, "old_job": old_id,
                          "new_job": new_id, "wandb_url": original["wandb_url"]}), flush=True)


if __name__ == "__main__":
    main()
