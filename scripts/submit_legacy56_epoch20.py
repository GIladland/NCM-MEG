#!/usr/bin/env python3
"""Submit bounded full-state NCM-034 allocations and after-any recovery checks."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

from audit_legacy56_corpus import atomic_json
from validate_legacy56_epoch20 import validate

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiment-manifests/NCM-034.json"
LAUNCHER = ROOT / "submit-jobs/train_ncm034_legacy56_epoch20.sbatch"
RECORDS = ROOT / "campaign-status/legacy56_epoch20_v1"
PYTHON = "/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python"


def invoke(args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SBATCH_")}
    return subprocess.check_output(args, text=True, env=env).strip()


def should_resume(state, checkpoint_exists, endpoint_exists, attempt, maximum=4):
    return (state in {"TIMEOUT", "NODE_FAIL", "PREEMPTED"} and
            checkpoint_exists and not endpoint_exists and attempt < maximum)


def submit(attempt):
    checked = validate(MANIFEST, LAUNCHER)
    record = RECORDS / f"segment_{attempt:02d}.json"
    if record.exists():
        raise FileExistsError(record)
    job = invoke(["sbatch", "--parsable", str(LAUNCHER)])
    job_id = job.split(";")[0]
    checked.update(job_id=job, segment=attempt,
                   wandb_url="https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm034-legacy56-epoch20-s82")
    atomic_json(record, checked)
    wrap = shlex.join([PYTHON, str(Path(__file__).resolve()), "--finished-job", job_id, "--attempt", str(attempt)])
    guardian = invoke(["sbatch", "-M", "htc", "--parsable", "--partition=short",
        "--cpus-per-task=1", "--mem=256M", "--time=00:15:00", "--job-name=NCM034_recovery",
        f"--dependency=afterany:{job_id}", f"--chdir={ROOT}",
        f"--output={ROOT}/submit-jobs/NCM034_recovery-%j.out",
        f"--error={ROOT}/submit-jobs/NCM034_recovery-%j.err", "--wrap", wrap])
    checked["recovery_job_id"] = guardian
    atomic_json(record, checked)
    print(json.dumps(checked, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--finished-job")
    p.add_argument("--attempt", type=int, default=1)
    args = p.parse_args()
    os.chdir(ROOT)
    RECORDS.mkdir(exist_ok=True)
    if args.finished_job:
        lock = RECORDS / f"recovery_{args.finished_job}.json"
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.close(descriptor)
        state = invoke(["sacct", "-M", "htc", "-X", "-n", "-P", "-j", args.finished_job,
                        "--format=State%30"]).splitlines()[0].split("|")[0].strip().rstrip("+")
        run = ROOT / "artifacts/NCM-034"
        resume = should_resume(state, (run / "resume.pt").is_file(),
                               (run / "result.json").is_file(), args.attempt)
        atomic_json(lock, {"finished_job": args.finished_job, "state": state,
                           "segment": args.attempt, "resume_authorized": resume})
        if not resume:
            print(lock.read_text(), flush=True)
            return
        archive = RECORDS / f"segment_{args.attempt:02d}_preserved"
        archive.mkdir()
        for path in run.glob("*.json"):
            shutil.copy2(path, archive / path.name)
        submit(args.attempt + 1)
    else:
        submit(1)


if __name__ == "__main__":
    main()
