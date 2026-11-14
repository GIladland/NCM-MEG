#!/usr/bin/env python3
"""Submit clean direct after the existing clean-content serial lane."""

import datetime
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "campaign-status/clean_direct_retrain_20261105"
PYTHON = "/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python"
ANCHOR_JOB = 9265421  # NCM-192 full60k bounded retry: tail of its existing serial lane.


def run(arguments):
    return subprocess.check_output(arguments, cwd=ROOT, text=True).strip()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def live(job_id):
    raw = run(["scontrol", "--clusters=htc", "show", "job", str(job_id), "-o"])
    return {"raw": raw, **dict(re.findall(r"(\S+?)=(\S+)", raw))}


def main() -> None:
    if str(ROOT) != "/data/engs-pnpl/glandau/BrainNCM":
        raise ValueError("ARC only")
    jobs_path = OUT / "jobs.json"
    if jobs_path.exists():
        raise FileExistsError("Inspect recorded clean-direct jobs; never duplicate submission")
    registration = read(OUT / "registration.json")
    for experiment_id, expected in registration["manifest_sha256"].items():
        if sha(ROOT / f"experiment-manifests/{experiment_id}.json") != expected:
            raise ValueError("Registered manifest changed: " + experiment_id)
    from validate_clean_direct import validate

    for number in range(201, 205):
        validate(
            ROOT / f"experiment-manifests/NCM-{number}.json",
            pending=True,
            sources_only=True,
        )
    build = run([PYTHON, "scripts/run_clean_direct.py", "--build-only"])
    anchor = live(ANCHOR_JOB)
    if anchor.get("JobName") != "NCM192_joint_60000_a2":
        raise ValueError("Resource-lane anchor identity changed")
    plan = [
        ("NCM-201", 2, "00:30:00"),
        ("NCM-202", 5000, "08:00:00"),
        ("NCM-203", 10000, "12:00:00"),
    ] + [("NCM-204", endpoint, "06:00:00") for endpoint in range(5000, 60001, 5000)]
    receipt = {
        "submitted_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "operator_sha256": sha(__file__),
        "registration_sha256": sha(OUT / "registration.json"),
        "anchor_job": ANCHOR_JOB,
        "anchor_audit": anchor,
        "resource_policy": "Strict serial continuation of the existing NCM192 lane; no increase in GPU graph width.",
        "preflight": build,
        "plan": [
            {"experiment": experiment, "end_update": endpoint, "wall": wall}
            for experiment, endpoint, wall in plan
        ],
        "jobs": [],
        "released": False,
        "final_test_opened": False,
    }
    save(jobs_path, receipt)
    predecessor = ANCHOR_JOB
    try:
        for experiment, endpoint, wall in plan:
            primary = None
            for attempt in range(2):
                exported = (
                    f"ALL,NCM_CLEAN_DIRECT_ID={experiment},"
                    f"NCM_CLEAN_DIRECT_END={endpoint}"
                )
                if attempt:
                    exported += f",NCM_CLEAN_DIRECT_PREVIOUS_ATTEMPT={primary}"
                command = [
                    "sbatch",
                    "--clusters=htc",
                    "--parsable",
                    "--hold",
                    "--time=" + wall,
                    "--job-name=" + experiment.replace("-", "") + f"_clean_{endpoint}_a{attempt + 1}",
                    "--export=" + exported,
                    "--dependency=afterany:" + str(predecessor),
                    "submit-jobs/clean_direct.sbatch",
                ]
                job_id = int(run(command).split(";")[0])
                entry = {
                    "job_id": job_id,
                    "experiment_id": experiment,
                    "end_update": endpoint,
                    "attempt": attempt + 1,
                    "predecessor": predecessor,
                    "released": False,
                }
                receipt["jobs"].append(entry)
                save(jobs_path, receipt)
                state = live(job_id)
                if (
                    state.get("JobState") != "PENDING"
                    or state.get("RunTime") != "00:00:00"
                    or "gres/gpu=1" not in state.get("TRES", "")
                    or str(predecessor) not in state.get("Dependency", "")
                ):
                    raise ValueError("Held serial-resource audit failed")
                entry["held_audit"] = state
                predecessor = job_id
                if not attempt:
                    primary = job_id
        for entry in receipt["jobs"]:
            run(["scontrol", "--clusters=htc", "release", str(entry["job_id"])])
            entry["released"] = True
            save(jobs_path, receipt)
        receipt["released"] = True
        receipt["first_job"] = receipt["jobs"][0]["job_id"]
        receipt["last_job"] = receipt["jobs"][-1]["job_id"]
        save(jobs_path, receipt)
        print(
            json.dumps(
                {
                    "status": "RELEASED",
                    "first_job": receipt["first_job"],
                    "last_job": receipt["last_job"],
                    "serial_after": ANCHOR_JOB,
                }
            )
        )
    except Exception as error:
        receipt["operator_failure"] = repr(error)
        save(jobs_path, receipt)
        raise


if __name__ == "__main__":
    main()
