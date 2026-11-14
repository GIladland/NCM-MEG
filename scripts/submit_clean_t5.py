#!/usr/bin/env python3
"""Attach the registered clean-T5 lineage to one terminal GPU lane."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
OUT = ROOT / "campaign-status/clean_t5_control_20261108"
ANCHOR = 9303925  # Terminal retry of the ordered768 lane; no scientific ancestry.


def run(command: list[str]) -> str:
    return subprocess.check_output(command, text=True).strip()


def live(job: int) -> dict[str, str]:
    raw = run(["scontrol", "--clusters=htc", "show", "job", "-o", str(job)])
    return dict(field.split("=", 1) for field in raw.split() if "=" in field) | {"raw": raw}


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    if str(ROOT) != "/data/engs-pnpl/glandau/BrainNCM":
        raise ValueError("ARC only")
    from start_ncm204_early_transition import graph
    from validate_clean_t5 import sha, validate

    receipt_path = OUT / "execution.json"
    if receipt_path.exists():
        raise FileExistsError("inspect existing receipt; never duplicate submissions")
    for number in range(247, 251):
        validate(ROOT / f"experiment-manifests/NCM-{number}.json", pending=True, sources_only=True)
    ancestry = validate(ROOT / "experiment-manifests/NCM-247.json", pending=True)
    anchor = live(ANCHOR)
    if anchor["JobState"] != "PENDING" or anchor["RunTime"] != "00:00:00" or anchor["JobName"] != "NCM233_hybrid_60000_a2":
        raise ValueError("ordered768 terminal anchor changed")
    if any((ROOT / f"artifacts/NCM-{number}").exists() for number in range(247, 251)):
        raise FileExistsError("a clean-T5 artifact directory already exists")
    free = shutil.disk_usage(ROOT / "artifacts").free
    if free < 30 * 1024**3:
        raise ValueError("less than 30GiB project headroom")
    before = graph()
    if before["maximum_gpu_antichain"] > 4:
        raise ValueError("existing GPU graph already exceeds width four")
    receipt = {
        "registered_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "submission_source_sha256": sha(ROOT / "scripts/submit_clean_t5.py"),
        "manifests": {f"NCM-{number}": sha(ROOT / f"experiment-manifests/NCM-{number}.json") for number in range(247, 251)},
        "anchor": anchor, "anchor_is_resource_only_not_scientific_parent": True,
        "lineage_preflight": {"experiment_id": ancestry["experiment_id"], "campaign": ancestry["campaign"]},
        "graph_before": before, "storage_free_bytes": free, "new_jobs": [],
        "released": False, "final_test_opened": False,
    }
    save(receipt_path, receipt)

    def persist() -> None:
        save(receipt_path, receipt)

    def submit(experiment: str, endpoint: int, wall: str, dependencies: list[int], previous: int | None = None) -> int:
        environment = f"ALL,NCM_T5_ID={experiment},NCM_T5_END={endpoint}"
        if previous is not None:
            environment += f",NCM_T5_PREVIOUS_ATTEMPT={previous}"
        command = [
            "sbatch", "--clusters=htc", "--hold", "--parsable", "--time=" + wall,
            "--job-name=" + experiment.replace("-", "") + f"_t5_{endpoint}_" + ("a2" if previous else "a1"),
            "--export=" + environment,
        ]
        if dependencies:
            command += ["--dependency=afterany:" + ":".join(map(str, dependencies))]
        command += ["submit-jobs/clean_t5.sbatch"]
        job = int(run(command).split(";")[0])
        row = {"job_id": job, "experiment_id": experiment, "end_update": endpoint,
               "wall": wall, "dependencies": dependencies, "retry_of": previous, "released": False}
        receipt["new_jobs"].append(row); persist()
        state = live(job)
        if state["JobState"] != "PENDING" or state["RunTime"] != "00:00:00" or "gres/gpu=1" not in state.get("TRES", ""):
            raise ValueError("held resource verification failed")
        row["held_audit"] = state; persist()
        return job

    def pair(experiment: str, endpoint: int, wall: str, dependencies: list[int]) -> int:
        first = submit(experiment, endpoint, wall, dependencies)
        return submit(experiment, endpoint, wall, [first], previous=first)

    try:
        tail = pair("NCM-247", 2, "01:00:00", [ANCHOR])
        tail = pair("NCM-248", 5000, "12:00:00", [tail])
        tail = pair("NCM-249", 10000, "12:00:00", [tail])
        for endpoint in range(5000, 60001, 5000):
            tail = pair("NCM-250", endpoint, "08:00:00", [tail])
        after = graph()
        receipt["graph_held"] = after; receipt["terminal_job"] = tail; persist()
        if after["maximum_gpu_antichain"] > 4:
            raise ValueError("held graph exceeds four GPU lanes")
        for row in receipt["new_jobs"]:
            run(["scontrol", "--clusters=htc", "release", str(row["job_id"])])
            row["released"] = True; persist()
        receipt["released"] = True; persist()
        print(json.dumps({"status": "RELEASED", "first_job": receipt["new_jobs"][0]["job_id"],
                          "terminal_job": tail, "jobs": len(receipt["new_jobs"]),
                          "maximum_gpu_antichain": after["maximum_gpu_antichain"],
                          "final_test_opened": False}))
    except Exception as error:
        receipt["submission_failure"] = repr(error); persist(); raise


if __name__ == "__main__":
    main()
