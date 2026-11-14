#!/usr/bin/env python3
"""Queue NCM-251--256 behind one existing terminal GPU lane."""

from __future__ import annotations

import datetime
import concurrent.futures
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "campaign-status/prefix2s_best_20261109"
ANCHOR = 9304472  # NCM-250 terminal retry; resource dependency only.


def run(command: list[str]) -> str:
    return subprocess.check_output(command, text=True).strip()


def live(job: int) -> dict[str, str]:
    raw = run(["scontrol", "--clusters=htc", "show", "job", "-o", str(job)])
    return dict(field.split("=", 1) for field in raw.split() if "=" in field) | {"raw": raw}


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def graph_snapshot() -> dict:
    """Compute the NCM GPU antichain from one scheduler inventory snapshot."""
    queue = run(["squeue", "--clusters=htc", "-u", "glandau", "-h", "-o", "%i|%j|%T|%R"])
    ids = []
    for row in queue.splitlines():
        job, name, _state, reason = row.split("|", 3)
        if not name.startswith("NCM") or reason == "(DependencyNeverSatisfied)":
            continue
        if not job.isdigit():
            raise ValueError("unexpected NCM scheduler array")
        ids.append(int(job))

    def maybe_live(job: int):
        try:
            return job, live(job)
        except subprocess.CalledProcessError:
            return job, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        observed = dict(pool.map(maybe_live, ids))
    disappeared = sorted(job for job, state in observed.items() if state is None)
    jobs = {job: state for job, state in observed.items() if state is not None}
    edges = {job: set() for job in jobs}
    gpus = []
    for job, state in jobs.items():
        dependency = state.get("Dependency", "")
        if "?" not in dependency:
            edges[job] = {
                int(parent) for parent in re.findall(r"(?:afterok|afterany|afternotok):(\d+)", dependency)
                if int(parent) in jobs
            }
        tres = state.get("TRES", "")
        if "gres/gpu=1" in tres:
            gpus.append(job)
        elif re.search(r"gres/gpu=[2-9]", tres):
            raise ValueError("multi-GPU allocation absent from campaign proof")

    def ancestors(job: int, seen: set[int] | None = None) -> set[int]:
        seen = set() if seen is None else seen
        for parent in edges[job]:
            if parent not in seen:
                seen.add(parent)
                ancestors(parent, seen)
        return seen

    order = {job: ancestors(job) & set(gpus) for job in gpus}
    matching = {}

    def augment(job: int, seen: set[int]) -> bool:
        for ancestor in order[job]:
            if ancestor in seen:
                continue
            seen.add(ancestor)
            if ancestor not in matching or augment(matching[ancestor], seen):
                matching[ancestor] = job
                return True
        return False

    width = len(gpus) - sum(augment(job, set()) for job in gpus)
    return {
        "maximum_gpu_antichain": width,
        "gpu_jobs": gpus,
        "order": {str(job): sorted(value) for job, value in order.items()},
        "queue": queue.splitlines(),
        "jobs": jobs,
        "snapshot_jobs_disappeared_before_scontrol": disappeared,
    }


def main() -> None:
    if str(ROOT) != "/data/engs-pnpl/glandau/BrainNCM":
        raise ValueError("ARC only")
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    from validate_prefix2s_best import sha, validate

    receipt_path = OUT / "execution.json"
    if receipt_path.exists():
        raise FileExistsError("inspect existing receipt; never duplicate submissions")
    for number in range(251, 257):
        validate(ROOT / f"experiment-manifests/NCM-{number}.json", pending=True, sources_only=True)
    anchor = live(ANCHOR)
    if anchor["JobState"] != "PENDING" or anchor["RunTime"] != "00:00:00" or anchor["JobName"] != "NCM250_t5_60000_a2":
        raise ValueError("NCM-250 terminal anchor changed")
    if any((ROOT / f"artifacts/NCM-{number}").exists() for number in range(251, 257)):
        raise FileExistsError("a prefix2s artifact directory already exists")
    free = shutil.disk_usage(ROOT / "artifacts").free
    if free < 30 * 1024**3:
        raise ValueError("less than 30GiB project headroom")
    before = graph_snapshot()
    if before["maximum_gpu_antichain"] > 4:
        raise ValueError("existing GPU graph exceeds width four")
    receipt = {
        "registered_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "submission_source_sha256": sha(ROOT / "scripts/submit_prefix2s_best.py"),
        "manifests": {f"NCM-{number}": sha(ROOT / f"experiment-manifests/NCM-{number}.json") for number in range(251, 257)},
        "anchor": anchor, "anchor_is_resource_only_not_scientific_parent": True,
        "graph_before": before, "storage_free_bytes": free, "new_jobs": [],
        "released": False, "final_test_opened": False,
    }
    save(receipt_path, receipt)

    def persist() -> None:
        save(receipt_path, receipt)

    def submit_gpu(experiment: str, endpoint: int, wall: str, dependencies: list[int], previous: int | None = None) -> int:
        environment = f"ALL,NCM_PREFIX2_ID={experiment},NCM_PREFIX2_END={endpoint}"
        if previous is not None:
            environment += f",NCM_PREFIX2_PREVIOUS_ATTEMPT={previous}"
        command = [
            "sbatch", "--clusters=htc", "--hold", "--parsable", "--time=" + wall,
            "--job-name=" + experiment.replace("-", "") + f"_prefix2_{endpoint}_" + ("a2" if previous else "a1"),
            "--export=" + environment,
            "--dependency=afterany:" + ":".join(map(str, dependencies)),
            "submit-jobs/prefix2s_best.sbatch",
        ]
        job = int(run(command).split(";")[0])
        row = {"job_id": job, "experiment_id": experiment, "end_update": endpoint,
               "wall": wall, "dependencies": dependencies, "retry_of": previous, "released": False}
        receipt["new_jobs"].append(row); persist()
        state = live(job)
        if state["JobState"] != "PENDING" or state["RunTime"] != "00:00:00" or "gres/gpu=1" not in state.get("TRES", ""):
            raise ValueError("held GPU verification failed")
        row["held_audit"] = state; persist()
        return job

    def pair(experiment: str, endpoint: int, wall: str, dependencies: list[int]) -> int:
        first = submit_gpu(experiment, endpoint, wall, dependencies)
        return submit_gpu(experiment, endpoint, wall, [first], previous=first)

    try:
        asset_job = int(run([
            "sbatch", "--clusters=htc", "--hold", "--parsable", "--job-name=NCM251_prefix2_asset",
            "submit-jobs/prepare_prefix2s_best.sbatch",
        ]).split(";")[0])
        asset_row = {"job_id": asset_job, "experiment_id": "NCM-251", "role": "cpu_asset_audit",
                     "dependencies": [], "released": False, "held_audit": live(asset_job)}
        receipt["new_jobs"].append(asset_row); persist()
        if asset_row["held_audit"]["JobState"] != "PENDING" or asset_row["held_audit"]["RunTime"] != "00:00:00":
            raise ValueError("held asset job verification failed")
        tail = pair("NCM-252", 2, "01:00:00", [ANCHOR, asset_job])
        tail = pair("NCM-253", 5000, "12:00:00", [tail])
        tail = pair("NCM-254", 10000, "12:00:00", [tail])
        for endpoint in range(5000, 60001, 5000):
            tail = pair("NCM-255", endpoint, "08:00:00", [tail])
        first_coarse = int(run([
            "sbatch", "--clusters=htc", "--hold", "--parsable", "--job-name=NCM256_prefix2_coarse_a1",
            "--dependency=afterany:" + str(tail), "submit-jobs/prefix2s_coarse.sbatch",
        ]).split(";")[0])
        receipt["new_jobs"].append({"job_id": first_coarse, "experiment_id": "NCM-256", "role": "frozen_coarse",
                                    "dependencies": [tail], "retry_of": None, "released": False,
                                    "held_audit": live(first_coarse)}); persist()
        retry_coarse = int(run([
            "sbatch", "--clusters=htc", "--hold", "--parsable", "--job-name=NCM256_prefix2_coarse_a2",
            "--dependency=afterany:" + str(first_coarse),
            "--export=ALL,NCM_PREFIX2_COARSE_PREVIOUS_ATTEMPT=" + str(first_coarse),
            "submit-jobs/prefix2s_coarse.sbatch",
        ]).split(";")[0])
        receipt["new_jobs"].append({"job_id": retry_coarse, "experiment_id": "NCM-256", "role": "frozen_coarse",
                                    "dependencies": [first_coarse], "retry_of": first_coarse, "released": False,
                                    "held_audit": live(retry_coarse)}); persist()
        after = graph_snapshot()
        receipt["graph_held"] = after; receipt["terminal_job"] = retry_coarse; persist()
        if after["maximum_gpu_antichain"] > 4:
            raise ValueError("held graph exceeds four GPU lanes")
        for row in receipt["new_jobs"]:
            run(["scontrol", "--clusters=htc", "release", str(row["job_id"])])
            row["released"] = True; persist()
        receipt["released"] = True; persist()
        print(json.dumps({"status": "RELEASED", "asset_job": asset_job,
                          "first_gpu_job": receipt["new_jobs"][1]["job_id"],
                          "terminal_job": retry_coarse, "jobs": len(receipt["new_jobs"]),
                          "maximum_gpu_antichain": after["maximum_gpu_antichain"],
                          "final_test_opened": False}))
    except Exception as error:
        receipt["submission_failure"] = repr(error); persist(); raise


if __name__ == "__main__":
    main()
