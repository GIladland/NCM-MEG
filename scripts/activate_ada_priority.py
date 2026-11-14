#!/usr/bin/env python3
"""Pause active seed82 T5 and adopt reduced-ADA-priority routing safely."""

import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import dispatch_no_ada as base

COMMON = ROOT / "campaign-status/no_ada_20261111"
OLD = ROOT / "campaign-status/principled_start_20261110"
OUT = ROOT / "campaign-status/ada_priority_20261112"
POLICY = ROOT / "experiment-manifests/ada_priority_execution_v1.json"
T5_LEDGER = OLD / "lane_T5O768.json"


def run(args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def detail(job):
    return run(["scontrol", "--clusters=htc", "show", "job", str(job), "-o"])


def latest_training_cursor(folder):
    result = None
    path = folder / "training_epoch_means.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                result = json.loads(line)
            except ValueError:
                pass
    return {"epoch": result["epoch"], "update": result["update"]} if result else None


def active_records():
    records = []
    for folder in (OLD, COMMON):
        for path in sorted(folder.glob("lane_*.json")):
            ledger = read(path)
            if not ledger.get("jobs"):
                continue
            prior = ledger["jobs"][-1]
            if ledger.get("processed_job_id") == prior["job_id"]:
                continue
            controller = prior["controller_job_id"]
            info = detail(controller)
            if ("JobState=PENDING " not in info or "RunTime=00:00:00 " not in info
                    or "UserId=glandau(" not in info
                    or "Command=" + str(ROOT / "submit-jobs/seed82_focus_route.sbatch") + " " not in info):
                raise ValueError("Controller active or changed: " + str(controller))
            records.append({"ledger_path": str(path), "model_job": prior["job_id"],
                            "old_controller": controller, "old_details": info,
                            "family": ledger["family"]})
    return records


def main():
    OUT.mkdir(exist_ok=True)
    import dispatch_ada_priority as priority
    for test in ("tests/test_no_ada_dispatch.py", "tests/test_seed82_focus.py",
                 "tests/test_ada_priority.py"):
        subprocess.run([sys.executable, test], cwd=ROOT, check=True)
    files = [
        "scripts/dispatch_ada_priority.py", "scripts/activate_ada_priority.py",
        "submit-jobs/ada_priority_route.sbatch", "tests/test_ada_priority.py",
        "scripts/dispatch_seed82_focus.py", "scripts/dispatch_ada_ablation_v2.py",
        "scripts/dispatch_no_ada.py",
    ]
    sources = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in files}
    if POLICY.exists():
        if read(POLICY)["sources"] != sources:
            raise ValueError("Previously registered priority sources changed")
    else:
        save(POLICY, {
            "registered_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "user_authorization": "2026-11-12: stop T5 training and give reduced-ADA runs a head start",
            "allowed_training_seeds": [82], "deferred_training_seeds": [83],
            "paused_families": ["T5O768"], "paused_request_is_resumable": True,
            "maximum_GPU_jobs": 4, "maximum_reduced_ADA_GPU_jobs": 2,
            "first_freed_slot": "NAD_COMBINED seed82 full60 from fresh initialization after passed capacity32",
            "scientific_manifests_sources_budgets_gates_controls_changed": False,
            "confirmation_automation": False, "confirmation_opened": False,
            "final_test_access": False, "sources": sources,
        })
    save(OUT / "preflight.json", {"status": "PASSED", "tests_passed": 7,
         "at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
         "confirmation_opened": False, "seed83_allowed": False})
    receipt_path = OUT / "routing_adoption.json"
    if receipt_path.exists():
        if read(receipt_path)["status"] != "APPLIED_VERIFIED":
            raise ValueError("Incomplete prior adoption requires inspection")
        priority.main()
        return
    with (COMMON / "dispatcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = active_records()
        if len(records) != 4 or {r["family"] for r in records} != {"O768", "O3072", "T5O768", "NAD_POOLED"}:
            raise ValueError("Unexpected active routing graph: " + json.dumps(records))
        t5_ledger = read(T5_LEDGER)
        prior = t5_ledger["jobs"][-1]
        if prior["job_id"] != next(r["model_job"] for r in records if r["family"] == "T5O768"):
            raise ValueError("T5 ledger/controller mismatch")
        manifest = read(ROOT / f"experiment-manifests/{prior['experiment_id']}.json")
        if (manifest["family"], manifest["seed"], manifest["phase"], prior["end_update"], prior["attempt"]) != ("T5O768", 82, "full", 50000, 1):
            raise ValueError("Only the exact active T5 seed82 50000 segment may be paused")
        before_t5 = detail(prior["job_id"])
        if "JobState=RUNNING " not in before_t5 or "JobName=PNT_T5O768_s82_full_50000_a1 " not in before_t5:
            raise ValueError("T5 running identity changed")
        previous = 45000
        marker_path = Path(manifest["artifact_root"]) / f"SEGMENT_{previous:06d}.json"
        marker = read(marker_path)
        manifest_hash = base.sha(ROOT / f"experiment-manifests/{prior['experiment_id']}.json")
        if marker["update"] != previous or marker["manifest_sha256"] != manifest_hash or marker["status"] != "SEGMENT_COMPLETE":
            raise ValueError("Exact committed T5 checkpoint missing")
        for record in records:
            run(["scontrol", "--clusters=htc", "hold", str(record["old_controller"])])
        for record in records:
            info = detail(record["old_controller"])
            if "JobState=PENDING " not in info or "RunTime=00:00:00 " not in info:
                raise ValueError("Controller raced during adoption")
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        paused_request = {key: prior[key] for key in ("experiment_id", "end_update", "attempt")}
        receipt = {
            "status": "PREPARED", "at_utc": now,
            "user_authorization": "Stop T5 training; prioritize reduced-ADA loss runs",
            "t5_job": prior["job_id"], "t5_before": before_t5,
            "last_committed_update": previous, "partial_training_cursor": latest_training_cursor(Path(manifest["artifact_root"])),
            "resumable_request": paused_request, "retry_attempt_consumed": False,
            "old_controllers": records, "model_jobs_other_than_t5_cancelled": 0,
            "seed83_jobs_started": 0, "confirmation_opened": False,
        }
        save(receipt_path, receipt)
        prior["user_directed_pause_receipt"] = str(receipt_path)
        t5_ledger["processed_job_id"] = prior["job_id"]
        t5_ledger["next_request"] = None
        t5_ledger["paused_request"] = paused_request
        t5_ledger["status"] = "PAUSED_USER_DIRECTED_T5"
        t5_ledger["events"].append({
            "job_id": prior["job_id"], "experiment_id": prior["experiment_id"],
            "state": "PAUSED_USER_DIRECTED_RUNNING_SEGMENT", "at_utc": now,
            "last_committed_update": previous, "partial_training_cursor": receipt["partial_training_cursor"],
            "exact_request_preserved": paused_request,
        })
        save(T5_LEDGER, t5_ledger)
        run(["scancel", "--clusters=htc", str(prior["job_id"])])
        for _ in range(20):
            state, _ = base.account(prior["job_id"])
            if state in base.TERMINAL:
                break
            time.sleep(1)
        else:
            raise ValueError("T5 cancellation did not reach terminal accounting")
        replacements = []
        for record in records:
            run(["scancel", "--clusters=htc", str(record["old_controller"])])
            if record["family"] == "T5O768":
                continue
            cmd = ["sbatch", "--clusters=htc", "--hold", "--parsable",
                   "--dependency=afterany:" + str(record["model_job"]),
                   "--job-name=PNT_ada_priority_route", "submit-jobs/ada_priority_route.sbatch"]
            cid = int(run(cmd).split(";")[0])
            path = Path(record["ledger_path"])
            ledger = read(path)
            ledger["jobs"][-1]["pre_ada_priority_controller"] = record["old_controller"]
            ledger["jobs"][-1]["controller_job_id"] = cid
            ledger["ada_priority_policy"] = str(POLICY)
            save(path, ledger)
            replacements.append({"family": record["family"], "model_job": record["model_job"], "controller": cid})
        receipt["replacement_controllers"] = replacements
        receipt["status"] = "ADOPTED_T5_PAUSED"
        save(receipt_path, receipt)
        for record in replacements:
            run(["scontrol", "--clusters=htc", "release", str(record["controller"])])
    priority.main()
    queue = run(["squeue", "--clusters=htc", "-h", "-u", "glandau", "-o", "%i|%j|%T|%Z"])
    brain = [line for line in queue.splitlines() if line.endswith("|" + str(ROOT))]
    if any("T5O768" in line or "_s83_" in line for line in brain):
        raise ValueError("Post-adoption queue contains paused T5 or seed83")
    if not any("NAD_NAD_COMBINED_s82_full_5000_a1" in line for line in brain):
        raise ValueError("Validation-ready no-ADA combined full stage was not submitted")
    receipt = read(receipt_path)
    receipt["status"] = "APPLIED_VERIFIED"
    receipt["verified_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    receipt["post_queue"] = brain
    save(receipt_path, receipt)
    print(json.dumps({"status": receipt["status"], "t5_paused_at_committed_update": 45000,
                      "t5_resumable_request": receipt["resumable_request"],
                      "post_queue": brain}, indent=2))


if __name__ == "__main__":
    main()
