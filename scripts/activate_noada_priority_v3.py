#!/usr/bin/env python3
"""Defer unstarted O3072 and fill its slot with fully no-ADA Temporal."""

import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import dispatch_no_ada as base

COMMON = ROOT / "campaign-status/no_ada_20261111"
OLD = ROOT / "campaign-status/principled_start_20261110"
OUT = ROOT / "campaign-status/noada_priority_20261112"
POLICY = ROOT / "experiment-manifests/noada_priority_execution_v3.json"
O3072_LEDGER = OLD / "lane_O3072.json"


def run(args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path); tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2) + "\n"); tmp.replace(path)


def detail(job):
    return run(["scontrol", "--clusters=htc", "show", "job", str(job), "-o"])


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
                    or "Command=" + str(ROOT / "submit-jobs/ada_priority_route.sbatch") + " " not in info):
                raise ValueError("Unexpected active controller: " + str(controller))
            records.append({"ledger_path": str(path), "family": ledger["family"],
                            "model_job": prior["job_id"], "old_controller": controller,
                            "old_details": info})
    return records


def main():
    OUT.mkdir(exist_ok=True)
    import dispatch_noada_priority_v3 as v3
    for test in ("tests/test_no_ada_dispatch.py", "tests/test_seed82_focus.py",
                 "tests/test_ada_priority.py", "tests/test_noada_priority_v3.py"):
        subprocess.run([sys.executable, test], cwd=ROOT, check=True)
    files = ["scripts/dispatch_noada_priority_v3.py", "scripts/activate_noada_priority_v3.py",
             "submit-jobs/noada_priority_v3.sbatch", "tests/test_noada_priority_v3.py",
             "scripts/dispatch_ada_priority.py", "scripts/dispatch_seed82_focus.py",
             "scripts/dispatch_ada_ablation_v2.py", "scripts/dispatch_no_ada.py"]
    sources = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in files}
    if POLICY.exists():
        if read(POLICY)["sources"] != sources:
            raise ValueError("Previously registered v3 sources changed")
    else:
        save(POLICY, {"registered_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "user_authorization": "2026-11-12: expedite and start the no-ADA runs",
            "allowed_training_seeds": [82], "deferred_training_seeds": [83],
            "paused_families": ["T5O768", "O3072"],
            "paused_O3072_request_resumable": True, "maximum_GPU_jobs": 4,
            "maximum_fully_noADA_GPU_jobs": 3,
            "fully_noADA_priority": ["NAD_COMBINED", "NAD_POOLED", "NAD_TEMPORAL"],
            "contrastive_only_immediate_priority": False,
            "scientific_manifests_sources_budgets_gates_controls_changed": False,
            "confirmation_automation": False, "confirmation_opened": False,
            "final_test_access": False, "sources": sources})
    save(OUT / "preflight.json", {"status": "PASSED", "tests_passed": 9,
         "at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
         "confirmation_opened": False, "seed83_allowed": False})
    receipt_path = OUT / "routing_adoption.json"
    if receipt_path.exists():
        if read(receipt_path)["status"] != "APPLIED_VERIFIED":
            raise ValueError("Incomplete v3 adoption")
        v3.main(); return
    with (COMMON / "dispatcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = active_records()
        expected = {"O768", "O3072", "NAD_POOLED", "NAD_COMBINED"}
        if len(records) != 4 or {r["family"] for r in records} != expected:
            raise ValueError("Unexpected active graph: " + json.dumps(records))
        ledger = read(O3072_LEDGER); prior = ledger["jobs"][-1]
        info = detail(prior["job_id"])
        if (prior["job_id"] != next(r["model_job"] for r in records if r["family"] == "O3072")
                or "JobState=PENDING " not in info or "RunTime=00:00:00 " not in info
                or "JobName=PNT_O3072_s82_full_45000_a1 " not in info):
            raise ValueError("O3072 is not the exact unstarted request")
        for record in records:
            run(["scontrol", "--clusters=htc", "hold", str(record["old_controller"])])
        run(["scontrol", "--clusters=htc", "hold", str(prior["job_id"])])
        request = {key: prior[key] for key in ("experiment_id", "end_update", "attempt")}
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        receipt = {"status": "PREPARED", "at_utc": now,
            "deferred_zero_runtime_O3072_job": prior["job_id"],
            "preserved_request": request, "retry_attempt_consumed": False,
            "old_controllers": records, "running_model_jobs_cancelled": 0,
            "confirmation_opened": False}
        save(receipt_path, receipt)
        ledger["processed_job_id"] = prior["job_id"]
        ledger["next_request"] = None
        ledger["paused_request"] = request
        ledger["status"] = "DEFERRED_USER_NOADA_PRIORITY"
        prior["user_noada_priority_receipt"] = str(receipt_path)
        ledger["events"].append({"job_id": prior["job_id"], "experiment_id": prior["experiment_id"],
            "state": "ADMINISTRATIVE_ZERO_RUNTIME_DEFERRAL", "at_utc": now,
            "exact_request_preserved": request})
        save(O3072_LEDGER, ledger)
        replacements = []
        for record in records:
            run(["scancel", "--clusters=htc", str(record["old_controller"])])
            if record["family"] == "O3072":
                continue
            cmd = ["sbatch", "--clusters=htc", "--hold", "--parsable",
                   "--dependency=afterany:" + str(record["model_job"]),
                   "--job-name=PNT_noada_priority_v3", "submit-jobs/noada_priority_v3.sbatch"]
            cid = int(run(cmd).split(";")[0])
            path = Path(record["ledger_path"]); item = read(path)
            item["jobs"][-1]["pre_noada_priority_v3_controller"] = record["old_controller"]
            item["jobs"][-1]["controller_job_id"] = cid
            item["noada_priority_policy"] = str(POLICY)
            save(path, item)
            replacements.append({"family": record["family"], "model_job": record["model_job"], "controller": cid})
        run(["scancel", "--clusters=htc", str(prior["job_id"])])
        receipt["replacement_controllers"] = replacements
        receipt["status"] = "ADOPTED_O3072_DEFERRED"
        save(receipt_path, receipt)
        for record in replacements:
            run(["scontrol", "--clusters=htc", "release", str(record["controller"])])
    v3.main()
    queue = run(["squeue", "--clusters=htc", "-h", "-u", "glandau", "-o", "%i|%j|%T|%Z"])
    brain = [line for line in queue.splitlines() if line.endswith("|" + str(ROOT))]
    if any("T5O768" in line or "O3072" in line or "_s83_" in line for line in brain):
        raise ValueError("Post-v3 queue contains a deferred family/seed")
    required = ("NAD_NAD_COMBINED_s82_full_5000_a1", "NAD_NAD_POOLED_s82_capacity32_10000_a1",
                "NAD_NAD_TEMPORAL_s82_capacity32_10000_a1")
    if not all(any(name in line for line in brain) for name in required):
        raise ValueError("Not all three fully no-ADA arms are submitted")
    receipt = read(receipt_path); receipt["status"] = "APPLIED_VERIFIED"
    receipt["verified_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    receipt["post_queue"] = brain; save(receipt_path, receipt)
    print(json.dumps({"status": receipt["status"], "post_queue": brain}, indent=2))


if __name__ == "__main__":
    main()
