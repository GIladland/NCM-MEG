#!/usr/bin/env python3
"""Seed82 routing with three fully no-ADA slots and paused T5/O3072 lanes."""

import inspect
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import dispatch_no_ada as base
import dispatch_ada_ablation_v2 as ada_v2
import dispatch_seed82_focus as seed82
import dispatch_ada_priority as v2

POLICY = ROOT / "experiment-manifests/noada_priority_execution_v3.json"
OUT = ROOT / "campaign-status/noada_priority_20261112"


def read(path):
    value = ada_v2.read(path)
    if Path(path) == base.OLD / "model_registration.json":
        value["arms"] = {key: val for key, val in value["arms"].items()
                         if key not in {"T5O768", "O3072"}}
    return value


def transformed_gpu_queue():
    source = v2.transformed_gpu_queue()
    before = "if sum(name.startswith('NAD_') for _, name in jobs) > 2:"
    after = "if sum(name.startswith('NAD_') for _, name in jobs) > 3:"
    if source.count(before) != 1:
        raise ValueError("Frozen v2 ablation guard changed")
    return source.replace(before, after)


def gpu_queue():
    namespace = dict(vars(base))
    exec(compile(transformed_gpu_queue(), __file__, "exec"), namespace)
    return namespace["gpu_queue"]()


def callback(job):
    cmd = ["sbatch", "--clusters=htc", "--hold", "--parsable",
           f"--dependency=afterany:{job}", "--job-name=PNT_noada_priority_v3",
           "submit-jobs/noada_priority_v3.sbatch"]
    cid = int(seed82.guarded_run(cmd).split(";")[0])
    seed82.guarded_run(["scontrol", "--clusters=htc", "release", str(cid)])
    return cid


def transformed_dispatch():
    source = v2.transformed_dispatch()
    width_before = "nad_active = sum(n.startswith('NAD_') for _, n in jobs) >= 2"
    width_after = "nad_active = sum(n.startswith('NAD_') for _, n in jobs) >= 3"
    if source.count(width_before) != 1:
        raise ValueError("Frozen v2 candidate guard changed")
    source = source.replace(width_before, width_after)
    sort_before = "0 if r[2]['family'] == 'NAD_COMBINED' and r[3]['phase'] == 'full' else 1,\n                r[3]['seed'],"
    sort_after = "0 if r[2]['family'] == 'NAD_COMBINED' and r[3]['phase'] == 'full' else 1,\n                0 if r[2]['family'] in ('NAD_COMBINED', 'NAD_POOLED', 'NAD_TEMPORAL') else 1,\n                r[3]['seed'],"
    if source.count(sort_before) != 1:
        raise ValueError("Frozen v2 priority site changed")
    return source.replace(sort_before, sort_after)


def verify_policy():
    policy = base.read(POLICY)
    if policy["allowed_training_seeds"] != [82]:
        raise ValueError("Seed focus changed")
    if policy["maximum_GPU_jobs"] != 4 or policy["maximum_fully_noADA_GPU_jobs"] != 3:
        raise ValueError("Resource policy changed")
    if set(policy["paused_families"]) != {"T5O768", "O3072"}:
        raise ValueError("Paused-family policy changed")
    for rel, expected in policy["sources"].items():
        if base.sha(ROOT / rel) != expected:
            raise ValueError("No-ADA-priority source drift: " + rel)
    if base.read(OUT / "preflight.json")["status"] != "PASSED":
        raise ValueError("No-ADA-priority preflight missing")
    if not (OUT / "routing_adoption.json").exists():
        raise ValueError("No-ADA-priority adoption missing")


def main():
    verify_policy()
    seed82.verify_policy()
    ada_v2.verify_extra()
    namespace = dict(vars(base))
    namespace.update(read=read, run=seed82.guarded_run, callback=callback,
                     next_request=seed82.next_request_seed82, gpu_queue=gpu_queue,
                     POLICY=seed82.POLICY)
    exec(compile(transformed_dispatch(), __file__, "exec"), namespace)
    namespace["main"]()
    import select_contrastive_epochs
    select_contrastive_epochs.main()


if __name__ == "__main__":
    main()
