#!/usr/bin/env python3
"""User-directed seed82 routing after pausing T5 for reduced-ADA priority.

Scientific manifests, gates, retries, budgets and trainers remain unchanged.
The operational changes are: omit the paused T5 lane, allow at most two
registered reduced-ADA GPU jobs within the unchanged four-job global cap, and
give the validation-ready no-ADA combined full stage the first freed slot.
"""

import inspect
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import dispatch_no_ada as base
import dispatch_ada_ablation_v2 as ada_v2
import dispatch_seed82_focus as seed82

POLICY = ROOT / "experiment-manifests/ada_priority_execution_v2.json"
OUT = ROOT / "campaign-status/ada_priority_20261112"


def read(path):
    value = ada_v2.read(path)
    if Path(path) == base.OLD / "model_registration.json":
        value["arms"] = {key: val for key, val in value["arms"].items() if key != "T5O768"}
    return value


def transformed_gpu_queue():
    source = inspect.getsource(base.gpu_queue)
    before = "if sum(name.startswith('NAD_') for _, name in jobs) > 1:"
    after = "if sum(name.startswith('NAD_') for _, name in jobs) > 2:"
    if source.count(before) != 1:
        raise ValueError("Frozen ablation-width guard changed")
    return source.replace(before, after)


def gpu_queue():
    namespace = dict(vars(base))
    exec(compile(transformed_gpu_queue(), __file__, "exec"), namespace)
    return namespace["gpu_queue"]()


def callback(job):
    cmd = ["sbatch", "--clusters=htc", "--hold", "--parsable",
           f"--dependency=afterany:{job}", "--job-name=PNT_ada_priority_route",
           "submit-jobs/ada_priority_route.sbatch"]
    cid = int(seed82.guarded_run(cmd).split(";")[0])
    seed82.guarded_run(["scontrol", "--clusters=htc", "release", str(cid)])
    return cid


def transformed_dispatch():
    source = ada_v2.transformed_dispatch()
    status_before = "ledger['status'] = 'READY_FOR_GLOBAL_SLOT' if ledger.get('next_request') else 'LANE_FINISHED'"
    status_after = "ledger['status'] = 'READY_FOR_GLOBAL_SLOT' if ledger.get('next_request') else 'SEED82_TERMINAL_REPLICATION_DEFERRED'; ledger['deferred_training_seeds'] = [83]; ledger['focus_policy'] = str(POLICY)"
    if source.count(status_before) != 1:
        raise ValueError("Frozen lane-status site changed")
    source = source.replace(status_before, status_after)
    width_before = "nad_active = any(n.startswith('NAD_') for _, n in jobs)\n            candidates = [r for r in ready if r[0] == OLD or not nad_active]"
    width_after = "nad_active = sum(n.startswith('NAD_') for _, n in jobs) >= 2\n            candidates = [r for r in ready if r[0] == OLD or not nad_active]"
    if source.count(width_before) != 1:
        raise ValueError("Frozen candidate-width site changed")
    source = source.replace(width_before, width_after)
    sort_before = "0 if r[0] == OUT and not nad_active else 1,\n                r[3]['seed'],"
    sort_after = "0 if r[0] == OUT and not nad_active else 1,\n                0 if r[2]['family'] == 'NAD_COMBINED' and r[3]['phase'] == 'full' else 1,\n                r[3]['seed'],"
    if source.count(sort_before) != 1:
        raise ValueError("Frozen priority-sort site changed")
    return source.replace(sort_before, sort_after)


def verify_policy():
    policy = base.read(POLICY)
    if policy["allowed_training_seeds"] != [82] or policy["paused_families"] != ["T5O768"]:
        raise ValueError("User-directed priority policy changed")
    if policy["maximum_GPU_jobs"] != 4 or policy["maximum_reduced_ADA_GPU_jobs"] != 2:
        raise ValueError("Priority resource limits changed")
    for rel, expected in policy["sources"].items():
        if base.sha(ROOT / rel) != expected:
            raise ValueError("ADA-priority source drift: " + rel)
    if base.read(OUT / "preflight.json")["status"] != "PASSED":
        raise ValueError("ADA-priority preflight missing")
    if not (OUT / "routing_adoption.json").exists():
        raise ValueError("ADA-priority callback adoption missing")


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
