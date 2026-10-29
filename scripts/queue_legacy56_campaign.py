#!/usr/bin/env python3
"""Submit the next registered gate only after its predecessor passed."""

import argparse
import json
import subprocess
from pathlib import Path
from register_legacy56_campaign import register
from audit_legacy56_corpus import atomic_json
from validate_experiment import validate


def queue(project, inventory, arm, index):
    # Recheck the original source lock before registering each later stage.
    validate(project / "experiment-manifests/NCM-020.json")
    manifest = register(project, inventory, "arm", arm, index)
    data = json.loads(manifest.read_text())
    experiment_id = data["experiment_id"]
    # One scheduler job per stage; no full training can start from an unchecked dependency.
    template = (project / "submit-jobs/legacy56_gate.template").read_text()
    launch = project / "submit-jobs" / f"train_{experiment_id.lower().replace('-', '')}_legacy56.sbatch"
    if launch.exists():
        raise FileExistsError(launch)
    launch.write_text(template.replace("@ID@", experiment_id).replace("@ARM@", arm)
                     .replace("@INDEX@", str(index)).replace("@INVENTORY@", str(inventory))
                     .replace("@PARTITION@", "medium" if index == 3 else "short")
                     .replace("@TIME@", ["01:00:00", "04:00:00", "08:00:00", "2-00:00:00"][index]))
    result = validate(manifest, launch)
    submitted = subprocess.run(["sbatch", "--parsable", str(launch)], capture_output=True, text=True, check=True).stdout.strip()
    result.update({"job_id": submitted, "arm": arm, "stage_index": index,
                   "wandb_url": f"https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/{data['wandb']['run_id']}"})
    records = project / "campaign-status/legacy56_full_corpus_v1"
    records.mkdir(parents=True, exist_ok=True)
    atomic_json(records / f"{experiment_id}.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--arm", choices=["bridge", "transformer", "full_stack"])
    p.add_argument("--stage-index", type=int, choices=range(4), default=0)
    p.add_argument("--all-arms", action="store_true")
    a = p.parse_args()
    for arm in ["bridge", "transformer", "full_stack"] if a.all_arms else [a.arm]:
        queue(a.project_root.resolve(), a.inventory.resolve(), arm, a.stage_index)
