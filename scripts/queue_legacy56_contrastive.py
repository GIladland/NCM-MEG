#!/usr/bin/env python3
"""Register and submit the next contrastive NCM gate after its predecessor passes."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from audit_legacy56_corpus import atomic_json
from register_legacy56_contrastive import register
from validate_legacy56_contrastive import validate


def queue(project: Path, inventory: Path, index: int) -> None:
    manifest = register(project, inventory, index)
    data = json.loads(manifest.read_text())
    experiment_id = data["experiment_id"]
    template = (project / "submit-jobs/legacy56_contrastive_gate.template").read_text()
    launcher = project / "submit-jobs" / f"train_{experiment_id.lower().replace('-', '')}_legacy56_contrastive.sbatch"
    if launcher.exists():
        raise FileExistsError(launcher)
    launcher.write_text(template.replace("@ID@", experiment_id).replace("@INDEX@", str(index))
        .replace("@INVENTORY@", str(inventory)).replace("@PARTITION@", "medium" if index == 3 else "short")
        .replace("@TIME@", ["02:00:00", "08:00:00", "12:00:00", "2-00:00:00"][index]))
    checked = validate(manifest, launcher)
    env = {key: value for key, value in os.environ.items() if not key.startswith("SBATCH_")}
    submitted = subprocess.check_output(["sbatch", "--parsable", str(launcher)], text=True, env=env).strip()
    checked.update({"job_id": submitted, "stage_index": index,
        "wandb_url": f"https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/{data['wandb']['run_id']}"})
    records = project / "campaign-status/legacy56_contrastive_v1"
    records.mkdir(parents=True, exist_ok=True)
    atomic_json(records / f"{experiment_id}.json", checked)
    print(json.dumps(checked, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--stage-index", type=int, choices=range(4), required=True)
    args = parser.parse_args()
    queue(args.project_root.resolve(), args.inventory.resolve(), args.stage_index)
