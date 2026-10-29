#!/usr/bin/env python3
"""Register operational retries for NCM-007 through NCM-011 failures."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from register_capacity import parent, sha256


RETRIES = {
    "NCM-007": ("NCM-012", "CUDA RNG state was deserialized onto CUDA instead of retained as a CPU ByteTensor."),
    "NCM-008": ("NCM-013", "New LoRA parameters were allocated on CPU after the base NCM had moved to CUDA."),
    "NCM-009": ("NCM-014", "The external VQ-VAE tuple was incorrectly treated as an nn.Module."),
    "NCM-010": ("NCM-015", "The separately held VQ-VAE parameters were never re-enabled for training."),
    "NCM-011": ("NCM-016", "Dependency on the failed full-pipeline smoke was never satisfied."),
}


def renamed_wandb(record: dict[str, object], old: str, new: str) -> dict[str, object]:
    updated = copy.deepcopy(record)
    updated["group"] = str(updated["group"]).replace(old, new)
    updated["run_name"] = str(updated["run_name"]).replace(old, new)
    updated["run_id"] = str(updated["run_id"]).replace(old.lower().replace("-", ""), new.lower().replace("-", ""))
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve()

    created: dict[str, Path] = {}
    for old, (new, reason) in RETRIES.items():
        old_path = project / "experiment-manifests" / f"{old}.json"
        new_path = project / "experiment-manifests" / f"{new}.json"
        if new_path.exists():
            raise FileExistsError(f"refusing to alter registered manifest: {new_path}")
        manifest = json.loads(old_path.read_text())
        manifest["experiment_id"] = new
        manifest["status"] = "PLANNED"
        manifest["artifact_root"] = str(project / "artifacts" / new)
        manifest["wandb"] = renamed_wandb(manifest["wandb"], old, new)
        manifest["operational_retry"] = {
            "failed_experiment_id": old,
            "failure_class": "IMPLEMENTATION_FAILURE_NO_SCIENTIFIC_RESULT",
            "failure_reason": reason,
            "scientific_recipe_changed": False,
        }

        parents = manifest["parents"]
        if "validation_runner" in parents:
            parents["validation_runner"] = parent(project / "scripts" / "train_validation_pilot.py")
        if "adaptation_runner" in parents:
            parents["adaptation_runner"] = parent(project / "scripts" / "train_adaptation_pilot.py")
        if "lora_implementation" in parents:
            parents["lora_implementation"] = parent(project / "brainncm" / "lora.py")
        if "full_pipeline_runner" in parents:
            parents["full_pipeline_runner"] = parent(project / "scripts" / "train_full_ncm_pipeline.py")

        if old in {"NCM-010", "NCM-011"}:
            parents.pop("ncm009_manifest", None)
            parents["ncm014_manifest"] = parent(created["NCM-014"])
        if old == "NCM-011":
            manifest["runtime_prerequisite"] = {
                "experiment_id": "NCM-015",
                "marker": str(project / "artifacts" / "NCM-015" / "PASSED.json"),
                "allowed_status": "SMOKE_PASSED",
            }
            parents["ncm015_manifest"] = parent(created["NCM-015"])

        new_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        created[new] = new_path
        print(f"registered {new_path} sha256={sha256(new_path)}")


if __name__ == "__main__":
    main()
