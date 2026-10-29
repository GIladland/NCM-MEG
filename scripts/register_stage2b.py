#!/usr/bin/env python3
"""Freeze the 32-row capacity manifest after NCM-003 passes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from register_capacity import manifest, parent, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve()
    prior_marker = project / "artifacts" / "NCM-003" / "PASSED.json"
    prior = json.loads(prior_marker.read_text())
    if prior.get("status") != "PASSED_FITTED":
        raise RuntimeError("NCM-003 has not passed its fitted gate")
    stage0_marker = project / "artifacts" / "NCM-001" / "PASSED.json"
    audit = json.loads((project / "artifacts" / "NCM-001" / "audit.json").read_text())
    registered = json.loads((project / "experiment-manifests" / "NCM-003.json").read_text())
    parents = dict(registered["parents"])
    parents["brainncm_soft_prefix"] = parent(project / "brainncm" / "soft_prefix.py")
    parents["brainncm_train_capacity"] = parent(project / "scripts" / "train_capacity.py")
    parents["brainncm_validator"] = parent(project / "scripts" / "validate_experiment.py")
    parents["brainncm_runtime_requirements"] = parent(project / "requirements-runtime.txt")
    parents["ncm003_result"] = parent(project / "artifacts" / "NCM-003" / "result.json")
    specification = manifest(
        project=project,
        experiment_id="NCM-004",
        stage="2b",
        updates=10000,
        capacity=32,
        success_gate={"matched_strict_f1_min": 0.50, "worst_control_margin_min": 0.25},
        prereq={
            "stage0": {
                "required": True,
                "marker": str(stage0_marker),
                "allowed_status": ["passed"],
            },
            "stage2a": {
                "required": True,
                "marker": str(prior_marker),
                "allowed_status": ["PASSED_FITTED"],
            },
        },
        parents=parents,
        audit=audit,
    )
    output = project / "experiment-manifests" / "NCM-004.json"
    if output.exists():
        raise FileExistsError(f"refusing to alter registered manifest: {output}")
    output.write_text(json.dumps(specification, indent=2, sort_keys=True) + "\n")
    print(f"registered {output} sha256={sha256(output)}")


if __name__ == "__main__":
    main()
