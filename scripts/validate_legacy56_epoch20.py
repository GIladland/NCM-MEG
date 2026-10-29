#!/usr/bin/env python3
"""Validate the fixed epoch-20 extension and its sealed epoch-one parent."""

import argparse
import json
from pathlib import Path

from validate_experiment import PreflightError, validate as validate_base
from validate_legacy56_one_epoch import validate_policy as validate_parent_policy


BUDGET = {"minimum_epochs": 20, "maximum_epochs": 20, "start_epoch": 1,
          "evaluation_epochs": [5, 10, 15, 20], "expected_optimizer_updates": 81520,
          "additional_optimizer_updates": 77444, "early_stopping": False}


def validate_policy(m, audit, parent):
    validate_parent_policy(parent, audit)

    def require(value, message):
        if not value:
            raise PreflightError(message)

    require((m.get("experiment_id"), m.get("campaign"), m.get("stage")) ==
            ("NCM-034", "legacy56_epoch20_v1", "3-pilot-legacy56-epoch20"), "wrong extension lineage")
    require(m.get("completion_gate") == BUDGET, "epoch-20 budget or evaluation schedule changed")
    for key in ("data", "optimizer", "seeds", "adaptation", "trainable_parameters",
                "frozen_parameters", "primary_metric", "representation_source",
                "controls", "no_exact_generation", "test_lock_state", "evidence_label"):
        require(m.get(key) == parent.get(key), f"parent scientific recipe changed: {key}")
    require(m.get("success_gate", {}).get("formal_stage3_pass") is False,
            "twenty-epoch diagnostic cannot promote a formal stage")
    require(m.get("checkpoint_interval_updates") == 500, "checkpoint interval changed")
    require(m.get("selection_rule") == "Fixed epoch-20 endpoint; intermediate evaluations are descriptive only.",
            "endpoint selection changed")
    continuation = m.get("continuation", {})
    require(continuation.get("experiment_id") == "NCM-033" and
            continuation.get("start_epoch") == 1 and continuation.get("start_global_step") == 4076 and
            continuation.get("mode") == "full_model_optimizer_rng_sampler_cursor", "full-state continuation required")
    require(continuation.get("checkpoint") == m["parents"]["parent_resume"]["path"] and
            continuation.get("manifest_sha256") == m["parents"]["parent_manifest"]["sha256"],
            "continuation is not bound to parent hashes")
    require(m.get("prerequisites", {}).get("parent_completed", {}).get("required") is True,
            "finalized parent required")
    override = m.get("user_override", {})
    require(bool(override.get("request")) and override.get("budget") == "20 total epochs" and
            override.get("pending_32_row_gate") == "explicit exploratory extension of NCM-033 only",
            "scoped user extension required")
    require(m.get("scheduler_budget") == {"maximum_segments": 4, "hours_per_segment": 12,
            "retry_states": ["TIMEOUT", "NODE_FAIL", "PREEMPTED"]}, "operational retry scope changed")


def validate_resume_payload(value, *, initial):
    required = {"models", "optimizer", "epoch", "completed", "global_step", "python_rng",
                "numpy_rng", "torch_rng", "cuda_rng", "order", "next_batch", "totals", "seen"}
    if required - value.keys() or not value.get("optimizer", {}).get("state"):
        raise PreflightError("missing optimizer/RNG/sampler state; warm starts forbidden")
    if initial and (value["epoch"], value["completed"], value["global_step"], value["order"], value["next_batch"]) != (1, 1, 4076, None, 0):
        raise PreflightError("parent is not the completed epoch-one full resume state")
    if not 1 <= value["epoch"] <= 20 or not 4076 <= value["global_step"] <= 81520:
        raise PreflightError("resume cursor outside registered continuation")


def validate(manifest_path, launcher_path=None):
    m = json.loads(Path(manifest_path).read_text())
    parent = json.loads(Path(m["parents"]["parent_manifest"]["path"]).read_text())
    audit = json.loads(Path(m["data"]["split_audit_path"]).read_text())
    validate_policy(m, audit, parent)
    checked = validate_base(Path(manifest_path), Path(launcher_path) if launcher_path else None)
    result = json.loads(Path(m["parents"]["parent_result"]["path"]).read_text())
    index = json.loads(Path(m["parents"]["parent_artifact_index"]["path"]).read_text())
    if not (result.get("registered_budget_complete") is True and result.get("checkpoint_reload_identical") is True and
            result.get("epochs_completed") == 1 and result.get("updates_completed") == 4076 and
            result.get("manifest_sha256") == m["continuation"]["manifest_sha256"] and
            index["files"]["resume.pt"]["sha256"] == m["parents"]["parent_resume"]["sha256"]):
        raise PreflightError("parent completion/replay/hash verification failed")
    return checked


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--launcher", type=Path)
    a = p.parse_args()
    print(json.dumps(validate(a.manifest, a.launcher), indent=2), flush=True)
