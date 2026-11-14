from __future__ import annotations

import json
from pathlib import Path

import pytest

from brainncm.wandb_validation_contract import (
    CONTROLS,
    PROJECT,
    SCHEMA,
    SIMPLE_PANEL_KEYS,
    TRAJECTORY_GROUP,
    gate_summary,
    panel_metrics,
    validate_manifest_set,
    validation_epoch_row,
)
from brainncm.wandb_decoding_sensitivity_contract import validate_decoding_manifest


def panel(rows: int) -> dict:
    targets = ["Holmes found the letter"] * rows
    matched = ["Holmes letter"] * rows
    outputs = {condition: ["nothing useful"] * rows for condition in CONTROLS}
    outputs["matched"] = matched
    outputs["circular"] = ["letter"] * rows
    return {"targets": targets, "outputs": outputs}


def wandb(phase: str) -> dict:
    value = {
        "entry_role": "shared_experiment_run",
        "project": PROJECT,
        "group": TRAJECTORY_GROUP,
        "experiment_key": "example_arm_s82",
        "run_id": "example-arm-s82",
        "run_name": "Example arm seed 82",
        "schema": SCHEMA,
        "phase": phase,
        "resume": "allow_exact_identity_only",
        "publish_gate_trajectory": False,
    }
    if phase == "full":
        value.update(
            trajectory_panel="validation400",
            trajectory_frequency="every_complete_epoch",
        )
    if phase == "decoding_sensitivity":
        value.update(
            trajectory_panel="validation400",
            trajectory_frequency="fixed_cfg_scale_grid",
        )
    return value


def test_simple_validation400_names_and_counts():
    row = panel_metrics(panel(400), "validation400", expected_rows=400)
    assert {f"validation400/{key}" for key in SIMPLE_PANEL_KEYS} <= set(row)
    assert row["validation400/rows_hit"] == 400
    assert row["validation400/words_hit"] == 800
    assert row["validation400/different_words_hit"] == 2
    assert row["validation400/f1_content"] > row["validation400/f1_content_circular"]
    assert row["validation400/collapse_unique_outputs"] == 1


def test_epoch_row_rejects_partial_validation_panel():
    with pytest.raises(ValueError, match="exactly 400"):
        validation_epoch_row(epoch=1, optimizer_update=10, validation400=panel(399))


def test_gate_summary_is_compact_and_has_no_validation_metrics():
    row = gate_summary(
        phase="capacity32",
        status="PASSED_FITTED",
        experiment_id="NCM-114",
        matched_f1=.9,
        margin=.8,
    )
    assert row["gate/capacity32_complete"] == 1
    assert not any(key.startswith("validation400/") for key in row)


def test_all_phases_share_exactly_one_run_identity():
    manifests = [
        {"experiment_id": "NCM-113", "wandb": wandb("smoke")},
        {"experiment_id": "NCM-114", "wandb": wandb("capacity4")},
        {"experiment_id": "NCM-115", "wandb": wandb("capacity32")},
        {"experiment_id": "NCM-116", "wandb": wandb("full")},
    ]
    validate_manifest_set(manifests)


def test_decoding_sensitivity_uses_fixed_scale_axis():
    validate_decoding_manifest(
        {"experiment_id": "NCM-127", "wandb": wandb("decoding_sensitivity")}
    )


def test_second_wandb_identity_for_same_arm_fails():
    first = {"experiment_id": "NCM-113", "wandb": wandb("smoke")}
    second_wandb = wandb("full")
    second_wandb["run_id"] = "a-second-run"
    second = {"experiment_id": "NCM-114", "wandb": second_wandb}
    with pytest.raises(ValueError, match="one W&B run identity"):
        validate_manifest_set([first, second])


def test_every_new_registered_manifest_obeys_contract():
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "experiment-manifests").glob("NCM-*.json"))
    manifests = []
    for path in paths:
        number = int(path.stem.split("-")[1])
        if number >= 113:
            manifests.append(json.loads(path.read_text()))
    ordinary = [m for m in manifests if m["wandb"].get("phase") not in
                {"decoding_sensitivity", "frozen_decoding_snapshots"}]
    decoding = [m for m in manifests if m["wandb"].get("phase") == "decoding_sensitivity"]
    validate_manifest_set(ordinary)
    for manifest in decoding:
        validate_decoding_manifest(manifest)
    import sys
    sys.path.insert(0, str(root / 'scripts'))
    from validate_meg_lexical_rerank import validate as validate_frozen_ranking
    for manifest in manifests:
        if manifest['wandb'].get('phase') == 'frozen_decoding_snapshots':
            validate_frozen_ranking(root / 'experiment-manifests' / (manifest['experiment_id']+'.json'),
                                    local_sources_only=True)

