"""Fail-closed W&B contract for BrainNCM validation trajectories.

The historical 400-row panel is development-exposed, so its namespace is
``validation400`` rather than ``holdout`` or ``test``.  New experiment arms use
one stable W&B run across their audit/gate/full-training phases.  Gate phases
may update compact ``gate/*`` summaries, but only complete validation epochs
may write the trajectory metrics defined here.

This module does not import W&B and does not perform network I/O.  Trainers can
use :func:`define_run_metrics`, :func:`gate_summary`, and
:func:`validation_epoch_row` with an already initialized W&B run.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from .collapse_diagnostics import collapse_diagnostics
from .generation_diagnostics import secondary_metrics
from .strict_content_words import strict_content_overlap_metrics


PROJECT = "Principled_BrainNCM"
TRAJECTORY_GROUP = "ncm095-unified-validation-trajectories"
SCHEMA = "validation400_simple_v1"
FIRST_ENFORCED_EXPERIMENT_NUMBER = 113

CONTROLS = (
    "matched",
    "circular",
    "shuffled",
    "absent",
    "mean_prediction",
    "frequency_prior",
)

# These names are deliberately short and stable.  Do not add synonyms to the
# source run; aliases make the W&B workspace harder to inspect and compare.
SIMPLE_PANEL_KEYS = (
    "f1_content",
    "precision_content",
    "recall_content",
    "margin_vs_strongest_control",
    "rows_hit",
    "rows_hit_fraction",
    "words_hit",
    "different_words_hit",
    "wer",
    "f1_all_words",
    "collapse_unique_outputs",
    "collapse_unique_outputs_fraction",
    "collapse_effective_modes",
    "collapse_top_output_fraction",
    "collapse_top10_outputs_fraction",
    "collapse_repetitive_rows_fraction",
    "collapse_empty_outputs_fraction",
)


def _experiment_number(experiment_id: str) -> int:
    match = re.fullmatch(r"NCM-(\d{3,})", experiment_id)
    if not match:
        raise ValueError(f"invalid experiment_id: {experiment_id!r}")
    return int(match.group(1))


def _lexical_counts(metric: Mapping[str, Any]) -> dict[str, float | int]:
    samples = metric["per_sample"]
    words_hit = sum(sum(row["overlap_counts"].values()) for row in samples)
    different_words_hit = {
        word for row in samples for word in row["overlap_counts"]
    }
    rows_hit = sum(float(row["f1"]) > 0.0 for row in samples)
    return {
        "rows_hit": rows_hit,
        "rows_hit_fraction": rows_hit / max(1, len(samples)),
        "words_hit": words_hit,
        "different_words_hit": len(different_words_hit),
    }


def panel_metrics(
    panel: Mapping[str, Any],
    prefix: str,
    *,
    expected_rows: int,
) -> dict[str, float | int]:
    """Compute the canonical scalar W&B row for one immutable panel.

    References are scorer inputs only.  This function cannot generate text and
    exposes no model interface.  It rejects missing rows or controls so a
    partial epoch can never appear as a valid trajectory point.
    """

    targets = list(panel.get("targets", []))
    outputs = panel.get("outputs", {})
    if len(targets) != expected_rows:
        raise ValueError(
            f"{prefix} requires exactly {expected_rows} targets; got {len(targets)}"
        )
    if set(outputs) != set(CONTROLS):
        raise ValueError(
            f"{prefix} controls changed: expected {CONTROLS}, got {tuple(outputs)}"
        )
    if any(len(outputs[condition]) != expected_rows for condition in CONTROLS):
        raise ValueError(f"{prefix} contains an incomplete condition")

    strict = {
        condition: strict_content_overlap_metrics(outputs[condition], targets)
        for condition in CONTROLS
    }
    scores = {condition: float(strict[condition]["f1"]) for condition in CONTROLS}
    strongest_control = max(
        (condition for condition in CONTROLS if condition != "matched"),
        key=scores.get,
    )
    counts = _lexical_counts(strict["matched"])
    collapse = collapse_diagnostics(dict(outputs))["matched"]
    secondary = secondary_metrics(dict(outputs), targets)["matched"]

    row: dict[str, float | int] = {
        f"{prefix}/f1_content": scores["matched"],
        f"{prefix}/precision_content": float(strict["matched"]["precision"]),
        f"{prefix}/recall_content": float(strict["matched"]["recall"]),
        f"{prefix}/margin_vs_strongest_control": (
            scores["matched"] - scores[strongest_control]
        ),
        f"{prefix}/rows_hit": int(counts["rows_hit"]),
        f"{prefix}/rows_hit_fraction": float(counts["rows_hit_fraction"]),
        f"{prefix}/words_hit": int(counts["words_hit"]),
        f"{prefix}/different_words_hit": int(counts["different_words_hit"]),
        f"{prefix}/wer": float(secondary["wer"]),
        f"{prefix}/f1_all_words": float(secondary["all_word_macro_f1"]),
        f"{prefix}/collapse_unique_outputs": int(collapse["unique_outputs"]),
        f"{prefix}/collapse_unique_outputs_fraction": float(
            collapse["unique_output_fraction"]
        ),
        f"{prefix}/collapse_effective_modes": float(collapse["effective_modes"]),
        f"{prefix}/collapse_top_output_fraction": float(collapse["top1_fraction"]),
        f"{prefix}/collapse_top10_outputs_fraction": float(collapse["top10_fraction"]),
        f"{prefix}/collapse_repetitive_rows_fraction": float(
            collapse["adjacent_repeat_row_fraction"]
        ),
        f"{prefix}/collapse_empty_outputs_fraction": float(collapse["empty_fraction"]),
    }
    for condition in CONTROLS:
        condition_counts = _lexical_counts(strict[condition])
        row[f"{prefix}/f1_content_{condition}"] = scores[condition]
        row[f"{prefix}/rows_hit_{condition}"] = int(condition_counts["rows_hit"])
        row[f"{prefix}/words_hit_{condition}"] = int(condition_counts["words_hit"])
    return row


def validation_epoch_row(
    *,
    epoch: int,
    optimizer_update: int,
    validation400: Mapping[str, Any],
    validation94: Mapping[str, Any] | None = None,
) -> dict[str, float | int]:
    """Build one complete epoch-indexed trajectory row.

    Callers should use ``run.log(validation_epoch_row(...))`` without W&B's
    global ``step=`` argument.  The custom ``epoch`` metric remains monotonic
    across scheduler resumes while independent gate update counters cannot
    collide with it.
    """

    if epoch <= 0 or optimizer_update <= 0:
        raise ValueError("epoch and optimizer_update must be positive")
    row: dict[str, float | int] = {
        "epoch": int(epoch),
        "optimizer_update": int(optimizer_update),
    }
    row.update(panel_metrics(validation400, "validation400", expected_rows=400))
    if validation94 is not None:
        row.update(panel_metrics(validation94, "validation94", expected_rows=94))
    return row


def define_run_metrics(run: Any) -> None:
    """Define the common epoch axis on an initialized W&B run."""

    run.define_metric("epoch")
    run.define_metric("optimizer_update", step_metric="epoch")
    run.define_metric("validation400/*", step_metric="epoch")
    run.define_metric("validation94/*", step_metric="epoch")


def gate_summary(
    *,
    phase: str,
    status: str,
    experiment_id: str,
    matched_f1: float | None = None,
    margin: float | None = None,
) -> dict[str, str | float | int]:
    """Return compact gate metadata for the shared experiment run.

    Gate trajectories are intentionally omitted; independent fitted restarts
    must not be mistaken for the full validation learning curve.
    """

    if phase not in {"audit", "smoke", "capacity4", "capacity32"}:
        raise ValueError(f"unknown gate phase: {phase}")
    row: dict[str, str | float | int] = {
        f"gate/{phase}_complete": 1,
        f"gate/{phase}_status": status,
        f"gate/{phase}_experiment_id": experiment_id,
    }
    if matched_f1 is not None:
        row[f"gate/{phase}_f1_content"] = float(matched_f1)
    if margin is not None:
        row[f"gate/{phase}_margin"] = float(margin)
    return row


def validate_manifest(manifest: Mapping[str, Any]) -> None:
    """Validate the standing W&B contract for one new manifest."""

    experiment_id = str(manifest.get("experiment_id", ""))
    number = _experiment_number(experiment_id)
    if number < FIRST_ENFORCED_EXPERIMENT_NUMBER:
        return

    wandb = manifest.get("wandb")
    if not isinstance(wandb, Mapping):
        raise ValueError(f"{experiment_id}: missing wandb contract")
    role = wandb.get("entry_role")
    if role == "disabled":
        if wandb.get("run_id") or wandb.get("experiment_key"):
            raise ValueError(f"{experiment_id}: disabled W&B entry cannot name a run")
        return
    if role != "shared_experiment_run":
        raise ValueError(f"{experiment_id}: invalid W&B entry_role")

    required = {
        "project",
        "group",
        "experiment_key",
        "run_id",
        "run_name",
        "schema",
        "phase",
        "resume",
    }
    missing = sorted(required - set(wandb))
    if missing:
        raise ValueError(f"{experiment_id}: missing W&B fields {missing}")
    if wandb["project"] != PROJECT or wandb["group"] != TRAJECTORY_GROUP:
        raise ValueError(f"{experiment_id}: wrong W&B project/group")
    if wandb["schema"] != SCHEMA:
        raise ValueError(f"{experiment_id}: wrong W&B metric schema")
    if wandb["resume"] != "allow_exact_identity_only":
        raise ValueError(f"{experiment_id}: W&B resume policy is not fail-closed")
    if wandb["phase"] not in {"audit", "smoke", "capacity4", "capacity32", "full"}:
        raise ValueError(f"{experiment_id}: invalid W&B phase")
    if wandb["phase"] == "full":
        if wandb.get("trajectory_panel") != "validation400":
            raise ValueError(f"{experiment_id}: full run must use validation400")
        if wandb.get("trajectory_frequency") != "every_complete_epoch":
            raise ValueError(f"{experiment_id}: full trajectory must log every epoch")
    elif wandb.get("publish_gate_trajectory", False):
        raise ValueError(f"{experiment_id}: gate trajectory would clutter the shared run")


def validate_manifest_set(manifests: Iterable[Mapping[str, Any]]) -> None:
    """Validate manifests and enforce one W&B identity per experiment arm."""

    identities: dict[str, tuple[str, str, str, str]] = {}
    full_phases: Counter[str] = Counter()
    for manifest in manifests:
        experiment_id = str(manifest.get("experiment_id", ""))
        if _experiment_number(experiment_id) < FIRST_ENFORCED_EXPERIMENT_NUMBER:
            continue
        validate_manifest(manifest)
        wandb = manifest["wandb"]
        if wandb["entry_role"] == "disabled":
            continue
        experiment_key = str(wandb["experiment_key"])
        identity = (
            str(wandb["project"]),
            str(wandb["group"]),
            str(wandb["run_id"]),
            str(wandb["run_name"]),
        )
        previous = identities.setdefault(experiment_key, identity)
        if previous != identity:
            raise ValueError(
                f"{experiment_key}: phases do not share one W&B run identity"
            )
        if wandb["phase"] == "full":
            full_phases[experiment_key] += 1
    duplicates = sorted(key for key, count in full_phases.items() if count > 1)
    if duplicates:
        raise ValueError(f"multiple full-trajectory entries for experiment arms: {duplicates}")


def load_manifests(paths: Iterable[Path]) -> list[dict[str, Any]]:
    return [json.loads(path.read_text()) for path in paths]

