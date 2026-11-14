"""Forward-only loss telemetry contract for newly registered NCM runs.

The current PrincipledNCM trainers are hash-bound scientific sources.  This
module therefore does not modify or backfill them.  New training manifests use
this contract to put complete-epoch objective decomposition and development CE
on one epoch axis, while keeping sampled minibatches on an update axis.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any


SCHEMA = "loss_dynamics_v2"
FIRST_ENFORCED_EXPERIMENT_NUMBER = 335
CORE_COMPONENTS = ("prediction_CE", "cosine", "contrastive", "strict_presence")
# Backward-friendly public name for callers constructing the standard objective.
COMPONENTS = CORE_COMPONENTS
CONTROLS = (
    "matched",
    "circular",
    "shuffled",
    "duration_matched",
    "absent",
    "mean_prediction",
)
NCM_LEVEL_COUNT = 9
CONTRACT_SOURCE = "brainncm/loss_dynamics_v2.py"


def _finite(name: str, value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _experiment_number(experiment_id: str) -> int:
    match = re.fullmatch(r"NCM-(\d{3,})", experiment_id)
    if match is None:
        raise ValueError(f"invalid experiment id: {experiment_id}")
    return int(match.group(1))


def _raw_component_key(component: str, epoch_means: Mapping[str, Any]) -> str:
    if component != "prediction_CE":
        return component
    if "token_CE" in epoch_means:
        return "token_CE"
    if "code_CE" in epoch_means:
        return "code_CE"
    raise ValueError("missing raw code/token CE")


def _weighted_component_key(component: str) -> str:
    return "weighted_code_CE" if component == "prediction_CE" else f"weighted_{component}"


def _objective_values(
    values: Mapping[str, Any], component_weights: Mapping[str, Any]
) -> tuple[dict[str, float], dict[str, float], float]:
    if set(CORE_COMPONENTS) - set(component_weights):
        raise ValueError(f"component weights must include {CORE_COMPONENTS}")
    raw: dict[str, float] = {}
    weighted: dict[str, float] = {}
    for component in component_weights:
        raw_key = _raw_component_key(component, values)
        weighted_key = _weighted_component_key(component)
        raw[component] = _finite(raw_key, values[raw_key])
        weighted[component] = _finite(weighted_key, values[weighted_key])
        weight = _finite(f"weight_{component}", component_weights[component])
        if not math.isclose(weighted[component], raw[component] * weight, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f"{weighted_key} does not equal raw value times registered weight")
    total = _finite("total", values["total"])
    if not math.isclose(total, sum(weighted.values()), rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError("total objective does not reconstruct from weighted components")
    return raw, weighted, total


def sampled_loss_dynamics_row(
    *,
    epoch: int,
    optimizer_update: int,
    sample_rows: int,
    sample_tokens_or_positions: int,
    components: Mapping[str, Any],
    component_weights: Mapping[str, Any],
) -> dict[str, float | int]:
    """Return one explicitly sampled-minibatch row on the update axis."""

    if epoch <= 0 or optimizer_update <= 0 or sample_rows <= 0 or sample_tokens_or_positions <= 0:
        raise ValueError("sample coordinates and denominators must be positive")
    raw, weighted, total = _objective_values(components, component_weights)
    row: dict[str, float | int] = {
        "optimizer_update": int(optimizer_update),
        "loss_sampled/epoch": int(epoch),
        "loss_sampled/sample_rows": int(sample_rows),
        "loss_sampled/sample_tokens_or_positions": int(sample_tokens_or_positions),
        "loss_sampled/train_total": total,
    }
    for component in raw:
        row[f"loss_sampled/train_{component}_raw"] = raw[component]
        row[f"loss_sampled/train_{component}_weighted"] = weighted[component]
    return row


def _pooled_loss(loss: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    try:
        return loss["pooled"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"{name} is missing pooled losses") from error


def epoch_loss_dynamics_row(
    *,
    epoch: int,
    optimizer_update: int,
    epoch_means: Mapping[str, Any],
    validation_loss: Mapping[str, Any],
    training_probe_loss: Mapping[str, Any],
    component_weights: Mapping[str, Any],
    model_kind: str,
    registered_model_kind: str,
) -> dict[str, float | int]:
    """Return complete-epoch objective and eval-loss dynamics on one axis."""

    if epoch <= 0 or optimizer_update <= 0:
        raise ValueError("epoch and optimizer update must be positive")
    if model_kind not in {"ncm", "t5"}:
        raise ValueError("model_kind must be ncm or t5")
    if registered_model_kind != model_kind:
        raise ValueError("runtime model kind differs from the registered telemetry kind")
    raw, weighted, total = _objective_values(epoch_means, component_weights)
    held = _pooled_loss(validation_loss, "validation loss")
    probe = _pooled_loss(training_probe_loss, "training probe loss")
    absolute = held.get("absolute_NLL")
    gaps = held.get("control_minus_matched")
    if not isinstance(absolute, Mapping) or set(CONTROLS) - set(absolute):
        raise ValueError("validation loss is missing registered controls")
    if not isinstance(gaps, Mapping) or set(CONTROLS[1:]) - set(gaps):
        raise ValueError("validation loss is missing control-minus-matched gaps")
    probe_absolute = probe.get("absolute_NLL")
    if not isinstance(probe_absolute, Mapping) or "matched" not in probe_absolute:
        raise ValueError("training probe is missing matched loss")

    matched = _finite("validation matched CE", absolute["matched"]["aggregate"])
    training_matched = _finite("training-probe matched CE", probe_absolute["matched"]["aggregate"])
    row: dict[str, float | int] = {
        "epoch": int(epoch),
        "optimizer_update": int(optimizer_update),
        "loss_dynamics/train_total": total,
        "loss_dynamics/validation_CE_matched": matched,
        "loss_dynamics/training32_eval_CE_matched": training_matched,
        "loss_dynamics/eval_generalization_gap": matched - training_matched,
    }
    for component in raw:
        weight = _finite(f"weight_{component}", component_weights[component])
        row[f"loss_dynamics/train_{component}_raw"] = raw[component]
        row[f"loss_dynamics/train_{component}_weighted"] = weighted[component]
        row[f"loss_dynamics/objective_weight_{component}"] = weight
        row[f"loss_dynamics/objective_share_{component}"] = weighted[component] / total if total else 0.0

    for condition in CONTROLS:
        record = absolute[condition]
        row[f"loss_dynamics/validation_CE_{condition}"] = _finite(
            f"validation CE {condition}", record["aggregate"]
        )
        levels = record.get("levels_or_token_row_mean")
        if model_kind == "ncm":
            if not isinstance(levels, list) or len(levels) != NCM_LEVEL_COUNT:
                raise ValueError(f"{condition} must retain all nine NCM levels")
            for level, value in enumerate(levels):
                row[f"loss_dynamics/validation_level{level}_CE_{condition}"] = _finite(
                    f"level{level} CE {condition}", value
                )
    for condition in CONTROLS[1:]:
        record = gaps[condition]
        row[f"loss_dynamics/validation_gap_{condition}"] = _finite(
            f"validation gap {condition}", record["aggregate"]
        )
        levels = record.get("levels_or_token_row_mean")
        if model_kind == "ncm":
            if not isinstance(levels, list) or len(levels) != NCM_LEVEL_COUNT:
                raise ValueError(f"{condition} gap must retain all nine NCM levels")
            for level, value in enumerate(levels):
                row[f"loss_dynamics/validation_level{level}_gap_{condition}"] = _finite(
                    f"level{level} gap {condition}", value
                )
    return row


def define_run_metrics(run: Any) -> None:
    """Define separate axes for complete epochs and sampled minibatches."""

    run.define_metric("epoch")
    run.define_metric("loss_dynamics/*", step_metric="epoch")
    run.define_metric("optimizer_update")
    run.define_metric("loss_sampled/*", step_metric="optimizer_update")


def validate_future_manifest(manifest: Mapping[str, Any], root: Path | None = None) -> None:
    """Fail closed when a future training manifest omits loss dynamics v2."""

    experiment_id = str(manifest.get("experiment_id", ""))
    if _experiment_number(experiment_id) < FIRST_ENFORCED_EXPERIMENT_NUMBER:
        return
    phase = manifest.get("phase")
    if phase not in {"smoke", "capacity4", "capacity32", "full"} or "updates" not in manifest:
        return
    telemetry = manifest.get("loss_telemetry")
    if not isinstance(telemetry, Mapping):
        raise ValueError(f"{experiment_id}: missing forward loss telemetry contract")
    required = {
        "schema": SCHEMA,
        "sample_every_updates": 50,
        "sample_namespace": "loss_sampled",
        "epoch_namespace": "loss_dynamics",
        "epoch_scope": "complete_training_epoch",
        "validation_scope": "complete_registered_development_population",
        "source": CONTRACT_SOURCE,
    }
    for key, value in required.items():
        if telemetry.get(key) != value:
            raise ValueError(f"{experiment_id}: invalid loss telemetry {key}")
    weights = telemetry.get("component_weights")
    if not isinstance(weights, Mapping) or set(CORE_COMPONENTS) - set(weights):
        raise ValueError(f"{experiment_id}: incomplete objective component weights")
    for key, value in weights.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{experiment_id}: nonfinite component weight {key}")
    if telemetry.get("raw_and_weighted_components") != list(weights):
        raise ValueError(f"{experiment_id}: incomplete raw/weighted components")
    model_kind = telemetry.get("model_kind")
    if model_kind not in {"ncm", "t5"}:
        raise ValueError(f"{experiment_id}: invalid telemetry model kind")
    expected_levels = NCM_LEVEL_COUNT if model_kind == "ncm" else 0
    if telemetry.get("ncm_level_count") != expected_levels:
        raise ValueError(f"{experiment_id}: invalid NCM-level telemetry count")
    if phase == "full" and telemetry.get("wandb_epoch_aliases") is not True:
        raise ValueError(f"{experiment_id}: full run must publish epoch-aligned aliases")
    sources = manifest.get("sources")
    trainer = telemetry.get("trainer_source")
    if not isinstance(sources, Mapping) or CONTRACT_SOURCE not in sources or trainer not in sources:
        raise ValueError(f"{experiment_id}: telemetry sources are not hash-bound")
    if root is not None:
        trainer_path = root / str(trainer)
        text = trainer_path.read_text()
        if "loss_dynamics_v2" not in text or "instrument_main" not in text:
            raise ValueError(f"{experiment_id}: trainer does not install loss dynamics v2")

