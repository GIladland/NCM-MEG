#!/usr/bin/env python3
"""Mirror all active NCM validation trajectories under one W&B metric schema.

This is a read-only presentation layer.  It never trains, generates, selects a
checkpoint, or reads a prospective-test asset.  The historical 400-row panel is
named ``validation400`` deliberately: it is development-exposed, not a holdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainncm.collapse_diagnostics import collapse_diagnostics
from brainncm.strict_content_words import strict_content_overlap_metrics


CONTROLS = (
    "matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"
)

# Multiple immutable experiment roots can form one exact continuation series.
# Epoch ranges prevent accidental overlap or splicing.
SERIES = {
    "direct60k_corrected_eval": {
        "run_id": "ncm095-direct60k-corrected-eval",
        "run_name": "NCM-095 direct 60k corrected deterministic validation",
        "lineage": "NCM-055 -> NCM-069 (corrected deterministic epochs 43-50)",
        "deterministic_eval_valid": True,
        "segments": [
            {"experiment_id": "NCM-069", "epochs": [43, 100],
             "full_pattern": "held_full_400_epoch_*.json",
             "held_template": "held_sherlock1_sessions11_12_94_epoch_{epoch:03d}.json"},
        ],
    },
    "direct60k_archived_dropout": {
        "run_id": "ncm095-direct60k-archived-dropout",
        "run_name": "NCM-095 direct 60k archived dropout-active validation",
        "lineage": "NCM-055 archived generation diagnostics",
        "deterministic_eval_valid": False,
        "segments": [
            {"experiment_id": "NCM-055", "epochs": [1, 42],
             "full_pattern": "held_full_400_epoch_*.json",
             "held_template": "held_sherlock1_sessions11_12_94_epoch_{epoch:03d}.json"},
        ],
    },
    "temporal_cross_attention": {
        "run_id": "ncm095-temporal-cross-attention",
        "run_name": "NCM-095 temporal MEG cross-attention validation",
        "lineage": "NCM-064 -> NCM-075",
        "deterministic_eval_valid": True,
        "segments": [
            {"experiment_id": "NCM-064", "epochs": [1, 2],
             "full_pattern": "held_full400_epoch_*.json",
             "held_template": "held_sessions11_12_94_epoch_{epoch:03d}.json"},
            {"experiment_id": "NCM-075", "epochs": [3, 50],
             "full_pattern": "held_full400_epoch_*.json",
             "held_template": "held_sessions11_12_94_epoch_{epoch:03d}.json"},
        ],
    },
    "temporal_soft_prefix": {
        "run_id": "ncm095-temporal-soft-prefix",
        "run_name": "NCM-095 temporal MEG soft-prefix validation",
        "lineage": "NCM-094",
        "deterministic_eval_valid": True,
        "segments": [
            {"experiment_id": "NCM-094", "epochs": [1, 50],
             "full_pattern": "held_full400_epoch_*.json",
             "held_template": "held_sessions11_12_94_epoch_{epoch:03d}.json"},
        ],
    },
    "pooled_bilateral5s": {
        "run_id": "ncm095-pooled-bilateral5s",
        "run_name": "NCM-095 pooled MEG bilateral 5s validation",
        "lineage": "NCM-087 -> NCM-088",
        "deterministic_eval_valid": True,
        "segments": [
            {"experiment_id": "NCM-087", "epochs": [1, 2],
             "full_pattern": "held_full400_epoch_*.json",
             "held_template": "held_sessions11_12_94_epoch_{epoch:03d}.json"},
            {"experiment_id": "NCM-088", "epochs": [3, 50], "optional": True,
             "full_pattern": "held_full400_epoch_*.json",
             "held_template": "held_sessions11_12_94_epoch_{epoch:03d}.json"},
        ],
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def epoch_from_path(path: Path) -> int:
    match = re.search(r"epoch_(\d{3})\.json$", path.name)
    if not match:
        raise ValueError(path)
    return int(match.group(1))


def validate_registration(path: Path) -> dict:
    manifest = json.loads(path.read_text())
    if manifest.get("experiment_id") != "NCM-095":
        raise ValueError("wrong unified-dashboard identity")
    if manifest.get("stage") != "metric-visualization-only":
        raise ValueError("wrong unified-dashboard stage")
    if not manifest.get("no_training_or_generation"):
        raise ValueError("dashboard must not train or generate")
    if manifest.get("test_lock_state") != "LOCKED_UNAVAILABLE":
        raise ValueError("prospective test must remain unavailable")
    if manifest.get("series") != list(SERIES):
        raise ValueError("registered series changed")
    for name, record in manifest["parents"].items():
        source = Path(record["path"])
        if not source.is_file() or sha256(source) != record["sha256"]:
            raise ValueError(f"registered parent changed: {name}")
    return manifest


def source_manifest(
    experiment_id: str, registration: dict, state: dict | None = None
) -> tuple[Path, str]:
    path = ROOT / f"experiment-manifests/{experiment_id}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = sha256(path)
    parent_key = f"source_{experiment_id.lower().replace('-', '')}"
    if parent_key in registration["parents"]:
        if registration["parents"][parent_key]["sha256"] != digest:
            raise ValueError(f"source manifest changed: {experiment_id}")
    elif experiment_id == "NCM-088":
        source = json.loads(path.read_text())
        if source.get("campaign") != "pooled_bilateral5s_epoch50_recovery_v1":
            raise ValueError("unexpected optional NCM-088 campaign")
        expected_parent = registration["parents"]["source_ncm087"]["sha256"]
        if source.get("parents", {}).get("ncm087_manifest", {}).get("sha256") != expected_parent:
            raise ValueError("NCM-088 is not the registered NCM-087 continuation")
        if state is not None:
            previous = state.setdefault("dynamic_source_manifests", {}).setdefault(experiment_id, digest)
            if previous != digest:
                raise ValueError("dynamic NCM-088 manifest changed after first observation")
    else:
        raise ValueError(f"unregistered source manifest: {experiment_id}")
    return path, digest


def validate_panel(data: dict, *, rows: int, epoch: int, manifest_sha256: str) -> None:
    if data.get("epoch") != epoch or len(data.get("targets", [])) != rows:
        raise ValueError(f"panel count/epoch mismatch: epoch={epoch} rows={rows}")
    if data.get("manifest_sha256") != manifest_sha256:
        raise ValueError(f"generation lineage mismatch at epoch {epoch}")
    if set(data.get("outputs", {})) != set(CONTROLS):
        raise ValueError(f"control set changed at epoch {epoch}")
    if any(len(data["outputs"][name]) != rows for name in CONTROLS):
        raise ValueError(f"incomplete outputs at epoch {epoch}")


def validate_held_subset(held: dict, full: dict, *, epoch: int, manifest_sha256: str) -> None:
    rows = 94
    if len(held.get("targets", [])) != rows or len(held.get("groups", [])) != rows:
        raise ValueError(f"validation94 panel count mismatch at epoch {epoch}")
    if set(held.get("outputs", {})) != set(CONTROLS):
        raise ValueError(f"validation94 controls changed at epoch {epoch}")
    if any(len(held["outputs"][name]) != rows for name in CONTROLS):
        raise ValueError(f"incomplete validation94 outputs at epoch {epoch}")
    if held.get("epoch") not in (None, epoch):
        raise ValueError(f"validation94 epoch mismatch at epoch {epoch}")
    if held.get("update") not in (None, full["update"]):
        raise ValueError(f"validation94 update mismatch at epoch {epoch}")
    if held.get("manifest_sha256") not in (None, manifest_sha256):
        raise ValueError(f"validation94 lineage mismatch at epoch {epoch}")

    index = {}
    for position, key in enumerate(zip(full["groups"], full["targets"])):
        if key in index:
            raise ValueError(f"ambiguous validation400 row identity at epoch {epoch}")
        index[key] = position
    try:
        positions = [index[key] for key in zip(held["groups"], held["targets"])]
    except KeyError as error:
        raise ValueError(f"validation94 row absent from validation400: {error}") from error
    if len(set(positions)) != rows:
        raise ValueError(f"duplicate validation94 row identity at epoch {epoch}")
    for condition in CONTROLS:
        expected = [full["outputs"][condition][position] for position in positions]
        if held["outputs"][condition] != expected:
            raise ValueError(f"validation94 {condition} is not an exact projection")


def lexical_counts(metric: dict) -> dict[str, float | int]:
    samples = metric["per_sample"]
    overlap_tokens = sum(sum(row["overlap_counts"].values()) for row in samples)
    overlap_types = {word for row in samples for word in row["overlap_counts"]}
    target_tokens = sum(len(row["target_words"]) for row in samples)
    generated_tokens = sum(len(row["generated_words"]) for row in samples)
    hit_rows = sum(float(row["f1"]) > 0.0 for row in samples)
    return {
        "hit_rows": hit_rows,
        "hit_rate": hit_rows / max(1, len(samples)),
        "overlap_tokens": overlap_tokens,
        "overlap_unique_words": len(overlap_types),
        "target_content_tokens": target_tokens,
        "generated_content_tokens": generated_tokens,
        "token_precision_micro": overlap_tokens / max(1, generated_tokens),
        "token_recall_micro": overlap_tokens / max(1, target_tokens),
    }


def panel_metrics(panel: dict, prefix: str) -> dict[str, float | int]:
    strict = {
        condition: strict_content_overlap_metrics(panel["outputs"][condition], panel["targets"])
        for condition in CONTROLS
    }
    collapse = collapse_diagnostics(panel["outputs"])
    matched_counts = lexical_counts(strict["matched"])
    scores = {condition: float(strict[condition]["f1"]) for condition in CONTROLS}
    strongest = max(
        (condition for condition in CONTROLS if condition != "matched"),
        key=scores.get,
    )
    result: dict[str, float | int] = {
        f"{prefix}/content_match_f1": scores["matched"],
        f"{prefix}/content_match_precision": float(strict["matched"]["precision"]),
        f"{prefix}/content_match_recall": float(strict["matched"]["recall"]),
        f"{prefix}/content_match_margin": scores["matched"] - scores[strongest],
        f"{prefix}/content_hit_rows": int(matched_counts["hit_rows"]),
        f"{prefix}/content_hit_rate": float(matched_counts["hit_rate"]),
        f"{prefix}/content_overlap_tokens": int(matched_counts["overlap_tokens"]),
        f"{prefix}/content_overlap_unique_words": int(matched_counts["overlap_unique_words"]),
        f"{prefix}/target_content_tokens": int(matched_counts["target_content_tokens"]),
        f"{prefix}/generated_content_tokens": int(matched_counts["generated_content_tokens"]),
        f"{prefix}/content_token_precision_micro": float(matched_counts["token_precision_micro"]),
        f"{prefix}/content_token_recall_micro": float(matched_counts["token_recall_micro"]),
        f"{prefix}/unique_output_count": int(collapse["matched"]["unique_outputs"]),
        f"{prefix}/unique_output_fraction": float(collapse["matched"]["unique_output_fraction"]),
        f"{prefix}/effective_modes": float(collapse["matched"]["effective_modes"]),
        f"{prefix}/top1_output_fraction": float(collapse["matched"]["top1_fraction"]),
        f"{prefix}/top5_output_fraction": float(collapse["matched"]["top5_fraction"]),
        f"{prefix}/top10_output_fraction": float(collapse["matched"]["top10_fraction"]),
        f"{prefix}/adjacent_token_repetition_fraction": float(
            collapse["matched"]["adjacent_repeat_row_fraction"]
        ),
        f"{prefix}/empty_output_fraction": float(collapse["matched"]["empty_fraction"]),
    }
    for condition in CONTROLS:
        condition_counts = lexical_counts(strict[condition])
        result[f"{prefix}/content_match_f1_{condition}"] = scores[condition]
        result[f"{prefix}/content_hit_rows_{condition}"] = int(condition_counts["hit_rows"])
        result[f"{prefix}/content_overlap_tokens_{condition}"] = int(
            condition_counts["overlap_tokens"]
        )
    if "secondary_metrics" in panel and "matched" in panel["secondary_metrics"]:
        secondary = panel["secondary_metrics"]["matched"]
        result[f"{prefix}/all_word_f1"] = float(secondary["all_word_macro_f1"])
        result[f"{prefix}/wer"] = float(secondary["wer"])
    return result


def discover_series(series: dict, registration: dict, state: dict | None = None) -> list[dict]:
    found = []
    seen_epochs = set()
    for segment in series["segments"]:
        experiment_id = segment["experiment_id"]
        manifest_path = ROOT / f"experiment-manifests/{experiment_id}.json"
        artifact_root = ROOT / f"artifacts/{experiment_id}"
        if segment.get("optional") and (not manifest_path.is_file() or not artifact_root.is_dir()):
            continue
        _, manifest_digest = source_manifest(experiment_id, registration, state)
        for full_path in artifact_root.glob(segment["full_pattern"]):
            epoch = epoch_from_path(full_path)
            if not segment["epochs"][0] <= epoch <= segment["epochs"][1]:
                continue
            if epoch in seen_epochs:
                raise ValueError(f"overlapping source epoch {epoch}")
            held_path = artifact_root / segment["held_template"].format(epoch=epoch)
            if not held_path.is_file():
                raise FileNotFoundError(held_path)
            full = json.loads(full_path.read_text())
            held = json.loads(held_path.read_text())
            validate_panel(full, rows=400, epoch=epoch, manifest_sha256=manifest_digest)
            validate_held_subset(held, full, epoch=epoch, manifest_sha256=manifest_digest)
            found.append({
                "epoch": epoch,
                "experiment_id": experiment_id,
                "manifest_sha256": manifest_digest,
                "full_path": full_path,
                "held_path": held_path,
                "full": full,
                "held": held,
            })
            seen_epochs.add(epoch)
    return sorted(found, key=lambda row: row["epoch"])


def metric_row(record: dict, *, deterministic_eval_valid: bool) -> dict[str, float | int]:
    row: dict[str, float | int] = {
        "epoch": int(record["epoch"]),
        "optimizer_update": int(record["full"]["update"]),
        "deterministic_eval_valid": int(deterministic_eval_valid),
    }
    row.update(panel_metrics(record["full"], "validation400"))
    row.update(panel_metrics(record["held"], "validation94"))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    registration = validate_registration(args.manifest)

    artifact_root = Path(registration["artifact_root"])
    state_path = artifact_root / "sync_state.json"
    manifest_digest = sha256(args.manifest)
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "experiment_id": "NCM-095",
        "manifest_sha256": manifest_digest,
        "dynamic_source_manifests": {},
        "series": {},
    }
    if state["manifest_sha256"] != manifest_digest:
        raise ValueError("unified dashboard state lineage changed")

    discovered = {
        name: discover_series(spec, registration, state)
        for name, spec in SERIES.items()
    }
    if args.preflight_only:
        summary = {name: [row["epoch"] for row in rows] for name, rows in discovered.items()}
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        print("NCM-095 unified W&B validation preflight passed", flush=True)
        return

    # Compute every pending row before opening a network run.  A schema or
    # scorer failure therefore cannot partially append a series.
    pending_rows = {}
    for name, records in discovered.items():
        series_state = state["series"].setdefault(name, {"epochs": {}})
        for epoch_text, previous in series_state["epochs"].items():
            for key in ("full", "held"):
                source = Path(previous[key]["path"])
                if not source.is_file() or sha256(source) != previous[key]["sha256"]:
                    raise ValueError(f"previously mirrored source changed: {name} epoch {epoch_text}")
        pending = [record for record in records if str(record["epoch"]) not in series_state["epochs"]]
        pending_rows[name] = [(record, metric_row(
            record, deterministic_eval_valid=SERIES[name]["deterministic_eval_valid"]
        )) for record in pending]

    if args.dry_run:
        print(json.dumps({
            name: {
                "available_epochs": [record["epoch"] for record in discovered[name]],
                "pending_epochs": [record["epoch"] for record, _ in rows],
                "latest_metrics": rows[-1][1] if rows else None,
            }
            for name, rows in pending_rows.items()
        }, indent=2, sort_keys=True), flush=True)
        return

    import wandb

    report = {}
    for name, spec in SERIES.items():
        series_state = state["series"][name]
        pending = pending_rows[name]
        if not pending:
            report[name] = {
                "new_epochs": [],
                "latest_epoch": max(map(int, series_state["epochs"]), default=None),
                "run_url": series_state.get("run_url"),
            }
            continue
        run = wandb.init(
            project=registration["wandb"]["project"],
            entity=registration["wandb"]["entity"],
            group=registration["wandb"]["group"],
            id=spec["run_id"], name=spec["run_name"], resume="allow",
            job_type="unified-validation-mirror",
            tags=["comparison", "epoch-axis", "historical-validation", "metric-mirror"],
            config={
                "dashboard_manifest_sha256": manifest_digest,
                "series": name,
                "lineage": spec["lineage"],
                "deterministic_eval_valid": spec["deterministic_eval_valid"],
                "panel_label": "development-exposed historical validation; not final holdout",
                "no_training_or_generation": True,
            },
        )
        run.define_metric("epoch")
        run.define_metric("optimizer_update", step_metric="epoch")
        run.define_metric("deterministic_eval_valid", step_metric="epoch")
        run.define_metric("validation400/*", step_metric="epoch")
        run.define_metric("validation94/*", step_metric="epoch")
        additions = {}
        for record, row in pending:
            run.log(row)
            additions[str(record["epoch"])] = {
                "experiment_id": record["experiment_id"],
                "source_manifest_sha256": record["manifest_sha256"],
                "update": int(record["full"]["update"]),
                "full": {"path": str(record["full_path"]), "sha256": sha256(record["full_path"])},
                "held": {"path": str(record["held_path"]), "sha256": sha256(record["held_path"])},
            }
        latest = max(map(int, [*series_state["epochs"], *additions]))
        run.summary.update({
            "latest_mirrored_epoch": latest,
            "source_lineage": spec["lineage"],
            "deterministic_eval_valid": spec["deterministic_eval_valid"],
            "panel_label": "development-exposed historical validation; not final holdout",
        })
        run_url = run.url
        run.finish()
        series_state["epochs"].update(additions)
        series_state["run_url"] = run_url
        atomic_json(state_path, state)
        report[name] = {
            "new_epochs": sorted(map(int, additions)),
            "latest_epoch": latest,
            "run_url": run_url,
        }

    atomic_json(artifact_root / "latest_sync.json", report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
