#!/usr/bin/env python3
"""Mirror immutable NCM validation JSONs into comparable epoch-indexed W&B runs."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainncm.strict_content_words import strict_content_overlap_metrics


CONTROLS = ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
SERIES = {
    "temporal_memory": {
        "root": ROOT / "artifacts/NCM-075",
        "full_pattern": "held_full400_epoch_*.json",
        "held_template": "held_sessions11_12_94_epoch_{epoch:03d}.json",
        "generation_manifest_sha256": "fb183fc0d098ce818287004295c1b7d2cc46c849f656f0c3e59c56633a5ae65a",
        "run_id": "ncm076-temporal-memory-trajectory",
        "run_name": "NCM-076 temporal memory trajectory",
        "lineage": "NCM-064 -> NCM-075",
        "deterministic_eval_valid": True,
        "caveat": "Historically exposed temporal-memory diagnostic; not formal held-MEG or final-test evidence.",
    },
    "direct60k_archived_dropout": {
        "root": ROOT / "artifacts/NCM-055",
        "full_pattern": "held_full_400_epoch_*.json",
        "held_template": "held_sherlock1_sessions11_12_94_epoch_{epoch:03d}.json",
        "generation_manifest_sha256": "f95208ba1f6991f5b8d85adb18881308ea36b65205bdd3cce0433bd0f2fbc06d",
        "run_id": "ncm076-direct60k-archived-dropout",
        "run_name": "NCM-076 direct 60k archived trajectory (dropout-active)",
        "lineage": "NCM-055",
        "deterministic_eval_valid": False,
        "caveat": "Archived NCM-055 strings used active NCM dropout during generation; descriptive only and invalid as deterministic-greedy evidence.",
    },
    "direct60k_corrected_eval": {
        "root": ROOT / "artifacts/NCM-069",
        "full_pattern": "held_full_400_epoch_*.json",
        "held_template": "held_sherlock1_sessions11_12_94_epoch_{epoch:03d}.json",
        "generation_manifest_sha256": "9314708827660e3e9329e179c46498c84516913bc66de06a0f77a89b4a56d40b",
        "run_id": "ncm076-direct60k-corrected-eval",
        "run_name": "NCM-076 direct 60k corrected eval trajectory",
        "lineage": "NCM-055 -> NCM-069",
        "deterministic_eval_valid": True,
        "caveat": "Corrected eval-mode continuation; historically exposed diagnostic, not prospective final-test evidence.",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def validate(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    if manifest["experiment_id"] != "NCM-076" or manifest["stage"] != "metric-visualization-only":
        raise ValueError("wrong dashboard registration")
    if manifest["test_lock_state"] != "LOCKED_UNAVAILABLE" or not manifest["no_training_or_generation"]:
        raise ValueError("dashboard may not train, generate, or open test data")
    if manifest["series"] != list(SERIES):
        raise ValueError("series registration changed")
    for name, record in manifest["parents"].items():
        path = Path(record["path"])
        if not path.is_file() or sha256(path) != record["sha256"]:
            raise ValueError(f"registered source changed: {name}")
    return manifest


def epoch_from_path(path: Path) -> int:
    match = re.search(r"epoch_(\d{3})\.json$", path.name)
    if not match:
        raise ValueError(path)
    return int(match.group(1))


def validate_panel(data: dict, *, rows: int, epoch: int, manifest_sha256: str) -> None:
    if data.get("epoch") != epoch or len(data.get("targets", [])) != rows:
        raise ValueError(f"panel count/epoch mismatch: epoch={epoch} rows={rows}")
    if data.get("manifest_sha256") != manifest_sha256:
        raise ValueError(f"generation lineage mismatch at epoch {epoch}")
    if set(data.get("outputs", {})) != set(CONTROLS):
        raise ValueError(f"controls changed at epoch {epoch}")
    if any(len(data["outputs"][name]) != rows for name in CONTROLS):
        raise ValueError(f"incomplete outputs at epoch {epoch}")


def validate_held_subset(
    held: dict, full: dict, *, epoch: int, manifest_sha256: str
) -> None:
    """Bind a derived held94 slice to its registered full400 parent.

    The temporal slice writer intentionally omits redundant top-level epoch,
    update, and manifest fields.  The exact (group, target, output) projection
    is therefore the authoritative lineage check; present metadata must still
    agree with the full panel.
    """
    rows = 94
    if len(held.get("targets", [])) != rows or len(held.get("groups", [])) != rows:
        raise ValueError(f"held94 panel count mismatch at epoch {epoch}")
    if set(held.get("outputs", {})) != set(CONTROLS):
        raise ValueError(f"held94 controls changed at epoch {epoch}")
    if any(len(held["outputs"][name]) != rows for name in CONTROLS):
        raise ValueError(f"incomplete held94 outputs at epoch {epoch}")
    if held.get("epoch") not in (None, epoch):
        raise ValueError(f"held94 epoch mismatch at epoch {epoch}")
    if held.get("update") not in (None, full["update"]):
        raise ValueError(f"held94 update mismatch at epoch {epoch}")
    if held.get("manifest_sha256") not in (None, manifest_sha256):
        raise ValueError(f"held94 generation lineage mismatch at epoch {epoch}")

    full_index = {}
    for index, key in enumerate(zip(full["groups"], full["targets"])):
        if key in full_index:
            raise ValueError(f"ambiguous full400 row identity at epoch {epoch}")
        full_index[key] = index
    try:
        positions = [full_index[key] for key in zip(held["groups"], held["targets"])]
    except KeyError as error:
        raise ValueError(f"held94 row absent from full400 at epoch {epoch}: {error}") from error
    if len(set(positions)) != rows:
        raise ValueError(f"duplicate held94 row identity at epoch {epoch}")
    for condition in CONTROLS:
        expected = [full["outputs"][condition][index] for index in positions]
        if held["outputs"][condition] != expected:
            raise ValueError(f"held94 {condition} is not an exact full400 projection at epoch {epoch}")


def metrics(full: dict, held: dict, *, deterministic_eval_valid: bool) -> dict:
    strict_rows = strict_content_overlap_metrics(full["outputs"]["matched"], full["targets"])["per_sample"]
    held_rows = strict_content_overlap_metrics(held["outputs"]["matched"], held["targets"])["per_sample"]
    collapse = full["collapse_diagnostics"]["matched"]
    held_collapse = held["collapse_diagnostics"]["matched"]
    secondary = full["secondary_metrics"]["matched"]
    held_secondary = held["secondary_metrics"]["matched"]
    row = {
        "epoch": int(full["epoch"]),
        "optimizer_update": int(full["update"]),
        "deterministic_eval_valid": int(deterministic_eval_valid),
        "full400/matched_strict_f1": float(full["strict_f1"]["matched"]),
        "full400/circular_strict_f1": float(full["strict_f1"]["circular"]),
        "full400/shuffled_strict_f1": float(full["strict_f1"]["shuffled"]),
        "full400/absent_strict_f1": float(full["strict_f1"]["absent"]),
        "full400/mean_strict_f1": float(full["strict_f1"]["mean_prediction"]),
        "full400/frequency_strict_f1": float(full["strict_f1"]["frequency_prior"]),
        "full400/primary_margin": float(full["margin"]),
        "full400/nonzero_hit_count": int(sum(value["f1"] > 0 for value in strict_rows)),
        "full400/nonzero_hit_rate": float(sum(value["f1"] > 0 for value in strict_rows) / 400),
        "full400/all_word_f1": float(secondary["all_word_macro_f1"]),
        "full400/wer": float(secondary["wer"]),
        "full400/unique_output_fraction": float(collapse["unique_output_fraction"]),
        "full400/effective_modes": float(collapse["effective_modes"]),
        "full400/top1_fraction": float(collapse["top1_fraction"]),
        "full400/repetition_fraction": float(collapse["adjacent_repeat_row_fraction"]),
        "held94/matched_strict_f1": float(held["strict_f1"]["matched"]),
        "held94/primary_margin": float(held["margin"]),
        "held94/nonzero_hit_count": int(sum(value["f1"] > 0 for value in held_rows)),
        "held94/nonzero_hit_rate": float(sum(value["f1"] > 0 for value in held_rows) / 94),
        "held94/all_word_f1": float(held_secondary["all_word_macro_f1"]),
        "held94/wer": float(held_secondary["wer"]),
        "held94/unique_output_fraction": float(held_collapse["unique_output_fraction"]),
        "held94/effective_modes": float(held_collapse["effective_modes"]),
        "held94/repetition_fraction": float(held_collapse["adjacent_repeat_row_fraction"]),
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    manifest = validate(args.manifest)
    if args.preflight_only:
        print("NCM-076 W&B comparison preflight passed", flush=True)
        return

    import wandb

    artifact_root = Path(manifest["artifact_root"])
    state_path = artifact_root / "sync_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "experiment_id": "NCM-076", "manifest_sha256": sha256(args.manifest), "series": {}
    }
    if state["manifest_sha256"] != sha256(args.manifest):
        raise ValueError("dashboard state lineage changed")

    report = {}
    for series_name, spec in SERIES.items():
        series_state = state["series"].setdefault(series_name, {"epochs": {}})
        for epoch_text, record in series_state["epochs"].items():
            for key in ("full", "held"):
                path = Path(record[key]["path"])
                if not path.is_file() or sha256(path) != record[key]["sha256"]:
                    raise ValueError(f"previously mirrored artifact changed: {series_name} epoch {epoch_text} {key}")

        available = sorted(spec["root"].glob(spec["full_pattern"]), key=epoch_from_path)
        pending = [path for path in available if str(epoch_from_path(path)) not in series_state["epochs"]]
        if not pending:
            report[series_name] = {"new_epochs": [], "latest_epoch": max(map(int, series_state["epochs"]), default=None)}
            continue

        run = wandb.init(
            project=manifest["wandb"]["project"], group=manifest["wandb"]["group"],
            entity=manifest["wandb"]["entity"], id=spec["run_id"], name=spec["run_name"],
            resume="allow", job_type="metric-mirror",
            tags=["comparison", "epoch-axis", "metric-mirror"],
            config={
                "dashboard_manifest_sha256": sha256(args.manifest), "series": series_name,
                "lineage": spec["lineage"], "deterministic_eval_valid": spec["deterministic_eval_valid"],
                "caveat": spec["caveat"], "no_training_or_generation": True,
            },
        )
        run.define_metric("epoch")
        run.define_metric("optimizer_update", step_metric="epoch")
        run.define_metric("deterministic_eval_valid", step_metric="epoch")
        run.define_metric("full400/*", step_metric="epoch")
        run.define_metric("held94/*", step_metric="epoch")
        additions = {}
        for full_path in pending:
            epoch = epoch_from_path(full_path)
            held_path = spec["root"] / spec["held_template"].format(epoch=epoch)
            if not held_path.is_file():
                raise FileNotFoundError(f"missing paired held94 artifact: {held_path}")
            full = json.loads(full_path.read_text())
            held = json.loads(held_path.read_text())
            validate_panel(full, rows=400, epoch=epoch, manifest_sha256=spec["generation_manifest_sha256"])
            validate_held_subset(
                held, full, epoch=epoch, manifest_sha256=spec["generation_manifest_sha256"]
            )
            run.log(metrics(full, held, deterministic_eval_valid=spec["deterministic_eval_valid"]))
            additions[str(epoch)] = {
                "update": int(full["update"]),
                "full": {"path": str(full_path), "sha256": sha256(full_path)},
                "held": {"path": str(held_path), "sha256": sha256(held_path)},
            }
        latest = max(map(int, [*series_state["epochs"], *additions]))
        run.summary.update({
            "latest_mirrored_epoch": latest, "source_lineage": spec["lineage"],
            "deterministic_eval_valid": spec["deterministic_eval_valid"], "caveat": spec["caveat"],
        })
        run_url = run.url
        run.finish()
        series_state["epochs"].update(additions)
        series_state["run_url"] = run_url
        atomic_json(state_path, state)
        report[series_name] = {"new_epochs": sorted(map(int, additions)), "latest_epoch": latest, "run_url": run_url}

    atomic_json(artifact_root / "latest_sync.json", report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
