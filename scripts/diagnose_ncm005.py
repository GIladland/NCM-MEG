#!/usr/bin/env python3
"""Localize the completed NCM-005 development-generalization failure."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor" / "ncm"))
sys.path.insert(0, str(ROOT / "scripts"))

from brainncm.soft_prefix import forward_with_soft_prefix  # noqa: E402
from brainncm.strict_content_words import strict_content_overlap_metrics  # noqa: E402
from train_capacity import derangements, frequency_baseline, load_models, make_token_ids, set_seed  # noqa: E402
from train_validation_pilot import (  # noqa: E402
    encode_codes,
    generate_batched,
    inputs_from_codes,
    output_diagnostics,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predicted-pack", type=Path, required=True)
    parser.add_argument("--exact-ada", type=Path, required=True)
    parser.add_argument("--xsum-dir", type=Path, required=True)
    parser.add_argument("--ncm005-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-generation-rows", type=int, default=128)
    parser.add_argument("--seed", type=int, default=82)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def sha256_bytes(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def deterministic_group_panel(groups: np.ndarray, rows: int) -> np.ndarray:
    """Round-robin over sorted recordings, preserving row order within each."""

    buckets = {group: np.flatnonzero(groups == group).tolist() for group in sorted(set(groups.tolist()))}
    selected: list[int] = []
    depth = 0
    while len(selected) < rows:
        added = False
        for group in sorted(buckets):
            if depth < len(buckets[group]):
                selected.append(int(buckets[group][depth]))
                added = True
                if len(selected) == rows:
                    break
        if not added:
            raise ValueError(f"cannot select {rows} rows")
        depth += 1
    return np.asarray(selected, dtype=np.int64)


@torch.no_grad()
def teacher_forced_losses(
    net,
    tk,
    bridge,
    conditions: dict[str, tuple[torch.Tensor, bool]],
    codes_cpu: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    results: dict[str, float] = {}
    for name, (ada_cpu, force_null) in conditions.items():
        total = 0.0
        count = 0
        for start in range(0, len(ada_cpu), batch_size):
            ada = ada_cpu[start : start + batch_size].to(device)
            codes = codes_cpu[start : start + batch_size].to(device)
            inputs, labels = inputs_from_codes(tk.vqvae, codes, net)
            prefix_z, pad_mask = bridge(ada, force_null=force_null)
            logits = forward_with_soft_prefix(net, inputs, prefix_z, pad_mask)
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="none"
            ).reshape(len(ada), -1)
            total += float(per_token.sum().item())
            count += int(per_token.numel())
        results[name] = total / count
    return results


def loss_summary(losses: dict[str, float]) -> dict[str, object]:
    controls = ["circular", "shuffled", "absent", "mean_prediction"]
    best_control = min(controls, key=lambda name: losses[name])
    return {
        "cross_entropy": losses,
        "best_control": best_control,
        "best_control_loss": losses[best_control],
        "matched_advantage": losses[best_control] - losses["matched"],
    }


def geometry(
    predicted: np.ndarray,
    exact: np.ndarray,
    train_mask: np.ndarray,
    validation_mask: np.ndarray,
    seed: int,
) -> dict[str, object]:
    """Use exact ADA only as a post-generation diagnostic reference."""

    x = predicted.astype(np.float64)
    y = exact.astype(np.float64)
    raw_x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    raw_y = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
    raw = np.sum(raw_x * raw_y, axis=1)
    x -= x[train_mask].mean(axis=0, keepdims=True)
    y -= y[train_mask].mean(axis=0, keepdims=True)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    y /= np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
    centered = np.sum(x * y, axis=1)
    rng = np.random.default_rng(seed)
    shuffled = np.empty(len(centered), dtype=np.float64)
    for mask in (train_mask, validation_mask):
        positions = np.flatnonzero(mask)
        shuffled[positions] = np.sum(x[positions] * y[rng.permutation(positions)], axis=1)

    output: dict[str, object] = {}
    for name, mask in (("train", train_mask), ("validation", validation_mask)):
        output[name] = {
            "rows": int(mask.sum()),
            "raw_matched_mean": float(raw[mask].mean()),
            "centered_matched_mean": float(centered[mask].mean()),
            "centered_matched_median": float(np.median(centered[mask])),
            "centered_matched_q10": float(np.quantile(centered[mask], 0.1)),
            "centered_matched_q90": float(np.quantile(centered[mask], 0.9)),
            "centered_shuffled_mean": float(shuffled[mask].mean()),
            "centered_positive_fraction": float((centered[mask] > 0).mean()),
        }
    return output


def main() -> None:
    args = arguments()
    manifest = json.loads(args.manifest.read_text())
    if manifest["experiment_id"] != "NCM-006" or manifest["stage"] != "3-pilot-diagnostic":
        raise ValueError("this runner requires the registered NCM-006 diagnostic")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to reuse {args.output_dir}")
    ncm005_result = json.loads((args.ncm005_dir / "result.json").read_text())
    if ncm005_result.get("pilot_outcome") != "NO_STAGE3_POINT_SIGNAL":
        raise RuntimeError("NCM-005 is not a completed negative pilot")
    if not ncm005_result.get("checkpoint_reload_identical"):
        raise RuntimeError("NCM-005 selected checkpoint was not replay-verified")
    args.output_dir.mkdir(parents=True)

    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    import wandb

    run = wandb.init(
        project=manifest["wandb"]["project"],
        group=manifest["wandb"]["group"],
        name=manifest["wandb"]["run_name"],
        id=manifest["wandb"]["run_id"],
        resume="never",
        config=manifest,
    )
    print(f"W&B: {run.url}", flush=True)

    with np.load(args.predicted_pack, allow_pickle=False) as pack:
        all_ada = np.asarray(pack["input_embeddings"], dtype=np.float32)
        sentences = np.asarray(pack["sentence"], dtype=str)
        groups = np.asarray(pack["group"], dtype=str)
        splits = np.asarray(pack["split"], dtype=str)
        source_rows = np.asarray(pack["source_row"], dtype=np.int64)
    train_positions = np.flatnonzero(splits == "train")
    val_positions = np.flatnonzero(splits == "validation")
    if len(train_positions) != 11315 or len(val_positions) != 400:
        raise ValueError("registered split counts disagree")

    _, tk, net, bridge = load_models(args.xsum_dir, device)
    saved = torch.load(args.ncm005_dir / "best.pt", map_location=device, weights_only=False)
    if int(saved["epoch"]) != int(ncm005_result["selected_epoch"]):
        raise ValueError("NCM-005 selected checkpoint/result mismatch")
    bridge.load_state_dict(saved["bridge"], strict=True)
    bridge.eval()
    token_ids = make_token_ids(tk.pre_tokenizer, sentences.tolist())
    codes = encode_codes(tk.vqvae, token_ids, device)

    train_ada = torch.as_tensor(all_ada[train_positions])
    val_ada = torch.as_tensor(all_ada[val_positions])
    train_codes = codes[train_positions]
    val_codes = codes[val_positions]
    train_groups = groups[train_positions]
    val_groups = groups[val_positions]
    train_circular, train_shuffled, train_permutation_mode = derangements(train_groups, args.seed)
    val_circular, val_shuffled, val_permutation_mode = derangements(val_groups, args.seed)
    mean_ada = train_ada.mean(dim=0, keepdim=True)

    def routes(ada: torch.Tensor, circular: np.ndarray, shuffled: np.ndarray):
        return {
            "matched": (ada, False),
            "circular": (ada[circular], False),
            "shuffled": (ada[shuffled], False),
            "absent": (ada, True),
            "mean_prediction": (mean_ada.expand_as(ada), False),
        }

    train_losses = loss_summary(
        teacher_forced_losses(
            net, tk, bridge, routes(train_ada, train_circular, train_shuffled), train_codes, device, args.batch_size
        )
    )
    validation_losses = loss_summary(
        teacher_forced_losses(
            net, tk, bridge, routes(val_ada, val_circular, val_shuffled), val_codes, device, args.batch_size
        )
    )

    panel_local = deterministic_group_panel(train_groups, args.train_generation_rows)
    panel_targets = sentences[train_positions[panel_local]].tolist()
    panel_routes = {
        "matched": (train_ada[panel_local], False),
        "circular": (train_ada[train_circular[panel_local]], False),
        "shuffled": (train_ada[train_shuffled[panel_local]], False),
        "absent": (train_ada[panel_local], True),
        "mean_prediction": (mean_ada.expand(len(panel_local), -1), False),
    }
    outputs = {
        name: generate_batched(net, tk, bridge, condition.to(device), args.batch_size, force_null=force_null)
        for name, (condition, force_null) in panel_routes.items()
    }
    outputs["frequency_prior"] = [frequency_baseline(sentences[train_positions].tolist())] * len(panel_local)
    metrics = {name: strict_content_overlap_metrics(rows, panel_targets) for name, rows in outputs.items()}
    controls = ["circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
    worst = max(controls, key=lambda name: float(metrics[name]["f1"]))

    exact_all = np.load(args.exact_ada, mmap_mode="r")
    exact_for_pack = np.asarray(exact_all[source_rows], dtype=np.float32)
    train_mask = splits == "train"
    val_mask = splits == "validation"
    ada_geometry = geometry(all_ada, exact_for_pack, train_mask, val_mask, args.seed)

    diagnostic = {
        "schema": "brainncm_ncm005_diagnostic_v1",
        "ncm005_selected_epoch": int(saved["epoch"]),
        "no_exact_generation": True,
        "exact_ada_use": "post-generation geometry diagnostic only",
        "train_teacher_forced": train_losses,
        "validation_teacher_forced": validation_losses,
        "train_generation_panel": {
            "rows": len(panel_local),
            "local_indices": panel_local.tolist(),
            "source_rows": source_rows[train_positions[panel_local]].tolist(),
            "source_rows_sha256": sha256_bytes(source_rows[train_positions[panel_local]]),
            "strict_f1": {name: float(value["f1"]) for name, value in metrics.items()},
            "worst_control": worst,
            "worst_control_f1": float(metrics[worst]["f1"]),
            "margin": float(metrics["matched"]["f1"]) - float(metrics[worst]["f1"]),
            "output_diagnostics": {name: output_diagnostics(rows, panel_targets) for name, rows in outputs.items()},
            "targets": panel_targets,
            "outputs": outputs,
        },
        "ada_geometry": ada_geometry,
        "permutation_mode": {"train": train_permutation_mode, "validation": val_permutation_mode},
    }
    (args.output_dir / "diagnostic.json").write_text(json.dumps(diagnostic, indent=2, sort_keys=True) + "\n")
    summary = {
        "status": "INCOMPLETE",
        "stage": "3-pilot-diagnostic",
        "evidence_label": "POSTHOC_LOCALIZATION_ON_DEVELOPMENT_EXPOSED_DATA",
        "ncm005_selected_epoch": int(saved["epoch"]),
        "train_generation_matched_f1": float(metrics["matched"]["f1"]),
        "train_generation_worst_control_f1": float(metrics[worst]["f1"]),
        "train_generation_margin": float(metrics["matched"]["f1"]) - float(metrics[worst]["f1"]),
        "train_teacher_forced_matched_advantage": float(train_losses["matched_advantage"]),
        "validation_teacher_forced_matched_advantage": float(validation_losses["matched_advantage"]),
        "formal_stage3_pass": False,
        "no_exact_generation": True,
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "wandb_url": run.url,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
    }
    (args.output_dir / "result.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "COMPLETED.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
    run.log(
        {
            "train/free_generation_matched_f1": summary["train_generation_matched_f1"],
            "train/free_generation_margin": summary["train_generation_margin"],
            "train/teacher_forced_matched_advantage": summary["train_teacher_forced_matched_advantage"],
            "validation/teacher_forced_matched_advantage": summary["validation_teacher_forced_matched_advantage"],
            "geometry/train_centered_cosine": ada_geometry["train"]["centered_matched_mean"],
            "geometry/validation_centered_cosine": ada_geometry["validation"]["centered_matched_mean"],
        }
    )
    run.summary.update({f"result/{key}": value for key, value in summary.items() if isinstance(value, (str, int, float, bool))})
    run.finish()
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
