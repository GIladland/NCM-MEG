#!/usr/bin/env python3
"""Evaluate fixed classifier-free guidance scales on a sealed MEG→NCM state."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor/ncm")]

from audit_legacy56_corpus import atomic_json
from brainncm.collapse_diagnostics import collapse_diagnostics
from brainncm.generation_diagnostics import secondary_metrics
from brainncm.soft_prefix_cfg import generate_with_soft_prefix_cfg
from brainncm.strict_content_words import strict_content_overlap_metrics
from brainncm.wandb_decoding_sensitivity_contract import validate_decoding_manifest
from brainncm.wandb_validation_contract import panel_metrics
from train_capacity import decode_codes, derangements, frequency_baseline, load_models, set_seed
from train_validation_pilot import generate_batched as parent_generate_batched
from train_raw_meg_ncm_saturation_evalmode import RawRows, predict_dataset


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_parent(path: Path, record: dict) -> None:
    if str(path) != record["path"]:
        raise ValueError(f"parent path changed: {path}")
    if not path.is_file() or sha256(path) != record["sha256"]:
        raise ValueError(f"parent hash changed: {path}")


@torch.no_grad()
def generate_route(net, tk, bridge, condition: torch.Tensor, *, scale: float,
                   batch_size: int, force_null: bool = False) -> list[str]:
    outputs: list[str] = []
    for start in range(0, len(condition), batch_size):
        values = condition[start:start + batch_size]
        conditional, conditional_mask = bridge(values, force_null=force_null)
        unconditional, unconditional_mask = bridge(values, force_null=True)
        codes = generate_with_soft_prefix_cfg(
            net,
            conditional,
            conditional_mask,
            unconditional,
            unconditional_mask,
            guidance_scale=scale,
        )
        outputs.extend(decode_codes(tk, codes))
    return outputs


def score_panel(outputs: dict[str, list[str]], targets: list[str]) -> dict:
    strict = {
        name: strict_content_overlap_metrics(rows, targets)
        for name, rows in outputs.items()
    }
    scores = {name: float(metric["f1"]) for name, metric in strict.items()}
    controls = ["circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
    strongest = max(controls, key=scores.get)
    return {
        "targets": targets,
        "outputs": outputs,
        "strict_f1": scores,
        "strict_precision": {
            name: float(metric["precision"]) for name, metric in strict.items()
        },
        "strict_recall": {
            name: float(metric["recall"]) for name, metric in strict.items()
        },
        "worst_control": strongest,
        "worst_control_f1": scores[strongest],
        "margin": scores["matched"] - scores[strongest],
        "secondary_metrics": secondary_metrics(outputs, targets),
        "collapse_diagnostics": collapse_diagnostics(outputs),
    }


def subset(panel: dict, positions: np.ndarray) -> dict:
    indices = [int(value) for value in positions]
    return score_panel(
        {name: [rows[index] for index in indices] for name, rows in panel["outputs"].items()},
        [panel["targets"][index] for index in indices],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--stage0-dir", type=Path, required=True)
    parser.add_argument("--xsum-dir", type=Path, required=True)
    parser.add_argument("--meg2sem-root", type=Path, required=True)
    parser.add_argument("--elf-scripts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.meg2sem_root), str(args.elf_scripts)]
    from brainmagick.brain_model import ConformerBrainModel

    manifest = json.loads(args.manifest.read_text())
    if manifest["experiment_id"] != "NCM-127" or manifest["stage"] != "decoding-only-cfg-grid":
        raise ValueError("wrong CFG manifest")
    if manifest["test_lock_state"] != "NO_PROSPECTIVE_FINAL_TEST_ASSIGNED":
        raise ValueError("test lock changed")
    validate_decoding_manifest(manifest)
    scales = [float(value) for value in manifest["decoding"]["guidance_scales"]]
    if scales != [0.0, 0.5, 1.0, 2.0] or manifest["decoding"]["primary_scale"] != 1.0:
        raise ValueError("guidance grid changed")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)

    parents = manifest["parents"]
    for record in parents.values():
        if record.get("required_now", True):
            validate_parent(Path(record["path"]), record)
    parent_resume = Path(parents["ncm069_epoch50_resume"]["path"])
    parent_outputs = Path(parents["ncm069_epoch50_outputs"]["path"])
    ncm034 = Path(parents["ncm034_epoch20"]["path"])
    set_seed(int(manifest["seeds"]["parameter_seed"]))
    torch.set_num_threads(4)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    _, tk, net, bridge = load_models(args.xsum_dir, device)
    base = torch.load(ncm034, map_location="cpu", weights_only=False)
    tk.vqvae.load_state_dict(base["models"]["vqvae"], strict=True)
    state = torch.load(parent_resume, map_location="cpu", weights_only=False)
    if int(state["epoch"]) != 50 or int(state["update"]) != 70750:
        raise ValueError("NCM-069 state is not the registered epoch-50 endpoint")
    bridge.load_state_dict(state["bridge"], strict=True)
    net.load_state_dict(state["ncm"], strict=True)
    conformer = ConformerBrainModel(
        in_channels=306, out_channels=1536, n_subjects=1, dropout=.3,
        aggregation="attention", attention_heads=4, use_project_head=True,
        norm_type="batch", conformer_dim=192, conformer_layers=3,
        conformer_downsample=8, conformer_ff_mult=4, conformer_conv_kernel=31,
    ).to(device)
    conformer.load_state_dict(state["conformer"], strict=True)
    conformer.eval(); bridge.eval(); net.eval(); tk.vqvae.eval()

    train_indices = np.asarray(np.load(args.stage0_dir / "train_indices.npy"), dtype=np.int64)
    held_indices = np.asarray(np.load(args.assets_dir / "validation_indices.npy"), dtype=np.int64)
    train = RawRows(args.assets_dir, train_indices)
    held = RawRows(args.assets_dir, held_indices)
    if len(train) != 11315 or len(held) != 400:
        raise ValueError("registered row counts changed")
    parent = json.loads(parent_outputs.read_text())
    if list(held.sentences) != parent["targets"] or list(held.groups) != parent["groups"]:
        raise ValueError("validation panel changed")
    held_groups = np.asarray(held.groups, dtype=str)
    positions94 = np.asarray([
        index for index, group in enumerate(held_groups)
        if group.split(":")[2] == "Sherlock1" and group.split(":")[1] in {"11", "12"}
    ], dtype=np.int64)
    if len(positions94) != 94:
        raise ValueError("94-row subset changed")

    batch_size = int(manifest["resources"]["evaluation_batch_size"])
    prediction_batch_size = int(manifest["resources"]["prediction_batch_size"])
    scale0_batch_size = int(manifest["resources"]["scale0_replay_batch_size"])
    if (prediction_batch_size, scale0_batch_size) != (16, 16):
        raise ValueError("scale-0 replay must preserve the NCM-069 batch size")
    workers = int(manifest["resources"]["num_workers"])
    train_prediction = predict_dataset(
        conformer, train, device, prediction_batch_size, workers
    )
    held_prediction = predict_dataset(
        conformer, held, device, prediction_batch_size, workers
    )
    mean_prediction = train_prediction.mean(0, keepdim=True).expand_as(held_prediction)
    circular, shuffled, permutation_mode = derangements(
        held_groups, int(manifest["seeds"]["permutation_seed"])
    )
    routes = {
        "matched": (held_prediction, False),
        "circular": (held_prediction[circular], False),
        "shuffled": (held_prediction[shuffled], False),
        "absent": (held_prediction, True),
        "mean_prediction": (mean_prediction, False),
    }
    frequency = frequency_baseline(train.sentences)

    import wandb
    run = wandb.init(
        project=manifest["wandb"]["project"], entity=manifest["wandb"]["entity"],
        group=manifest["wandb"]["group"], name=manifest["wandb"]["run_name"],
        id=manifest["wandb"]["run_id"], resume="allow", config=manifest,
    )
    run.define_metric("cfg_scale")
    run.define_metric("cfg400/*", step_metric="cfg_scale")
    run.define_metric("cfg94/*", step_metric="cfg_scale")
    atomic_json(args.output_dir / "runtime.json", {
        "manifest_sha256": sha256(args.manifest), "wandb_url": run.url,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(device), "trainable_parameter_groups": [],
    })

    results: dict[str, dict] = {}
    for scale in scales:
        route_batch_size = scale0_batch_size if scale == 0.0 else batch_size
        outputs = {
            name: generate_route(
                net, tk, bridge, condition.to(device), scale=scale,
                batch_size=route_batch_size, force_null=force_null,
            )
            for name, (condition, force_null) in routes.items()
        }
        outputs["frequency_prior"] = [frequency] * len(held)
        full = score_panel(outputs, held.sentences)
        full.update({
            "experiment_id": "NCM-127", "cfg_scale": scale,
            "parent_experiment_id": "NCM-069", "parent_epoch": 50,
            "parent_update": 70750, "panel": "development_exposed_validation400",
            "groups": held.groups.tolist(), "circular_index": circular.tolist(),
            "shuffled_index": shuffled.tolist(), "permutation_mode": permutation_mode,
        })
        panel94 = subset(full, positions94)
        panel94.update({"cfg_scale": scale, "panel": "development_exposed_validation94"})
        if scale == 0.0:
            mismatches = {
                name: sum(a != b for a, b in zip(outputs[name], parent["outputs"][name]))
                for name in outputs
            }
            full["scale0_parent_output_mismatches"] = mismatches
            if any(mismatches.values()):
                # Retain implementation evidence before refusing the scientific
                # grid. Both routes receive the identical MEG predictions.
                replay = {
                    name: parent_generate_batched(
                        net, tk, bridge, condition.to(device), scale0_batch_size,
                        force_null=force_null,
                    )
                    for name, (condition, force_null) in routes.items()
                }
                replay["frequency_prior"] = [frequency] * len(held)
                audit = {
                    "classification": "SCALE_ZERO_REPLAY_IMPLEMENTATION_AUDIT",
                    "scientific_grid_started": False,
                    "model_parameters_trained": False,
                    "parent_replay_mismatches": {
                        name: sum(a != b for a,b in zip(rows,parent["outputs"][name]))
                        for name,rows in replay.items()
                    },
                    "cfg_helper_vs_parent_helper_mismatches": {
                        name: sum(a != b for a,b in zip(rows,outputs[name]))
                        for name,rows in replay.items()
                    },
                    "mismatch_rows": {
                        name: [{"row":i,"saved":old,"cfg_helper":new,
                                "parent_helper":replay[name][i]}
                               for i,(old,new) in enumerate(zip(parent["outputs"][name],rows))
                               if old != new]
                        for name,rows in outputs.items()
                    },
                    "gpu": torch.cuda.get_device_name(device),
                    "torch_version": torch.__version__,
                    "cuda_version": torch.version.cuda,
                    "float32_matmul_precision": torch.get_float32_matmul_precision(),
                    "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                    "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                    "final_test_opened": False,
                }
                atomic_json(args.output_dir / "scale0_replay_implementation_audit.json", audit)
                raise ValueError({"scale0 failed exact parent replay": mismatches})
        key = str(scale).replace(".", "p")
        atomic_json(args.output_dir / f"validation400_cfg_{key}.json", full)
        atomic_json(args.output_dir / f"validation94_cfg_{key}.json", panel94)
        row = {"cfg_scale": scale}
        row.update(panel_metrics(full, "cfg400", expected_rows=400))
        row.update(panel_metrics(panel94, "cfg94", expected_rows=94))
        run.log(row)
        results[str(scale)] = {
            "validation400": {name: value for name, value in row.items() if name.startswith("cfg400/")},
            "validation94": {name: value for name, value in row.items() if name.startswith("cfg94/")},
        }
        print(json.dumps({"cfg_scale": scale, "f1": full["strict_f1"]["matched"],
                          "margin": full["margin"]}), flush=True)

    primary = results["1.0"]["validation400"]
    baseline = results["0.0"]["validation400"]
    result = {
        "status": "COMPLETED",
        "experiment_id": "NCM-127",
        "manifest_sha256": sha256(args.manifest),
        "parent_experiment_id": "NCM-069",
        "parent_epoch": 50,
        "guidance_scales": scales,
        "primary_scale": 1.0,
        "scale0_exact_parent_replay": True,
        "results": results,
        "primary_delta_vs_same_checkpoint_cfg0": {
            key.removeprefix("cfg400/"): float(value) - float(baseline[key])
            for key, value in primary.items()
            if isinstance(value, (int, float)) and key in baseline
        },
        "selection_role": "fixed decoding sensitivity; no final-test promotion",
        "test_opened": False,
        "wandb_url": run.url,
    }
    atomic_json(args.output_dir / "result.json", result)
    atomic_json(args.output_dir / "COMPLETED.json", result)
    run.summary.update(result)
    run.finish()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
