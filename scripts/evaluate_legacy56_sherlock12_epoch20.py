#!/usr/bin/env python3
"""Evaluate the fixed epoch-20 NCM checkpoint on Sherlock1 sessions 11/12."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor" / "ncm")]

from audit_legacy56_corpus import atomic_json, sha256  # noqa: E402
from brainncm.collapse_diagnostics import collapse_diagnostics  # noqa: E402
from brainncm.generation_diagnostics import secondary_metrics  # noqa: E402
from brainncm.strict_content_words import strict_content_overlap_metrics  # noqa: E402
from validate_legacy56_sherlock12_epoch20 import validate  # noqa: E402


def normalized_text(value: str) -> str:
    return " ".join(re.findall(r"[a-z]+(?:'[a-z]+)?", value.casefold()))


def strict_subset(outputs: dict[str, list[str]], targets: list[str], indices) -> dict[str, object]:
    selected_targets = [targets[int(i)] for i in indices]
    scores = {
        name: float(strict_content_overlap_metrics([rows[int(i)] for i in indices], selected_targets)["f1"])
        for name, rows in outputs.items()
    }
    controls = ["circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
    worst = max(controls, key=scores.get)
    return {"rows": len(indices), "strict_f1": scores, "worst_control": worst,
            "worst_control_f1": scores[worst], "margin": scores["matched"] - scores[worst]}


def paired_bootstrap(outputs: dict[str, list[str]], targets: list[str], seed: int, draws: int = 2000) -> dict[str, object]:
    import numpy as np

    names = list(outputs)
    values = {
        name: np.asarray([row["f1"] for row in strict_content_overlap_metrics(rows, targets)["per_sample"]], dtype=np.float64)
        for name, rows in outputs.items()
    }
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(targets), size=(draws, len(targets)))
    means = {name: array[samples].mean(axis=1) for name, array in values.items()}
    controls = ["circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
    margins = means["matched"] - np.maximum.reduce([means[name] for name in controls])
    interval = lambda row: [float(np.quantile(row, .025)), float(np.quantile(row, .975))]
    return {"draws": draws, "seed": seed, "strict_f1_95ci": {name: interval(means[name]) for name in names},
            "matched_minus_bootstrap_strongest_control_95ci": interval(margins),
            "probability_margin_positive": float((margins > 0).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--xsum-dir", type=Path, required=True)
    args = parser.parse_args()
    sealed_manifest = os.environ.get("NCM_SEALED_PREFLIGHT_MANIFEST_SHA256")
    if sealed_manifest:
        actual_manifest = sha256(args.manifest)
        if actual_manifest != sealed_manifest:
            raise ValueError("sealed preflight manifest digest changed")
    else:
        validate(args.manifest)
    manifest = json.loads(args.manifest.read_text())
    if (manifest["experiment_id"], manifest["stage"]) != ("NCM-045", "historical-sherlock12-posthoc-epoch20"):
        raise ValueError("wrong post-hoc epoch-20 evaluation")

    import numpy as np
    import torch
    import wandb
    from train_capacity import frequency_baseline, load_models, make_token_ids, set_seed
    from train_validation_pilot import encode_codes, evaluate

    out = Path(manifest["artifact_root"])
    out.mkdir(parents=True, exist_ok=False)
    set_seed(manifest["seeds"]["parameter_seed"])
    torch.set_num_threads(4)
    device = torch.device("cuda")
    _, tk, net, bridge = load_models(args.xsum_dir, device)
    components = {"bridge": bridge, "ncm": net, "vqvae": tk.vqvae}
    for module in components.values():
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    panel_path = Path(manifest["data"]["panel_path"])
    train_path = Path(manifest["data"]["training_pack"])
    with np.load(panel_path, allow_pickle=False) as z:
        panel_ada = np.asarray(z["input_embeddings"], dtype=np.float32)
        targets = np.asarray(z["sentence"], dtype=str)
        sessions = np.asarray(z["session"], dtype=str)
        groups = np.asarray(z["group"], dtype=str)
        source_rows = np.asarray(z["source_row"], dtype=np.int64)
    if panel_ada.shape != (425, 1536) or dict(zip(*np.unique(sessions, return_counts=True))) != {"11": 217, "12": 208}:
        raise ValueError("panel population changed")
    with np.load(train_path, allow_pickle=False) as z:
        all_ada = np.asarray(z["input_embeddings"], dtype=np.float32)
        all_text = np.asarray(z["sentence"], dtype=str)
        splits = np.asarray(z["split"], dtype=str)
        train_sessions = np.asarray(z["session"], dtype=str)
        train_tasks = np.asarray(z["task"], dtype=str)
    train_pos = np.flatnonzero(splits == "train")
    if len(train_pos) != 32602 or np.any((train_tasks == "Sherlock1") & np.isin(train_sessions, ["11", "12"])):
        raise ValueError("training pack includes the diagnostic sessions or changed row count")
    train_ada = all_ada[train_pos]
    train_text = all_text[train_pos]
    train_normalized = {normalized_text(text) for text in train_text}
    text_disjoint = np.asarray([normalized_text(text) not in train_normalized for text in targets])
    mean_ada = torch.as_tensor(train_ada.mean(axis=0, keepdims=True))
    frequency_text = frequency_baseline(train_text.tolist())
    panel_ada_cpu = torch.as_tensor(panel_ada)

    run = wandb.init(project=manifest["wandb"]["project"], group=manifest["wandb"]["group"],
                     name=manifest["wandb"]["run_name"], id=manifest["wandb"]["run_id"],
                     resume="never", config=manifest)
    manifest_digest = sha256(args.manifest)
    atomic_json(out / "runtime.json", {"manifest_sha256": manifest_digest, "wandb_url": run.url,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "gpu_name": torch.cuda.get_device_name(device),
                "panel_rows": 425, "text_disjoint_rows": int(text_disjoint.sum())})
    summaries = []
    expected_epochs = manifest["completion_gate"]["checkpoint_epochs"]
    checkpoint_records = manifest["checkpoints"]
    for epoch in expected_epochs:
        record = checkpoint_records[str(epoch)]
        checkpoint = Path(record["path"])
        if sha256(checkpoint) != record["sha256"]:
            raise ValueError(f"epoch {epoch} checkpoint hash changed")
        value = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if int(value["cursor"]) != epoch:
            raise ValueError(f"checkpoint cursor disagrees at epoch {epoch}")
        if value["manifest_sha256"] != record["source_manifest_sha256"]:
            raise ValueError(f"checkpoint lineage disagrees at epoch {epoch}")
        for name, module in components.items():
            module.load_state_dict(value["models"][name], strict=True)
            module.eval()
        token_ids = make_token_ids(tk.pre_tokenizer, targets.tolist())
        target_codes = encode_codes(tk.vqvae, token_ids, device)
        result = evaluate(net=net, tk=tk, bridge=bridge, val_ada_cpu=panel_ada_cpu,
                          val_codes_cpu=target_codes, targets=targets.tolist(), groups=groups,
                          mean_ada_cpu=mean_ada, frequency_text=frequency_text,
                          train_ada_np=train_ada, val_ada_np=panel_ada,
                          seed=manifest["seeds"]["permutation_seed"], device=device,
                          batch_size=manifest["optimizer"]["eval_batch_size"])
        if result["permutation_mode"] != "within_recording":
            raise ValueError("controls must be permuted within session")
        result["secondary_metrics"] = secondary_metrics(result["outputs"], result["targets"])
        result["collapse_diagnostics"] = collapse_diagnostics(result["outputs"])
        result["per_session_collapse"] = {
            session: collapse_diagnostics({
                name: [rows[int(i)] for i in np.flatnonzero(sessions == session)]
                for name, rows in result["outputs"].items()
            })
            for session in ("11", "12")
        }
        result["bootstrap"] = paired_bootstrap(result["outputs"], result["targets"],
                                                manifest["seeds"]["bootstrap_seed"])
        result["exact_train_text_disjoint"] = strict_subset(
            result["outputs"], result["targets"], np.flatnonzero(text_disjoint).tolist())
        result.update({"experiment_id": "NCM-045", "epoch": epoch,
                       "checkpoint_sha256": record["sha256"], "evidence_label": manifest["evidence_label"],
                       "session": sessions.tolist(), "source_row": source_rows.tolist(),
                       "exact_train_text_overlap_rows": int((~text_disjoint).sum())})
        atomic_json(out / f"eval_epoch_{epoch:03d}.json", result)
        summary = {"epoch": epoch, "strict_f1": result["strict_f1"], "worst_control": result["worst_control"],
                   "worst_control_f1": result["worst_control_f1"], "margin": result["margin"],
                   "per_session": result["per_group"], "collapse_diagnostics": result["collapse_diagnostics"],
                   "per_session_collapse": result["per_session_collapse"],
                   "bootstrap": result["bootstrap"], "exact_train_text_disjoint": result["exact_train_text_disjoint"],
                   "exact_train_text_overlap_rows": int((~text_disjoint).sum()),
                   "validation_teacher_forced_loss": result["validation_teacher_forced_loss"]}
        summaries.append(summary)
        run.log({"epoch": epoch, "matched_strict_f1": result["strict_f1"]["matched"],
                 "worst_control_f1": result["worst_control_f1"], "margin": result["margin"],
                 "matched_unique_fraction": result["collapse_diagnostics"]["matched"]["unique_output_fraction"],
                 "matched_effective_modes": result["collapse_diagnostics"]["matched"]["effective_modes"],
                 "matched_top1_fraction": result["collapse_diagnostics"]["matched"]["top1_fraction"]}, step=epoch)
        print(f"epoch={epoch} matched={result['strict_f1']['matched']:.6f} worst={result['worst_control']} "
              f"worst_f1={result['worst_control_f1']:.6f} margin={result['margin']:.6f} "
              f"unique={result['collapse_diagnostics']['matched']['unique_output_fraction']:.4f}", flush=True)

    final = {"status": "COMPLETED", "experiment_id": "NCM-045", "stage": manifest["stage"],
             "evidence_label": manifest["evidence_label"], "manifest_sha256": manifest_digest,
             "panel_rows": 425, "session_rows": {"11": 217, "12": 208},
             "epochs": summaries, "selection": "fixed epoch 20 requested after epochs 1/5/10/15 were opened; post-hoc diagnostic only",
             "no_training_or_tuning": True, "no_exact_generation": True,
             "formal_held_meg_claim": False, "wandb_url": run.url,
             "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    atomic_json(out / "result.json", final)
    atomic_json(out / "COMPLETED.json", final)
    run.summary.update({"status": "COMPLETED", "panel_rows": 425,
                        "epoch20_matched_strict_f1": summaries[-1]["strict_f1"]["matched"],
                        "epoch20_margin": summaries[-1]["margin"],
                        "evidence_label": manifest["evidence_label"]})
    run.finish()
    print(json.dumps(final, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
