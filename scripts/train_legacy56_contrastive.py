#!/usr/bin/env python3
"""Staged NCM training with a fixed matched-versus-shuffled ranking loss."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor" / "ncm")]

from audit_legacy56_corpus import atomic_json, sha256
from validate_legacy56_contrastive import validate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--xsum-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    validate(args.manifest)
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("campaign") != "legacy56_contrastive_v1":
        raise ValueError("wrong contrastive campaign")

    import numpy as np
    import torch
    import torch.nn.functional as F
    import wandb
    from brainncm.collapse_diagnostics import collapse_diagnostics
    from brainncm.generation_diagnostics import secondary_metrics
    from brainncm.soft_prefix import forward_with_soft_prefix
    from train_capacity import (derangements, evaluate as capacity_evaluate,
                                frequency_baseline, load_models, make_token_ids, set_seed)
    from train_validation_pilot import encode_codes, evaluate, inputs_from_codes

    out = Path(manifest["artifact_root"])
    if out.exists() and not args.resume:
        raise FileExistsError(f"use exact --resume for an interrupted run: {out}")
    out.mkdir(parents=True, exist_ok=args.resume)
    if (out / "result.json").exists():
        raise FileExistsError("run already has a scientific endpoint")
    set_seed(manifest["seeds"]["parameter_seed"])
    torch.set_num_threads(4)
    device = torch.device("cuda")
    _, tokenizer, net, bridge = load_models(args.xsum_dir, device)
    for parameter in net.parameters():
        parameter.requires_grad_(True)
    components = {"bridge": bridge, "ncm": net, "vqvae": tokenizer.vqvae}
    parameters = {name: [p for p in module.parameters() if p.requires_grad]
                  for name, module in components.items()}
    counts = {name: sum(p.numel() for p in values) for name, values in parameters.items()}
    if not counts["bridge"] or not counts["ncm"] or counts["vqvae"]:
        raise ValueError(f"wrong trainable groups: {counts}")
    all_parameters = parameters["bridge"] + parameters["ncm"]
    if len({id(p) for p in all_parameters}) != len(all_parameters):
        raise ValueError("overlapping parameter groups")
    optimizer = torch.optim.AdamW([
        {"params": parameters["bridge"], "lr": manifest["optimizer"]["bridge_learning_rate"]},
        {"params": parameters["ncm"], "lr": manifest["optimizer"]["ncm_learning_rate"]},
    ], weight_decay=manifest["optimizer"]["weight_decay"])
    run = wandb.init(project=manifest["wandb"]["project"], group=manifest["wandb"]["group"],
                     name=manifest["wandb"]["run_name"], id=manifest["wandb"]["run_id"],
                     resume="allow", config=manifest)
    print(f"W&B: {run.url}", flush=True)
    digest = sha256(args.manifest)
    atomic_json(out / "runtime.json", {"wandb_url": run.url, "manifest_sha256": digest,
        "trainable_parameters": counts, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu_name": torch.cuda.get_device_name(device)})

    with np.load(manifest["data"]["predicted_pack"], allow_pickle=False) as pack:
        ada = np.asarray(pack["input_embeddings"], dtype=np.float32)
        texts = np.asarray(pack["sentence"], dtype=str)
        groups = np.asarray(pack["group"], dtype=str)
        splits = np.asarray(pack["split"], dtype=str)
        source_rows = np.asarray(pack["source_row"], dtype=np.int64)
        tasks = np.asarray(pack["task"], dtype=str)
        sessions = np.asarray(pack["session"], dtype=str)
    if np.any((tasks == "Sherlock1") & np.isin(sessions, ["11", "12"])):
        raise ValueError("excluded recording reached contrastive runner")
    all_train, all_validation = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "validation")
    if (len(all_train), len(all_validation)) != (manifest["data"]["train_rows"], manifest["data"]["validation_rows"]):
        raise ValueError("split counts changed")
    if set(groups[all_train]) & set(groups[all_validation]):
        raise ValueError("recording overlap")
    stage = manifest["stage"]
    full = stage == "3-pilot-legacy56-contrastive"
    train_pos, validation_pos = all_train, all_validation
    if not full:
        selected = np.asarray(np.load(manifest["data"]["capacity_rows_path"]), dtype=np.int64)
        lookup = {int(row): index for index, row in enumerate(source_rows)}
        train_pos = np.asarray([lookup[int(row)] for row in selected], dtype=np.int64)
        if not np.all(splits[train_pos] == "train"):
            raise ValueError("capacity rows are not training-only")
        validation_pos = train_pos.copy()
    train_ada = torch.tensor(ada[train_pos])
    validation_ada = torch.tensor(ada[validation_pos])
    train_tokens = make_token_ids(tokenizer.pre_tokenizer, texts[train_pos].tolist())
    validation_tokens = train_tokens if not full else make_token_ids(tokenizer.pre_tokenizer, texts[validation_pos].tolist())
    frozen_codes = encode_codes(tokenizer.vqvae, train_tokens, device)
    mean_ada = torch.tensor(ada[all_train].mean(axis=0, keepdims=True))
    frequency_text = frequency_baseline(texts[all_train].tolist())
    _, negative_map, negative_mode = derangements(groups[train_pos], manifest["seeds"]["contrastive_permutation_seed"])
    if full and negative_mode != "within_recording":
        raise ValueError("full contrastive negatives must stay within recording")
    negative_map = torch.tensor(negative_map, dtype=torch.long)
    atomic_json(out / "input_audit.json", {"negative_mode": negative_mode,
        "negative_map": negative_map.tolist(), "exact_ada_available": False,
        "train_rows_loaded": len(train_pos), "validation_rows_loaded": len(validation_pos)})

    batch_size = manifest["optimizer"]["batch_size"]
    rank_weight = manifest["contrastive_objective"]["weight"]
    rank_margin = manifest["contrastive_objective"]["loss_margin"]

    def token_loss(logits, labels):
        values = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none")
        return values.view(labels.shape).mean(dim=1)

    def update(positions: torch.Tensor):
        bridge.train(); net.train(); tokenizer.vqvae.eval()
        optimizer.zero_grad(set_to_none=True)
        totals = {"total": 0.0, "code": 0.0, "contrastive_rank": 0.0,
                  "matched_nll": 0.0, "negative_nll": 0.0}
        for start in range(0, len(positions), batch_size):
            idx = positions[start:start + batch_size]
            values = train_ada[idx].to(device)
            codes = frozen_codes[idx].to(device)
            ncm_inputs, labels = inputs_from_codes(tokenizer.vqvae, codes, net)
            if labels.shape[1] != sum(tokenizer.vqvae.vq.levels):
                raise ValueError("missing NCM code level")
            drop = torch.rand(len(idx), device=device) < manifest["optimizer"]["condition_dropout"]
            matched_prefix, matched_mask = bridge(values, dropout_mask=drop)
            matched_logits = forward_with_soft_prefix(net, ncm_inputs, matched_prefix, matched_mask)
            matched_rows = token_loss(matched_logits, labels)
            negative_values = train_ada[negative_map[idx]].to(device)
            negative_prefix, negative_mask = bridge(negative_values)
            negative_logits = forward_with_soft_prefix(net, ncm_inputs, negative_prefix, negative_mask)
            negative_rows = token_loss(negative_logits, labels)
            active = ~drop
            rank = (F.relu(rank_margin + matched_rows[active] - negative_rows[active]).mean()
                    if bool(active.any()) else matched_rows.new_zeros(()))
            code = matched_rows.mean()
            total = code + rank_weight * rank
            if not torch.isfinite(total):
                raise FloatingPointError("nonfinite contrastive loss")
            weight = len(idx) / len(positions)
            (total * weight).backward()
            values_to_add = [total, code, rank, matched_rows.mean(), negative_rows.mean()]
            for name, value in zip(totals, values_to_add):
                totals[name] += float(value.detach()) * weight
        norms = {name: math.sqrt(sum(float(p.grad.float().square().sum()) for p in values if p.grad is not None))
                 for name, values in parameters.items() if values}
        if any(not math.isfinite(value) or value <= 0 for value in norms.values()):
            raise FloatingPointError(f"invalid gradients: {norms}")
        torch.nn.utils.clip_grad_norm_(all_parameters, manifest["optimizer"]["gradient_clip_norm"])
        optimizer.step()
        return totals, norms

    def score():
        bridge.eval(); net.eval(); tokenizer.vqvae.eval()
        if not full:
            result = capacity_evaluate(net=net, tk=tokenizer, bridge=bridge,
                ada=train_ada.to(device), targets=texts[train_pos].tolist(), groups=groups[train_pos],
                mean_ada=mean_ada.to(device), frequency_text=frequency_text,
                seed=manifest["seeds"]["permutation_seed"])
        else:
            validation_codes = encode_codes(tokenizer.vqvae, validation_tokens, device)
            result = evaluate(net=net, tk=tokenizer, bridge=bridge,
                val_ada_cpu=validation_ada, val_codes_cpu=validation_codes,
                targets=texts[validation_pos].tolist(), groups=groups[validation_pos],
                mean_ada_cpu=mean_ada, frequency_text=frequency_text,
                train_ada_np=ada[all_train], val_ada_np=ada[validation_pos],
                seed=manifest["seeds"]["permutation_seed"], device=device,
                batch_size=manifest["optimizer"]["eval_batch_size"])
            if result["permutation_mode"] != "within_recording":
                raise ValueError("development controls must stay within recording")
        result["secondary_metrics"] = secondary_metrics(result["outputs"], result["targets"])
        result["collapse_diagnostics"] = collapse_diagnostics(result["outputs"])
        return result

    completed = epoch = global_step = 0
    first_norms = best_score = best_result = None
    history = []

    def save(path: Path, payload: dict):
        temporary = path.with_suffix(".tmp.pt")
        torch.save({"models": {name: module.state_dict() for name, module in components.items()},
                    "manifest_sha256": digest, **payload}, temporary)
        temporary.replace(path)

    def load(path: Path):
        value = torch.load(path, map_location="cpu", weights_only=False)
        if value["manifest_sha256"] != digest:
            raise ValueError("checkpoint lineage mismatch")
        for name, module in components.items(): module.load_state_dict(value["models"][name], strict=True)
        return value

    saved = None
    if args.resume:
        saved = load(out / "resume.pt")
        optimizer.load_state_dict(saved["optimizer"])
        completed, epoch, global_step = saved["completed"], saved["epoch"], saved["global_step"]
        first_norms, best_score, best_result, history = saved["first_norms"], saved["best_score"], saved["best_result"], saved["history"]
        random.setstate(saved["python_rng"]); np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu()); torch.cuda.set_rng_state_all([x.cpu() for x in saved["cuda_rng"]])

    def checkpoint(order=None, next_batch=0, totals=None, seen=0):
        save(out / "resume.pt", {"optimizer": optimizer.state_dict(), "completed": completed,
            "epoch": epoch, "global_step": global_step, "order": order, "next_batch": next_batch,
            "totals": totals, "seen": seen, "first_norms": first_norms, "best_score": best_score,
            "best_result": best_result, "history": history, "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all()})

    budget = manifest["completion_gate"]
    maximum = budget["maximum_epochs"] if full else budget["optimizer_updates"]
    start_cursor = epoch if full else completed
    for cursor in range(start_cursor + 1, maximum + 1):
        if full:
            if saved is not None and saved.get("order") is not None:
                order, start, totals, seen = saved["order"], saved["next_batch"], saved["totals"], saved["seen"]
            else:
                order, start = torch.randperm(len(train_pos)), 0
                totals = {name: 0.0 for name in ("total", "code", "contrastive_rank", "matched_nll", "negative_nll")}; seen = 0
            saved = None
            for offset in range(start, len(order), batch_size):
                idx = order[offset:offset + batch_size]
                losses, norms = update(idx); first_norms = first_norms or norms
                for name in totals: totals[name] += losses[name] * len(idx)
                seen += len(idx); global_step += 1
                if global_step % manifest["checkpoint_interval_updates"] == 0:
                    run.log({f"train/{name}": value for name, value in losses.items()}, step=global_step)
                    checkpoint(order, offset + len(idx), totals, seen)
            epoch = completed = cursor
            losses = {name: value / seen for name, value in totals.items()}; do_eval = True
        else:
            losses, norms = update(torch.arange(len(train_pos))); first_norms = first_norms or norms
            global_step += 1; completed = cursor; do_eval = cursor in budget["evaluation_updates"]
        if do_eval:
            result = score(); result.update({"cursor": cursor, "epoch": epoch, "update": completed,
                                              "global_step": global_step, "train_losses": losses})
            atomic_json(out / f"eval_{cursor:06d}.json", result)
            selection = (float(result["margin"]), float(result["strict_f1"]["matched"]), -cursor)
            if best_score is None or selection > best_score:
                best_score, best_result = selection, result; save(out / "best.pt", {"cursor": cursor})
            history.append({"cursor": cursor, "margin": result["margin"],
                            "code_loss": result.get("validation_teacher_forced_loss", losses["code"])})
            run.log({"eval/matched_strict_f1": result["strict_f1"]["matched"],
                     "eval/margin": result["margin"], "train/epoch": epoch}, step=global_step)
            print(f"{manifest['experiment_id']} cursor={cursor} matched={result['strict_f1']['matched']:.6f} margin={result['margin']:.6f}", flush=True)
            checkpoint()
        elif completed % 100 == 0:
            checkpoint()
        if full and epoch >= budget["minimum_epochs"] and len(history) >= 6:
            prior, recent = history[:-5], history[-5:]
            saturated = (max(x["margin"] for x in recent) < max(x["margin"] for x in prior) + .002 and
                         min(x["code_loss"] for x in recent) > min(x["code_loss"] for x in prior) * .999)
            if saturated: break

    checkpoint(); save(out / "last.pt", {"cursor": completed})
    with torch.no_grad(): parameters["bridge"][0].add_(1.0); parameters["ncm"][0].add_(1.0)
    load(out / "best.pt")
    replay = score()
    if replay["outputs"] != best_result["outputs"]:
        raise AssertionError("contrastive NCM replay changed")
    if stage == "1-legacy56-contrastive":
        passed, status = True, "SMOKE_PASSED"
    elif not full:
        passed = (best_result["strict_f1"]["matched"] >= manifest["success_gate"]["matched_strict_f1_min"] and
                  best_result["margin"] >= manifest["success_gate"]["worst_control_margin_min"])
        status = "PASSED_FITTED" if passed else "COMPLETED_FAILED_GATE"
    else:
        passed, status = False, "INCOMPLETE"
    summary = {"experiment_id": manifest["experiment_id"], "status": status, "stage": stage,
        "adaptation_mode": "transformer_contrastive", "selected_cursor": best_result["cursor"],
        "updates_completed": global_step, "epochs_completed": epoch,
        "matched_strict_f1": best_result["strict_f1"]["matched"],
        "worst_control": best_result["worst_control"], "worst_control_f1": best_result["worst_control_f1"],
        "margin": best_result["margin"], "first_grad_norms": first_norms,
        "trainable_parameters": counts, "checkpoint_reload_identical": True,
        "no_exact_generation": True, "evidence_label": manifest["evidence_label"],
        "formal_stage3_pass": False, "manifest_sha256": digest,
        "wandb_url": run.url, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    if full:
        summary["positive_margin_groups"] = best_result["positive_margin_groups"]
        summary["pilot_outcome"] = "STAGE3_POINT_SIGNAL" if (
            summary["matched_strict_f1"] >= .05 and summary["margin"] >= .02 and
            best_result["positive_margin_groups"] > best_result["group_count"] / 2
        ) else "NO_STAGE3_POINT_SIGNAL"
    atomic_json(out / "result.json", summary)
    atomic_json(out / ("PASSED.json" if passed else "COMPLETED.json" if full else "FAILED_GATE.json"), summary)
    run.summary.update(summary); run.finish()


if __name__ == "__main__":
    main()
