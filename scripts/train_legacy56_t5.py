#!/usr/bin/env python3
"""Staged predicted-ADA to T5 generation for the legacy56 diagnostic corpus."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from audit_legacy56_corpus import atomic_json, sha256
from validate_legacy56_t5 import validate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--t5-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    validate(args.manifest)
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("campaign") != "legacy56_t5_v1":
        raise ValueError("wrong T5 campaign")

    import numpy as np
    import torch
    import torch.nn.functional as F
    import wandb
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    from transformers.modeling_outputs import BaseModelOutput

    from brainncm.collapse_diagnostics import collapse_diagnostics
    from brainncm.generation_diagnostics import secondary_metrics
    from brainncm.strict_content_words import strict_content_overlap_metrics, strict_content_tokens
    from brainncm.t5_prefix import ADAT5Prefix
    from train_capacity import derangements, frequency_baseline, set_seed
    from train_validation_pilot import output_diagnostics, subset_metrics

    out = Path(manifest["artifact_root"])
    if out.exists() and not args.resume:
        raise FileExistsError(f"use exact --resume for an interrupted run: {out}")
    out.mkdir(parents=True, exist_ok=args.resume)
    if (out / "result.json").exists():
        raise FileExistsError("run already has a scientific endpoint")

    set_seed(manifest["seeds"]["parameter_seed"])
    torch.set_num_threads(4)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.t5_dir, local_files_only=True)
    t5 = T5ForConditionalGeneration.from_pretrained(args.t5_dir, local_files_only=True).to(device)
    bridge = ADAT5Prefix(
        prefix_tokens=manifest["model"]["prefix_tokens"],
        model_dim=t5.config.d_model,
    ).to(device)
    if t5.config.d_model != manifest["model"]["model_dim"]:
        raise ValueError("T5 model width changed")
    components = {"bridge": bridge, "t5": t5}
    parameters = {name: list(module.parameters()) for name, module in components.items()}
    counts = {name: sum(p.numel() for p in values) for name, values in parameters.items()}
    all_parameters = [p for values in parameters.values() for p in values]
    if not counts["bridge"] or not counts["t5"] or len({id(p) for p in all_parameters}) != len(all_parameters):
        raise ValueError(f"invalid trainable groups: {counts}")
    optimizer = torch.optim.AdamW(
        [
            {"params": parameters["bridge"], "lr": manifest["optimizer"]["bridge_learning_rate"]},
            {"params": parameters["t5"], "lr": manifest["optimizer"]["t5_learning_rate"]},
        ],
        weight_decay=manifest["optimizer"]["weight_decay"],
    )

    run = wandb.init(
        project=manifest["wandb"]["project"], group=manifest["wandb"]["group"],
        name=manifest["wandb"]["run_name"], id=manifest["wandb"]["run_id"],
        resume="allow", config=manifest,
    )
    print(f"W&B: {run.url}", flush=True)
    digest = sha256(args.manifest)
    atomic_json(out / "runtime.json", {
        "wandb_url": run.url, "manifest_sha256": digest,
        "trainable_parameters": counts, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu_name": torch.cuda.get_device_name(device),
    })

    with np.load(manifest["data"]["predicted_pack"], allow_pickle=False) as pack:
        ada = np.asarray(pack["input_embeddings"], dtype=np.float32)
        texts = np.asarray(pack["sentence"], dtype=str)
        groups = np.asarray(pack["group"], dtype=str)
        splits = np.asarray(pack["split"], dtype=str)
        source_rows = np.asarray(pack["source_row"], dtype=np.int64)
        tasks = np.asarray(pack["task"], dtype=str)
        sessions = np.asarray(pack["session"], dtype=str)
    if np.any((tasks == "Sherlock1") & np.isin(sessions, ["11", "12"])):
        raise ValueError("excluded recording reached T5 runner")
    all_train = np.flatnonzero(splits == "train")
    all_validation = np.flatnonzero(splits == "validation")
    if (len(all_train), len(all_validation)) != (
        manifest["data"]["train_rows"], manifest["data"]["validation_rows"]
    ):
        raise ValueError("split counts changed")
    if set(groups[all_train]) & set(groups[all_validation]):
        raise ValueError("recording overlap")

    stage = manifest["stage"]
    full = stage == "3-pilot-legacy56-t5"
    train_pos = all_train
    validation_pos = all_validation
    if not full:
        wanted = np.asarray(np.load(manifest["data"]["capacity_rows_path"]), dtype=np.int64)
        lookup = {int(row): index for index, row in enumerate(source_rows)}
        train_pos = np.asarray([lookup[int(row)] for row in wanted], dtype=np.int64)
        if not np.all(splits[train_pos] == "train"):
            raise ValueError("capacity rows are not training-only")
        validation_pos = train_pos.copy()

    train_text = texts[train_pos].tolist()
    validation_text = texts[validation_pos].tolist()
    encoded = tokenizer(
        train_text + ([] if not full else validation_text), padding=True,
        truncation=False, add_special_tokens=True, return_tensors="pt",
    )
    maximum = int(encoded["attention_mask"].sum(dim=1).max())
    if maximum > manifest["model"]["maximum_target_tokens"]:
        raise ValueError(f"T5 target length {maximum} exceeds registered maximum")
    train_tokens = encoded["input_ids"][: len(train_pos)].clone()
    train_attention = encoded["attention_mask"][: len(train_pos)].clone()
    if full:
        validation_tokens = encoded["input_ids"][len(train_pos):].clone()
        validation_attention = encoded["attention_mask"][len(train_pos):].clone()
    else:
        validation_tokens, validation_attention = train_tokens, train_attention
    train_ada = torch.tensor(ada[train_pos])
    validation_ada = torch.tensor(ada[validation_pos])
    mean_ada = torch.tensor(ada[all_train].mean(axis=0, keepdims=True))
    frequency_text = frequency_baseline(texts[all_train].tolist())
    atomic_json(out / "input_audit.json", {
        "maximum_t5_target_tokens": maximum, "truncation": False,
        "train_rows_loaded": len(train_pos), "validation_rows_loaded": len(validation_pos),
        "exact_ada_available": False, "test_path": None,
    })

    def labels_for(tokens: torch.Tensor, attention: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        labels = tokens[positions].to(device)
        valid = attention[positions].to(device).bool()
        return labels.masked_fill(~valid, -100)

    def per_row_loss(prefix: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        result = t5(inputs_embeds=prefix, attention_mask=mask, labels=labels, return_dict=True)
        token = F.cross_entropy(
            result.logits.float().reshape(-1, result.logits.shape[-1]),
            labels.reshape(-1), ignore_index=-100, reduction="none",
        ).reshape_as(labels)
        valid = labels.ne(-100)
        return (token * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)

    batch_size = manifest["optimizer"]["batch_size"]

    def update(positions: torch.Tensor):
        bridge.train(); t5.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for start in range(0, len(positions), batch_size):
            idx = positions[start:start + batch_size]
            values = train_ada[idx].to(device)
            drop = torch.rand(len(idx), device=device) < manifest["optimizer"]["condition_dropout"]
            prefix, mask = bridge(values, dropout_mask=drop)
            labels = labels_for(train_tokens, train_attention, idx)
            loss = per_row_loss(prefix, mask, labels).mean()
            weight = len(idx) / len(positions)
            (loss * weight).backward()
            total_loss += float(loss.detach()) * weight
        norms = {
            name: math.sqrt(sum(float(p.grad.float().square().sum()) for p in values if p.grad is not None))
            for name, values in parameters.items()
        }
        if any(not math.isfinite(v) or v <= 0 for v in norms.values()):
            raise FloatingPointError(f"invalid gradients: {norms}")
        torch.nn.utils.clip_grad_norm_(all_parameters, manifest["optimizer"]["gradient_clip_norm"])
        optimizer.step()
        return {"total": total_loss, "teacher_forced": total_loss}, norms

    @torch.no_grad()
    def generate(values: torch.Tensor, force_null: bool = False) -> list[str]:
        bridge.eval(); t5.eval()
        outputs: list[str] = []
        size = manifest["optimizer"]["eval_batch_size"]
        for start in range(0, len(values), size):
            batch = values[start:start + size].to(device)
            prefix, mask = bridge(batch, force_null=force_null)
            encoder = t5.encoder(inputs_embeds=prefix, attention_mask=mask, return_dict=True)
            ids = t5.generate(
                encoder_outputs=BaseModelOutput(last_hidden_state=encoder.last_hidden_state),
                attention_mask=mask, do_sample=False, num_beams=1,
                max_new_tokens=manifest["model"]["maximum_generation_tokens"],
            )
            outputs.extend(tokenizer.batch_decode(ids, skip_special_tokens=True))
        return [value.strip() for value in outputs]

    @torch.no_grad()
    def teacher_forced_validation_loss() -> float:
        bridge.eval(); t5.eval()
        total = 0.0
        size = manifest["optimizer"]["eval_batch_size"]
        for start in range(0, len(validation_pos), size):
            idx = torch.arange(start, min(start + size, len(validation_pos)))
            prefix, mask = bridge(validation_ada[idx].to(device))
            labels = labels_for(validation_tokens, validation_attention, idx)
            total += float(per_row_loss(prefix, mask, labels).sum())
        return total / len(validation_pos)

    @torch.no_grad()
    def score() -> dict[str, object]:
        circular, shuffled, permutation_mode = derangements(groups[validation_pos], manifest["seeds"]["permutation_seed"])
        routes = {
            "matched": (validation_ada, False),
            "circular": (validation_ada[circular], False),
            "shuffled": (validation_ada[shuffled], False),
            "absent": (validation_ada, True),
            "mean_prediction": (mean_ada.expand_as(validation_ada), False),
        }
        outputs = {name: generate(value, null) for name, (value, null) in routes.items()}
        outputs["frequency_prior"] = [frequency_text] * len(validation_pos)
        metrics = {name: strict_content_overlap_metrics(rows, validation_text) for name, rows in outputs.items()}
        control_names = ["circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
        worst = max(control_names, key=lambda name: float(metrics[name]["f1"]))
        per_group = {}
        selected_groups = groups[validation_pos]
        for group in sorted(set(selected_groups.tolist())):
            indices = np.flatnonzero(selected_groups == group)
            per_group[group] = subset_metrics(outputs, validation_text, indices)
        return {
            "strict_f1": {name: float(value["f1"]) for name, value in metrics.items()},
            "strict_precision": {name: float(value["precision"]) for name, value in metrics.items()},
            "strict_recall": {name: float(value["recall"]) for name, value in metrics.items()},
            "worst_control": worst, "worst_control_f1": float(metrics[worst]["f1"]),
            "margin": float(metrics["matched"]["f1"]) - float(metrics[worst]["f1"]),
            "positive_margin_groups": sum(float(row["margin"]) > 0 for row in per_group.values()),
            "group_count": len(per_group), "per_group": per_group,
            "output_diagnostics": {name: output_diagnostics(rows, validation_text) for name, rows in outputs.items()},
            "collapse_diagnostics": collapse_diagnostics(outputs),
            "secondary_metrics": secondary_metrics(outputs, validation_text),
            "outputs": outputs, "targets": validation_text, "groups": selected_groups.tolist(),
            "permutation_mode": permutation_mode, "circular_index": circular.tolist(),
            "shuffled_index": shuffled.tolist(),
            "validation_teacher_forced_loss": teacher_forced_validation_loss(),
        }

    completed = epoch = global_step = 0
    first_norms = best_score = best_result = None
    history: list[dict[str, float]] = []

    def save(path: Path, payload: dict) -> None:
        temporary = path.with_suffix(".tmp.pt")
        torch.save({"models": {name: module.state_dict() for name, module in components.items()},
                    "manifest_sha256": digest, **payload}, temporary)
        temporary.replace(path)

    def load(path: Path) -> dict:
        value = torch.load(path, map_location="cpu", weights_only=False)
        if value["manifest_sha256"] != digest:
            raise ValueError("checkpoint lineage mismatch")
        for name, module in components.items():
            module.load_state_dict(value["models"][name], strict=True)
        return value

    saved = None
    if args.resume:
        saved = load(out / "resume.pt")
        optimizer.load_state_dict(saved["optimizer"])
        completed, epoch, global_step = saved["completed"], saved["epoch"], saved["global_step"]
        first_norms, best_score, best_result, history = saved["first_norms"], saved["best_score"], saved["best_result"], saved["history"]
        random.setstate(saved["python_rng"]); np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu()); torch.cuda.set_rng_state_all([x.cpu() for x in saved["cuda_rng"]])

    def checkpoint(order=None, next_batch=0, totals=None, seen=0) -> None:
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
                order, start, totals, seen = torch.randperm(len(train_pos)), 0, {"total": 0.0, "teacher_forced": 0.0}, 0
            saved = None
            for offset in range(start, len(order), batch_size):
                idx = order[offset:offset + batch_size]
                losses, norms = update(idx)
                first_norms = first_norms or norms
                for name in totals: totals[name] += losses[name] * len(idx)
                seen += len(idx); global_step += 1
                if global_step % manifest["checkpoint_interval_updates"] == 0:
                    run.log({f"train/{name}": value for name, value in losses.items()}, step=global_step)
                    checkpoint(order, offset + len(idx), totals, seen)
            epoch = completed = cursor
            losses = {name: value / seen for name, value in totals.items()}
            do_eval = True
        else:
            losses, norms = update(torch.arange(len(train_pos)))
            first_norms = first_norms or norms
            global_step += 1; completed = cursor
            do_eval = cursor in budget["evaluation_updates"]
        if do_eval:
            result = score()
            result.update({"cursor": cursor, "epoch": epoch, "update": completed,
                           "global_step": global_step, "train_losses": losses})
            atomic_json(out / f"eval_{cursor:06d}.json", result)
            selection = (float(result["margin"]), float(result["strict_f1"]["matched"]), -cursor)
            if best_score is None or selection > best_score:
                best_score, best_result = selection, result
                save(out / "best.pt", {"cursor": cursor})
            history.append({"cursor": cursor, "margin": result["margin"],
                            "code_loss": result["validation_teacher_forced_loss"]})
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
            if saturated:
                break

    checkpoint(); save(out / "last.pt", {"cursor": completed})
    with torch.no_grad():
        parameters["bridge"][0].add_(1.0); parameters["t5"][0].add_(1.0)
    load(out / "best.pt")
    replay = score()
    if replay["outputs"] != best_result["outputs"]:
        raise AssertionError("greedy T5 checkpoint replay changed")
    if stage == "1-legacy56-t5":
        passed, status = True, "SMOKE_PASSED"
    elif not full:
        passed = (best_result["strict_f1"]["matched"] >= manifest["success_gate"]["matched_strict_f1_min"] and
                  best_result["margin"] >= manifest["success_gate"]["worst_control_margin_min"])
        status = "PASSED_FITTED" if passed else "COMPLETED_FAILED_GATE"
    else:
        passed, status = False, "INCOMPLETE"
    summary = {
        "experiment_id": manifest["experiment_id"], "status": status, "stage": stage,
        "adaptation_mode": "direct_t5_full", "selected_cursor": best_result["cursor"],
        "updates_completed": global_step, "epochs_completed": epoch,
        "matched_strict_f1": best_result["strict_f1"]["matched"],
        "worst_control": best_result["worst_control"], "worst_control_f1": best_result["worst_control_f1"],
        "margin": best_result["margin"], "first_grad_norms": first_norms,
        "trainable_parameters": counts, "checkpoint_reload_identical": True,
        "no_exact_generation": True, "evidence_label": manifest["evidence_label"],
        "formal_stage3_pass": False, "manifest_sha256": digest,
        "wandb_url": run.url, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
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
