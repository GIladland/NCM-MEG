#!/usr/bin/env python3
"""Full-state NCM-033 continuation to the fixed epoch-20 development endpoint."""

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
from validate_legacy56_epoch20 import validate, validate_resume_payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--xsum-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--parent-checkpoint", type=Path)
    a = p.parse_args()
    validate(a.manifest)
    m = json.loads(a.manifest.read_text())
    if m.get("campaign") != "legacy56_epoch20_v1":
        raise ValueError("wrong campaign")
    import numpy as np
    import torch
    import torch.nn.functional as F
    import wandb
    from train_capacity import (load_models, make_token_ids, set_seed, frequency_baseline,
                                evaluate as capacity_evaluate)
    from train_validation_pilot import encode_codes, inputs_from_codes, evaluate
    from train_legacy_full_ncm_pipeline import reconstruction_and_codes
    from brainncm.soft_prefix import forward_with_soft_prefix
    from brainncm.generation_diagnostics import secondary_metrics

    out = Path(m["artifact_root"])
    if out.exists() and not a.resume:
        raise FileExistsError(f"use exact --resume for an interrupted run: {out}")
    out.mkdir(parents=True, exist_ok=a.resume)
    if (out / "result.json").exists():
        raise FileExistsError("run already has a scientific endpoint")
    set_seed(m["seeds"]["parameter_seed"])
    torch.set_num_threads(4)
    device = torch.device("cuda")
    _, tk, net, bridge = load_models(a.xsum_dir, device)
    arm = m["adaptation"]["mode"]
    stage = m["stage"]
    is_full = stage == "3-pilot-legacy56-epoch20"
    if arm not in ("bridge", "transformer", "full_stack"):
        raise ValueError(arm)
    if arm in ("transformer", "full_stack"):
        for param in net.parameters():
            param.requires_grad_(True)
    if arm == "full_stack":
        for param in tk.vqvae.parameters():
            param.requires_grad_(True)
        for embedding in tk.vqvae.vq.embeddings:
            embedding.weight.requires_grad_(False)
    components = {"bridge": bridge, "ncm": net, "vqvae": tk.vqvae}
    parameters = {name: [p for p in module.parameters() if p.requires_grad] for name, module in components.items()}
    counts = {k: sum(p.numel() for p in values) for k, values in parameters.items()}
    if not counts["bridge"] or (arm != "bridge" and not counts["ncm"]) or (arm == "full_stack" and not counts["vqvae"]):
        raise ValueError(f"empty required parameter group: {counts}")
    if arm != "full_stack" and counts["vqvae"] or arm == "bridge" and counts["ncm"]:
        raise ValueError(f"unexpected unfrozen group: {counts}")
    all_parameters = [p for group in parameters.values() for p in group]
    if len({id(p) for p in all_parameters}) != len(all_parameters):
        raise ValueError("overlapping optimizer groups")
    optimizer = torch.optim.AdamW([
        {"params": values, "lr": m["optimizer"][f"{name}_learning_rate"]}
        for name, values in parameters.items() if values
    ], weight_decay=m["optimizer"]["weight_decay"])
    run = wandb.init(project=m["wandb"]["project"], group=m["wandb"]["group"],
                     name=m["wandb"]["run_name"], id=m["wandb"]["run_id"], resume="allow", config=m)
    print(f"W&B: {run.url}", flush=True)
    manifest_digest = sha256(a.manifest)
    atomic_json(out / "runtime.json", {"wandb_url": run.url, "trainable_parameters": counts,
                                       "manifest_sha256": manifest_digest, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                                       "gpu_name": torch.cuda.get_device_name(device),
                                       "gpu_capability": list(torch.cuda.get_device_capability(device))})
    with np.load(m["data"]["predicted_pack"], allow_pickle=False) as z:
        ada = np.asarray(z["input_embeddings"], dtype=np.float32)
        texts = np.asarray(z["sentence"], dtype=str)
        groups = np.asarray(z["group"], dtype=str)
        splits = np.asarray(z["split"], dtype=str)
        source_rows = np.asarray(z["source_row"], dtype=np.int64)
        tasks, sessions = np.asarray(z["task"], dtype=str), np.asarray(z["session"], dtype=str)
    if np.any((tasks == "Sherlock1") & np.isin(sessions, ["11", "12"])):
        raise ValueError("excluded recording reached NCM runner")
    train_pos, val_pos = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "validation")
    if (len(train_pos), len(val_pos)) != (m["data"]["train_rows"], m["data"]["validation_rows"]):
        raise ValueError("split counts changed")
    if set(groups[train_pos]) & set(groups[val_pos]):
        raise ValueError("recording overlap")
    mean_ada = torch.tensor(ada[train_pos].mean(axis=0, keepdims=True))
    frequency_text = frequency_baseline(texts[train_pos].tolist())
    if not is_full:
        selected_rows = np.load(m["data"]["capacity_rows_path"])
        lookup = {int(row): i for i, row in enumerate(source_rows)}
        train_pos = np.asarray([lookup[int(i)] for i in selected_rows])
        if not np.all(splits[train_pos] == "train"):
            raise ValueError("capacity on non-training rows")
        # Capacity stages never encode or generate development targets.
        val_pos = train_pos.copy()
    train_ada = torch.tensor(ada[train_pos])
    val_ada = torch.tensor(ada[val_pos])
    train_tokens = make_token_ids(tk.pre_tokenizer, texts[train_pos].tolist())
    val_tokens = train_tokens if not is_full else make_token_ids(tk.pre_tokenizer, texts[val_pos].tolist())
    frozen_codes = None
    if arm != "full_stack":
        frozen_codes = encode_codes(tk.vqvae, train_tokens, device)
    batch_size = m["optimizer"]["batch_size"]
    completed, epoch, global_step = 0, 0, 0
    first_norms, best_score, best_result, history = None, None, None, []

    def save(path, payload):
        temporary = path.with_suffix(".tmp.pt")
        torch.save({"models": {k: module.state_dict() for k, module in components.items()},
                    "manifest_sha256": manifest_digest, **payload}, temporary)
        temporary.replace(path)

    def load(path, expected_digest=manifest_digest):
        value = torch.load(path, map_location="cpu", weights_only=False)
        if value["manifest_sha256"] != expected_digest:
            raise ValueError("checkpoint lineage mismatch")
        for k, module in components.items():
            module.load_state_dict(value["models"][k], strict=True)
        return value

    if a.resume:
        saved = load(out / "resume.pt")
        validate_resume_payload(saved, initial=False)
    else:
        parent_path = a.parent_checkpoint or Path(m["continuation"]["checkpoint"])
        if sha256(parent_path) != m["parents"]["parent_resume"]["sha256"]:
            raise ValueError("staged parent checkpoint hash mismatch")
        saved = load(parent_path, m["continuation"]["manifest_sha256"])
        validate_resume_payload(saved, initial=True)
        # Analysis selection state resets for the new fixed endpoint; fitted state and RNG do not.
        saved.update(best_score=None, best_result=None, history=[])
    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
        completed, epoch, global_step = saved["completed"], saved["epoch"], saved["global_step"]
        first_norms, best_score, best_result, history = saved["first_norms"], saved["best_score"], saved["best_result"], saved["history"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([r.cpu() for r in saved["cuda_rng"]])
    optimizer_steps = [float(v["step"].item()) for v in optimizer.state.values() if "step" in v]
    atomic_json(out / "continuation_restore.json", {"initial_parent_restore": not a.resume,
        "epoch": epoch, "global_step": global_step, "optimizer_states": len(optimizer.state),
        "optimizer_step_min": min(optimizer_steps), "optimizer_step_max": max(optimizer_steps),
        "model_groups": counts, "rng_restored": True, "manifest_sha256": manifest_digest})
    print(f"RESTORED epoch={epoch} step={global_step} optimizer_states={len(optimizer.state)}", flush=True)

    def checkpoint(order=None, next_batch=0, totals=None, seen=0):
        save(out / "resume.pt", {"optimizer": optimizer.state_dict(), "completed": completed,
             "epoch": epoch, "global_step": global_step, "order": order, "next_batch": next_batch,
             "totals": totals, "seen": seen, "first_norms": first_norms, "best_score": best_score,
             "best_result": best_result, "history": history, "python_rng": random.getstate(),
             "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all()})

    if not a.resume:
        checkpoint()

    def update(positions):
        for name, module in components.items():
            module.train(bool(parameters[name]))
        optimizer.zero_grad(set_to_none=True)
        losses = {"total": 0., "code": 0., "reconstruction": 0., "vq": 0.}
        for start in range(0, len(positions), batch_size):
            idx = positions[start:start + batch_size]
            inputs = train_ada[idx].to(device)
            tokens = train_tokens[idx].to(device)
            if arm == "full_stack":
                reconstruction, vq_loss, codes = reconstruction_and_codes(tk.vqvae, tokens, tk.pre_tokenizer.pad_token_id)
            else:
                codes = frozen_codes[idx].to(device)
                reconstruction = vq_loss = torch.zeros((), device=device)
            ncm_inputs, labels = inputs_from_codes(tk.vqvae, codes, net)
            if labels.shape[1] != sum(tk.vqvae.vq.levels):
                raise ValueError("missing NCM code level")
            drop = torch.rand(len(idx), device=device) < m["optimizer"]["condition_dropout"]
            prefix, mask = bridge(inputs, dropout_mask=drop)
            logits = forward_with_soft_prefix(net, ncm_inputs, prefix, mask)
            code = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
            total = code + reconstruction + vq_loss
            if not torch.isfinite(total):
                raise FloatingPointError("nonfinite loss")
            weight = len(idx) / len(positions)
            (total * weight).backward()
            for k, loss in zip(losses, (total, code, reconstruction, vq_loss)):
                losses[k] += float(loss.detach()) * weight
        norms = {k: math.sqrt(sum(float(p.grad.float().square().sum()) for p in values if p.grad is not None))
                 for k, values in parameters.items() if values}
        if any(not math.isfinite(v) or v <= 0 for v in norms.values()):
            raise FloatingPointError(f"invalid gradients: {norms}")
        torch.nn.utils.clip_grad_norm_(all_parameters, 1.)
        optimizer.step()
        return losses, norms

    def score():
        for module in components.values():
            module.eval()
        if not is_full:
            return capacity_evaluate(net=net, tk=tk, bridge=bridge, ada=train_ada.to(device),
                     targets=texts[train_pos].tolist(), groups=groups[train_pos], mean_ada=mean_ada.to(device),
                     frequency_text=frequency_text, seed=m["seeds"]["permutation_seed"])
        val_codes = encode_codes(tk.vqvae, val_tokens, device)
        result = evaluate(net=net, tk=tk, bridge=bridge, val_ada_cpu=val_ada, val_codes_cpu=val_codes,
                    targets=texts[val_pos].tolist(), groups=groups[val_pos], mean_ada_cpu=mean_ada,
                    frequency_text=frequency_text, train_ada_np=ada[train_pos], val_ada_np=ada[val_pos],
                    seed=m["seeds"]["permutation_seed"], device=device,
                    batch_size=m["optimizer"]["eval_batch_size"])
        if result["permutation_mode"] != "within_recording":
            raise ValueError("development controls must stay within recordings")
        return result

    budget = m["completion_gate"]
    max_cursor = budget["maximum_epochs"] if is_full else budget["optimizer_updates"]
    start_cursor = epoch if is_full else completed
    for cursor in range(start_cursor + 1, max_cursor + 1):
        if is_full:
            if saved is not None and saved.get("order") is not None:
                order, start, totals, seen = saved["order"], saved["next_batch"], saved["totals"], saved["seen"]
            else:
                order, start, totals, seen = torch.randperm(len(train_pos)), 0, {k: 0. for k in ("total", "code", "reconstruction", "vq")}, 0
            saved = None
            for offset in range(start, len(order), batch_size):
                idx = order[offset:offset + batch_size]
                losses, norms = update(idx)
                first_norms = first_norms or norms
                for k in totals:
                    totals[k] += losses[k] * len(idx)
                seen += len(idx)
                global_step += 1
                if global_step % m["checkpoint_interval_updates"] == 0:
                    run.log({f"train/{k}": v for k, v in losses.items()}, step=global_step)
                    print(f"{m['experiment_id']} epoch={cursor}/20 training step={global_step}/81520 rows={seen}/{len(train_pos)} loss={losses['code']:.6f}", flush=True)
                    checkpoint(order, offset + len(idx), totals, seen)
            epoch = cursor
            losses = {k: v / seen for k, v in totals.items()}
            completed = epoch
            do_eval = cursor in budget["evaluation_epochs"]
        else:
            losses, norms = update(torch.arange(len(train_pos)))
            first_norms = first_norms or norms
            global_step += 1
            completed = cursor
            do_eval = cursor in budget["evaluation_updates"]
        if do_eval:
            result = score()
            result["secondary_metrics"] = secondary_metrics(result["outputs"], result["targets"])
            result.update({"cursor": cursor, "epoch": epoch, "update": completed,
                           "global_step": global_step, "train_losses": losses})
            atomic_json(out / f"eval_{cursor:06d}.json", result)
            selection = (float(result["margin"]), float(result["strict_f1"]["matched"]), -cursor)
            save(out / f"epoch_{cursor:03d}.pt", {"cursor": cursor})
            if cursor == 20:
                best_score, best_result = selection, result
                save(out / "best.pt", {"cursor": cursor})
            history.append({"cursor": cursor, "margin": result["margin"],
                            "code_loss": result.get("validation_teacher_forced_loss", losses["code"])})
            run.log({"eval/matched_strict_f1": result["strict_f1"]["matched"],
                     "eval/margin": result["margin"], "train/epoch": epoch}, step=global_step)
            print(f"{m['experiment_id']} cursor={cursor} matched={result['strict_f1']['matched']:.6f} margin={result['margin']:.6f}", flush=True)
            checkpoint()
        else:
            checkpoint()
    checkpoint()
    save(out / "last.pt", {"cursor": completed})
    # Perturb and reload all trainable components before replay, including the external VQ-VAE.
    with torch.no_grad():
        for name, values in parameters.items():
            if values:
                values[0].add_(1.)
    load(out / "best.pt")
    replay = score()
    if replay["outputs"] != best_result["outputs"]:
        raise AssertionError("greedy full-state replay changed")
    if stage == "1-legacy56":
        passed, status = True, "SMOKE_PASSED"
    elif not is_full:
        passed = best_result["strict_f1"]["matched"] >= m["success_gate"]["matched_strict_f1_min"] and best_result["margin"] >= m["success_gate"]["worst_control_margin_min"]
        status = "PASSED_FITTED" if passed else "COMPLETED_FAILED_GATE"
    else:
        passed, status = False, "INCOMPLETE"
    summary = {"experiment_id": m["experiment_id"], "status": status, "stage": stage,
               "adaptation_mode": arm, "selected_cursor": best_result["cursor"],
               "updates_completed": global_step, "epochs_completed": epoch,
               "matched_strict_f1": best_result["strict_f1"]["matched"], "worst_control": best_result["worst_control"],
               "worst_control_f1": best_result["worst_control_f1"], "margin": best_result["margin"],
               "first_grad_norms": first_norms, "trainable_parameters": counts,
               "all_nine_levels": list(tk.vqvae.vq.levels),
               "checkpoint_reload_identical": True, "no_exact_generation": True,
               "evidence_label": m["evidence_label"], "formal_stage3_pass": False,
               "formal_stage3_blocker": "legacy in-sample encoder predictions, exposed lineage; excluded sessions unavailable",
               "manifest_sha256": manifest_digest, "wandb_url": run.url,
               "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    if is_full:
        point_signal = (summary["matched_strict_f1"] >= .05 and summary["margin"] >= .02
                        and best_result["positive_margin_groups"] > best_result["group_count"] / 2)
        summary["pilot_outcome"] = "STAGE3_POINT_SIGNAL" if point_signal else "NO_STAGE3_POINT_SIGNAL"
        summary["positive_margin_groups"] = best_result["positive_margin_groups"]
    if epoch != 20 or global_step != 81520 or len(best_result["targets"]) != 3403:
        raise AssertionError("epoch-20 completion budget or scored row count changed")
    summary.update({"registered_budget_complete": True, "main_optimization_gate_complete": False,
                    "train_rows": len(train_pos), "validation_rows": len(val_pos),
                    "user_override": m["user_override"], "selection": "fixed epoch-20 endpoint",
                    "continuation": m["continuation"]})
    atomic_json(out / "result.json", summary)
    atomic_json(out / ("PASSED.json" if passed else "COMPLETED.json" if is_full else "FAILED_GATE.json"), summary)
    run.summary.update(summary)
    run.finish()


if __name__ == "__main__":
    main()
