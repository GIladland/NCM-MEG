#!/usr/bin/env python3
"""Jointly train the full NCM stack on the original 56xy56zr corpus."""

from __future__ import annotations

import argparse
import json
import math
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
from train_validation_pilot import encode_codes, evaluate, generate_batched, inputs_from_codes  # noqa: E402


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predicted-pack", type=Path, required=True)
    parser.add_argument("--xsum-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--bridge-lr", type=float, default=3e-4)
    parser.add_argument("--ncm-lr", type=float, default=1e-5)
    parser.add_argument("--vqvae-lr", type=float, default=1e-6)
    parser.add_argument("--reconstruction-weight", type=float, default=1.0)
    parser.add_argument("--vq-weight", type=float, default=1.0)
    parser.add_argument("--condition-dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=82)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def configure_all(net, tk):
    for parameter in net.parameters():
        parameter.requires_grad_(True)
    for parameter in tk.vqvae.parameters():
        parameter.requires_grad_(True)
    # These codebooks are updated by the quantizer's registered EMA mechanism.
    for embedding in tk.vqvae.vq.embeddings:
        embedding.weight.requires_grad_(False)
    vq_parameters = [parameter for parameter in tk.vqvae.parameters() if parameter.requires_grad]
    # The NCM keeps its VQ-VAE reference in an ordinary tuple, so the two
    # parameter collections are disjoint by construction.
    ncm_parameters = [parameter for parameter in net.parameters() if parameter.requires_grad]
    if {id(parameter) for parameter in ncm_parameters} & {id(parameter) for parameter in vq_parameters}:
        raise RuntimeError("NCM and VQ-VAE optimizer groups overlap")
    if not vq_parameters or not ncm_parameters:
        raise RuntimeError("full-pipeline trainable groups are empty")
    return ncm_parameters, vq_parameters


def reconstruction_and_codes(vqvae, token_ids: torch.Tensor, pad_id: int):
    z = vqvae._encode_pre_quant(token_ids)
    z_q, vq_loss, _, _, _ = vqvae.vq(z)
    reconstruction_logits = vqvae.decoder(z_q)
    per_token = F.cross_entropy(
        reconstruction_logits.reshape(-1, reconstruction_logits.shape[-1]),
        token_ids.reshape(-1), reduction="none",
    ).reshape_as(token_ids)
    mask = token_ids.ne(pad_id)
    reconstruction_loss = per_token[mask].mean()
    with torch.no_grad():
        codes = vqvae.vq.z_to_idx(z.detach())
    return reconstruction_loss, vq_loss, codes


def grad_norm(parameters: list[torch.nn.Parameter]) -> float:
    return math.sqrt(sum(float(p.grad.float().square().sum()) for p in parameters if p.grad is not None))


def one_update(
    *, net, tk, bridge, optimizer, ada, token_ids, bridge_parameters,
    ncm_parameters, vq_parameters, args, pad_id,
):
    optimizer.zero_grad(set_to_none=True)
    reconstruction_loss, vq_loss, codes = reconstruction_and_codes(tk.vqvae, token_ids, pad_id)
    ncm_inputs, labels = inputs_from_codes(tk.vqvae, codes, net)
    drop = torch.rand(len(ada), device=ada.device) < args.condition_dropout
    prefix_z, pad_mask = bridge(ada, dropout_mask=drop)
    logits = forward_with_soft_prefix(net, ncm_inputs, prefix_z, pad_mask)
    code_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
    total = code_loss + args.reconstruction_weight * reconstruction_loss + args.vq_weight * vq_loss
    if not torch.isfinite(total):
        raise FloatingPointError("non-finite full-pipeline loss")
    total.backward()
    norms = {
        "bridge": grad_norm(bridge_parameters),
        "ncm": grad_norm(ncm_parameters),
        "vqvae": grad_norm(vq_parameters),
    }
    if any(not math.isfinite(value) or value <= 0 for value in norms.values()):
        raise FloatingPointError(f"invalid full-pipeline gradients: {norms}")
    torch.nn.utils.clip_grad_norm_(bridge_parameters + ncm_parameters + vq_parameters, 1.0)
    optimizer.step()
    return {
        "total": float(total.item()), "code": float(code_loss.item()),
        "reconstruction": float(reconstruction_loss.item()), "vq": float(vq_loss.item()),
    }, norms


def save_state(path: Path, bridge, net, vqvae, payload: dict[str, object]) -> None:
    torch.save({
        "bridge": {name: value.detach().cpu() for name, value in bridge.state_dict().items()},
        "net": {name: value.detach().cpu() for name, value in net.state_dict().items()},
        "vqvae": {name: value.detach().cpu() for name, value in vqvae.state_dict().items()},
        **payload,
    }, path)


def load_state(path: Path, bridge, net, vqvae, device: torch.device) -> dict[str, object]:
    saved = torch.load(path, map_location=device, weights_only=False)
    bridge.load_state_dict(saved["bridge"], strict=True)
    net.load_state_dict(saved["net"], strict=True)
    vqvae.load_state_dict(saved["vqvae"], strict=True)
    return saved


def main() -> None:
    args = arguments()
    manifest = json.loads(args.manifest.read_text())
    expected_stage = "1-full-pipeline-smoke" if args.mode == "smoke" else "3-pilot-full-pipeline"
    if manifest["stage"] != expected_stage:
        raise ValueError("manifest stage and full-pipeline mode disagree")
    if args.batch_size != int(manifest["optimizer"]["batch_size"]):
        raise ValueError("batch size disagrees with registered manifest")
    if args.mode == "full" and args.epochs != int(manifest["completion_gate"]["epochs"]):
        raise ValueError("epoch budget disagrees with registered manifest")
    if args.mode == "full":
        smoke_marker = Path(manifest["runtime_prerequisite"]["marker"])
        if not smoke_marker.is_file() or json.loads(smoke_marker.read_text()).get("status") != "SMOKE_PASSED":
            raise RuntimeError("registered full-pipeline smoke has not passed")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to reuse {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    import wandb
    run = wandb.init(
        project=manifest["wandb"]["project"], group=manifest["wandb"]["group"],
        name=manifest["wandb"]["run_name"], id=manifest["wandb"]["run_id"],
        resume="allow", config=manifest,
    )
    print(f"W&B: {run.url}", flush=True)

    with np.load(args.predicted_pack, allow_pickle=False) as pack:
        all_ada = np.asarray(pack["input_embeddings"], dtype=np.float32)
        sentences = np.asarray(pack["sentence"], dtype=str)
        groups = np.asarray(pack["group"], dtype=str)
        splits = np.asarray(pack["split"], dtype=str)
    train_positions = np.flatnonzero(splits == "train")
    val_positions = np.flatnonzero(splits == "validation")
    expected_train = int(manifest["data"]["train_rows"])
    expected_validation = int(manifest["data"]["validation_rows"])
    if len(train_positions) != expected_train or len(val_positions) != expected_validation:
        raise ValueError("registered split counts disagree")

    _, tk, net, bridge = load_models(args.xsum_dir, device)
    ncm_parameters, vq_parameters = configure_all(net, tk)
    bridge_parameters = list(bridge.parameters())
    counts = {
        "bridge": sum(p.numel() for p in bridge_parameters),
        "ncm": sum(p.numel() for p in ncm_parameters),
        "vqvae": sum(p.numel() for p in vq_parameters),
    }
    print(f"trainable_counts={counts}", flush=True)
    optimizer = torch.optim.AdamW([
        {"params": bridge_parameters, "lr": args.bridge_lr},
        {"params": ncm_parameters, "lr": args.ncm_lr},
        {"params": vq_parameters, "lr": args.vqvae_lr},
    ], weight_decay=float(manifest["optimizer"]["weight_decay"]))
    pad_id = int(tk.pre_tokenizer.pad_token_id)

    if args.mode == "smoke":
        local = np.arange(4, dtype=np.int64)
        selected = train_positions[local]
        ada = torch.as_tensor(all_ada[selected], device=device)
        token_ids = make_token_ids(tk.pre_tokenizer, sentences[selected].tolist()).to(device)
        losses = []
        first_norms = None
        net.train(); tk.vqvae.train(); bridge.train()
        for _ in range(2):
            loss, norms = one_update(
                net=net, tk=tk, bridge=bridge, optimizer=optimizer, ada=ada,
                token_ids=token_ids, bridge_parameters=bridge_parameters,
                ncm_parameters=ncm_parameters, vq_parameters=vq_parameters,
                args=args, pad_id=pad_id,
            )
            losses.append(loss)
            first_norms = first_norms or norms
        net.eval(); tk.vqvae.eval(); bridge.eval()
        smoke_groups = groups[selected]
        circular, shuffled, _ = derangements(smoke_groups, args.seed)
        mean_ada = ada.mean(dim=0, keepdim=True).expand_as(ada)
        routes = {
            "matched": (ada, False), "circular": (ada[circular], False),
            "shuffled": (ada[shuffled], False), "absent": (ada, True),
            "mean_prediction": (mean_ada, False),
        }
        outputs_before = {
            name: generate_batched(net, tk, bridge, condition, len(ada), force_null=force_null)
            for name, (condition, force_null) in routes.items()
        }
        state_path = args.output_dir / "smoke.pt"
        save_state(state_path, bridge, net, tk.vqvae, {"losses": losses})
        with torch.no_grad():
            next(iter(bridge.parameters())).add_(1.0)
            next(iter(net.parameters())).add_(1.0)
            next(iter(tk.vqvae.parameters())).add_(1.0)
        load_state(state_path, bridge, net, tk.vqvae, device)
        outputs_after = {
            name: generate_batched(net, tk, bridge, condition, len(ada), force_null=force_null)
            for name, (condition, force_null) in routes.items()
        }
        if outputs_before != outputs_after:
            raise AssertionError("full-pipeline checkpoint reload changed greedy outputs")
        summary = {
            "status": "SMOKE_PASSED", "stage": expected_stage,
            "evidence_label": manifest.get("evidence_label", "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC"),
            "updates_completed": 2, "losses": losses, "first_grad_norms": first_norms,
            "trainable_parameters": counts, "checkpoint_reload_identical": True,
            "no_exact_generation": True, "targets": sentences[selected].tolist(),
            "outputs": outputs_after, "formal_stage3_pass": False,
            "wandb_url": run.url, "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        }
        (args.output_dir / "result.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        (args.output_dir / "PASSED.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
        run.summary.update({"result/status": "SMOKE_PASSED", "result/reload_identical": True})
        run.finish()
        return

    train_ada_np = all_ada[train_positions]
    val_ada_np = all_ada[val_positions]
    train_ada = torch.as_tensor(train_ada_np)
    train_token_ids = make_token_ids(tk.pre_tokenizer, sentences[train_positions].tolist())
    val_ada = torch.as_tensor(val_ada_np)
    val_token_ids = make_token_ids(tk.pre_tokenizer, sentences[val_positions].tolist())
    val_targets = sentences[val_positions].tolist()
    val_groups = groups[val_positions]
    mean_ada = train_ada.mean(dim=0, keepdim=True)
    frequency_text = frequency_baseline(sentences[train_positions].tolist())
    eval_epochs = set(int(value) for value in manifest["completion_gate"]["evaluation_epochs"])
    best_score = None
    best_result = None
    global_step = 0
    first_norms = None
    for epoch in range(1, args.epochs + 1):
        net.train(); tk.vqvae.train(); bridge.train()
        order = torch.randperm(len(train_positions))
        totals = {name: 0.0 for name in ("total", "code", "reconstruction", "vq")}
        seen = 0
        for start in range(0, len(order), args.batch_size):
            positions = order[start : start + args.batch_size]
            ada = train_ada[positions].to(device)
            token_ids = train_token_ids[positions].to(device)
            losses, norms = one_update(
                net=net, tk=tk, bridge=bridge, optimizer=optimizer, ada=ada,
                token_ids=token_ids, bridge_parameters=bridge_parameters,
                ncm_parameters=ncm_parameters, vq_parameters=vq_parameters,
                args=args, pad_id=pad_id,
            )
            first_norms = first_norms or norms
            for name in totals:
                totals[name] += losses[name] * len(positions)
            seen += len(positions)
            global_step += 1
        epoch_losses = {name: value / seen for name, value in totals.items()}
        print(f"epoch={epoch} losses={epoch_losses}", flush=True)
        run.log({f"train/{name}_loss": value for name, value in epoch_losses.items()} | {"train/epoch": epoch}, step=global_step)
        if epoch in eval_epochs:
            net.eval(); tk.vqvae.eval(); bridge.eval()
            val_codes = encode_codes(tk.vqvae, val_token_ids, device)
            result = evaluate(
                net=net, tk=tk, bridge=bridge, val_ada_cpu=val_ada,
                val_codes_cpu=val_codes, targets=val_targets, groups=val_groups,
                mean_ada_cpu=mean_ada, frequency_text=frequency_text,
                train_ada_np=train_ada_np, val_ada_np=val_ada_np, seed=args.seed,
                device=device, batch_size=args.eval_batch_size,
            )
            result.update({"epoch": epoch, "global_step": global_step, "train_losses": epoch_losses})
            (args.output_dir / f"eval_epoch_{epoch:03d}.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            score = (float(result["margin"]), float(result["strict_f1"]["matched"]), -epoch)
            if best_score is None or score > best_score:
                best_score, best_result = score, result
                save_state(args.output_dir / "best.pt", bridge, net, tk.vqvae, {"epoch": epoch, "result": result})
            print(f"validation epoch={epoch} matched={result['strict_f1']['matched']:.6f} margin={result['margin']:.6f}", flush=True)
    assert best_result is not None and first_norms is not None
    load_state(args.output_dir / "best.pt", bridge, net, tk.vqvae, device)
    net.eval(); tk.vqvae.eval(); bridge.eval()
    val_codes = encode_codes(tk.vqvae, val_token_ids, device)
    replay = evaluate(
        net=net, tk=tk, bridge=bridge, val_ada_cpu=val_ada,
        val_codes_cpu=val_codes, targets=val_targets, groups=val_groups,
        mean_ada_cpu=mean_ada, frequency_text=frequency_text,
        train_ada_np=train_ada_np, val_ada_np=val_ada_np, seed=args.seed,
        device=device, batch_size=args.eval_batch_size,
    )
    if replay["outputs"] != best_result["outputs"]:
        raise AssertionError("selected full-pipeline checkpoint replay changed outputs")
    point_signal = (
        float(best_result["strict_f1"]["matched"]) >= 0.05
        and float(best_result["margin"]) >= 0.02
        and int(best_result["positive_margin_groups"]) > int(best_result["group_count"]) / 2
    )
    summary = {
        "status": "INCOMPLETE", "stage": expected_stage,
        "pilot_outcome": "STAGE3_POINT_SIGNAL" if point_signal else "NO_STAGE3_POINT_SIGNAL",
        "epochs_completed": args.epochs, "global_steps_completed": global_step,
        "selected_epoch": int(best_result["epoch"]),
        "matched_strict_f1": float(best_result["strict_f1"]["matched"]),
        "worst_control": best_result["worst_control"],
        "worst_control_f1": float(best_result["worst_control_f1"]),
        "margin": float(best_result["margin"]),
        "positive_margin_groups": int(best_result["positive_margin_groups"]),
        "group_count": int(best_result["group_count"]),
        "trainable_parameters": counts, "first_grad_norms": first_norms,
        "checkpoint_reload_identical": True, "no_exact_generation": True,
        "formal_stage3_pass": False,
        "evidence_label": manifest.get("evidence_label", "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC"),
        "train_rows": expected_train,
        "validation_rows": expected_validation,
        "formal_stage3_blocker": "56xy56zr and its historical validation split are exposure-affected; this run only tests NCM learnability on the legacy representation/corpus",
        "wandb_url": run.url, "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
    }
    (args.output_dir / "result.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "COMPLETED.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
    run.summary.update({f"result/{key}": value for key, value in summary.items() if isinstance(value, (str, int, float, bool))})
    run.finish()


if __name__ == "__main__":
    main()
