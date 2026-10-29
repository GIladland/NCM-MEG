#!/usr/bin/env python3
"""Train bridge+LoRA or bridge+full-NCM exploratory predicted-ADA pilots."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor" / "ncm"))
sys.path.insert(0, str(ROOT / "scripts"))

from brainncm.lora import add_transformer_lora  # noqa: E402
from brainncm.soft_prefix import forward_with_soft_prefix  # noqa: E402
from train_capacity import frequency_baseline, load_models, make_token_ids, set_seed  # noqa: E402
from train_validation_pilot import encode_codes, evaluate, inputs_from_codes  # noqa: E402


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predicted-pack", type=Path, required=True)
    parser.add_argument("--xsum-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("lora", "full_ncm"), required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--bridge-lr", type=float, default=3e-4)
    parser.add_argument("--ncm-lr", type=float, required=True)
    parser.add_argument("--condition-dropout", type=float, default=0.1)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=82)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def trainable_net_state(net) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in net.named_parameters() if value.requires_grad}


def load_trainable_net_state(net, state: dict[str, torch.Tensor]) -> None:
    parameters = dict(net.named_parameters())
    if set(parameters).issuperset(state) is False:
        raise ValueError("checkpoint contains unknown NCM parameters")
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value.to(parameters[name].device))


def configure_net(net, mode: str, manifest: dict[str, object], args: argparse.Namespace) -> list[str]:
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    if mode == "lora":
        replaced = add_transformer_lora(net, args.lora_rank, args.lora_alpha, args.lora_dropout)
        expected = manifest["adaptation"]["lora_target_modules"]
        if replaced != expected:
            raise ValueError("runtime LoRA targets differ from registered targets")
        return replaced
    for parameter in net.parameters():
        parameter.requires_grad_(True)
    # NextConceptTransformer intentionally stores the VQ-VAE in a tuple so it
    # is absent from net.parameters() and net.state_dict().  Keep the external
    # tokenizer VQ-VAE frozen explicitly.
    for parameter in net.vqvae_local[0].parameters():
        parameter.requires_grad_(False)
    return [name for name, value in net.named_parameters() if value.requires_grad]


def main() -> None:
    args = arguments()
    manifest = json.loads(args.manifest.read_text())
    if manifest["stage"] != "3-pilot-adaptation" or manifest["adaptation"]["mode"] != args.mode:
        raise ValueError("manifest adaptation mode/stage mismatch")
    registered = manifest["completion_gate"]
    if args.epochs != int(registered["epochs"]) or args.batch_size != int(manifest["optimizer"]["batch_size"]):
        raise ValueError("CLI budget disagrees with registered manifest")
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
        resume="never", config=manifest,
    )
    print(f"W&B: {run.url}", flush=True)

    with np.load(args.predicted_pack, allow_pickle=False) as pack:
        all_ada = np.asarray(pack["input_embeddings"], dtype=np.float32)
        sentences = np.asarray(pack["sentence"], dtype=str)
        groups = np.asarray(pack["group"], dtype=str)
        splits = np.asarray(pack["split"], dtype=str)
    train_positions = np.flatnonzero(splits == "train")
    val_positions = np.flatnonzero(splits == "validation")
    if len(train_positions) != 11315 or len(val_positions) != 400:
        raise ValueError("registered split counts disagree")

    _, tk, net, bridge = load_models(args.xsum_dir, device)
    targets_as_ids = make_token_ids(tk.pre_tokenizer, sentences.tolist())
    codes = encode_codes(tk.vqvae, targets_as_ids, device)
    trainable_names = configure_net(net, args.mode, manifest, args)
    net_trainable = [value for value in net.parameters() if value.requires_grad]
    bridge_trainable = list(bridge.parameters())
    ncm_count = sum(value.numel() for value in net_trainable)
    bridge_count = sum(value.numel() for value in bridge_trainable)
    expected_ncm_count = manifest["adaptation"]["trainable_ncm_parameters"]
    if expected_ncm_count is not None and ncm_count != int(expected_ncm_count):
        raise ValueError(f"trainable NCM parameter count changed: {ncm_count}")
    print(f"mode={args.mode} bridge_trainable={bridge_count} ncm_trainable={ncm_count}", flush=True)

    train_ada_np = all_ada[train_positions]
    val_ada_np = all_ada[val_positions]
    train_ada = torch.as_tensor(train_ada_np)
    val_ada = torch.as_tensor(val_ada_np)
    train_codes = codes[train_positions]
    val_codes = codes[val_positions]
    val_targets = sentences[val_positions].tolist()
    val_groups = groups[val_positions]
    mean_ada = train_ada.mean(dim=0, keepdim=True)
    frequency_text = frequency_baseline(sentences[train_positions].tolist())
    optimizer = torch.optim.AdamW(
        [
            {"params": bridge_trainable, "lr": args.bridge_lr},
            {"params": net_trainable, "lr": args.ncm_lr},
        ],
        weight_decay=float(manifest["optimizer"]["weight_decay"]),
    )
    eval_epochs = set(int(value) for value in registered["evaluation_epochs"])
    global_step = 0
    first_grad_norms: dict[str, float] | None = None
    best: tuple[tuple[float, float, int], dict[str, object], dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None

    for epoch in range(1, args.epochs + 1):
        bridge.train()
        net.train()
        tk.vqvae.eval()
        order = torch.randperm(len(train_ada))
        total_loss = 0.0
        seen = 0
        for start in range(0, len(order), args.batch_size):
            positions = order[start : start + args.batch_size]
            ada = train_ada[positions].to(device)
            batch_codes = train_codes[positions].to(device)
            inputs, labels = inputs_from_codes(tk.vqvae, batch_codes, net)
            optimizer.zero_grad(set_to_none=True)
            drop = torch.rand(len(ada), device=device) < args.condition_dropout
            prefix_z, pad_mask = bridge(ada, dropout_mask=drop)
            logits = forward_with_soft_prefix(net, inputs, prefix_z, pad_mask)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            loss.backward()
            bridge_norm = math.sqrt(sum(float(p.grad.float().square().sum()) for p in bridge_trainable if p.grad is not None))
            ncm_norm = math.sqrt(sum(float(p.grad.float().square().sum()) for p in net_trainable if p.grad is not None))
            if not (math.isfinite(bridge_norm) and bridge_norm > 0 and math.isfinite(ncm_norm) and ncm_norm > 0):
                raise FloatingPointError(f"invalid gradients bridge={bridge_norm} ncm={ncm_norm}")
            if first_grad_norms is None:
                first_grad_norms = {"bridge": bridge_norm, "ncm": ncm_norm}
            torch.nn.utils.clip_grad_norm_(bridge_trainable + net_trainable, max_norm=1.0)
            optimizer.step()
            global_step += 1
            total_loss += float(loss.item()) * len(ada)
            seen += len(ada)
        epoch_loss = total_loss / seen
        print(f"epoch={epoch} train_loss={epoch_loss:.6f}", flush=True)
        run.log({"train/loss_epoch": epoch_loss, "train/epoch": epoch}, step=global_step)

        if epoch in eval_epochs:
            bridge.eval()
            net.eval()
            result = evaluate(
                net=net, tk=tk, bridge=bridge, val_ada_cpu=val_ada,
                val_codes_cpu=val_codes, targets=val_targets, groups=val_groups,
                mean_ada_cpu=mean_ada, frequency_text=frequency_text,
                train_ada_np=train_ada_np, val_ada_np=val_ada_np, seed=args.seed,
                device=device, batch_size=args.eval_batch_size,
            )
            result.update({"epoch": epoch, "global_step": global_step, "train_teacher_forced_loss": epoch_loss})
            (args.output_dir / f"eval_epoch_{epoch:03d}.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            score = (float(result["margin"]), float(result["strict_f1"]["matched"]), -epoch)
            if best is None or score > best[0]:
                best = (score, result, {k: v.detach().cpu() for k, v in bridge.state_dict().items()}, trainable_net_state(net))
                torch.save({"bridge": best[2], "net_trainable": best[3], "epoch": epoch, "result": result}, args.output_dir / "best.pt")
            print(
                f"validation epoch={epoch} matched={result['strict_f1']['matched']:.6f} "
                f"worst={result['worst_control']}:{result['worst_control_f1']:.6f} margin={result['margin']:.6f}",
                flush=True,
            )
            run.log({
                "validation/matched_strict_f1": result["strict_f1"]["matched"],
                "validation/worst_control_f1": result["worst_control_f1"],
                "validation/margin": result["margin"],
                "validation/positive_margin_groups": result["positive_margin_groups"],
            }, step=global_step)

    assert best is not None and first_grad_norms is not None
    selected = torch.load(args.output_dir / "best.pt", map_location=device, weights_only=False)
    bridge.load_state_dict(selected["bridge"], strict=True)
    load_trainable_net_state(net, selected["net_trainable"])
    bridge.eval(); net.eval()
    replay = evaluate(
        net=net, tk=tk, bridge=bridge, val_ada_cpu=val_ada, val_codes_cpu=val_codes,
        targets=val_targets, groups=val_groups, mean_ada_cpu=mean_ada,
        frequency_text=frequency_text, train_ada_np=train_ada_np, val_ada_np=val_ada_np,
        seed=args.seed, device=device, batch_size=args.eval_batch_size,
    )
    if replay["outputs"] != best[1]["outputs"]:
        raise AssertionError("selected checkpoint replay changed greedy outputs")
    result = best[1]
    point_signal = (
        float(result["strict_f1"]["matched"]) >= 0.05
        and float(result["margin"]) >= 0.02
        and int(result["positive_margin_groups"]) > int(result["group_count"]) / 2
    )
    summary = {
        "status": "INCOMPLETE",
        "pilot_outcome": "STAGE3_POINT_SIGNAL" if point_signal else "NO_STAGE3_POINT_SIGNAL",
        "evidence_label": "EXPLORATORY_DEVELOPMENT_IN_SAMPLE_TRAIN_PREDICTIONS",
        "stage": "3-pilot-adaptation", "adaptation_mode": args.mode,
        "epochs_completed": args.epochs, "global_steps_completed": global_step,
        "selected_epoch": int(result["epoch"]),
        "matched_strict_f1": float(result["strict_f1"]["matched"]),
        "worst_control": result["worst_control"], "worst_control_f1": float(result["worst_control_f1"]),
        "margin": float(result["margin"]), "positive_margin_groups": int(result["positive_margin_groups"]),
        "group_count": int(result["group_count"]), "first_grad_norms": first_grad_norms,
        "bridge_trainable_parameters": bridge_count, "ncm_trainable_parameters": ncm_count,
        "checkpoint_reload_identical": True, "no_exact_generation": True,
        "formal_stage3_pass": False,
        "formal_stage3_blocker": "recording-out-of-fold training predictions unavailable and adaptation pilot budget",
        "wandb_url": run.url, "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
    }
    (args.output_dir / "result.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "COMPLETED.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
    run.summary.update({f"result/{key}": value for key, value in summary.items() if isinstance(value, (str, int, float, bool))})
    run.finish()


if __name__ == "__main__":
    main()
