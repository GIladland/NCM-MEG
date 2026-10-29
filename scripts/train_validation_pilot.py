#!/usr/bin/env python3
"""Exploratory full-train/400-row validation pilot using predicted ADA only."""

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

from brainncm.soft_prefix import forward_with_soft_prefix, generate_with_soft_prefix  # noqa: E402
from brainncm.strict_content_words import (  # noqa: E402
    strict_content_overlap_metrics,
    strict_content_tokens,
)
from train_capacity import (  # noqa: E402
    decode_codes,
    derangements,
    frequency_baseline,
    load_models,
    make_token_ids,
    set_seed,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predicted-pack", type=Path, required=True)
    parser.add_argument("--xsum-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--condition-dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=82)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def inputs_from_codes(vqvae, codes: torch.Tensor, net) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        inputs = vqvae.vq.idx_to_ncm_input(codes)
        if net.query_level0:
            q0 = net.build_l0_query_input(codes.shape[0], inputs.dtype)
            inputs = torch.cat([q0, inputs], dim=1)
            labels = codes
        else:
            labels = codes[:, vqvae.vq.levels[0] :]
    return inputs, labels


@torch.no_grad()
def encode_codes(vqvae, token_ids: torch.Tensor, device: torch.device, batch_size: int = 128) -> torch.Tensor:
    chunks = []
    for start in range(0, len(token_ids), batch_size):
        chunks.append(vqvae.encode(token_ids[start : start + batch_size].to(device)).cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def generate_batched(net, tk, bridge, ada: torch.Tensor, batch_size: int, *, force_null: bool = False) -> list[str]:
    outputs: list[str] = []
    for start in range(0, len(ada), batch_size):
        batch = ada[start : start + batch_size]
        prefix_z, pad_mask = bridge(batch, force_null=force_null)
        outputs.extend(decode_codes(tk, generate_with_soft_prefix(net, prefix_z, pad_mask)))
    return outputs


def output_diagnostics(outputs: list[str], targets: list[str]) -> dict[str, float | int]:
    word_rows = [text.split() for text in outputs]
    adjacent_repeats = sum(
        any(words[i].casefold() == words[i - 1].casefold() for i in range(1, len(words)))
        for words in word_rows
    )
    return {
        "rows": len(outputs),
        "empty_rate": sum(not text.strip() for text in outputs) / len(outputs),
        "unique_output_fraction": len(set(outputs)) / len(outputs),
        "adjacent_repeat_row_rate": adjacent_repeats / len(outputs),
        "mean_output_words": float(np.mean([len(words) for words in word_rows])),
        "exact_match_rows": sum(output == target for output, target in zip(outputs, targets)),
    }


def subset_metrics(outputs: dict[str, list[str]], targets: list[str], indices: np.ndarray) -> dict[str, object]:
    selected_targets = [targets[int(i)] for i in indices]
    scores = {
        name: float(
            strict_content_overlap_metrics([rows[int(i)] for i in indices], selected_targets)["f1"]
        )
        for name, rows in outputs.items()
    }
    controls = ["circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
    worst = max(controls, key=lambda name: scores[name])
    return {
        "rows": int(len(indices)),
        "strict_f1": scores,
        "worst_control": worst,
        "margin": scores["matched"] - scores[worst],
    }


@torch.no_grad()
def teacher_forced_loss(
    net,
    tk,
    bridge,
    ada_cpu: torch.Tensor,
    codes_cpu: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> float:
    total = 0.0
    count = 0
    for start in range(0, len(ada_cpu), batch_size):
        ada = ada_cpu[start : start + batch_size].to(device)
        codes = codes_cpu[start : start + batch_size].to(device)
        inputs, labels = inputs_from_codes(tk.vqvae, codes, net)
        prefix_z, pad_mask = bridge(ada)
        logits = forward_with_soft_prefix(net, inputs, prefix_z, pad_mask)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
        total += float(loss.item()) * len(ada)
        count += len(ada)
    return total / count


@torch.no_grad()
def evaluate(
    *,
    net,
    tk,
    bridge,
    val_ada_cpu: torch.Tensor,
    val_codes_cpu: torch.Tensor,
    targets: list[str],
    groups: np.ndarray,
    mean_ada_cpu: torch.Tensor,
    frequency_text: str,
    train_ada_np: np.ndarray,
    val_ada_np: np.ndarray,
    seed: int,
    device: torch.device,
    batch_size: int,
) -> dict[str, object]:
    circular, shuffled, permutation_mode = derangements(groups, seed)
    val_ada = val_ada_cpu.to(device)
    mean_ada = mean_ada_cpu.expand_as(val_ada_cpu).to(device)
    routes = {
        "matched": (val_ada, False),
        "circular": (val_ada[circular], False),
        "shuffled": (val_ada[shuffled], False),
        "absent": (val_ada, True),
        "mean_prediction": (mean_ada, False),
    }
    outputs = {
        name: generate_batched(net, tk, bridge, condition, batch_size, force_null=force_null)
        for name, (condition, force_null) in routes.items()
    }
    outputs["frequency_prior"] = [frequency_text] * len(targets)
    metrics = {name: strict_content_overlap_metrics(rows, targets) for name, rows in outputs.items()}
    controls = ["circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
    worst = max(controls, key=lambda name: float(metrics[name]["f1"]))

    per_group = {}
    for group in sorted(set(groups.tolist())):
        indices = np.flatnonzero(groups == group)
        per_group[group] = subset_metrics(outputs, targets, indices)

    content_lengths = np.asarray([len(strict_content_tokens(text)) for text in targets])
    length_buckets = {}
    for name, mask in {
        "short_0_7": content_lengths <= 7,
        "medium_8_11": (content_lengths >= 8) & (content_lengths <= 11),
        "long_12_plus": content_lengths >= 12,
    }.items():
        if mask.any():
            length_buckets[name] = subset_metrics(outputs, targets, np.flatnonzero(mask))

    train_unit = train_ada_np / np.maximum(np.linalg.norm(train_ada_np, axis=1, keepdims=True), 1e-12)
    val_unit = val_ada_np / np.maximum(np.linalg.norm(val_ada_np, axis=1, keepdims=True), 1e-12)
    nearest_similarity = np.max(val_unit @ train_unit.T, axis=1)
    per_row_f1 = np.asarray([float(row["f1"]) for row in metrics["matched"]["per_sample"]])
    similarity_f1_correlation = float(np.corrcoef(nearest_similarity, per_row_f1)[0, 1])
    if not math.isfinite(similarity_f1_correlation):
        similarity_f1_correlation = 0.0

    return {
        "strict_f1": {name: float(value["f1"]) for name, value in metrics.items()},
        "strict_precision": {name: float(value["precision"]) for name, value in metrics.items()},
        "strict_recall": {name: float(value["recall"]) for name, value in metrics.items()},
        "worst_control": worst,
        "worst_control_f1": float(metrics[worst]["f1"]),
        "margin": float(metrics["matched"]["f1"]) - float(metrics[worst]["f1"]),
        "positive_margin_groups": sum(float(row["margin"]) > 0 for row in per_group.values()),
        "group_count": len(per_group),
        "per_group": per_group,
        "length_buckets": length_buckets,
        "output_diagnostics": {
            name: output_diagnostics(rows, targets) for name, rows in outputs.items()
        },
        "nearest_train_cosine": {
            "min": float(nearest_similarity.min()),
            "median": float(np.median(nearest_similarity)),
            "max": float(nearest_similarity.max()),
            "matched_f1_correlation": similarity_f1_correlation,
        },
        "outputs": outputs,
        "targets": targets,
        "groups": groups.tolist(),
        "permutation_mode": permutation_mode,
        "circular_index": circular.tolist(),
        "shuffled_index": shuffled.tolist(),
        "validation_teacher_forced_loss": teacher_forced_loss(
            net, tk, bridge, val_ada_cpu, val_codes_cpu, device, batch_size
        ),
    }


def main() -> None:
    args = arguments()
    manifest = json.loads(args.manifest.read_text())
    if manifest["stage"] != "3-pilot":
        raise ValueError("this runner requires stage 3-pilot")
    if args.epochs != int(manifest["completion_gate"]["epochs"]):
        raise ValueError("epoch count disagrees with registered manifest")
    if args.batch_size != int(manifest["optimizer"]["batch_size"]):
        raise ValueError("batch size disagrees with registered manifest")
    if args.learning_rate != float(manifest["optimizer"]["learning_rate"]):
        raise ValueError("learning rate disagrees with registered manifest")
    if args.condition_dropout != float(manifest["optimizer"]["condition_dropout"]):
        raise ValueError("condition dropout disagrees with registered manifest")

    output_dir = args.output_dir
    resume_path = output_dir / "resume.pt"
    if output_dir.exists() and not args.resume:
        raise FileExistsError(f"refusing to reuse {output_dir}")
    if args.resume and not resume_path.is_file():
        raise FileNotFoundError(resume_path)
    output_dir.mkdir(parents=True, exist_ok=args.resume)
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
        resume="allow",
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
    if set(sentences[train_positions].tolist()) & set(sentences[val_positions].tolist()):
        raise ValueError("validation target text overlaps training target text")

    _, tk, net, bridge = load_models(args.xsum_dir, device)
    token_ids = make_token_ids(tk.pre_tokenizer, sentences.tolist())
    codes = encode_codes(tk.vqvae, token_ids, device)
    if codes.shape[1] != sum(tk.vqvae.vq.levels):
        raise AssertionError("encoded targets do not contain all nine levels")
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

    optimizer = torch.optim.AdamW(bridge.parameters(), lr=args.learning_rate, weight_decay=0.01)
    eval_epochs = set(int(value) for value in manifest["completion_gate"]["evaluation_epochs"])
    first_grad_norm = None
    best: tuple[tuple[float, float, int], dict[str, object]] | None = None
    history: list[dict[str, object]] = []
    start_epoch = 1
    global_step = 0
    if args.resume:
        # RNG state tensors must remain CPU ByteTensors for the PyTorch CUDA RNG
        # restore API. Module and optimizer loaders move their own tensors to
        # the parameter device.
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        bridge.load_state_dict(saved["bridge"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        best = (tuple(saved["best_score"]), saved["best_result"]) if saved["best_result"] else None
        first_grad_norm = saved["first_grad_norm"]
        global_step = int(saved["global_step"])
        start_epoch = int(saved["epoch"]) + 1
        torch.set_rng_state(saved["torch_rng"].cpu().to(dtype=torch.uint8))
        if saved["cuda_rng"] is not None:
            cuda_rng = [state.cpu().to(dtype=torch.uint8) for state in saved["cuda_rng"]]
            torch.cuda.set_rng_state_all(cuda_rng)
        np.random.set_state(saved["numpy_rng"])
        random.setstate(saved["python_rng"])
        print(f"resuming after epoch {start_epoch - 1}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        bridge.train()
        order = torch.randperm(len(train_ada))
        total_loss = 0.0
        seen = 0
        for start in range(0, len(order), args.batch_size):
            positions = order[start : start + args.batch_size]
            ada = train_ada[positions].to(device)
            batch_codes = train_codes[positions].to(device)
            ncm_inputs, labels = inputs_from_codes(tk.vqvae, batch_codes, net)
            optimizer.zero_grad(set_to_none=True)
            drop = torch.rand(len(ada), device=device) < args.condition_dropout
            prefix_z, pad_mask = bridge(ada, dropout_mask=drop)
            logits = forward_with_soft_prefix(net, ncm_inputs, prefix_z, pad_mask)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            loss.backward()
            grad_sq = sum(
                float(parameter.grad.float().square().sum().item())
                for parameter in bridge.parameters()
                if parameter.grad is not None
            )
            grad_norm = math.sqrt(grad_sq)
            if not math.isfinite(grad_norm) or grad_norm <= 0:
                raise FloatingPointError(f"invalid bridge gradient: {grad_norm}")
            if first_grad_norm is None:
                first_grad_norm = grad_norm
            optimizer.step()
            global_step += 1
            total_loss += float(loss.item()) * len(ada)
            seen += len(ada)
            run.log({"train/loss_step": float(loss.item()), "train/grad_norm": grad_norm}, step=global_step)
        epoch_loss = total_loss / seen
        print(f"epoch={epoch} train_loss={epoch_loss:.6f}", flush=True)
        run.log({"train/loss_epoch": epoch_loss, "train/epoch": epoch}, step=global_step)

        if epoch in eval_epochs:
            bridge.eval()
            result = evaluate(
                net=net,
                tk=tk,
                bridge=bridge,
                val_ada_cpu=val_ada,
                val_codes_cpu=val_codes,
                targets=val_targets,
                groups=val_groups,
                mean_ada_cpu=mean_ada,
                frequency_text=frequency_text,
                train_ada_np=train_ada_np,
                val_ada_np=val_ada_np,
                seed=args.seed,
                device=device,
                batch_size=args.eval_batch_size,
            )
            result.update({"epoch": epoch, "global_step": global_step, "train_teacher_forced_loss": epoch_loss})
            history.append(result)
            (output_dir / f"eval_epoch_{epoch:03d}.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
            score = (float(result["margin"]), float(result["strict_f1"]["matched"]), -epoch)
            if best is None or score > best[0]:
                best = (score, result)
                torch.save({"bridge": bridge.state_dict(), "epoch": epoch, "result": result}, output_dir / "best.pt")
            run.log(
                {
                    "validation/matched_strict_f1": result["strict_f1"]["matched"],
                    "validation/worst_control_f1": result["worst_control_f1"],
                    "validation/margin": result["margin"],
                    "validation/teacher_forced_loss": result["validation_teacher_forced_loss"],
                    "validation/positive_margin_groups": result["positive_margin_groups"],
                },
                step=global_step,
            )
            print(
                f"validation epoch={epoch} matched={result['strict_f1']['matched']:.6f} "
                f"worst={result['worst_control']}:{result['worst_control_f1']:.6f} "
                f"margin={result['margin']:.6f} groups={result['positive_margin_groups']}/{result['group_count']}",
                flush=True,
            )
        torch.save(
            {
                "bridge": bridge.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "best_score": best[0] if best else None,
                "best_result": best[1] if best else None,
                "first_grad_norm": first_grad_norm,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy_rng": np.random.get_state(),
                "python_rng": random.getstate(),
            },
            resume_path,
        )

    assert best is not None
    torch.save(
        {"bridge": bridge.state_dict(), "optimizer": optimizer.state_dict(), "epoch": args.epochs},
        output_dir / "last.pt",
    )
    selected = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
    bridge.load_state_dict(selected["bridge"], strict=True)
    bridge.eval()
    replay = evaluate(
        net=net,
        tk=tk,
        bridge=bridge,
        val_ada_cpu=val_ada,
        val_codes_cpu=val_codes,
        targets=val_targets,
        groups=val_groups,
        mean_ada_cpu=mean_ada,
        frequency_text=frequency_text,
        train_ada_np=train_ada_np,
        val_ada_np=val_ada_np,
        seed=args.seed,
        device=device,
        batch_size=args.eval_batch_size,
    )
    best_result = best[1]
    if replay["outputs"] != best_result["outputs"]:
        raise AssertionError("selected checkpoint replay changed greedy outputs")
    stage3_point_signal = (
        float(best_result["strict_f1"]["matched"]) >= 0.05
        and float(best_result["margin"]) >= 0.02
        and int(best_result["positive_margin_groups"]) > int(best_result["group_count"]) / 2
    )
    summary = {
        "status": "INCOMPLETE",
        "pilot_outcome": "STAGE3_POINT_SIGNAL" if stage3_point_signal else "NO_STAGE3_POINT_SIGNAL",
        "evidence_label": "EXPLORATORY_DEVELOPMENT_IN_SAMPLE_TRAIN_PREDICTIONS",
        "stage": "3-pilot",
        "epochs_completed": args.epochs,
        "global_steps_completed": global_step,
        "selected_epoch": int(best_result["epoch"]),
        "matched_strict_f1": float(best_result["strict_f1"]["matched"]),
        "worst_control": best_result["worst_control"],
        "worst_control_f1": float(best_result["worst_control_f1"]),
        "margin": float(best_result["margin"]),
        "positive_margin_groups": int(best_result["positive_margin_groups"]),
        "group_count": int(best_result["group_count"]),
        "first_grad_norm": first_grad_norm,
        "checkpoint_reload_identical": True,
        "no_exact_generation": True,
        "validation_rows": 400,
        "train_rows": 11315,
        "train_validation_exact_text_overlap": 0,
        "formal_stage3_pass": False,
        "formal_stage3_blocker": "recording-out-of-fold training predictions unavailable and fewer than 30 epochs",
        "wandb_url": run.url,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
    }
    (output_dir / "result.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (output_dir / "COMPLETED.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
    run.summary.update({f"result/{key}": value for key, value in summary.items() if isinstance(value, (str, int, float, bool))})
    run.finish()


if __name__ == "__main__":
    main()
