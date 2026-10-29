#!/usr/bin/env python3
"""Train and evaluate a predicted-ADA soft prefix on fixed capacity rows."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor" / "ncm"))

from brainncm.soft_prefix import (  # noqa: E402
    ADASoftPrefix,
    forward_with_soft_prefix,
    generate_with_soft_prefix,
    teacher_forced_inputs,
)
from brainncm.strict_content_words import (  # noqa: E402
    strict_content_overlap_metrics,
    strict_content_tokens,
)
from models.next_concept import NextConceptTransformer  # noqa: E402
from tokenization.vqvae_tokenizer import VQVAETokenizer  # noqa: E402


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predicted-pack", type=Path, required=True)
    parser.add_argument("--stage0-dir", type=Path, required=True)
    parser.add_argument("--xsum-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("1", "2a", "2b"), required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--condition-dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=82)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_token_ids(tokenizer, sentences: list[str], length: int = 48) -> torch.Tensor:
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id
    rows = []
    for sentence in sentences:
        ids = tokenizer.encode(sentence)
        if len(ids) + 1 > length:
            raise ValueError(f"capacity sentence exceeds {length} tokens: {sentence!r}")
        row = ids + [eos]
        rows.append(row + [pad] * (length - len(row)))
    return torch.tensor(rows, dtype=torch.long)


def derangements(groups: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, str]:
    n = len(groups)
    circular = np.arange(n, dtype=np.int64)
    valid_within = True
    for group in sorted(set(groups.tolist())):
        selected = np.flatnonzero(groups == group)
        if len(selected) < 2:
            valid_within = False
            break
        circular[selected] = np.roll(selected, 1)
    mode = "within_recording"
    if not valid_within:
        circular = np.roll(np.arange(n, dtype=np.int64), 1)
        mode = "global_capacity_only"
    rng = np.random.default_rng(seed)
    if valid_within:
        shuffled = np.arange(n, dtype=np.int64)
        for group in sorted(set(groups.tolist())):
            selected = np.flatnonzero(groups == group)
            for _ in range(10000):
                proposal = rng.permutation(selected)
                if np.all(proposal != selected):
                    shuffled[selected] = proposal
                    break
            else:
                raise RuntimeError(f"failed to derange group {group}")
    else:
        for _ in range(10000):
            shuffled = rng.permutation(n)
            if np.all(shuffled != np.arange(n)):
                break
        else:
            raise RuntimeError("failed to construct global capacity derangement")
    return circular, shuffled, mode


def decode_codes(tk, codes: torch.Tensor) -> list[str]:
    _, z_levels = tk.vqvae.vq.idx_to_zhats(codes, return_zlevels=True)
    ids = tk.vqvae.decoder(z_levels[-1]).argmax(dim=-1).tolist()
    eos, pad = tk.pre_tokenizer.eos_token_id, tk.pre_tokenizer.pad_token_id
    outputs = []
    for row in ids:
        if eos in row:
            row = row[: row.index(eos)]
        outputs.append(tk.pre_tokenizer.decode([value for value in row if value not in (eos, pad)], skip_special_tokens=True))
    return outputs


def frequency_baseline(all_train_sentences: list[str]) -> str:
    frequency: Counter[str] = Counter()
    lengths = []
    for sentence in all_train_sentences:
        words = strict_content_tokens(sentence)
        frequency.update(words)
        lengths.append(len(words))
    budget = max(1, int(np.median(lengths)))
    return " ".join(word for word, _ in frequency.most_common(budget))


@torch.no_grad()
def evaluate(
    *,
    net,
    tk,
    bridge,
    ada: torch.Tensor,
    targets: list[str],
    groups: np.ndarray,
    mean_ada: torch.Tensor,
    frequency_text: str,
    seed: int,
) -> dict[str, object]:
    circular, shuffled, permutation_mode = derangements(groups, seed)
    controls = {
        "matched": (ada, False),
        "circular": (ada[circular], False),
        "shuffled": (ada[shuffled], False),
        "absent": (ada, True),
        "mean_prediction": (mean_ada.expand_as(ada), False),
    }
    outputs: dict[str, list[str]] = {}
    metrics: dict[str, dict[str, object]] = {}
    for name, (condition, force_null) in controls.items():
        prefix_z, pad_mask = bridge(condition, force_null=force_null)
        outputs[name] = decode_codes(tk, generate_with_soft_prefix(net, prefix_z, pad_mask))
        metrics[name] = strict_content_overlap_metrics(outputs[name], targets)
    outputs["frequency_prior"] = [frequency_text] * len(targets)
    metrics["frequency_prior"] = strict_content_overlap_metrics(outputs["frequency_prior"], targets)
    control_names = ["circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
    worst_name = max(control_names, key=lambda name: float(metrics[name]["f1"]))
    matched = float(metrics["matched"]["f1"])
    worst = float(metrics[worst_name]["f1"])
    return {
        "strict_f1": {name: float(value["f1"]) for name, value in metrics.items()},
        "strict_precision": {name: float(value["precision"]) for name, value in metrics.items()},
        "strict_recall": {name: float(value["recall"]) for name, value in metrics.items()},
        "worst_control": worst_name,
        "worst_control_f1": worst,
        "margin": matched - worst,
        "outputs": outputs,
        "targets": targets,
        "groups": groups.tolist(),
        "permutation_mode": permutation_mode,
        "circular_index": circular.tolist(),
        "shuffled_index": shuffled.tolist(),
    }


def load_models(xsum_dir: Path, device: torch.device):
    config = OmegaConf.load(xsum_dir / "config.yaml")
    config.tokenizer.vqvae.checkpoint_path = str(xsum_dir / "tokenizer.pt")
    config.tokenizer.pre_tokenizer.model_id = str(xsum_dir / "gpt2")
    tk = VQVAETokenizer.from_config(config.tokenizer)
    tk.vqvae = tk.vqvae.to(device).eval()
    net = NextConceptTransformer(vqvae_local=tk.vqvae, config=config.model).to(device)
    state = torch.load(xsum_dir / "generator.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(state["model"], strict=True)
    net.eval()
    for module in (tk.vqvae, net):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    bridge = ADASoftPrefix(prefix_len=int(config.model.prefix_len)).to(device)
    return config, tk, net, bridge


def main() -> None:
    args = arguments()
    if args.updates <= 0:
        raise ValueError("updates must be positive")
    manifest = json.loads(args.manifest.read_text())
    if manifest["stage"] != args.stage:
        raise ValueError("manifest stage and CLI stage disagree")
    expected_updates = {"1": 2, "2a": 5000, "2b": 10000}[args.stage]
    if args.updates != expected_updates:
        raise ValueError(f"stage {args.stage} requires exactly {expected_updates} updates")
    resume_path = args.output_dir / "resume.pt"
    if args.output_dir.exists() and not args.resume:
        raise FileExistsError(f"refusing to reuse {args.output_dir}")
    if args.resume and not resume_path.is_file():
        raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    import wandb

    wandb_run = wandb.init(
        project=manifest["wandb"]["project"],
        group=manifest["wandb"]["group"],
        name=manifest["wandb"]["run_name"],
        id=manifest["wandb"]["run_id"],
        resume="allow",
        config=manifest,
    )
    print(f"W&B: {wandb_run.url}", flush=True)

    selection_name = "capacity4_source_rows.npy" if args.stage in ("1", "2a") else "capacity32_source_rows.npy"
    selected_source_rows = np.asarray(np.load(args.stage0_dir / selection_name), dtype=np.int64)
    with np.load(args.predicted_pack, allow_pickle=False) as pack:
        all_ada = np.asarray(pack["input_embeddings"], dtype=np.float32)
        all_rows = np.asarray(pack["source_row"], dtype=np.int64)
        all_sentences = np.asarray(pack["sentence"], dtype=str)
        all_groups = np.asarray(pack["group"], dtype=str)
        all_split = np.asarray(pack["split"], dtype=str)
    lookup = {int(row): i for i, row in enumerate(all_rows)}
    positions = np.asarray([lookup[int(row)] for row in selected_source_rows], dtype=np.int64)
    if not np.all(all_split[positions] == "train"):
        raise ValueError("capacity selection contains a non-training row")
    targets = all_sentences[positions].tolist()
    groups = all_groups[positions]
    train_mask = all_split == "train"
    mean_ada_np = all_ada[train_mask].mean(axis=0, keepdims=True)
    frequency_text = frequency_baseline(all_sentences[train_mask].tolist())

    config, tk, net, bridge = load_models(args.xsum_dir, device)
    ada = torch.as_tensor(all_ada[positions], device=device)
    mean_ada = torch.as_tensor(mean_ada_np, device=device)
    token_ids = make_token_ids(tk.pre_tokenizer, targets).to(device)
    ncm_inputs, labels = teacher_forced_inputs(tk.vqvae, token_ids, net)
    if labels.shape[1] != sum(tk.vqvae.vq.levels):
        raise AssertionError("not all nine code levels are present in the labels")
    if ncm_inputs.shape[1] != labels.shape[1]:
        raise AssertionError("all-level inputs and labels disagree")

    optimizer = torch.optim.AdamW(bridge.parameters(), lr=args.learning_rate, weight_decay=0.01)
    eval_updates = {1, 2, 10, 50, 100, 250, 500, 1000, 2000, 3000, 4000, args.updates}
    eval_updates = {value for value in eval_updates if value <= args.updates}
    best = None
    first_grad_norm = None
    history = []
    start_update = 1
    if args.resume:
        saved = torch.load(resume_path, map_location=device, weights_only=False)
        bridge.load_state_dict(saved["bridge"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        best = (tuple(saved["best_score"]), saved["best_result"])
        first_grad_norm = float(saved["first_grad_norm"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        np.random.set_state(saved["numpy_rng"])
        random.setstate(saved["python_rng"])
        start_update = int(saved["update"]) + 1
        print(f"resuming exactly after update {start_update - 1}", flush=True)
    for update in range(start_update, args.updates + 1):
        bridge.train()
        optimizer.zero_grad(set_to_none=True)
        drop = torch.rand(len(ada), device=device) < args.condition_dropout
        prefix_z, pad_mask = bridge(ada, dropout_mask=drop)
        logits = forward_with_soft_prefix(net, ncm_inputs, prefix_z, pad_mask)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at update {update}")
        loss.backward()
        grad_sq = sum(
            float(parameter.grad.float().square().sum().item())
            for parameter in bridge.parameters()
            if parameter.grad is not None
        )
        grad_norm = math.sqrt(grad_sq)
        if not math.isfinite(grad_norm) or grad_norm <= 0:
            raise FloatingPointError(f"invalid bridge gradient at update {update}: {grad_norm}")
        if first_grad_norm is None:
            first_grad_norm = grad_norm
        optimizer.step()
        wandb.log({"train/loss": float(loss.item()), "train/grad_norm": grad_norm}, step=update)

        if update in eval_updates:
            bridge.eval()
            result = evaluate(
                net=net,
                tk=tk,
                bridge=bridge,
                ada=ada,
                targets=targets,
                groups=groups,
                mean_ada=mean_ada,
                frequency_text=frequency_text,
                seed=args.seed,
            )
            result.update({"update": update, "teacher_forced_loss": float(loss.item())})
            history.append(result)
            (args.output_dir / f"eval_update_{update:06d}.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
            score = (float(result["margin"]), float(result["strict_f1"]["matched"]), -update)
            if best is None or score > best[0]:
                best = (score, result)
                torch.save(
                    {"bridge": bridge.state_dict(), "update": update, "result": result},
                    args.output_dir / "best.pt",
                )
            wandb.log(
                {
                    "eval/matched_strict_f1": result["strict_f1"]["matched"],
                    "eval/worst_control_f1": result["worst_control_f1"],
                    "eval/margin": result["margin"],
                },
                step=update,
            )
            print(
                f"update={update} loss={loss.item():.6f} "
                f"matched={result['strict_f1']['matched']:.6f} "
                f"worst={result['worst_control']}:{result['worst_control_f1']:.6f} "
                f"margin={result['margin']:.6f}",
                flush=True,
            )
            torch.save(
                {
                    "bridge": bridge.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "update": update,
                    "best_score": best[0],
                    "best_result": best[1],
                    "first_grad_norm": first_grad_norm,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "numpy_rng": np.random.get_state(),
                    "python_rng": random.getstate(),
                },
                resume_path,
            )

    torch.save(
        {
            "bridge": bridge.state_dict(),
            "optimizer": optimizer.state_dict(),
            "update": args.updates,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        },
        args.output_dir / "last.pt",
    )
    assert best is not None
    best_result = best[1]
    selected = torch.load(args.output_dir / "best.pt", map_location=device, weights_only=False)
    bridge.load_state_dict(selected["bridge"], strict=True)
    bridge.eval()
    replay = evaluate(
        net=net,
        tk=tk,
        bridge=bridge,
        ada=ada,
        targets=targets,
        groups=groups,
        mean_ada=mean_ada,
        frequency_text=frequency_text,
        seed=args.seed,
    )
    if replay["outputs"] != best_result["outputs"]:
        raise AssertionError("checkpoint reload did not reproduce greedy outputs")

    if args.stage == "1":
        passed = first_grad_norm is not None and first_grad_norm > 0 and len(replay["outputs"]) == 6
        status = "SMOKE_PASSED" if passed else "INVALID"
    else:
        threshold = (0.80, 0.50) if args.stage == "2a" else (0.50, 0.25)
        passed = float(best_result["strict_f1"]["matched"]) >= threshold[0] and float(best_result["margin"]) >= threshold[1]
        status = "PASSED_FITTED" if passed else "COMPLETED_FAILED_GATE"
    summary = {
        "status": status,
        "stage": args.stage,
        "updates_completed": args.updates,
        "selected_update": int(best_result["update"]),
        "first_grad_norm": first_grad_norm,
        "matched_strict_f1": float(best_result["strict_f1"]["matched"]),
        "worst_control": best_result["worst_control"],
        "worst_control_f1": float(best_result["worst_control_f1"]),
        "margin": float(best_result["margin"]),
        "checkpoint_reload_identical": True,
        "all_nine_levels": list(tk.vqvae.vq.levels),
        "no_exact_generation": True,
        "evidence_label": "TRAIN_SANITY_FITTED" if args.stage != "1" else "TECHNICAL_SMOKE",
        "wandb_url": wandb_run.url,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
    }
    (args.output_dir / "result.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    marker = "PASSED.json" if passed else "FAILED_GATE.json"
    (args.output_dir / marker).write_text(json.dumps(summary, sort_keys=True) + "\n")
    wandb.summary.update({f"result/{key}": value for key, value in summary.items() if isinstance(value, (str, int, float, bool))})
    wandb.finish()
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

