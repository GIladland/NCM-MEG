#!/usr/bin/env python3
"""Exact-state pooled bilateral-5s continuation from NCM-087 epoch 2 to 50."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor" / "ncm")]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(manifest_path: Path, *, hash_large_parent: bool = True) -> dict:
    manifest = json.loads(manifest_path.read_text())
    required = {
        "experiment_id", "stage", "campaign", "question", "baseline",
        "principal_change", "parents", "data", "controls", "primary_metric",
        "completion_gate", "optimizer", "seeds", "wandb", "artifact_root",
        "trainable_parameters", "frozen_parameters", "text_exposure_policy",
        "no_exact_generation", "test_lock_state", "prerequisites",
        "architecture", "scheduler_segments",
    }
    if required - manifest.keys():
        raise ValueError(f"missing fields: {sorted(required - manifest.keys())}")
    if manifest["campaign"] != "pooled_bilateral5s_epoch50_recovery_v1":
        raise ValueError("wrong campaign")
    if manifest["stage"] != "3-pooled-bilateral5s-continuation":
        raise ValueError("wrong stage")
    if not manifest["no_exact_generation"] or manifest["test_lock_state"] != "LOCKED_UNAVAILABLE":
        raise ValueError("forbidden generation input or test route")
    if manifest["controls"] != [
        "matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"
    ]:
        raise ValueError("controls changed")
    if manifest["data"]["train_rows"] != 11315 or manifest["data"]["validation_rows"] != 400:
        raise ValueError("population changed")
    expected_architecture = {
        "memory_tokens": 32, "memory_dim": 256, "memory_layers": 2,
        "source_dim": 192, "generator_dim": 768,
        "cross_attention_blocks": [2, 5, 8, 11], "gate_init": 0.01,
        "memory_dropout": 0.0,
        "conditioning": "MEG memory only; shared learned null prefix; no row-specific ADA prefix",
    }
    if manifest["architecture"] != expected_architecture:
        raise ValueError("architecture changed")
    expected_gate = {
        "start_complete_epoch": 2, "start_update": 2830,
        "target_complete_epoch": 50, "target_update": 70750,
        "evaluation_epochs": list(range(3, 51)), "early_stopping": False,
    }
    if manifest["completion_gate"] != expected_gate:
        raise ValueError("duration gate changed")
    expected_segments = [5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47, 50]
    if manifest["scheduler_segments"] != expected_segments:
        raise ValueError("scheduler segments changed")
    optimizer = manifest["optimizer"]
    if (
        optimizer["conformer_learning_rate"] != 1e-4
        or optimizer["ncm_learning_rate"] != 1e-6
        or optimizer["conditioning_learning_rate"] != 3e-4
        or optimizer["num_workers"] != 4
        or optimizer["batch_size"] != 8
        or optimizer["condition_dropout"] != 0.1
    ):
        raise ValueError("optimizer changed")
    for name, record in manifest["parents"].items():
        path = Path(record["path"])
        if not path.is_file():
            raise FileNotFoundError(f"missing parent {name}: {path}")
        if name == "ncm087_resume" and not hash_large_parent:
            continue
        if sha256(path) != record["sha256"]:
            raise ValueError(f"parent changed: {name}")
    result = json.loads(Path(manifest["prerequisites"]["ncm087_result"]).read_text())
    if result.get("status") != "COMPLETED_EXPLORATORY" or result.get("epoch_cursor") != 2 or result.get("update") != 2830:
        raise ValueError("NCM-087 endpoint prerequisite failed")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--segment-end-epoch", type=int)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--skip-large-parent-hash", action="store_true")
    args = parser.parse_args()
    manifest = validate(args.manifest, hash_large_parent=not args.skip_large_parent_hash)
    if args.preflight_only:
        print(f"Pooled bilateral-5s epoch-50 preflight passed {manifest['experiment_id']}", flush=True)
        return
    if args.segment_end_epoch not in manifest["scheduler_segments"]:
        raise ValueError("unregistered segment endpoint")

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from audit_legacy56_corpus import atomic_json
    from train_raw_meg_ncm_60k_dual_held import (
        RawRows, FixedOrderSampler, collate, contrastive, bootstrap_margin, slice_panel,
    )
    from train_capacity import load_models, set_seed, make_token_ids, decode_codes, frequency_baseline, derangements
    from train_validation_pilot import encode_codes, inputs_from_codes
    from brainncm.soft_prefix import forward_with_soft_prefix, generate_with_soft_prefix
    from brainncm.temporal_memory import ConformerCapture, MEGMemory, install_cross_attention, use_memory
    from brainncm.strict_content_words import strict_content_overlap_metrics
    from brainncm.generation_diagnostics import secondary_metrics
    from brainncm.collapse_diagnostics import collapse_diagnostics

    sys.path[:0] = [manifest["environment"]["meg2sem_root"], manifest["environment"]["elf_scripts"]]
    from brainmagick.brain_model import ConformerBrainModel
    import wandb

    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(4)
    set_seed(int(manifest["seeds"]["parameter_seed"]))
    manifest_hash = sha256(args.manifest)
    root = Path(manifest["artifact_root"])
    root.mkdir(parents=True, exist_ok=True)
    if (root / "result.json").exists():
        raise FileExistsError("completed endpoint already exists")

    assets = Path(manifest["data"]["assets"])
    selection = Path(manifest["data"]["selection_root"])
    train = RawRows(assets, np.load(selection / "train_indices.npy"))
    held = RawRows(assets, np.load(assets / "validation_indices.npy"))
    if len(train) != 11315 or len(held) != 400 or set(train.indices) & set(held.indices) or set(train.groups) & set(held.groups):
        raise ValueError("split leak or population change")
    if set(held.groups) != {"0:11:Sherlock1:2", "0:12:Sherlock1:2", "0:6:Sherlock8:1"}:
        raise ValueError("validation recordings changed")

    _, tokenizer, net, old_bridge = load_models(Path(manifest["environment"]["xsum_dir"]), device)
    warm = torch.load(manifest["parents"]["warm_snapshot"]["path"], map_location="cpu", weights_only=False)
    if warm["manifest_sha256"] != manifest["warm_start"]["source_manifest_sha256"] or warm["update"] != 19810:
        raise ValueError("warm-start lineage changed")
    old_vq = torch.load(manifest["parents"]["ncm034_epoch20"]["path"], map_location="cpu", weights_only=False)
    tokenizer.vqvae.load_state_dict(old_vq["models"]["vqvae"])
    del old_vq
    net.load_state_dict(warm["ncm"])
    old_bridge.load_state_dict(warm["bridge"])
    for parameter in net.parameters():
        parameter.requires_grad_(True)
    for parameter in tokenizer.vqvae.parameters():
        parameter.requires_grad_(False)
    encoder = ConformerBrainModel(
        in_channels=306, out_channels=1536, n_subjects=1, dropout=0.3,
        aggregation="attention", attention_heads=4, use_project_head=True,
        norm_type="batch", conformer_dim=192, conformer_layers=3,
        conformer_downsample=8, conformer_ff_mult=4, conformer_conv_kernel=31,
    ).to(device)
    encoder.load_state_dict(warm["conformer"])
    del warm
    base_parameters = list(net.parameters())
    memory = MEGMemory(old_bridge.null_tokens).to(device)
    del old_bridge
    wrappers = install_cross_attention(net)
    capture = ConformerCapture(encoder)
    groups = {
        "conformer": list(encoder.parameters()),
        "ncm": base_parameters,
        "conditioning": list(memory.parameters()) + [p for wrapper in wrappers for p in wrapper.adapter_parameters()],
    }
    if len({id(p) for values in groups.values() for p in values}) != sum(map(len, groups.values())):
        raise ValueError("optimizer parameter overlap")
    counts = {name: sum(p.numel() for p in values) for name, values in groups.items()}
    optimizer = torch.optim.AdamW(
        [{"params": values, "lr": manifest["optimizer"][name + "_learning_rate"]} for name, values in groups.items()],
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(step, 60000) / 60000)),
    )
    components = {"conformer": encoder, "ncm": net, "memory": memory}

    resume = root / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["manifest_sha256"] != manifest_hash:
            raise ValueError("continuation resume lineage changed")
    else:
        state = torch.load(manifest["parents"]["ncm087_resume"]["path"], map_location="cpu", weights_only=False)
        if state.get("manifest_sha256") != manifest["parents"]["ncm087_manifest"]["sha256"]:
            raise ValueError("NCM-087 checkpoint manifest binding changed")
        if state.get("mode") != "pooled" or state.get("epoch") != 2 or state.get("update") != 2830:
            raise ValueError("NCM-087 checkpoint is not the registered epoch-2 endpoint")
        if state.get("cursor") != len(train) or len(state.get("order", [])) != len(train):
            raise ValueError("NCM-087 endpoint is not at a complete epoch boundary")

    for name, component in components.items():
        component.load_state_dict(state["models"][name])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    update, epoch, cursor, order, history, first_norms = [
        state[name] for name in ("update", "epoch", "cursor", "order", "history", "first_norms")
    ]
    saved_rng = (
        state["python_rng"], state["numpy_rng"], state["torch_rng"], state["cuda_rng"]
    )
    if [row["epoch"] for row in history] != list(range(1, epoch + 1)):
        raise ValueError("validation history is not contiguous")

    def save() -> None:
        temporary = resume.with_suffix(".tmp.pt")
        torch.save({
            "manifest_sha256": manifest_hash, "mode": "pooled",
            "models": {name: component.state_dict() for name, component in components.items()},
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "update": update, "epoch": epoch, "cursor": cursor, "order": order,
            "history": history, "first_norms": first_norms,
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            "parent_ncm087_resume_sha256": manifest["parents"]["ncm087_resume"]["sha256"],
        }, temporary)
        temporary.replace(resume)

    run = wandb.init(
        project=manifest["wandb"]["project"], group=manifest["wandb"]["group"],
        name=manifest["wandb"]["run_name"], id=manifest["wandb"]["run_id"],
        resume="allow", config=manifest,
    )
    print("W&B: " + run.url, flush=True)
    atomic_json(root / f"runtime_epoch_{epoch:03d}_to_{args.segment_end_epoch:03d}.json", {
        "manifest_sha256": manifest_hash, "wandb_url": run.url,
        "trainable_parameters": counts, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(), "mode": "pooled",
        "start_epoch": epoch, "segment_end_epoch": args.segment_end_epoch,
    })

    train_codes = encode_codes(tokenizer.vqvae, make_token_ids(tokenizer.pre_tokenizer, train.sentences), device)
    held_codes = encode_codes(tokenizer.vqvae, make_token_ids(tokenizer.pre_tokenizer, held.sentences), device)
    random.setstate(saved_rng[0])
    np.random.set_state(saved_rng[1])
    torch.set_rng_state(saved_rng[2])
    torch.cuda.set_rng_state_all(saved_rng[3])
    if not resume.exists():
        save()
    del state, saved_rng

    def encode(signals, lengths):
        subjects = torch.zeros(len(signals), dtype=torch.long, device=device)
        semantic = F.normalize(encoder(signals.to(device), subjects, functional=False, segments_length=lengths).float(), dim=-1)
        sequence, pooled, mask = capture.take()
        return semantic, memory(sequence, pooled, mask, "pooled")

    @torch.no_grad()
    def predict(dataset, *, mean_only=False):
        for component in components.values():
            component.eval()
        rows, total, count = [], None, 0
        loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4, collate_fn=collate)
        for signals, _labels, _ids, lengths in loader:
            _, values = encode(signals, lengths)
            values = values.cpu()
            if mean_only:
                total = values.sum(0) if total is None else total + values.sum(0)
                count += len(values)
            else:
                rows.append(values)
        return total[None] / count if mean_only else torch.cat(rows)

    @torch.no_grad()
    def generate(values, *, force_null=False):
        outputs = []
        for start in range(0, len(values), 16):
            batch = memory.condition(values[start:start + 16].to(device), force_null=force_null)
            prefix, prefix_mask = memory.prefix(len(batch), net.prefix_len)
            with use_memory(wrappers, batch):
                codes = generate_with_soft_prefix(net, prefix, prefix_mask)
            outputs.extend(decode_codes(tokenizer, codes))
        return outputs

    @torch.no_grad()
    def evaluate(save_name: str) -> dict:
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
        try:
            values = predict(held)
            mean = predict(train, mean_only=True)
            circular, shuffled, permutation_mode = derangements(held.groups, 82)
            outputs = {
                "matched": generate(values), "circular": generate(values[circular]),
                "shuffled": generate(values[shuffled]), "absent": generate(values, force_null=True),
                "mean_prediction": generate(mean.expand_as(values)),
                "frequency_prior": [frequency_baseline(train.sentences)] * len(held),
            }
            metrics = {name: strict_content_overlap_metrics(rows, held.sentences) for name, rows in outputs.items()}
            scores = {name: value["f1"] for name, value in metrics.items()}
            worst = max((name for name in scores if name != "matched"), key=scores.get)
            validation_loss = 0.0
            for start in range(0, len(values), 16):
                batch = values[start:start + 16].to(device)
                inputs, labels = inputs_from_codes(tokenizer.vqvae, held_codes[start:start + 16].to(device), net)
                prefix, prefix_mask = memory.prefix(len(batch), net.prefix_len)
                with use_memory(wrappers, batch):
                    logits = forward_with_soft_prefix(net, inputs, prefix, prefix_mask)
                validation_loss += float(F.cross_entropy(logits.flatten(0, 1), labels.flatten())) * len(batch)
            result = {
                "epoch": epoch, "update": update, "mode": "pooled",
                "manifest_sha256": manifest_hash, "strict_f1": scores,
                "strict_precision": {name: value["precision"] for name, value in metrics.items()},
                "strict_recall": {name: value["recall"] for name, value in metrics.items()},
                "margin": scores["matched"] - scores[worst], "worst_control": worst,
                "worst_control_f1": scores[worst], "outputs": outputs,
                "targets": held.sentences, "groups": held.groups.tolist(),
                "circular_index": circular.tolist(), "shuffled_index": shuffled.tolist(),
                "permutation_mode": permutation_mode,
                "validation_teacher_forced_loss": validation_loss / len(held),
                "secondary_metrics": secondary_metrics(outputs, held.sentences),
                "collapse_diagnostics": collapse_diagnostics(outputs),
                "evidence_label": "HISTORICALLY_EXPOSED_POOLED_BILATERAL5S_EPOCH50_CONTINUATION",
            }
            result["per_group"] = {}
            for group in sorted(set(held.groups)):
                indices = np.flatnonzero(held.groups == group)
                group_scores = {
                    name: strict_content_overlap_metrics(
                        [rows[int(i)] for i in indices], [held.sentences[int(i)] for i in indices]
                    )["f1"]
                    for name, rows in outputs.items()
                }
                group_worst = max((name for name in group_scores if name != "matched"), key=group_scores.get)
                result["per_group"][group] = {
                    "rows": len(indices), "strict_f1": group_scores,
                    "worst_control": group_worst,
                    "margin": group_scores["matched"] - group_scores[group_worst],
                }
            result["group_count"] = len(result["per_group"])
            result["positive_margin_groups"] = sum(row["margin"] > 0 for row in result["per_group"].values())
            result["bootstrap"] = bootstrap_margin(result, 82)
            atomic_json(root / save_name, result)
            if "full400" in save_name:
                positions = np.asarray([
                    i for i, group in enumerate(held.groups)
                    if group.split(":")[2] == "Sherlock1" and group.split(":")[1] in {"11", "12"}
                ])
                atomic_json(root / save_name.replace("full400", "sessions11_12_94"), slice_panel(result, positions, 82))
            return result
        finally:
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            torch.set_rng_state(rng[2])
            torch.cuda.set_rng_state_all(rng[3])

    last = None
    target_update = args.segment_end_epoch * math.ceil(len(train) / 8)
    while update < target_update:
        if not order or cursor >= len(order):
            epoch += 1
            order = torch.randperm(len(train), generator=torch.Generator().manual_seed(82 + epoch)).tolist()
            cursor = 0
        loader = DataLoader(
            train, batch_size=8, sampler=FixedOrderSampler(order[cursor:]),
            num_workers=4, collate_fn=collate,
        )
        for signals, target, positions, lengths in loader:
            for component in components.values():
                component.train()
            tokenizer.vqvae.eval()
            optimizer.zero_grad(set_to_none=True)
            semantic, values = encode(signals, lengths)
            drop = torch.rand(len(signals), device=device) < 0.1
            values = memory.condition(values, dropout_mask=drop)
            prefix, prefix_mask = memory.prefix(len(values), net.prefix_len)
            inputs, labels = inputs_from_codes(tokenizer.vqvae, train_codes[positions].to(device), net)
            if labels.shape[1] != 200:
                raise ValueError("all nine code levels must be supervised")
            with use_memory(wrappers, values):
                logits = forward_with_soft_prefix(net, inputs, prefix, prefix_mask)
            code_loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
            target = target.to(device)
            cosine_loss = (1 - F.cosine_similarity(semantic, F.normalize(target, dim=-1))).mean()
            contrastive_loss = contrastive(semantic, target, 0.07)
            loss = code_loss + 3 * cosine_loss + 2 * contrastive_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            loss.backward()
            norms = {
                name: math.sqrt(sum(float(p.grad.float().square().sum()) for p in values if p.grad is not None))
                for name, values in groups.items()
            }
            adapter_norms = [
                math.sqrt(sum(float(p.grad.float().square().sum()) for p in wrapper.adapter_parameters() if p.grad is not None))
                for wrapper in wrappers
            ]
            if any(not math.isfinite(value) or value <= 0 for value in [*norms.values(), *adapter_norms]):
                raise FloatingPointError("missing or invalid gradient")
            torch.nn.utils.clip_grad_norm_([p for values in groups.values() for p in values], 1.0)
            optimizer.step()
            scheduler.step()
            update += 1
            cursor += len(signals)
            if update % 50 == 0:
                run.log({"train/loss": float(loss), "train/code": float(code_loss), "train/epoch": epoch}, step=update)
            if update % 250 == 0:
                save()
                print(f"{manifest['experiment_id']} pooled-bilateral5s update={update}/70750", flush=True)
        if cursor >= len(order):
            last = evaluate(f"held_full400_epoch_{epoch:03d}.json")
            history.append({"epoch": epoch, "update": update, "matched": last["strict_f1"]["matched"], "margin": last["margin"]})
            save()
            run.log({"held/matched": last["strict_f1"]["matched"], "held/margin": last["margin"]}, step=update)

    if epoch != args.segment_end_epoch or update != target_update or cursor != len(train):
        raise AssertionError("segment did not stop at a complete registered epoch")
    if [row["epoch"] for row in history] != list(range(1, epoch + 1)):
        raise AssertionError("validation trajectory is incomplete")
    segment = {
        "experiment_id": manifest["experiment_id"], "status": "SEGMENT_COMPLETED",
        "epoch": epoch, "update": update, "manifest_sha256": manifest_hash,
        "resume_sha256": sha256(resume), "wandb_url": run.url,
    }
    atomic_json(root / f"SEGMENT_EPOCH_{epoch:03d}.json", segment)
    if epoch < 50:
        run.summary.update(segment)
        run.finish()
        return

    if last is None:
        last = json.loads((root / "held_full400_epoch_050.json").read_text())
    before = last["outputs"]
    reloaded = torch.load(resume, map_location="cpu", weights_only=False)
    for name, component in components.items():
        component.load_state_dict(reloaded["models"][name])
    replay = evaluate("reload_replay.json")
    if replay["outputs"] != before:
        raise AssertionError("checkpoint free-generation replay changed")
    summary = {
        "experiment_id": manifest["experiment_id"], "mode": "pooled",
        "status": "COMPLETED_EXPLORATORY", "update": update, "epoch_cursor": epoch,
        "complete_additional_epochs": 48, "matched": last["strict_f1"]["matched"],
        "margin": last["margin"], "controls": last["strict_f1"],
        "checkpoint_reload_identical": True, "all_nine_levels": True,
        "no_exact_generation": True, "trainable_parameters": counts,
        "history": history, "manifest_sha256": manifest_hash,
        "resume_sha256": sha256(resume), "wandb_url": run.url,
        "formal_stage3_pass": False,
    }
    atomic_json(root / "result.json", summary)
    atomic_json(root / "COMPLETED_EXPLORATORY.json", summary)
    run.summary.update(summary)
    run.finish()


if __name__ == "__main__":
    main()
