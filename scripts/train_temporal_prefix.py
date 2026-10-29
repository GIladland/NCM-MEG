#!/usr/bin/env python3
"""Stage-gated temporal-MEG soft-prefix training through a fixed epoch 50."""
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
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(path: Path, *, pending: bool = False) -> dict:
    manifest = json.loads(path.read_text())
    required = {
        "experiment_id", "stage", "campaign", "question", "baseline",
        "principal_change", "parents", "data", "controls", "primary_metric",
        "completion_gate", "optimizer", "seeds", "wandb", "artifact_root",
        "trainable_parameters", "frozen_parameters", "text_exposure_policy",
        "no_exact_generation", "test_lock_state", "prerequisites", "architecture",
    }
    if required - manifest.keys():
        raise ValueError(f"missing fields: {sorted(required - manifest.keys())}")
    if manifest["campaign"] != "temporal_meg_soft_prefix_epoch50_v1":
        raise ValueError("wrong campaign")
    if manifest["stage"] not in {"smoke", "capacity4", "capacity32", "full50"}:
        raise ValueError("wrong stage")
    if not manifest["no_exact_generation"] or manifest["test_lock_state"] != "LOCKED_UNAVAILABLE":
        raise ValueError("forbidden input or test route")
    if manifest["controls"] != [
        "matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"
    ]:
        raise ValueError("controls changed")
    if manifest["data"]["train_rows"] != 11315 or manifest["data"]["validation_rows"] != 400:
        raise ValueError("population changed")
    expected_architecture = {
        "active_prefix_tokens": 32, "prefix_len": 512, "prefix_dim": 384,
        "resampler_dim": 256, "resampler_layers": 2, "source_dim": 192,
        "positional_encoding": "sinusoidal relative position within the MEG window",
        "conditioning": "mask-aware temporal MEG tokens projected into NCM soft-prefix space; no cross-attention and no row-specific ADA prefix",
    }
    if manifest["architecture"] != expected_architecture:
        raise ValueError("architecture changed")
    stage = manifest["stage"]
    if stage == "smoke" and manifest["completion_gate"] != {"updates": 2, "early_stopping": False}:
        raise ValueError("smoke budget changed")
    if stage == "capacity4" and manifest["completion_gate"] != {"updates": 5000, "early_stopping": False}:
        raise ValueError("capacity4 budget changed")
    if stage == "capacity32" and manifest["completion_gate"] != {"updates": 10000, "early_stopping": False}:
        raise ValueError("capacity32 budget changed")
    if stage == "full50":
        expected = {
            "target_complete_epoch": 50, "target_update": 70750,
            "evaluation_epochs": list(range(1, 51)), "early_stopping": False,
        }
        if manifest["completion_gate"] != expected:
            raise ValueError("full duration changed")
        if manifest["scheduler_segments"] != [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]:
            raise ValueError("scheduler segments changed")
    optimizer = manifest["optimizer"]
    if (
        optimizer["conformer_learning_rate"] != 1e-4
        or optimizer["ncm_learning_rate"] != 1e-6
        or optimizer["conditioning_learning_rate"] != 3e-4
        or optimizer["batch_size"] != 8
        or optimizer["condition_dropout"] != 0.1
    ):
        raise ValueError("optimizer changed")
    local_resume = Path(manifest["artifact_root"]) / "resume.pt"
    for name, record in manifest["parents"].items():
        parent = Path(record["path"])
        if not parent.is_file():
            raise FileNotFoundError(f"missing parent {name}: {parent}")
        if name == "warm_snapshot" and local_resume.exists():
            continue
        if sha256(parent) != record["sha256"]:
            raise ValueError(f"parent changed: {name}")
    for record in manifest["prerequisites"].values():
        marker = Path(record["marker"])
        if not marker.exists():
            if pending:
                continue
            raise ValueError(f"missing prerequisite: {marker}")
        result = json.loads(marker.read_text())
        if result.get("status") not in record["allowed_status"]:
            raise ValueError(f"failed prerequisite: {marker}")
    selection = Path(manifest["data"]["selection_root"])
    ready = selection / "READY.json"
    if not ready.exists():
        if pending:
            return manifest
        raise ValueError("NCM-060 selection audit is missing")
    audit = json.loads(ready.read_text())
    for name, digest in audit["files"].items():
        if sha256(selection / name) != digest:
            raise ValueError(f"selection artifact changed: {name}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--segment-end-epoch", type=int)
    parser.add_argument("--pending", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    manifest = validate(args.manifest, pending=args.pending)
    if args.preflight_only:
        print(f"Temporal-prefix preflight passed {manifest['experiment_id']}", flush=True)
        return
    if args.pending:
        raise ValueError("pending preflight cannot train")
    if manifest["stage"] == "full50":
        if args.segment_end_epoch not in manifest["scheduler_segments"]:
            raise ValueError("unregistered segment endpoint")
    elif args.segment_end_epoch is not None:
        raise ValueError("segment endpoint is only valid for full50")

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from audit_legacy56_corpus import atomic_json
    from train_raw_meg_ncm_60k_dual_held import (
        RawRows, FixedOrderSampler, collate, contrastive, bootstrap_margin, slice_panel,
    )
    from train_capacity import (
        load_models, set_seed, make_token_ids, decode_codes, frequency_baseline, derangements,
    )
    from train_validation_pilot import encode_codes, inputs_from_codes
    from brainncm.soft_prefix import forward_with_soft_prefix, generate_with_soft_prefix
    from brainncm.temporal_memory import ConformerCapture
    from brainncm.temporal_prefix import TemporalMEGPrefix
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
        raise FileExistsError("completed run already exists")

    assets = Path(manifest["data"]["assets"])
    selection = Path(manifest["data"]["selection_root"])
    stage = manifest["stage"]
    index_name = "train_indices.npy" if stage == "full50" else "capacity32_indices.npy" if stage == "capacity32" else "capacity4_indices.npy"
    train = RawRows(assets, np.load(selection / index_name))
    if stage != "full50":
        source_train = train
        class CachedRows:
            def __init__(self): self.rows = [source_train[i] for i in range(len(source_train))]
            def __len__(self): return len(self.rows)
            def __getitem__(self, index): return self.rows[index]
            @property
            def sentences(self): return source_train.sentences
            @property
            def groups(self): return source_train.groups
        train = CachedRows()
    held = RawRows(assets, np.load(assets / "validation_indices.npy")) if stage == "full50" else None
    if held is not None:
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
    for parameter in net.parameters(): parameter.requires_grad_(True)
    for parameter in tokenizer.vqvae.parameters(): parameter.requires_grad_(False)
    encoder = ConformerBrainModel(
        in_channels=306, out_channels=1536, n_subjects=1, dropout=0.3,
        aggregation="attention", attention_heads=4, use_project_head=True,
        norm_type="batch", conformer_dim=192, conformer_layers=3,
        conformer_downsample=8, conformer_ff_mult=4, conformer_conv_kernel=31,
    ).to(device)
    encoder.load_state_dict(warm["conformer"])
    del warm, old_bridge
    prefixer = TemporalMEGPrefix().to(device)
    capture = ConformerCapture(encoder)
    groups = {
        "conformer": list(encoder.parameters()),
        "ncm": list(net.parameters()),
        "conditioning": list(prefixer.parameters()),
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
    components = {"conformer": encoder, "ncm": net, "prefixer": prefixer}
    run = wandb.init(
        project=manifest["wandb"]["project"], group=manifest["wandb"]["group"],
        name=manifest["wandb"]["run_name"], id=manifest["wandb"]["run_id"],
        resume="allow", config=manifest,
    )
    print("W&B: " + run.url, flush=True)

    train_codes = encode_codes(tokenizer.vqvae, make_token_ids(tokenizer.pre_tokenizer, train.sentences), device)
    held_codes = encode_codes(tokenizer.vqvae, make_token_ids(tokenizer.pre_tokenizer, held.sentences), device) if held is not None else None
    update = epoch = cursor = 0
    order, history, first_norms = [], [], None
    resume = root / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["manifest_sha256"] != manifest_hash or state["stage"] != stage:
            raise ValueError("resume lineage changed")
        for name, component in components.items(): component.load_state_dict(state["models"][name])
        optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"])
        update, epoch, cursor, order, history, first_norms = [state[name] for name in ("update", "epoch", "cursor", "order", "history", "first_norms")]
        random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"]); torch.cuda.set_rng_state_all(state["cuda_rng"])

    runtime_name = f"runtime_to_epoch_{args.segment_end_epoch:03d}.json" if stage == "full50" else "runtime.json"
    atomic_json(root / runtime_name, {
        "manifest_sha256": manifest_hash, "wandb_url": run.url,
        "trainable_parameters": counts, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(), "stage": stage, "start_epoch": epoch,
        "segment_end_epoch": args.segment_end_epoch,
    })

    def save() -> None:
        temporary = resume.with_suffix(".tmp.pt")
        torch.save({
            "manifest_sha256": manifest_hash, "stage": stage,
            "models": {name: component.state_dict() for name, component in components.items()},
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "update": update, "epoch": epoch, "cursor": cursor, "order": order,
            "history": history, "first_norms": first_norms,
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
        }, temporary)
        temporary.replace(resume)

    def encode(signals, lengths):
        subjects = torch.zeros(len(signals), dtype=torch.long, device=device)
        semantic = F.normalize(encoder(signals.to(device), subjects, functional=False, segments_length=lengths).float(), dim=-1)
        sequence, _pooled, mask = capture.take()
        return semantic, prefixer.resample(sequence, mask)

    @torch.no_grad()
    def predict(dataset, *, mean_only=False):
        for component in components.values(): component.eval()
        rows, total, count = [], None, 0
        loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4 if stage == "full50" else 0, collate_fn=collate)
        for signals, _labels, _ids, lengths in loader:
            _, active = encode(signals, lengths); active = active.cpu()
            if mean_only:
                total = active.sum(0) if total is None else total + active.sum(0); count += len(active)
            else:
                rows.append(active)
        return total[None] / count if mean_only else torch.cat(rows)

    @torch.no_grad()
    def generate(active, *, force_null=False):
        outputs = []
        for start in range(0, len(active), 16):
            conditioned = prefixer.condition(active[start:start + 16].to(device), force_null=force_null)
            prefix, prefix_mask = prefixer.pad(conditioned)
            outputs.extend(decode_codes(tokenizer, generate_with_soft_prefix(net, prefix, prefix_mask)))
        return outputs

    @torch.no_grad()
    def evaluate(dataset, codes, save_name: str) -> dict:
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
        try:
            active = predict(dataset); mean = predict(train, mean_only=True)
            circular, shuffled, permutation_mode = derangements(dataset.groups, 82)
            outputs = {
                "matched": generate(active), "circular": generate(active[circular]),
                "shuffled": generate(active[shuffled]), "absent": generate(active, force_null=True),
                "mean_prediction": generate(mean.expand_as(active)),
                "frequency_prior": [frequency_baseline(train.sentences)] * len(dataset),
            }
            metrics = {name: strict_content_overlap_metrics(rows, dataset.sentences) for name, rows in outputs.items()}
            scores = {name: value["f1"] for name, value in metrics.items()}
            hit_counts = {name: sum(row["f1"] > 0 for row in value["per_sample"]) for name, value in metrics.items()}
            worst = max((name for name in scores if name != "matched"), key=scores.get)
            validation_loss = 0.0
            for start in range(0, len(active), 16):
                batch = active[start:start + 16].to(device)
                inputs, labels = inputs_from_codes(tokenizer.vqvae, codes[start:start + 16].to(device), net)
                prefix, prefix_mask = prefixer.pad(prefixer.condition(batch))
                logits = forward_with_soft_prefix(net, inputs, prefix, prefix_mask)
                validation_loss += float(F.cross_entropy(logits.flatten(0, 1), labels.flatten())) * len(batch)
            result = {
                "epoch": epoch, "update": update, "mode": "temporal_prefix",
                "manifest_sha256": manifest_hash, "strict_f1": scores,
                "strict_precision": {name: value["precision"] for name, value in metrics.items()},
                "strict_recall": {name: value["recall"] for name, value in metrics.items()},
                "nonzero_content_rows": hit_counts,
                "nonzero_content_rates": {name: count / len(dataset) for name, count in hit_counts.items()},
                "margin": scores["matched"] - scores[worst], "worst_control": worst,
                "worst_control_f1": scores[worst], "outputs": outputs,
                "targets": dataset.sentences, "groups": dataset.groups.tolist(),
                "circular_index": circular.tolist(), "shuffled_index": shuffled.tolist(),
                "permutation_mode": permutation_mode,
                "validation_teacher_forced_loss": validation_loss / len(dataset),
                "secondary_metrics": secondary_metrics(outputs, dataset.sentences),
                "collapse_diagnostics": collapse_diagnostics(outputs),
                "evidence_label": "FITTED_CAPACITY" if dataset is train else "HISTORICALLY_EXPOSED_TEMPORAL_PREFIX_EPOCH50",
            }
            result["per_group"] = {}
            for group in sorted(set(dataset.groups)):
                indices = np.flatnonzero(dataset.groups == group)
                group_scores = {
                    name: strict_content_overlap_metrics(
                        [rows[int(i)] for i in indices], [dataset.sentences[int(i)] for i in indices]
                    )["f1"] for name, rows in outputs.items()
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
            if held is not None and "full400" in save_name:
                positions = np.asarray([
                    i for i, group in enumerate(dataset.groups)
                    if group.split(":")[2] == "Sherlock1" and group.split(":")[1] in {"11", "12"}
                ])
                atomic_json(root / save_name.replace("full400", "sessions11_12_94"), slice_panel(result, positions, 82))
            return result
        finally:
            random.setstate(rng[0]); np.random.set_state(rng[1])
            torch.set_rng_state(rng[2]); torch.cuda.set_rng_state_all(rng[3])

    budget = args.segment_end_epoch * math.ceil(len(train) / 8) if stage == "full50" else manifest["completion_gate"]["updates"]
    last = None
    while update < budget:
        if not order or cursor >= len(order):
            epoch += 1
            order = torch.randperm(len(train), generator=torch.Generator().manual_seed(82 + epoch)).tolist()
            cursor = 0
        loader = DataLoader(
            train, batch_size=8, sampler=FixedOrderSampler(order[cursor:]),
            num_workers=4 if stage == "full50" else 0, collate_fn=collate,
        )
        for signals, target, positions, lengths in loader:
            if update >= budget: break
            for component in components.values(): component.train()
            tokenizer.vqvae.eval(); optimizer.zero_grad(set_to_none=True)
            semantic, active = encode(signals, lengths)
            drop = torch.rand(len(signals), device=device) < 0.1
            prefix, prefix_mask = prefixer.pad(prefixer.condition(active, dropout_mask=drop))
            inputs, labels = inputs_from_codes(tokenizer.vqvae, train_codes[positions].to(device), net)
            if labels.shape[1] != 200: raise ValueError("all nine code levels must be supervised")
            logits = forward_with_soft_prefix(net, inputs, prefix, prefix_mask)
            code_loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
            target = target.to(device)
            cosine_loss = (1 - F.cosine_similarity(semantic, F.normalize(target, dim=-1))).mean()
            contrastive_loss = contrastive(semantic, target, 0.07)
            loss = code_loss + 3 * cosine_loss + 2 * contrastive_loss
            if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
            loss.backward()
            norms = {
                name: math.sqrt(sum(float(p.grad.float().square().sum()) for p in values if p.grad is not None))
                for name, values in groups.items()
            }
            if any(not math.isfinite(value) or value <= 0 for value in norms.values()):
                raise FloatingPointError(f"missing or invalid gradient: {norms}")
            first_norms = first_norms or norms
            torch.nn.utils.clip_grad_norm_([p for values in groups.values() for p in values], 1.0)
            optimizer.step(); scheduler.step(); update += 1; cursor += len(signals)
            if update % 50 == 0:
                run.log({"train/loss": float(loss), "train/code": float(code_loss), "train/epoch": epoch}, step=update)
            if update % 250 == 0:
                save(); print(f"{manifest['experiment_id']} temporal-prefix update={update}/{budget}", flush=True)
            if stage != "full50" and (update % 500 == 0 or update == budget):
                last = evaluate(train, train_codes, f"fitted_update_{update:06d}.json")
                history.append({"update": update, "matched": last["strict_f1"]["matched"], "margin": last["margin"]})
                save()
        if cursor >= len(order) and stage == "full50":
            last = evaluate(held, held_codes, f"held_full400_epoch_{epoch:03d}.json")
            history.append({
                "epoch": epoch, "update": update, "matched": last["strict_f1"]["matched"],
                "margin": last["margin"], "nonzero_content_rows": last["nonzero_content_rows"]["matched"],
            })
            save()
            run.log({
                "held400/matched_strict_f1": last["strict_f1"]["matched"],
                "held400/margin": last["margin"],
                "held400/nonzero_content_rows": last["nonzero_content_rows"]["matched"],
                "held400/nonzero_content_rate": last["nonzero_content_rates"]["matched"],
                "held400/epoch": epoch,
            }, step=update)

    save()
    if stage == "full50":
        if epoch != args.segment_end_epoch or update != budget or cursor != len(train):
            raise AssertionError("segment did not end at a complete registered epoch")
        if [row["epoch"] for row in history] != list(range(1, epoch + 1)):
            raise AssertionError("validation trajectory is incomplete")
        segment = {
            "experiment_id": manifest["experiment_id"], "status": "SEGMENT_COMPLETED",
            "epoch": epoch, "update": update, "manifest_sha256": manifest_hash,
            "resume_sha256": sha256(resume), "wandb_url": run.url,
        }
        atomic_json(root / f"SEGMENT_EPOCH_{epoch:03d}.json", segment)
        if epoch < 50:
            run.summary.update(segment); run.finish(); return
    if last is None:
        last = evaluate(held if held is not None else train, held_codes if held is not None else train_codes, "smoke_generation.json")
    before = last["outputs"]
    reloaded = torch.load(resume, map_location="cpu", weights_only=False)
    for name, component in components.items(): component.load_state_dict(reloaded["models"][name])
    replay = evaluate(held if held is not None else train, held_codes if held is not None else train_codes, "reload_replay.json")
    if replay["outputs"] != before:
        raise AssertionError("checkpoint free-generation replay changed")
    if stage == "smoke":
        status = "SMOKE_PASSED"
    elif stage == "full50":
        status = "COMPLETED_EXPLORATORY"
    else:
        gate = manifest["success_gate"]
        passed = last["strict_f1"]["matched"] >= gate["matched_strict_f1_min"] and last["margin"] >= gate["worst_control_margin_min"]
        status = "PASSED_FITTED" if passed else "COMPLETED_FAILED_GATE"
    summary = {
        "experiment_id": manifest["experiment_id"], "mode": "temporal_prefix",
        "status": status, "update": update, "epoch_cursor": epoch,
        "matched": last["strict_f1"]["matched"], "margin": last["margin"],
        "controls": last["strict_f1"],
        "nonzero_content_rows": last["nonzero_content_rows"]["matched"],
        "nonzero_content_rate": last["nonzero_content_rates"]["matched"],
        "first_grad_norms": first_norms, "checkpoint_reload_identical": True,
        "all_nine_levels": True, "no_exact_generation": True,
        "trainable_parameters": counts, "history": history,
        "manifest_sha256": manifest_hash, "resume_sha256": sha256(resume),
        "wandb_url": run.url, "formal_stage3_pass": False,
    }
    atomic_json(root / "result.json", summary); atomic_json(root / f"{status}.json", summary)
    run.summary.update(summary); run.finish()


if __name__ == "__main__":
    main()
