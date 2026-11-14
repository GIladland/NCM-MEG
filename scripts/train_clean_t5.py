#!/usr/bin/env python3
"""Fresh raw-MEG -> predicted semantic vector -> continuous-prefix T5 control."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from audit_legacy56_corpus import atomic_json
from brainncm.checkpoint_io import atomic_checkpoint
from brainncm.collapse_diagnostics import collapse_diagnostics
from brainncm.content_word_auxiliary import ContentWordHead, balanced_presence_loss, word_targets
from brainncm.generation_diagnostics import secondary_metrics
from brainncm.strict_content_words import strict_content_overlap_metrics
from brainncm.t5_collapse import raw_and_normalized_sentence_concentration
from brainncm.t5_prefix import ADAT5Prefix
from brainncm.wandb_validation_contract import define_run_metrics, validation_epoch_row
from train_capacity import derangements, frequency_baseline, set_seed
from train_dataset_indicator import (
    FixedOrderSampler,
    RawRows,
    bootstrap_margin,
    collate,
    contrastive,
    predict_dataset,
    sha256,
    slice_panel,
)
from train_validation_pilot import output_diagnostics, subset_metrics
from validate_clean_t5 import validate


STAGES = {
    "1-clean-t5-smoke": "capacity4",
    "2a-clean-t5-capacity4": "capacity4",
    "2b-clean-t5-capacity32": "capacity32",
    "3-clean-t5-fixed60k": "train",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--stage0-dir", type=Path, required=True)
    parser.add_argument("--t5-dir", type=Path, required=True)
    parser.add_argument("--meg2sem-root", type=Path, required=True)
    parser.add_argument("--elf-scripts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--segment-end-update", type=int)
    args = parser.parse_args()
    sys.path[:0] = [str(args.meg2sem_root), str(args.elf_scripts)]

    from brainmagick.brain_model import ConformerBrainModel
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    from transformers.modeling_outputs import BaseModelOutput

    manifest = validate(args.manifest)
    stage = manifest["stage"]
    if stage not in STAGES:
        raise ValueError(f"unknown clean T5 stage: {stage}")
    stage0 = json.loads((args.stage0_dir / "READY.json").read_text())
    if stage0.get("status") != "PASSED":
        raise RuntimeError("NCM-188 audit is not PASSED")
    prerequisite = manifest["runtime_prerequisite"]
    marker = Path(prerequisite["marker"])
    if not marker.is_file() or json.loads(marker.read_text()).get("status") not in prerequisite["allowed_status"]:
        raise RuntimeError(f"unpassed prerequisite: {marker}")
    if args.output_dir.exists() and not args.resume:
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    if (args.output_dir / "result.json").exists():
        raise FileExistsError("scientific endpoint already exists")

    seed = int(manifest["seeds"]["parameter_seed"])
    set_seed(seed)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda")
    selection = STAGES[stage]
    indices = np.asarray(np.load(args.stage0_dir / f"{selection}_indices.npy"), dtype=np.int64)
    held_indices = np.asarray(np.load(args.assets_dir / "validation_indices.npy"), dtype=np.int64)
    train = RawRows(args.assets_dir, indices)
    held = RawRows(args.assets_dir, held_indices) if stage.startswith("3-") else None
    held94_positions = np.asarray([], dtype=np.int64)
    if held is not None:
        held_groups = np.asarray(held.groups, dtype=str)
        held94_positions = np.asarray([
            i for i, group in enumerate(held_groups)
            if group.split(":")[2] == "Sherlock1" and group.split(":")[1] in {"11", "12"}
        ], dtype=np.int64)
        expected = {"0:11:Sherlock1:2": 55, "0:12:Sherlock1:2": 39, "0:6:Sherlock8:1": 306}
        observed = {group: int(np.sum(held_groups == group)) for group in sorted(set(held_groups.tolist()))}
        if len(held) != 400 or len(held94_positions) != 94 or observed != expected:
            raise ValueError({"held": len(held), "held94": len(held94_positions), "groups": observed})

    tokenizer = AutoTokenizer.from_pretrained(args.t5_dir, local_files_only=True)
    t5 = T5ForConditionalGeneration.from_pretrained(args.t5_dir, local_files_only=True).to(device)
    if int(t5.config.d_model) != int(manifest["model"]["model_dim"]):
        raise ValueError("T5 width changed")
    bridge = ADAT5Prefix(
        prefix_tokens=int(manifest["model"]["prefix_tokens"]),
        model_dim=int(t5.config.d_model),
    ).to(device)
    conformer = ConformerBrainModel(
        in_channels=306, out_channels=1536, n_subjects=1, dropout=.3,
        aggregation="attention", attention_heads=4, use_project_head=True,
        norm_type="batch", conformer_dim=192, conformer_layers=3,
        conformer_downsample=8, conformer_ff_mult=4, conformer_conv_kernel=31,
    ).to(device)
    vocabulary_record = json.loads(Path(manifest["data"]["vocabulary_path"]).read_text())
    vocabulary = vocabulary_record["words"]
    content_targets = word_targets(train.sentences, vocabulary)
    content_head = ContentWordHead(len(vocabulary), width=int(t5.config.d_model)).to(device)

    encoded = tokenizer(train.sentences, padding=True, truncation=False,
                        add_special_tokens=True, return_tensors="pt")
    maximum_target = int(encoded["attention_mask"].sum(dim=1).max())
    if maximum_target > int(manifest["model"]["maximum_target_tokens"]):
        raise ValueError(f"target length {maximum_target} exceeds registered maximum")
    train_tokens = encoded["input_ids"]
    train_attention = encoded["attention_mask"]
    frequency_text = frequency_baseline(train.sentences)

    modules = {"conformer": conformer, "bridge": bridge, "t5": t5, "content_head": content_head}
    parameters = {name: list(module.parameters()) for name, module in modules.items()}
    counts = {name: sum(p.numel() for p in values if p.requires_grad) for name, values in parameters.items()}
    if any(value <= 0 for value in counts.values()):
        raise ValueError(f"empty trainable group: {counts}")
    flat_parameters = [p for values in parameters.values() for p in values if p.requires_grad]
    if len({id(p) for p in flat_parameters}) != len(flat_parameters):
        raise ValueError("overlapping optimizer parameter groups")
    optimizer = torch.optim.AdamW([
        {"params": parameters["conformer"], "lr": float(manifest["optimizer"]["conformer_learning_rate"])},
        {"params": parameters["bridge"], "lr": float(manifest["optimizer"]["bridge_learning_rate"])},
        {"params": parameters["t5"], "lr": float(manifest["optimizer"]["t5_learning_rate"])},
        {"params": parameters["content_head"], "lr": float(manifest["optimizer"]["bridge_learning_rate"])},
    ], weight_decay=float(manifest["optimizer"]["weight_decay"]))
    total_updates = int(manifest["completion_gate"]["optimizer_updates"])
    segment_end = int(args.segment_end_update or total_updates)
    if not 0 < segment_end <= total_updates:
        raise ValueError("segment endpoint outside registered update budget")
    if not stage.startswith("3-") and segment_end != total_updates:
        raise ValueError("gates cannot be scheduler-segmented")
    minimum_lr = float(manifest["optimizer"]["minimum_lr_ratio"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: minimum_lr + (1 - minimum_lr) * .5 *
        (1 + math.cos(math.pi * min(step, total_updates) / total_updates)),
    )
    manifest_hash = sha256(args.manifest)

    run = None
    if manifest["wandb"]["entry_role"] != "disabled":
        import wandb
        run = wandb.init(
            project=manifest["wandb"]["project"], entity=manifest["wandb"]["entity"],
            group=manifest["wandb"]["group"], name=manifest["wandb"]["run_name"],
            id=manifest["wandb"]["run_id"], resume="allow",
            config={"experiment_key": manifest["wandb"]["experiment_key"],
                    "schema": manifest["wandb"]["schema"], "seed": seed},
        )
        define_run_metrics(run)
        run.define_metric("train/*", step_metric="optimizer_update")
        print("W&B: " + run.url, flush=True)
    atomic_json(args.output_dir / "runtime.json", {
        "manifest_sha256": manifest_hash,
        "wandb_url": run.url if run else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(device),
        "trainable_parameters": counts,
        "maximum_target_tokens_observed": maximum_target,
        "teacher_forced_labels_are_generation_inputs": False,
    })

    update = epoch = cursor = 0
    order: list[int] = []
    history: list[dict[str, object]] = []
    held_history: list[dict[str, object]] = []
    first_norms = None
    lexical_grad_seen = False
    resume_path = args.output_dir / "resume.pt"

    if args.resume:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state["manifest_sha256"] != manifest_hash:
            raise ValueError("resume lineage mismatch")
        for name, module in modules.items():
            module.load_state_dict(state["models"][name], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        update, epoch, cursor, order = (state[k] for k in ("update", "epoch", "cursor", "order"))
        history, held_history = state["history"], state["held_history"]
        first_norms, lexical_grad_seen = state["first_norms"], state["lexical_grad_seen"]
        if state["word_vocabulary"] != vocabulary:
            raise ValueError("vocabulary lineage mismatch")
        random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"]); torch.cuda.set_rng_state_all(state["cuda_rng"])

    if stage.startswith("3-") and segment_end > 5000:
        previous = segment_end - 5000
        segment_marker = args.output_dir / f"SEGMENT_{previous:06d}.json"
        if not args.resume or not segment_marker.is_file():
            raise ValueError("missing previous exact-state segment")
        record = json.loads(segment_marker.read_text())
        if record["manifest_sha256"] != manifest_hash or record["updates_completed"] != previous:
            raise ValueError("segment lineage mismatch")

    def checkpoint() -> None:
        atomic_checkpoint({
            "manifest_sha256": manifest_hash,
            "models": {name: module.state_dict() for name, module in modules.items()},
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "update": update, "epoch": epoch, "cursor": cursor, "order": order,
            "history": history, "held_history": held_history, "first_norms": first_norms,
            "lexical_grad_seen": lexical_grad_seen, "word_vocabulary": vocabulary,
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
        }, resume_path)

    def labels_for(positions: torch.Tensor) -> torch.Tensor:
        labels = train_tokens[positions].to(device)
        valid = train_attention[positions].to(device).bool()
        return labels.masked_fill(~valid, -100)

    @torch.no_grad()
    def generate(values: torch.Tensor, *, force_null: bool = False) -> list[str]:
        bridge.eval(); t5.eval()
        outputs: list[str] = []
        batch_size = int(manifest["optimizer"]["eval_batch_size"])
        for start in range(0, len(values), batch_size):
            batch = values[start:start + batch_size].to(device)
            prefix, mask = bridge(batch, force_null=force_null)
            encoded_prefix = t5.encoder(inputs_embeds=prefix, attention_mask=mask, return_dict=True)
            token_ids = t5.generate(
                encoder_outputs=BaseModelOutput(last_hidden_state=encoded_prefix.last_hidden_state),
                attention_mask=mask, do_sample=False, num_beams=1,
                max_new_tokens=int(manifest["model"]["maximum_generation_tokens"]),
            )
            outputs.extend(tokenizer.batch_decode(token_ids, skip_special_tokens=True))
        return [text.strip() for text in outputs]

    @torch.no_grad()
    def score_panel(predictions: torch.Tensor, dataset: RawRows, train_mean: torch.Tensor) -> dict[str, object]:
        circular, shuffled, permutation_mode = derangements(
            np.asarray(dataset.groups, dtype=str), int(manifest["seeds"]["permutation_seed"]),
        )
        routes = {
            "matched": (predictions, False),
            "circular": (predictions[circular], False),
            "shuffled": (predictions[shuffled], False),
            "absent": (predictions, True),
            "mean_prediction": (train_mean.expand_as(predictions), False),
        }
        outputs = {name: generate(values, force_null=null) for name, (values, null) in routes.items()}
        outputs["frequency_prior"] = [frequency_text] * len(dataset)
        targets = dataset.sentences
        metrics = {name: strict_content_overlap_metrics(rows, targets) for name, rows in outputs.items()}
        controls = ["circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
        strongest = max(controls, key=lambda name: float(metrics[name]["f1"]))
        selected_groups = np.asarray(dataset.groups, dtype=str)
        per_group = {
            group: subset_metrics(outputs, targets, np.flatnonzero(selected_groups == group))
            for group in sorted(set(selected_groups.tolist()))
        }
        result = {
            "rows": len(dataset), "targets": targets, "groups": selected_groups.tolist(),
            "outputs": outputs,
            "strict_f1": {name: float(value["f1"]) for name, value in metrics.items()},
            "strict_precision": {name: float(value["precision"]) for name, value in metrics.items()},
            "strict_recall": {name: float(value["recall"]) for name, value in metrics.items()},
            "worst_control": strongest, "worst_control_f1": float(metrics[strongest]["f1"]),
            "margin": float(metrics["matched"]["f1"]) - float(metrics[strongest]["f1"]),
            "per_group": per_group,
            "positive_margin_groups": sum(float(value["margin"]) > 0 for value in per_group.values()),
            "group_count": len(per_group), "permutation_mode": permutation_mode,
            "circular_index": circular.tolist(), "shuffled_index": shuffled.tolist(),
            "output_diagnostics": {name: output_diagnostics(rows, targets) for name, rows in outputs.items()},
            "collapse_diagnostics": collapse_diagnostics(outputs),
            "whole_sentence_concentration": raw_and_normalized_sentence_concentration(outputs),
            "secondary_metrics": secondary_metrics(outputs, targets),
        }
        return result

    def evaluate_fitted(filename: str) -> dict[str, object]:
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
        modes = {name: module.training for name, module in modules.items()}
        try:
            for module in modules.values(): module.eval()
            predictions = predict_dataset(conformer, train, device, int(manifest["optimizer"]["eval_batch_size"]), workers)
            result = score_panel(predictions, train, predictions.mean(0, keepdim=True))
            result.update({"update": update, "epoch": epoch, "manifest_sha256": manifest_hash,
                           "evidence_label": "FITTED_CAPACITY_OR_TECHNICAL_SMOKE"})
            atomic_json(args.output_dir / filename, result)
            return result
        finally:
            for name, module in modules.items(): module.train(modes[name])
            random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2].cpu())
            torch.cuda.set_rng_state_all([value.cpu() for value in rng[3]])

    def score_held(*, endpoint: bool) -> dict[str, object]:
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
        modes = {name: module.training for name, module in modules.items()}
        try:
            for module in modules.values(): module.eval()
            train_predictions = predict_dataset(conformer, train, device, int(manifest["optimizer"]["eval_batch_size"]), workers)
            held_predictions = predict_dataset(conformer, held, device, int(manifest["optimizer"]["eval_batch_size"]), workers)
            full = score_panel(held_predictions, held, train_predictions.mean(0, keepdim=True))
            full["bootstrap"] = bootstrap_margin(full, int(manifest["seeds"]["bootstrap_seed"]))
            full.update({"update": update, "epoch": epoch, "manifest_sha256": manifest_hash,
                         "evidence_label": manifest["evidence_label"],
                         "panel": "full_historical_development_400",
                         "selection_role": "diagnostic_only_never_selects_or_stops",
                         "fixed_60k_endpoint": endpoint})
            subset94 = slice_panel(full, held94_positions, int(manifest["seeds"]["bootstrap_seed"]))
            subset94["whole_sentence_concentration"] = raw_and_normalized_sentence_concentration(subset94["outputs"])
            subset94.update({"update": update, "epoch": epoch, "manifest_sha256": manifest_hash,
                             "evidence_label": manifest["evidence_label"],
                             "panel": "sherlock1_sessions11_12_exact_94_subset_of_full_400",
                             "selection_role": "diagnostic_only_never_selects_or_stops",
                             "fixed_60k_endpoint": endpoint})
            full_name = "held_full_400.json" if endpoint else f"held_full_400_epoch_{epoch:03d}.json"
            subset_name = "held_sherlock1_sessions11_12_94.json" if endpoint else f"held_sherlock1_sessions11_12_94_epoch_{epoch:03d}.json"
            atomic_json(args.output_dir / full_name, full)
            atomic_json(args.output_dir / subset_name, subset94)
            if not endpoint:
                summary = {
                    "epoch": epoch, "update": update,
                    "full_400": {"strict_f1": full["strict_f1"], "margin": full["margin"],
                                 "worst_control": full["worst_control"],
                                 "whole_sentence_concentration": full["whole_sentence_concentration"],
                                 "collapse_diagnostics": full["collapse_diagnostics"]},
                    "sessions11_12_94": {"strict_f1": subset94["strict_f1"], "margin": subset94["margin"],
                                         "worst_control": subset94["worst_control"],
                                         "whole_sentence_concentration": subset94["whole_sentence_concentration"],
                                         "collapse_diagnostics": subset94["collapse_diagnostics"]},
                }
                held_history.append(summary)
                run.log(validation_epoch_row(epoch=epoch, optimizer_update=update,
                                             validation400=full, validation94=subset94))
                print(f"{manifest['experiment_id']} epoch={epoch} update={update} "
                      f"full400={full['strict_f1']['matched']:.6f} margin={full['margin']:.6f} "
                      f"normalized_top1={full['whole_sentence_concentration']['matched']['case_whitespace_normalized']['top1_fraction']:.6f}", flush=True)
            return {"full_400": full, "sessions11_12_94": subset94}
        finally:
            for name, module in modules.items(): module.train(modes[name])
            random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2].cpu())
            torch.cuda.set_rng_state_all([value.cpu() for value in rng[3]])

    evaluation_updates = set(int(value) for value in manifest["completion_gate"].get("evaluation_updates", []))
    logical_batch = int(manifest["optimizer"]["batch_size"])
    microbatch = int(manifest["optimizer"]["microbatch_size"])
    workers = int(manifest["optimizer"]["num_workers"])
    last_fitted = None

    while update < segment_end:
        if not order or cursor >= len(order):
            epoch += 1
            order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
            cursor = 0
        remaining = order[cursor:]
        loader = DataLoader(train, batch_size=logical_batch, sampler=FixedOrderSampler(remaining),
                            num_workers=workers, pin_memory=True, collate_fn=collate)
        for signals, target_ada, positions, lengths in loader:
            if update >= segment_end:
                break
            for module in modules.values(): module.train()
            optimizer.zero_grad(set_to_none=True)
            signals = signals.to(device, non_blocking=True)
            target_ada = target_ada.to(device, non_blocking=True)
            positions = positions.long()
            subjects = torch.zeros(len(signals), dtype=torch.long, device=device)
            predicted = F.normalize(conformer(signals, subjects=subjects, functional=False,
                                              segments_length=lengths).float(), dim=-1)
            drop = torch.rand(len(signals), device=device) < float(manifest["optimizer"]["condition_dropout"])
            prefix, mask = bridge(predicted, dropout_mask=drop)
            cosine = (1 - F.cosine_similarity(predicted, F.normalize(target_ada.float(), dim=-1), dim=-1)).mean()
            semantic_contrastive = contrastive(predicted, target_ada, float(manifest["optimizer"]["contrastive_temperature"]))
            lexical = balanced_presence_loss(content_head(prefix), content_targets[positions].to(device), ~drop)
            auxiliary = (float(manifest["optimizer"]["semantic_cosine_weight"]) * cosine +
                         float(manifest["optimizer"]["semantic_contrastive_weight"]) * semantic_contrastive +
                         float(manifest["objective"]["strict_word_weight"]) * lexical)
            auxiliary.backward(retain_graph=True)
            labels = labels_for(positions)
            teacher_forced_value = 0.0
            for start in range(0, len(signals), microbatch):
                stop = min(start + microbatch, len(signals))
                result = t5(inputs_embeds=prefix[start:stop], attention_mask=mask[start:stop],
                            labels=labels[start:stop], return_dict=True)
                weight = (stop - start) / len(signals)
                retain = stop < len(signals)
                (result.loss * weight).backward(retain_graph=retain)
                teacher_forced_value += float(result.loss.detach()) * weight
            norms = {
                name: math.sqrt(sum(float(p.grad.float().square().sum()) for p in values if p.grad is not None))
                for name, values in parameters.items()
            }
            if any(not math.isfinite(value) or value <= 0 for value in norms.values()):
                raise FloatingPointError(f"invalid gradient norms: {norms}")
            lexical_grad_seen = lexical_grad_seen or norms["content_head"] > 0
            first_norms = first_norms or norms
            torch.nn.utils.clip_grad_norm_(flat_parameters, float(manifest["optimizer"]["gradient_clip_norm"]))
            optimizer.step(); scheduler.step()
            update += 1; cursor += len(signals)
            total_value = teacher_forced_value + float(auxiliary.detach())
            if run is not None and update % 50 == 0:
                run.log({"optimizer_update": update, "train/total": total_value,
                         "train/teacher_forced_t5": teacher_forced_value,
                         "train/cosine": float(cosine.detach()),
                         "train/contrastive": float(semantic_contrastive.detach()),
                         "train/content_word_presence": float(lexical.detach()), "train/epoch": epoch})
            if update % int(manifest["checkpoint_interval_updates"]) == 0:
                checkpoint()
            if update in evaluation_updates:
                last_fitted = evaluate_fitted(f"eval_{update:06d}.json")
                last_fitted["train_losses"] = {
                    "total": total_value, "teacher_forced_t5": teacher_forced_value,
                    "cosine": float(cosine.detach()), "contrastive": float(semantic_contrastive.detach()),
                    "content_word_presence": float(lexical.detach()),
                }
                atomic_json(args.output_dir / f"eval_{update:06d}.json", last_fitted)
                history.append({"update": update, "matched": last_fitted["strict_f1"]["matched"],
                                "margin": last_fitted["margin"]})
                checkpoint()
        if cursor >= len(order):
            order = []; cursor = 0
            if held is not None:
                score_held(endpoint=False)
            checkpoint()

    checkpoint()
    if update < total_updates:
        segment = {"status": "SEGMENT_COMPLETE", "experiment_id": manifest["experiment_id"],
                   "updates_completed": update, "registered_endpoint": total_updates, "epoch": epoch,
                   "next_segment_required": True, "manifest_sha256": manifest_hash,
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        atomic_json(args.output_dir / f"SEGMENT_{update:06d}.json", segment)
        if run is not None:
            run.summary.update(segment); run.finish()
        print(json.dumps(segment, indent=2)); return

    if not lexical_grad_seen:
        raise AssertionError("no observed lexical-head gradient")
    checkpoint_reload_identical = None
    if stage.startswith("3-"):
        endpoint = score_held(endpoint=True)
        endpoint_metrics = {
            "update": update,
            "full_400_matched": endpoint["full_400"]["strict_f1"]["matched"],
            "full_400_margin": endpoint["full_400"]["margin"],
            "full_400_normalized_top1": endpoint["full_400"]["whole_sentence_concentration"]["matched"]["case_whitespace_normalized"]["top1_fraction"],
            "full_400_normalized_multi_input_fraction": endpoint["full_400"]["whole_sentence_concentration"]["matched"]["case_whitespace_normalized"]["multi_input_output_fraction"],
        }
        status = "COMPLETED_HISTORICAL_DIAGNOSTIC"
    else:
        final = json.loads((args.output_dir / f"eval_{total_updates:06d}.json").read_text())
        expected_outputs = final["outputs"]
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        for name, module in modules.items(): module.load_state_dict(state["models"][name], strict=True)
        replay = evaluate_fitted("reload_replay.json")
        checkpoint_reload_identical = replay["outputs"] == expected_outputs
        if not checkpoint_reload_identical:
            raise AssertionError("checkpoint free-generation replay changed")
        endpoint_metrics = {"update": update, "matched": final["strict_f1"]["matched"], "margin": final["margin"]}
        if stage == "1-clean-t5-smoke":
            status = "SMOKE_PASSED"
        else:
            gate = manifest["success_gate"]
            passed = (final["strict_f1"]["matched"] >= gate["matched_strict_f1_min"] and
                      final["margin"] >= gate["worst_control_margin_min"])
            status = "PASSED_FITTED" if passed else "COMPLETED_FAILED_GATE"

    atomic_checkpoint({"manifest_sha256": manifest_hash,
                       "models": {name: module.state_dict() for name, module in modules.items()},
                       "update": update, "word_vocabulary": vocabulary}, args.output_dir / "last.pt")
    summary = {
        "experiment_id": manifest["experiment_id"], "status": status, "stage": stage,
        "updates_completed": update, "epochs_traversed": epoch, "fixed_endpoint_update": update,
        "endpoint_metrics": endpoint_metrics, "first_grad_norms": first_norms,
        "trainable_parameters": counts, "train_rows": len(train), "held_rows": len(held) if held else 0,
        "checkpoint_reload_identical": checkpoint_reload_identical,
        "no_exact_generation": True, "teacher_forced_labels_are_generation_inputs": False,
        "manifest_sha256": manifest_hash, "wandb_url": run.url if run else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "held_epoch_trajectory": held_history,
        "held_selection_role": "diagnostic_only_never_selects_or_stops",
    }
    atomic_json(args.output_dir / "result.json", summary)
    if status in {"SMOKE_PASSED", "PASSED_FITTED"}:
        atomic_json(args.output_dir / f"{status}.json", summary)
    if run is not None:
        run.summary.update({"status": status, "updates_completed": update,
                            "full_manifest_sha256": manifest_hash})
        run.finish()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
