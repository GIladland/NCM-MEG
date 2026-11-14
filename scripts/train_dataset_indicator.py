#!/usr/bin/env python3
"""Registered natural-mixture comparator and dataset-indicator arm."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor" / "ncm")]

from audit_legacy56_corpus import atomic_json
from brainncm.collapse_diagnostics import collapse_diagnostics
from brainncm.generation_diagnostics import secondary_metrics
from brainncm.mixed_moth_dataset import MixedRows, MothRows
from brainncm.soft_prefix import forward_with_soft_prefix
from train_capacity import frequency_baseline, load_models, make_token_ids, set_seed
from train_validation_pilot import encode_codes, evaluate as baseline_evaluate, inputs_from_codes
from evaluate_dataset_indicator import evaluate as indicator_evaluate
from brainncm.dataset_indicator import DatasetIndicatorPrefix, append_domain
from brainncm.wandb_validation_contract import define_run_metrics, gate_summary, validation_epoch_row
from validate_dataset_indicator import validate


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class FixedOrderSampler(Sampler[int]):
    def __init__(self, order: list[int]): self.order = order
    def __iter__(self): return iter(self.order)
    def __len__(self): return len(self.order)


class RawRows(Dataset):
    def __init__(self, assets: Path, indices: np.ndarray):
        from brainmosaic_sherlock_chunks import LazySignals
        self.reader = LazySignals(assets / "signals.json", max_cache_gb=2.0)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.positions = np.load(assets / "embedding_positions.npy", mmap_mode="r")
        self.embeddings = np.load(assets / "embeddings_ada.npy", mmap_mode="r")
        with np.load(assets / "metadata.npz", allow_pickle=True) as z:
            self.sentences_all = np.asarray(z["sentence"]).astype(str)
            self.groups_all = np.asarray(z["group"]).astype(str)

    def __len__(self): return len(self.indices)

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        row = self.reader.rows[index]
        position = int(self.positions[index])
        if position < 0: raise IndexError(index)
        return (
            torch.as_tensor(self.reader[index], dtype=torch.float32),
            torch.from_numpy(np.asarray(self.embeddings[position]).copy()).float(),
            item,
            int(row["end_sample"] - row["start_sample"]),
        )

    @property
    def sentences(self): return self.sentences_all[self.indices].tolist()
    @property
    def groups(self): return self.groups_all[self.indices]


def collate(rows):
    signals, ada, positions, lengths = zip(*rows)
    return torch.stack(signals), torch.stack(ada), torch.tensor(positions), list(lengths)


def contrastive(pred: torch.Tensor, target: torch.Tensor, temperature: float) -> torch.Tensor:
    pred = F.normalize(pred.float(), dim=-1)
    target = F.normalize(target.float(), dim=-1)
    logits = pred @ target.T / temperature
    labels = torch.arange(len(pred), device=pred.device)
    return .5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


@torch.no_grad()
def predict_dataset(conformer, dataset, device, batch_size: int, workers: int) -> torch.Tensor:
    conformer.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=True, collate_fn=collate)
    values = []
    for signals, _ada, _positions, lengths in loader:
        subjects = torch.zeros(len(signals), dtype=torch.long, device=device)
        prediction = conformer(signals.to(device, non_blocking=True), subjects=subjects,
                               functional=False, segments_length=lengths)
        values.append(F.normalize(prediction.float(), dim=-1).cpu())
    return torch.cat(values)


def bootstrap_margin(result: dict, seed: int, repetitions: int = 2000) -> dict:
    from brainncm.strict_content_words import strict_content_overlap_metrics
    targets = result["targets"]; outputs = result["outputs"]
    controls = ["circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
    rng = np.random.default_rng(seed); n = len(targets); values = []
    for _ in range(repetitions):
        ii = rng.integers(0, n, n)
        tt = [targets[int(i)] for i in ii]
        score = {k: float(strict_content_overlap_metrics([v[int(i)] for i in ii], tt)["f1"])
                 for k, v in outputs.items()}
        values.append(score["matched"] - max(score[k] for k in controls))
    return {"repetitions": repetitions, "seed": seed, "margin_ci95": [float(np.quantile(values,.025)), float(np.quantile(values,.975))],
            "probability_margin_positive": float(np.mean(np.asarray(values) > 0))}


def slice_panel(result: dict, positions: np.ndarray, seed: int) -> dict:
    """Score a prespecified row subset without regenerating or changing controls."""
    from brainncm.strict_content_words import strict_content_overlap_metrics

    ii = np.asarray(positions, dtype=np.int64)
    targets = [result["targets"][int(i)] for i in ii]
    groups = np.asarray([result["groups"][int(i)] for i in ii], dtype=str)
    outputs = {
        name: [rows[int(i)] for i in ii]
        for name, rows in result["outputs"].items()
    }
    metrics = {
        name: strict_content_overlap_metrics(rows, targets)
        for name, rows in outputs.items()
    }
    controls = ["circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
    worst = max(controls, key=lambda name: float(metrics[name]["f1"]))
    per_group = {}
    for group in sorted(set(groups.tolist())):
        jj = np.flatnonzero(groups == group)
        scores = {
            name: float(strict_content_overlap_metrics(
                [rows[int(i)] for i in jj], [targets[int(i)] for i in jj])["f1"])
            for name, rows in outputs.items()
        }
        group_worst = max(controls, key=scores.get)
        per_group[group] = {
            "rows": int(len(jj)), "strict_f1": scores,
            "worst_control": group_worst,
            "worst_control_f1": scores[group_worst],
            "margin": scores["matched"] - scores[group_worst],
        }
    subset = {
        "rows": int(len(ii)), "targets": targets, "groups": groups.tolist(),
        "outputs": outputs,
        "strict_f1": {name: float(value["f1"]) for name, value in metrics.items()},
        "strict_precision": {name: float(value["precision"]) for name, value in metrics.items()},
        "strict_recall": {name: float(value["recall"]) for name, value in metrics.items()},
        "worst_control": worst, "worst_control_f1": float(metrics[worst]["f1"]),
        "margin": float(metrics["matched"]["f1"]) - float(metrics[worst]["f1"]),
        "per_group": per_group,
        "positive_margin_groups": sum(row["margin"] > 0 for row in per_group.values()),
        "group_count": len(per_group),
        "secondary_metrics": secondary_metrics(outputs, targets),
        "collapse_diagnostics": collapse_diagnostics(outputs),
        "control_maps": "inherited unchanged from full-400 within-recording generation",
    }
    subset["bootstrap"] = bootstrap_margin(subset, seed)
    return subset


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--assets-dir", type=Path, required=True)
    p.add_argument("--moth-assets", type=Path, required=True)
    p.add_argument("--stage0-dir", type=Path, required=True)
    p.add_argument("--xsum-dir", type=Path, required=True)
    p.add_argument("--meg2sem-root", type=Path, required=True)
    p.add_argument("--elf-scripts", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--segment-end-update", type=int)
    a = p.parse_args()
    sys.path[:0] = [str(a.meg2sem_root), str(a.elf_scripts)]
    from brainmagick.brain_model import ConformerBrainModel

    m = validate(a.manifest)
    indicator_enabled = m["conditioning"]["dataset_indicator"]
    evaluate = indicator_evaluate if indicator_enabled else baseline_evaluate

    def condition(predicted, ids):
        return append_domain(predicted, ids.to(predicted.device)) if indicator_enabled else predicted
    stage = m["stage"]
    valid_stages = {
        "1-mixed-training-smoke", "2a-mixed-training-capacity4",
        "2b-mixed-training-capacity32", "3-mixed-training-fixed60k",
    }
    if stage not in valid_stages: raise ValueError(stage)
    stage0 = json.loads((a.stage0_dir / "READY.json").read_text())
    if stage0.get("status") != "PASSED": raise RuntimeError("stage0 not passed")
    prerequisite = m.get("runtime_prerequisite")
    if prerequisite:
        marker = Path(prerequisite["marker"])
        if not marker.is_file() or json.loads(marker.read_text()).get("status") not in prerequisite["allowed_status"]:
            raise RuntimeError(f"unpassed prerequisite: {marker}")
    if a.output_dir.exists() and not a.resume: raise FileExistsError(a.output_dir)
    a.output_dir.mkdir(parents=True, exist_ok=a.resume)
    if (a.output_dir / "result.json").exists(): raise FileExistsError("endpoint already exists")

    seed = int(m["seeds"]["parameter_seed"]); set_seed(seed); torch.set_num_threads(4)
    device = torch.device("cuda")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    if stage in {"1-mixed-training-smoke", "2a-mixed-training-capacity4"}:
        selection = "capacity4"
    elif stage == "2b-mixed-training-capacity32":
        selection = "capacity32"
    else:
        selection = "train"
    sherlock_indices = np.asarray(np.load(a.stage0_dir / f"{selection}_sherlock_indices.npy"), dtype=np.int64)
    moth_indices = np.asarray(np.load(a.stage0_dir / f"{selection}_moth_indices.npy"), dtype=np.int64)
    held_indices = np.asarray(np.load(a.assets_dir / "validation_indices.npy"), dtype=np.int64)
    train = MixedRows(RawRows(a.assets_dir, sherlock_indices), MothRows(a.moth_assets, moth_indices))
    held = RawRows(a.assets_dir, held_indices) if stage.startswith("3-") else None
    held94_positions = np.asarray([], dtype=np.int64)
    if held is not None:
        held_groups = np.asarray(held.groups, dtype=str)
        held94_positions = np.asarray([
            i for i, group in enumerate(held_groups)
            if group.split(":")[2] == "Sherlock1" and group.split(":")[1] in {"11", "12"}
        ], dtype=np.int64)
        expected_groups = {"0:11:Sherlock1:2": 55, "0:12:Sherlock1:2": 39, "0:6:Sherlock8:1": 306}
        observed_groups = {group: int(np.sum(held_groups == group)) for group in sorted(set(held_groups.tolist()))}
        if len(held_indices) != 400 or len(held94_positions) != 94 or observed_groups != expected_groups:
            raise ValueError({"held_rows": len(held_indices), "held94_rows": len(held94_positions), "groups": observed_groups})

    train_domain_ids = torch.tensor([0] * len(sherlock_indices) + [1] * len(moth_indices))
    held_domain_ids = torch.zeros(len(held), dtype=torch.long) if held is not None else None
    _, tk, net, bridge = load_models(a.xsum_dir, device)
    parent = Path(m["parents"]["ncm034_epoch20"]["path"])
    if sha256(parent) != m["parents"]["ncm034_epoch20"]["sha256"]: raise ValueError("parent hash changed")
    saved_parent = torch.load(parent, map_location="cpu", weights_only=False)
    states = saved_parent["models"]
    bridge.load_state_dict(states["bridge"], strict=True)
    net.load_state_dict(states["ncm"], strict=True)
    tk.vqvae.load_state_dict(states["vqvae"], strict=True)
    for q in tk.vqvae.parameters(): q.requires_grad_(False)
    for q in net.parameters(): q.requires_grad_(True)
    for q in bridge.parameters(): q.requires_grad_(True)
    conformer = ConformerBrainModel(in_channels=306, out_channels=1536, n_subjects=1,
        dropout=.3, aggregation="attention", attention_heads=4, use_project_head=True,
        norm_type="batch", conformer_dim=192, conformer_layers=3, conformer_downsample=8,
        conformer_ff_mult=4, conformer_conv_kernel=31).to(device)
    if indicator_enabled:
        bridge = DatasetIndicatorPrefix(bridge).to(device)
    groups = {"conformer": list(conformer.parameters()), "bridge": list(bridge.parameters()), "ncm": list(net.parameters())}
    counts = {k: sum(q.numel() for q in v if q.requires_grad) for k,v in groups.items()}
    if any(v <= 0 for v in counts.values()): raise ValueError(counts)
    all_params = [q for values in groups.values() for q in values]
    optimizer = torch.optim.AdamW([
        {"params": groups["conformer"], "lr": float(m["optimizer"]["conformer_learning_rate"])},
        {"params": groups["bridge"], "lr": float(m["optimizer"]["bridge_learning_rate"])},
        {"params": groups["ncm"], "lr": float(m["optimizer"]["ncm_learning_rate"])},
    ], weight_decay=float(m["optimizer"]["weight_decay"]))
    total_updates = int(m["completion_gate"]["optimizer_updates"])
    segment_end_update = int(a.segment_end_update or total_updates)
    if not 0 < segment_end_update <= total_updates:
        raise ValueError("segment endpoint outside registered update budget")
    if not stage.startswith("3-") and segment_end_update != total_updates:
        raise ValueError("capacity gates cannot be scheduler-segmented")
    min_ratio = float(m["optimizer"]["minimum_lr_ratio"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min_ratio + (1-min_ratio)*.5*(1+math.cos(math.pi*min(step,total_updates)/total_updates)))

    train_tokens = make_token_ids(tk.pre_tokenizer, train.sentences)
    train_codes = encode_codes(tk.vqvae, train_tokens, device)
    held_codes = encode_codes(tk.vqvae, make_token_ids(tk.pre_tokenizer, held.sentences), device) if held else None
    frequency_text = frequency_baseline(train.sentences)
    manifest_hash = sha256(a.manifest)

    import wandb
    run = wandb.init(project=m["wandb"]["project"], entity=m["wandb"]["entity"],
                     group=m["wandb"]["group"], name=m["wandb"]["run_name"],
                     id=m["wandb"]["run_id"], resume="allow", config={
                         "experiment_key":m["wandb"]["experiment_key"], "seed":seed,
                         "dataset_indicator":indicator_enabled, "schema":m["wandb"]["schema"]})
    print("W&B: " + run.url, flush=True)
    define_run_metrics(run)
    run.define_metric("train/*", step_metric="optimizer_update")
    atomic_json(a.output_dir / "runtime.json", {"manifest_sha256": manifest_hash, "wandb_url": run.url,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(device), "trainable_parameters": counts})

    update = 0; epoch = 0; cursor = 0; order: list[int] = []; history=[]; held_history=[]; best=None; first_norms=None
    resume_path = a.output_dir / "resume.pt"
    if a.resume:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state["manifest_sha256"] != manifest_hash: raise ValueError("resume lineage mismatch")
        conformer.load_state_dict(state["conformer"]); bridge.load_state_dict(state["bridge"]); net.load_state_dict(state["ncm"])
        optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"])
        update,epoch,cursor,order,history,best,first_norms = [state[k] for k in ("update","epoch","cursor","order","history","best","first_norms")]
        held_history=state["held_history"]
        random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"]); torch.set_rng_state(state["torch_rng"]); torch.cuda.set_rng_state_all(state["cuda_rng"])

    def save_resume():
        tmp=resume_path.with_suffix(".tmp.pt")
        torch.save({"manifest_sha256":manifest_hash,"conformer":conformer.state_dict(),"bridge":bridge.state_dict(),"ncm":net.state_dict(),
            "optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"update":update,"epoch":epoch,"cursor":cursor,"order":order,
            "history":history,"held_history":held_history,"best":best,"first_norms":first_norms,"python_rng":random.getstate(),"numpy_rng":np.random.get_state(),
            "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all()},tmp); tmp.replace(resume_path)

    def evaluate_fitted(save_name: str):
        rng_state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
        modes=(conformer.training,bridge.training,net.training,tk.vqvae.training)
        try:
            conformer.eval();bridge.eval();net.eval();tk.vqvae.eval()
            train_pred=predict_dataset(conformer,train,device,int(m["optimizer"]["eval_batch_size"]),workers)
            result=evaluate(net=net,tk=tk,bridge=bridge,val_ada_cpu=condition(train_pred,train_domain_ids),val_codes_cpu=train_codes,targets=train.sentences,
                groups=train.groups,mean_ada_cpu=condition(train_pred.mean(0,keepdim=True),torch.zeros(1,dtype=torch.long)),frequency_text=frequency_text,
                train_ada_np=train_pred.numpy(),val_ada_np=train_pred.numpy(),seed=int(m["seeds"]["permutation_seed"]),device=device,
                batch_size=int(m["optimizer"]["eval_batch_size"]))
            result["secondary_metrics"]=secondary_metrics(result["outputs"],result["targets"])
            result["collapse_diagnostics"]=collapse_diagnostics(result["outputs"])
            result.update({"update":update,"epoch":epoch,"manifest_sha256":manifest_hash,
                           "evidence_label":"FITTED_CAPACITY_OR_TECHNICAL_SMOKE"})
            atomic_json(a.output_dir/save_name,result)
            return result
        finally:
            conformer.train(modes[0]);bridge.train(modes[1]);net.train(modes[2]);tk.vqvae.train(modes[3])
            random.setstate(rng_state[0]);np.random.set_state(rng_state[1]);torch.set_rng_state(rng_state[2].cpu())
            torch.cuda.set_rng_state_all([value.cpu() for value in rng_state[3]])

    def score_held(*, endpoint: bool):
        rng_state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
        modes=(conformer.training,bridge.training,net.training,tk.vqvae.training)
        try:
            conformer.eval();bridge.eval();net.eval();tk.vqvae.eval()
            train_pred=predict_dataset(conformer,train,device,int(m["optimizer"]["eval_batch_size"]),workers)
            held_pred=predict_dataset(conformer,held,device,int(m["optimizer"]["eval_batch_size"]),workers)
            full=evaluate(net=net,tk=tk,bridge=bridge,val_ada_cpu=condition(held_pred,held_domain_ids),val_codes_cpu=held_codes,targets=held.sentences,
                groups=held.groups,mean_ada_cpu=condition(train_pred.mean(0,keepdim=True),torch.zeros(1,dtype=torch.long)),frequency_text=frequency_text,
                train_ada_np=train_pred.numpy(),val_ada_np=held_pred.numpy(),seed=int(m["seeds"]["permutation_seed"]),device=device,
                batch_size=int(m["optimizer"]["eval_batch_size"]))
            full["secondary_metrics"]=secondary_metrics(full["outputs"],full["targets"])
            full["collapse_diagnostics"]=collapse_diagnostics(full["outputs"])
            full["bootstrap"]=bootstrap_margin(full,int(m["seeds"]["bootstrap_seed"]))
            full.update({"update":update,"epoch":epoch,"manifest_sha256":manifest_hash,
                "evidence_label":"HISTORICALLY_EXPOSED_POSTHOC_EPOCH_TRAJECTORY",
                "panel":"full_historical_development_400",
                "text_overlap_audit":m["data"]["text_overlap_audit"],
                "selection_role":"diagnostic_only_never_selects_or_stops","fixed_60k_endpoint":endpoint})
            subset94=slice_panel(full,held94_positions,int(m["seeds"]["bootstrap_seed"]))
            subset94.update({"update":update,"epoch":epoch,"manifest_sha256":manifest_hash,
                "evidence_label":"HISTORICALLY_EXPOSED_POSTHOC_EPOCH_TRAJECTORY",
                "panel":"sherlock1_sessions11_12_exact_94_subset_of_full_400",
                "selection_role":"diagnostic_only_never_selects_or_stops","fixed_60k_endpoint":endpoint})
            full_name="held_full_400.json" if endpoint else f"held_full_400_epoch_{epoch:03d}.json"
            subset_name="held_sherlock1_sessions11_12_94.json" if endpoint else f"held_sherlock1_sessions11_12_94_epoch_{epoch:03d}.json"
            atomic_json(a.output_dir/full_name,full)
            atomic_json(a.output_dir/subset_name,subset94)
            if not endpoint:
                full_collapse=full["collapse_diagnostics"]["matched"]
                subset_collapse=subset94["collapse_diagnostics"]["matched"]
                summary={"epoch":epoch,"update":update,
                    "full_400":{"strict_f1":full["strict_f1"],"worst_control":full["worst_control"],
                        "worst_control_f1":full["worst_control_f1"],"margin":full["margin"],
                        "per_group":full["per_group"],"bootstrap":full["bootstrap"],
                        "collapse_diagnostics":full["collapse_diagnostics"]},
                    "sessions11_12_94":{"strict_f1":subset94["strict_f1"],"worst_control":subset94["worst_control"],
                        "worst_control_f1":subset94["worst_control_f1"],"margin":subset94["margin"],
                        "per_group":subset94["per_group"],"bootstrap":subset94["bootstrap"],
                        "collapse_diagnostics":subset94["collapse_diagnostics"]}}
                held_history.append(summary)
                run.log(validation_epoch_row(epoch=epoch,optimizer_update=update,
                    validation400=full,validation94=subset94))
                print(f"{m['experiment_id']} held epoch={epoch} update={update} full400={full['strict_f1']['matched']:.6f} "
                      f"full_margin={full['margin']:.6f} subset94={subset94['strict_f1']['matched']:.6f} "
                      f"subset_margin={subset94['margin']:.6f}",flush=True)
            return {"full_400":full,"sessions11_12_94":subset94}
        finally:
            conformer.train(modes[0]);bridge.train(modes[1]);net.train(modes[2]);tk.vqvae.train(modes[3])
            random.setstate(rng_state[0]); np.random.set_state(rng_state[1]); torch.set_rng_state(rng_state[2].cpu())
            torch.cuda.set_rng_state_all([value.cpu() for value in rng_state[3]])

    eval_updates = set(int(x) for x in m["completion_gate"].get("evaluation_updates", []))
    last_fitted = None
    batch_size=int(m["optimizer"]["batch_size"]); workers=int(m["optimizer"]["num_workers"])
    while update < segment_end_update:
        if not order or cursor >= len(order):
            epoch += 1; order=torch.randperm(len(train), generator=torch.Generator().manual_seed(seed+epoch)).tolist(); cursor=0
        remaining = order[cursor:]
        loader=DataLoader(train,batch_size=batch_size,sampler=FixedOrderSampler(remaining),num_workers=workers,pin_memory=True,collate_fn=collate)
        for signals,target_ada,positions,lengths in loader:
            if update >= segment_end_update: break
            conformer.train(); bridge.train(); net.train(); optimizer.zero_grad(set_to_none=True)
            signals=signals.to(device,non_blocking=True); target_ada=target_ada.to(device,non_blocking=True); positions=positions.long()
            subjects=torch.zeros(len(signals),dtype=torch.long,device=device)
            predicted=F.normalize(conformer(signals,subjects=subjects,functional=False,segments_length=lengths).float(),dim=-1)
            codes=train_codes[positions].to(device); ncm_inputs,labels=inputs_from_codes(tk.vqvae,codes,net)
            drop=torch.rand(len(signals),device=device)<float(m["optimizer"]["condition_dropout"])
            prefix,mask=bridge(condition(predicted,train_domain_ids[positions]),dropout_mask=drop); logits=forward_with_soft_prefix(net,ncm_inputs,prefix,mask)
            code=F.cross_entropy(logits.flatten(0,1),labels.flatten())
            cosine=(1-F.cosine_similarity(predicted,F.normalize(target_ada.float(),dim=-1),dim=-1)).mean()
            cont=contrastive(predicted,target_ada,float(m["optimizer"]["contrastive_temperature"]))
            loss=code+float(m["optimizer"]["semantic_cosine_weight"])*cosine+float(m["optimizer"]["semantic_contrastive_weight"])*cont
            if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
            loss.backward()
            if indicator_enabled:
                grad=bridge.dataset_bias.grad
                if grad is None or not torch.isfinite(grad).all() or float(grad.norm()) <= 0:
                    raise FloatingPointError("dataset-indicator gradient is missing or invalid")
            norms={k:math.sqrt(sum(float(q.grad.float().square().sum()) for q in vv if q.grad is not None)) for k,vv in groups.items()}
            if any(not math.isfinite(v) or v<=0 for v in norms.values()): raise FloatingPointError(norms)
            first_norms=first_norms or norms; torch.nn.utils.clip_grad_norm_(all_params,float(m["optimizer"]["gradient_clip_norm"])); optimizer.step(); scheduler.step()
            update += 1; cursor += len(signals)
            if stage.startswith("3-") and update % 50 == 0:
                run.log({"optimizer_update":update,"train/total":float(loss),"train/code":float(code),"train/cosine":float(cosine),"train/contrastive":float(cont),"train/epoch":epoch})
            if update % int(m["checkpoint_interval_updates"]) == 0: save_resume()
            if update in eval_updates:
                result=evaluate_fitted(f"eval_{update:06d}.json")
                result["train_losses"]={"total":float(loss),"code":float(code),"cosine":float(cosine),"contrastive":float(cont)}
                atomic_json(a.output_dir/f"eval_{update:06d}.json",result)
                last_fitted=result
                history.append({"update":update,"matched":result["strict_f1"]["matched"],"margin":result["margin"]})
                if best is None or (result["margin"],result["strict_f1"]["matched"])>(best["margin"],best["matched"]):
                    best={"update":update,"margin":result["margin"],"matched":result["strict_f1"]["matched"]}
                # Fitted curves remain in immutable local artifacts; only gate summaries enter W&B.
                save_resume()
        if cursor >= len(order):
            order=[]; cursor=0
            if held is not None:
                score_held(endpoint=False)
            save_resume()

    save_resume()
    if update < total_updates:
        segment = {"status":"SEGMENT_COMPLETE","experiment_id":m["experiment_id"],
            "updates_completed":update,"registered_endpoint":total_updates,"epoch":epoch,
            "next_segment_required":True,"manifest_sha256":manifest_hash,
            "slurm_job_id":os.environ.get("SLURM_JOB_ID")}
        atomic_json(a.output_dir/f"SEGMENT_{update:06d}.json",segment)
        run.summary.update(segment); run.finish(); print(json.dumps(segment,indent=2)); return

    checkpoint_reload_identical = None
    if stage.startswith("3-"):
        endpoint_result=score_held(endpoint=True)
        best={"update":update,
            "full_400_matched":endpoint_result["full_400"]["strict_f1"]["matched"],
            "full_400_margin":endpoint_result["full_400"]["margin"],
            "sessions11_12_94_matched":endpoint_result["sessions11_12_94"]["strict_f1"]["matched"],
            "sessions11_12_94_margin":endpoint_result["sessions11_12_94"]["margin"]}
        status="COMPLETED_HISTORICAL_DIAGNOSTIC"
    else:
        final=json.loads((a.output_dir/f"eval_{total_updates:06d}.json").read_text())
        before=final["outputs"]
        reloaded=torch.load(resume_path,map_location="cpu",weights_only=False)
        conformer.load_state_dict(reloaded["conformer"]);bridge.load_state_dict(reloaded["bridge"]);net.load_state_dict(reloaded["ncm"])
        replay=evaluate_fitted("reload_replay.json")
        checkpoint_reload_identical=replay["outputs"]==before
        if not checkpoint_reload_identical:raise AssertionError("checkpoint free-generation replay changed")
        best={"update":total_updates,"matched":final["strict_f1"]["matched"],"margin":final["margin"]}
        if stage=="1-mixed-training-smoke":
            status="SMOKE_PASSED"
        else:
            gate=m["success_gate"];passed=final["strict_f1"]["matched"]>=gate["matched_strict_f1_min"] and final["margin"]>=gate["worst_control_margin_min"]
            status="PASSED_FITTED" if passed else "COMPLETED_FAILED_GATE"
    torch.save({"manifest_sha256":manifest_hash,"conformer":conformer.state_dict(),"bridge":bridge.state_dict(),"ncm":net.state_dict(),"vqvae":tk.vqvae.state_dict(),"update":update},a.output_dir/"last.pt")
    summary={"experiment_id":m["experiment_id"],"status":status,"stage":stage,"updates_completed":update,"epochs_traversed":epoch,
        "fixed_endpoint_update":best["update"],"endpoint_metrics":best,"first_grad_norms":first_norms,
        "trainable_parameters":counts,"train_rows":len(train),"held_rows":len(held) if held else 0,
        "held_subset_rows":len(held94_positions) if held else 0,"fixed_endpoint":stage.startswith("3-"),
        "checkpoint_reload_identical":checkpoint_reload_identical,
        "no_exact_generation":True,"manifest_sha256":manifest_hash,"wandb_url":run.url,"slurm_job_id":os.environ.get("SLURM_JOB_ID"),
        "held_epoch_trajectory":held_history,"held_selection_role":"diagnostic_only_never_selects_or_stops"}
    atomic_json(a.output_dir/"result.json",summary)
    if status in {"PASSED_FITTED","SMOKE_PASSED"}: atomic_json(a.output_dir/f"{status}.json",summary)
    if stage.startswith("3-"):
        run.summary.update({"status":status,"updates_completed":update})
    else:
        run.summary.update(gate_summary(phase=m["wandb"]["phase"],status=status,
            experiment_id=m["experiment_id"],matched_f1=best["matched"],margin=best["margin"]))
    run.summary[m["wandb"]["phase"] + "_manifest_sha256"] = manifest_hash
    run.finish(); print(json.dumps(summary,indent=2))


if __name__ == "__main__": main()


