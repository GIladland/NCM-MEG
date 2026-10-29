#!/usr/bin/env python3
"""Export the locked 56x model on inventoried training recordings only."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from audit_legacy56_corpus import atomic_json, sha256
from brainncm.legacy56_policy import CHECKPOINT_SHA256, assert_allowed
from validate_experiment import validate


def pooled_statistics(records):
    """Same weighted population pooling as PNPL, without reading full MEG arrays."""
    import numpy as np
    means = np.asarray([r["mean"] for r in records])
    stds = np.asarray([r["std"] for r in records])
    counts = np.asarray([r["samples"] for r in records])
    mean = np.average(means, axis=0, weights=counts)
    within = np.sum(stds ** 2 * counts[:, None], axis=0)
    between = np.sum((means - mean) ** 2 * counts[:, None], axis=0)
    return mean, np.sqrt((within + between) / counts.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--meg2sem-root", type=Path, required=True)
    a = p.parse_args()
    validate(a.manifest)
    m = json.loads(a.manifest.read_text())
    if m["stage"] != "0-legacy56-export":
        raise ValueError("wrong registered export stage")
    if sha256(a.checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("wrong 56xy56zr epoch-152 checkpoint")
    import h5py
    import numpy as np
    import torch
    import wandb
    sys.path.insert(0, str(a.meg2sem_root))
    from semantic_decoder import SemanticDecoder

    inventory = Path(m["data"]["split_audit_path"]).parent
    rows = json.loads((inventory / "rows.json").read_text())
    recordings = json.loads((inventory / "recordings.json").read_text())
    statistics = json.loads((inventory / "normalization.json").read_text())
    out = Path(m["artifact_root"])
    out.mkdir(parents=True, exist_ok=True)
    digest = sha256(a.manifest)
    lineage = out / "lineage.json"
    if lineage.exists() and json.loads(lineage.read_text())["manifest_sha256"] != digest:
        raise ValueError("cannot resume export under changed lineage")
    atomic_json(lineage, {"manifest_sha256": digest, "checkpoint_sha256": CHECKPOINT_SHA256})
    if (out / "PASSED.json").exists():
        raise FileExistsError("export already completed")
    model = SemanticDecoder.load_from_checkpoint(str(a.checkpoint), map_location="cpu", strict=True).cuda().eval()
    if model.target_type != "semantic_vector" or model.ada_residual_target_mode != "none":
        raise ValueError("checkpoint is not the registered direct ADA output interface")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    run = wandb.init(project=m["wandb"]["project"], group=m["wandb"]["group"],
                     name=m["wandb"]["run_name"], id=m["wandb"]["run_id"], resume="allow", config=m)
    print(f"W&B: {run.url}", flush=True)
    atomic_json(out / "runtime.json", {"wandb_url": run.url, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "attention_mask": bool(model.use_attention_mask),
                "checkpoint_hyperparameters": json.loads(json.dumps(dict(model.hparams), default=str))})
    by_book = {}
    for book in sorted({r["task"] for r in rows}):
        selected = [statistics[r["group"]] for r in recordings if r["key"][2] == book]
        by_book[book] = pooled_statistics(selected)
    chunks = out / "recordings"
    chunks.mkdir(exist_ok=True)
    batch_size = int(m["optimizer"]["inference_batch_size"])
    for recording in recordings:
        key = recording["key"]
        assert_allowed(key)
        group = recording["group"]
        selected = [r for r in rows if r["group"] == group]
        chunk = chunks / (group.replace(":", "_") + ".npz")
        if chunk.exists():
            with np.load(chunk, allow_pickle=False) as z:
                if str(z["manifest_sha256"].item()) != digest or not np.array_equal(z["source_row"], [r["source_row"] for r in selected]):
                    raise ValueError(f"invalid resumable recording chunk: {group}")
            print(f"resume verified {group}", flush=True)
            continue
        signal = Path(recording["signal_path"])
        stat = signal.stat()
        if stat.st_size != recording["signal_bytes"] or stat.st_mtime_ns != recording["signal_mtime_ns"]:
            raise ValueError(f"signal file changed since inventory: {group}")
        if sha256(recording["events_path"]) != recording["events_sha256"]:
            raise ValueError(f"event source changed: {group}")
        mean, std = by_book[key[2]]
        parts = []
        with h5py.File(signal, "r") as f, torch.inference_mode():
            data = f["data"]
            for start in range(0, len(selected), batch_size):
                batch = selected[start:start + batch_size]
                # Match the legacy 2500-sample cap and padding. Do not silently change its mask flag.
                lengths = [min(r["offset"] - r["onset"], 2500) for r in batch]
                max_length = max(lengths)
                values = np.zeros((len(batch), 306, max_length), dtype=np.float32)
                for i, (row, length) in enumerate(zip(batch, lengths)):
                    value = data[:, row["onset"]:row["onset"] + length]
                    values[i, :, :length] = np.clip((value - mean[:, None]) / std[:, None], -10, 10)
                subjects = model._subject_tensor_from_infos([{"subject": r["subject"]} for r in batch], torch.device("cuda"), len(batch))
                signals = torch.as_tensor(values, device="cuda")
                predicted = model._encode_brain(signals, lengths if model.use_attention_mask else None, subjects)
                if predicted.shape != (len(batch), 1536) or not torch.isfinite(predicted).all():
                    raise ValueError(f"invalid brain predictions: {group}")
                if start == 0 and not parts:
                    replay = model._encode_brain(signals, lengths if model.use_attention_mask else None, subjects)
                    if not torch.equal(predicted, replay):
                        raise ValueError("frozen encoder replay changed")
                norms = predicted.norm(dim=1, keepdim=True)
                if (norms <= 0).any():
                    raise ValueError("zero predicted ADA")
                parts.append((predicted / norms).cpu().numpy())
        temporary = chunk.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, input_embeddings=np.concatenate(parts),
                            source_row=np.asarray([r["source_row"] for r in selected]),
                            manifest_sha256=np.asarray(digest))
        temporary.replace(chunk)
        run.log({"export/recording_rows": len(selected), "export/recordings_completed": len(list(chunks.glob("*.npz")))})
        print(f"exported {group}: {len(selected)} predicted ADA rows", flush=True)
    predictions = np.empty((len(rows), 1536), dtype=np.float32)
    seen = np.zeros(len(rows), dtype=bool)
    for chunk in chunks.glob("*.npz"):
        with np.load(chunk, allow_pickle=False) as z:
            idx = z["source_row"]
            if seen[idx].any():
                raise ValueError("duplicate exported rows")
            predictions[idx] = z["input_embeddings"]
            seen[idx] = True
    if not seen.all() or not np.isfinite(predictions).all() or not np.allclose(np.linalg.norm(predictions, axis=1), 1, atol=1e-5):
        raise ValueError("incomplete or invalid full-corpus predictions")
    arrays = {k: np.asarray([r[k] for r in rows]) for k in (
        "source_row", "event_row", "group", "subject", "session", "task", "run", "onset", "offset",
        "sentence", "gpt2_tokens_with_eos", "length_eligible", "split")}
    arrays["input_embeddings"] = predictions
    arrays["condition_source"] = np.full(len(rows), "56xy56zr_epoch152_MEG_predicted_ADA")
    np.savez_compressed(out / "all_training_corpus_predictions.npz", **arrays)
    keep = arrays["length_eligible"] & np.isin(arrays["split"], ["train", "validation"])
    np.savez_compressed(out / "predicted_ada_matched.npz", **{k: v[keep] for k, v in arrays.items()})
    audit = json.loads((inventory / "audit.json").read_text())
    audit.update({"predictions_rows": len(rows), "predictions_l2_normalized": True,
                  "checkpoint_sha256": CHECKPOINT_SHA256, "no_exact_generation": True,
                  "conditioning_pack_contains_target_ada": False,
                  "full_pack_sha256": sha256(out / "all_training_corpus_predictions.npz"),
                  "ncm_pack_sha256": sha256(out / "predicted_ada_matched.npz"),
                  "manifest_sha256": digest, "export_complete": True})
    atomic_json(out / "audit.json", audit)
    summary = {"status": "PASSED", "experiment_id": m["experiment_id"], "stage": m["stage"],
               "train_rows": audit["train_rows"], "validation_rows": audit["validation_rows"],
               "predicted_rows": len(rows), "excluded_recordings_opened": False,
               "evidence_label": m["evidence_label"], "wandb_url": run.url,
               "manifest_sha256": digest, "checkpoint_sha256": CHECKPOINT_SHA256}
    atomic_json(out / "result.json", summary)
    atomic_json(out / "PASSED.json", summary)
    run.summary.update(summary)
    run.finish()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
