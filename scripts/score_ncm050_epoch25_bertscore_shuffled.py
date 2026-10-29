#!/usr/bin/env python3
"""Post-hoc BERTScore comparison for NCM-050 epoch 25 matched vs shuffled."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def validate(manifest_path: Path) -> tuple[dict, Path]:
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("experiment_id") != "NCM-053":
        raise ValueError("wrong experiment")
    if manifest.get("selection_role") != "diagnostic_only_never_selects_or_stops":
        raise ValueError("BERTScore must remain diagnostic only")
    parent = Path(manifest["parent_artifact"]["path"])
    if not parent.is_file() or sha256(parent) != manifest["parent_artifact"]["sha256"]:
        raise ValueError("parent epoch-25 artifact missing or changed")
    source = Path(__file__).resolve()
    if sha256(source) != manifest["source"]["sha256"]:
        raise ValueError("scorer source changed")
    data = json.loads(parent.read_text())
    if data.get("experiment_id") != "NCM-050" or data.get("epoch") != 25:
        raise ValueError("parent is not NCM-050 epoch 25")
    if len(data.get("targets", [])) != 425:
        raise ValueError("expected exactly 425 exposed diagnostic rows")
    if set(data.get("session", [])) != {"11", "12"}:
        raise ValueError("expected only Sherlock1 sessions 11/12")
    for condition in ("matched", "shuffled"):
        if len(data.get("outputs", {}).get(condition, [])) != 425:
            raise ValueError(f"incomplete {condition} outputs")
    return manifest, parent


def summarize(values) -> dict[str, float]:
    import numpy as np

    row = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(row.mean()),
        "standard_deviation": float(row.std(ddof=1)),
        "median": float(np.median(row)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    manifest, parent_path = validate(args.manifest)
    if args.preflight_only:
        print("NCM-053 preflight passed")
        return

    import bert_score
    import numpy as np
    import torch
    import transformers
    from bert_score import BERTScorer

    parent = json.loads(parent_path.read_text())
    references = parent["targets"]
    candidates = parent["outputs"]["matched"] + parent["outputs"]["shuffled"]
    doubled_references = references + references
    metric = manifest["metric"]
    scorer = BERTScorer(
        model_type=metric["model_type"],
        num_layers=metric["num_layers"],
        batch_size=metric["batch_size"],
        nthreads=metric["cpu_threads"],
        all_layers=False,
        idf=metric["idf"],
        device="cuda" if torch.cuda.is_available() else "cpu",
        lang="en",
        rescale_with_baseline=metric["rescale_with_baseline"],
    )
    precision, recall, f1 = scorer.score(candidates, doubled_references)
    precision = precision.detach().cpu().numpy()
    recall = recall.detach().cpu().numpy()
    f1 = f1.detach().cpu().numpy()
    size = len(references)
    by_condition = {
        "matched": {"precision": precision[:size], "recall": recall[:size], "f1": f1[:size]},
        "shuffled": {"precision": precision[size:], "recall": recall[size:], "f1": f1[size:]},
    }
    difference = by_condition["matched"]["f1"] - by_condition["shuffled"]["f1"]
    rng = np.random.default_rng(manifest["bootstrap"]["seed"])
    samples = rng.integers(0, size, size=(manifest["bootstrap"]["draws"], size))
    boot = difference[samples].mean(axis=1)
    sessions = np.asarray(parent["session"], dtype=str)
    result = {
        "status": "COMPLETED",
        "experiment_id": "NCM-053",
        "evidence_label": manifest["evidence_label"],
        "selection_role": manifest["selection_role"],
        "parent_artifact": manifest["parent_artifact"],
        "manifest_sha256": sha256(args.manifest),
        "metric": {
            **metric,
            "bert_score_version": getattr(bert_score, "__version__", "unknown"),
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "hash_code": scorer.hash,
            "resolved_model_commit": getattr(scorer._model.config, "_commit_hash", None),
            "device": str(scorer.device),
        },
        "rows": size,
        "scores": {
            condition: {name: summarize(values) for name, values in metrics.items()}
            for condition, metrics in by_condition.items()
        },
        "matched_minus_shuffled_f1": {
            **summarize(difference),
            "paired_bootstrap_95ci": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "bootstrap_probability_positive": float((boot > 0).mean()),
            "rows_matched_greater": int((difference > 0).sum()),
            "rows_equal": int((difference == 0).sum()),
            "rows_shuffled_greater": int((difference < 0).sum()),
        },
        "per_session": {},
        "no_training_or_generation": True,
        "formal_held_meg_claim": False,
    }
    for session in ("11", "12"):
        mask = sessions == session
        session_difference = difference[mask]
        result["per_session"][session] = {
            "rows": int(mask.sum()),
            "matched_f1": float(by_condition["matched"]["f1"][mask].mean()),
            "shuffled_f1": float(by_condition["shuffled"]["f1"][mask].mean()),
            "matched_minus_shuffled_f1": float(session_difference.mean()),
        }
    output = Path(manifest["artifact_root"]) / "result.json"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    atomic_json(output, result)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
