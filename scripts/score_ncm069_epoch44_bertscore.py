#!/usr/bin/env python3
"""Frozen offline BERTScore for deterministic NCM-069 epoch-44 outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(values: list[str]) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def validate(path: Path) -> tuple[dict, dict]:
    manifest = json.loads(path.read_text())
    assert manifest["experiment_id"] == "NCM-089"
    assert manifest["selection_role"] == "diagnostic_only_never_selects_or_stops"
    assert manifest["test_lock_state"] == "CLOSED"
    assert manifest["trainable_parameter_groups"] == []
    assert sha(__file__) == manifest["source"]["sha256"]
    parent = manifest["parent_artifact"]
    assert sha(parent["path"]) == parent["sha256"]
    assert sha(ROOT / "brainncm/strict_content_words.py") == manifest["strict_definition_sha256"]
    data = json.loads(Path(parent["path"]).read_text())
    assert (data["epoch"], data["update"], len(data["targets"])) == (44, 62260, 400)
    assert data["manifest_sha256"] == parent["generation_manifest_sha256"]
    assert set(data["outputs"]) == set(manifest["controls"])
    assert all(len(data["outputs"][condition]) == 400 for condition in manifest["controls"])
    assert {group: data["groups"].count(group) for group in set(data["groups"])} == {
        "0:11:Sherlock1:2": 55,
        "0:12:Sherlock1:2": 39,
        "0:6:Sherlock8:1": 306,
    }
    assert fingerprint(data["groups"]) == manifest["data_fingerprints"]["groups_sha256"]
    assert fingerprint(data["targets"]) == manifest["data_fingerprints"]["references_sha256"]
    assert sha(Path(manifest["metric"]["model_snapshot"]) / "config.json") == manifest["metric"]["config_sha256"]
    return manifest, data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    manifest, data = validate(args.manifest)
    if args.preflight_only:
        print("NCM-089 BERTScore preflight passed", flush=True)
        return

    output = Path(manifest["artifact_root"])
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "result.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import numpy as np
    import torch
    import bert_score
    import transformers
    from bert_score import BERTScorer

    torch.set_num_threads(manifest["metric"]["cpu_threads"])
    scorer = BERTScorer(
        model_type="roberta-large", num_layers=17, idf=False, lang="en",
        rescale_with_baseline=True, device="cpu", batch_size=32,
        nthreads=manifest["metric"]["cpu_threads"],
    )
    commit = getattr(scorer._model.config, "_commit_hash", None)
    assert commit == manifest["metric"]["model_revision"], commit
    baseline = scorer.baseline_vals.numpy().astype(np.float64)
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for condition in manifest["controls"]:
        print(f"BERTScore {condition}", flush=True)
        values = scorer.score(data["outputs"][condition], data["targets"])
        rescaled = np.stack([value.cpu().numpy() for value in values], axis=1).astype(np.float64)
        raw = rescaled * (1 - baseline) + baseline
        assert np.isfinite(raw).all() and np.isfinite(rescaled).all()
        arrays[condition] = {"raw": raw, "rescaled": rescaled}

    samples = np.random.default_rng(manifest["bootstrap"]["seed"]).integers(
        0, 400, size=(manifest["bootstrap"]["draws"], 400)
    )
    result = {
        "experiment_id": "NCM-089", "status": "COMPLETED", "epoch": 44,
        "update": 62260, "rows": 400, "evidence_label": manifest["evidence_label"],
        "selection_role": manifest["selection_role"], "manifest_sha256": sha(args.manifest),
        "parent_artifact": manifest["parent_artifact"], "scores": {},
        "paired_comparisons": {}, "per_group": {},
        "metric": {**manifest["metric"], "hash_code": scorer.hash,
                   "resolved_model_commit": commit, "bert_score_version": bert_score.__version__,
                   "transformers_version": transformers.__version__, "torch_version": torch.__version__,
                   "baseline_values": baseline.tolist(), "baseline_sha256": sha(scorer.baseline_path)},
        "strict_f1": data["strict_f1"], "collapse_diagnostics": data["collapse_diagnostics"],
        "no_training_or_generation": True, "formal_held_meg_claim": False,
    }
    for condition in manifest["controls"]:
        result["scores"][condition] = {
            scale: {name: float(values[:, index].mean()) for index, name in enumerate(("precision", "recall", "f1"))}
            for scale, values in arrays[condition].items()
        }
        if condition != "matched":
            result["paired_comparisons"][condition] = {}
            for scale in ("raw", "rescaled"):
                difference = arrays["matched"][scale][:, 2] - arrays[condition][scale][:, 2]
                result["paired_comparisons"][condition][scale] = {
                    "difference": float(difference.mean()),
                    "paired_row_bootstrap_95ci": np.quantile(difference[samples].mean(1), [.025, .975]).tolist(),
                    "rows_matched_greater": int((difference > 0).sum()),
                }
    groups = np.asarray(data["groups"])
    for group in sorted(set(data["groups"])):
        mask = groups == group
        result["per_group"][group] = {
            "rows": int(mask.sum()),
            "scores": {condition: {scale: float(values[mask, 2].mean()) for scale, values in arrays[condition].items()}
                       for condition in manifest["controls"]},
        }

    sys.path.insert(0, str(ROOT))
    from brainncm.strict_content_words import strict_content_overlap_metrics
    strict_rows = strict_content_overlap_metrics(data["outputs"]["matched"], data["targets"])["per_sample"]
    result["matched_positive_content_rows"] = int(sum(row["f1"] > 0 for row in strict_rows))
    row_path = output / "row_scores.json"
    row_path.write_text(json.dumps({condition: {scale: values.tolist() for scale, values in scored.items()}
                                         for condition, scored in arrays.items()}) + "\n")
    result["row_scores_sha256"] = sha(row_path)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"scores": result["scores"], "matched_minus_shuffled": result["paired_comparisons"]["shuffled"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
