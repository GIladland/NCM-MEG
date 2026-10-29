#!/usr/bin/env python3
"""Frozen offline SBERT scoring for deterministic NCM-069 epoch-44 outputs."""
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
    assert manifest["experiment_id"] == "NCM-090"
    assert manifest["selection_role"] == "diagnostic_only_never_selects_or_stops"
    assert manifest["test_lock_state"] == "CLOSED"
    assert manifest["trainable_parameter_groups"] == []
    assert sha(__file__) == manifest["source"]["sha256"]
    parent = manifest["parent_artifact"]
    assert sha(parent["path"]) == parent["sha256"]
    assert sha(ROOT / "brainncm/strict_content_words.py") == manifest["strict_definition_sha256"]
    for name, digest in manifest["metric"]["asset_sha256"].items():
        assert sha(Path(manifest["metric"]["model_snapshot"]) / name) == digest, name
    data = json.loads(Path(parent["path"]).read_text())
    assert (data["epoch"], data["update"], len(data["targets"])) == (44, 62260, 400)
    assert data["manifest_sha256"] == parent["generation_manifest_sha256"]
    assert set(data["outputs"]) == set(manifest["controls"])
    assert all(len(data["outputs"][condition]) == 400 for condition in manifest["controls"])
    assert fingerprint(data["groups"]) == manifest["data_fingerprints"]["groups_sha256"]
    assert fingerprint(data["targets"]) == manifest["data_fingerprints"]["references_sha256"]
    return manifest, data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    manifest, data = validate(args.manifest)
    if args.preflight_only:
        print("NCM-090 SBERT preflight passed", flush=True)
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
    import sentence_transformers
    import transformers
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(82)
    torch.set_num_threads(manifest["metric"]["cpu_threads"])
    model = SentenceTransformer(manifest["metric"]["model_snapshot"], device="cpu", local_files_only=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    assert not any(module.training for module in model.modules())
    assert model.max_seq_length == manifest["metric"]["max_seq_length"]
    assert model.get_sentence_embedding_dimension() == 768
    texts = list(dict.fromkeys(data["targets"] + [text for condition in manifest["controls"] for text in data["outputs"][condition]]))
    lengths = [len(model.tokenizer.encode(text, add_special_tokens=True, truncation=False)) for text in texts]
    assert max(lengths) <= model.max_seq_length
    print(f"Encoding {len(texts)} unique strings offline", flush=True)
    with torch.inference_mode():
        embeddings = model.encode(texts, batch_size=32, show_progress_bar=False,
                                  normalize_embeddings=True, convert_to_numpy=True, device="cpu")
    assert embeddings.dtype == np.float32 and np.isfinite(embeddings).all()
    mapping = {text: index for index, text in enumerate(texts)}
    targets = embeddings[[mapping[text] for text in data["targets"]]].astype(np.float64)
    arrays = {
        condition: np.sum(embeddings[[mapping[text] for text in data["outputs"][condition]]].astype(np.float64) * targets, axis=1)
        for condition in manifest["controls"]
    }
    samples = np.random.default_rng(manifest["bootstrap"]["seed"]).integers(
        0, 400, size=(manifest["bootstrap"]["draws"], 400)
    )
    result = {
        "experiment_id": "NCM-090", "status": "COMPLETED", "epoch": 44,
        "update": 62260, "rows": 400, "evidence_label": manifest["evidence_label"],
        "selection_role": manifest["selection_role"], "manifest_sha256": sha(args.manifest),
        "parent_artifact": manifest["parent_artifact"], "scores": {},
        "paired_comparisons": {}, "per_group": {},
        "metric": {**manifest["metric"], "sentence_transformers_version": sentence_transformers.__version__,
                   "transformers_version": transformers.__version__, "torch_version": torch.__version__,
                   "unique_strings_encoded": len(texts), "max_observed_input_tokens": max(lengths),
                   "truncated_strings": 0},
        "strict_f1": data["strict_f1"], "collapse_diagnostics": data["collapse_diagnostics"],
        "no_training_or_generation": True, "formal_held_meg_claim": False,
    }
    bootstrap = {condition: values[samples].mean(1) for condition, values in arrays.items()}
    for condition, values in arrays.items():
        result["scores"][condition] = {
            "mean_cosine": float(values.mean()), "median_cosine": float(np.median(values)),
            "descriptive_paired_row_bootstrap_95ci": np.quantile(bootstrap[condition], [.025, .975]).tolist(),
        }
        if condition != "matched":
            difference = arrays["matched"] - values
            result["paired_comparisons"][condition] = {
                "difference": float(difference.mean()),
                "descriptive_paired_row_bootstrap_95ci": np.quantile(bootstrap["matched"] - bootstrap[condition], [.025, .975]).tolist(),
                "rows_matched_greater": int((difference > 0).sum()),
            }
    groups = np.asarray(data["groups"])
    for group in sorted(set(data["groups"])):
        mask = groups == group
        result["per_group"][group] = {
            "rows": int(mask.sum()), "scores": {condition: float(values[mask].mean()) for condition, values in arrays.items()},
            "matched_minus_shuffled": float((arrays["matched"] - arrays["shuffled"])[mask].mean()),
        }
    controls = [condition for condition in manifest["controls"] if condition != "matched"]
    strongest = max(controls, key=lambda condition: float(arrays[condition].mean()))
    result["sbert_strongest_control_diagnostic"] = {
        "control": strongest, "margin": float(arrays["matched"].mean() - arrays[strongest].mean()),
        "descriptive_paired_row_bootstrap_95ci": np.quantile(
            bootstrap["matched"] - np.stack([bootstrap[condition] for condition in controls]).max(0), [.025, .975]
        ).tolist(),
        "selection_role": "secondary diagnostic; strict content F1 remains primary",
    }
    row_path = output / "row_scores.json"
    row_path.write_text(json.dumps({condition: values.tolist() for condition, values in arrays.items()}) + "\n")
    result["row_scores_sha256"] = sha(row_path)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"scores": result["scores"], "matched_minus_shuffled": result["paired_comparisons"]["shuffled"],
                      "strongest": result["sbert_strongest_control_diagnostic"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
