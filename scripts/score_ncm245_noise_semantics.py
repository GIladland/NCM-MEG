#!/usr/bin/env python3
"""NCM246: frozen semantic scoring of NCM245 matched and duration-noise outputs."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from submit_joint_lexical import save
from validate_clean_direct import sha

MANIFEST = ROOT / "experiment-manifests/NCM-246.json"
OUT = ROOT / "artifacts/NCM-246"
INPUT = ROOT / "artifacts/NCM-245/generations.json"
ROBERTA = Path.home() / ".cache/huggingface/hub/models--roberta-large/snapshots/722cf37b1afa9454edce342e7895e588b6ff1d59"
MINILM = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ROBERTA_FILES = ["config.json", "model.safetensors", "merges.txt", "vocab.json", "tokenizer.json", "tokenizer_config.json"]
MINILM_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "1_Pooling/config.json"]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def model_hashes(root, names):
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing scorer files under {root}: {missing}")
    return {name: sha(root / name) for name in names}


def register():
    if MANIFEST.exists():
        raise FileExistsError("Preserve immutable NCM246 registration")
    generations = json.loads(INPUT.read_text())
    ncm245 = json.loads((ROOT / "artifacts/NCM-245/result.json").read_text())
    if (ncm245["status"] != "COMPLETED_REGISTERED_NEGATIVE_CONTROL"
            or ncm245["rows"] != 400 or len(generations["targets"]) != 400
            or ncm245["generations_sha256"] != sha(INPUT)
            or ncm245["final_test_opened"]):
        raise ValueError("NCM245 frozen population/result is incomplete or changed")
    controls = generations["outputs"]
    expected = ["matched", "duration_stat_matched_gaussian_noise"]
    if list(controls) != expected or any(len(controls[name]) != 400 for name in expected):
        raise ValueError("NCM245 controls are incomplete")
    manifest = {
        "experiment_id": "NCM-246",
        "registered_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "authorization": "User2026-11-08 requests varsity matched-minus-duration-noise uplift on all metrics.",
        "stage": "posthoc_frozen_metric_diagnostic",
        "candidate": ncm245["candidate"],
        "principal_change": "Score the fixed NCM245 matched and duration-stat-matched Gaussian-noise generations with the already registered frozen semantic recipes.",
        "trainable_parameter_groups": [],
        "optimizer_updates": 0,
        "new_generations": 0,
        "controls": expected,
        "fixed_inputs": {path: sha(ROOT / path) for path in [
            "artifacts/NCM-245/generations.json", "artifacts/NCM-245/result.json",
            "artifacts/NCM-245/worker_preflight.json", "experiment-manifests/NCM-245.json",
            "artifacts/NCM-229/result.json", "artifacts/NCM-229/scorer_seal.json",
            "experiment-manifests/NCM-229.json", "artifacts/NCM-244/result.json",
            "experiment-manifests/NCM-244.json"]},
        "sources": {"scripts/score_ncm245_noise_semantics.py": sha(Path(__file__))},
        "metrics": {
            "bertscore": {
                "model_id": "roberta-large", "revision": ROBERTA.name,
                "snapshot": str(ROBERTA), "asset_sha256": model_hashes(ROBERTA, ROBERTA_FILES),
                "layers": 17, "idf": False, "language": "en", "rescale_with_baseline": True,
                "report": ["raw_F1", "rescaled_F1"], "batch_size": 32,
            },
            "sentence_cosine": {
                "model_id": "sentence-transformers/all-MiniLM-L6-v2", "revision": MINILM.name,
                "snapshot": str(MINILM), "asset_sha256": model_hashes(MINILM, MINILM_FILES),
                "pooling": "checkpoint-defined attention-mask mean pooling then L2 normalization",
                "embedding_dimension": 384, "batch_size": 32,
            },
        },
        "replay_gates": {
            "bertscore_matched_raw_F1": "absolute error <=2e-6 from NCM229",
            "minilm_matched_mean_cosine": "absolute error <=2e-6 from NCM244",
        },
        "primary_metric": "Strict content matched-minus-duration-noise remains primary; semantic scores are diagnostic.",
        "resources": {"cpus": 4, "gpus": 0, "network": "OFFLINE", "execution": "local frozen CPU scorers"},
        "artifact_root": "artifacts/NCM-246",
        "wandb": {"entry_role": "no_new_run_scorer_only"},
        "completion_gate": "All400 rows in both fixed conditions; finite row scores; frozen assets; matched replay within tolerance; no truncation.",
        "test_lock_state": "CLOSED",
        "final_test_opened": False,
        "public_pretraining_text_exposure": "UNKNOWN",
    }
    save(MANIFEST, manifest)
    print(json.dumps({"status": "REGISTERED", "experiment": "NCM-246", "manifest_sha256": sha(MANIFEST)}))


def validate():
    manifest = json.loads(MANIFEST.read_text())
    for relative, digest in {**manifest["sources"], **manifest["fixed_inputs"]}.items():
        if sha(ROOT / relative) != digest:
            raise ValueError("Source/input drift: " + relative)
    for spec in manifest["metrics"].values():
        model = Path(spec["snapshot"])
        for name, digest in spec["asset_sha256"].items():
            if sha(model / name) != digest:
                raise ValueError("Scorer asset drift: " + str(model / name))
    data = json.loads(INPUT.read_text())
    if len(data["targets"]) != 400:
        raise ValueError("NCM245 population changed")
    return manifest, data


def run():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import numpy as np
    import torch
    import transformers
    import bert_score
    import sentence_transformers
    from bert_score import BERTScorer
    from sentence_transformers import SentenceTransformer

    manifest, data = validate()
    OUT.mkdir(exist_ok=True)
    result_path = OUT / "result.json"
    if result_path.exists():
        prior = json.loads(result_path.read_text())
        if prior["manifest_sha256"] != sha(MANIFEST):
            raise ValueError("Existing result belongs to another registration")
        print("ALREADY_COMPLETED")
        return
    torch.manual_seed(246)
    torch.set_num_threads(4)
    names = manifest["controls"]
    targets = data["targets"]
    outputs = data["outputs"]

    bert_spec = manifest["metrics"]["bertscore"]
    # Keep the canonical model id so bert-score can resolve its packaged
    # English rescaling baseline; offline mode still binds the pinned snapshot.
    scorer = BERTScorer(model_type="roberta-large", num_layers=17,
        idf=False, lang="en", rescale_with_baseline=True, device="cpu",
        batch_size=32, nthreads=4)
    if scorer._model.training:
        raise ValueError("BERTScore model not in eval mode")
    baseline = float(scorer.baseline_vals[2])
    bert_rows = {}
    bert_summary = {}
    for name in names:
        _, _, scaled = scorer.score(outputs[name], targets, batch_size=32, verbose=True)
        scaled = scaled.detach().cpu().numpy().astype(np.float64)
        raw = scaled * (1 - baseline) + baseline
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite BERTScore")
        bert_rows[name] = {"raw_F1": raw.tolist(), "rescaled_F1": scaled.tolist()}
        bert_summary[name] = {"raw_F1": float(raw.mean()), "rescaled_F1": float(scaled.mean())}

    mini_spec = manifest["metrics"]["sentence_cosine"]
    mini = SentenceTransformer(mini_spec["snapshot"], device="cpu", local_files_only=True)
    mini.eval()
    if mini.get_sentence_embedding_dimension() != 384:
        raise ValueError("MiniLM dimension changed")
    texts = list(dict.fromkeys(targets + [text for name in names for text in outputs[name]]))
    lengths = [len(mini.tokenizer.encode(text, add_special_tokens=True, truncation=False)) for text in texts]
    if max(lengths) > mini.max_seq_length:
        raise ValueError("Unexpected MiniLM truncation")
    embeddings = mini.encode(texts, batch_size=32, show_progress_bar=False,
        normalize_embeddings=True, convert_to_numpy=True, device="cpu")
    if not np.isfinite(embeddings).all():
        raise ValueError("Nonfinite MiniLM embeddings")
    lookup = {text: i for i, text in enumerate(texts)}
    reference = embeddings[[lookup[text] for text in targets]].astype(np.float64)
    mini_rows = {}
    mini_summary = {}
    for name in names:
        generated = embeddings[[lookup[text] for text in outputs[name]]].astype(np.float64)
        values = np.sum(generated * reference, axis=1)
        mini_rows[name] = values.tolist()
        mini_summary[name] = {"mean_cosine": float(values.mean()), "median_cosine": float(np.median(values))}

    prior_bert = json.loads((ROOT / "artifacts/NCM-229/result.json").read_text())
    prior_panel = prior_bert["panels"]["NCM-206 coarse decoding at parent update60000"]
    prior_bert_matched = prior_panel["scores"]["matched"]["raw_F1"]
    prior_mini = json.loads((ROOT / "artifacts/NCM-244/result.json").read_text())["controls"]["matched"]["mean_cosine"]
    replay = {
        "bertscore_matched_raw_F1_absolute_error_from_NCM229": abs(bert_summary["matched"]["raw_F1"] - prior_bert_matched),
        "minilm_matched_mean_cosine_absolute_error_from_NCM244": abs(mini_summary["matched"]["mean_cosine"] - prior_mini),
    }
    if replay["bertscore_matched_raw_F1_absolute_error_from_NCM229"] > 2e-6:
        raise ValueError("BERTScore matched replay failed")
    if replay["minilm_matched_mean_cosine_absolute_error_from_NCM244"] > 2e-6:
        raise ValueError("MiniLM matched replay failed")
    uplift = {
        "bertscore_raw_F1_matched_minus_noise": bert_summary["matched"]["raw_F1"] - bert_summary[names[1]]["raw_F1"],
        "bertscore_rescaled_F1_matched_minus_noise": bert_summary["matched"]["rescaled_F1"] - bert_summary[names[1]]["rescaled_F1"],
        "minilm_cosine_matched_minus_noise": mini_summary["matched"]["mean_cosine"] - mini_summary[names[1]]["mean_cosine"],
    }
    save(OUT / "row_scores.json", {"bertscore": bert_rows, "minilm_cosine": mini_rows})
    result = {
        "experiment_id": "NCM-246", "status": "COMPLETED_FROZEN_SEMANTIC_COMPARISON",
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "manifest_sha256": sha(MANIFEST), "candidate": manifest["candidate"], "rows": 400,
        "conditions": {name: {"bertscore": bert_summary[name], "minilm": mini_summary[name]} for name in names},
        "uplift": uplift, "replay": replay,
        "runtime": {"torch": torch.__version__, "transformers": transformers.__version__,
            "bert_score": bert_score.__version__, "sentence_transformers": sentence_transformers.__version__,
            "bertscore_hash": scorer.hash, "bertscore_baseline_F1": baseline,
            "minilm_max_seq_length": mini.max_seq_length, "max_input_tokens": max(lengths),
            "unique_strings_encoded": len(texts)},
        "row_scores_sha256": sha(OUT / "row_scores.json"),
        "new_generations": 0, "optimizer_updates": 0, "final_test_opened": False,
        "formal_scientific_promotion": False,
    }
    save(result_path, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    register() if args.register else run()
