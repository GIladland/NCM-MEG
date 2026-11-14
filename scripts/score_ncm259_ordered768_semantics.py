#!/usr/bin/env python3
"""Frozen all400 semantic scoring for NCM-237 ordered768 checkpoints."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from bert_score import BERTScorer


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/NCM-259"
INPUTS = {
    "epoch16_update22640": ROOT / "campaign-status/ordered768_semantics_20261109/inputs/held_full_400_epoch_016.json",
    "epoch32_update45280": ROOT / "campaign-status/ordered768_semantics_20261109/inputs/held_full_400_epoch_032.json",
    "epoch37_update52355": ROOT / "campaign-status/ordered768_semantics_20261109/inputs/held_full_400_epoch_037.json",
}
EXPECTED = {
    "epoch16_update22640": "117549c9411e17e20df5cacbfc9b9300f199e5e03081af914bdf2459d0019023",
    "epoch32_update45280": "0034c513cd43445293274baf9e111350af0cc71d7842d8b2faf413e347cc5dce",
    "epoch37_update52355": "ac902814d46a2b147273b452598f5b3cc91fccd04877bd84a9f300d563d7daeb",
}
BERT = Path("/Users/gilad/.cache/huggingface/hub/models--roberta-large/snapshots/722cf37b1afa9454edce342e7895e588b6ff1d59")
MINILM = Path("/Users/gilad/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
CONDITIONS = ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ci(delta, seed=82, draws=20000):
    rng = np.random.default_rng(seed)
    vals = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, 1000):
        n = min(1000, draws - start)
        idx = rng.integers(0, len(delta), size=(n, len(delta)))
        vals[start:start + n] = delta[idx].mean(1)
    return [float(x) for x in np.quantile(vals, [0.025, 0.975])]


def minilm_embeddings(texts, tok, model, batch=32):
    rows = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch):
            enc = tok(texts[start:start + batch], padding=True, truncation=True,
                      max_length=256, return_tensors="pt")
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            rows.append(pooled.cpu().numpy())
    return np.concatenate(rows).astype(np.float64)


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    panels = {}
    for name, path in INPUTS.items():
        if sha(path) != EXPECTED[name]:
            raise ValueError(f"input hash mismatch: {name}")
        panel = json.loads(path.read_text())
        if len(panel["targets"]) != 400 or set(panel["outputs"]) != set(CONDITIONS):
            raise ValueError(f"incomplete panel: {name}")
        if any(len(panel["outputs"][c]) != 400 for c in CONDITIONS):
            raise ValueError(f"incomplete control: {name}")
        panels[name] = panel

    # Mandatory frozen-scorer replays.
    old_panel = json.loads((ROOT / "artifacts/NCM-206/validation400.json").read_text())
    old_bert = json.loads((ROOT / "artifacts/NCM-229/NCM-206_coarse_decoding_at_parent_update60000_rows.json").read_text())
    probes = [0, 17, 123, 399]
    bert = BERTScorer(model_type=str(BERT), num_layers=17, idf=False, lang="en",
                      rescale_with_baseline=False, device="cpu", batch_size=16, nthreads=4)
    fresh = bert.score([old_panel["outputs"]["matched"][i] for i in probes],
                       [old_panel["targets"][i] for i in probes], batch_size=4)[2].numpy()
    archived = np.asarray(old_bert["matched"], dtype=np.float64)[probes, 2]
    bert_replay_error = float(np.max(np.abs(fresh - archived)))
    if bert_replay_error > 2e-6:
        raise ValueError(f"BERTScore replay failed: {bert_replay_error}")

    tok = AutoTokenizer.from_pretrained(str(MINILM), local_files_only=True)
    mini = AutoModel.from_pretrained(str(MINILM), local_files_only=True).eval()
    old_mini = json.loads((ROOT / "artifacts/NCM-244/row_scores.json").read_text())
    probe_text = [old_panel["targets"][i] for i in probes] + [old_panel["outputs"]["matched"][i] for i in probes]
    pe = minilm_embeddings(probe_text, tok, mini, batch=8)
    mini_fresh = np.sum(pe[:4] * pe[4:], axis=1)
    mini_archived = np.asarray(old_mini["matched"], dtype=np.float64)[probes]
    mini_replay_error = float(np.max(np.abs(mini_fresh - mini_archived)))
    if mini_replay_error > 2e-6:
        raise ValueError(f"MiniLM replay failed: {mini_replay_error}")

    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "experiment_id": "NCM-259",
        "scope": "development-exposed historical400; scorer-only; no generation or fitting",
        "scorer_replay": {"bertscore_max_abs_error": bert_replay_error,
                           "minilm_max_abs_error": mini_replay_error},
        "checkpoints": {},
    }
    all_rows = {}
    for name, panel in panels.items():
        refs = panel["targets"]
        texts = refs + sum((panel["outputs"][c] for c in CONDITIONS), [])
        emb = minilm_embeddings(texts, tok, mini)
        ref_e = emb[:400]
        rows = {"bertscore_raw_f1": {}, "sbert_minilm_cosine": {}}
        for j, condition in enumerate(CONDITIONS):
            hyps = panel["outputs"][condition]
            rows["bertscore_raw_f1"][condition] = bert.score(hyps, refs, batch_size=16)[2].numpy().astype(float).tolist()
            h = emb[400 + j * 400:400 + (j + 1) * 400]
            rows["sbert_minilm_cosine"][condition] = np.sum(ref_e * h, axis=1).astype(float).tolist()
        summary = {"epoch": panel["epoch"], "update": panel["update"], "metrics": {}}
        for metric, values in rows.items():
            arrays = {c: np.asarray(v, dtype=np.float64) for c, v in values.items()}
            matched = arrays["matched"]
            controls = {}
            for c in CONDITIONS:
                if c == "matched":
                    continue
                delta = matched - arrays[c]
                controls[c] = {"control_mean": float(arrays[c].mean()),
                               "matched_minus_control": float(delta.mean()),
                               "paired_row_bootstrap_ci95": ci(delta)}
            summary["metrics"][metric] = {"matched_mean": float(matched.mean()), "controls": controls}
        result["checkpoints"][name] = summary
        all_rows[name] = rows
        print(name, json.dumps({m: {"matched": v["matched_mean"], "shuffled": v["controls"]["shuffled"]}
                                for m, v in summary["metrics"].items()}), flush=True)

    (OUT / "row_scores.json").write_text(json.dumps(all_rows, indent=2) + "\n")
    result["row_scores_sha256"] = sha(OUT / "row_scores.json")
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("result", OUT / "result.json", sha(OUT / "result.json"), flush=True)


if __name__ == "__main__":
    main()
