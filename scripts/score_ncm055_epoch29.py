#!/usr/bin/env python3
"""Manifest-bound offline scoring of immutable NCM-055 epoch-29 outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path


CONTROLS = ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def root_path():
    return Path(__file__).resolve().parents[1]


def strict_rows(outputs, targets):
    import sys
    sys.path.insert(0, str(root_path()))
    from brainncm.strict_content_words import strict_content_overlap_metrics
    return strict_content_overlap_metrics(outputs, targets)["per_sample"]


def validate(path):
    m = json.loads(path.read_text())
    assert m["experiment_id"] == "NCM-074"
    assert m["selection_role"] == "diagnostic_only_never_selects_or_stops"
    assert m["test_lock_state"] == "CLOSED"
    assert m["trainable_parameter_groups"] == []
    assert sha(__file__) == m["source"]["sha256"]
    assert sha(root_path() / "brainncm/strict_content_words.py") == m["strict_definition_sha256"]
    assert sha(Path(m["metric"]["model_snapshot"]) / "config.json") == m["metric"]["config_sha256"]
    data = {}
    for panel, rows in [("full400", 400), ("held94", 94)]:
        spec = m["parent_artifacts"][panel]
        assert sha(spec["path"]) == spec["sha256"]
        d = json.loads(Path(spec["path"]).read_text())
        assert (d["epoch"], d["update"], len(d["targets"])) == (29, 41035, rows)
        assert d["manifest_sha256"] == spec["generation_manifest_sha256"]
        assert set(d["outputs"]) == set(CONTROLS)
        assert all(len(d["outputs"][c]) == rows for c in CONTROLS)
        data[panel] = d
    mapping = {(g, t): i for i, (g, t) in enumerate(zip(data["full400"]["groups"], data["full400"]["targets"]))}
    assert len(mapping) == 400
    held_indices = [mapping[(g, t)] for g, t in zip(data["held94"]["groups"], data["held94"]["targets"])]
    assert len(set(held_indices)) == 94
    for c in CONTROLS:
        assert [data["full400"]["outputs"][c][i] for i in held_indices] == data["held94"]["outputs"][c]
    return m, data, held_indices


def examples(d, rows):
    import numpy as np
    rank = sorted(range(400), key=lambda i: (-rows[i]["f1"], i))

    def repeats(i):
        words = d["outputs"]["matched"][i].lower().split()
        return sum(a == b for a, b in zip(words, words[1:]))

    bad = sorted((i for i in range(400) if rows[i]["f1"] == 0), key=lambda i: (-repeats(i), i))[:2]
    selected = []
    for category, indices in [("good", rank[:2]), ("medium", rank[199:201]), ("bad", bad)]:
        for i in indices:
            selected.append({
                "category": category,
                "row": i,
                "group": d["groups"][i],
                "reference": d["targets"][i],
                "generation": d["outputs"]["matched"][i],
                "strict_f1": rows[i]["f1"],
                "overlap": rows[i]["overlap_counts"],
                "adjacent_repeats": repeats(i),
            })
    return {
        "method": "two highest strict F1; two median ranked; two zero-F1 with most adjacent repeats; ties by row index",
        "positive_rows": int(sum(r["f1"] > 0 for r in rows)),
        "positive_rate": float(sum(r["f1"] > 0 for r in rows) / 400),
        "median_f1": float(np.median([r["f1"] for r in rows])),
        "examples": selected,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    m, data, held_indices = validate(args.manifest)
    if args.preflight_only:
        print("NCM-074 preflight passed", flush=True)
        return
    out_dir = Path(m["artifact_root"])
    out = out_dir / "result.json"
    if out.exists():
        raise FileExistsError(out)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import numpy as np
    import torch
    import bert_score
    import transformers
    from bert_score import BERTScorer

    torch.set_num_threads(m["metric"]["cpu_threads"])
    scorer = BERTScorer(
        model_type="roberta-large", num_layers=17, idf=False, lang="en",
        rescale_with_baseline=True, device="cpu", batch_size=32,
        nthreads=m["metric"]["cpu_threads"],
    )
    commit = getattr(scorer._model.config, "_commit_hash", None)
    assert commit == m["metric"]["model_revision"], commit
    baseline = scorer.baseline_vals.numpy().astype(np.float64)
    arrays = {}
    full = data["full400"]
    for c in CONTROLS:
        print("Scoring " + c, flush=True)
        values = scorer.score(full["outputs"][c], full["targets"])
        rescaled = np.stack([v.cpu().numpy() for v in values], axis=1).astype(np.float64)
        raw = rescaled * (1 - baseline) + baseline
        assert np.isfinite(rescaled).all()
        arrays[c] = {"raw": raw, "rescaled": rescaled}

    strict = {panel: {c: strict_rows(d["outputs"][c], d["targets"]) for c in CONTROLS} for panel, d in data.items()}
    rng = np.random.default_rng(m["bootstrap"]["seed"])
    samples = {
        "full400": rng.integers(0, 400, size=(m["bootstrap"]["draws"], 400)),
        "held94": rng.integers(0, 94, size=(m["bootstrap"]["draws"], 94)),
    }
    indices = {"full400": np.arange(400), "held94": np.asarray(held_indices)}
    result = {
        "experiment_id": m["experiment_id"],
        "status": "COMPLETED",
        "evidence_label": m["evidence_label"],
        "selection_role": m["selection_role"],
        "manifest_sha256": sha(args.manifest),
        "epoch": 29,
        "update": 41035,
        "panels": {},
        "metric": {
            **m["metric"],
            "hash_code": scorer.hash,
            "resolved_model_commit": commit,
            "bert_score_version": bert_score.__version__,
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "baseline_values": baseline.tolist(),
            "baseline_sha256": sha(scorer.baseline_path),
        },
        "generation_caveat": m["generation_caveat"],
        "no_training_or_generation": True,
        "formal_held_meg_claim": False,
    }
    for panel, d in data.items():
        idx = indices[panel]
        n = len(idx)
        panel_result = {
            "rows": n,
            "strict_f1": d["strict_f1"],
            "strict_precision": d["strict_precision"],
            "strict_recall": d["strict_recall"],
            "primary_margin": d["margin"],
            "worst_control": d["worst_control"],
            "worst_control_f1": d["worst_control_f1"],
            "secondary_metrics": d["secondary_metrics"],
            "collapse_diagnostics": d["collapse_diagnostics"],
            "positive_margin_groups": d["positive_margin_groups"],
            "per_group": d["per_group"],
            "bertscore": {},
            "matched_vs_controls": {},
            "positive_content_rows": {},
        }
        for c in CONTROLS:
            panel_result["bertscore"][c] = {
                scale: {name: float(arrays[c][scale][idx, i].mean()) for i, name in enumerate(["precision", "recall", "f1"])}
                for scale in ["raw", "rescaled"]
            }
            panel_result["positive_content_rows"][c] = int(sum(r["f1"] > 0 for r in strict[panel][c]))
            if c == "matched":
                continue
            panel_result["matched_vs_controls"][c] = {}
            for scale in ["raw", "rescaled"]:
                diff = arrays["matched"][scale][idx, 2] - arrays[c][scale][idx, 2]
                boot = diff[samples[panel]].mean(1)
                panel_result["matched_vs_controls"][c][f"bertscore_{scale}"] = {
                    "difference": float(diff.mean()),
                    "paired_row_bootstrap_95ci": np.quantile(boot, [.025, .975]).tolist(),
                    "rows_matched_greater": int((diff > 0).sum()),
                }
            sm = np.asarray([r["f1"] for r in strict[panel]["matched"]])
            sc = np.asarray([r["f1"] for r in strict[panel][c]])
            diff = sm - sc
            boot = diff[samples[panel]].mean(1)
            panel_result["matched_vs_controls"][c]["strict_f1"] = {
                "difference": float(diff.mean()),
                "paired_row_bootstrap_95ci": np.quantile(boot, [.025, .975]).tolist(),
                "rows_matched_greater": int((diff > 0).sum()),
            }
        panel_result["matched_positive_content_rows"] = panel_result["positive_content_rows"]["matched"]
        panel_result["matched_positive_content_rate"] = panel_result["matched_positive_content_rows"] / n
        panel_result["matched_median_strict_f1"] = float(np.median([r["f1"] for r in strict[panel]["matched"]]))
        result["panels"][panel] = panel_result

    ex = examples(full, strict["full400"]["matched"])
    (out_dir / "examples.json").write_text(json.dumps(ex, indent=2) + "\n")
    row_path = out_dir / "row_scores.json"
    row_path.write_text(json.dumps({c: {scale: values.tolist() for scale, values in scores.items()} for c, scores in arrays.items()}) + "\n")
    result["examples_sha256"] = sha(out_dir / "examples.json")
    result["row_scores_sha256"] = sha(row_path)
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temp.replace(out)
    print(json.dumps({"status": result["status"], "panels": result["panels"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
