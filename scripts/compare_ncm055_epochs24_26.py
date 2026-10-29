#!/usr/bin/env python3
"""Manifest-bound comparison of immutable NCM-055 epoch-24/26 outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path


CONTROLS = ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
EPOCHS = [24, 26]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def root_path():
    return Path(__file__).resolve().parents[1]


def validate(manifest_path):
    m = json.loads(manifest_path.read_text())
    assert m["experiment_id"] == "NCM-073"
    assert m["selection_role"] == "diagnostic_only_never_selects_or_stops"
    assert m["test_lock_state"] == "CLOSED"
    assert m["trainable_parameter_groups"] == []
    assert sha(__file__) == m["source"]["sha256"]
    assert sha(root_path() / "brainncm/strict_content_words.py") == m["strict_definition_sha256"]
    assert sha(Path(m["metric"]["model_snapshot"]) / "config.json") == m["metric"]["config_sha256"]
    data = {}
    for panel, rows in [("full400", 400), ("held94", 94)]:
        for epoch in EPOCHS:
            spec = m["parent_artifacts"][panel][str(epoch)]
            path = Path(spec["path"])
            assert sha(path) == spec["sha256"]
            d = json.loads(path.read_text())
            assert d["epoch"] == epoch
            assert d["update"] == spec["update"]
            assert len(d["targets"]) == rows
            assert d["manifest_sha256"] == spec["generation_manifest_sha256"]
            assert set(d["outputs"]) == set(CONTROLS)
            assert all(len(d["outputs"][c]) == rows for c in CONTROLS)
            data[(panel, epoch)] = d
        assert data[(panel, 24)]["targets"] == data[(panel, 26)]["targets"]
        assert data[(panel, 24)]["groups"] == data[(panel, 26)]["groups"]
    full = data[("full400", 24)]
    held = data[("held94", 24)]
    full_map = {(g, t): i for i, (g, t) in enumerate(zip(full["groups"], full["targets"]))}
    assert len(full_map) == 400
    held_indices = [full_map[(g, t)] for g, t in zip(held["groups"], held["targets"])]
    assert len(set(held_indices)) == 94
    for epoch in EPOCHS:
        for c in CONTROLS:
            expected = [data[("full400", epoch)]["outputs"][c][i] for i in held_indices]
            assert expected == data[("held94", epoch)]["outputs"][c]
    return m, data, held_indices


def strict_rows(outputs, targets):
    import sys
    sys.path.insert(0, str(root_path()))
    from brainncm.strict_content_words import strict_content_overlap_metrics
    return strict_content_overlap_metrics(outputs, targets)["per_sample"]


def selected_examples(d, rows):
    import numpy as np
    rank = sorted(range(len(rows)), key=lambda i: (-rows[i]["f1"], i))

    def repeats(i):
        words = d["outputs"]["matched"][i].lower().split()
        return sum(a == b for a, b in zip(words, words[1:]))

    bad = sorted((i for i in range(len(rows)) if rows[i]["f1"] == 0),
                 key=lambda i: (-repeats(i), i))[:2]
    out = []
    for category, indices in [("good", rank[:2]), ("medium", rank[199:201]), ("bad", bad)]:
        for i in indices:
            out.append({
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
        "positive_rows": sum(r["f1"] > 0 for r in rows),
        "positive_rate": sum(r["f1"] > 0 for r in rows) / len(rows),
        "median_f1": float(np.median([r["f1"] for r in rows])),
        "examples": out,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    m, data, held_indices = validate(args.manifest)
    if args.preflight_only:
        print("NCM-073 preflight passed", flush=True)
        return
    out_dir = Path(m["artifact_root"])
    out_path = out_dir / "result.json"
    if out_path.exists():
        raise FileExistsError(out_path)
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
    for epoch in EPOCHS:
        d = data[("full400", epoch)]
        for c in CONTROLS:
            print(f"Scoring epoch {epoch} {c}", flush=True)
            values = scorer.score(d["outputs"][c], d["targets"])
            rescaled = np.stack([v.cpu().numpy() for v in values], axis=1).astype(np.float64)
            raw = rescaled * (1 - baseline) + baseline
            assert np.isfinite(rescaled).all()
            arrays[(epoch, c)] = {"rescaled": rescaled, "raw": raw}

    strict = {}
    for panel in ["full400", "held94"]:
        for epoch in EPOCHS:
            d = data[(panel, epoch)]
            strict[(panel, epoch)] = {c: strict_rows(d["outputs"][c], d["targets"]) for c in CONTROLS}

    rng = np.random.default_rng(m["bootstrap"]["seed"])
    samples = {
        "full400": rng.integers(0, 400, size=(m["bootstrap"]["draws"], 400)),
        "held94": rng.integers(0, 94, size=(m["bootstrap"]["draws"], 94)),
    }
    panel_indices = {"full400": np.arange(400), "held94": np.asarray(held_indices)}
    result = {
        "experiment_id": m["experiment_id"],
        "status": "COMPLETED",
        "evidence_label": m["evidence_label"],
        "selection_role": m["selection_role"],
        "manifest_sha256": sha(args.manifest),
        "epochs": EPOCHS,
        "updates": {str(e): data[("full400", e)]["update"] for e in EPOCHS},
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
        "no_training_or_generation": True,
        "formal_held_meg_claim": False,
        "generation_caveat": m["generation_caveat"],
    }
    examples = {"selection_method": "NCM-070 deterministic convention", "full400": {}}
    row_scores = {}
    for panel in ["full400", "held94"]:
        idx = panel_indices[panel]
        n = len(idx)
        result["panels"][panel] = {"rows": n, "epochs": {}, "epoch26_minus_epoch24": {}}
        for epoch in EPOCHS:
            d = data[(panel, epoch)]
            epoch_result = {
                "strict_f1": d["strict_f1"],
                "strict_precision": d["strict_precision"],
                "strict_recall": d["strict_recall"],
                "primary_margin": d["margin"],
                "worst_control": d["worst_control"],
                "worst_control_f1": d["worst_control_f1"],
                "secondary_metrics": d["secondary_metrics"],
                "collapse_diagnostics": d["collapse_diagnostics"],
                "validation_teacher_forced_loss": data[("full400", epoch)]["validation_teacher_forced_loss"],
                "bertscore": {},
                "matched_vs_controls": {},
            }
            for c in CONTROLS:
                epoch_result["bertscore"][c] = {
                    scale: {name: float(arrays[(epoch, c)][scale][idx, i].mean())
                            for i, name in enumerate(["precision", "recall", "f1"])}
                    for scale in ["raw", "rescaled"]
                }
                if c != "matched":
                    epoch_result["matched_vs_controls"][c] = {}
                    for scale in ["raw", "rescaled"]:
                        diff = arrays[(epoch, "matched")][scale][idx, 2] - arrays[(epoch, c)][scale][idx, 2]
                        boot = diff[samples[panel]].mean(1)
                        epoch_result["matched_vs_controls"][c][f"bertscore_{scale}"] = {
                            "difference": float(diff.mean()),
                            "paired_row_bootstrap_95ci": np.quantile(boot, [.025, .975]).tolist(),
                            "rows_matched_greater": int((diff > 0).sum()),
                        }
                    s_match = np.asarray([r["f1"] for r in strict[(panel, epoch)]["matched"]])
                    s_control = np.asarray([r["f1"] for r in strict[(panel, epoch)][c]])
                    diff = s_match - s_control
                    boot = diff[samples[panel]].mean(1)
                    epoch_result["matched_vs_controls"][c]["strict_f1"] = {
                        "difference": float(diff.mean()),
                        "paired_row_bootstrap_95ci": np.quantile(boot, [.025, .975]).tolist(),
                        "rows_matched_greater": int((diff > 0).sum()),
                    }
            matched_rows = strict[(panel, epoch)]["matched"]
            epoch_result["matched_positive_content_rows"] = int(sum(r["f1"] > 0 for r in matched_rows))
            epoch_result["matched_positive_content_rate"] = epoch_result["matched_positive_content_rows"] / n
            epoch_result["matched_median_strict_f1"] = float(np.median([r["f1"] for r in matched_rows]))
            result["panels"][panel]["epochs"][str(epoch)] = epoch_result
            if panel == "full400":
                examples["full400"][str(epoch)] = selected_examples(d, matched_rows)

        delta = result["panels"][panel]["epoch26_minus_epoch24"]
        e24 = result["panels"][panel]["epochs"]["24"]
        e26 = result["panels"][panel]["epochs"]["26"]
        delta["strict_f1"] = {c: e26["strict_f1"][c] - e24["strict_f1"][c] for c in CONTROLS}
        delta["strict_precision"] = {c: e26["strict_precision"][c] - e24["strict_precision"][c] for c in CONTROLS}
        delta["strict_recall"] = {c: e26["strict_recall"][c] - e24["strict_recall"][c] for c in CONTROLS}
        delta["primary_margin"] = e26["primary_margin"] - e24["primary_margin"]
        delta["matched_positive_content_rows"] = e26["matched_positive_content_rows"] - e24["matched_positive_content_rows"]
        delta["matched_positive_content_rate"] = e26["matched_positive_content_rate"] - e24["matched_positive_content_rate"]
        delta["matched_secondary"] = {
            "all_word_macro_f1": e26["secondary_metrics"]["matched"]["all_word_macro_f1"] - e24["secondary_metrics"]["matched"]["all_word_macro_f1"],
            "wer": e26["secondary_metrics"]["matched"]["wer"] - e24["secondary_metrics"]["matched"]["wer"],
        }
        delta["matched_collapse"] = {
            k: e26["collapse_diagnostics"]["matched"][k] - e24["collapse_diagnostics"]["matched"][k]
            for k in ["adjacent_repeat_row_fraction", "unique_output_fraction", "effective_modes", "top1_fraction", "top10_fraction"]
        }
        delta["bertscore_f1"] = {
            c: {
                scale: e26["bertscore"][c][scale]["f1"] - e24["bertscore"][c][scale]["f1"]
                for scale in ["raw", "rescaled"]
            } for c in CONTROLS
        }
        for metric_name, values24, values26 in [
            ("strict_f1", np.asarray([r["f1"] for r in strict[(panel, 24)]["matched"]]),
             np.asarray([r["f1"] for r in strict[(panel, 26)]["matched"]])),
            ("bertscore_raw_f1", arrays[(24, "matched")]["raw"][idx, 2], arrays[(26, "matched")]["raw"][idx, 2]),
            ("bertscore_rescaled_f1", arrays[(24, "matched")]["rescaled"][idx, 2], arrays[(26, "matched")]["rescaled"][idx, 2]),
        ]:
            diff = values26 - values24
            boot = diff[samples[panel]].mean(1)
            delta.setdefault("paired_epoch_contrasts", {})[metric_name] = {
                "difference": float(diff.mean()),
                "paired_row_bootstrap_95ci": np.quantile(boot, [.025, .975]).tolist(),
                "rows_epoch26_greater": int((diff > 0).sum()),
            }
        hits24 = {i for i, r in enumerate(strict[(panel, 24)]["matched"]) if r["f1"] > 0}
        hits26 = {i for i, r in enumerate(strict[(panel, 26)]["matched"]) if r["f1"] > 0}
        delta["hit_set_transition"] = {
            "both": len(hits24 & hits26),
            "epoch24_only": len(hits24 - hits26),
            "epoch26_only": len(hits26 - hits24),
            "neither": n - len(hits24 | hits26),
        }

    (out_dir / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    for epoch in EPOCHS:
        row_scores[str(epoch)] = {
            c: {scale: values.tolist() for scale, values in arrays[(epoch, c)].items()}
            for c in CONTROLS
        }
    row_path = out_dir / "row_scores.json"
    row_path.write_text(json.dumps(row_scores) + "\n")
    result["row_scores_sha256"] = sha(row_path)
    result["examples_sha256"] = sha(out_dir / "examples.json")
    temp = out_path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temp.replace(out_path)
    print(json.dumps({"status": result["status"], "panels": result["panels"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
