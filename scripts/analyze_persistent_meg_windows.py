#!/usr/bin/env python3
"""Metadata-only follow-up of frozen, development-exposed collapse diagnostics."""
import argparse
from collections import Counter
import datetime
import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EID = "NCM-157"
SOURCES = {
    "direct": "artifacts/NCM-138/result.json",
    "cross_run": "artifacts/NCM-140/result.json",
    "training": "artifacts/NCM-141/result.json",
    "rescue": "artifacts/NCM-139/update_030000/result.json",
}
ASSETS = "/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def validate():
    m = read(ROOT / "experiment-manifests/NCM-157.json")
    if m["experiment_id"] != EID or m["final_test_opened"] or m["trainable_parameters"]:
        raise ValueError("metadata-only boundary changed")
    for relative, digest in m["sources"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError("source changed: " + relative)
    return m


def register():
    path = ROOT / "experiment-manifests/NCM-157.json"
    if path.exists():
        raise FileExistsError(path)
    parent = read(ROOT / "experiment-manifests/NCM-141.json")
    m = {
        "schema": "brainncm_experiment_v1", "experiment_id": EID,
        "stage": "metadata-only-frozen-collapse-followup", "status": "REGISTERED",
        "registration_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "user_authorization": "User asks whether specific MEGs consistently collapse and what to do about them.",
        "question": "Do cached window duration/padding/voiced-span metadata distinguish the already frozen71 persistent collapse rows, conditional on recording?",
        "principal_change": "Metadata/scorer-only diagnosis; no change to any model, conditioning, training, decoding or selection.",
        "sources": {p: sha(ROOT / p) for p in [*SOURCES.values(), "scripts/analyze_persistent_meg_windows.py"]},
        "parents": {k: parent["parents"][k] for k in ("raw_signals_manifest", "raw_validation_indices")},
        "lineage": ["NCM-138", "NCM-139 fixed30000", "NCM-140 frozen cutoff", "NCM-141 training probe"],
        "artifact_root": str(ROOT / "artifacts/NCM-157"),
        "population": "Identical400 development-exposed rows; frozen71 versus other329; training512 summarized separately.",
        "data_fingerprint": sha(ROOT / SOURCES["direct"]),
        "features": ["duration_seconds", "padding_fraction", "voiced_fraction_of_window"],
        "analysis": "Report feature summaries and recording-conditioned midrank differences;5000 within-recording label permutations preserving71-set counts, seed82. Descriptive only; no causal/bad-signal claim.",
        "controls": ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"],
        "primary_metric": "Original strict content F1 minus strongest registered control unchanged; metadata association is diagnostic only.",
        "completion_gate": "Exactly400 metadata rows align by recording/target; all frozen summaries reconcile; all features and original controls preserved; HTML and JSON report.",
        "selection_rule": "Never fit from development IDs/references; no dropping rows, sampler weights, target prompts, generation or model selection.",
        "trainable_parameters": [], "optimizer": {"optimizer_updates": 0},
        "no_exact_generation": True, "test_lock_state": "LOCKED_UNAVAILABLE", "final_test_opened": False,
        "wandb": {"entry_role": "disabled", "reason": "Offline diagnostic; existing one-entry-per-experiment identities remain unchanged."},
    }
    write(path, m)
    print("Registered " + EID)


def export():
    import numpy as np
    m = validate()
    if ROOT != Path("/data/engs-pnpl/glandau/BrainNCM"):
        raise ValueError("metadata export requires original ARC asset paths")
    for value in m["parents"].values():
        if sha(value["path"]) != value["sha256"]:
            raise ValueError("asset fingerprint changed")
    source = read(Path(ASSETS) / "signals.json")
    ids = np.load(Path(ASSETS) / "validation_indices.npy", allow_pickle=False)
    audit = read(ROOT / SOURCES["direct"])
    if len(ids) != 400 or len(set(map(int, ids))) != 400:
        raise ValueError("wrong development population")
    rows = []
    for i, index in enumerate(ids):
        window = source["rows"][int(index)]
        old = audit["rows"][i]
        if window["group"] != old["group"] or window["sentence"] != old["reference"]:
            raise ValueError("metadata/diagnostic row identity differs")
        samples = int(window["end_sample"] - window["start_sample"])
        padded = int(source["padded_samples"])
        duration = samples / float(source["sample_frequency"])
        if samples <= 0 or samples > padded:
            raise ValueError("unexpected empty/truncated approved window")
        rows.append({"row": i, "source_index": int(index), "group": old["group"],
                     "duration_seconds": duration, "valid_samples": samples,
                     "padding_fraction": 1.0 - samples / padded,
                     "voiced_fraction_of_window": float(window["word_audio_seconds"]) / duration,
                     "source_word_count": int(window["word_count"])})
    write(ROOT / "artifacts/NCM-157/window_metadata.json", {
        "experiment_id": EID, "manifest_sha256": sha(ROOT / "experiment-manifests/NCM-157.json"),
        "raw_signal_values_read": False, "final_test_opened": False,
        "source_hashes": {k: v["sha256"] for k, v in m["parents"].items()}, "rows": rows,
    })
    print("Exported exactly400 window metadata rows; no raw signal values loaded")


def analyze():
    import numpy as np
    m = validate()
    out = ROOT / "artifacts/NCM-157"
    if (out / "result.json").exists():
        raise FileExistsError("completed report already exists")
    data = {key: read(ROOT / p) for key, p in SOURCES.items()}
    metadata = read(out / "window_metadata.json")
    # Local and ARC manifests have identical bytes; artifact root remains descriptive.
    if metadata["manifest_sha256"] != sha(ROOT / "experiment-manifests/NCM-157.json"):
        raise ValueError("metadata exported under another registration")
    if metadata["source_hashes"] != {k: v["sha256"] for k, v in m["parents"].items()}:
        raise ValueError("metadata lineage differs")
    audit = data["direct"]["rows"]
    groups = np.array([r["group"] for r in audit])
    flags = np.array([r["mode_collision_epochs"] >= 6 for r in audit])
    if len(audit) != 400 or flags.sum() != 71 or any(r["hit_epochs"] for r in audit if flags[r["row"]]):
        raise ValueError("frozen71 population changed")
    rows = metadata["rows"]
    if len(rows) != 400 or any(r["row"] != i or r["group"] != groups[i] for i, r in enumerate(rows)):
        raise ValueError("exported metadata order differs")
    group_ids = [np.flatnonzero(groups == g) for g in sorted(set(groups))]
    def summary(values):
        return {"mean": float(np.mean(values)), "median": float(np.median(values)),
                "q25": float(np.quantile(values, .25)), "q75": float(np.quantile(values, .75))}
    features = {}
    for feature in m["features"]:
        values = np.array([r[feature] for r in rows], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite metadata")
        ranks = np.zeros(400)
        for ids in group_ids:
            v = values[ids]
            ranks[ids] = ((v[None, :] < v[:, None]).sum(1) + .5 * (v[None, :] == v[:, None]).sum(1)) / len(v)
        observed = float(ranks[flags].mean() - ranks[~flags].mean())
        rng = np.random.default_rng(82)
        null = []
        for _ in range(5000):
            shuffled = flags.copy()
            for ids in group_ids:
                shuffled[ids] = rng.permutation(flags[ids])
            null.append(float(ranks[shuffled].mean() - ranks[~shuffled].mean()))
        features[feature] = {"persistent71": summary(values[flags]), "other329": summary(values[~flags]),
            "recording_conditioned_rank_difference": observed,
            "descriptive_permutation_95_range": np.quantile(null, [.025, .975]).tolist(),
            "descriptive_two_sided_tail_fraction": float((1 + sum(abs(v) >= abs(observed) for v in null)) / 5001),
            "per_recording": {str(groups[ids[0]]): {"rows": len(ids), "persistent_rows": int(flags[ids].sum()),
                "persistent": summary(values[ids][flags[ids]]), "other": summary(values[ids][~flags[ids]])} for ids in group_ids}}
    cross = data["cross_run"]["primary400"]
    names = cross["non_global_collapse_methods"]
    universal = [r for r in cross["row_details"] if len(r["persistent_methods"]) == len(names)]
    if len(universal) != cross["persistent_in_all_non_global_methods"]:
        raise ValueError("cross-run membership differs")
    methods = {k: {"window": v["epochs"], "persistent_mode_rows": v["persistent_mode_rows"],
                   "frozen71": v["direct_error_slice"]} for k, v in cross["methods"].items()}
    rescue = {k: {scope: {a: b for a, b in v[scope].items() if a != "details"}
                      for scope in ("fixed71", "other329")} for k, v in data["rescue"]["arms"].items()}
    training = {k: {a: b for a, b in v.items() if a != "rows"} for k, v in data["training"]["models"].items()}
    for row in rows:
        row.update(persistent_direct=bool(flags[row["row"]]),
                   mode_epochs=audit[row["row"]]["mode_collision_epochs"],
                   cross_run_persistent_methods=cross["row_details"][row["row"]]["persistent_methods"])
    result = {"experiment_id": EID, "status": "COMPLETED_METADATA_DIAGNOSTIC", "rows": rows,
        "manifest_sha256": sha(ROOT / "experiment-manifests/NCM-157.json"),
        "metadata_sha256": sha(out / "window_metadata.json"), "features": features,
        "direct_persistent_rows": 71, "direct_persistent_fraction": 71 / 400,
        "direct_always_mode_rows": sum(r["mode_collision_epochs"] == 8 for r in audit),
        "by_recording": dict(Counter(groups[flags])), "cross_run": methods,
        "universal_rows": universal, "universal_method_count": len(names),
        "rescue30k": rescue, "training_probe": training,
        "interpretation": "Persistent collapse is input-row associated and also present in training. Metadata associations cannot establish raw-MEG quality or causation; padding is mathematically determined by duration and is not independent evidence. Shared ancestors and correlated checkpoints limit generalization.",
        "next_actions": [
            "Keep the frozen71 as an evaluation-only slice for required60k ranking and new margin/content/MOTH results; count content rescue separately from mode escape, with all other329 checked for regressions.",
            "Complete the registered decoder-connected lexical supervision pair; it targets lexical gradients at the first generated queries rather than only upstream representations.",
            "If collapse persists, register a separate training-only wrong-mode unlikelihood arm: mine model-generated incorrect modes from training MEG, exempt correct common sentences, compare against the unchanged direct recipe and repeat independent fitted gates. No development IDs or outputs enter mining.",
            "Audit raw amplitude/channel validity using training-fixed QC only if needed; cached duration associations alone do not justify rejecting or correcting any MEG row.",
        ],
        "new_generations": 0, "optimizer_updates": 0, "new_wandb_entries": 0,
        "raw_signal_values_read": False, "final_test_opened": False, "scientific_promotion": False}
    write(out / "result.json", result)
    esc = lambda v: html.escape(str(v))
    body = '<!doctype html><meta charset="utf-8"><title>Persistent MEG collapse</title><style>body{max-width:1300px;margin:32px auto;padding:0 20px;font:16px/1.5 system-ui}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}.note{background:#eef3f8;padding:16px}</style><h1>Which MEG rows consistently collapse?</h1>'
    body += '<p class="note">All400 rows are development-exposed. Frozen direct window43–50:71/400 (17.75%) enter outputs shared by≥5 rows in≥6/8 epochs; zero content hits on these71 across the window. A no-hit row is not automatically collapsed. This report reads cached metadata and saved results only.</p>'
    body += '<h2>Across runs: same frozen71</h2><table><tr><th>Method / epoch window</th><th>Still persistently in modes</th><th>Ever content hit</th><th>Clean hit on≥2 epochs</th></tr>'
    for name, v in methods.items():
        s = v["frozen71"]
        body += '<tr>' + ''.join('<td>' + esc(x) + '</td>' for x in (name + ' / ' + str(v['window']), s['still_persistent_mode'], s['ever_hit'], s['clean_hit_at_least2_epochs'])) + '</tr>'
    body += '</table><p>Windows differ and checkpoints share ancestors. Globally collapsed methods provide no row-specific overlap evidence.</p><h2>Window metadata: persistent71 versus other329</h2><table><tr><th>Feature</th><th>71 median [IQR]</th><th>329 median [IQR]</th><th>Within-recording rank difference</th><th>Descriptive permutation95% range</th></tr>'
    for name, v in features.items():
        fmt = lambda s: f'{s["median"]:.3f} [{s["q25"]:.3f}, {s["q75"]:.3f}]'
        body += '<tr>' + ''.join('<td>' + esc(x) + '</td>' for x in (name, fmt(v['persistent71']), fmt(v['other329']), round(v['recording_conditioned_rank_difference'], 4), v['descriptive_permutation_95_range'])) + '</tr>'
    body += '</table><p>Padding is the inverse of duration under the fixed window; these are one association. No raw amplitude, channel-quality or encoder features were inspected. Three recordings and correlated checkpoints do not establish a causal explanation.</p><h2>Six rows persistent across all seven non-global methods</h2><table><tr><th>Zero-based row / recording</th><th>Reference (scorer only)</th><th>Direct dominant output</th><th>Temporal-margin dominant output</th></tr>'
    for row in universal:
        body += '<tr>' + ''.join('<td>' + esc(x) + '</td>' for x in (str(row['row']) + ' / ' + row['group'], row['reference'], row['methods']['direct']['dominant_generation'], row['methods']['temporal_margin']['dominant_generation'])) + '</tr>'
    body += '</table><h2>Training probe and30k rescue</h2><p>Direct training probe:56/512 hits (10.94%),104/512 in≥7-way output modes; content30k:29/512 hits (5.66%),206/512 in modes. These are fitted training diagnostics, not held-MEG evidence. The30k same-parent greedy, code/repetition ranking and lexical ranking each recover0/71 content hits, despite22/71 escaping shared modes. Escape alone is not success.</p><h2>Actions</h2><ol>'
    body += ''.join('<li>' + esc(v) + '</li>' for v in result['next_actions'])
    body += '</ol><p><a href="result.json">All400 row identities, metadata, provenance and original diagnostic summaries</a>. No rows become training weights or target prompts; all protected tests remain closed.</p>'
    (out / "report.html").write_text(body)
    print(json.dumps({"status": result["status"], "features": features, "report": str(out / "report.html")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "export", "analyze"))
    args = parser.parse_args()
    {"register": register, "export": export, "analyze": analyze}[args.mode]()
