"""Preflight, context-only asset views, and objective for the 20-epoch arms."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = "overnight_content20_v1"
ARMS = ("meg_margin", "prefix10_only", "suffix10_only")


def context_bounds(start, end, recording_samples, arm):
    if arm == "prefix10_only":
        requested = (start - 2500, start)
    elif arm == "suffix10_only":
        requested = (end, end + 2500)
    else:
        raise ValueError(arm)
    actual = (max(0, requested[0]), min(recording_samples, requested[1]))
    if actual[1] <= actual[0]:
        raise ValueError("empty context window")
    return requested, actual


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(path, pending=False):
    m = json.loads(Path(path).read_text())
    required = {"experiment_id", "stage", "question", "baseline", "principal_change",
                "parents", "data", "controls", "primary_metric", "completion_gate",
                "optimizer", "seeds", "wandb", "artifact_root", "trainable_parameters",
                "frozen_parameters", "text_exposure_policy", "no_exact_generation",
                "test_lock_state", "prerequisites", "arm", "architecture"}
    if required - m.keys():
        raise ValueError(f"missing fields {required - m.keys()}")
    if m.get("campaign") != CAMPAIGN or m["arm"] not in ARMS:
        raise ValueError("wrong campaign/arm")
    if not m["no_exact_generation"] or m["test_lock_state"] != "LOCKED_UNAVAILABLE":
        raise ValueError("forbidden input/test route")
    if (m["data"]["train_rows"], m["data"]["validation_rows"]) != (11315, 400):
        raise ValueError("population changed")
    if m["arms"] != ["temporal"]:
        raise ValueError("temporal memory required")
    if m["stage"] not in ("smoke", "capacity4", "capacity32", "full20"):
        raise ValueError("wrong stage")
    budget = {"smoke": 2, "capacity4": 5000, "capacity32": 10000, "full20": 28300}
    if m["completion_gate"]["updates"] != budget[m["stage"]]:
        raise ValueError("changed budget")
    if m["stage"] == "full20" and m["completion_gate"]["complete_epochs"] != 20:
        raise ValueError("twenty complete epochs required")
    if m["stage"] in ("capacity4", "capacity32"):
        expected = (.8, .5) if m["stage"] == "capacity4" else (.5, .25)
        if (m["success_gate"]["matched_strict_f1_min"],
            m["success_gate"]["worst_control_margin_min"]) != expected:
            raise ValueError("changed fitted gate")
    if m["parents"]["warm_snapshot"]["sha256"] != "7b778f6eca7e16c4cde7f19779238241538aa2c4370e1b9e634bf5e5359febac":
        raise ValueError("changed initialization")
    if m["objective"] != {"margin_weight": .2 if m["arm"] == "meg_margin" else 0., "margin": .2}:
        raise ValueError("changed objective")
    for name, record in m["parents"].items():
        if not Path(record["path"]).is_file() or sha(record["path"]) != record["sha256"]:
            raise ValueError(f"changed registered parent {name}")
    for record in m["prerequisites"].values():
        marker = Path(record["marker"])
        if not marker.is_file():
            if pending:
                continue
            raise ValueError(f"missing gate {marker}")
        if json.loads(marker.read_text()).get("status") not in record["allowed_status"]:
            raise ValueError(f"failed gate {marker}")
    selection = Path(m["data"]["selection_root"])
    ready = json.loads((selection / "READY.json").read_text())
    for name, digest in ready["files"].items():
        if sha(selection / name) != digest:
            raise ValueError(f"changed training selection {name}")
    if m["arm"] != "meg_margin":
        ready_path = Path(m["data"]["assets"]) / "READY.json"
        if ready_path.is_file():
            receipt = json.loads(ready_path.read_text())
            if receipt["status"] != "PASSED" or receipt["arm"] != m["arm"]:
                raise ValueError("invalid context asset audit")
            for name, digest in receipt["files"].items():
                if sha(ready_path.parent / name) != digest:
                    raise ValueError(f"changed context asset {name}")
        elif not pending:
            raise ValueError("context asset audit not completed")
    return m


def prepare_context(path):
    """Create metadata-only views; raw H5 recordings remain read-only."""
    import copy
    import h5py
    import numpy as np

    m = validate(path, pending=True)
    if m["arm"] == "meg_margin":
        return
    root = Path(m["data"]["assets"])
    if (root / "READY.json").is_file():
        validate(path, pending=True)
        return
    base = Path(m["data"]["base_assets"])
    signals = json.loads((base / "signals.json").read_text())
    train = np.load(Path(m["data"]["selection_root"]) / "train_indices.npy")
    held = np.load(base / "validation_indices.npy")
    allowed = sorted(set(map(int, train)) | set(map(int, held)))
    if len(train) != 11315 or len(held) != 400 or len(allowed) != 11715:
        raise ValueError("unexpected populations")
    sizes = {}
    clipped = []
    result = copy.deepcopy(signals)
    for i in allowed:
        row = result["rows"][i]
        source = signals["rows"][i]
        h5 = source["h5"]
        if h5 not in sizes:
            with h5py.File(h5, "r") as handle:
                if handle["data"].shape[0] != 306:
                    raise ValueError("MEG channel count")
                sizes[h5] = handle["data"].shape[1]
        (start, end), (actual_start, actual_end) = context_bounds(
            source["start_sample"], source["end_sample"], sizes[h5], m["arm"])
        if (start, end) != (actual_start, actual_end):
            clipped.append({"row": i, "requested": [start, end], "actual": [actual_start, actual_end]})
        row.update(start_sample=actual_start, end_sample=actual_end,
                   start_seconds=actual_start / 250., end_seconds=actual_end / 250.,
                   base_start_sample=source["start_sample"], base_end_sample=source["end_sample"])
    result["padded_samples"] = 2500
    root.mkdir(parents=True, exist_ok=True)
    for name in ("metadata.npz", "embedding_positions.npy", "embeddings_ada.npy", "validation_indices.npy"):
        target = root / name
        if not target.exists():
            target.symlink_to(base / name)
    (root / "signals.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    audit = {"status": "PASSED", "arm": m["arm"], "train_rows": 11315,
             "validation_rows": 400, "sample_frequency": 250, "padded_samples": 2500,
             "normalization": "unchanged training-only base statistics", "clipped_rows": clipped,
             "clipping_policy": "retain all rows, use available samples with true-length mask, right-zero-pad",
             "window": "10 seconds strictly before/after the original MEG crop; original crop entirely excluded",
             "protected_signals_read": False,
             "source_manifest_sha256": sha(base / "signals.json")}
    (root / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    files = {name: sha(root / name) for name in (
        "signals.json", "metadata.npz", "embedding_positions.npy", "embeddings_ada.npy",
        "validation_indices.npy", "audit.json")}
    (root / "READY.json").write_text(json.dumps(
        {"status": "PASSED", "arm": m["arm"], "files": files}, indent=2, sort_keys=True) + "\n")


def bootstrap_margin(result, seed, repetitions=2000):
    """Same paired row bootstrap, vectorized after the frozen row scorer."""
    import numpy as np
    from brainncm.strict_content_words import strict_content_overlap_metrics
    names = list(result["outputs"])
    values = np.asarray([[row["f1"] for row in strict_content_overlap_metrics(
        result["outputs"][name], result["targets"])["per_sample"]] for name in names])
    rng = np.random.default_rng(seed)
    means = np.asarray([values[:, rng.integers(0, values.shape[1], values.shape[1])].mean(1)
                        for _ in range(repetitions)])
    matched = names.index("matched")
    controls = [i for i in range(len(names)) if i != matched]
    margins = means[:, matched] - means[:, controls].max(1)
    return {"repetitions": repetitions, "seed": seed,
            "margin_ci95": np.quantile(margins, [.025, .975]).tolist(),
            "probability_margin_positive": float((margins > 0).mean())}
