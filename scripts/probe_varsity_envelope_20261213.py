"""CPU-only envelope readout from frozen varsity generator prefixes."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


T5_ROUTES = {"ada_8": (0, 8), "t5_12": (8, 20), "temporal_16": (20, 36)}
RECIPES = {
    "NCM-519": (
        29, "ae97d5e72ef3d6345586e7a05a0b33347b0ddbcf2518b2dfc045c3236b9ec0c2",
        "3ae714299b78f61e3761bb1604e8e2ad3e62e2731e1f1d2bc1c6c174b2b6ae33",
        {"ada_12": (0, 12), "qwen_12": (12, 24), "temporal_12": (24, 36)},
    ),
    "NCM-520": (
        31, "d18c90501c1115cf53a5dc9579ddb90690baa144587d81cef5d0e26a519ab8da",
        "ed9f923e4a219e7c1a0978b7c890c85761033d8da2a0da1bad00ff5898802221",
        T5_ROUTES,
    ),
    "NCM-523": (
        32, "e9f8e70d3d71575c4d7284ac780e70edf81e8ca637744ba29f55e8f005741704",
        "c7a719216a6e9dbd32b7820adc501900c0543d5c70623a0171ac7dd83c6a9576",
        T5_ROUTES,
    ),
    "NCM-526": (
        28, "717c3a91d3608e5f9aea3f9466780bded9c5a02c68f5668ad032e0cd72baf9a0",
        "74115817be8ccd8a1b4f7a8d720d9b38d742980964f628e4af448ee4b30dfc4c",
        T5_ROUTES,
    ),
}
AUDIO_SHA = "c71dceb6518ba426fce0436788137f6ab83d14d29cd9fc1f589bfd1918408a58"
AUDIO_AUDIT = Path("/data/engs-pnpl/glandau/MEG-any-signal/artifacts/MAS-301/WHOLE_UTTERANCE_TARGET_AUDIT.json")
WAV_ROOT = Path("/data/engs-pnpl/glandau/LibriBrain_stimuli")
TRAIN_ROWS = 2048


def envelope(audio):
    """Mean-centered log RMS over eight equal intervals of the whole WAV."""
    if audio.dtype.kind == "i":
        audio = audio.astype(np.float64) / -np.iinfo(audio.dtype).min
    elif audio.dtype == np.uint8:
        audio = (audio.astype(np.float64) - 128) / 128
    else:
        raise ValueError("Expected original integer PCM")
    if len(audio) < 8 or audio.ndim not in (1, 2):
        raise ValueError("Unexpected WAV shape")
    energy = np.array([10 * np.log10(np.mean(part**2) + 1e-12) for part in np.array_split(audio, 8)])
    centered = energy - energy.mean()
    return np.r_[centered, np.diff(centered)]


def read_wav(row):
    path = Path(row["candidate_wav"])
    if not path.resolve().is_relative_to(WAV_ROOT.resolve()) or (
        row["status"] != "PASSED_COMPLETE_UTTERANCE_TARGET_BOUNDARY_INFORMED"
        or row["target_kind"] != "COMPLETE_UTTERANCE_WAV"
        or row["source_start_frame"] != 0
    ):
        raise ValueError("Unexpected audio target scope")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["WAV_sha256"]:
        raise ValueError("Pinned WAV bytes changed")
    rate, audio = wavfile.read(io.BytesIO(payload))
    if (rate, len(audio)) != (row["source_sample_rate"], row["source_end_frame"]):
        raise ValueError("Pinned WAV extent changed")
    return rate, audio


def wav_target(row):
    _, audio = read_wav(row)
    return envelope(audio)


def new_routes(seed, routes):
    import torch
    from brainmagick.brain_model import ConformerBrainModel
    from brainncm.future_o768_equal_12_20261125 import EqualMixedPrefix
    from brainncm.ordered_prefix import PackedMEG

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        backbone = ConformerBrainModel(
            in_channels=306, out_channels=1536, n_subjects=1, dropout=.3,
            aggregation="attention", attention_heads=4, use_project_head=True, norm_type="batch",
            conformer_dim=192, conformer_layers=3, conformer_downsample=8,
            conformer_ff_mult=4, conformer_conv_kernel=31,
        )
    packed = PackedMEG(backbone, "ordered")
    if routes == T5_ROUTES:
        from brainncm.ada8_t5seq12_temp16_20261205 import SequencePrefix, SharedADASequence

        encoder = SharedADASequence(packed, seed)
        bridge = SequencePrefix(EqualMixedPrefix(seed), seed)
    else:
        from brainncm.dual_semantic36_runtime_20261203 import DualSemanticPrefix, SharedDualSemantic

        encoder = SharedDualSemantic(packed, seed)
        bridge = DualSemanticPrefix(EqualMixedPrefix(seed), seed)
    return encoder.eval().requires_grad_(False), bridge.eval().requires_grad_(False)


def load_routes(checkpoint, seed, routes):
    import torch

    encoder, bridge = new_routes(seed, routes)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)["models"]
    encoder.load_state_dict(weights["encoder"], strict=True)
    bridge.load_state_dict(weights["bridge"], strict=True)
    return encoder.eval().requires_grad_(False), bridge.eval().requires_grad_(False)


def extract(folder, rows, selected, encoder, bridge, rows_factory, routes, *,
            target_factory=wav_target, extra_features=None):
    import torch

    cohort = rows_factory(folder, selected)
    reader = cohort.reader
    if len(reader) != len(rows) or cohort.groups != [rows[i]["group"] for i in selected]:
        raise ValueError("Audio and varsity recording membership differ")
    features = {name: [] for name in routes}
    nuisance, targets, start_samples = [], [], []
    with torch.inference_mode():
        for start in range(0, len(selected), 8):
            indices = selected[start:start+8]
            lengths = []
            for offset, index in enumerate(indices):
                raw, audio = reader.rows[index], rows[index]
                if audio["row_id"] != f"{folder.name}:{index}" or any(
                    raw[k] != audio[k] for k in ("start_sample", "end_sample")
                ):
                    raise ValueError(f"Audio and MEG crop identities differ at {folder.name}/{index}")
                length = raw["end_sample"] - raw["start_sample"]
                lengths.append(length)
                nuisance.append([length/250., len(cohort.sentences[start+offset].split())])
                start_samples.append(raw["start_sample"])
                targets.append(target_factory(audio))
            signal = torch.from_numpy(np.stack([reader[i] for i in indices])).float()
            packed = encoder(signal, subjects=torch.zeros(len(indices), dtype=torch.long),
                             functional=False, segments_length=lengths)
            prefix, mask = bridge(packed)
            if prefix.shape[1:] != (512, 384) or not (~mask).sum(1).eq(36).all():
                raise ValueError("Unexpected frozen generator prefix layout")
            for name, (lo, hi) in routes.items():
                features[name].append(prefix[:, lo:hi].flatten(1).numpy())
            if extra_features is not None:
                for name, values in extra_features(signal, lengths).items():
                    features.setdefault(name, []).append(values)
            if start % 256 == 0:
                print(f"{folder.name}: {start+len(indices)}/{len(selected)}", flush=True)
    for handle in reader.files.values():
        handle.close()
    return ({name: np.concatenate(batches) for name,batches in features.items()}, np.asarray(targets),
            np.asarray(nuisance), np.asarray(cohort.groups), np.asarray(start_samples), cohort.sentences)


def summarize(y, pred):
    result = {}
    for name, window in (("slow_envelope", slice(0, 8)), ("envelope_change", slice(8, None))):
        target, estimate = y[:, window], pred[:, window]
        target_centered = target - target.mean(0)
        pred_centered = estimate - estimate.mean(0)
        variance = np.sum(target_centered**2)
        denom = np.sqrt(variance * np.sum(pred_centered**2))
        result[name] = {
            "r2": float(1 - np.sum((target-estimate)**2) / variance),
            "correlation": float(np.sum(target_centered * pred_centered) / denom) if denom else None,
        }
    return result


def evaluate(train, dev, donor, temporal_name):
    train_x, y, z, groups, _, _ = train
    dev_x, target, held_z, held_groups, starts, _ = dev
    if sorted(donor) != list(range(len(target))) or any(
        i == j or held_groups[i] != held_groups[j] for i,j in enumerate(donor)
    ):
        raise ValueError("Unexpected duration-matched donor assignment")
    folds = list(GroupKFold(n_splits=3).split(z, groups=groups))
    predictions, metrics = {}, {}
    for name in ("nuisance", *train_x):
        x = np.column_stack((z, train_x[name])) if name in train_x else z
        xdev = np.column_stack((held_z, dev_x[name])) if name in dev_x else held_z
        scores = {}
        for alpha in (10., 100., 1000.):
            errors = []
            for fit, held in folds:
                probe = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="lsqr", max_iter=250))
                probe.fit(x[fit], y[fit])
                errors.append(np.mean((probe.predict(x[held])[:, :8] - y[held, :8])**2))
            scores[alpha] = np.mean(errors)
        alpha = min(scores, key=scores.get)
        probe = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="lsqr", max_iter=250))
        predictions[name] = probe.fit(x, y).predict(xdev)
        metrics[name] = {"alpha": alpha, **summarize(target, predictions[name])}
        if name == temporal_name:
            predictions["duration_matched_temporal"] = probe.predict(np.column_stack((held_z, dev_x[name][donor])))
        print(f"Scored {name}", flush=True)
    metrics["duration_matched_temporal"] = summarize(target, predictions["duration_matched_temporal"])
    temporal = predictions[temporal_name]
    blocks = []
    for group in np.unique(held_groups):
        members = np.flatnonzero(held_groups == group)
        ordered = members[np.argsort(starts[members])]
        blocks.append(np.array_split(ordered, max(1, len(ordered)//12)))
    rng = np.random.default_rng(51929)
    draws = [np.concatenate([block[i] for block in blocks for i in rng.integers(len(block), size=len(block))])
             for _ in range(2000)]
    contrasts = {"slow_envelope": {}, "envelope_change": {}}
    for property_name, window in (("slow_envelope", slice(0, 8)), ("envelope_change", slice(8, None))):
        roi = target[:, window]
        for name, control in predictions.items():
            if name == temporal_name:
                continue
            delta = np.sum((roi-control[:, window])**2 - (roi-temporal[:, window])**2, axis=1)

            def contrast(indices):
                selected = roi[indices]
                return float(np.sum(delta[indices]) / np.sum((selected - selected.mean(0))**2))

            contrasts[property_name][name] = {
                "delta_r2": contrast(np.arange(len(roi))),
                "block_bootstrap_95": np.quantile([contrast(i) for i in draws], [.025, .975]).tolist(),
            }
    by_recording = {
        group: {name: summarize(target[held_groups == group], pred[held_groups == group])
                for name,pred in predictions.items()}
        for group in np.unique(held_groups)
    }
    return metrics, contrasts, by_recording


def main():
    import torch
    from train_principled import Rows
    from brainncm.dual_semantic36_runtime_20261203 import sha

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", choices=RECIPES, default="NCM-519")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    epoch, manifest_sha, model_sha, routes = RECIPES[args.experiment]
    temporal_name = next(name for name in routes if name.startswith("temporal_"))
    manifest_path = Path("experiment-manifests") / f"{args.experiment}.json"
    if sha(manifest_path) != manifest_sha or sha(AUDIO_AUDIT) != AUDIO_SHA:
        raise ValueError("Manifest or audited whole-utterance mapping changed")
    manifest = json.loads(manifest_path.read_text())
    artifact = Path(manifest["artifact_root"])
    checkpoint = artifact / f"model_epoch_{epoch:03d}.pt"
    identity = json.loads(checkpoint.with_suffix(".identity.json").read_text())
    panel_path = artifact / f"validation278_native_epoch_{epoch:03d}.json"
    panel = json.loads(panel_path.read_text())
    if identity["model_state_sha256"] != model_sha or panel["model_state_sha256"] != model_sha or (
        identity["manifest_sha256"] != manifest_sha or sha(checkpoint) != identity["checkpoint_sha256"]
    ):
        raise ValueError("Frozen varsity checkpoint identity changed")
    audit = json.loads(AUDIO_AUDIT.read_text())
    if audit["status"] != "PASSED_ALL_ORIGINAL_WHOLE_UTTERANCE_TARGETS" or audit["protected_data_opened"]:
        raise ValueError("Foreign or incomplete acoustic audit")
    asset = Path(manifest["data_root"])
    train_rows = audit["roles"]["train"]["rows"]
    dev_rows = audit["roles"]["validation"]["rows"]
    if len(train_rows) != 11092 or len(dev_rows) != 278 or [r["group"] for r in dev_rows] != panel["groups"]:
        raise ValueError("Different native varsity panel")
    seed = np.random.default_rng(51929)
    sample = sorted(seed.choice(len(train_rows), TRAIN_ROWS, replace=False).tolist())
    print("Verified frozen checkpoint and audio audit", flush=True)
    encoder, bridge = load_routes(checkpoint, manifest["seed"], routes)
    print("Loaded frozen encoder and bridge", flush=True)
    train = extract(asset / "train", train_rows, sample, encoder, bridge, Rows, routes)
    dev = extract(asset / "validation", dev_rows, list(range(len(dev_rows))), encoder, bridge, Rows, routes)
    if dev[-1] != panel["targets"]:
        raise ValueError("Archived varsity development references differ")
    metrics, contrasts, by_recording = evaluate(train, dev, panel["control_maps"]["duration_matched"], temporal_name)
    result = {
        "status": "COMPLETED_FROZEN_VARSITY_ENVELOPE_PROBE", "experiment": args.experiment, "epoch": epoch,
        "seed": manifest["seed"],
        "model_sha256": model_sha, "checkpoint_sha256": identity["checkpoint_sha256"],
        "manifest_sha256": manifest_sha, "audio_audit_sha256": AUDIO_SHA, "panel_sha256": sha(panel_path),
        "worker_sha256": sha(Path(__file__)), "development_rows": len(dev_rows),
        "train_rows": len(sample), "train_indices_sha256": hashlib.sha256(json.dumps(sample).encode()).hexdigest(),
        "whole_utterance_relative_time": True, "exact_playback_alignment_verified": False,
        "ncm_updates": 0, "decoder_loaded": False, "new_text_generations": 0, "protected_data_opened": False,
        "primary": f"slow_envelope_delta_r2_of_{temporal_name}_over_duration_and_word_count",
        "routes": routes, "metrics": metrics, "primary_target_contrasts": contrasts["slow_envelope"],
        "envelope_change_contrasts": contrasts["envelope_change"], "by_recording": by_recording,
    }
    temp = args.output.with_suffix(".partial")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
