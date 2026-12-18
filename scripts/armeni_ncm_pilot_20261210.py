"""Prepare the native Armeni pilot and expose gated proof/training entry points."""

import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor/ncm")]

from brainncm.armeni_ncm_data_20261204 import assert_role, sha, verify_ready
from brainncm.balanced16_40_training_source_20261203 import replace_once
from register_code_corruption import read, write_new

OUT = ROOT / "campaign-status/armeni_ncm_pilot_20261210"
RELEASE = ROOT / "artifacts/armeni_ncm_crop_20261210/sub-001"
PARENT = ROOT / "experiment-manifests/NCM-518.json"
MANIFEST = OUT / "pilot_manifest.json"
ASSET = OUT / "training_inputs"
RUN = ROOT / "artifacts/armeni_ncm_pilot_20261210"
SEED = 84
EPOCHS = 40
KEY = "sub001_ada12_temporal12_s84"
RECIPE = "ada12_temp12"
FAMILY = "ARMENI_NATIVE_EQUAL12_CC05_NOAUX"


def digest(source):
    return hashlib.sha256(source.encode()).hexdigest()


def source_for(recipe=RECIPE, *, technical=False):
    import varsity_campaign_20261205 as original
    from proof_ada8_t5seq12_temp16_20261205 import technical_source

    if recipe != RECIPE:
        raise ValueError("Unexpected Armeni recipe")
    source = original.source_for(recipe)
    if technical:
        source = technical_source(source)
    else:
        source = replace_once(source, "len(val)!=278", "len(val)!=m['validation_rows']")
        source = replace_once(source, "'validation_rows':278 if full else 0",
                              "'validation_rows':m['validation_rows'] if full else 0")
    source = source.replace("validation278", "validation_armeni").replace("loss278", "loss_armeni")
    source = source.replace("Complete validation_armeni required", "Complete Armeni development panel required")
    compile(source, "<armeni-native-production>", "exec")
    return source


def proof_source():
    import varsity_worker_20261205 as original

    source = inspect.getsource(original.proof)
    source = replace_once(source, "verify_pack,rng_unchanged", "rng_unchanged")
    source = replace_once(source, "data=p.Rows(asset/'train',ids)", "data=namespace(cell['recipe'])['Rows'](asset/'train',ids)")
    source = replace_once(source, "cold,pack=verify_pack(data,asset,np,torch)", "cold,pack=verify_native_pack(data, np, torch)")
    source = replace_once(source, "source=technical_source(c.source_for(cell['recipe']))", "source=source_for(cell['recipe'],technical=True)")
    source = replace_once(source, "calculate_dev_objective=resize_function(n['calculate_dev_objective'])",
                          "calculate_dev_objective=n['calculate_dev_objective']")
    source = source.replace("validation278", "validation_armeni")
    compile(source, "<armeni-native-proof>", "exec")
    return source


def verify_ancestry(manifest):
    for name, expected in manifest["sources"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Armeni source changed: {name}")
    for name, item in manifest["parents"].items():
        if sha(item["path"]) != item["sha256"]:
            raise ValueError(f"Released model parent changed: {name}")


def metadata_roles():
    import h5py

    datasets = {}
    identities = set()
    normalization = None
    for role, folder in (("training", "train"), ("development", "development")):
        manifest = read(RELEASE / folder / "signals.json")
        channel_names = manifest["channel_names"]
        if (manifest["native_channels"] != 269 or len(set(channel_names)) != 269
                or manifest["sfreq"] != 250 or manifest["padded_samples"] != 2500):
            raise ValueError("Unexpected native Armeni geometry")
        if normalization is None:
            normalization = manifest["normalizer"]
        if (manifest["normalizer"] != normalization or normalization["fitting_role"] != "training"
                or set(normalization["fitting_groups"]) != {f"sub-001/ses-{i:03d}" for i in range(1, 9)}):
            raise ValueError("Normalizer provenance must be the eight subject 001 training sessions")
        row_ids = set()
        ranges = {}
        for row in manifest["rows"]:
            assert_role(row["subject"], row["session"], row["role"])
            if row["subject"] != "001" or row["role"] != role or row["row_uid"] in row_ids:
                raise ValueError("Foreign or duplicate Armeni row")
            row_ids.add(row["row_uid"])
            ranges.setdefault(row["h5"], []).append(row)
        for path, rows in ranges.items():
            real = Path(path).resolve(strict=True)
            stat = real.stat()
            physical = (stat.st_dev, stat.st_ino)
            if RELEASE not in real.parents or physical in identities:
                raise ValueError("Foreign or aliased prepared signal file")
            identities.add(physical)
            with h5py.File(real, "r") as handle:
                data = handle["data"]
                if (data.shape[0] != 269 or data.attrs["sfreq"] != 250
                        or json.loads(data.attrs["channel_names"]) != channel_names
                        or data.attrs.get("layout") != "eligible_crop_chunks_original_sample_clock"):
                    raise ValueError("Prepared Armeni header differs")
                for row in rows:
                    if (not row["clock_verified"] or row["channel_names"] != channel_names
                            or not 0 <= row["start_sample"] < row["end_sample"] <= data.shape[1]
                            or row["end_sample"] - row["start_sample"] > 2500
                            or (row["file_bytes"], row["file_mtime_ns"]) != (stat.st_size, stat.st_mtime_ns)):
                        raise ValueError("Prepared Armeni crop differs")
        datasets[role] = manifest
    if datasets["training"]["channel_names"] != datasets["development"]["channel_names"]:
        raise ValueError("Native channel ordering differs by role")
    return datasets


def prepare():
    import numpy as np
    from brainncm.content_words_relational_v2 import content_tokens
    from brainncm.armeni_ncm_data_20261204 import Rows
    from collections import Counter
    from train_principled import maps_for

    if MANIFEST.exists() or ASSET.exists():
        raise FileExistsError("An Armeni preparation already exists")
    ready = verify_ready(RELEASE)
    roles = metadata_roles()
    train_rows = roles["training"]["rows"]
    dev_rows = roles["development"]["rows"]
    if (len(train_rows), len(dev_rows)) != (ready["training_rows"], ready["development_rows"]):
        raise ValueError("Release row counts differ")
    if len(train_rows) < 32 or len(dev_rows) < 2:
        raise ValueError("Insufficient independent training or development rows")
    train = Rows(RELEASE / "train")
    dev = Rows(RELEASE / "development")
    for dataset, rows in ((train, train_rows), (dev, dev_rows)):
        if (dataset.sentences != [row["text"] for row in rows]
                or dataset.groups != [row["group"] for row in rows]):
            raise ValueError("Native dataset text and MEG row identities differ")
        for index in (0, len(dataset) - 1):
            signal, ada, _, length = dataset[index]
            if signal.shape != (269, 2500) or ada.shape != (1536,) or not 0 < length <= 2500:
                raise ValueError("Actual model-facing loader check failed")
        dataset.reader.close()

    parent = read(PARENT)
    parents = {k: v for k, v in parent["parents"].items()
               if k.startswith("released_xsum") or k in {"xsum_manifest", "fresh_conformer_source"}}
    sources = dict(parent["sources"])
    for path in (Path(__file__), ROOT / "brainncm/armeni_equal12_runtime_20261204.py",
                 ROOT / "brainncm/armeni_ncm_data_20261204.py",
                 ROOT / "submit-jobs/armeni_ncm_pilot_gpu_20261210.sbatch"):
        sources[str(path.relative_to(ROOT))] = sha(path)
    updates = math.ceil(len(train_rows) / 8) * EPOCHS
    # Preserve the original shared ADA+temporal pilot learning-rate schedule.
    manifest = {
        "status": "PREPARED_NOT_SUBMITTED",
        "experiment_id": "ARMENI-SUB001-ADA12-TEMP12-S84",
        "family": FAMILY,
        "varsity_recipe": RECIPE,
        "phase": "full",
        "seed": SEED,
        "data_root": str(ASSET),
        "release": str(RELEASE),
        "release_sha256": sha(RELEASE / "READY.json"),
        "artifact_root": str(RUN),
        "training_rows": len(train_rows),
        "validation_rows": len(dev_rows),
        "native_channels": 269,
        "channel_names": roles["training"]["channel_names"],
        "validation_controls_path": str(ASSET / "validation_controls.json"),
        "updates": updates,
        "full_epochs": EPOCHS,
        "segment_ends": [*range(5000, updates, 5000), updates],
        "batch_size": 8,
        "profiles": ["native"],
        "controls": parent["controls"],
        "optimizer": parent["optimizer"],
        "conditioning_code_corruption": parent["conditioning_code_corruption"],
        "loss_telemetry": parent["loss_telemetry"],
        "coarse_wandb": None,
        "gate": None,
        "strict_weight": 0.,
        "parents": parents,
        "sources": sources,
        "production_sha256": digest(source_for()),
        "proof_sha256": digest(proof_source()),
        "wandb": {"entity": parent["wandb"]["entity"], "project": "BrainNCM_Armeni",
                  "run_id": "armeni-sub001-ada12-temporal12-seed84-v1",
                  "run_name": "Armeni sub001 | 12 ADA + 12 temporal | seed84"},
        "no_exact_generation": True,
        "confirmation_path": None,
    }
    verify_ancestry(manifest)
    # All generated control maps and the frequency prior are tied to the new split.
    token_lists = [content_tokens(s) for s in train.sentences]
    counts = Counter(word for row in token_lists for word in row)
    documents = Counter(word for row in token_lists for word in set(row))
    budget = max(1, int(np.median([len(row) for row in token_lists])))
    probe = read(RELEASE / "future_gate_indices.json")["capacity32_training_indices"]
    if len(probe) != 32 or len(set(probe)) != 32 or not all(0 <= i < len(train_rows) for i in probe):
        raise ValueError("Invalid training-only proof selection")
    ASSET.mkdir(parents=True, exist_ok=False)
    np.save(ASSET / "train_indices.npy", np.arange(len(train_rows), dtype=np.int64))
    np.save(ASSET / "capacity32_indices.npy", np.asarray(probe, dtype=np.int64))
    write_new(ASSET / "vocabulary.json", {"words": sorted(w for w, n in documents.items() if n >= 2)})
    write_new(ASSET / "frequency_prior.json", {"text": " ".join(w for w, _ in counts.most_common(budget))})
    write_new(ASSET / "validation_controls.json", maps_for(dev))
    manifest["derived_assets"] = {path.name: sha(path) for path in ASSET.iterdir()}
    write_new(MANIFEST, manifest)
    print(json.dumps({"manifest": str(MANIFEST), "updates": updates,
                      "training_rows": len(train_rows), "development_rows": len(dev_rows),
                      "status": manifest["status"]}))


def verify(path, *, require_proof=True):
    if Path(path).resolve() != MANIFEST:
        raise ValueError("Only the prepared Armeni manifest is supported")
    manifest = read(MANIFEST)
    if (manifest["release"] != str(RELEASE) or manifest["artifact_root"] != str(RUN)
            or manifest["family"] != FAMILY or manifest["seed"] != SEED or manifest["profiles"] != ["native"]
            or manifest["confirmation_path"] is not None or not manifest["no_exact_generation"]
            or manifest["production_sha256"] != digest(source_for())
            or manifest["proof_sha256"] != digest(proof_source())):
        raise ValueError("Armeni pilot manifest changed")
    verify_ancestry(manifest)
    if sha(RELEASE / "READY.json") != manifest["release_sha256"]:
        raise ValueError("Release identity changed")
    for name, expected in manifest["derived_assets"].items():
        if sha(ASSET / name) != expected:
            raise ValueError(f"Armeni derived asset changed: {name}")
    if require_proof:
        proof = read(OUT / KEY / "proof.json")
        if (proof["status"] != "PASSED" or proof["manifest_sha256"] != sha(MANIFEST)
                or proof["production_sha256"] != manifest["production_sha256"]
                or proof["actual_production_updates"] != 4
                or proof["weights_promoted"] or not proof["all7control_generation_reload_exact"]
                or not proof["all9level_control_loss_reload_exact"]):
            raise ValueError("Matching isolated native training proof required")
    return manifest


def verify_output_space(action, manifest):
    outstanding = sum(
        read(ROOT / relative)["outstanding_bytes"]
        for relative in (
            "campaign-status/t5_scaling_20261207/training_state.json",
            "campaign-status/t5_scaling_44k_20261208/training_state.json",
        )
    )
    # One immutable model per epoch, two resume copies during atomic writes,
    # and room for evaluation outputs. Proof weights live in their own folder.
    if action == "proof":
        reserve = 4 * 2**30
    else:
        completed = len(list(RUN.glob("model_epoch_*.identity.json"))) if RUN.exists() else 0
        reserve = max(0, manifest["full_epochs"] - completed) * 512 * 2**20 + 5 * 2**30
    if shutil.disk_usage(ROOT / "artifacts").free < 34 * 2**30 + outstanding + reserve:
        raise ValueError("Insufficient space for Armeni outputs and registered scaling checkpoints")


def namespace(recipe, manifest):
    from brainncm.armeni_equal12_runtime_20261204 import Models
    from brainncm.armeni_ncm_data_20261204 import Rows
    from brainncm.equal12_validation_objective_20261125 import calculate
    from brainncm.qwen8b_11k_metrics_20261130 import CONTROLS, score_outputs, telemetry_row
    import varsity_worker_20261205 as worker

    def factory(*args):
        return Models(*args, native_channels=manifest["native_channels"], channel_names=manifest["channel_names"])

    def rows(folder, indices=None):
        folder = Path(folder)
        if folder.parent != ASSET or folder.name not in ("train", "validation"):
            raise ValueError("Foreign Armeni dataset role")
        dataset = Rows(RELEASE / ("train" if folder.name == "train" else "development"), indices)
        if folder.name == "train":
            dataset.reader.limit = 12 * 2**30   # native float32 and existing padding
        return dataset

    def scored(*args):
        result = score_outputs(*args)
        for panel in (result, *result["per_group"].values()):
            f1 = panel["strict_f1"]
            worst = max(CONTROLS, key=f1.__getitem__)
            panel.update(worst_control=worst, worst_control_f1=f1[worst], margin=f1["matched"] - f1[worst])
        return result

    # The decorated function's module globals retain the exact original reduction.
    ns = dict(inspect.unwrap(calculate).__globals__)
    objective = inspect.getsource(calculate).replace("278", "len(rows)")
    exec(compile(objective, "<armeni-native-validation-objective>", "exec"), ns)

    def prepare_training(models, data, checked_manifest, output, identity):
        if data.reader.channels != 269 or checked_manifest["native_channels"] != 269:
            raise ValueError("Only native signal geometry is supported")

    result = worker.namespace(recipe)
    result.update(Models=factory, Rows=rows, score_outputs=scored,
                  telemetry_row=lambda *args: {
                      k.replace("validation278", "validation_armeni"): v for k, v in telemetry_row(*args).items()
                  },
                  prepare_training=prepare_training, calculate_dev_objective=ns["calculate"])
    return result


def verify_native_pack(data, np, torch):
    from proof_ada8_t5seq12_temp16_20261205 import rng_bytes

    before = rng_bytes(np, torch)
    data.reader.limit = 0
    cold = [data[i] for i in range(32)]
    data.reader.limit = 128 * 2**20
    warm = [data[i] for i in range(32)]
    if any(not torch.equal(a[0], b[0]) or not torch.equal(a[1], b[1]) or a[2:] != b[2:]
           for a, b in zip(cold, warm)) or before != rng_bytes(np, torch):
        raise ValueError("Native training-only cache altered tensors or RNG")
    return cold, {"cold_vs_cached_exact": True, "RNG_unchanged": True, "rows": 32, "channels": 269}


def gpu_action(action, end_update):
    from datetime import datetime, timezone
    import torch
    import varsity_worker_20261205 as worker

    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise ValueError("An allocated GPU is required")
    if "L40S" not in torch.cuda.get_device_name():
        raise ValueError("Expected the registered L40S profile")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(48)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = verify(MANIFEST, require_proof=action == "train")
    verify_output_space(action, manifest)
    ns_for = lambda recipe: namespace(recipe, manifest)
    if action == "proof":
        c = SimpleNamespace(OUT=OUT, verify=verify, read=read, write_new=write_new, sha=sha,
                            digest=digest, source_for=source_for, now=lambda: datetime.now(timezone.utc).isoformat())
        globals_for_proof = vars(worker) | {"c": c, "namespace": ns_for, "source_for": source_for,
                                           "verify_native_pack": verify_native_pack}
        exec(compile(proof_source(), "<armeni-training32-proof>", "exec"), globals_for_proof)
        return globals_for_proof["proof"]({"key": KEY, "recipe": RECIPE, "seed": SEED,
                                          "manifest": str(MANIFEST), "manifest_sha256": sha(MANIFEST)})
    if end_update not in manifest["segment_ends"]:
        raise ValueError("Supply a boundary from the prepared manifest")
    ns = ns_for(RECIPE)
    ns["verify"] = verify
    sys.argv = [sys.argv[0], "--manifest", str(MANIFEST), "--end-update", str(end_update)]
    exec(compile(source_for(), "<armeni-full-production>", "exec"), ns)
    ns["main"]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check-source", "prepare", "proof", "train"))
    parser.add_argument("--end-update", type=int)
    args = parser.parse_args()
    if args.action == "check-source":
        print(json.dumps({"production": digest(source_for()), "technical": digest(source_for(technical=True)),
                          "proof": digest(proof_source())}))
    elif args.action == "prepare":
        prepare()
    else:
        gpu_action(args.action, args.end_update)
