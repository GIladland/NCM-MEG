#!/usr/bin/env python3
"""Actual production-body GPU proof for both shared-trunk dual-semantic arms.

Only original training32 rows are exposed. The technical full-epoch fixture is
compiled separately from the immutable scientific source, and cannot initialize
any later smoke, capacity or full-data stage.
"""

import copy
import json
import gc
import hashlib
import inspect
import os
from pathlib import Path
import pickle
import random
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor/ncm")]

ROWS = 32
BOUNDARIES = (2, 4)
DONORS = ("circular", "shuffled", "duration_matched")
CONDITIONS = ("matched", *DONORS, "absent", "mean_prediction")


def canonical_json(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def original_order_panel(panel, controls):
    expected = ['matched','circular','shuffled','duration_matched','absent','mean_prediction','frequency_prior']
    if controls != expected or set(panel['outputs']) != set(expected):
        raise ValueError('Original seven controls required')
    return {**panel,'outputs':{c:panel['outputs'][c] for c in controls}}


class NullRun:
    def __init__(self):
        self.summary = {}

    def define_metric(self, *args, **kwargs):
        pass

    def log(self, *args, **kwargs):
        pass

    def finish(self):
        pass


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError("Training32 proof site changed: " + before)
    return source.replace(before, after)


def technical_source(source):
    """Change fixture size and phase only in the isolated registered proof."""
    for before, after in (
        ("m['phase']!='full'", "m['phase']!='technical_training32'"),
        ("full=phase=='full'", "full=phase=='technical_training32'"),
        ("len(val)!=278", "len(val)!=32"),
        ("'validation_rows':278 if full else 0", "'validation_rows':32 if full else 0"),
        ("probe_indices=np.load(asset/'capacity32_indices.npy')", "probe_indices=np.arange(32)"),
        ("state['update']%50==0", "state['update']%1==0"),
        ("COMPLETED_FIXED40", "COMPLETED_TECHNICAL4"),
    ):
        source = replace_once(source, before, after)
    compile(source, "<dual-semantic36-training32-proof>", "exec")
    return source


def resize_function(function):
    source = inspect.getsource(function)
    if "278" not in source:
        raise ValueError("Expected a fixed complete-development helper")
    namespace = dict(inspect.unwrap(function).__globals__)
    exec(compile(source.replace("278", "32"), "<training32-helper>", "exec"), namespace)
    return namespace[function.__name__]


def rng_bytes(np, torch):
    return pickle.dumps((random.getstate(), np.random.get_state(),
                         torch.get_rng_state().numpy().tobytes(),
                         [v.cpu().numpy().tobytes() for v in torch.cuda.get_rng_state_all()]))


def rng_unchanged(checkpoint, np, torch):
    current = np.random.get_state()
    saved = checkpoint["numpy_rng"]
    cuda = torch.cuda.get_rng_state_all()
    return (random.getstate() == checkpoint["python_rng"]
            and current[0] == saved[0] and np.array_equal(current[1], saved[1])
            and current[2:] == saved[2:]
            and torch.equal(torch.get_rng_state(), checkpoint["torch_rng"])
            and len(cuda) == len(checkpoint["cuda_rng"])
            and all(torch.equal(a, b) for a, b in zip(cuda, checkpoint["cuda_rng"])))


def verify_pack(data, asset, np, torch):
    """Audit completed unfitted producer and actual cold/packed row equivalence."""
    from brainncm.load_ahead_20261130 import PackedSignals
    from monitor_epoch30_code_corruption import account
    from register_code_corruption import read, sha

    parent_dir = ROOT / "campaign-status/load_ahead_20261130"
    registration = read(parent_dir / "registration.json")
    producer = read(parent_dir / "cache_submission.json")["job_id"]
    if account(producer) != ("COMPLETED", "0:0"):
        raise ValueError("Original training-input producer must have completed0:0")
    cache = ROOT / "artifacts/clean11k_training_input_pack_20261130"
    ready = read(cache / "READY.json")
    if (ready["status"] != "PASSED_EXACT_TRAINING_INPUT_PACK"
            or str(ready["job_id"]) != str(producer)
            or ready["registration_sha256"] != sha(parent_dir / "registration.json")
            or ready["source_manifest_sha256"] != registration["scientific_manifests"]["NCM-435"]
            or ready["ordered_original_row_sha256"] != registration["expected_original_ordered_signal_sha256"]
            or ready["training_signals_sha256"] != registration["training_signals_sha256"]
            or sha(asset / "train/signals.json") != registration["training_signals_sha256"]
            or sha(asset / "train_indices.npy") != registration["training_indices_sha256"]
            or sha(cache / ready["file"]) != ready["file_sha256"]):
        raise ValueError("Packed MEG provenance, normalization, order or complete bytes changed")
    data.reader.limit = 0
    before = rng_bytes(np, torch)
    cold = [data[i] for i in range(ROWS)]
    data.reader.cache.clear()
    data.reader.cache_bytes = 0
    packed = np.load(cache / ready["file"], mmap_mode="r")
    data.reader = PackedSignals(data.reader, packed)
    for i, original in enumerate(cold):
        if not all(torch.equal(a, b) if torch.is_tensor(a) else a == b
                   for a, b in zip(original, data[i])):
            raise ValueError("Cold/packed tensor, ADA-label, index or length mismatch")
    if before != rng_bytes(np, torch):
        raise ValueError("Cold/packed reading changed training RNG")
    return cold, {"producer_job": producer, "producer_accounting": ["COMPLETED", "0:0"],
                  "READY_sha256": sha(cache / "READY.json"), "file_sha256": ready["file_sha256"],
                  "parity_rows": ROWS, "tensor_label_length_order_exact": True,
                  "RNG_unchanged": True, "all_original_training_row_digest_exact": True}


def gradient_norms(gradients, groups):
    result = {}
    offset = 0
    for key, params in groups.items():
        part = gradients[offset:offset + len(params)]
        offset += len(params)
        result[key] = sum(float(g.detach().float().square().sum()) for g in part if g is not None) ** .5
    return result


def verify_corruption_route(model, prediction, teacher):
    """Observe actual p05 training conditioning, retaining clean supervised IDs."""
    import torch
    from unittest.mock import patch
    import brainncm.direct_o768_p05_runtime as implementation
    from brainncm.principled_runtime import LEVELS, evaluation

    calls = []
    original = implementation.corrupt_conditioning_codes
    labels_before = teacher.detach().clone()

    def observe(labels, sizes, probability):
        if probability != .05 or not torch.equal(labels, labels_before.to(labels.device)):
            raise ValueError('Actual p05 route received changed supervised labels or coefficient')
        changed, telemetry = original(labels, sizes, probability=probability)
        if not torch.equal(changed[:, -LEVELS[-1]:], labels[:, -LEVELS[-1]:]):
            raise ValueError('Last-level IDs cannot be training conditioning inputs')
        calls.append({'probability': probability,
                      'changed_conditioning_ids': int((changed != labels).sum()),
                      'telemetry': telemetry})
        return changed, telemetry

    with evaluation(model.modules), torch.enable_grad():
        with patch.object(implementation, 'corrupt_conditioning_codes', observe):
            model.decoder.train()
            model.logits(prediction.detach(), teacher)
            if len(calls) != 1:
                raise ValueError('Expected one actual training-only p05 conditioning call')
            model.decoder.eval()
            model.logits(prediction.detach(), teacher)
            if len(calls) != 1:
                raise ValueError('Evaluation must not corrupt conditioning codes')
    if not torch.equal(teacher, labels_before):
        raise ValueError('Training conditioning corrupted the original supervised labels')
    return {'probability': .05, 'actual_training_corruption': calls[0],
            'clean_supervised_labels_preserved': True,
            'last_level_not_corrupted': True, 'eval_without_corruption': True}


def validate_target_lineage(registration=None, *, hash_payloads=True):
    """Audit receipts and training payloads only; never load development arrays."""
    from brainncm.ada_t5_sequence36_lineage_20261204 import validate_target_lineage as audit
    from register_code_corruption import sha
    result = audit(registration, hash_payloads=False)
    if hash_payloads:
        for descriptor in result["semantic_targets"].values():
            training = descriptor["training"]
            folder = Path(training["path"]).parent
            for field, path in (("sha256", Path(training["path"])),
                                ("row_ids_sha256", Path(training["row_ids_path"])),
                                ("metadata_sha256", Path(training["original_metadata_path"])),
                                ("source_indices_sha256", Path(training["original_source_indices_path"]))):
                if sha(path) != training[field]:
                    raise ValueError("Actual training supervision or original row identity changed: " + str(path))
    return {"status": "PASSED_TRAINING_ONLY_TARGET_ALIGNMENT",
            "training_only": True, "no_development_arrays_read": True,
            "rows": 11092, "dimensions": [12,512], **result}


def secondary_training_labels(manifest, data, positions, np, torch):
    """Select exact original local training rows, never a development label."""
    from brainncm.ada8_t5seq12_temp16_20261205 import load_target_cache
    descriptor = manifest["semantic_targets"]["training"]
    values, mapping = load_target_cache(descriptor)
    if values.shape != (11092, 12, 512):
        raise ValueError("Secondary supervision is not the complete original training cohort")
    selected = np.asarray(data.indices)[np.asarray(list(positions), dtype=int)]
    result = np.asarray(values[mapping[selected]], dtype=np.float32).copy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite training-only secondary labels")
    return torch.from_numpy(result)


def verify_target_free_generation(model, signals, lengths, primary, secondary):
    """Actual target perturbation cannot affect predictions or free generation."""
    import torch
    from brainncm.principled_runtime import evaluation
    with evaluation(model.modules):
        original_prediction = model.predict(signals, lengths)
        original = model.generate(original_prediction.cpu())
        # Labels may enter only supervised objectives. Alter both independently,
        # then check the exact same MEG-only generation route and model state.
        model.semantic_losses(original_prediction, primary.flip(0).to(model.device),
                              -secondary.to(model.device))
        after = model.predict(signals, lengths)
        regenerated = model.generate(after.cpu())
    if not torch.equal(original_prediction, after) or regenerated != original:
        raise ValueError("Text-derived training targets reached prediction or free generation")
    return {"primary_and_secondary_target_perturbation_exact": True,
            "generation_arguments": "MEG-predicted9216_vector_only"}


def verify_semantic_gradient_routes(model, signals, lengths, primary, secondary, *, teacher=None):
    import numpy as np
    import torch
    from brainncm.principled_runtime import evaluation
    groups = {"shared_trunk": model.encoder.shared_trunk_parameters(),
              "primary_head": model.encoder.primary_head_parameters(),
              "secondary_head": model.encoder.secondary_head_parameters(),
              "bridge": list(model.bridge.parameters()), "decoder": list(model.decoder.parameters())}
    params = [p for values in groups.values() for p in values]
    if len({id(p) for p in params}) != len(params):
        raise ValueError("Gradient route parameter groups overlap")
    norms = {}
    with evaluation(model.modules), torch.enable_grad():
        prediction = model.predict(signals, lengths)
        losses = model.semantic_losses(prediction, primary, secondary)
        for index, (name, loss) in enumerate(zip(("primary", "secondary"), losses)):
            gradients = torch.autograd.grad(loss, params, retain_graph=index == 0, allow_unused=True)
            values = gradient_norms(gradients, groups)
            own = name + "_head"
            other = "secondary_head" if name == "primary" else "primary_head"
            if (not all(np.isfinite(v) for v in values.values())
                    or values["shared_trunk"] <= 0 or values[own] <= 0
                    or any(values[key] != 0 for key in (other, "bridge", "decoder"))):
                raise ValueError("Semantic objective reached the wrong trunk/head/decoder route: " + name)
            norms[name] = values
    code_routes = None
    if teacher is not None:
        with evaluation(model.modules), torch.enable_grad():
            prediction = model.predict(signals, lengths)
            logits, _ = model.logits(prediction, teacher)
            nll, count = model.nll(logits, teacher)
            ce = model.aggregate_nll(nll, count)
            code_routes = gradient_norms(torch.autograd.grad(ce, params, allow_unused=True), groups)
            if not all(np.isfinite(value) and value > 0 for value in code_routes.values()):
                raise ValueError("Code CE must reach shared trunk, both semantic heads, bridge and decoder")
    return {"code_CE_gradient_norms": code_routes,
            "code_CE_all_routes_nonzero": code_routes is not None,
            "raw_objective_gradient_norms": norms, "trunk_and_own_head_nonzero": True,
            "other_head_bridge_decoder_gradient_zero": True, "mode": "eval_with_gradients", "temperature": .07}


def secondary_only_shuffle(prediction, donor_indices):
    """Registered negative control changes only the secondary predicted route."""
    import torch
    if prediction.ndim != 2 or prediction.shape[1] != 9216:
        raise ValueError("Expected primary1536|secondary12x512|temporal1536")
    donors = torch.as_tensor(donor_indices, dtype=torch.long, device=prediction.device)
    if donors.shape != (len(prediction),) or sorted(donors.tolist()) != list(range(len(prediction))):
        raise ValueError("Secondary-route donors must be a complete registered row permutation")
    altered = prediction.clone()
    altered[:, 1536:7680] = prediction[donors, 1536:7680]
    if not torch.equal(altered[:, :1536], prediction[:, :1536]) or not torch.equal(altered[:, 7680:], prediction[:, 7680:]):
        raise ValueError("Secondary control changed another route")
    return altered


def calibration_for_arms(campaign, registration):
    """One immutable before-stage calibration on a fixed actual training batch."""
    from register_code_corruption import read, sha, write_new
    import numpy as np
    import torch
    import train_principled as production
    from brainncm.ada8_t5seq12_temp16_20261205 import Models, FAMILIES, calibrate_semantic_weights
    from brainncm.principled_runtime import tensor_hash
    from train_capacity import set_seed
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise ValueError("Actual allocated CUDA worker required")
    target_audit = validate_target_lineage(registration)
    parent = read(ROOT / registration.get("base_NCM_manifest", "experiment-manifests/NCM-408.json"))
    asset = Path(parent["data_root"])
    ids = np.load(asset / "capacity32_indices.npy").astype(int)
    if len(ids) != ROWS or len(set(ids)) != ROWS:
        raise ValueError("Original training32 probe identity differs")
    data = production.Rows(asset / "train", ids)
    cold, pack = verify_pack(data, asset, np, torch)
    signals, primary, _, lengths = production.collate(cold)
    vocabulary = read(asset / "vocabulary.json")["words"]
    arms = {}
    common_initial = None
    common_counts = None
    device = torch.device("cuda")
    for arm, family in FAMILIES.items():
        manifest = campaign.calibration_manifest(arm)
        set_seed(82)
        model = Models(family, 82, ROOT, vocabulary, device)
        initial = {key: tensor_hash(getattr(model, key)) for key in ("encoder", "bridge", "decoder")}
        counts = {key: sum(p.numel() for p in params if p.requires_grad) for key, params in model.groups.items()}
        if common_initial is not None and (initial != common_initial or counts != common_counts):
            raise ValueError("Arms differ in architecture, parameter count or complete initial state")
        common_initial, common_counts = initial, counts
        secondary = secondary_training_labels(manifest, data, range(ROWS), np, torch)
        before_rng = rng_bytes(np, torch)
        cal = calibrate_semantic_weights(model, signals, lengths, primary, secondary, baseline_weight=2.0)
        required = ("equal_head_shared_trunk_gradient_norms", "joint_shared_trunk_gradient_matches_baseline", "training_RNG_unchanged")
        if not all(cal.get(key) is True for key in required) or before_rng != rng_bytes(np, torch):
            raise ValueError("Shared-trunk calibration budget or training RNG was not preserved")
        coefficients = cal["coefficients"]
        if set(coefficients) != {"primary", "secondary"} or not all(np.isfinite(v) and v > 0 for v in coefficients.values()):
            raise ValueError("Semantic calibration coefficients must be finite positive static scalars")
        if initial != {key: tensor_hash(getattr(model, key)) for key in initial}:
            raise ValueError("Calibration changed model parameters or buffers")
        arms[arm] = {**cal, "initial_core": initial, "parameter_counts": counts,
                     "probe_original_training_indices": ids.tolist(),
                     "probe_rows": ROWS, "calibration_microbatch_rows": 8, "calibration_microbatches": 4, "mode": "eval_with_gradients", "optimizer_updates": 0}
        del model
        gc.collect()
        torch.cuda.empty_cache()
    calibration = {"status": "CALIBRATED_TRAINING32_ONLY", "utc": campaign.now(),
                   "registration_sha256": sha(campaign.OUT / "registration.json"),
                   "arms": arms, "targets_audit": target_audit, "pack": pack,
                   "cross_arm_parameter_and_initial_state_identity_exact": True,
                   "combined_gradient_budget": "actual_vector_norm_equal_to_original_ADAcontrastive2",
                   "equal_split": "equal_weighted_per_head_shared_trunk_gradient_norms",
                   "training_RNG_unchanged": True, "optimizer_updates": 0,
                   "development_opened": False, "protected_opened": False,
                   "GPU": torch.cuda.get_device_name(), "job_id": os.environ["SLURM_JOB_ID"]}
    write_new(campaign.OUT / "calibration.json", calibration)
    return calibration


def run_arm(arm, calibration):
    from register_code_corruption import read, sha, write_new
    import ada8_t5seq12_temp16_campaign_20261205 as campaign

    registration = campaign.verify_registration()
    receipt_path = campaign.OUT / ("proof_" + arm + ".json")
    if receipt_path.exists():
        raise FileExistsError("Preserve the existing production proof")

    import numpy as np
    import torch
    import train_ada8_t5seq12_temp16_20261205 as trainer
    import train_principled as production
    from brainncm.equal12_resident_execution_20261129 import ResidentObjects
    from brainncm.loss_dynamics_v2 import define_run_metrics, epoch_loss_dynamics_row, sampled_loss_dynamics_row
    from brainncm.principled_runtime import LEVELS, evaluation, tensor_hash
    from brainncm.future_o768_equal_12_20261125 import Models as OriginalNCM
    from brainncm.qwen8b_11k_metrics_20261130 import score_outputs, telemetry_row
    from brainncm.ada8_t5seq12_temp16_20261205 import Models, FAMILIES, prepare_training, verify_prefix_route
    from train_capacity import set_seed
    from train_dataset_indicator import contrastive

    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise ValueError("An actual allocated CUDA worker is required")
    FAMILY = FAMILIES[arm]
    if campaign.FAMILIES[arm] != FAMILY:
        raise ValueError("Wrong registered runtime family")
    torch.set_num_threads(4)
    device = torch.device("cuda")
    parent_path = ROOT / registration.get("base_NCM_manifest", "experiment-manifests/NCM-408.json")
    parent = read(parent_path)
    if (parent["family"] != "O768_EQUAL12_CC05_NOAUX" or parent["seed"] != 82
            or parent["confirmation_opened"] or parent["final_test_opened"]):
        raise ValueError("Wrong original clean NCM source identity")
    asset = Path(parent["data_root"])
    ids = np.load(asset / "capacity32_indices.npy").astype(int)
    if len(ids) != ROWS or len(set(ids)) != ROWS:
        raise ValueError("Original training32 fixture differs")
    data = production.Rows(asset / "train", ids)
    secondary_before_pack = secondary_training_labels(campaign.calibration_manifest(arm), data, range(ROWS), np, torch)
    cold, pack_receipt = verify_pack(data, asset, np, torch)
    secondary_after_pack = secondary_training_labels(campaign.calibration_manifest(arm), data, range(ROWS), np, torch)
    if not torch.equal(secondary_before_pack, secondary_after_pack):
        raise ValueError("Cold/packed secondary supervised label row alignment differs")
    pack_receipt["secondary_teacher_labels_exact"] = True
    vocabulary = read(asset / "vocabulary.json")["words"]

    set_seed(82)
    reference = OriginalNCM("O768_EQUAL12_CC05_NOAUX", 82, ROOT, vocabulary, device)
    original_vq = tensor_hash(reference.vq)
    set_seed(82)
    model = Models(FAMILY, 82, ROOT, vocabulary, device)
    initial = {k: tensor_hash(getattr(model, k)) for k in ("encoder", "bridge", "decoder")}
    if (initial != calibration["arms"][arm]["initial_core"]
            or model.initial_encoder_sha256 != read(asset / "fresh_encoder_seed82.json")["encoder_sha256"]
            or model.head is not None or model.vq is None or model.t5
            or tensor_hash(model.vq) != original_vq
            or any(p.requires_grad for p in model.vq.parameters())
            or set(model.groups) != {"conformer", "bridge", "decoder"}):
        raise ValueError("Cross-arm fresh initialization, frozen released VQ or module groups differ")
    parameter_counts = {k: sum(p.numel() for p in ps if p.requires_grad) for k, ps in model.groups.items()}
    signals, ada, _, lengths = production.collate(cold[:2])
    runtime_prefix = verify_prefix_route(model, signals, lengths, reference=reference)
    with evaluation(model.modules):
        route_prediction = model.predict(signals, lengths)
        if route_prediction.shape != (2, 9216):
            raise ValueError("Actual primary/secondary/temporal shapes differ")
        clean_prefix, clean_mask = model.bridge(route_prediction)
        shuffled_prefix, shuffled_mask = model.bridge(secondary_only_shuffle(route_prediction, [1, 0]))
        if (not torch.equal(clean_prefix[:, :8], shuffled_prefix[:, :8])
                or not torch.equal(clean_prefix[:, 20:], shuffled_prefix[:, 20:])
                or torch.equal(clean_prefix[:, 8:20], shuffled_prefix[:, 8:20])
                or not torch.equal(clean_mask, shuffled_mask)):
            raise ValueError("Secondary-route shuffle changed primary/temporal route or failed to change itself")
    runtime_prefix.update(all36_prefix_positions_active=True,
                          primary_secondary_temporal_shapes_exact=True,
                          zero_masked_padding=True,
                          secondary_route_shuffled_preserves_primary_temporal=True)
    del reference
    gc.collect()
    torch.cuda.empty_cache()
    teacher = model.labels(data.sentences[:2])
    # Text labels are created independently from each row route; no label or
    # target length is exposed to generation. Row tuple parity already covers
    # the paired ADA supervision, position and true signal lengths.
    cold_teachers = model.labels(list(data.sentences))
    packed_teachers = model.labels([data.sentences[int(data[i][2])] for i in range(ROWS)])
    if not torch.equal(cold_teachers, packed_teachers):
        raise ValueError("Cold/packed NCM training-code labels differ")
    pack_receipt["NCM_teacher_labels_exact"] = True
    params = [p for ps in model.groups.values() for p in ps]
    with evaluation(model.modules), torch.enable_grad():
        prediction = model.predict(signals, lengths)
        logits, _ = model.logits(prediction, teacher)
        nll, number = model.nll(logits, teacher)
        ce = model.aggregate_nll(nll, number)
        semantic_loss = contrastive(prediction[:, :1536], ada.to(device), .07)
        ce_gradients = gradient_norms(torch.autograd.grad(ce, params, retain_graph=True, allow_unused=True), model.groups)
        ada_gradients = gradient_norms(torch.autograd.grad(semantic_loss, params, allow_unused=True), model.groups)
        if (not all(np.isfinite(v) for v in [*ce_gradients.values(), *ada_gradients.values()])
                or min(ce_gradients.values()) <= 0 or ada_gradients["conformer"] <= 0
                or ada_gradients["bridge"] != 0 or ada_gradients["decoder"] != 0):
            raise ValueError("Code CE and ADA auxiliary gradient routes differ")
    secondary = secondary_training_labels(campaign.calibration_manifest(arm), data, range(2), np, torch)
    semantic_routes = verify_semantic_gradient_routes(model, signals, lengths, ada, secondary, teacher=teacher)
    target_free = verify_target_free_generation(model, signals, lengths, ada, secondary)
    with evaluation(model.modules):
        before = model.predict(signals, lengths)
        generated = model.generate(before.cpu())
        changed_teacher = torch.cat([
            (part + 1) % embedding.num_embeddings
            for part, embedding in zip(teacher.split(LEVELS, dim=1), model.vq.vq.embeddings)
        ], dim=1)
        model.logits(before, changed_teacher)
        if not torch.equal(before, model.predict(signals, lengths)) or model.generate(before.cpu()) != generated:
            raise ValueError("Teacher-label perturbation changed native prediction or generation")
    corruption_route = verify_corruption_route(model, before, teacher)
    if (initial != {k: tensor_hash(getattr(model, k)) for k in initial}
            or tensor_hash(model.vq) != original_vq):
        raise ValueError("Zero-update route checks mutated the fresh model")
    del model, prediction, logits, teacher, changed_teacher, params, ce, semantic_loss
    del cold_teachers, packed_teachers, nll, number
    gc.collect()
    torch.cuda.empty_cache()

    source = trainer.training_main()
    source_sha = hashlib.sha256(source.encode()).hexdigest()
    if source_sha != registration["transformed_main_sha256"]:
        raise ValueError("Registered production source differs")
    fixture_source = technical_source(source)
    compiled = compile(fixture_source, "<registered-dual-semantic36-training32>", "exec")
    work = campaign.OUT / ("technical_training32_" + arm)
    work.mkdir(exist_ok=False)
    dest = work / "actual-production"
    dest.mkdir()
    maps = production.maps_for(data)
    maps_path = work / "controls.json"
    write_new(maps_path, maps)
    # Root's pre-stage fixture is the exact proposed scientific recipe, before
    # any IDs are admitted. Its immutable fields are checked by the controller.
    fixture = copy.deepcopy(campaign.proof_manifest(arm))
    fixture.update(experiment_id="TECHNICAL_DUAL_SEMANTIC32_" + arm.upper(), family=FAMILY,
                   phase="technical_training32", updates=4, segment_ends=[2, 4],
                   training_rows=ROWS, validation_rows=ROWS, artifact_root=str(dest),
                   validation_controls_path=str(maps_path), profiles=["native"])
    fixture_path = work / "fixture.json"
    write_new(fixture_path, fixture)
    fixture_sha = sha(fixture_path)

    def guard(path):
        if Path(path) != fixture_path or sha(path) != fixture_sha or read(path) != fixture:
            raise ValueError("Foreign or mutated training-only proof fixture")
        return fixture

    def rows_factory(folder, indices=None):
        if Path(folder) not in (asset / "train", asset / "validation"):
            raise ValueError("Foreign proof data source")
        return data

    objects = ResidentObjects(rows_factory, Models)
    telemetry32 = resize_function(production.telemetry_row)

    def technical_telemetry(panel, epoch, update):
        result = telemetry32(panel, epoch, update)
        legacy = copy.deepcopy(panel)
        for field, value in panel["legacy_core_lexical_v1"].items():
            legacy[field] = value
        for group, part in legacy["per_group"].items():
            for field, value in panel["per_group"][group]["legacy_core_lexical_v1"].items():
                part[field] = value
        for key, value in telemetry32(legacy, epoch, update).items():
            if key.startswith("validation32/"):
                result[key.replace("validation32/", "validation32_legacy_v1/")] = value
        return result

    fake = types.ModuleType("wandb")
    fake.init = lambda **kwargs: NullRun()
    original_wandb = sys.modules.get("wandb")
    original_argv = sys.argv
    sys.modules["wandb"] = fake
    try:
        for start, end in ((0, 2), (2, 4)):
            namespace = dict(vars(production))
            namespace.update(trainer.proof_namespace())
            namespace.update(Rows=objects.rows, Models=objects.model, verify=guard,
                             prepare_training=prepare_training, score_outputs=score_outputs,
                             telemetry_row=technical_telemetry,
                             calculate_dev_objective=resize_function(trainer.calculate_dev_objective),
                             define_loss_dynamics_metrics=define_run_metrics,
                             epoch_loss_dynamics_row=epoch_loss_dynamics_row,
                             sampled_loss_dynamics_row=sampled_loss_dynamics_row)
            sys.argv = ["registered-NCM-dual-semantic36-training32-proof", "--manifest", str(fixture_path), "--end-update", str(end)]
            exec(compiled, namespace)
            namespace["main"]()
            runtime = read(dest / "runtime.json")
            if runtime["manifest_sha256"] != fixture_sha or runtime["start_update"] != start:
                raise ValueError("Actual trainer did not resume the exact own previous boundary")
            del namespace
            gc.collect()
    finally:
        sys.argv = original_argv
        if original_wandb is None:
            sys.modules.pop("wandb", None)
        else:
            sys.modules["wandb"] = original_wandb

    checkpoint = torch.load(dest / "resume.pt", map_location="cpu", weights_only=False)
    result = read(dest / "result.json")
    state = checkpoint["state"]
    if (objects.model_constructs != 1
            or not {"optimizer", "scheduler", "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "state"} <= checkpoint.keys()
            or checkpoint["manifest_sha256"] != fixture_sha or state["update"] != 4
            or state["epoch"] != 1 or state["cursor"] != 0 or state["order"]
            or checkpoint["scheduler"]["last_epoch"] != 4
            or not checkpoint["optimizer"]["state"]
            or max(float(value["step"]) for value in checkpoint["optimizer"]["state"].values()) != 4
            or not all(result["gradient_seen"].values())
            or result["status"] != "COMPLETED_TECHNICAL4"):
        raise ValueError("Actual optimizer/scheduler/resident/cursor continuation failed")
    if not (dest / "model_epoch_001.pt").is_file():
        raise ValueError("Completed early/odd epoch snapshot was not retained")
    model = next(iter(objects.models.values()))
    from brainncm.ada8_t5seq12_temp16_20261205 import targets_for_rows
    actual_secondary = targets_for_rows(model, data, torch.arange(ROWS), role="training").cpu()
    if not torch.equal(actual_secondary, secondary_before_pack):
        raise ValueError("Actual production secondary-target lookup differs from original cold/packed row labels")
    pack_receipt["production_secondary_target_lookup_exact"] = True
    hashes = {k: tensor_hash(getattr(model, k)) for k in ("encoder", "bridge", "decoder")}
    if checkpoint["models"].keys() != hashes.keys():
        raise ValueError("Checkpoint module set differs")
    for key, weights in checkpoint["models"].items():
        getattr(model, key).load_state_dict(weights, strict=True)
    if hashes != {k: tensor_hash(getattr(model, k)) for k in hashes}:
        raise ValueError("Exact generation-model reload differs")
    random.setstate(checkpoint["python_rng"])
    np.random.set_state(checkpoint["numpy_rng"])
    torch.set_rng_state(checkpoint["torch_rng"])
    torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    archived = read(dest / "validation278_native_epoch_001.json")
    loss = read(dest / "loss_epoch_001.json")
    if (loss["NCM_level_positions"] != list(LEVELS) or loss["reduction"] != "all200_code_position_mean"
            or archived["control_maps"] != maps or archived["targets"] != data.sentences
            or any(x["manifest_sha256"] != fixture_sha or x["update"] != 4 for x in (loss, archived))):
        raise ValueError("Same-checkpoint teacher masks, labels or archived identity differ")
    expected_losses = loss["validation278"]["pooled"]["absolute_NLL"]
    with evaluation(model.modules):
        chunks = []
        for i in range(0, ROWS, 8):
            batch, _, _, length = production.collate(cold[i:i + 8])
            chunks.append(model.predict(batch, length).cpu())
        prediction = torch.cat(chunks)
        mean = prediction.mean(0, keepdim=True)
        teachers = model.labels(data.sentences)

        def generate(values, force_null=False):
            return [text for i in range(0, len(values), 8)
                    for text in model.generate(values[i:i + 8], force_null=force_null, profile="native")]

        matched = generate(prediction)
        outputs = {"matched": matched, **{c: [matched[i] for i in maps[c]] for c in DONORS},
                   "absent": generate(prediction[:1], True) * ROWS,
                   "mean_prediction": generate(mean) * ROWS,
                   "frequency_prior": [read(asset / "frequency_prior.json")["text"]] * ROWS}
        if outputs != archived["outputs"]:
            raise ValueError("All-seven-control native generation changed after reload")
        for condition in CONDITIONS:
            values = prediction[maps[condition]] if condition in DONORS else prediction
            if condition == "mean_prediction":
                values = mean.expand(ROWS, -1)
            nlls, token_counts = [], []
            for i in range(0, ROWS, 8):
                labels = teachers[i:i + 8]
                logits, _ = model.logits(values[i:i + 8].to(device), labels,
                                         force_null=condition == "absent")
                nll, count = model.nll(logits, labels)
                nlls.append(nll.cpu())
                token_counts.append(count.cpu())
            nll, count = torch.cat(nlls), torch.cat(token_counts)
            if nll.shape != (ROWS, 9) or count.shape != (ROWS,) or not count.eq(200).all():
                raise ValueError("NCM nine-level loss rows or all200-position denominators differ")
            observed = {"aggregate": float(model.aggregate_nll(nll, count)),
                        "levels_or_token_row_mean": nll.mean(0).tolist(),
                        "denominator_positions_or_tokens": int(count.sum())}
            if observed != expected_losses[condition]:
                raise ValueError("Exact all-nine-level code CE reload differs: " + condition)
    route_path = dest / "secondary_route_shuffled_epoch_001.json"
    archived_route = read(route_path)
    with evaluation(model.modules):
        replayed_route = trainer.calculate_secondary_route_diagnostic(
            model, prediction, teachers, data, original_order_panel(archived, fixture["controls"]), loss["validation278"], maps["shuffled"])
    if any(canonical_json(archived_route.get(key)) != canonical_json(value) for key, value in replayed_route.items()):
        raise ValueError("Predicted secondary-route-only control outputs or all-nine-level loss reload differs")
    if (archived_route["primary_panel_sha256"] != sha(dest / "validation278_native_epoch_001.json")
            or archived_route["checkpoint_identity_sha256"] != sha(dest / "model_epoch_001.identity.json")
            or not archived_route["primary_semantic_and_temporal_unchanged"]
            or archived_route["permuted_prediction_slice"] != [1536, 7680]
            or archived_route["changes_primary_gate_or_original_controls"] is not False):
        raise ValueError("Secondary-route diagnostic is not bound to the same retained epoch and original controls")
    if not rng_unchanged(checkpoint, np, torch):
        raise ValueError("Frozen generation/loss probes consumed training RNG")

    if tensor_hash(model.vq) != original_vq:
        raise ValueError('Frozen released VQ/codebook state changed during production proof')
    if ("legacy_core_lexical_v1" not in archived
            or archived.get("content_metric_version") != "core_lexical_relational_v2"):
        raise ValueError('Both metric versions must be retained on the exact same outputs')
    receipt = {"status": "PASSED", "utc": campaign.now(), "sources": registration["sources"],
               "registration_sha256": sha(campaign.OUT / "registration.json"),
               "transformed_main_sha256": source_sha,
               "technical_source_sha256": hashlib.sha256(fixture_source.encode()).hexdigest(),
               "fixture_manifest_sha256": fixture_sha, "runtime_prefix": runtime_prefix,
               "parameter_counts": parameter_counts, "initial_core": initial,
               "arm": arm, "calibration": calibration["arms"][arm],
               "semantic_gradient_routes": semantic_routes, "target_free_routes": target_free,
               "initial_model_sha": hashlib.sha256(":".join(initial.values()).encode()).hexdigest(),
               "CE_gradient_norms": ce_gradients, "ADA_gradient_norms": ada_gradients,
               "training_p05_clean_labels_and_eval_without_corruption": corruption_route,
               "pack": pack_receipt, "actual_production_updates": 4, "resume_boundaries": [2, 4],
               "resident_model_constructs": objects.model_constructs,
               "resident_dataset_constructs": objects.row_constructs,
               "target_free_prediction_label_perturbation_exact": True,
               "all7control_generation_reload_exact": True,
               "frozen_VQ_unchanged": tensor_hash(model.vq) == original_vq,
               "all9level_control_loss_reload_exact": True,
               "secondary_route_shuffled_generation_and_loss_reload_exact": True,
               "secondary_route_diagnostic_sha256": sha(route_path),
               "both_metric_versions_in_scored_outputs": "legacy_core_lexical_v1" in archived
                    and archived.get("content_metric_version") == "core_lexical_relational_v2",
               "full_optimizer_scheduler_RNG_cursor_checkpoint": True,
               "early_odd_epoch_snapshot_retained": True, "gradient_seen": result["gradient_seen"],
               "production_panel_sha256": sha(dest / "validation278_native_epoch_001.json"),
               "production_loss_sha256": sha(dest / "loss_epoch_001.json"),
               "GPU": torch.cuda.get_device_name(), "job_id": os.environ["SLURM_JOB_ID"],
               "weights_promoted": False, "optimizer_updates_in_later_stages": 0,
               "development_opened": False, "protected_opened": False}
    write_new(receipt_path, receipt)
    print("DUAL_SEMANTIC32_ARM_PRODUCTION_PROOF_PASSED " + arm, flush=True)
    return receipt



def main():
    from register_code_corruption import sha, write_new
    import ada8_t5seq12_temp16_campaign_20261205 as campaign
    registration = campaign.verify_registration()
    if any((campaign.OUT / name).exists() for name in ("proof.json", "calibration.json")):
        raise FileExistsError("Preserve prior calibration/proof; no implicit technical retry")
    calibration = calibration_for_arms(campaign, registration)
    arms = {arm: run_arm(arm, calibration) for arm in campaign.ARMS}
    initial = [item["initial_core"] for item in arms.values()]
    counts = [item["parameter_counts"] for item in arms.values()]
    if any(item != initial[0] for item in initial) or any(item != counts[0] for item in counts):
        raise ValueError("Actual production arms differ in initial state or parameter count")
    receipt = {"status": "PASSED", "utc": campaign.now(), "sources": registration["sources"],
               "registration_sha256": sha(campaign.OUT / "registration.json"),
               "transformed_main_sha256": registration["transformed_main_sha256"],
               "calibration_sha256": sha(campaign.OUT / "calibration.json"), "arms": arms,
               "cross_arm_parameter_and_initial_state_identity_exact": True,
               "weights_promoted": False, "development_opened": False, "protected_opened": False,
               "optimizer_updates_in_later_stages": 0,
               "actual_production_updates_per_arm": 4,
               "job_id": os.environ["SLURM_JOB_ID"]}
    write_new(campaign.OUT / "proof.json", receipt)
    print("DUAL_SEMANTIC32_TWO_ARM_PRODUCTION_PROOF_PASSED", flush=True)


if __name__ == "__main__":
    main()
