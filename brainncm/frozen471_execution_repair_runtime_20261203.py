"""Conditional exact-source execution repair and immutable train-prediction retention.

This module admits no job and offers no cache read/adoption path. The prediction
payload contains only already-computed training MEG predictions and their mean;
full post-pass RNG states live in a distinct file. Existing scientific sources,
labels, generation inputs, schedules, controls, equality gates and statistics are
preserved by exact-site composition against one immutable source SHA.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import random
import zipfile


BASE_RUNNER_SHA256 = "f848b3c33acd5fa380b40b478507df01a0a831f580bd06d7a97760ca568fd5f1"
PROFILE = "original_no_grad_constructor_flags_v1"
TRAIN_ROWS = 11092
PREDICTION_WIDTH = 3072
MODEL_SHA256 = "0f15e4dd7e5255947ef9d8f986a0c52451c6ffe7ea1ccfcbde35f1afe497eacc"
PARENT_SHA256 = "a55ca3fad70f3f27d8c093938eb6d80ed01d82bc94f60eba32b28a226c883767"
VQ_SHA256 = "50fc5680ce0fb3c82764d865243a2e509d8f16dd8c051113b16080b5d763d680"
CHECKPOINT_SHA256 = "b3fbd597221008ee882ea1427d33df2da31f905fd96920897da720a33a198f19"
RNG_KEYS = {"python_rng", "numpy_rng", "torch_rng", "cuda_rng"}
BINDING_KEYS = {"schema", "epoch", "update", "parent_manifest_sha256", "model_state_sha256",
                "VQ_state_sha256", "checkpoint_path", "checkpoint_sha256", "diagnostic_manifest_sha256",
                "execution_registration_sha256", "execution_repair", "production_evaluation_source_sha256",
                "training_data", "input_identity", "training_rows", "prediction_width", "prediction_dtype",
                "device", "runtime", "execution_environment", "teacher_labels_or_codes_retained",
                "generation_inputs", "automatic_adoption_or_cross_profile_reuse"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 ** 2), b""):
            h.update(chunk)
    return h.hexdigest()


def _parameters(models):
    return {f"{name}.{key}": parameter for name in ("encoder", "bridge", "decoder", "vq")
            for key, parameter in getattr(models, name).named_parameters()}


def constructor_parameter_flags(models):
    flags = {name: bool(parameter.requires_grad) for name, parameter in _parameters(models).items()}
    if not flags or any(value for name, value in flags.items() if name.startswith("vq.")):
        raise ValueError("Original constructor parameter inventory/VQ freezing changed")
    if not any(value for name, value in flags.items() if name.startswith("decoder.")):
        raise ValueError("Original decoder constructor flags were already frozen")
    return flags


def restore_parameter_flags(models, flags):
    parameters = _parameters(models)
    if set(parameters) != set(flags) or any(type(value) is not bool for value in flags.values()):
        raise ValueError("Constructor flag inventory changed")
    if any(value for name, value in flags.items() if name.startswith("vq.")):
        raise ValueError("VQ must remain frozen")
    for name, parameter in parameters.items():
        parameter.requires_grad_(flags[name])
    assert_original_flags_and_no_gradients(models, flags)


def assert_original_flags_and_no_gradients(models, flags):
    parameters = _parameters(models)
    if ({name: bool(p.requires_grad) for name, p in parameters.items()} != flags or
            any(p.grad is not None for p in parameters.values())):
        raise ValueError("Frozen execution changed constructor flags or accumulated gradients")
    if any(module.training for module in models.modules + [models.vq]):
        raise ValueError("Frozen execution left evaluation mode")
    return {"original_parameter_flags_sha256": hashlib.sha256(_canonical(flags)).hexdigest(),
            "parameter_flag_count": len(flags), "eligible_but_unoptimized_parameter_tensors": sum(flags.values()),
            "gradients_absent": True, "optimizer_updates": 0}


def capture_rng_state():
    """Snapshot every original RNG without advancing or resetting it."""
    import numpy as np
    import torch
    return {"python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def rng_identity(state):
    import numpy as np
    import torch
    if set(state) != RNG_KEYS:
        raise ValueError("Only the four registered execution RNG states may be retained")
    if (not isinstance(state["python_rng"], tuple) or not isinstance(state["numpy_rng"], tuple) or
            len(state["numpy_rng"]) != 5 or not isinstance(state["numpy_rng"][1], np.ndarray)):
        raise ValueError("Invalid Python/NumPy RNG state")
    tensors = [state["torch_rng"], *state["cuda_rng"]]
    if any(not isinstance(t, torch.Tensor) or t.dtype != torch.uint8 or t.device.type != "cpu" or t.ndim != 1 for t in tensors):
        raise ValueError("Invalid CPU/CUDA RNG state tensors")
    result = {"python_sha256": hashlib.sha256(pickle.dumps(state["python_rng"], protocol=4)).hexdigest(),
              "numpy_sha256": hashlib.sha256(pickle.dumps(state["numpy_rng"], protocol=4)).hexdigest(),
              "torch_CPU_sha256": hashlib.sha256(state["torch_rng"].numpy().tobytes()).hexdigest(),
              "torch_CUDA_sha256": [hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in state["cuda_rng"]]}
    result["combined_sha256"] = hashlib.sha256(_canonical(result)).hexdigest()
    return result


class TrainingInputObservation:
    """Hash already-fed model tensors in original order, without storing samples."""
    def __init__(self):
        self.rows = 0
        self.batches = []
        self._digest = hashlib.sha256()
        self._lengths = hashlib.sha256()

    def observe(self, signals, lengths):
        import numpy as np
        import torch
        if (not isinstance(signals, torch.Tensor) or signals.dtype != torch.float32 or
                signals.device.type != "cpu" or signals.ndim != 3 or
                tuple(signals.shape[1:]) != (306, 2500) or len(signals) != len(lengths)):
            raise ValueError("Expected exact original CPUfloat32 model-input batches")
        count = min(8, TRAIN_ROWS - self.rows)
        if len(signals) != count or count <= 0 or any(type(n) not in (int, np.int32, np.int64) or not 0 < int(n) <= 2500 for n in lengths):
            raise ValueError("Original ordered batch8/valid-length convention changed")
        before = rng_identity(capture_rng_state())
        a = signals.detach().numpy()
        batch_header = {"start_row": self.rows, "rows": len(signals), "shape": list(signals.shape),
                        "dtype": "float32", "stride": list(signals.stride()),
                        "valid_lengths": [int(n) for n in lengths]}
        encoded = _canonical(batch_header)
        self._digest.update(len(encoded).to_bytes(8, "little")); self._digest.update(encoded)
        # Canonical logical bytes include the exact padding actually fed to the
        # model. No signals are reread and no channel/time normalization occurs.
        for row in a:
            self._digest.update(row.tobytes(order="C"))
        self._lengths.update(np.asarray(lengths, dtype="<i8").tobytes())
        self.rows += len(signals); self.batches.append(batch_header)
        if before != rng_identity(capture_rng_state()):
            raise ValueError("Input observation consumed an execution RNG")

    def identity(self):
        if self.rows != TRAIN_ROWS or len(self.batches) != 1387:
            raise ValueError("Incomplete original training prediction pass")
        return {"scope": "training_only", "rows": self.rows, "batch_size": 8,
                "batches": len(self.batches), "last_batch_rows": self.batches[-1]["rows"],
                "model_input_dtype": "float32", "model_input_shape": [TRAIN_ROWS, 306, 2500],
                "ordered_input_and_batch_sha256": self._digest.hexdigest(),
                "ordered_valid_lengths_sha256": self._lengths.hexdigest(),
                "digest_definition": "SHA256 of each canonical JSON batch header prefixed by uint64LE byte length, then each complete float32 logical row in C order; all original padding bytes included",
                "original_global_row_order": "range(11092)", "MEG_payload_retained": False,
                "observer_RNG_unchanged": True}


@contextlib.contextmanager
def observe_training_inputs(models):
    observation = TrainingInputObservation()
    namespace = vars(models)
    had_instance_override = "predict" in namespace
    prior_override = namespace.get("predict")
    original_predict = models.predict

    def observed(signals, lengths, *args, **kwargs):
        observation.observe(signals, lengths)
        return original_predict(signals, lengths, *args, **kwargs)

    models.predict = observed
    try:
        yield observation
    finally:
        if had_instance_override:
            models.predict = prior_override
        else:
            del models.predict


def _runtime_identity(models, flags):
    import numpy as np
    import torch
    if torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("Only original no_grad execution may retain these predictions")
    state = assert_original_flags_and_no_gradients(models, flags)
    gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_initialized() else None
    return {"profile": PROFILE, "host": platform.node(), "platform": platform.platform(),
            "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
            "torch_CUDA": torch.version.cuda, "cuDNN": torch.backends.cudnn.version(),
            "GPU": None if gpu is None else gpu.name,
            "CUDA_property_UUID": None if gpu is None else str(getattr(gpu, "uuid", "UNAVAILABLE")),
            "intraop_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "grad_enabled": False, "inference_mode": False, "module_mode": "eval",
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "SDPA": {"flash": torch.backends.cuda.flash_sdp_enabled(), "memory_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(), "math": torch.backends.cuda.math_sdp_enabled()},
            "environment": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS")}, **state}


def _repair_identity(manifest):
    repair = manifest.get("execution_repair")
    if (not isinstance(repair, dict) or repair.get("profile") != PROFILE or
            repair.get("source_template_sha256") != BASE_RUNNER_SHA256 or
            not repair.get("composed_source_sha256") or not repair.get("technical_probe") or not repair.get("platform")):
        raise ValueError("Explicit hash-bound execution repair/profile/probe binding required")
    return repair


def verify_execution_profile(campaign, manifest):
    """Restore the prebound observed platform before any prediction/generation."""
    import numpy as np
    import torch
    from frozen471_absent_context_probe_20261203 import environment, validate_environment
    repair = _repair_identity(manifest)
    actual = environment(torch, np)
    validate_environment(actual, repair["platform"])
    if torch.is_inference_mode_enabled():
        raise ValueError("Execution repair must not inherit inference_mode")
    actual.update(profile=PROFILE, original_GPU_UUID=repair["platform"]["UUID"],
                  same_physical_GPU_as_original=actual["UUID"] == repair["platform"]["UUID"])
    campaign.save(campaign.OUT / "output/execution_environment.json", actual)
    return actual


def make_retention_binding(campaign, parent, manifest, evaluator_sha, models, flags, vq_sha, input_identity, execution_environment):
    repair = _repair_identity(manifest)
    if (vq_sha != VQ_SHA256 or input_identity.get("scope") != "training_only" or
            input_identity.get("rows") != TRAIN_ROWS or input_identity.get("batch_size") != 8 or
            manifest.get("checkpoint_sha256") != CHECKPOINT_SHA256):
        raise ValueError("Wrong model/input lineage for prediction retention")
    asset = Path(parent["data_root"])
    return {"schema": "frozen471_training_prediction_retention_v1_20261203", "epoch": 36, "update": 49932,
            "parent_manifest_sha256": PARENT_SHA256, "model_state_sha256": MODEL_SHA256,
            "VQ_state_sha256": vq_sha, "checkpoint_path": str(campaign.CP),
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "diagnostic_manifest_sha256": campaign.sha(campaign.MAN),
            "execution_registration_sha256": campaign.sha(campaign.OUT / "registration.json"),
            "execution_repair": repair, "production_evaluation_source_sha256": evaluator_sha,
            "training_data": {"root": str(asset), "asset_ready_sha256": parent["asset_ready_sha256"],
                "training_signals_manifest_sha256": campaign.sha(asset / "train/signals.json"),
                "training_indices_file_sha256": campaign.sha(asset / "train_indices.npy"),
                "training_metadata_sha256": campaign.sha(asset / "train/metadata.npz"),
                "canonical_order": "range(11092)", "normalization": "Original registered training-only channel moments; unchanged clipping/float16 rounding/padding"},
            "input_identity": input_identity, "training_rows": TRAIN_ROWS,
            "prediction_width": PREDICTION_WIDTH, "prediction_dtype": "torch.float32", "device": "cpu",
            "runtime": _runtime_identity(models, flags), "execution_environment": execution_environment,
            "teacher_labels_or_codes_retained": False, "generation_inputs": "MEG-predicted representations only",
            "automatic_adoption_or_cross_profile_reuse": False}


def _write_torch_exclusive(path, payload):
    import torch
    with path.open("xb") as stream:
        torch.save(payload, stream); stream.flush(); os.fsync(stream.fileno())
    with zipfile.ZipFile(path) as archive:
        if not any(name.endswith("/data.pkl") for name in archive.namelist()):
            raise ValueError("Incomplete immutable retained tensor archive")


def _reject_label_material(value):
    """Metadata is JSON-only provenance, never an extra tensor/data container."""
    import re
    if isinstance(value, dict):
        # Hash-only provenance maps legitimately contain source paths such as
        # "native_phonetic_labels.py". They retain identities, not label data.
        if value and all(isinstance(k, str) and isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for k, v in value.items()):
            _canonical(value)
            return
        for key, item in value.items():
            if key == "teacher_labels_or_codes_retained":
                if item is not False:
                    raise ValueError("Teacher retention flag must be false")
                continue
            words = set(re.findall(r"[a-z]+", str(key).lower()))
            if words & {"teacher", "teachers", "label", "labels", "target", "targets", "sentence", "sentences", "text", "texts", "reference", "references", "codes"}:
                raise ValueError("Teacher/target/text material forbidden in prediction-cache metadata")
            _reject_label_material(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _reject_label_material(item)
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise ValueError("Retention metadata must be JSON-only; tensors/arrays are forbidden")
    _canonical(value)


def retain_training_predictions(folder, prediction, mean, binding):
    """Immutable write only; existing/partial caches always fail closed."""
    import torch
    if (not isinstance(prediction, torch.Tensor) or not isinstance(mean, torch.Tensor) or
            prediction.dtype != torch.float32 or mean.dtype != torch.float32 or
            prediction.device.type != "cpu" or mean.device.type != "cpu" or
            tuple(prediction.shape) != (TRAIN_ROWS, PREDICTION_WIDTH) or tuple(mean.shape) != (1, PREDICTION_WIDTH) or
            prediction.requires_grad or mean.requires_grad or not torch.isfinite(prediction).all() or not torch.isfinite(mean).all()):
        raise ValueError("Only complete original CPUfloat32 prediction/mean tensors may be retained")
    if torch.is_grad_enabled() or torch.is_inference_mode_enabled() or not torch.equal(mean, prediction.mean(0, keepdim=True)):
        raise ValueError("Wrong execution context or original CPUfloat32 mean")
    if set(binding) != BINDING_KEYS:
        raise ValueError("Retention binding must contain only the registered provenance fields")
    if (binding.get("training_rows"), binding.get("prediction_width"), binding.get("teacher_labels_or_codes_retained"),
            binding.get("automatic_adoption_or_cross_profile_reuse")) != (TRAIN_ROWS, PREDICTION_WIDTH, False, False):
        raise ValueError("Unbound prediction-only retention contract")
    if (binding.get("parent_manifest_sha256"), binding.get("model_state_sha256"), binding.get("VQ_state_sha256"),
            binding.get("checkpoint_sha256"), binding.get("epoch"), binding.get("update")) != (
            PARENT_SHA256, MODEL_SHA256, VQ_SHA256, CHECKPOINT_SHA256, 36, 49932):
        raise ValueError("Wrong immutable parent/checkpoint/model/VQ retention identity")
    _repair_identity({"execution_repair": binding.get("execution_repair")})
    runtime = binding["runtime"]; inputs = binding["input_identity"]
    if (runtime.get("profile") != PROFILE or runtime.get("grad_enabled") is not False or
            runtime.get("inference_mode") is not False or runtime.get("module_mode") != "eval" or
            binding["execution_environment"].get("profile") != PROFILE or
            inputs.get("scope") != "training_only" or inputs.get("rows") != TRAIN_ROWS or
            inputs.get("batch_size") != 8 or inputs.get("observer_RNG_unchanged") is not True):
        raise ValueError("Wrong execution profile or observed input lineage in retention binding")
    _reject_label_material(binding)
    state = capture_rng_state(); identity = rng_identity(state)
    folder = Path(folder); folder.mkdir(exist_ok=False)
    prediction_path = folder / "training_prediction_and_mean.pt"
    rng_path = folder / "post_prediction_rng.pt"
    _write_torch_exclusive(prediction_path, {"training_prediction": prediction, "mean_prediction": mean})
    _write_torch_exclusive(rng_path, state)
    metadata = {"status": "RETAINED_TRAINING_PREDICTIONS_BEFORE_REPLAY_GATES", "binding": binding,
                "files": {"predictions": {"path": str(prediction_path), "sha256": _sha_file(prediction_path), "bytes": prediction_path.stat().st_size,
                                           "tensor_keys": ["training_prediction", "mean_prediction"]},
                          "post_prediction_RNG": {"path": str(rng_path), "sha256": _sha_file(rng_path), "bytes": rng_path.stat().st_size,
                                                  "state_keys": sorted(RNG_KEYS)}},
                "prediction_raw_sha256": hashlib.sha256(prediction.numpy().tobytes()).hexdigest(),
                "mean_raw_sha256": hashlib.sha256(mean.numpy().tobytes()).hexdigest(),
                "post_prediction_RNG_identity": identity,
                "replay_gates_passed": False, "automatic_adoption_or_cross_profile_reuse": False,
                "teacher_labels_or_codes_retained": False, "optimizer_updates": 0, "protected_opened": False}
    if identity != rng_identity(capture_rng_state()):
        raise ValueError("Immutable retention changed execution RNG")
    metadata_path = folder / "retention.json"
    with metadata_path.open("x") as stream:
        stream.write(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n")
        stream.flush(); os.fsync(stream.fileno())
    return {"metadata_path": str(metadata_path), "metadata_sha256": _sha_file(metadata_path),
            "prediction_file_sha256": metadata["files"]["predictions"]["sha256"],
            "RNG_file_sha256": metadata["files"]["post_prediction_RNG"]["sha256"],
            "post_prediction_RNG_identity": identity, "replay_gates_passed": False}


def _replace(source, before, after, count=1):
    if source.count(before) != count:
        raise ValueError("Immutable execution-repair source site changed: " + before[:90])
    return source.replace(before, after)


def compose_execution_source(source):
    """Compose only the approved execution/retention changes, never write source."""
    if hashlib.sha256(source.encode()).hexdigest() != BASE_RUNNER_SHA256:
        raise ValueError("Wrong immutable frozen471 scientific source template")
    source = _replace(source, "import frozen471_contribution_campaign_20261203 as campaign", "import frozen471_replay_repair_campaign_20261203 as campaign\nfrom brainncm.frozen471_execution_repair_runtime_20261203 import (constructor_parameter_flags,restore_parameter_flags,assert_original_flags_and_no_gradients,observe_training_inputs,make_retention_binding,retain_training_predictions,verify_execution_profile)")
    source = _replace(source, "torch.set_num_threads(4);torch.set_num_interop_threads(1);set_seed(83)", "torch.set_num_threads(4);set_seed(83)")
    source = _replace(source, "torch.inference_mode()", "torch.no_grad()", count=4)
    source = _replace(source, "    device=torch.device('cuda');asset=Path(parent['data_root'])", "    device=torch.device('cuda');asset=Path(parent['data_root'])\n    execution_environment=verify_execution_profile(campaign,manifest)")
    marker = "    checkpoint=torch.load(campaign.CP,map_location='cpu',weights_only=False)"
    source = _replace(source, marker, "    original_parameter_flags=constructor_parameter_flags(models)\n" + marker)
    source = _replace(source, "            module.eval();module.requires_grad_(False)", "            module.eval()\n        restore_parameter_flags(models,original_parameter_flags)")
    source = _replace(source, "'mode':'float32 eval/inference, noAMP, nooptimization'", "'mode':'float32 eval/no_grad, original constructor parameter flags, noAMP, nooptimization'")
    before = "        training_prediction=evaluators['predict'](train);mean=training_prediction.mean(0,keepdim=True)"
    after = """        with observe_training_inputs(models) as training_input_observation:
            training_prediction=evaluators['predict'](train)
        mean=training_prediction.mean(0,keepdim=True)
        retention_binding=make_retention_binding(campaign,parent,manifest,evaluator_sha,models,original_parameter_flags,vq_sha,training_input_observation.identity(),execution_environment)
        training_prediction_retention=retain_training_predictions(out/'training_prediction_retention',training_prediction,mean,retention_binding)"""
    source = _replace(source, before, after)
    source = _replace(source, "    if tensor_hash(models.vq)!=vq_sha or campaign.model_hash(", "    assert_original_flags_and_no_gradients(models,original_parameter_flags)\n    if tensor_hash(models.vq)!=vq_sha or campaign.model_hash(")
    source = _replace(source, "        'signal_associations':'signal_associations.json','header_audit':'header_audit.json',", "        'signal_associations':'signal_associations.json','header_audit':'header_audit.json',\n        'execution_profile':'original_no_grad_constructor_flags_v1','training_prediction_retention':training_prediction_retention,")
    compile(source, "<frozen471-conditional-execution-repair>", "exec")
    return source


build_replay_source = compose_execution_source
