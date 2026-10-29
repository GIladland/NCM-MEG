import argparse
import os
import random
import zipfile
from typing import List, Callable, Any

import lightning as L
import numpy as np
import torch
import yaml
import pnpl.datasets.libribrain2025.base as libribrain_base_module
import pnpl.datasets.libribrain2025.constants as libribrain_constants

from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import WandbLogger

from semantic_decoder import SemanticDecoder
from armeni_semantic_dataset import ArmeniSemanticVectors, ARMENI_SESSIONS
from libribrain_semantic_dataset import LibriBrainSemanticVectorsFlexible
from pnpl.datasets.gwilliams2022.semantic_dataset import GwilliamsSemanticVectors
from samplers import DurationAwareBatchSampler
from samplers import SourceMixBatchSampler
from samplers import UniqueWithinBatchSampler

torch.set_float32_matmul_precision('high')


def log_cuda_environment():
    """Print CUDA device inventory for easier debugging on mixed GPU nodes."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<not set>")
    print(
        f"[CUDA] visible={visible} "
        f"torch_cuda={torch.version.cuda} torch={torch.__version__} "
        f"is_available={torch.cuda.is_available()}"
    )
    if not torch.cuda.is_available():
        return
    device_count = torch.cuda.device_count()
    for idx in range(device_count):
        prop = torch.cuda.get_device_properties(idx)
        total_gb = prop.total_memory / (1024 ** 3)
        compute_capability = f"{prop.major}.{prop.minor}"
        print(
            f"[CUDA] device {idx}: {prop.name} "
            f"cc={compute_capability} mem={total_gb:.1f}GB"
        )


def _parse_cli_token_list(raw: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = raw.replace(",", " ").split()
    else:
        items = []
        for value in raw:
            items.extend(str(value).replace(",", " ").split())
    return [item.strip() for item in items if item and str(item).strip()]


def _parse_packed_npz_specs(raw: str | None) -> list[tuple[str, int | None]]:
    """Parse comma-separated PATH or PATH@PREFIX_ROWS auxiliary specifications."""
    if not raw:
        return []
    specs: list[tuple[str, int | None]] = []
    for value in str(raw).split(","):
        value = value.strip()
        if not value:
            continue
        path, marker, limit_text = value.rpartition("@")
        if marker and limit_text.isdigit():
            limit = int(limit_text)
            if limit <= 0:
                raise ValueError(f"Packed-NPZ prefix limit must be positive: {value}")
            specs.append((path, limit))
        else:
            specs.append((value, None))
    return specs


def _normalize_libribrain_root_for_task(path_str: str, task: str) -> str:
    path = os.path.abspath(os.path.expanduser(path_str))
    if os.path.basename(path.rstrip(os.sep)) == task:
        return os.path.dirname(path.rstrip(os.sep))
    return path


def _build_sherlock_run_keys(book_idx: int) -> list[tuple[str, str, str, str]]:
    if book_idx == 9:
        return [("0", str(i), "Sherlock9", "1") for i in range(0, 13)]
    if book_idx == 8:
        return [("0", str(i), "Sherlock8", "1") for i in range(1, 11)]
    if book_idx == 7:
        return [("0", str(i), "Sherlock7", "1") for i in range(1, 15)]
    if book_idx == 6:
        return [("0", str(i), "Sherlock6", "1") for i in range(1, 14) if i not in (3, 10)]
    if book_idx == 5:
        return [("0", str(i), "Sherlock5", "1") for i in range(1, 16)]
    if book_idx == 4:
        return [("0", str(i), "Sherlock4", "1") for i in range(1, 13) if i not in (2, 9)]
    if book_idx == 3:
        return [("0", str(i), "Sherlock3", "1") for i in range(1, 13) if i != 2]
    if book_idx == 2:
        return [("0", str(i), "Sherlock2", "1") for i in range(1, 13) if i != 2]
    if book_idx == 1:
        return [("0", str(i), "Sherlock1", "1") for i in range(1, 11)]
    raise ValueError(f"Unsupported Sherlock book index: {book_idx} (supported: 1..9)")


def _build_themoth_run_keys(subject: str, run: str, sessions: list[str] | None) -> list[tuple[str, str, str, str]]:
    session_ids = [str(s) for s in sessions] if sessions else [str(i) for i in range(1, 31)]
    return [(str(subject), session_id, "TheMoth", str(run)) for session_id in session_ids]


def _register_libribrain_run_keys(extra_run_keys: list[tuple[str, str, str, str]]) -> None:
    if not extra_run_keys:
        return
    merged = list(libribrain_constants.RUN_KEYS)
    existing = set(merged)
    changed = False
    for run_key in extra_run_keys:
        if run_key not in existing:
            merged.append(run_key)
            existing.add(run_key)
            changed = True
    if changed:
        libribrain_constants.RUN_KEYS = merged
        libribrain_base_module.RUN_KEYS = merged


class TaggedDataset(torch.utils.data.Dataset):
    """Attach source metadata to samples without changing the wrapped dataset."""

    def __init__(self, dataset, *, source: str, is_auxiliary: bool):
        self.dataset = dataset
        self.source = str(source)
        self.is_auxiliary = bool(is_auxiliary)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        if not isinstance(item, (tuple, list)) or len(item) < 2:
            return item

        values = list(item)
        if len(values) >= 3 and isinstance(values[2], dict):
            info = dict(values[2])
        elif len(values) >= 3:
            info = {"wrapped_info": values[2]}
        else:
            info = {}

        info["sample_source"] = self.source
        info["is_auxiliary"] = self.is_auxiliary
        if len(values) >= 3:
            values[2] = info
        else:
            values.append(info)
        return values


class PackedMEG2SEMDataset(torch.utils.data.Dataset):
    """Dataset split backed by a packed MEG2SEM NPZ export."""

    def __init__(
        self,
        path: str,
        *,
        embedding_type: str,
        center_mean_npz: str | None = None,
        include_info: bool = True,
        split_name: str = "split",
        row_limit: int | None = None,
    ):
        self.path = os.path.abspath(os.path.expanduser(path))
        self.include_info = bool(include_info)
        self.split_name = str(split_name)
        print(f"[packed_npz] loading {self.split_name} split from {self.path}", flush=True)
        with np.load(self.path, allow_pickle=True) as data:
            if "meg" not in data.files:
                raise KeyError(f"Packed NPZ is missing 'meg': {self.path}")
            self.meg = self._load_meg_array(self.path, data)
            label_key = self._resolve_label_key(data.files, embedding_type)
            labels = np.asarray(data[label_key], dtype=np.float32)
            self.label_key = label_key
            self.t5_attention_mask = (
                np.asarray(data["t5_attention_mask"], dtype=np.float32)
                if str(embedding_type).upper() == "T5_ELF" else None
            )
            self.t5_input_ids = (
                np.asarray(data["t5_input_ids"], dtype=np.int64)
                if str(embedding_type).upper() == "T5_ELF" and "t5_input_ids" in data.files else None
            )
            self.sentences = self._optional_array(data, ("sentence", "text"), len(labels), "")
            self.subjects = self._optional_array(data, ("subject",), len(labels), "0")
            self.sessions = self._optional_array(data, ("session",), len(labels), "")
            self.tasks = self._optional_array(data, ("task",), len(labels), "")
            self.runs = self._optional_array(data, ("run",), len(labels), "")
            self.start_samples = self._optional_array(data, ("start_samples",), len(labels), 0)
            self.lengths = self._optional_array(data, ("meg_lengths",), len(labels), self.meg.shape[-1])

        if row_limit is not None:
            row_limit = int(row_limit)
            if not (0 < row_limit <= len(labels)):
                raise ValueError(
                    f"Packed-NPZ row limit {row_limit} is outside 1..{len(labels)}: {self.path}"
                )
            self.meg = self.meg[:row_limit]
            labels = labels[:row_limit]
            if self.t5_attention_mask is not None:
                self.t5_attention_mask = self.t5_attention_mask[:row_limit]
            if self.t5_input_ids is not None:
                self.t5_input_ids = self.t5_input_ids[:row_limit]
            self.sentences = self.sentences[:row_limit]
            self.subjects = self.subjects[:row_limit]
            self.sessions = self.sessions[:row_limit]
            self.tasks = self.tasks[:row_limit]
            self.runs = self.runs[:row_limit]
            self.start_samples = self.start_samples[:row_limit]
            self.lengths = self.lengths[:row_limit]
            print(
                f"[packed_npz] restricted {self.split_name} to prefix rows={row_limit}",
                flush=True,
            )

        if self.meg.ndim != 3:
            raise ValueError(f"Packed 'meg' must have shape [N, C, T], got {self.meg.shape}")
        is_t5 = str(embedding_type).upper() == "T5_ELF"
        if labels.ndim != (3 if is_t5 else 2):
            raise ValueError(f"Packed labels have wrong rank for {embedding_type}: {labels.shape}")
        if is_t5 and (
            self.t5_attention_mask.shape != labels.shape[:2]
            or (self.t5_input_ids is not None and self.t5_input_ids.shape != labels.shape[:2])
        ):
            raise ValueError(f"Packed T5 mask/IDs do not match labels: {labels.shape}")
        if self.meg.shape[0] != labels.shape[0]:
            raise ValueError(f"MEG/label row mismatch: {self.meg.shape[0]} vs {labels.shape[0]}")

        if center_mean_npz:
            labels = self._center_labels(labels, center_mean_npz)

        self.labels = labels.astype(np.float32, copy=False)
        self.input_dim = int(self.meg.shape[1])
        self.points_per_sample = int(self.meg.shape[2])
        self.embedding_dim = int(self.labels.shape[-1])
        self.durations = [int(x) for x in np.asarray(self.lengths).tolist()]
        self.sentence_word_counts = [
            self._word_count(self._clean_scalar(sentence)) for sentence in self.sentences
        ]
        print(
            "[packed_npz] loaded "
            f"rows={len(self)} meg_shape={self.meg.shape} meg_dtype={self.meg.dtype} "
            f"label_key={self.label_key} label_shape={self.labels.shape}",
            flush=True,
        )

    @staticmethod
    def _load_meg_array(path: str, data) -> np.ndarray:
        """Memory-map uncompressed NPZ MEG arrays to avoid eager multi-GB copies."""
        try:
            with zipfile.ZipFile(path) as zf:
                info = zf.getinfo("meg.npy")
                if info.compress_type == zipfile.ZIP_STORED:
                    member_offset = (
                        info.header_offset
                        + 30
                        + len(info.filename.encode("utf-8"))
                        + len(info.extra)
                    )
                    with zf.open(info) as handle:
                        version = np.lib.format.read_magic(handle)
                        shape, fortran_order, dtype = np.lib.format._read_array_header(
                            handle,
                            version,
                        )
                        data_offset = member_offset + handle.tell()
                    if fortran_order or dtype.hasobject:
                        return np.asarray(data["meg"])
                    print(
                        f"[packed_npz] memory-mapping meg from {path} "
                        f"shape={shape} dtype={dtype}",
                        flush=True,
                    )
                    return np.memmap(
                        path,
                        mode="r",
                        dtype=dtype,
                        shape=shape,
                        offset=data_offset,
                    )
        except Exception as exc:
            print(f"[packed_npz] mmap check failed for {path}: {exc}", flush=True)
        return np.asarray(data["meg"])

    @staticmethod
    def _resolve_label_key(files: list[str], embedding_type: str) -> str:
        et = str(embedding_type).upper().replace("-", "_")
        candidates = {
            "T5_ELF": ("t5_latents",),
            "ADA": ("embeddings_ada", "input_embeddings", "semantic_vectors"),
            "SONAR": ("embeddings", "semantic_vectors", "input_embeddings"),
            "E5": ("e5_embeddings", "semantic_vectors", "input_embeddings"),
            "E_5": ("e5_embeddings", "semantic_vectors", "input_embeddings"),
            "GTR_T5": ("embeddings_gtr_t5_base", "gtr_t5_embeddings", "semantic_vectors"),
            "MINILM": ("embeddings_minilm", "minilm_embeddings", "semantic_vectors", "input_embeddings"),
            "MINI_LM": ("embeddings_minilm", "minilm_embeddings", "semantic_vectors", "input_embeddings"),
            "SBERT": ("embeddings_sbert", "sbert_embeddings", "embeddings_minilm", "semantic_vectors", "input_embeddings"),
            "SENTENCE_TRANSFORMERS": (
                "embeddings_sentence_transformers",
                "sentence_transformers_embeddings",
                "embeddings_minilm",
                "semantic_vectors",
                "input_embeddings",
            ),
        }.get(et, ("semantic_vectors", "input_embeddings"))
        for key in candidates:
            if key in files:
                return key
        raise KeyError(f"None of label keys {candidates} found in packed NPZ keys: {files}")

    @staticmethod
    def _optional_array(data, keys: tuple[str, ...], n_rows: int, default):
        for key in keys:
            if key in data.files:
                return np.asarray(data[key])
        return np.asarray([default] * n_rows, dtype=object)

    @staticmethod
    def _clean_scalar(value):
        if isinstance(value, torch.Tensor):
            value = value.item()
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (bytes, bytearray)):
            return value.decode("utf-8")
        return value

    @staticmethod
    def _word_count(value) -> int:
        text = str(value).strip()
        return max(1, len(text.split())) if text else 0

    @staticmethod
    def _center_labels(labels: np.ndarray, center_mean_npz: str) -> np.ndarray:
        center_mean_npz = os.path.abspath(os.path.expanduser(center_mean_npz))
        with np.load(center_mean_npz, allow_pickle=True) as data:
            if "train_mean" not in data.files:
                raise KeyError(f"Missing train_mean in {center_mean_npz}")
            mean = np.asarray(data["train_mean"], dtype=np.float32)
        if mean.shape[0] != labels.shape[1]:
            raise ValueError(f"Center mean dim {mean.shape[0]} != labels dim {labels.shape[1]}")
        centered = labels.astype(np.float32, copy=False) - mean.reshape(1, -1)
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        if bool((norms[:, 0] < 1e-8).any()):
            raise ValueError("At least one packed target is nearly zero after centering")
        print(f"[packed_npz] applying target center mean {center_mean_npz}", flush=True)
        return centered / np.maximum(norms, 1e-8)

    def __len__(self):
        return int(self.labels.shape[0])

    def __getitem__(self, idx):
        x = torch.tensor(self.meg[idx], dtype=torch.float32)
        y = torch.as_tensor(self.labels[idx], dtype=torch.float32)
        if not self.include_info:
            return [x, y]

        onset = int(self._clean_scalar(self.start_samples[idx]))
        segment_length = int(self._clean_scalar(self.lengths[idx]))
        info = {
            "dataset": "packed_meg2sem",
            "subject": str(self._clean_scalar(self.subjects[idx])),
            "session": str(self._clean_scalar(self.sessions[idx])),
            "task": str(self._clean_scalar(self.tasks[idx])),
            "run": str(self._clean_scalar(self.runs[idx])),
            "onset": torch.tensor(onset, dtype=torch.float32),
            "sentence": str(self._clean_scalar(self.sentences[idx])),
            "segment_length": segment_length,
        }
        if self.t5_attention_mask is not None:
            info["t5_attention_mask"] = torch.as_tensor(self.t5_attention_mask[idx], dtype=torch.float32)
        if self.t5_input_ids is not None:
            info["t5_input_ids"] = torch.as_tensor(self.t5_input_ids[idx], dtype=torch.long)
        return [x, y, info]


def _load_semantic_negative_bank(
    paths: list[str] | None,
    *,
    embedding_type: str,
    label_key: str | None = None,
    max_rows: int = 0,
    seed: int = 0,
) -> np.ndarray | None:
    if not paths:
        return None

    arrays = []
    for raw_path in paths:
        path = os.path.abspath(os.path.expanduser(raw_path))
        print(f"[semantic_negative_bank] loading {path}", flush=True)
        with np.load(path, allow_pickle=True) as data:
            resolved_key = label_key or PackedMEG2SEMDataset._resolve_label_key(
                data.files,
                embedding_type,
            )
            values = np.asarray(data[resolved_key], dtype=np.float32)
        if values.ndim != 2:
            raise ValueError(
                f"Semantic negative bank labels must have shape [N, D], got {values.shape} in {path}"
            )
        finite = np.isfinite(values).all(axis=1)
        if not bool(finite.all()):
            print(
                "[semantic_negative_bank] dropping non-finite rows "
                f"path={path} dropped={int((~finite).sum())}",
                flush=True,
            )
            values = values[finite]
        arrays.append(values)
        print(
            "[semantic_negative_bank] loaded "
            f"rows={values.shape[0]} dim={values.shape[1]} key={resolved_key}",
            flush=True,
        )

    bank = np.concatenate(arrays, axis=0).astype(np.float32, copy=False)
    max_rows = int(max_rows or 0)
    if max_rows > 0 and bank.shape[0] > max_rows:
        rng = np.random.default_rng(int(seed))
        keep = rng.choice(bank.shape[0], size=max_rows, replace=False)
        bank = bank[np.sort(keep)]
        print(f"[semantic_negative_bank] subsampled rows={bank.shape[0]}", flush=True)
    print(
        f"[semantic_negative_bank] ready rows={bank.shape[0]} dim={bank.shape[1]}",
        flush=True,
    )
    return bank


argparser = argparse.ArgumentParser(description="Train a semantic decoder")
argparser.add_argument(
    "--config",
    type=str,
    default="./config.yaml",
    help="Path to the config file",
)
argparser.add_argument(
    "--dataset",
    type=str,
    default="libribrain",
    choices=["libribrain", "gwilliams", "armeni"],
    help="Dataset backend to train on.",
)

argparser.add_argument(
    "--resume_ckpt",
    type=str,
    default=None,
    help="Path to the checkpoint to resume from",
)
argparser.add_argument(
    "--init_ckpt",
    type=str,
    default=None,
    help="Path to a checkpoint whose model weights initialize this run without resuming trainer state.",
)
argparser.add_argument(
    "--test_ckpt",
    type=str,
    default=None,
    help="Evaluate this checkpoint on the configured test loader and exit without training.",
)
argparser.add_argument(
    "--train_step_checkpoint_every_n_steps",
    type=int,
    default=0,
    help=(
        "If >0, save unmonitored checkpoints every N train steps. "
        "Useful for short Slurm chunks that may time out before epoch-end validation."
    ),
)
argparser.add_argument(
    "--learning_rate",
    type=float,
    default=None,
    help="Learning rate for the optimizer (default: use value from config or 0.0001)",
)
argparser.add_argument(
    "--books",
    type=str,
    default=None,
    help="Comma/space-separated list of book indices to train on (overrides config['books'])",
)
argparser.add_argument(
    "--train_subset_fraction",
    type=float,
    default=1.0,
    help="Fraction of the training set to keep, applied only to the training split after book/session assembly.",
)
argparser.add_argument(
    "--train_subset_seed",
    type=int,
    default=None,
    help="Seed for deterministic training-subset selection (defaults to --seed).",
)
argparser.add_argument(
    "--gwilliams_serialized_path",
    type=str,
    default=None,
    help="Primary serialized H5 root for Gwilliams runs.",
)
argparser.add_argument(
    "--gwilliams_fallback_serialized_paths",
    nargs="*",
    default=None,
    help="Optional fallback serialized H5 roots for Gwilliams runs.",
)
argparser.add_argument(
    "--gwilliams_semantic_root",
    type=str,
    default=None,
    help="Root directory containing nested Gwilliams semantic-vector NPZ files.",
)
argparser.add_argument(
    "--gwilliams_subjects",
    nargs="+",
    default=None,
    help="Gwilliams subject IDs to include (e.g. 01).",
)
argparser.add_argument(
    "--gwilliams_sessions",
    nargs="+",
    default=None,
    help="Gwilliams session IDs to include (defaults to all available).",
)
argparser.add_argument(
    "--gwilliams_tasks",
    nargs="+",
    default=None,
    help="Gwilliams task IDs to include (defaults to all available).",
)
argparser.add_argument(
    "--gwilliams_embedding_key",
    type=str,
    default="embeddings_ada",
    help="Embedding key inside Gwilliams semantic NPZ files.",
)
argparser.add_argument(
    "--gwilliams_val_fraction",
    type=float,
    default=0.1,
    help="Validation fraction for Gwilliams training.",
)
argparser.add_argument(
    "--gwilliams_test_fraction",
    type=float,
    default=0.1,
    help="Test fraction for Gwilliams training.",
)
argparser.add_argument(
    "--armeni_serialized_path",
    type=str,
    default=None,
    help="Serialized H5 root for Armeni runs.",
)
argparser.add_argument(
    "--armeni_semantic_root",
    type=str,
    default=None,
    help="Root directory containing nested Armeni semantic-vector NPZ files.",
)
argparser.add_argument(
    "--armeni_subjects",
    nargs="+",
    default=None,
    help="Armeni subject IDs to include (e.g. 001 002).",
)
argparser.add_argument(
    "--armeni_sessions",
    nargs="+",
    default=None,
    help="Armeni session IDs to consider before train/val/test holdout filtering.",
)
argparser.add_argument(
    "--armeni_tasks",
    nargs="+",
    default=None,
    help="Armeni task IDs to include (defaults to compr).",
)
argparser.add_argument(
    "--armeni_val_sessions",
    nargs="+",
    default=["009"],
    help="Armeni sessions reserved for validation.",
)
argparser.add_argument(
    "--armeni_test_sessions",
    nargs="+",
    default=["010"],
    help="Armeni sessions reserved for test.",
)
argparser.add_argument(
    "--armeni_embedding_key",
    type=str,
    default="embeddings_ada",
    help="Embedding key inside Armeni semantic NPZ files.",
)
argparser.add_argument(
    "--libribrain_include_themoth",
    action="store_true",
    help="Append LibriBrain2/TheMoth sessions to the LibriBrain training split.",
)
argparser.add_argument(
    "--libribrain_themoth_root",
    type=str,
    default=None,
    help=(
        "Root containing the TheMoth task folder. Pass either the LibriBrain2 root "
        "or the TheMoth directory itself."
    ),
)
argparser.add_argument(
    "--libribrain_themoth_semantic_root",
    type=str,
    default=None,
    help=(
        "Optional separate root containing TheMoth semantic-vector NPZs. "
        "Pass either the writable mirror root or the TheMoth directory itself."
    ),
)
argparser.add_argument(
    "--libribrain_semantic_root",
    type=str,
    default=None,
    help=(
        "Optional separate root containing Sherlock semantic-vector NPZs. "
        "The layout must match {root}/SherlockX/derivatives/events/*.npz."
    ),
)
argparser.add_argument(
    "--libribrain_train_packed_npz",
    type=str,
    default=None,
    help="Optional packed MEG2SEM NPZ to use for the LibriBrain training split.",
)
argparser.add_argument(
    "--libribrain_val_packed_npz",
    type=str,
    default=None,
    help="Optional packed MEG2SEM NPZ to use for the LibriBrain validation split.",
)
argparser.add_argument(
    "--libribrain_test_packed_npz",
    type=str,
    default=None,
    help="Optional packed MEG2SEM NPZ to use for the LibriBrain test split.",
)
argparser.add_argument(
    "--semantic_target_center_mean_npz",
    type=str,
    default=None,
    help=(
        "Optional NPZ containing train_mean; packed targets are centered "
        "with this mean and L2-normalized."
    ),
)
argparser.add_argument(
    "--semantic_residual_center_mean_npz",
    type=str,
    default=None,
    help=(
        "Optional NPZ containing train_mean for residual cosine loss. "
        "This keeps targets raw but compares normalized(pred - mean) to normalized(target - mean)."
    ),
)
argparser.add_argument(
    "--ada_residual_target_mode",
    type=str,
    default="none",
    choices=["none", "mean_only", "pca_coeff"],
    help=(
        "Train the decoder output as an ADA residual target. mean_only uses "
        "r = l2_normalize(ADA) - train_mean and reconstructs "
        "ada_hat = l2_normalize(train_mean + r_hat) for ADA losses/metrics. "
        "pca_coeff predicts standardized train-only PCA coefficients of "
        "l2_normalize(ADA) - train_mean and reconstructs through the PCA basis."
    ),
)
argparser.add_argument(
    "--ada_residual_target_mu_npz",
    type=str,
    default=None,
    help="NPZ containing train_mean, and pca_basis for --ada_residual_target_mode pca_coeff.",
)
argparser.add_argument(
    "--ada_residual_pca_k",
    type=int,
    default=None,
    help=(
        "Number of train-only PCA residual coefficients to predict when "
        "--ada_residual_target_mode pca_coeff. Defaults to --embedding_dim."
    ),
)
argparser.add_argument(
    "--ada_residual_target_scale",
    type=float,
    default=1.0,
    help=(
        "Positive multiplier applied to the mean-only ADA residual training target. "
        "The model predicts r_scaled; reconstructed ADA uses "
        "ada_hat = l2_normalize(mu + r_scaled_hat / scale)."
    ),
)
argparser.add_argument(
    "--residual_target_cosine_loss_weight",
    type=float,
    default=0.0,
    help="Weight for cosine loss between predicted and train-mean ADA residuals.",
)
argparser.add_argument(
    "--residual_target_mse_loss_weight",
    type=float,
    default=0.0,
    help="Weight for MSE between predicted and train-mean ADA residuals.",
)
argparser.add_argument(
    "--residual_target_contrastive_loss_weight",
    type=float,
    default=0.0,
    help="Weight for contrastive loss between predicted and train-mean ADA residual targets.",
)
argparser.add_argument(
    "--libribrain_aux_semantic_root",
    type=str,
    default=None,
    help=(
        "Optional train-only Sherlock auxiliary semantic-vector root. "
        "Use this for shorter MiniLM sidecars; validation/test stay on "
        "--libribrain_semantic_root."
    ),
)
argparser.add_argument(
    "--libribrain_aux_packed_npz",
    type=str,
    default=None,
    help=(
        "Optional comma-separated packed MEG2SEM NPZs to append as train-only "
        "auxiliary data. A PATH@N suffix restricts that source to its first N "
        "rows. Validation/test stay unchanged."
    ),
)
argparser.add_argument(
    "--libribrain_aux_books",
    nargs="+",
    default=None,
    help=(
        "Books to load from --libribrain_aux_semantic_root. Defaults to the "
        "training books. Accepts comma-separated or space-separated values."
    ),
)
argparser.add_argument(
    "--libribrain_aux_set",
    nargs="+",
    default=None,
    help=(
        "Semantic set(s) to load from the auxiliary root. Defaults to --set. "
        "Accepts comma/plus-separated values."
    ),
)
argparser.add_argument(
    "--libribrain_aux_segment_ms",
    type=int,
    default=None,
    help="Fixed segment length for aux rows. Defaults to --segment_ms/config segment_ms.",
)
argparser.add_argument(
    "--libribrain_aux_fraction",
    type=float,
    default=1.0 / 3.0,
    help="Target fraction of auxiliary rows in each mixed training batch.",
)
argparser.add_argument(
    "--libribrain_aux_loss_mode",
    type=str,
    default="all",
    choices=["all", "direct"],
    help=(
        "'all' applies all active losses to aux rows. 'direct' excludes aux rows "
        "from contrastive candidates/negatives while keeping pairwise alignment losses."
    ),
)
argparser.add_argument(
    "--libribrain_themoth_subject",
    type=str,
    default="0",
    help="Subject id for TheMoth sessions.",
)
argparser.add_argument(
    "--libribrain_themoth_run",
    type=str,
    default="1",
    help="Run id for TheMoth sessions.",
)
argparser.add_argument(
    "--libribrain_themoth_sessions",
    nargs="+",
    default=None,
    help="Optional explicit TheMoth session ids to include. Defaults to 1..30.",
)


argparser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Random seed for reproducibility",
)
argparser.add_argument(
    "--deterministic",
    action="store_true",
    help="Force deterministic trainer/backend settings for repeatable reruns.",
)

argparser.add_argument(
    "--name",
    type=str,
    default=None,
    help="Name of the experiment (default: let W&B auto-generate a random name)",
)

argparser.add_argument(
    "--debug",
    action="store_true",
    help="Run in debug mode (overfit batches, limit train batches, log every n steps)",
)
argparser.add_argument(
    "--max_epochs",
    type=int,
    default=None,
    help="Override max_epochs from the config.",
)

argparser.add_argument(
    "--dropout",
    type=float,
    default=0,
    help="Override the dropout value (default: use value from config or 0.0)",
)

argparser.add_argument(
    "--aggregation",
    type=str,
    default=None,
    help="Pick temporal aggregation method (default: use value from config) [avg, attention, gru, conv]",
)
argparser.add_argument(
    "--model_norm",
    type=str,
    default="layer",
    help="Normalization type inside the model/projection head [layer, batch]",
)
argparser.add_argument(
    "--brain_model_arch",
    type=str,
    default="brainmagick",
    choices=["brainmagick", "conformer"],
    help="Brain encoder architecture to use.",
)
argparser.add_argument(
    "--brain_conv_channels",
    type=int,
    default=320,
    help="Hidden channel width for --brain_model_arch brainmagick.",
)
argparser.add_argument(
    "--brain_conv_layers",
    type=int,
    default=10,
    help="Number of temporal conv blocks for --brain_model_arch brainmagick.",
)
argparser.add_argument(
    "--brain_conv_dilation_growth",
    type=int,
    default=2,
    help="Dilation growth factor for --brain_model_arch brainmagick.",
)
argparser.add_argument(
    "--conformer_dim",
    type=int,
    default=256,
    help="Hidden dimension for --brain_model_arch conformer.",
)
argparser.add_argument(
    "--conformer_layers",
    type=int,
    default=4,
    help="Number of Conformer blocks for --brain_model_arch conformer.",
)
argparser.add_argument(
    "--conformer_downsample",
    type=int,
    default=4,
    help="Temporal stride in the Conformer conv frontend.",
)
argparser.add_argument(
    "--conformer_ff_mult",
    type=int,
    default=4,
    help="Feed-forward expansion multiplier for Conformer blocks.",
)
argparser.add_argument(
    "--conformer_conv_kernel",
    type=int,
    default=31,
    help="Depthwise convolution kernel size for Conformer blocks.",
)

argparser.add_argument(
    "--attention_heads",
    type=int,
    default=4,
    help="attention_heads in case of using attention",
)
argparser.add_argument(
    "--use_attention_mask",
    action="store_true",
    help="Enable transformer key_padding_mask during attention (default off)"
)

# Add batch_size argument
argparser.add_argument(
    "--batch_size",
    type=int,
    default=None,
    help="Override the batch size (default: use value from config)",
)
argparser.add_argument(
    "--val_batch_size",
    type=int,
    default=None,
    help="Validation batch size (default: match --batch_size)",
)
argparser.add_argument(
    "--test_batch_size",
    type=int,
    default=None,
    help="Test batch size (default: match --batch_size)",
)
argparser.add_argument(
    "--precision",
    type=str,
    default="32-true",
    help="Lightning precision mode (e.g., 32-true, 16-mixed, bf16-mixed)",
)
argparser.add_argument(
    "--accumulate_grad_batches",
    type=int,
    default=1,
    help="Number of batches to accumulate gradients over (default: 1)",
)
argparser.add_argument(
    "--use_negative_queue",
    action="store_true",
    help="Enable a FIFO queue of target embeddings as extra contrastive negatives",
)
argparser.add_argument(
    "--negative_queue_size",
    type=int,
    default=4096,
    help="Maximum number of queued target embeddings used as extra negatives",
)
argparser.add_argument(
    "--semantic_negative_bank_npz",
    action="append",
    default=[],
    help="Packed NPZ whose semantic labels are appended as train-only contrastive negatives.",
)
argparser.add_argument(
    "--semantic_negative_bank_key",
    type=str,
    default=None,
    help="Optional explicit embedding key to read from --semantic_negative_bank_npz.",
)
argparser.add_argument(
    "--semantic_negative_bank_mode",
    type=str,
    default="off",
    choices=["off", "all", "sample", "hard", "hard_mixed"],
    help="How to draw static semantic negatives from the bank during training.",
)
argparser.add_argument(
    "--semantic_negative_bank_size",
    type=int,
    default=0,
    help="Maximum semantic bank negatives appended per batch; 0 means mode default.",
)
argparser.add_argument(
    "--semantic_negative_bank_topk",
    type=int,
    default=16,
    help="Per-row nearest neighbours used by hard semantic-negative mining.",
)
argparser.add_argument(
    "--semantic_negative_bank_start_epoch",
    type=int,
    default=0,
    help="Epoch before which static semantic bank negatives are disabled.",
)
argparser.add_argument(
    "--semantic_negative_bank_exclude_positive_threshold",
    type=float,
    default=0.9995,
    help="Drop bank candidates with cosine similarity at or above this threshold to a batch positive.",
)
argparser.add_argument(
    "--semantic_negative_bank_max_rows",
    type=int,
    default=0,
    help="Optional global row cap applied after concatenating semantic negative banks.",
)
# Add loss type argument
argparser.add_argument(
    "--loss_type",
    type=str,
    default="clip",
    help="The loss type [siglip, dsiglip, clip]",
)

argparser.add_argument(
    "--jitter_augmentation",
    action="store_true",
    help="Enable ±20% time shift jitter augmentation on MEG samples"
)
# MEG contrastive augmentations
argparser.add_argument(
    "--use_easy_positive_augmentation",
    action="store_true",
    help="Add light MEG augmentations as extra positive views for contrastive loss"
)
argparser.add_argument(
    "--use_hard_negative_augmentation",
    action="store_true",
    help="Add heavier MEG augmentations as hard negatives in the contrastive candidate pool"
)
argparser.add_argument(
    "--num_easy_augmentations",
    type=int,
    default=None,
    help="How many easy (light) augmentations to generate per sample (default: model default)"
)
argparser.add_argument(
    "--num_hard_augmentations",
    type=int,
    default=None,
    help="How many hard (heavy) augmentations to generate per sample (default: model default)"
)
argparser.add_argument(
    "--easy_noise_std",
    type=float,
    default=None,
    help="Gaussian noise std for easy augmentations (default: 0.01)"
)
argparser.add_argument(
    "--easy_time_jitter",
    type=int,
    default=None,
    help="Max time jitter (samples) for easy augmentations (default: 5)"
)
argparser.add_argument(
    "--easy_channel_drop_p",
    type=float,
    default=None,
    help="Channel dropout prob for easy augmentations (default: 0.05)"
)
argparser.add_argument(
    "--hard_noise_std",
    type=float,
    default=None,
    help="Gaussian noise std for hard augmentations (default: 0.05)"
)
argparser.add_argument(
    "--hard_time_jitter",
    type=int,
    default=None,
    help="Max time jitter (samples) for hard augmentations (default: 25)"
)
argparser.add_argument(
    "--hard_channel_drop_p",
    type=float,
    default=None,
    help="Channel dropout prob for hard augmentations (default: 0.2)"
)
argparser.add_argument(
    "--hard_augmentation_mode",
    type=str,
    default=None,
    choices=["shift", "phase_randomized"],
    help="Hard negative augmentation mode (default: shift)",
)
argparser.add_argument(
    "--hard_neg_start_epoch",
    type=int,
    default=None,
    help="Epoch to start applying hard negative augmentations (default: 0)",
)
argparser.add_argument(
    "--vicreg_weight_loss",
    type=float,
    default=None,
    help="Adding a vic_reg loss",
)

# Add dynamic loss weights argument
argparser.add_argument(
    "--use_dynamic_loss_weights",
    action="store_true",
    help="Enable dynamic annealing/decay of loss weights (cosine warmup, uniformity decay)"
)

argparser.add_argument(
    "--duration_sampler_start_epoch",
    type=int,
    default=0,
    help="Epoch to start using DurationAwareBatchSampler (default: 0 means use from the beginning)"
)

argparser.add_argument(
    "--batch_sampler_key",
    type=str,
    default="meg_duration",
    choices=["meg_duration", "sentence_word_count"],
    help=(
        "Numeric value used by DurationAwareBatchSampler. "
        "'sentence_word_count' groups similarly long texts to reduce length confounds."
    ),
)
argparser.add_argument(
    "--batch_sampler_pool_size",
    type=int,
    default=250,
    help="Candidate pool size for DurationAwareBatchSampler.",
)

argparser.add_argument(
    "--unique_word_batches",
    action="store_true",
    help="Ensure each batch contains at most one occurrence of any word type",
)

# Collate strategy for variable-length MEG
argparser.add_argument(
    "--collate",
    type=str,
    default="auto",
    choices=["auto", "pad", "none"],
    help=(
        "Collate strategy for variable-length MEG: 'pad' = pad/truncate to the configured segment length; "
        "'none' = no collate; 'auto' = pad unless --load_words is set."
    ),
)

# Add use_projection_head argument
argparser.add_argument(
    "--use_projection_head",
    action="store_true",
    help="Enable the use of a projection head MLP after pooling"
)

argparser.add_argument(
    "--vicreg_sim_coeff",
    type=float,
    default=2.0,
    help="Weight for VICReg similarity (invariance) term"
)
argparser.add_argument(
    "--vicreg_std_coeff",
    type=float,
    default=1.0,
    help="Weight for VICReg variance term"

)
argparser.add_argument(
    "--vicreg_cov_coeff",
    type=float,
    default=1.0,
    help="Weight for VICReg covariance term"
)

argparser.add_argument(
    "--use_mmd",
    action="store_true",
    help="Enable use of MMD loss"
)

argparser.add_argument(
    "--mmd_weight",
    type=float,
    default=1.0,
    help="Weight for the MMD loss term"
)

argparser.add_argument(
    "--norm_loss_weight",
    type=float,
    default=0.0,
    help="Weight for the norm alignment loss term"
)

# Add alignment_loss_weight argument 
argparser.add_argument(
    "--alignment_loss_weight",
    type=float,
    default=0.0,
    help="Weight for the alignment loss term"
)

# Add norm_loss_start_epoch argument
argparser.add_argument(
    "--norm_loss_start_epoch",
    type=int,
    default=0,
    help="Epoch to start applying norm loss (default: 0 means apply from the beginning)"
)


# Add cosine_loss_weight argument
argparser.add_argument(
    "--cosine_loss_weight",
    type=float,
    default=0.0,
    help="Weight for the cosine alignment loss term"
)
argparser.add_argument(
    "--residual_cosine_loss_weight",
    type=float,
    default=0.0,
    help="Weight for cosine alignment after subtracting --semantic_residual_center_mean_npz train_mean.",
)
argparser.add_argument(
    "--residual_contrastive_loss_weight",
    type=float,
    default=0.0,
    help="Weight for contrastive loss after subtracting --semantic_residual_center_mean_npz train_mean.",
)

argparser.add_argument(
    "--contrastive_loss_weight",
    type=float,
    default=1.0,
    help="Weight for the contrastive loss term"
)
argparser.add_argument(
    "--contrastive_init_temperature",
    type=float,
    default=None,
    help="Optional initial contrastive temperature scale. SigLIP default is 10; CLIP default is 1/0.07.",
)
argparser.add_argument(
    "--contrastive_init_bias",
    type=float,
    default=None,
    help="Optional initial contrastive bias for SigLIP-style losses. Default is -10.",
)

argparser.add_argument(
    "--variance_alignment_var_weight",
    type=float,
    default=0.0,
    help="Weight for the variance alignment (per-dimension variance match)"
)

argparser.add_argument(
    "--variance_alignment_cov_weight",
    type=float,
    default=0.0,
    help="Weight for the covariance alignment (off-diagonal match)"
)

argparser.add_argument(
    "--variance_alignment_start_epoch",
    type=int,
    default=0,
    help="Epoch to start applying variance alignment loss"
)

# Add uniformity_loss_weight argument
argparser.add_argument(
    "--uniformity_loss_weight",
    type=float,
    default=0.0,
    help="Weight for the uniformity loss term"
)

# Add load_words argument
argparser.add_argument(
    "--load_words",
    action="store_true",
    help="Load word-level semantic vectors instead of sentence-level"
)

# Add embedding_type argument
argparser.add_argument(
    "--embedding_type",
    type=str,
    default="SONAR",
    help="Which embeddings to load from NPZ: 'SONAR', 'E_5', 'ADA', 'GTR_T5', or 'T5_ELF'"
)

argparser.add_argument(
    "--target_type",
    type=str,
    default="semantic_vector",
    choices=["semantic_vector", "t5_elf"],
    help="Training target family. 't5_elf' predicts [B, 128, 512] T5-small encoder latents with masked MSE.",
)

argparser.add_argument(
    "--t5_num_tokens",
    type=int,
    default=128,
    help="Number of padded T5 encoder tokens for --target_type t5_elf.",
)

argparser.add_argument(
    "--t5_hidden_dim",
    type=int,
    default=512,
    help="T5 encoder hidden dimension for --target_type t5_elf.",
)

argparser.add_argument(
    "--t5_brain_dim",
    type=int,
    default=512,
    help="Flat MEG representation size before the T5 latent projection head.",
)

# Add embedding_dim override argument
argparser.add_argument(
    "--embedding_dim",
    type=int,
    default=None,
    help="Override embedding_dim from config (e.g., 768 for gtr-t5-base)",
)

# Add segment_ms argument
argparser.add_argument(
    "--segment_ms",
    type=int,
    default=None,
    help="Fixed segment length in milliseconds (e.g., 3000). If not set, takes the value from the event duration",
)

# Add semantic set argument
argparser.add_argument(
    "--set",
    nargs="+",
    default=["sentences"],
    help=(
        "Which semantic set(s) to load: sentences | occurrence | variety. "
        "Pass multiple as separate args (e.g., --set variety occurrence) or comma/plus in one arg (e.g., 'variety,occurrence' or 'variety+occurrence'). "
        "Alias 'both' expands to variety+occurrence."
    ),
)

# Add validation_set argument
argparser.add_argument(
    "--validation_set",
    type=str,
    default=None,
    help="Override semantic set(s) used for validation/test (e.g., 'sentences', 'occurrence', 'variety', or 'variety,occurrence').",
)

# Add schedule_learning_progression_epochs_num argument
argparser.add_argument(
    "--schedule_learning_progression_epochs_num",
    type=int,
    default=40,
    help="Number of epochs over which to progress dynamic loss schedules"
)

# Add warmup_epochs argument
argparser.add_argument(
    "--warmup_epochs",
    type=int,
    default=5,
    help="Number of warmup epochs for learning rate schedule"
)

# Add min_learning_rate argument
argparser.add_argument(
    "--min_learning_rate",
    type=float,
    default=0.0,
    help="Minimum learning rate at the end of cosine decay"
)

argparser.add_argument(
    "--loss_norm_kind",
    type=str,
    default="xy",
    choices=["x", "y", "xy"],
    help="How to normalize vectors before similarity in the contrastive loss."
)
argparser.add_argument(
    "--notes",
    type=str,
    default=None,
    help="Optional W&B run notes",
)
argparser.add_argument(
    "--val_rsa_every_n_epochs",
    type=int,
    default=5,
    help="Compute val RSA Spearman every N validation epochs (1 = every epoch).",
)

"""Training script for the semantic decoder model."""
args = argparser.parse_args()
if args.resume_ckpt and args.init_ckpt:
    raise ValueError("--resume_ckpt and --init_ckpt are mutually exclusive")
if args.test_ckpt and (args.resume_ckpt or args.init_ckpt):
    raise ValueError("--test_ckpt cannot be combined with --resume_ckpt or --init_ckpt")
if (
    (args.residual_cosine_loss_weight > 0.0 or args.residual_contrastive_loss_weight > 0.0)
    and args.semantic_target_center_mean_npz
):
    raise ValueError(
        "Residual-space losses expect raw semantic targets; do not combine them "
        "with --semantic_target_center_mean_npz."
    )
if args.ada_residual_target_mode != "none" and not args.ada_residual_target_mu_npz:
    raise ValueError("--ada_residual_target_mu_npz is required when --ada_residual_target_mode != none")
if args.ada_residual_target_mode != "none" and args.semantic_target_center_mean_npz:
    raise ValueError(
        "--ada_residual_target_mode expects raw ADA packed targets; do not combine "
        "it with --semantic_target_center_mean_npz."
    )
log_cuda_environment()

# --- Normalize semantic set(s) -------------------------------------------------
_allowed_sets = {"sentences", "occurrence", "variety"}


def _normalize_semantic_sets(raw, *, default: list[str], arg_name: str) -> list[str]:
    if isinstance(raw, (list, tuple, set)):
        tokens = []
        for item in raw:
            for part in str(item).split(","):
                tokens.extend(part.split("+"))
    elif raw is None:
        tokens = list(default)
    else:
        tokens = [t for part in str(raw).split(",") for t in part.split("+")]

    tokens = [t.strip().lower() for t in tokens if t and t.strip()]
    if any(t in {"both", "varocc", "var+occ", "occ+var"} for t in tokens):
        tokens = [
            t for t in tokens
            if t not in {"both", "varocc", "var+occ", "occ+var"}
        ] + ["variety", "occurrence"]
    if len(tokens) == 0:
        tokens = list(default)

    seen = set()
    normalized = []
    for token in tokens:
        if token not in _allowed_sets:
            raise ValueError(
                f"Invalid {arg_name} value '{token}'. "
                f"Allowed: {_allowed_sets} or aliases 'both'."
            )
        if token not in seen:
            seen.add(token)
            normalized.append(token)
    return normalized


set_list = _normalize_semantic_sets(args.set, default=["sentences"], arg_name="--set")

args.set_list = set_list
args.libribrain_aux_set_list = _normalize_semantic_sets(
    args.libribrain_aux_set,
    default=args.set_list,
    arg_name="--libribrain_aux_set",
)

# Normalize embedding type aliases
args.embedding_type = str(args.embedding_type).upper()

L.seed_everything(args.seed, workers=True)

if args.deterministic:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)

# Load the training config
with open(args.config, "r") as f:
    config = yaml.safe_load(f)

if args.max_epochs is not None:
    config["max_epochs"] = int(args.max_epochs)

resolved_loss_type = args.loss_type if args.loss_type is not None else config["loss_type"]

# Allow CLI override of embedding dimension
if args.embedding_dim is not None:
    config["embedding_dim"] = int(args.embedding_dim)
elif args.target_type == "t5_elf":
    config["embedding_dim"] = int(args.t5_brain_dim)

if "use_projection_head" not in config:
    config["use_projection_head"] = args.use_projection_head
if "load_words" not in config:
    config["load_words"] = args.load_words
if "jitter_augmentation" not in config:
    config["jitter_augmentation"] = args.jitter_augmentation
# Augmentation defaults if not present in config
config.setdefault("use_easy_positive_augmentation", False)
config.setdefault("use_hard_negative_augmentation", False)
config.setdefault("num_easy_augmentations", 1)
config.setdefault("num_hard_augmentations", 1)
config.setdefault("easy_noise_std", 0.01)
config.setdefault("easy_time_jitter", 5)
config.setdefault("easy_channel_drop_p", 0.05)
config.setdefault("hard_noise_std", 0.05)
config.setdefault("hard_time_jitter", 25)
config.setdefault("hard_channel_drop_p", 0.2)
config.setdefault("hard_augmentation_mode", "shift")
config.setdefault("hard_neg_start_epoch", 0)
config.setdefault("use_negative_queue", False)
config.setdefault("negative_queue_size", 4096)
# Add config fallback for use_dynamic_loss_weights
if "use_dynamic_loss_weights" not in config:
    config["use_dynamic_loss_weights"] = args.use_dynamic_loss_weights

# Resolve segment length preference (CLI > config > dataset default)
segment_ms_value = args.segment_ms if args.segment_ms is not None else config.get("segment_ms", None)

load_words_flag = args.load_words if args.load_words is not None else config["load_words"]
jitter_aug_flag = args.jitter_augmentation if args.jitter_augmentation else config["jitter_augmentation"]
easy_aug_flag = args.use_easy_positive_augmentation or config.get("use_easy_positive_augmentation", False)
hard_aug_flag = args.use_hard_negative_augmentation or config.get("use_hard_negative_augmentation", False)
negative_queue_flag = args.use_negative_queue or config.get("use_negative_queue", False)


def _word_count(value) -> int:
    text = str(value).strip()
    return max(1, len(text.split())) if text else 0


def _dataset_batch_sampler_values(dataset, key: str) -> list[int]:
    if key == "meg_duration":
        return [int(x) for x in dataset.durations]
    if key == "sentence_word_count":
        sentence_counts = getattr(dataset, "sentence_word_counts", None)
        if sentence_counts is not None:
            return [int(x) for x in sentence_counts]
        sentences = getattr(dataset, "sentences", None)
        if sentences is not None:
            return [_word_count(PackedMEG2SEMDataset._clean_scalar(x)) for x in sentences]
        print(
            "[batch_sampler] sentence_word_count requested but dataset has no "
            "sentence metadata; falling back to MEG durations.",
            flush=True,
        )
        return [int(x) for x in dataset.durations]
    raise ValueError(f"Unsupported batch sampler key: {key}")


def _dataset_unique_keys(dataset) -> list:
    sentences = getattr(dataset, "sentences", None)
    if sentences is not None:
        return [str(PackedMEG2SEMDataset._clean_scalar(x)) for x in sentences]
    return list(range(len(dataset)))


run_keys = []
# Determine which books to train on (CLI overrides config)
books_source = args.books if args.books is not None else config["books"]
if isinstance(books_source, str):
    tokens = []
    for part in books_source.replace(",", " ").split():
        if part.strip():
            tokens.append(part.strip())
    books_for_training = tokens
elif isinstance(books_source, (list, tuple)):
    books_for_training = [str(b) for b in books_source]
else:
    raise ValueError(f"Invalid books specification: {books_source}")

aux_books_for_training = (
    _parse_cli_token_list(args.libribrain_aux_books)
    if args.libribrain_aux_books is not None
    else list(books_for_training)
)

train_sets, val_sets, test_sets = [], [], []
all_durations = []
all_batch_keys = []
train_source_labels = []
supports_duration_sampler = args.dataset == "libribrain"

subject_id_map = {"0": 0}

if args.dataset == "gwilliams":
    if not args.gwilliams_serialized_path or not args.gwilliams_semantic_root:
        raise ValueError(
            "--gwilliams_serialized_path and --gwilliams_semantic_root are required when --dataset gwilliams"
        )

    gw_dataset = GwilliamsSemanticVectors(
        serialized_path=args.gwilliams_serialized_path,
        semantic_root=args.gwilliams_semantic_root,
        fallback_serialized_paths=args.gwilliams_fallback_serialized_paths or [],
        embedding_key=args.gwilliams_embedding_key,
        include_subjects=args.gwilliams_subjects or [],
        include_sessions=args.gwilliams_sessions or [],
        include_tasks=args.gwilliams_tasks or [],
        include_info=True,
        standardize=True,
        segment_ms=segment_ms_value if segment_ms_value is not None else 3000,
    )

    gw_subjects = list(args.gwilliams_subjects or gw_dataset.subjects)
    subject_id_map = {str(subject): idx for idx, subject in enumerate(gw_subjects)}

    config["input_dim"] = int(gw_dataset.n_channels)
    if args.embedding_dim is None:
        config["embedding_dim"] = int(gw_dataset.embedding_dim)

    n_total = len(gw_dataset)
    test_size = int(n_total * args.gwilliams_test_fraction) if n_total > 2 else 0
    val_size = int(n_total * args.gwilliams_val_fraction) if n_total > 2 else 0
    if test_size == 0 and n_total >= 3:
        test_size = 1
    if val_size == 0 and n_total - test_size >= 2:
        val_size = 1
    if val_size + test_size >= n_total:
        if test_size > 0:
            test_size -= 1
        elif val_size > 0:
            val_size -= 1
    train_size = n_total - val_size - test_size
    if train_size <= 0:
        raise ValueError("Not enough Gwilliams samples after train/val/test split.")

    split_lengths = [train_size]
    if val_size > 0:
        split_lengths.append(val_size)
    if test_size > 0:
        split_lengths.append(test_size)
    split_generator = torch.Generator().manual_seed(args.seed)
    splits = torch.utils.data.random_split(gw_dataset, split_lengths, generator=split_generator)

    train_sets = splits[0]
    val_sets = splits[1] if val_size > 0 else splits[0]
    if test_size > 0:
        test_sets = splits[2] if val_size > 0 else splits[1]
    else:
        test_sets = val_sets
    durations = [gw_dataset.points_per_sample] * len(train_sets)
elif args.dataset == "armeni":
    if not args.armeni_serialized_path or not args.armeni_semantic_root:
        raise ValueError(
            "--armeni_serialized_path and --armeni_semantic_root are required when --dataset armeni"
        )

    armeni_subjects = list(args.armeni_subjects or [])
    armeni_sessions = list(args.armeni_sessions or ARMENI_SESSIONS)
    armeni_tasks = list(args.armeni_tasks or [])
    val_sessions = list(args.armeni_val_sessions or [])
    test_sessions = list(args.armeni_test_sessions or [])
    overlap_sessions = set(val_sessions) & set(test_sessions)
    if overlap_sessions:
        raise ValueError(
            f"Armeni val/test session overlap is not allowed: {sorted(overlap_sessions)}"
        )
    holdout_sessions = set(val_sessions) | set(test_sessions)
    train_sessions = [session for session in armeni_sessions if session not in holdout_sessions]
    if not train_sessions:
        raise ValueError("No Armeni training sessions remain after val/test holdouts.")

    common_kwargs = dict(
        serialized_path=args.armeni_serialized_path,
        semantic_root=args.armeni_semantic_root,
        embedding_key=args.armeni_embedding_key,
        include_subjects=armeni_subjects,
        include_tasks=armeni_tasks,
        include_info=True,
        standardize=True,
        segment_ms=segment_ms_value,
    )

    train_sets = ArmeniSemanticVectors(
        include_sessions=train_sessions,
        **common_kwargs,
    )
    val_sets = ArmeniSemanticVectors(
        include_sessions=val_sessions,
        channel_means=train_sets.channel_means,
        channel_stds=train_sets.channel_stds,
        **common_kwargs,
    )
    test_sets = ArmeniSemanticVectors(
        include_sessions=test_sessions,
        channel_means=train_sets.channel_means,
        channel_stds=train_sets.channel_stds,
        **common_kwargs,
    )

    active_subjects = list(args.armeni_subjects or train_sets.subjects)
    subject_id_map = {str(subject): idx for idx, subject in enumerate(active_subjects)}
    config["input_dim"] = int(train_sets.n_channels)
    if args.embedding_dim is None:
        config["embedding_dim"] = int(train_sets.embedding_dim)
    durations = [train_sets.points_per_sample] * len(train_sets)
else:
    themoth_run_keys = _build_themoth_run_keys(
        subject=args.libribrain_themoth_subject,
        run=args.libribrain_themoth_run,
        sessions=_parse_cli_token_list(args.libribrain_themoth_sessions),
    ) if args.libribrain_include_themoth else []
    _register_libribrain_run_keys(
        [run_key for book in books_for_training for run_key in _build_sherlock_run_keys(int(book))]
        + [run_key for book in aux_books_for_training for run_key in _build_sherlock_run_keys(int(book))]
        + themoth_run_keys
    )

    if args.libribrain_train_packed_npz:
        if args.libribrain_include_themoth:
            raise ValueError("--libribrain_train_packed_npz cannot be combined with --libribrain_include_themoth yet.")
        dataset = PackedMEG2SEMDataset(
            args.libribrain_train_packed_npz,
            embedding_type=args.embedding_type,
            center_mean_npz=args.semantic_target_center_mean_npz,
            include_info=True,
            split_name="train",
        )
        config["input_dim"] = int(dataset.input_dim)
        if args.embedding_dim is None:
            config["embedding_dim"] = int(dataset.embedding_dim)
        all_durations.append(_dataset_batch_sampler_values(dataset, args.batch_sampler_key))
        all_batch_keys.extend(_dataset_unique_keys(dataset))
        train_source_labels.extend(["main"] * len(dataset.durations))
        train_sets.append(dataset)
    else:
        for idx in books_for_training:
            idx = int(idx)
            include_sessions = _build_sherlock_run_keys(idx)
            dataset = LibriBrainSemanticVectorsFlexible(
                data_path=config['data_path'],
                semantic_data_path=args.libribrain_semantic_root,
                preprocessing_str="bads+headpos+sss+notch+bp+ds",
                include_run_keys=include_sessions,
                include_info=True,
                jitter_augmentation=jitter_aug_flag,
                set=args.set_list,
                embedding_type=args.embedding_type,
                segment_ms=segment_ms_value,
            )
            all_durations.append(_dataset_batch_sampler_values(dataset, args.batch_sampler_key))
            all_batch_keys.extend(_dataset_unique_keys(dataset))
            train_source_labels.extend(["main"] * len(dataset.durations))
            train_sets.append(dataset)

    if args.libribrain_include_themoth:
        if not args.libribrain_themoth_root:
            raise ValueError(
                "--libribrain_themoth_root is required when --libribrain_include_themoth is set"
            )
        themoth_data_root = _normalize_libribrain_root_for_task(args.libribrain_themoth_root, "TheMoth")
        themoth_semantic_root = _normalize_libribrain_root_for_task(
            args.libribrain_themoth_semantic_root or args.libribrain_themoth_root,
            "TheMoth",
        )
        themoth_dataset = LibriBrainSemanticVectorsFlexible(
            data_path=themoth_data_root,
            semantic_data_path=themoth_semantic_root,
            preprocessing_str="bads+headpos+sss+notch+bp+ds",
            include_run_keys=themoth_run_keys,
            include_info=True,
            jitter_augmentation=jitter_aug_flag,
            set=args.set_list,
            embedding_type=args.embedding_type,
            segment_ms=segment_ms_value,
        )
        all_durations.append(_dataset_batch_sampler_values(themoth_dataset, args.batch_sampler_key))
        all_batch_keys.extend(_dataset_unique_keys(themoth_dataset))
        train_source_labels.extend(["main"] * len(themoth_dataset.durations))
        train_sets.append(themoth_dataset)

    if args.libribrain_aux_semantic_root:
        aux_segment_ms = (
            args.libribrain_aux_segment_ms
            if args.libribrain_aux_segment_ms is not None
            else segment_ms_value
        )
        for idx in aux_books_for_training:
            idx = int(idx)
            aux_dataset = LibriBrainSemanticVectorsFlexible(
                data_path=config['data_path'],
                semantic_data_path=args.libribrain_aux_semantic_root,
                preprocessing_str="bads+headpos+sss+notch+bp+ds",
                include_run_keys=_build_sherlock_run_keys(idx),
                include_info=True,
                jitter_augmentation=jitter_aug_flag,
                set=args.libribrain_aux_set_list,
                embedding_type=args.embedding_type,
                segment_ms=aux_segment_ms,
            )
            all_durations.append(_dataset_batch_sampler_values(aux_dataset, args.batch_sampler_key))
            all_batch_keys.extend(_dataset_unique_keys(aux_dataset))
            train_source_labels.extend(["auxiliary"] * len(aux_dataset.durations))
            train_sets.append(
                TaggedDataset(
                    aux_dataset,
                    source="libribrain_aux",
                    is_auxiliary=True,
                )
            )
            print(
                f"[libribrain_aux] book={idx} samples={len(aux_dataset)} "
                f"segment_ms={aux_segment_ms} root={args.libribrain_aux_semantic_root}"
            )

    if args.libribrain_aux_packed_npz:
        for aux_index, (aux_path, aux_row_limit) in enumerate(
            _parse_packed_npz_specs(args.libribrain_aux_packed_npz)
        ):
            aux_packed_dataset = PackedMEG2SEMDataset(
                aux_path,
                embedding_type=args.embedding_type,
                center_mean_npz=args.semantic_target_center_mean_npz,
                include_info=True,
                split_name=f"auxiliary_{aux_index}",
                row_limit=aux_row_limit,
            )
            all_durations.append(_dataset_batch_sampler_values(aux_packed_dataset, args.batch_sampler_key))
            all_batch_keys.extend(_dataset_unique_keys(aux_packed_dataset))
            train_source_labels.extend(["auxiliary"] * len(aux_packed_dataset.durations))
            train_sets.append(
                TaggedDataset(
                    aux_packed_dataset,
                    source=f"libribrain_aux_packed_{aux_index}",
                    is_auxiliary=True,
                )
            )
            print(
                f"[libribrain_aux] packed samples={len(aux_packed_dataset)} "
                f"root={aux_path} row_limit={aux_row_limit}",
                flush=True,
            )

    valset_to_use = args.validation_set if args.validation_set else args.set_list

    # Default validation/test holdout stays Sherlock1 run-2 (legacy setup),
    # but for book9-only training we hold out Sherlock9 sessions 11/12 run-1.
    if len(books_for_training) == 1 and int(books_for_training[0]) == 9:
        val_run_keys = [("0", "11", "Sherlock9", "1")]
        test_run_keys = [("0", "12", "Sherlock9", "1")]
    else:
        val_run_keys = [("0", "11", "Sherlock1", "2")]
        test_run_keys = [("0", "12", "Sherlock1", "2")]

    if args.libribrain_val_packed_npz:
        val_sets.append(PackedMEG2SEMDataset(
            args.libribrain_val_packed_npz,
            embedding_type=args.embedding_type,
            center_mean_npz=args.semantic_target_center_mean_npz,
            include_info=True,
            split_name="validation",
        ))
    else:
        val_sets.append(LibriBrainSemanticVectorsFlexible(
            data_path=config['data_path'],
            semantic_data_path=args.libribrain_semantic_root,
            preprocessing_str="bads+headpos+sss+notch+bp+ds",
            include_run_keys=val_run_keys,
            include_info=True,
            set=valset_to_use,
            embedding_type=args.embedding_type,
            segment_ms=segment_ms_value,
        ))
    if args.libribrain_test_packed_npz:
        test_sets.append(PackedMEG2SEMDataset(
            args.libribrain_test_packed_npz,
            embedding_type=args.embedding_type,
            center_mean_npz=args.semantic_target_center_mean_npz,
            include_info=True,
            split_name="test",
        ))
    else:
        test_sets.append(LibriBrainSemanticVectorsFlexible(
            data_path=config['data_path'],
            semantic_data_path=args.libribrain_semantic_root,
            preprocessing_str="bads+headpos+sss+notch+bp+ds",
            include_run_keys=test_run_keys,
            include_info=True,
            set=valset_to_use,
            embedding_type=args.embedding_type,
            segment_ms=segment_ms_value,
        ))

    train_sets = torch.utils.data.ConcatDataset(train_sets)
    durations = [d for sublist in all_durations for d in sublist]
    if len(train_source_labels) != len(durations):
        raise RuntimeError(
            f"train_source_labels length {len(train_source_labels)} does not match "
            f"durations length {len(durations)}"
        )
    val_sets = torch.utils.data.ConcatDataset(val_sets)
    test_sets = torch.utils.data.ConcatDataset(test_sets)

batch_size = args.batch_size if args.batch_size is not None else config["batch_size"]
val_batch_size = args.val_batch_size if args.val_batch_size is not None else batch_size
test_batch_size = args.test_batch_size if args.test_batch_size is not None else batch_size

if not train_source_labels:
    train_source_labels = ["main"] * len(train_sets)
if not all_batch_keys or len(all_batch_keys) != len(train_sets):
    all_batch_keys = list(range(len(train_sets)))

if not (0 < float(args.train_subset_fraction) <= 1.0):
    raise ValueError("--train_subset_fraction must be in the interval (0, 1].")

if float(args.train_subset_fraction) < 1.0:
    subset_seed = args.train_subset_seed if args.train_subset_seed is not None else args.seed
    n_total = len(train_sets)
    n_keep = max(1, int(round(n_total * float(args.train_subset_fraction))))
    g = torch.Generator()
    g.manual_seed(int(subset_seed))
    subset_indices = torch.randperm(n_total, generator=g)[:n_keep].tolist()
    train_sets = torch.utils.data.Subset(train_sets, subset_indices)
    durations = [durations[i] for i in subset_indices]
    all_batch_keys = [all_batch_keys[i] for i in subset_indices]
    train_source_labels = [train_source_labels[i] for i in subset_indices]
    print(
        f"[train_subset] keeping {n_keep}/{n_total} samples "
        f"({float(args.train_subset_fraction):.3f}) with seed={subset_seed}"
    )

def pad_collate_fn(batch):
    # Dynamic padding uses the longest sample in the batch, capped to the
    # configured segment length. This avoids silently truncating >10s windows.
    if segment_ms_value is not None:
        max_len_cap = int(round(float(segment_ms_value) * 250.0 / 1000.0))
    else:
        max_len_cap = 2500
    batch_max_len = max(item[0].shape[1] for item in batch)
    max_len = min(batch_max_len, max_len_cap)
    padded_data = []
    labels = []
    infos = []

    for item in batch:
        if len(item) == 3:
            data, label, info = item
        elif len(item) == 2:
            data, label = item
            info = None
        else:
            raise ValueError(f"Unexpected batch item structure of length {len(item)}")
        c, t = data.shape
        if t < max_len:
            pad_size = max_len - t
            padding = torch.zeros(c, pad_size)
            data = torch.cat([data, padding], dim=1)
        elif t > max_len:
            data = data[:, :max_len]
        padded_data.append(data)
        labels.append(label if torch.is_tensor(label) else torch.tensor(label))
        infos.append(info)

    data_tensor = torch.stack(padded_data)
    labels_tensor = torch.stack(labels)
    if all(info is None for info in infos):
        return data_tensor, labels_tensor
    return data_tensor, labels_tensor, infos

# Resolve collate function based on flag and data granularity
def _resolve_collate_fn():
    if args.collate == "pad":
        return pad_collate_fn
    if args.collate == "none":
        return None
    # auto: if loading word-level (fixed length), skip padding; otherwise pad
    return None if (args.load_words or (config.get("load_words", False) and not args.load_words)) else pad_collate_fn

collate_fn_for_loaders = _resolve_collate_fn()


class EpochShuffleSampler(torch.utils.data.Sampler[int]):
    """
    Deterministic per-epoch shuffle sampler.
    This keeps resumed runs aligned with uninterrupted runs at the same epoch.
    """

    def __init__(self, data_source, seed: int = 42):
        self.data_source = data_source
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        n = len(self.data_source)
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        yield from torch.randperm(n, generator=g).tolist()

    def __len__(self):
        return len(self.data_source)


use_aux_mixed_sampler = (
    args.dataset == "libribrain"
    and (bool(args.libribrain_aux_semantic_root) or bool(args.libribrain_aux_packed_npz))
    and any(label == "auxiliary" for label in train_source_labels)
)

# Choose loader depending on flag
if use_aux_mixed_sampler:
    train_epoch_sampler = SourceMixBatchSampler(
        train_source_labels,
        batch_size=batch_size,
        aux_fraction=args.libribrain_aux_fraction,
        seed=args.seed,
        drop_last=False,
    )
    print(
        "[libribrain_aux] using SourceMixBatchSampler "
        f"aux_fraction={args.libribrain_aux_fraction:.3f} "
        f"main={sum(label != 'auxiliary' for label in train_source_labels)} "
        f"aux={sum(label == 'auxiliary' for label in train_source_labels)} "
        f"batches_per_epoch={len(train_epoch_sampler)}"
    )
    train_loader = torch.utils.data.DataLoader(
        train_sets,
        batch_sampler=train_epoch_sampler,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn_for_loaders
    )
    if args.unique_word_batches:
        val_unique_sampler = UniqueWithinBatchSampler(
            val_sets,
            batch_size=val_batch_size,
            shuffle=False,
            seed=args.seed,
        )
        val_loader = torch.utils.data.DataLoader(
            val_sets,
            batch_sampler=val_unique_sampler,
            num_workers=config["num_workers"],
            pin_memory=True,
            collate_fn=collate_fn_for_loaders
        )
        test_unique_sampler = UniqueWithinBatchSampler(
            test_sets,
            batch_size=test_batch_size,
            shuffle=False,
            seed=args.seed,
        )
        test_loader = torch.utils.data.DataLoader(
            test_sets,
            batch_sampler=test_unique_sampler,
            num_workers=config["num_workers"],
            pin_memory=True,
            collate_fn=collate_fn_for_loaders
        )
    else:
        val_loader = torch.utils.data.DataLoader(
            val_sets,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=config["num_workers"],
            pin_memory=True,
            collate_fn=collate_fn_for_loaders
        )
        test_loader = torch.utils.data.DataLoader(
            test_sets,
            batch_size=test_batch_size,
            shuffle=False,
            num_workers=config["num_workers"],
            pin_memory=True,
            collate_fn=collate_fn_for_loaders
        )
elif args.unique_word_batches:
    if (
        supports_duration_sampler
        and args.batch_sampler_key == "sentence_word_count"
        and not use_aux_mixed_sampler
    ):
        train_epoch_sampler = DurationAwareBatchSampler(
            durations=durations,
            batch_size=batch_size,
            pool_size=args.batch_sampler_pool_size,
            drop_last=False,
            seed=args.seed,
            keys=all_batch_keys,
            enforce_unique_keys=True,
        )
        print(
            "[batch_sampler] using sentence_word_count-aware unique batches "
            f"pool_size={args.batch_sampler_pool_size} batches_per_epoch={len(train_epoch_sampler)}",
            flush=True,
        )
        train_loader = torch.utils.data.DataLoader(
            train_sets,
            batch_sampler=train_epoch_sampler,
            num_workers=config["num_workers"],
            pin_memory=True,
            collate_fn=collate_fn_for_loaders
        )
    else:
        train_epoch_sampler = EpochShuffleSampler(train_sets, seed=args.seed)
        train_loader = torch.utils.data.DataLoader(
            train_sets,
            sampler=train_epoch_sampler,
            batch_size=batch_size,
            shuffle=False,
            num_workers=config["num_workers"],
            pin_memory=True,
            collate_fn=collate_fn_for_loaders
        )

    val_unique_sampler = UniqueWithinBatchSampler(
        val_sets,
        batch_size=val_batch_size,
        shuffle=False,
        seed=args.seed,
    )

    val_loader = torch.utils.data.DataLoader(
        val_sets,
        batch_sampler=val_unique_sampler,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn_for_loaders
    )

    test_unique_sampler = UniqueWithinBatchSampler(
        test_sets,
        batch_size=test_batch_size,
        shuffle=False,
        seed=args.seed,
    )

    test_loader = torch.utils.data.DataLoader(
        test_sets,
        batch_sampler=test_unique_sampler,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn_for_loaders
    )

else:
    train_epoch_sampler = EpochShuffleSampler(train_sets, seed=args.seed)
    train_loader = torch.utils.data.DataLoader(
        train_sets,
        sampler=train_epoch_sampler,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn_for_loaders
    )

    val_loader = torch.utils.data.DataLoader(
        val_sets,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn_for_loaders
    )

    test_loader = torch.utils.data.DataLoader(
        test_sets,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn_for_loaders
    )

vicreg_weight_loss = args.vicreg_weight_loss if args.vicreg_weight_loss is not None else config.get("vicreg_weight_loss", 0.0)
# if the vicreg_weight_loss is not set in the config or parameters, default to 0.0
if vicreg_weight_loss is None:
    vicreg_weight_loss = 0.0

residual_center_mean = None
if args.residual_cosine_loss_weight > 0.0 or args.residual_contrastive_loss_weight > 0.0:
    if not args.semantic_residual_center_mean_npz:
        raise ValueError(
            "--semantic_residual_center_mean_npz is required when "
            "a residual-space loss is enabled"
        )
    residual_center_mean_npz = os.path.abspath(os.path.expanduser(args.semantic_residual_center_mean_npz))
    with np.load(residual_center_mean_npz, allow_pickle=True) as data:
        if "train_mean" not in data.files:
            raise KeyError(f"Missing train_mean in {residual_center_mean_npz}")
        residual_center_mean = np.asarray(data["train_mean"], dtype=np.float32)
    print(
        "[residual_cosine] loaded train_mean "
        f"path={residual_center_mean_npz} shape={residual_center_mean.shape}",
        flush=True,
    )
ada_residual_target_mu = None
ada_residual_target_pca_basis = None
ada_residual_target_coeff_mean = None
ada_residual_target_coeff_std = None
ada_residual_component_metadata = None
if args.ada_residual_target_mode != "none":
    if args.ada_residual_target_scale <= 0.0:
        raise ValueError("--ada_residual_target_scale must be positive")
    ada_residual_mu_npz = os.path.abspath(os.path.expanduser(args.ada_residual_target_mu_npz))
    with np.load(ada_residual_mu_npz, allow_pickle=True) as data:
        if "train_mean" not in data.files:
            raise KeyError(f"Missing train_mean in {ada_residual_mu_npz}")
        ada_residual_target_mu = np.asarray(data["train_mean"], dtype=np.float32)
        stats_json = data["stats_json"].item() if "stats_json" in data.files else "{}"
        pca_k = args.ada_residual_pca_k
        if args.ada_residual_target_mode == "pca_coeff":
            if "pca_basis" not in data.files:
                raise KeyError(f"Missing pca_basis in {ada_residual_mu_npz}")
            full_basis = np.asarray(data["pca_basis"], dtype=np.float32)
            if full_basis.ndim != 2:
                raise ValueError(f"pca_basis must have shape [K, D], got {full_basis.shape}")
            if pca_k is None:
                pca_k = int(config["embedding_dim"])
            pca_k = int(pca_k)
            if pca_k <= 0 or pca_k > full_basis.shape[0]:
                raise ValueError(f"--ada_residual_pca_k must be in [1, {full_basis.shape[0]}], got {pca_k}")
            ada_residual_target_pca_basis = full_basis[:pca_k].copy()
            if ada_residual_target_pca_basis.shape[1] != ada_residual_target_mu.shape[0]:
                raise ValueError(
                    "pca_basis columns must match train_mean dimension: "
                    f"{ada_residual_target_pca_basis.shape[1]} vs {ada_residual_target_mu.shape[0]}"
                )
            if "pca_coeff_mean" in data.files:
                ada_residual_target_coeff_mean = np.asarray(data["pca_coeff_mean"], dtype=np.float32)[:pca_k].copy()
            else:
                ada_residual_target_coeff_mean = np.zeros(pca_k, dtype=np.float32)
            if "pca_coeff_std" in data.files:
                ada_residual_target_coeff_std = np.asarray(data["pca_coeff_std"], dtype=np.float32)[:pca_k].copy()
            else:
                ada_residual_target_coeff_std = np.ones(pca_k, dtype=np.float32)
            ada_residual_target_coeff_std = np.maximum(ada_residual_target_coeff_std, 1e-8).astype(np.float32)
            config["embedding_dim"] = pca_k
        else:
            if args.ada_residual_pca_k is not None:
                raise ValueError("--ada_residual_pca_k is only valid with --ada_residual_target_mode pca_coeff")
            pca_k = None
    ada_embedding_dim = int(ada_residual_target_mu.shape[0])
    if args.ada_residual_target_mode == "mean_only":
        model_output_desc = "r_scaled_hat"
        raw_residual_formula = "r_hat = r_scaled_hat / residual_target_scale"
        reconstruction_formula = "ada_hat = l2_normalize(mu + r_scaled_hat / residual_target_scale)"
    else:
        model_output_desc = "standardized_pca_coeff_hat"
        raw_residual_formula = "r_hat = (coeff_hat * pca_coeff_std + pca_coeff_mean) @ pca_basis"
        reconstruction_formula = "ada_hat = l2_normalize(mu + (coeff_hat * pca_coeff_std + pca_coeff_mean) @ pca_basis)"
    ada_residual_component_metadata = {
        "ada_normalization": "l2",
        "residual_mode": args.ada_residual_target_mode,
        "mu_npz": ada_residual_mu_npz,
        "pca_basis": "checkpoint:ada_residual_target_pca_basis" if args.ada_residual_target_mode == "pca_coeff" else None,
        "pca_k": pca_k,
        "residual_target_scale": float(args.ada_residual_target_scale),
        "model_output": model_output_desc,
        "raw_residual_formula": raw_residual_formula,
        "reconstruction_formula": reconstruction_formula,
        "embedding_dim": ada_embedding_dim,
        "model_output_dim": int(config["embedding_dim"]),
        "source_train_split": "Sherlock books 1-9 SVA ADA002; train_mean computed without eval holdout",
        "component_stats_json": stats_json,
    }
    print(
        "[ada_residual_target] loaded components "
        f"path={ada_residual_mu_npz} shape={ada_residual_target_mu.shape} "
        f"mode={args.ada_residual_target_mode} model_output_dim={config['embedding_dim']}",
        flush=True,
    )

semantic_negative_bank = _load_semantic_negative_bank(
    args.semantic_negative_bank_npz,
    embedding_type=args.embedding_type,
    label_key=args.semantic_negative_bank_key,
    max_rows=args.semantic_negative_bank_max_rows,
    seed=args.seed,
)
if semantic_negative_bank is not None:
    expected_bank_dim = (
        int(ada_residual_target_mu.shape[0])
        if args.ada_residual_target_mode != "none" and ada_residual_target_mu is not None
        else int(config["embedding_dim"])
    )
    if semantic_negative_bank.shape[1] != expected_bank_dim:
        raise ValueError(
            "Semantic negative bank dim mismatch: "
            f"got {semantic_negative_bank.shape[1]}, expected {expected_bank_dim}"
        )
    if args.semantic_negative_bank_mode == "off":
        print(
            "[semantic_negative_bank] loaded but disabled because mode=off",
            flush=True,
        )
# Define the model
semantic_decoder = SemanticDecoder(
    input_dim=config["input_dim"],
    embedding_dim=config["embedding_dim"],
    loss_type=resolved_loss_type,
    learning_rate=args.learning_rate if args.learning_rate is not None else config["learning_rate"],
    dropout=args.dropout,
    aggregation=args.aggregation if args.aggregation is not None else config["aggregation"],
    normalize_embeddings=config["normalize_embeddings"],
    attention_heads=args.attention_heads if args.attention_heads is not None else config["attention_heads"],
    vicreg_weight=vicreg_weight_loss,
    use_vicreg=vicreg_weight_loss > 0.0,
    use_projection_head=args.use_projection_head if args.use_projection_head else config.get("use_projection_head", False),
    vicreg_sim_coeff=args.vicreg_sim_coeff,
    vicreg_std_coeff=args.vicreg_std_coeff,
    vicreg_cov_coeff=args.vicreg_cov_coeff,
    use_mmd=args.use_mmd,
    mmd_weight=args.mmd_weight,
    norm_loss_weight=args.norm_loss_weight,
    alignment_loss_weight=args.alignment_loss_weight,
    norm_loss_start_epoch=args.norm_loss_start_epoch,
    cosine_loss_weight=args.cosine_loss_weight,
    residual_cosine_loss_weight=args.residual_cosine_loss_weight,
    residual_contrastive_loss_weight=args.residual_contrastive_loss_weight,
    residual_center_mean=residual_center_mean,
    contrastive_loss_weight=args.contrastive_loss_weight,
    contrastive_init_temperature=args.contrastive_init_temperature,
    contrastive_init_bias=args.contrastive_init_bias,
    ada_residual_target_mode=args.ada_residual_target_mode,
    ada_residual_target_mu=ada_residual_target_mu,
    ada_residual_target_pca_basis=ada_residual_target_pca_basis,
    ada_residual_target_coeff_mean=ada_residual_target_coeff_mean,
    ada_residual_target_coeff_std=ada_residual_target_coeff_std,
    ada_residual_component_metadata=ada_residual_component_metadata,
    ada_residual_target_scale=args.ada_residual_target_scale,
    residual_target_cosine_loss_weight=args.residual_target_cosine_loss_weight,
    residual_target_mse_loss_weight=args.residual_target_mse_loss_weight,
    residual_target_contrastive_loss_weight=args.residual_target_contrastive_loss_weight,
    variance_alignment_var_weight=args.variance_alignment_var_weight,
    variance_alignment_cov_weight=args.variance_alignment_cov_weight,
    variance_alignment_start_epoch=args.variance_alignment_start_epoch,
    uniformity_loss_weight=args.uniformity_loss_weight,
    use_dynamic_loss_weights=args.use_dynamic_loss_weights if args.use_dynamic_loss_weights else config.get("use_dynamic_loss_weights", False),
    schedule_learning_progression_epochs_num=args.schedule_learning_progression_epochs_num,
    warmup_epochs=args.warmup_epochs,
    min_learning_rate=args.min_learning_rate,
    model_norm=args.model_norm,
    brain_model_arch=args.brain_model_arch,
    brain_conv_channels=args.brain_conv_channels,
    brain_conv_layers=args.brain_conv_layers,
    brain_conv_dilation_growth=args.brain_conv_dilation_growth,
    conformer_dim=args.conformer_dim,
    conformer_layers=args.conformer_layers,
    conformer_downsample=args.conformer_downsample,
    conformer_ff_mult=args.conformer_ff_mult,
    conformer_conv_kernel=args.conformer_conv_kernel,
    loss_norm_kind=args.loss_norm_kind,
    val_rsa_every_n_epochs=args.val_rsa_every_n_epochs,
    use_attention_mask = args.use_attention_mask,
    use_easy_positive_augmentation=easy_aug_flag,
    use_hard_negative_augmentation=hard_aug_flag,
    num_easy_augmentations=args.num_easy_augmentations if args.num_easy_augmentations is not None else config["num_easy_augmentations"],
    num_hard_augmentations=args.num_hard_augmentations if args.num_hard_augmentations is not None else config["num_hard_augmentations"],
    easy_noise_std=args.easy_noise_std if args.easy_noise_std is not None else config["easy_noise_std"],
    easy_time_jitter=args.easy_time_jitter if args.easy_time_jitter is not None else config["easy_time_jitter"],
    easy_channel_drop_p=args.easy_channel_drop_p if args.easy_channel_drop_p is not None else config["easy_channel_drop_p"],
    hard_noise_std=args.hard_noise_std if args.hard_noise_std is not None else config["hard_noise_std"],
    hard_time_jitter=args.hard_time_jitter if args.hard_time_jitter is not None else config["hard_time_jitter"],
    hard_channel_drop_p=args.hard_channel_drop_p if args.hard_channel_drop_p is not None else config["hard_channel_drop_p"],
    hard_augmentation_mode=args.hard_augmentation_mode if args.hard_augmentation_mode is not None else config["hard_augmentation_mode"],
    hard_neg_start_epoch=args.hard_neg_start_epoch if args.hard_neg_start_epoch is not None else config["hard_neg_start_epoch"],
    use_negative_queue=negative_queue_flag,
    negative_queue_size=args.negative_queue_size if args.negative_queue_size is not None else config["negative_queue_size"],
    semantic_negative_bank=semantic_negative_bank,
    semantic_negative_bank_mode=args.semantic_negative_bank_mode,
    semantic_negative_bank_size=args.semantic_negative_bank_size,
    semantic_negative_bank_topk=args.semantic_negative_bank_topk,
    semantic_negative_bank_start_epoch=args.semantic_negative_bank_start_epoch,
    semantic_negative_bank_exclude_positive_threshold=args.semantic_negative_bank_exclude_positive_threshold,
    n_subjects=len(subject_id_map) if args.dataset in {"gwilliams", "armeni"} else 1,
    subject_id_map=subject_id_map if args.dataset in {"gwilliams", "armeni"} else {"0": 0},
    auxiliary_loss_mode=args.libribrain_aux_loss_mode,
    target_type=args.target_type,
    t5_num_tokens=args.t5_num_tokens,
    t5_hidden_dim=args.t5_hidden_dim,
)

if args.init_ckpt:
    init_ckpt_path = os.path.abspath(os.path.expanduser(args.init_ckpt))
    print(f"[init_ckpt] loading model weights from {init_ckpt_path}", flush=True)
    checkpoint = torch.load(init_ckpt_path, map_location="cpu")
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    incompatible = semantic_decoder.load_state_dict(state_dict, strict=True)
    print(
        "[init_ckpt] loaded model weights "
        f"missing={list(incompatible.missing_keys)} unexpected={list(incompatible.unexpected_keys)}",
        flush=True,
    )

wandb_logger_kwargs = {
    "name": args.name,
    "entity": "pnpl",
    "project": os.environ.get("WANDB_PROJECT", "b2s2t"),
    "log_model": False,
}
wandb_run_id = os.environ.get("WANDB_RUN_ID")
wandb_resume = os.environ.get("WANDB_RESUME")
wandb_job_type = os.environ.get("WANDB_JOB_TYPE")
wandb_group = os.environ.get("WANDB_GROUP")
wandb_tags = os.environ.get("WANDB_TAGS")
if wandb_run_id:
    wandb_logger_kwargs["id"] = wandb_run_id
if wandb_resume:
    wandb_logger_kwargs["resume"] = wandb_resume
if wandb_job_type:
    wandb_logger_kwargs["job_type"] = wandb_job_type
if wandb_group:
    wandb_logger_kwargs["group"] = wandb_group
if wandb_tags:
    wandb_logger_kwargs["tags"] = [
        tag.strip() for tag in wandb_tags.replace(";", ",").split(",") if tag.strip()
    ]
logger = WandbLogger(**wandb_logger_kwargs)
if args.notes:
    logger.experiment.notes = args.notes
config["loss_type"] = resolved_loss_type
runtime_config = dict(config)
runtime_config.update({
    "dataset": args.dataset,
    "books": books_for_training if args.dataset == "libribrain" else None,
    "libribrain_include_themoth": bool(args.libribrain_include_themoth) if args.dataset == "libribrain" else False,
    "libribrain_themoth_sessions": _parse_cli_token_list(args.libribrain_themoth_sessions) if args.dataset == "libribrain" else [],
    "libribrain_themoth_semantic_root": args.libribrain_themoth_semantic_root if args.dataset == "libribrain" else None,
    "libribrain_semantic_root": args.libribrain_semantic_root if args.dataset == "libribrain" else None,
    "libribrain_train_packed_npz": args.libribrain_train_packed_npz if args.dataset == "libribrain" else None,
    "libribrain_val_packed_npz": args.libribrain_val_packed_npz if args.dataset == "libribrain" else None,
    "libribrain_test_packed_npz": args.libribrain_test_packed_npz if args.dataset == "libribrain" else None,
    "semantic_target_center_mean_npz": args.semantic_target_center_mean_npz if args.dataset == "libribrain" else None,
    "semantic_residual_center_mean_npz": args.semantic_residual_center_mean_npz if args.dataset == "libribrain" else None,
    "ada_residual_target_mode": args.ada_residual_target_mode,
    "ada_residual_target_mu_npz": args.ada_residual_target_mu_npz,
    "ada_residual_pca_k": args.ada_residual_pca_k,
    "ada_residual_target_scale": args.ada_residual_target_scale,
    "residual_target_cosine_loss_weight": args.residual_target_cosine_loss_weight,
    "residual_target_mse_loss_weight": args.residual_target_mse_loss_weight,
    "residual_target_contrastive_loss_weight": args.residual_target_contrastive_loss_weight,
    "ada_residual_component_metadata": ada_residual_component_metadata,
    "libribrain_aux_semantic_root": args.libribrain_aux_semantic_root if args.dataset == "libribrain" else None,
    "libribrain_aux_packed_npz": args.libribrain_aux_packed_npz if args.dataset == "libribrain" else None,
    "libribrain_aux_books": aux_books_for_training if args.dataset == "libribrain" and args.libribrain_aux_semantic_root else [],
    "libribrain_aux_set": args.libribrain_aux_set_list if args.dataset == "libribrain" and args.libribrain_aux_semantic_root else [],
    "libribrain_aux_segment_ms": args.libribrain_aux_segment_ms if args.dataset == "libribrain" else None,
    "libribrain_aux_fraction": args.libribrain_aux_fraction if args.dataset == "libribrain" else None,
    "libribrain_aux_loss_mode": args.libribrain_aux_loss_mode if args.dataset == "libribrain" else None,
    "n_train_main_rows": sum(label != "auxiliary" for label in train_source_labels),
    "n_train_auxiliary_rows": sum(label == "auxiliary" for label in train_source_labels),
    "train_subset_fraction": float(args.train_subset_fraction),
    "train_subset_seed": args.train_subset_seed if args.train_subset_seed is not None else args.seed,
    "seed": args.seed,
    "embedding_type": args.embedding_type,
    "target_type": args.target_type,
    "t5_num_tokens": args.t5_num_tokens,
    "t5_hidden_dim": args.t5_hidden_dim,
    "t5_brain_dim": args.t5_brain_dim,
    "batch_size": batch_size,
    "val_batch_size": val_batch_size,
    "test_batch_size": test_batch_size,
    "dropout": args.dropout,
    "brain_model_arch": args.brain_model_arch,
    "brain_conv_channels": args.brain_conv_channels,
    "brain_conv_layers": args.brain_conv_layers,
    "brain_conv_dilation_growth": args.brain_conv_dilation_growth,
    "conformer_dim": args.conformer_dim,
    "conformer_layers": args.conformer_layers,
    "conformer_downsample": args.conformer_downsample,
    "conformer_ff_mult": args.conformer_ff_mult,
    "conformer_conv_kernel": args.conformer_conv_kernel,
    "loss_type": resolved_loss_type,
    "learning_rate": args.learning_rate if args.learning_rate is not None else config["learning_rate"],
    "aggregation": args.aggregation if args.aggregation is not None else config["aggregation"],
    "attention_heads": args.attention_heads if args.attention_heads is not None else config["attention_heads"],
    "use_projection_head": args.use_projection_head if args.use_projection_head else config.get("use_projection_head", False),
    "vicreg_weight_loss": vicreg_weight_loss,
    "vicreg_sim_coeff": args.vicreg_sim_coeff,
    "vicreg_std_coeff": args.vicreg_std_coeff,
    "vicreg_cov_coeff": args.vicreg_cov_coeff,
    "cosine_loss_weight": args.cosine_loss_weight,
    "residual_cosine_loss_weight": args.residual_cosine_loss_weight,
    "residual_contrastive_loss_weight": args.residual_contrastive_loss_weight,
    "contrastive_loss_weight": args.contrastive_loss_weight,
    "contrastive_init_temperature": args.contrastive_init_temperature,
    "contrastive_init_bias": args.contrastive_init_bias,
    "uniformity_loss_weight": args.uniformity_loss_weight,
    "set": args.set_list,
    "model_norm": args.model_norm,
    "loss_norm_kind": args.loss_norm_kind,
    "collate": args.collate,
    "use_attention_mask": args.use_attention_mask,
    "precision": args.precision,
    "duration_sampler_start_epoch": args.duration_sampler_start_epoch,
    "batch_sampler_key": args.batch_sampler_key,
    "batch_sampler_pool_size": args.batch_sampler_pool_size,
    "use_dynamic_loss_weights": args.use_dynamic_loss_weights if args.use_dynamic_loss_weights else config.get("use_dynamic_loss_weights", False),
    "use_easy_positive_augmentation": easy_aug_flag,
    "use_hard_negative_augmentation": hard_aug_flag,
    "use_negative_queue": negative_queue_flag,
    "negative_queue_size": args.negative_queue_size if args.negative_queue_size is not None else config["negative_queue_size"],
    "semantic_negative_bank_npz": args.semantic_negative_bank_npz,
    "semantic_negative_bank_key": args.semantic_negative_bank_key,
    "semantic_negative_bank_mode": args.semantic_negative_bank_mode,
    "semantic_negative_bank_size": args.semantic_negative_bank_size,
    "semantic_negative_bank_topk": args.semantic_negative_bank_topk,
    "semantic_negative_bank_start_epoch": args.semantic_negative_bank_start_epoch,
    "semantic_negative_bank_exclude_positive_threshold": args.semantic_negative_bank_exclude_positive_threshold,
    "semantic_negative_bank_max_rows": args.semantic_negative_bank_max_rows,
    "semantic_negative_bank_rows": int(semantic_negative_bank.shape[0]) if semantic_negative_bank is not None else 0,
    "segment_ms": segment_ms_value,
    "init_ckpt": args.init_ckpt,
})
allow_wandb_val_change = bool(wandb_resume)
logger.experiment.config.update(runtime_config, allow_val_change=allow_wandb_val_change)

logger.experiment.config.update({
    "duration_sampler_start_epoch": args.duration_sampler_start_epoch,
    "batch_sampler_key": args.batch_sampler_key,
    "batch_sampler_pool_size": args.batch_sampler_pool_size,
    "semantic_set": args.set_list,
    "segment_ms": segment_ms_value,
})


run_name = args.name or logger.experiment.name
default_checkpoint_monitor = (
    "val_recon_ada_nDCG_epoch"
    if args.ada_residual_target_mode != "none"
    else "val_loss"
)
default_checkpoint_mode = "max" if args.ada_residual_target_mode != "none" else "min"
checkpoint_monitor = os.environ.get("CHECKPOINT_MONITOR", default_checkpoint_monitor)
checkpoint_mode = os.environ.get("CHECKPOINT_MODE", default_checkpoint_mode)
checkpoint_metric_name = checkpoint_monitor.replace("/", "_")
checkpoint_save_top_k = int(os.environ.get("CHECKPOINT_SAVE_TOP_K", "-1"))

checkpoint_callback = ModelCheckpoint(
    monitor=checkpoint_monitor,
    dirpath=f"./wandb/{logger.version}/checkpoints",
    filename=run_name + "-{epoch:02d}-{" + checkpoint_metric_name + ":.4f}",
    save_top_k=checkpoint_save_top_k,
    mode=checkpoint_mode,
    save_last=True,
    save_on_train_epoch_end=(args.ada_residual_target_mode == "none"),
)

step_checkpoint_callback = None
if args.train_step_checkpoint_every_n_steps and args.train_step_checkpoint_every_n_steps > 0:
    step_checkpoint_callback = ModelCheckpoint(
        dirpath=f"./wandb/{logger.version}/checkpoints",
        filename=run_name + "-step{step}",
        every_n_train_steps=int(args.train_step_checkpoint_every_n_steps),
        save_top_k=-1,
        save_last=True,
        save_on_train_epoch_end=False,
        auto_insert_metric_name=False,
    )

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=config["early_stopping_patience"],
    mode="min",
)

# curriculum - only start hard mining based on duration at a certain epoch
class TrainDataLoaderCallback(L.Callback):
    def __init__(
        self,
        sampler_epoch,
        durations,
        train_sets,
        config,
        train_batch_size,
        seed: int,
        pool_size: int,
    ):
        self.sampler_epoch = sampler_epoch
        self.durations = durations
        self.train_sets = train_sets
        self.config = config
        self.train_batch_size = train_batch_size
        self.seed = int(seed)
        self.pool_size = int(pool_size)
        self.switched = False
        self.sampler = None

    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.current_epoch >= self.sampler_epoch and not self.switched:
            self.sampler = DurationAwareBatchSampler(
                durations=self.durations,
                batch_size=self.train_batch_size,
                pool_size=self.pool_size,
                seed=self.seed,
            )
            pl_module.train_dataloader = lambda: torch.utils.data.DataLoader(
                self.train_sets,
                batch_sampler=self.sampler,
                num_workers=self.config["num_workers"],
                pin_memory=True,
                collate_fn=collate_fn_for_loaders
            )
            self.switched = True
        if self.sampler is not None and hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(trainer.current_epoch)


class TrainSamplerEpochCallback(L.Callback):
    def __init__(self, train_sampler):
        self.train_sampler = train_sampler

    def on_train_epoch_start(self, trainer, pl_module):
        if hasattr(self.train_sampler, "set_epoch"):
            self.train_sampler.set_epoch(trainer.current_epoch)


#callbacks_list = [checkpoint_callback, early_stopping]
callbacks_list = [checkpoint_callback]
if step_checkpoint_callback is not None:
    callbacks_list.append(step_checkpoint_callback)
callbacks_list.append(TrainSamplerEpochCallback(train_epoch_sampler))
if not args.unique_word_batches and supports_duration_sampler and not use_aux_mixed_sampler:
    sampler_callback = TrainDataLoaderCallback(
        sampler_epoch=args.duration_sampler_start_epoch,
        durations=durations,
        train_sets=train_sets,
        config=config,
        train_batch_size=batch_size,
        seed=args.seed,
        pool_size=args.batch_sampler_pool_size,
    )
    callbacks_list.append(sampler_callback)

trainer_params = dict(
    callbacks = callbacks_list,
    logger = logger,
    accelerator = "auto",
    devices = 1,
    max_epochs = config["max_epochs"],
    precision = args.precision,
    accumulate_grad_batches = args.accumulate_grad_batches,
    deterministic = args.deterministic,
)

if args.debug:
    trainer_params.update(
        overfit_batches=1,
        limit_train_batches=1,
        log_every_n_steps=1,
    )

trainer = L.Trainer(
    **trainer_params,
)

print(
    "[TrainerLimits]",
    f"max_epochs={trainer.max_epochs} max_steps={trainer.max_steps} fast_dev_run={trainer.fast_dev_run} "
    f"limit_train={trainer.limit_train_batches} limit_val={trainer.limit_val_batches} "
)
print("[Callbacks]", [type(c).__name__ for c in trainer.callbacks])
print(
    "[LoopLimits]",
    f"fit.max_epochs={trainer.fit_loop.max_epochs} "
    f"fit.max_steps={getattr(trainer.fit_loop, 'max_steps', None)}"
)

def _publish_test_summary_to_source_run(test_results, test_ckpt_path: str) -> None:
    source_run_path = os.environ.get("WANDB_TEST_SOURCE_RUN_PATH", "").strip()
    source_run_id = os.environ.get("WANDB_TEST_SOURCE_RUN_ID", "").strip()
    if not source_run_path and source_run_id:
        source_project = os.environ.get("WANDB_TEST_SOURCE_PROJECT") or os.environ.get("WANDB_PROJECT", "b2s2t")
        source_entity = os.environ.get("WANDB_TEST_SOURCE_ENTITY", "pnpl")
        source_run_path = f"{source_entity}/{source_project}/{source_run_id}"
    if not source_run_path:
        return

    metrics = test_results[0] if test_results else {}
    if not isinstance(metrics, dict):
        print("[wandb_test_summary] unexpected trainer.test return; skipping source summary update", flush=True)
        return

    prefix = os.environ.get("WANDB_TEST_SUMMARY_PREFIX", "best_test").strip().strip("/") or "best_test"
    try:
        import wandb

        api = wandb.Api()
        source_run = api.run(source_run_path)
        for key, value in metrics.items():
            if hasattr(value, "item"):
                value = value.item()
            if isinstance(value, (int, float, bool)):
                source_run.summary[f"{prefix}/{key}"] = float(value)
        source_run.summary[f"{prefix}/checkpoint"] = os.path.abspath(os.path.expanduser(test_ckpt_path))
        source_run.summary[f"{prefix}/eval_run_id"] = getattr(logger.experiment, "id", "")
        source_run.summary[f"{prefix}/eval_run_name"] = getattr(logger.experiment, "name", "")
        source_run.summary.update()
        print(f"[wandb_test_summary] wrote test metrics to {source_run_path} prefix={prefix}", flush=True)
    except Exception as exc:
        print(f"[wandb_test_summary] failed to update {source_run_path}: {exc}", flush=True)

if args.test_ckpt:
    test_ckpt_path = os.path.abspath(os.path.expanduser(args.test_ckpt))
    print(f"[test_ckpt] loading model from {test_ckpt_path}", flush=True)
    test_model = SemanticDecoder.load_from_checkpoint(test_ckpt_path)
    test_results = trainer.test(test_model, test_loader)
    _publish_test_summary_to_source_run(test_results, test_ckpt_path)
    raise SystemExit(0)


trainer.fit(
    semantic_decoder,
    train_loader,
    val_loader,
    ckpt_path=args.resume_ckpt,
)

test_model_path = checkpoint_callback.best_model_path or (
    step_checkpoint_callback.last_model_path if step_checkpoint_callback is not None else ""
)
if test_model_path:
    semantic_decoder = SemanticDecoder.load_from_checkpoint(test_model_path)
else:
    print("[test] no checkpoint path available after fit; testing in-memory model", flush=True)
trainer.test(semantic_decoder, test_loader)
