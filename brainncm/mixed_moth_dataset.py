"""Training-only Sherlock + clean MOTH dataset views for raw-MEG NCM runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class MothRows(Dataset):
    """Memory-mapped view of the registered clean MOTH training arrays."""

    def __init__(self, root: Path, indices: np.ndarray):
        root = Path(root)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.meg = np.load(root / "moth_train_meg_fp16.npy", mmap_mode="r")
        self.targets = np.load(root / "moth_train_targets_ada_fp32.npy", mmap_mode="r")
        self.lengths = np.load(root / "moth_train_lengths_int32.npy", mmap_mode="r")
        with np.load(root / "moth_train_metadata.npz", allow_pickle=True) as archive:
            self.sentences_all = np.asarray(archive["sentence"]).astype(str)
            fields = [np.asarray(archive[name]).astype(str) for name in
                      ("subject", "session", "task", "run")]
        self.groups_all = np.asarray([
            "moth:" + ":".join(values) for values in zip(*fields)
        ])
        expected = (len(self.meg), len(self.targets), len(self.lengths),
                    len(self.sentences_all), len(self.groups_all))
        if len(set(expected)) != 1:
            raise ValueError(f"MOTH array length mismatch: {expected}")
        if np.any(self.indices < 0) or np.any(self.indices >= len(self.meg)):
            raise IndexError("MOTH selection outside the registered training pack")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        return (
            torch.from_numpy(np.asarray(self.meg[index], dtype=np.float32)),
            torch.from_numpy(np.asarray(self.targets[index], dtype=np.float32)),
            item,
            int(self.lengths[index]),
        )

    @property
    def sentences(self):
        return self.sentences_all[self.indices].tolist()

    @property
    def groups(self):
        return self.groups_all[self.indices]


class MixedRows(Dataset):
    """Concatenate Sherlock and MOTH while returning one code-label position."""

    def __init__(self, sherlock, moth: MothRows):
        self.sherlock = sherlock
        self.moth = moth
        self.sherlock_count = len(sherlock)
        self.indices = np.arange(len(self), dtype=np.int64)

    def __len__(self):
        return self.sherlock_count + len(self.moth)

    def __getitem__(self, item: int):
        if item < self.sherlock_count:
            signal, target, _position, length = self.sherlock[item]
            return signal, target, item, length
        signal, target, _position, length = self.moth[item - self.sherlock_count]
        return signal, target, item, length

    @property
    def sentences(self):
        return self.sherlock.sentences + self.moth.sentences

    @property
    def groups(self):
        return np.concatenate([self.sherlock.groups, self.moth.groups])

