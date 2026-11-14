from pathlib import Path

import numpy as np
import torch

from brainncm.mixed_moth_dataset import MothRows, MixedRows


class TinySherlock:
    def __init__(self):
        self.sentences = ["s one", "s two"]
        self.groups = np.asarray(["s:g", "s:g"])

    def __len__(self):
        return 2

    def __getitem__(self, item):
        return torch.full((2, 3), item), torch.full((4,), item), item, 3


def test_mixed_rows_preserve_global_label_positions(tmp_path: Path):
    np.save(tmp_path / "moth_train_meg_fp16.npy", np.ones((3, 2, 3), np.float16))
    np.save(tmp_path / "moth_train_targets_ada_fp32.npy", np.ones((3, 4), np.float32))
    np.save(tmp_path / "moth_train_lengths_int32.npy", np.asarray([3, 2, 1], np.int32))
    np.savez(tmp_path / "moth_train_metadata.npz",
             sentence=np.asarray(["m one", "m two", "m three"]),
             subject=np.asarray(["0"] * 3), session=np.asarray(["1", "1", "2"]),
             task=np.asarray(["TheMoth"] * 3), run=np.asarray(["1"] * 3))

    moth = MothRows(tmp_path, np.asarray([2, 0]))
    mixed = MixedRows(TinySherlock(), moth)
    assert mixed.sentences == ["s one", "s two", "m three", "m one"]
    assert mixed.groups.tolist() == ["s:g", "s:g", "moth:0:2:TheMoth:1", "moth:0:1:TheMoth:1"]
    assert [mixed[i][2] for i in range(4)] == [0, 1, 2, 3]
    assert [mixed[i][3] for i in range(4)] == [3, 3, 1, 3]
