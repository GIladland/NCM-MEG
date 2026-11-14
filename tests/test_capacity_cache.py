from collections import OrderedDict
import numpy as np
import pytest
import torch
from brainncm.capacity_cache import warm_capacity_cache


class Reader:
    def __init__(self):
        self.cache = {}; self.files = OrderedDict(); self.reads = 0


class Dataset:
    def __init__(self, indices=range(32), randomize=False):
        self.indices = list(indices); self.reader = Reader(); self.randomize = randomize
    def __getitem__(self, i):
        index = self.indices[i]
        if index not in self.reader.cache:
            self.reader.reads += 1
            self.reader.cache[index] = np.full((2, 3), index, dtype=np.float16)
        if self.randomize: torch.rand(1)
        return (torch.full((2, 3), index), torch.ones(3), i, 3)


def test_warmup_removes_file_rereads_without_changing_values_or_rng():
    data = Dataset()
    proof = warm_capacity_cache(data, range(32))
    assert data.reader.reads == 32 and proof['parent_rng_identical']
    assert proof['all_values_bitwise_identical'] and len(proof['signal_fingerprints']) == 32
    for i in range(32): data[i]
    assert data.reader.reads == 32


def test_other_rows_or_validation_population_are_rejected_before_reading():
    for indices in (range(400), range(1, 33)):
        data = Dataset(indices)
        with pytest.raises(ValueError): warm_capacity_cache(data, range(32))
        assert data.reader.reads == 0


def test_stochastic_dataset_cannot_use_this_execution_amendment():
    with pytest.raises(ValueError, match='changed RNG'):
        warm_capacity_cache(Dataset(randomize=True), range(32))
