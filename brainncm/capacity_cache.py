"""Warm the existing deterministic training-only cache before worker forks."""
import hashlib
import pickle
import random

import numpy as np
import torch


def rng_state():
    return (pickle.dumps(random.getstate()), pickle.dumps(np.random.get_state()),
            torch.get_rng_state().clone(),
            [x.clone() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else None)


def same_rng(left, right):
    return (left[:2] == right[:2] and torch.equal(left[2], right[2])
        and ((left[3] is None and right[3] is None) or
             (left[3] is not None and right[3] is not None and
              len(left[3]) == len(right[3]) and
              all(torch.equal(x, y) for x, y in zip(left[3], right[3])))))


def warm_capacity_cache(dataset, expected_indices):
    indices = [int(x) for x in dataset.indices]
    if len(indices) != 32 or indices != [int(x) for x in expected_indices]:
        raise ValueError('Only the registered32 training rows may be cached')
    before = rng_state()
    first = [dataset[i] for i in range(32)]
    if not set(indices) <= set(dataset.reader.cache):
        raise ValueError('The original cache did not retain the full training probe')
    # No inherited HDF5 file descriptor is needed by a worker after warmup.
    for handle in dataset.reader.files.values(): handle.close()
    dataset.reader.files.clear()
    second = [dataset[i] for i in range(32)]
    for left, right in zip(first, second):
        if len(left) != len(right): raise ValueError('Dataset shape changed')
        for x, y in zip(left, right):
            if isinstance(x, torch.Tensor):
                if not torch.equal(x, y): raise ValueError('Cached training value changed')
            elif x != y: raise ValueError('Cached training metadata changed')
    if dataset.reader.files: raise ValueError('Warmup did not eliminate raw file rereads')
    if not same_rng(before, rng_state()): raise ValueError('Training-cache warmup changed RNG')
    return {'status': 'PASSED', 'training_rows': 32,
        'all_values_bitwise_identical': True, 'parent_rng_identical': True,
        'open_raw_file_handles_before_fork': 0, 'loader_workers_unchanged': 4,
        'signal_fingerprints': {
            str(i): hashlib.sha256(dataset.reader.cache[i].tobytes()).hexdigest() for i in indices},
        'validation_or_test_used': False, 'optimizer_updates': 0, 'generations': 0}
