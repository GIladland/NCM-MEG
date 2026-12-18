"""Fresh shared equal12 CTC pair and exact existing-row RAM cache.

No active source is changed. Labels are used only in auxiliary training/scoring.
"""
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .future_o768_equal_12_20261125 import Models as EqualModels
from .subword_ctc_runtime import TemporalSubwordCTC
from .subword_ctc_preflight import audit, valid_ctc_length
from .principled_runtime import evaluation, tensor_hash

FAMILIES = ('EQUAL12_CTC_ZERO', 'EQUAL12_CTC_POSITIVE')


def warm_rows(data, *, budget_bytes=20 * 1024**3):
    """Retain original float16 LazySignals entries; never change preprocessing."""
    indices = list(dict.fromkeys(map(int, data.indices)))
    reader = data.reader
    required = len(indices) * 306 * reader.padded_samples * 2
    if required > budget_bytes:
        raise MemoryError('Registered whole-row cache budget exceeded')
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    reader.limit = budget_bytes
    start = time.monotonic()
    h = hashlib.sha256()
    for i in indices:
        x = reader[i]
        if x.dtype != np.float16 or x.shape != (306, reader.padded_samples):
            raise ValueError('Original padded signal representation changed')
        h.update(str(i).encode()); h.update(x.tobytes())
    if len(reader.cache) != len(indices) or not set(indices).issubset(reader.cache):
        raise MemoryError('Whole selected population was not retained')
    if (before[0] != random.getstate() or
        not np.array_equal(before[1][1], np.random.get_state()[1]) or
        before[1][2:] != np.random.get_state()[2:] or
        not torch.equal(before[2], torch.get_rng_state())):
        raise ValueError('Cache warming consumed training RNG')
    # Close HDF5 descriptors: cached data continue through the original getter.
    for f in reader.files.values(): f.close()
    reader.files.clear()
    return {'rows': len(indices), 'bytes': required, 'seconds': time.monotonic()-start,
            'ordered_signal_sha256': h.hexdigest(), 'dtype': 'original float16',
            'RNG_unchanged': True, 'predictions_cached': False}


class Models(EqualModels):
    def __init__(self, family, seed, root, vocabulary, device):
        if family not in FAMILIES: raise ValueError('Unregistered shared CTC family')
        super().__init__('O768_EQUAL12_CC05_NOAUX', seed, root, vocabulary, device)
        self.family = family
        self.ctc_head = TemporalSubwordCTC(seed=17000+seed).to(device)
        self.groups['ctc_head'] = list(self.ctc_head.parameters())
        self.modules.append(self.ctc_head)

    def predict_training(self, signals, lengths, token_rows, *, enabled):
        captured = []
        def hook(module, args, kwargs, output):
            captured.append((output, kwargs['key_padding_mask']))
        handle = self.encoder.encoder.layers[-1].register_forward_hook(hook, with_kwargs=True)
        try: prediction = self.predict(signals, lengths)
        finally: handle.remove()
        if len(captured) != 1: raise ValueError('Shared temporal capture changed')
        sequence, mask = captured[0]
        if enabled: ctc = self.ctc_head.loss(sequence, mask, token_rows)
        else:
            with torch.no_grad(): ctc = self.ctc_head.loss(sequence.detach(), mask, token_rows)
        return prediction, ctc


def token_rows(models, data):
    rows = [models.tk.pre_tokenizer.encode(s) for s in data.sentences]
    for ids, duration in zip(rows, data.durations):
        valid, needed = valid_ctc_length(ids, samples=round(duration*250), padded_samples=2500)
        if valid < needed: raise ValueError('Impossible CTC alignment')
    return rows


def prepare_training(models, train, manifest, out, identity):
    from train_principled import save
    audit(Path(__file__).resolve().parents[1], Path(manifest['parents']['fresh_conformer_source']['path']))
    rows = token_rows(models, train)
    if manifest.get('cache_signals') is True:
        receipt = warm_rows(train)
        save(out/'signal_cache.json', {'manifest_sha256': identity, **receipt})
    elif manifest.get('cache_signals') is not False:
        raise ValueError('Cache option must be explicit')
    return rows


@torch.no_grad()
def auxiliary_eval(models, data, tokens):
    from train_principled import collate
    total = 0.
    with evaluation(models.modules):
        for start in range(0, len(data), 8):
            stop = min(start+8, len(data))
            signals, _, _, lengths = collate([data[i] for i in range(start, stop)])
            _, ctc = models.predict_training(signals, lengths, tokens[start:stop], enabled=False)
            total += float(ctc)*(stop-start)
    return total/len(data)


def development_objective(models, prediction, data, held_loss, device, coefficient):
    from .equal12_validation_objective_20261125 import calculate
    result = calculate(prediction, data, held_loss, device)
    raw = auxiliary_eval(models, data, token_rows(models, data))
    result.update(subword_CTC_raw=raw, subword_CTC_weighted=coefficient*raw,
                  total=result['total']+coefficient*raw,
                  auxiliary='CTC scorer-only labels; true valid frames; mean per target token then row')
    return result
