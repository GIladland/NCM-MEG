"""Training-only metadata checks for a proposed GPT-2 subword CTC task.

This does not run the Conformer or establish complete fitted-lineage safety.
It is not a scientific registration, and does not authorize model training.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

TOKENIZER_SHA256 = '8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6'
READY_SHA256 = '128222859e1f42d0282b8327db75b2569c66b405c6caeb0f36ea467bfe5326ee'
NCM261_MANIFEST_SHA256 = 'db0ed21cfe4eda2f4f3009c537522da01ea9e2127db5d740c6290d9ba3f29b6f'
ENCODER_SOURCE_SHA256 = '130b5ff689fb0e567eb44ea6b7f68f21c276a2ac27c4e6469e3c49b295baba4d'
VOCABULARY_SIZE = 50257


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def valid_ctc_length(token_ids, *, samples, padded_samples, stride=8):
    """Match the pinned frontend and right-padded true-length mask arithmetic."""
    if not token_ids or samples <= 0 or samples > padded_samples or stride != 8:
        raise ValueError('Empty label or invalid signal length')
    if any(not isinstance(t, int) or not 0 <= t < VOCABULARY_SIZE for t in token_ids):
        raise ValueError('Invalid original GPT-2 token id')
    # Conv1d(kernel=7,padding=3,stride=8), followed by stride-1 same padding.
    output_length = (padded_samples + stride - 1) // stride
    input_length = min((samples + stride - 1) // stride, output_length)
    required = len(token_ids) + sum(a == b for a, b in zip(token_ids, token_ids[1:]))
    return input_length, required


def audit(project: Path, encoder_source: Path):
    import numpy as np
    from tokenizers import Tokenizer

    asset = project / 'artifacts/NCM-261'
    tokenizer_path = project / 'artifacts/xsum/gpt2/tokenizer.json'
    ready_path = asset / 'READY.json'
    manifest = project / 'experiment-manifests/NCM-261.json'
    for path, expected in ((tokenizer_path, TOKENIZER_SHA256),
                           (ready_path, READY_SHA256),
                           (manifest, NCM261_MANIFEST_SHA256),
                           (encoder_source, ENCODER_SOURCE_SHA256)):
        if sha256(path) != expected:
            raise ValueError(f'Pinned source or input hash mismatch: {path}')
    ready = json.loads(ready_path.read_text())
    if ready['status'] != 'PASSED' or ready['manifest_sha256'] != NCM261_MANIFEST_SHA256:
        raise ValueError('NCM-261 audit identity or status mismatch')
    for key in ('train/metadata.npz', 'train/signals.json', 'capacity4_indices.npy', 'capacity32_indices.npy'):
        if key not in ready['files'] or sha256(asset / key) != ready['files'][key]:
            raise ValueError(f'Unsealed or changed training asset: {key}')
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab = tokenizer.get_vocab()
    if tokenizer.get_vocab_size() != VOCABULARY_SIZE or set(vocab.values()) != set(range(VOCABULARY_SIZE)):
        raise ValueError('Unexpected token inventory')
    with np.load(asset / 'train/metadata.npz', allow_pickle=False) as archive:
        sentences = archive['sentence'].astype(str).tolist()
    signals = json.loads((asset / 'train/signals.json').read_text())
    rows = signals['rows']
    if len(rows) != len(sentences) or len(rows) != 11092:
        raise ValueError('Unexpected training row count or alignment')
    padded = int(signals['padded_samples'])
    if padded != 2500:
        raise ValueError('Unexpected training signal padding')
    subsets = {'all': list(range(len(rows)))}
    for key, count in (('capacity4', 4), ('capacity32', 32)):
        values = np.load(asset / f'{key}_indices.npy', allow_pickle=False).tolist()
        if len(values) != count or len(set(values)) != count or any(not isinstance(i, int) or i < 0 or i >= len(rows) for i in values):
            raise ValueError(f'Invalid {key} indices')
        subsets[key] = values
    spans, token_counts = [], []
    for sentence, row in zip(sentences, rows):
        ids = tokenizer.encode(sentence, add_special_tokens=False).ids
        valid, needed = valid_ctc_length(ids, samples=int(row['end_sample'])-int(row['start_sample']), padded_samples=padded)
        spans.append(valid-needed)
        token_counts.append(len(ids))
    results = {}
    for name, ids in subsets.items():
        results[name] = {'rows': len(ids), 'invalid_rows': sum(spans[i] < 0 for i in ids),
                         'minimum_frame_margin': min(spans[i] for i in ids),
                         'min_target_tokens': min(token_counts[i] for i in ids),
                         'max_target_tokens': max(token_counts[i] for i in ids)}
    if any(value['invalid_rows'] for value in results.values()):
        raise ValueError('A training row cannot support the proposed CTC labels')
    return {'status': 'TRAINING_METADATA_FEASIBLE_ONLY', 'tokenizer_sha256': TOKENIZER_SHA256,
            'ready_sha256': READY_SHA256, 'encoder_source_sha256': ENCODER_SOURCE_SHA256,
            'label_recipe': 'released GPT-2 tokenizer, no extra specials; id+1, separate blank=0',
            'classes': VOCABULARY_SIZE + 1, 'subsets': results,
            'trainable_updates': 0, 'generation': False, 'protected_data_opened': False,
            'lineage_and_worker_tensor_audit': 'NOT_PERFORMED', 'scientific_registration': False}
