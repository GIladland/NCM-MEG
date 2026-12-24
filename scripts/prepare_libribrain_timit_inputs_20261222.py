"""Stage training-only normalization, development controls, and local TIMIT labels."""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from prepare_libribrain_timit_split_20261222 import digest, normalize, write

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'campaign-status/libribrain_timit_ncm_20261222'


def cached_labels(rows):
    indices = defaultdict(list)
    for i, row in enumerate(rows):
        indices[row['exact_text']].append(i)
    covered = {}
    sources = {}
    for name in ('NCM-261', 'podcast_t5_ncm_20261221'):
        base = ROOT / 'artifacts' / name
        ready = json.loads((base / 'READY.json').read_text())
        if ready['status'] != 'PASSED':
            raise ValueError(f'Unverified cache {name}')
        for role in ('train', 'validation'):
            for item in ('metadata.npz', 'embedding_positions.npy', 'embeddings_ada.npy'):
                rel = f'{role}/{item}'
                if digest(base / rel) != ready['files'][rel]:
                    raise ValueError(f'Cache changed: {name}/{rel}')
            with np.load(base / role / 'metadata.npz', allow_pickle=False) as meta:
                text = meta['sentence'].astype(str)
            mapping = np.load(base / role / 'embedding_positions.npy', allow_pickle=False)
            embeddings = np.load(base / role / 'embeddings_ada.npy', mmap_mode='r', allow_pickle=False)
            if len(mapping) != len(text) or embeddings.shape[1:] != (1536,):
                raise ValueError(f'Invalid ADA positions: {name}/{role}')
            for line, pos in zip(text, mapping, strict=True):
                if line in indices and line not in covered:
                    vector = embeddings[pos]
                    if not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1, atol=.0002):
                        raise ValueError('Invalid matched ADA vector')
                    covered[line] = np.array(vector, copy=True)
                    sources[f'{name}/{role}'] = sources.get(f'{name}/{role}', 0) + 1
    matched = sorted(i for line in covered for i in indices[line])
    vectors = np.asarray([covered[rows[i]['exact_text']] for i in matched], dtype=np.float32).reshape(-1, 1536)
    audit = {'cached_rows': len(matched), 'unique_cached_texts': len(covered),
             'unique_missing_texts': len(indices) - len(covered), 'cache_sources': sources,
             'cached_rows_by_split': dict(Counter(rows[i]['split'] for i in matched)),
             'external_endpoint_requests': 0}
    return matched, vectors, audit


def train_moments(rows, recordings):
    training = defaultdict(list)
    for row in rows:
        if row['split'] == 'training':
            training[row['h5']].append((row['meg_start_sample'], row['meg_end_sample']))
    sums, squares, total = np.zeros(306), np.zeros(306), 0
    by_path = {row['recording']['path']: row['recording'] for row in recordings}
    for path, crops in training.items():
        expected = by_path[path]
        stat = Path(path).stat()
        identity = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if identity != (expected['inode'], expected['mtime_ns'], expected['bytes']):
            raise ValueError('TIMIT recording modified after audit')
        with h5py.File(path, 'r') as source:
            for start, end in crops:
                signal = np.asarray(source['data'][:, start:end], dtype=np.float64)
                if not np.isfinite(signal).all() or signal.shape != (306, end - start):
                    raise ValueError('Invalid training MEG window')
                sums += signal.sum(axis=1)
                squares += np.square(signal).sum(axis=1)
                total += end - start
        stat = Path(path).stat()
        if (stat.st_ino, stat.st_mtime_ns, stat.st_size) != identity:
            raise ValueError('TIMIT recording modified during normalization')
    means = sums / total
    variance = squares / total - means ** 2
    if not np.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError('Invalid training-only normalization')
    return {'channel_means': means.tolist(), 'channel_stds': np.sqrt(variance).tolist(),
            'training_samples': total, 'normalizer_scope': 'exact_training_crops_only'}


def dev_controls(rows):
    from scipy.optimize import linear_sum_assignment

    by_recording = defaultdict(list)
    for index, row in enumerate(rows):
        if row['split'] == 'development':
            by_recording[row['recording_group']].append(row)
    n = sum(map(len, by_recording.values()))
    results = {name: [-1] * n for name in ('circular', 'shuffled', 'duration_matched')}
    rng = np.random.default_rng(82)
    indices = {row['span_id']: i for i, row in enumerate(row for row in rows if row['split'] == 'development')}
    for group in by_recording.values():
        ix = [indices[row['span_id']] for row in group]
        texts = np.asarray([normalize(row['exact_text']) for row in group])
        prompts = np.asarray([row['prompt'] for row in group])
        width = np.asarray([row['meg_end_sample'] - row['meg_start_sample'] for row in group])
        valid = (texts[:, None] != texts[None, :]) & (prompts[:, None] != prompts[None, :])
        order = np.arange(len(ix))
        costs = {'circular': (order[:, None] - order[None, :] - 1) % len(ix),
                 'shuffled': rng.random((len(ix), len(ix))),
                 'duration_matched': abs(width[:, None] - width[None, :])}
        for name, cost in costs.items():
            left, right = linear_sum_assignment(np.where(valid, cost, np.inf))
            for i, j in zip(left, right, strict=True):
                results[name][ix[i]] = ix[j]
    if any(sorted(value) != list(range(n)) for value in results.values()):
        raise ValueError('Invalid development control maps')
    return {**results, 'mode': 'within_recording', 'seed': 82,
            'donor_constraint': 'different_prompt_and_normalized_text'}


def local_targets(rows, folder):
    import torch
    from transformers import AutoTokenizer, T5EncoderModel
    from brainncm.ada8_t5seq12_temp16_20261205 import token_sequence_targets
    from prepare_ada_t5_sequence36_targets_20261204 import MODEL, verify_release

    verify_release()
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    gpt = AutoTokenizer.from_pretrained(ROOT / 'artifacts/xsum/gpt2', local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    texts = sorted({row['exact_text'] for row in rows})
    ids = gpt(texts, add_special_tokens=False, truncation=False)['input_ids']
    if any(len(value) + 1 > 48 for value in ids):
        raise ValueError('An intact TIMIT sentence exceeds the registered GPT-2 target budget')
    model = T5EncoderModel.from_pretrained(MODEL, local_files_only=True).float().eval().requires_grad_(False)
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            encoded = tokenizer(texts[start:start + 32], padding=True, truncation=False,
                                return_special_tokens_mask=True, return_tensors='pt')
            special = encoded.pop('special_tokens_mask')
            result = token_sequence_targets(model(**encoded).last_hidden_state, encoded['attention_mask'], special)
            outputs.append(result.numpy())
    lookup = {text: i for i, text in enumerate(texts)}
    order = [lookup[row['exact_text']] for row in rows]
    np.save(folder / 'contextual_sequence.npy', np.concatenate(outputs)[order])
    write(folder / 'decoder_input_ids.private.json', [ids[i] + [gpt.eos_token_id] for i in order])


def main():
    job = os.environ['SLURM_JOB_ID']
    os.umask(0o077)
    dest = WORK / 'prepared'
    if dest.exists():
        raise FileExistsError(dest)
    physical_path = WORK / 'audited_checkpoint_selection/aggregate.json'
    ledger = WORK / 'audited_checkpoint_selection/train_development.private.json'
    physical = json.loads(physical_path.read_text())
    rows = json.loads(ledger.read_text())
    if (physical['status'] != 'TRAIN_DEVELOPMENT_METADATA_SEALED'
            or not physical['development_disjoint_from_core_test']
            or physical['train_dev_ledger_sha256'] != digest(ledger)
            or Counter(row['split'] for row in rows) != {k: physical['cohorts'][k]['rows']
                                                        for k in ('training', 'development')}):
        raise ValueError('Unexpected TIMIT training and development ledger')
    with TemporaryDirectory(dir=WORK, prefix='.prepare-') as temp:
        folder = Path(temp) / 'prepared'
        folder.mkdir(mode=0o700)
        indices, values, audit = cached_labels(rows)
        print(json.dumps(audit), flush=True)
        write(WORK / 'ada_coverage.json', {**audit, 'job': job, 'ledger_sha256': digest(ledger)})
        np.save(folder / 'cached_ada_indices.npy', np.asarray(indices, dtype=np.int64))
        np.save(folder / 'cached_ada_values.npy', values)
        write(folder / 'normalization.json', train_moments(rows, physical['recordings']))
        write(folder / 'development_controls.json', dev_controls(rows))
        local_targets(rows, folder)
        write(folder / 'READY.json', {'status': 'TIMIT_LOCAL_INPUTS_PREPARED', 'job': job,
                                      'ledger_sha256': digest(ledger), 'core_test_signals_read': False,
                                      'local_targets_ready': True, 'ada_cache_audit': audit,
                                      'files': {p.name: digest(p) for p in folder.iterdir()}})
        if dest.exists():
            raise FileExistsError(dest)
        folder.rename(dest)


if __name__ == '__main__':
    main()
