"""Verify and release the frozen MOCHA-TIMIT train/development inputs for NCM."""

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from brainncm.strict_content_words import strict_content_tokens
from prepare_libribrain_mocha_timit_20261222 import ROOT, WORK
from prepare_libribrain_timit_split_20261222 import digest, write

DEST = ROOT / 'artifacts/libribrain_mocha_timit_ncm_20261223'
LEDGER_SHA = '3641eaa0bad12fc810abca00d061043b9c48debac41878e6b9d28cb9719a0f41'
EXPECTED = {'training': 460, 'development': 115}


def read(path):
    return json.loads(path.read_text())


def checked(folder, status):
    receipt = read(folder / 'READY.json')
    assert (receipt['status'], receipt['ledger_sha256']) == (status, LEDGER_SHA)
    for name, expected in receipt['files'].items():
        assert Path(name).name == name and digest(folder / name) == expected
    return receipt


def preflight():
    ledger = WORK / 'train_development.private.json'
    assert digest(ledger) == LEDGER_SHA
    rows = read(ledger)
    audit = read(WORK / 'split.json')
    local = WORK / 'prepared'
    teacher = checked(local, 'MOCHA_TIMIT_LOCAL_INPUTS_PREPARED')
    assert audit['train_dev_ledger_sha256'] == LEDGER_SHA and audit['train_development_test_prompt_disjoint']
    assert not teacher['test_signals_read'] and Counter(row['split'] for row in rows) == EXPECTED
    t5 = np.load(local / 'contextual_sequence.npy', mmap_mode='r', allow_pickle=False)
    assert t5.shape == (sum(EXPECTED.values()), 12, 512)
    assert np.allclose(np.linalg.norm(t5, axis=-1), 1, atol=1e-4)
    normalization = read(local / 'normalization.json')
    controls = read(local / 'development_controls.json')
    train = [row for row in rows if row['split'] == 'training']
    dev = [row for row in rows if row['split'] == 'development']
    assert len({row['span_id'] for row in rows}) == len(rows)
    assert {row['h5'] for row in train}.isdisjoint(row['h5'] for row in dev)
    assert all(len(normalization[key]) == 306 for key in ('channel_means', 'channel_stds'))
    for map_name in ('duration_matched', 'shuffled', 'circular'):
        donors = controls[map_name]
        assert sorted(donors) == list(range(EXPECTED['development']))
        assert all(i != j and dev[i]['recording_group'] == dev[j]['recording_group'] for i, j in enumerate(donors))
    header = {item['recording']['path']: item['recording'] for item in audit['recordings']}
    for path in {row['h5'] for row in rows}:
        record = header[path]
        stat = Path(path).stat()
        assert (stat.st_ino, stat.st_size, stat.st_mtime_ns) == (record['inode'], record['bytes'], record['mtime_ns'])
    assert all(0 <= row['meg_start_sample'] < row['meg_end_sample'] <= header[row['h5']]['samples']
               and row['meg_end_sample'] - row['meg_start_sample'] <= 2500 for row in rows)
    groups = defaultdict(list)
    tokens = [strict_content_tokens(row['exact_text']) for row in train]
    for i, row in enumerate(train):
        if len(set(tokens[i])) >= 2:
            groups[row['recording_group']].append(i)
    assert len(groups) == 2 and all(len(candidates) >= 16 for candidates in groups.values())
    # Balance the fresh calibration batch across the two train-only recordings.
    def rank(i):
        return hashlib.sha256(train[i]['span_id'].encode()).hexdigest()
    proof = [i for group in sorted(groups) for i in sorted(groups[group], key=rank)[:16]]
    assert len(set(proof)) == 32
    return rows, t5, normalization, controls, proof, tokens


def release(inputs):
    rows, t5, normalization, controls, proof, tokens = inputs
    job = os.environ['SLURM_JOB_ID']
    ada = WORK / 'ada_targets'
    receipt = checked(ada, 'EXACT_MOCHA_TIMIT_ADA_LABELS')
    assert receipt['unique_texts'] == 345 and not receipt['test_included']
    assert read(ada / 'span_ids.private.json') == [row['span_id'] for row in rows]
    vectors = np.load(ada / 'values.npy', mmap_mode='r', allow_pickle=False)
    assert vectors.shape == (len(rows), 1536) and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    assert not DEST.exists()
    with TemporaryDirectory(dir=DEST.parent, prefix='.mocha-release-') as tmp:
        root = Path(tmp) / 'release'
        root.mkdir(mode=0o700)
        semantic = {}
        for role, name in (('training', 'train'), ('development', 'validation')):
            indices = [i for i, row in enumerate(rows) if row['split'] == role]
            chosen = [rows[i] for i in indices]
            folder = root / name
            folder.mkdir()
            np.save(folder / 'embedding_positions.npy', np.arange(len(indices), dtype=np.int64))
            np.save(folder / 'embeddings_ada.npy', vectors[indices])
            np.save(folder / 'contextual_sequence.npy', t5[indices])
            np.savez_compressed(folder / 'metadata.npz', sentence=[row['exact_text'] for row in chosen],
                                group=[row['recording_group'] for row in chosen],
                                domain=np.full(len(indices), 'mocha-timit'))
            signals = [{'domain': 'sherlock', 'group': row['recording_group'], 'h5': row['h5'],
                        'start_sample': row['meg_start_sample'], 'end_sample': row['meg_end_sample']} for row in chosen]
            write(folder / 'signals.json', {'rows': signals, 'sample_frequency': 250, 'padded_samples': 2500,
                                           **{k: normalization[k] for k in ('channel_means', 'channel_stds')}})
            pos = folder / 'embedding_positions.npy'
            target = folder / 'contextual_sequence.npy'
            position = str(DEST / name / pos.name)
            sha = digest(pos)
            semantic[role] = {'path': str(DEST / name / target.name), 'sha256': digest(target),
                              'row_ids_path': position, 'row_ids_sha256': sha,
                              'base_row_ids_path': position, 'base_row_ids_sha256': sha}
        freq = Counter(token for line in tokens for token in line)
        docs = Counter(token for line in tokens for token in set(line))
        budget = max(1, int(np.median([len(line) for line in tokens])))
        write(root / 'vocabulary.json', {'words': sorted(token for token, n in docs.items() if n >= 2)})
        write(root / 'frequency_prior.json', {'text': ' '.join(token for token, _ in freq.most_common(budget))})
        write(root / 'semantic_targets.json', {'role': 'labels_only', **semantic})
        write(root / 'validation_controls.json', controls)
        np.save(root / 'capacity32_indices.npy', np.asarray(proof, dtype=np.int64))
        np.save(root / 'train_indices.npy', np.arange(EXPECTED['training'], dtype=np.int64))
        files = {p.relative_to(root).as_posix(): digest(p) for p in root.rglob('*') if p.is_file()}
        write(root / 'READY.json', {'status': 'PASSED', 'job': job, 'rows': EXPECTED,
                                   'span_ledger_sha256': LEDGER_SHA, 'confirmation_opened': False, 'files': files})
        root.rename(DEST)


if __name__ == '__main__':
    assert os.environ['SLURM_JOB_ID'].isdecimal()
    os.umask(0o077)
    prepared = preflight()
    if sys.argv[1:] == ['check']:
        print(json.dumps({'status': 'PASSED_MOCHA_OFFLINE_PREFLIGHT', 'rows': EXPECTED,
                          'training_only_calibration_rows': 32, 'external_requests': 0}), flush=True)
    else:
        assert sys.argv[1:] == ['release']
        release(prepared)
