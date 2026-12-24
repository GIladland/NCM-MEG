"""Bind the audited TIMIT windows and frozen labels into the NCM input layout."""

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from brainncm.strict_content_words import strict_content_tokens
from prepare_libribrain_timit_ada_20261222 import EXPECTED, LEDGER_SHA256
from prepare_libribrain_timit_inputs_20261222 import ROOT, WORK
from prepare_libribrain_timit_split_20261222 import digest, write

DEST = ROOT / 'artifacts/libribrain_timit_ncm_20261222'


def read(path):
    return json.loads(path.read_text())


def verified_release(folder, status):
    receipt = read(folder / 'READY.json')
    if (receipt['status'], receipt['ledger_sha256']) != (status, LEDGER_SHA256):
        raise ValueError(f'Unrecognized input release: {folder.name}')
    for name, identity in receipt['files'].items():
        if Path(name).name != name or digest(folder / name) != identity:
            raise ValueError(f'Changed input file in {folder.name}')
    return receipt


def main():
    job = os.environ['SLURM_JOB_ID']
    os.umask(0o077)
    if DEST.exists():
        raise FileExistsError(DEST)
    audit = WORK / 'audited_checkpoint_selection'
    ledger = audit / 'train_development.private.json'
    if digest(ledger) != LEDGER_SHA256:
        raise ValueError('TIMIT ledger changed')
    rows = read(ledger)
    source = read(audit / 'aggregate.json')
    local, ada = WORK / 'prepared', WORK / 'ada_targets'
    teacher = verified_release(local, 'TIMIT_LOCAL_INPUTS_PREPARED')
    exact_ada = verified_release(ada, 'EXACT_TIMIT_ADA_LABELS')
    if (not source['development_disjoint_from_core_test'] or teacher['core_test_signals_read']
            or exact_ada['core_test_included'] or Counter(row['split'] for row in rows) != EXPECTED
            or read(ada / 'span_ids.private.json') != [row['span_id'] for row in rows]):
        raise ValueError('TIMIT split or held-out data scope changed')
    t5 = np.load(local / 'contextual_sequence.npy', mmap_mode='r', allow_pickle=False)
    vectors = np.load(ada / 'values.npy', mmap_mode='r', allow_pickle=False)
    if (t5.shape != (len(rows), 12, 512) or vectors.shape != (len(rows), 1536)
            or not np.allclose(np.linalg.norm(t5, axis=-1), 1, atol=1e-4)
            or not np.allclose(np.linalg.norm(vectors, axis=-1), 1, atol=1e-4)):
        raise ValueError('TIMIT label dimensions or normalization differ')

    normalization = read(local / 'normalization.json')
    controls = read(local / 'development_controls.json')
    header = {record['recording']['path']: record['recording'] for record in source['recordings']}
    for path, record in header.items():
        observed = Path(path).stat()
        if (observed.st_ino, observed.st_size, observed.st_mtime_ns) != (
                record['inode'], record['bytes'], record['mtime_ns']):
            raise ValueError('TIMIT HDF5 identity changed')
    with TemporaryDirectory(dir=DEST.parent, prefix='.timit-release-') as scratch:
        output = Path(scratch) / 'release'
        output.mkdir(mode=0o700)
        descriptors = {}
        for role, name in (('training', 'train'), ('development', 'validation')):
            ix = [i for i, row in enumerate(rows) if row['split'] == role]
            chosen = [rows[i] for i in ix]
            texts = [row['exact_text'] for row in chosen]
            groups = [row['recording_group'] for row in chosen]
            folder = output / name
            folder.mkdir()
            np.save(folder / 'embedding_positions.npy', np.arange(len(ix), dtype=np.int64))
            np.save(folder / 'embeddings_ada.npy', vectors[ix])
            np.save(folder / 'contextual_sequence.npy', t5[ix])
            np.savez_compressed(folder / 'metadata.npz', sentence=np.asarray(texts), group=np.asarray(groups),
                                domain=np.full(len(ix), 'timit'))
            signals = [{'domain': 'sherlock', 'group': row['recording_group'], 'h5': row['h5'],
                        'start_sample': row['meg_start_sample'], 'end_sample': row['meg_end_sample']}
                       for row in chosen]
            if any(not (0 <= row['start_sample'] < row['end_sample'] <= header[row['h5']]['samples']) for row in signals):
                raise ValueError('Invalid released MEG interval')
            write(folder / 'signals.json', {'rows': signals, 'sample_frequency': 250, 'padded_samples': 2500,
                                            **{k: normalization[k] for k in ('channel_means', 'channel_stds')}})
            pos = DEST / name / 'embedding_positions.npy'
            pos_sha = digest(folder / pos.name)
            descriptors[role] = {'path': str(DEST / name / 'contextual_sequence.npy'),
                                 'sha256': digest(folder / 'contextual_sequence.npy'),
                                 'row_ids_path': str(pos), 'row_ids_sha256': pos_sha,
                                 'base_row_ids_path': str(pos), 'base_row_ids_sha256': pos_sha}
            if role == 'training':
                words = [strict_content_tokens(text) for text in texts]
                document_counts = Counter(word for tokens in words for word in set(tokens))
                counts = Counter(word for tokens in words for word in tokens)
                budget = max(1, int(np.median([len(tokens) for tokens in words])))
                write(output / 'vocabulary.json', {'words': sorted(word for word, n in document_counts.items() if n >= 2)})
                write(output / 'frequency_prior.json', {'text': ' '.join(word for word, _ in counts.most_common(budget))})
                by_group = defaultdict(list)
                for i, (row, tokens) in enumerate(zip(chosen, words, strict=True)):
                    if len(set(tokens)) >= 2:
                        by_group[row['recording_group']].append(i)
                rank = lambda value: hashlib.sha256(value.encode()).hexdigest()
                group_order = sorted((group for group in by_group if len(by_group[group]) >= 4), key=rank)
                proof = [i for group in group_order[:8]
                         for i in sorted(by_group[group], key=lambda i: rank(chosen[i]['span_id']))[:4]]
                if len(proof) != 32:
                    raise ValueError('Missing complete training-only replay panel')
                np.save(output / 'capacity32_indices.npy', np.asarray(proof, dtype=np.int64))
                np.save(output / 'train_indices.npy', np.arange(len(ix), dtype=np.int64))
        write(output / 'validation_controls.json', controls)
        write(output / 'semantic_targets.json', {'role': 'labels_only', **descriptors})
        files = {str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}
        write(output / 'READY.json', {'status': 'PASSED', 'job': job, 'rows': EXPECTED,
                                      'span_ledger_sha256': LEDGER_SHA256, 'confirmation_opened': False,
                                      'training_started': False, 'files': files})
        if DEST.exists():
            raise FileExistsError(DEST)
        output.rename(DEST)
    print(json.dumps({'status': 'PASSED', 'job': job, 'rows': EXPECTED}), flush=True)


if __name__ == '__main__':
    main()
