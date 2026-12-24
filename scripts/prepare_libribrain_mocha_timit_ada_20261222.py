"""Release the exact approved MOCHA-TIMIT training and validation ADA labels."""

from collections import Counter
import hashlib
import os
from pathlib import Path

import numpy as np

from prepare_libribrain_mocha_timit_20261222 import WORK
from prepare_podcast_ada_targets_20261221 import MODEL, request
from register_code_corruption import read, sha, write_new

LEDGER_SHA = '3641eaa0bad12fc810abca00d061043b9c48debac41878e6b9d28cb9719a0f41'
EXPECTED = {'training': 460, 'development': 115}
COUNT = 345
ENDPOINT = 'https://api.openai.com/v1/embeddings'


def main():
    job = os.environ['SLURM_JOB_ID']
    os.umask(0o077)
    path = WORK / 'train_development.private.json'
    audit = read(WORK / 'split.json')
    prepared = read(WORK / 'prepared/READY.json')
    authorization = read(WORK / 'transcript_only_ada_authorization.json')
    if (sha(path) != LEDGER_SHA or audit['train_dev_ledger_sha256'] != LEDGER_SHA
            or prepared['ledger_sha256'] != LEDGER_SHA or prepared['test_signals_read']
            or not audit['train_development_test_prompt_disjoint']
            or prepared['ada_cache_audit']['unique_missing_texts'] != COUNT
            or prepared['ada_cache_audit']['unique_cached_texts'] != 0
            or authorization != {'authorized': True, 'ledger_sha256': LEDGER_SHA, 'unique_texts': COUNT,
                                 'model': MODEL, 'endpoint': ENDPOINT}):
        raise ValueError('Expected the exact approved MOCHA-TIMIT transcript scope')
    rows = read(path)
    texts = sorted({row['exact_text'] for row in rows})
    if Counter(row['split'] for row in rows) != EXPECTED or len(texts) != COUNT:
        raise ValueError('MOCHA-TIMIT release includes unexpected rows or text')
    output = WORK / 'ada_targets'
    output.mkdir(mode=0o700, exist_ok=True)
    if (output / 'READY.json').exists():
        raise FileExistsError('Preserve the existing exact ADA label release')
    secret = os.environ.get('OPENAI_API_KEY')
    if not secret and os.environ.get('MOCHA_ADA_CREDENTIAL_FILE'):
        secret = Path(os.environ['MOCHA_ADA_CREDENTIAL_FILE']).read_text().strip()
    if not secret:
        raise ValueError('ADA service credential unavailable')
    batches = []
    for start in range(0, len(texts), 128):
        batch = texts[start:start + 128]
        name = f'{start:06d}-{hashlib.sha256(repr(batch).encode()).hexdigest()}'
        batch_path = output / f'{name}.npy'
        if batch_path.exists():
            vectors = np.load(batch_path, allow_pickle=False)
        else:
            vectors = request(batch, secret)
            temporary = batch_path.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.save(stream, vectors, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(batch_path)
        if (vectors.shape != (len(batch), 1536) or not np.isfinite(vectors).all()
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)):
            raise ValueError('Incomplete saved MOCHA-TIMIT ADA batch')
        batches.append(vectors)
        print(f'Exact ADA labels verified {start + len(batch)}/{COUNT}', flush=True)
    indices = {text: i for i, text in enumerate(texts)}
    np.save(output / 'values.npy', np.concatenate(batches)[[indices[row['exact_text']] for row in rows]])
    write_new(output / 'span_ids.private.json', [row['span_id'] for row in rows])
    write_new(output / 'READY.json', {'status': 'EXACT_MOCHA_TIMIT_ADA_LABELS', 'job': job,
              'model': MODEL, 'ledger_sha256': LEDGER_SHA, 'rows': len(rows), 'unique_texts': COUNT,
              'test_included': False, 'files': {name: sha(output / name) for name in ('values.npy', 'span_ids.private.json')}})


if __name__ == '__main__':
    main()
