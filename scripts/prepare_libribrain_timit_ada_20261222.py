"""Generate explicitly approved exact-text ADA labels for the TIMIT training ledger."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from prepare_libribrain_timit_inputs_20261222 import WORK
from prepare_libribrain_timit_split_20261222 import digest, write
from prepare_podcast_ada_targets_20261221 import MODEL, request

LEDGER_SHA256 = 'a8daedc20b99775b199335e29fda55df29c693722e5615e8b9a625b377b24e2d'
EXPECTED = {'training': 4620, 'development': 150}
COUNT = 1887
ENDPOINT = 'https://api.openai.com/v1/embeddings'


def main():
    job = os.environ['SLURM_JOB_ID']
    os.umask(0o077)
    audit = WORK / 'audited_checkpoint_selection'
    ledger_path = audit / 'train_development.private.json'
    if digest(ledger_path) != LEDGER_SHA256:
        raise ValueError('Expected the exact approved training and selection ledger')
    rows = json.loads(ledger_path.read_text())
    texts = sorted({row['exact_text'] for row in rows})
    auth = json.loads((WORK / 'transcript_only_ada_authorization.json').read_text())
    if (Counter(row['split'] for row in rows) != EXPECTED or len(texts) != COUNT or auth != {
            'authorized': True, 'ledger_sha256': LEDGER_SHA256, 'unique_texts': COUNT,
            'model': MODEL, 'endpoint': ENDPOINT}):
        raise ValueError('TIMIT embedding request is outside the approved scope')
    cache = json.loads((WORK / 'ada_coverage.json').read_text())
    if (cache['ledger_sha256'], cache['unique_missing_texts'], cache['unique_cached_texts']) != (
            LEDGER_SHA256, COUNT, 0):
        raise ValueError('Expected the verified TIMIT cache audit')
    output = WORK / 'ada_targets'
    output.mkdir(mode=0o700, exist_ok=True)
    progress = output / 'batches'
    progress.mkdir(mode=0o700, exist_ok=True)
    if (output / 'READY.json').exists():
        raise FileExistsError('Preserve completed TIMIT ADA label release')
    key = Path(os.environ['TIMIT_ADA_CREDENTIAL_FILE']).read_text().strip()
    if not key:
        raise ValueError('Missing existing ADA service credential')
    batches = []
    for start in range(0, len(texts), 128):
        batch = texts[start:start + 128]
        identity = hashlib.sha256(json.dumps(batch, ensure_ascii=False).encode()).hexdigest()
        path = progress / f'{start:06d}-{identity}.npy'
        if path.exists():
            result = np.load(path, allow_pickle=False)
        else:
            result = request(batch, key)
            temporary = path.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.save(stream, result, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
        if (result.shape != (len(batch), 1536) or not np.isfinite(result).all()
                or not np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-4)):
            raise ValueError('Invalid TIMIT ADA batch')
        batches.append(result)
        print(f'ADA labels verified {start + len(batch)}/{COUNT}', flush=True)
    lookup = {text: i for i, text in enumerate(texts)}
    values = np.concatenate(batches)[[lookup[row['exact_text']] for row in rows]]
    np.save(output / 'values.npy', values)
    write(output / 'span_ids.private.json', [row['span_id'] for row in rows])
    pending = output / 'READY.tmp'
    write(pending, {'status': 'EXACT_TIMIT_ADA_LABELS', 'job': job, 'model': MODEL, 'unique_texts': COUNT,
                    'ledger_sha256': LEDGER_SHA256, 'rows': len(rows), 'core_test_included': False,
                    'files': {name: digest(output / name) for name in ('values.npy', 'span_ids.private.json')}})
    pending.replace(output / 'READY.json')


if __name__ == '__main__':
    main()
