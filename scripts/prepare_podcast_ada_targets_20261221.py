"""Complete exact Podcast ADA labels after explicit transcript-only authorization."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from prepare_podcast_normalization_20261221 import DIRECTORY, PLAN_SHA
from register_code_corruption import read, sha, write_new

MODEL = 'text-embedding-ada-002'
RESPONSE_MODELS = {MODEL, f'{MODEL}-v2'}
EXPECTED = {'training': 5142, 'development': 758}


def request(texts, key):
    payload = json.dumps({'model': MODEL, 'input': texts, 'encoding_format': 'float'}).encode()
    for attempt in range(6):
        try:
            req = Request('https://api.openai.com/v1/embeddings', data=payload,
                          headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}, method='POST')
            with urlopen(req, timeout=90) as response:
                value = json.load(response)
        except (TimeoutError, URLError) as error:
            if attempt == 5 or isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}:
                raise RuntimeError(f'ADA endpoint request failed ({getattr(error, "code", type(error).__name__)})') from None
            time.sleep(min(30, 2**attempt))
        else:
            indexed = sorted(value['data'], key=lambda row: row['index'])
            if value.get('model') not in RESPONSE_MODELS or [row['index'] for row in indexed] != list(range(len(texts))):
                raise ValueError(f'Unexpected ADA response model or indices (rows={len(indexed)})')
            values = np.asarray([row['embedding'] for row in indexed], dtype=np.float32)
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            if values.shape != (len(texts), 1536) or not np.isfinite(norms).all() or (norms <= 0).any():
                raise ValueError('Invalid ADA response vector')
            return values / norms
    raise RuntimeError('ADA endpoint request did not complete')


def main():
    if not os.environ.get('SLURM_JOB_ID', '').isdecimal():
        raise ValueError('Use allocated ARC compute')
    os.umask(0o077)
    ledger = DIRECTORY / 'verified/spans.private.json'
    source = read(DIRECTORY / 'verified/aggregate.json')
    auth = read(DIRECTORY / 'transcript_only_ada_authorization.json')
    ledger_sha = sha(ledger)
    if (source['span_ledger_sha256'] != ledger_sha or source['plan_sha256'] != PLAN_SHA
            or source['held_episode_contents_opened']
            or auth != {'authorized': True, 'span_ledger_sha256': ledger_sha, 'model': MODEL,
                        'endpoint': 'https://api.openai.com/v1/embeddings',
                        'scope': 'exact_training_and_development_transcript_text_only'}):
        raise ValueError('The authorized exact span ledger and endpoint are required')
    rows = read(ledger)
    if Counter(row['split'] for row in rows) != EXPECTED:
        raise ValueError('Unexpected Podcast split scope')
    frozen = DIRECTORY / 'frozen_local_targets'
    ready = read(frozen / 'READY.json')
    if ready['span_ledger_sha256'] != ledger_sha or ready['status'] != 'LOCAL_TEACHER_AND_TOKENIZER_VERIFIED':
        raise ValueError('The exact local-target release is required')
    for name in ('legacy_ada_indices.npy', 'legacy_ada_values.npy'):
        if sha(frozen / name) != ready['files'][name]:
            raise ValueError('Legacy cache mapping changed')
    cached = np.load(frozen / 'legacy_ada_indices.npy', allow_pickle=False)
    values = np.load(frozen / 'legacy_ada_values.npy', allow_pickle=False)
    texts = [row['exact_text'] for row in rows]
    bank = {texts[i]: v for i, v in zip(cached, values, strict=True)}
    missing = sorted(set(texts) - set(bank))
    if len(missing) != ready['unique_missing_ada_texts']:
        raise ValueError('Exact uncached transcript count changed')
    secret = os.environ.get('OPENAI_API_KEY')
    if not secret and os.environ.get('PODCAST_ADA_CREDENTIAL_FILE'):
        secret = Path(os.environ['PODCAST_ADA_CREDENTIAL_FILE']).read_text().strip()
    if not secret:
        raise ValueError('The established ADA service credential is unavailable')
    output = DIRECTORY / 'ada_targets'
    output.mkdir(exist_ok=True)
    progress = output / 'batch_progress'
    progress.mkdir(exist_ok=True)
    if (output / 'READY.json').exists():
        raise FileExistsError('Podcast ADA release is already complete')
    for start in range(0, len(missing), 128):
        batch = missing[start:start + 128]
        identity = hashlib.sha256(json.dumps(batch, ensure_ascii=False).encode()).hexdigest()
        path = progress / f'{start:06d}-{identity}.npy'
        if path.exists():
            embeddings = np.load(path, allow_pickle=False)
        else:
            embeddings = request(batch, secret)
            temporary = path.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.save(stream, embeddings, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
        if (embeddings.shape != (len(batch), 1536)
                or not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-4)):
            raise ValueError('Incomplete saved ADA batch')
        bank.update(zip(batch, embeddings, strict=True))
        print(f'Approved transcript labels complete {start + len(batch)}/{len(missing)}', flush=True)
    np.save(output / 'values.npy', np.asarray([bank[text] for text in texts], dtype=np.float32))
    write_new(output / 'span_ids.private.json', [row['span_id'] for row in rows])
    write_new(output / 'READY.json', {'status': 'EXACT_PODCAST_ADA_LABELS', 'model': MODEL,
              'span_ledger_sha256': ledger_sha, 'external_unique_transcript_texts': len(missing),
              'files': {name: sha(output / name) for name in ('values.npy', 'span_ids.private.json')}})


if __name__ == '__main__':
    main()
