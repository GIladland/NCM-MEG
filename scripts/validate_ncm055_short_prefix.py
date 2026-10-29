"""Validate a fixed scheduler-only prefix of the existing NCM-055 continuation."""
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


root = Path(__file__).resolve().parents[1]
registration = json.loads((root/'campaign-status/expedite_20261029/registration.json').read_text())
assert registration['scientific_change'] is False
assert registration['prefix']['end_update'] == 22000
assert int(os.environ['NCM_SEGMENT_END_UPDATE']) == 22000
for record in registration['parents'].values():
    if digest(record['path']) != record['sha256']:
        raise ValueError('Changed registered source: '+record['path'])
checkpoint = registration['initial_checkpoint']
if digest(checkpoint['path']) != checkpoint['sha256']:
    raise ValueError('Initial 20k checkpoint changed; do not restart or race another writer')
marker = json.loads((root/'artifacts/NCM-055/SEGMENT_020000.json').read_text())
assert marker['updates_completed'] == 20000
assert marker['manifest_sha256'] == registration['parents']['scientific_manifest']['sha256']
assert not (root/'artifacts/NCM-055/result.json').exists()
print('NCM-055 fixed 20k-to22k scheduler-prefix preflight passed', flush=True)
