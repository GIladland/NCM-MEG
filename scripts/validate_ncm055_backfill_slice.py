#!/usr/bin/env python3
"""Validate the current exact NCM-055 state before a scheduler requeue window."""
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


root = Path(__file__).resolve().parents[1]
registration = json.loads((root/'campaign-status/direct_meg_overnight_20261029/registration.json').read_text())
assert registration['scientific_change'] is False
assert registration['qos'] == 'standard'
manifest = root/'experiment-manifests/NCM-055.json'
assert digest(manifest) == registration['ncm055_manifest_sha256']
resume = root/'artifacts/NCM-055/resume.pt'
if not os.environ.get('SLURM_JOB_ID'):
    assert digest(resume) == registration['ncm055_initial_resume_sha256']
    update = 20000
else:
    import torch
    state = torch.load(resume, map_location='cpu', weights_only=False)
    assert state['manifest_sha256'] == registration['ncm055_manifest_sha256']
    update = int(state['update'])
    assert 20000 <= update <= 22000, update
    if update == 20000:
        assert digest(resume) == registration['ncm055_initial_resume_sha256']
print(f'NCM-055 exact standard-QoS requeue state update={update}/22000 passed', flush=True)
