"""Exact epoch-36 repeat of the frozen 345-row retrospective transfer panel."""
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import evaluate_t5_held_recordings_20261215 as prior

ROOT = prior.ROOT
OUT = ROOT / 'campaign-status/66k_e36_held_20261216'
ORIGINAL = prior.OUT
PROTOCOL = ROOT / 'experiment-plans/t5_held_recordings_20261215.json'
PROTOCOL_SHA = '863031b4d409e9437c5fc60987e854c7f91473b96ae36948262b8a32dda88a25'
EPOCH, UPDATE = 36, 300816


def main():
    os.umask(0o077)
    prior.require(os.environ.get('SLURM_JOB_ID') and not torch.cuda.is_available(), 'CPU allocation required')
    torch.set_num_threads(4)
    prior.configure()
    protocol = prior.read(PROTOCOL, PROTOCOL_SHA)
    prior.require(prior.sha(Path(prior.__file__)) == protocol['worker_sha256'], 'Original worker changed')
    old, = [cell for cell in protocol['checkpoints'] if cell['experiment'] == 'NCM-539']
    original = prior.read(ORIGINAL / 'NCM-539_private_panel.json')
    prior.require(original['cell'] == old and original['rows'] == 345, 'Original evaluation mismatch')
    root = ROOT / 'artifacts/NCM-539'
    identity = prior.read(root / f'model_epoch_{EPOCH:03d}.identity.json')
    prior.require((identity['epoch'], identity['update'], identity['manifest_sha256']) ==
                  (EPOCH, UPDATE, old['manifest_sha256']), 'Epoch-36 identity mismatch')
    cell = {**old, **{name: identity[name] for name in (
        'epoch', 'update', 'model_state_sha256', 'checkpoint_sha256')}}
    manifest, checkpoint, dev = prior.bind(cell)
    rows = prior.held_rows(protocol)
    groups = [r['group'] for r in rows]
    refs = [r['sentence'] for r in rows]
    sizes = [r['end_sample'] - r['start_sample'] for r in rows]
    prior.require(len(rows) == 345 and groups == original['groups'] and refs == original['targets'],
                  'Frozen 345-row pairing changed')
    maps = prior.maps_for(SimpleNamespace(groups=groups, durations=[n / 250 for n in sizes]))
    prior.require(maps == original['control_maps'], 'Original donor maps differ')
    prior.OUT = OUT
    OUT.mkdir(exist_ok=False)
    prior.write(OUT / 'registration.json', {
        'job_id': os.environ['SLURM_JOB_ID'], 'checkpoint': cell, 'rows': 345,
        'source_sha256': prior.sha(Path(__file__)), 'parent_protocol_sha256': PROTOCOL_SHA,
        'parent_panel_sha256': prior.sha(ORIGINAL / 'NCM-539_private_panel.json'),
        'optimizer_updates': 0})
    panel = prior.evaluate(cell, manifest, checkpoint, dev, rows, maps)
    pooled = prior.summarize(panel)
    per_recording = {g: prior.summarize(p) for g, p in panel['per_group'].items()}
    prior.write(OUT / 'aggregate.json', {
        'status': 'COMPLETED_EPOCH36_RETROSPECTIVE_HELD', 'job_id': os.environ['SLURM_JOB_ID'],
        'checkpoint': cell, 'development_replay_rows': panel['development_replays'],
        'pooled': pooled, 'per_recording': per_recording,
        'epoch28_same_panel': {'pooled': prior.summarize(original), 'per_recording': {
            g: prior.summarize(p) for g, p in original['per_group'].items()}},
        'training_recording_aliases': panel['train_recording_aliases'],
        'optimizer_updates': 0})


if __name__ == '__main__':
    main()
