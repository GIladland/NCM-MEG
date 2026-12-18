"""Exact NCM-529 epoch-41 inference on the frozen retrospective 345-row panel."""
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import evaluate_t5_held_recordings_20261215 as prior

ROOT = prior.ROOT
OUT = ROOT / 'campaign-status/33k_e41_held_20261216'
PROTOCOL = ROOT / 'experiment-plans/t5_held_recordings_20261215.json'
PROTOCOL_SHA = '863031b4d409e9437c5fc60987e854c7f91473b96ae36948262b8a32dda88a25'
EPOCH, UPDATE = 41, 170560


def main():
    os.umask(0o077)
    prior.require(os.environ.get('SLURM_JOB_ID') and not torch.cuda.is_available(), 'CPU allocation required')
    torch.set_num_threads(4)
    prior.configure()
    protocol = prior.read(PROTOCOL, PROTOCOL_SHA)
    prior.require(prior.sha(Path(prior.__file__)) == protocol['worker_sha256'], 'Original worker changed')
    archived = prior.read(prior.OUT / 'NCM-539_private_panel.json')
    root = ROOT / 'artifacts/NCM-529'
    identity = prior.read(root / f'model_epoch_{EPOCH:03d}.identity.json')
    prior.require((identity['epoch'], identity['update']) == (EPOCH, UPDATE), 'Epoch identity mismatch')
    cell = {'experiment': 'NCM-529', 'seed': 84, 'replay_second_start': 512,
            **{key: identity[key] for key in ('epoch', 'update', 'manifest_sha256',
                                             'model_state_sha256', 'checkpoint_sha256')}}
    manifest, checkpoint, dev = prior.bind(cell)
    rows = prior.held_rows(protocol)
    groups = [r['group'] for r in rows]
    refs = [r['sentence'] for r in rows]
    sizes = [r['end_sample'] - r['start_sample'] for r in rows]
    prior.require(len(rows) == archived['rows'] == 345 and groups == archived['groups']
                  and refs == archived['targets'], 'Original held pairing differs')
    maps = prior.maps_for(SimpleNamespace(groups=groups, durations=[n / 250 for n in sizes]))
    prior.require(maps == archived['control_maps'], 'Original donor maps differ')
    prior.OUT = OUT
    OUT.mkdir(exist_ok=False)
    prior.write(OUT / 'registration.json', {
        'job_id': os.environ['SLURM_JOB_ID'], 'rows': 345, 'checkpoint': cell,
        'source_sha256': prior.sha(Path(__file__)), 'parent_protocol_sha256': PROTOCOL_SHA,
        'optimizer_updates': 0})
    panel = prior.evaluate(cell, manifest, checkpoint, dev, rows, maps)
    prior.write(OUT / 'aggregate.json', {
        'status': 'COMPLETED_NCM529_E41_RETROSPECTIVE_HELD', 'job_id': os.environ['SLURM_JOB_ID'],
        'checkpoint': cell, 'development_replay_rows': panel['development_replays'],
        'pooled': prior.summarize(panel),
        'per_recording': {g: prior.summarize(p) for g, p in panel['per_group'].items()},
        'training_recording_aliases': panel['train_recording_aliases'], 'optimizer_updates': 0})


if __name__ == '__main__':
    main()
