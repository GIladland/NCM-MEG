"""Run the frozen T5-small decoder on the existing retrospective comparison panel."""

from collections import Counter
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import evaluate_t5_held_recordings_20261215 as prior
from brainncm.t5_equal12_runtime_20261202 import Models as T5Models

OUT = prior.ROOT / 'campaign-status/autoregressive_t5_held_20261215'


def bind_evaluator(locked_worker_sha):
    prior.require(prior.sha(Path(prior.__file__)) == locked_worker_sha,
                  'Existing evaluation worker changed')
    source = inspect.getsource(prior.evaluate)
    replacements = (
        ("namespace('ada8_t5seq12_temp16')['Models'](", 'T5Models('),
        ('model.modules + [model.vq]', 'model.modules'),
    )
    for old, new in replacements:
        prior.require(source.count(old) == 1, 'Existing evaluator binding changed')
        source = source.replace(old, new)
    scope = {**vars(prior), 'OUT': OUT, 'T5Models': T5Models}
    exec(compile(source, '<frozen-t5-small-held-evaluator>', 'exec'), scope)
    return scope['evaluate']


def main():
    protocol_path = Path(sys.argv[1])
    protocol = prior.read(protocol_path, sys.argv[2])
    prior.require(protocol['worker_sha256'] == prior.sha(Path(__file__)), 'New worker changed')
    prior.require(os.environ.get('SLURM_JOB_ID') and not prior.torch.cuda.is_available(),
                  'Expected CPU evaluation job')
    evaluator = bind_evaluator(protocol['original_worker_sha256'])
    cell = protocol['checkpoint']
    manifest, checkpoint, archived = prior.bind(cell)
    prior.require(manifest['family'] == 'T5_EQUAL12_ORDERED_ADA38', 'Wrong decoder family')

    os.umask(0o077)
    OUT.mkdir(exist_ok=False)
    prior.write(OUT / 'start.json', {'job_id': os.environ['SLURM_JOB_ID'],
                                   'protocol_sha256': prior.sha(protocol_path)})
    prior.torch.set_num_threads(4)
    prior.configure()

    original_path = prior.ROOT / 'experiment-plans/t5_held_recordings_20261215.json'
    original = prior.read(original_path, protocol['original_lock_sha256'])
    original_aggregate = prior.read(prior.OUT / 'aggregate.json')
    prior.require(original_aggregate['status'] == 'COMPLETED_RETROSPECTIVE_RECORDING_TRANSFER'
                  and original_aggregate['lock_sha256'] == protocol['original_lock_sha256'],
                  'Original paired evaluation binding changed')
    rows = prior.held_rows(original)
    groups = [row['group'] for row in rows]
    targets = [row['sentence'] for row in rows]
    durations = [(row['end_sample'] - row['start_sample']) / 250 for row in rows]
    maps = prior.maps_for(SimpleNamespace(groups=groups, durations=durations))
    for old in original['checkpoints']:
        panel = prior.read(prior.OUT / f"{old['experiment']}_private_panel.json")
        prior.require(panel['cell'] == old and panel['rows'] == 345
                      and panel['groups'] == groups and panel['targets'] == targets
                      and panel['control_maps'] == maps,
                      'Original paired targets, order or control maps differ')

    panel = evaluator(cell, manifest, checkpoint, archived, rows, maps)
    prior.write(OUT / 'aggregate.json', {
        'status': 'COMPLETED_AUTOREGRESSIVE_T5_RETROSPECTIVE_TRANSFER',
        'checkpoint': cell,
        'groups': dict(Counter(groups)),
        'pooled': prior.summarize(panel),
        'per_recording': {group: prior.summarize(item) for group, item in panel['per_group'].items()},
        'held_rows_with_training_text_overlap_by_first_reason':
            panel['held_rows_with_training_text_overlap_by_first_reason'],
        'development_replays': panel['development_replays'],
        'same_rows_targets_and_control_maps': True,
        'optimizer_updates': 0,
        'protocol_sha256': sha256(protocol_path.read_bytes()).hexdigest(),
    })


if __name__ == '__main__':
    main()
