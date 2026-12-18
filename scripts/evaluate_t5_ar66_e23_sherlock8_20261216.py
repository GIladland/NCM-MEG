"""Frozen 66k autoregressive T5 epoch-23 inference on the 306 Sherlock 8 rows."""
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

import evaluate_t5_held_recordings_20261215 as prior
from brainncm.balanced16_40_training_source_20261203 import replace_once
from brainncm.t5_ar_scaling66_20261216 import FAMILY, model_class

ROOT = prior.ROOT
OUT = ROOT / 'campaign-status/t5_ar66_e23_sherlock8_20261216'
PARENT = ROOT / 'experiment-plans/t5_held_recordings_20261215.json'
PARENT_SHA = '863031b4d409e9437c5fc60987e854c7f91473b96ae36948262b8a32dda88a25'
GROUP = '0:6:Sherlock8:1'
CELL = {
    'experiment': 't5-ar-scaling66842-s84', 'seed': 84, 'epoch': 23, 'update': 192188,
    'replay_second_start': 512,
    'manifest_sha256': '4665e08d6e3dcaf2d5267fcaef938d7991a844403a4566bf2e09c14033ed47a3',
    'model_state_sha256': 'a2304f2b7d3058e58d19026f9759f87fb83faaf1d03da9bba8dd7ff0853cb291',
    'checkpoint_sha256': '64add20ba721391ee5b205349252e6b494c2a56fe5db215a4f1934596d4720ce',
}


def evaluator():
    source = inspect.getsource(prior.evaluate)
    source = replace_once(source, "namespace('ada8_t5seq12_temp16')['Models'](", 'T5Models(')
    source = replace_once(source, 'model.modules + [model.vq]', 'model.modules')
    namespace = {**vars(prior), 'OUT': OUT, 'T5Models': model_class()}
    exec(compile(source, '<66k-t5-ar-sherlock8-evaluator>', 'exec'), namespace)
    return namespace['evaluate']


def main():
    prior.require(os.environ.get('SLURM_JOB_ID') and not prior.torch.cuda.is_available(), 'CPU allocation required')
    os.umask(0o077)
    prior.torch.set_num_threads(4)
    prior.configure()
    protocol = prior.read(PARENT, PARENT_SHA)
    prior.require(prior.sha(Path(prior.__file__)) == protocol['worker_sha256'], 'Original evaluator changed')
    evaluate = evaluator()
    manifest, checkpoint, dev = prior.bind(CELL)
    prior.require(manifest['family'] == FAMILY and manifest['training_rows'] == 66842
                  and manifest['validation_rows'] == 1026, 'Wrong T5 AR recipe')
    rows = prior.held_rows(protocol)
    refs = [row['sentence'] for row in rows]
    groups = [row['group'] for row in rows]
    durations = [(row['end_sample'] - row['start_sample']) / 250 for row in rows]
    maps = prior.maps_for(SimpleNamespace(groups=groups, durations=durations))
    ncm = prior.read(prior.OUT / 'NCM-539_private_panel.json')
    t5 = prior.read(ROOT / 'campaign-status/autoregressive_t5_held_20261215/NCM-479_private_panel.json')
    for archived in (ncm, t5):
        prior.require(archived['rows'] == len(rows) == 345 and groups == archived['groups']
                      and refs == archived['targets'] and maps == archived['control_maps'],
                      'Prior checkpoint control populations differ')
    indices = [index for index, row in enumerate(rows) if row['group'] == GROUP]
    positions = {index: position for position, index in enumerate(indices)}
    donor = {control: [positions[maps[control][index]] for index in indices]
             for control in ('circular', 'shuffled', 'duration_matched')}
    prior.require(len(indices) == 306 and all(sorted(values) == list(range(306))
                  and all(i != j for i, j in enumerate(values)) for values in donor.values()),
                  'Unexpected Sherlock 8 controls')
    OUT.mkdir(exist_ok=False)
    prior.write(OUT / 'registration.json', {'job_id': os.environ['SLURM_JOB_ID'],
                'checkpoint': CELL, 'rows': len(indices), 'group': GROUP,
                'parent_protocol_sha256': PARENT_SHA, 'worker_sha256': prior.sha(Path(__file__)),
                'optimizer_updates': 0})
    panel = evaluate(CELL, manifest, checkpoint, dev, [rows[index] for index in indices], donor)

    baseline_outputs = {}
    for name, archived in [('NCM-539 epoch 28', ncm), ('NCM-479 epoch 34', t5)]:
        baseline_outputs[name] = prior.summarize(prior.score_outputs(
            {key: [values[index] for index in indices] for key, values in archived['outputs'].items()},
            [refs[index] for index in indices], [GROUP] * len(indices)))
    prior.write(OUT / 'aggregate.json', {'status': 'COMPLETED_T5_AR66_E23_SHERLOCK8',
        'job_id': os.environ['SLURM_JOB_ID'], 'checkpoint': CELL, 'group': GROUP,
        'rows': len(indices), 'metrics': prior.summarize(panel), 'prior_checkpoints': baseline_outputs,
        'development_replay_rows': panel['development_replays'], 'optimizer_updates': 0,
        'paired_original_utterances_and_controls': True})


if __name__ == '__main__':
    main()
