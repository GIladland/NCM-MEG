"""Original Sherlock recording holdout, frozen three-seed T5-NCM perturbations."""
import argparse
import inspect
import os

import evaluate_held_meg_controls_20261220 as base
from brainncm.balanced16_40_training_source_20261203 import replace_once

OUT = base.STATUS / 'held_seed_meg_controls_cpu_20261220'
PROTOCOL = base.ROOT / 'experiment-plans/t5_held_recordings_20261215.json'
PROTOCOL_SHA = '863031b4d409e9437c5fc60987e854c7f91473b96ae36948262b8a32dda88a25'
HELD = base.STATUS / 't5_held_recordings_20261215'
CELLS = {'NCM-520': (84, 31), 'NCM-523': (85, 32), 'NCM-526': (86, 28)}


def inputs_for(cell):
    if cell not in CELLS:
        raise ValueError(cell)
    return [PROTOCOL, HELD / f'{cell}_private_panel.json', HELD / f'{cell}_signals.json', HELD / 'aggregate.json']


def conditions():
    primary = ('channel_shuffle', 'time_shift', 'phase_randomized')
    bands = ('alpha', 'beta', 'gamma')
    return ([(name, 101) for name in primary]
            + [(f'remove_{band}', 49) for band in bands]
            + [('statmatched', 17)]
            + [(name, seed) for seed in (102, 103) for name in primary]
            + [('statmatched', seed) for seed in (29, 43)]
            + [(f'energy_{band}', 49) for band in bands])


def bind():
    source = inspect.getsource(base.libribrain)
    old = """    registration, protocol, panel_path, signal_path, summary_path = inputs_for(cell)
    lock = read(registration)
    source = prior.read(protocol, lock['held_evaluation_registration_sha256'])
    panel = read(panel_path)
    expected = lock['checkpoint'] if cell == 'libri_e28' else read(summary_path)['checkpoint']
    assert panel['cell'] == expected and expected['epoch'] == (28 if cell == 'libri_e28' else 36)
    if cell == 'libri_e28':
        assert prior.sha(panel_path) == lock['held_panel_sha256']
        assert prior.sha(signal_path) == lock['held_signals_sha256']
"""
    new = """    protocol, panel_path, signal_path, summary_path = inputs_for(cell)
    source = prior.read(protocol, native_protocol_sha)
    expected, = [item for item in source['checkpoints'] if item['experiment'] == cell]
    seed, epoch = native_cells[cell]
    panel = read(panel_path)
    assert panel['cell'] == expected and (expected['seed'], expected['epoch']) == (seed, epoch)
    assert read(summary_path)['report'][cell]['pooled']['rows'] == 345
"""
    source = replace_once(source, old, new)
    base.inputs_for = inputs_for
    base.registered_conditions = conditions
    base.OUT = OUT
    base.native_protocol_sha = PROTOCOL_SHA
    base.native_cells = CELLS
    exec(compile(source, '<original Sherlock holdout three-seed CPU loader>', 'exec'), vars(base))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cell', choices=CELLS)
    args = parser.parse_args()
    bind()
    receipt = base.read(OUT / 'admission.json')
    assert receipt['jobs'][args.cell] == os.environ['SLURM_JOB_ID']
    base.run(args.cell, receipt)
