"""Three frozen T5-NCM checkpoints on the fixed 278-row validation panel."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path

import evaluate_held_seed_meg_controls_20261220 as held

base = held.base
OUT = base.STATUS / 'validation_seed_meg_controls_cpu_20261220'


def inputs_for(cell):
    seed, epoch = held.CELLS[cell]
    manifest_path = base.ROOT / 'experiment-manifests' / f'{cell}.json'
    manifest = base.read(manifest_path)
    assert manifest['seed'] == seed and manifest['validation_rows'] == 278
    asset = Path(manifest['data_root'])
    return [held.PROTOCOL, manifest_path, asset / 'READY.json', asset / 'validation/signals.json',
            base.ROOT / 'artifacts' / cell / f'validation278_native_epoch_{epoch:03d}.json']


@contextmanager
def validation(cell):
    import numpy as np
    import torch
    import evaluate_t5_held_recordings_20261215 as prior
    from train_principled import Rows

    protocol = prior.read(held.PROTOCOL, held.PROTOCOL_SHA)
    expected, = [row for row in protocol['checkpoints'] if row['experiment'] == cell]
    assert (expected['seed'], expected['epoch']) == held.CELLS[cell]
    manifest, checkpoint, panel = prior.bind(expected)
    assert panel['rows'] == manifest['validation_rows'] == 278
    asset = Path(manifest['data_root'])
    ready = prior.read(asset / 'READY.json', manifest['asset_ready_sha256'])
    development = prior.read(asset / 'validation/signals.json', ready['files']['validation/signals.json'])
    train = prior.read(asset / 'train/signals.json', ready['files']['train/signals.json'])
    assert all(development[key] == train[key] for key in ('channel_means', 'channel_stds',
                                                         'sample_frequency', 'padded_samples'))
    prior.read(asset / 'vocabulary.json', ready['files']['vocabulary.json'])
    assert prior.sha(asset / 'validation/metadata.npz') == ready['files']['validation/metadata.npz']
    data = Rows(asset / 'validation')
    try:
        assert len(data) == 278 and data.sentences == panel['targets'] and data.groups == panel['groups']
        assert development['sample_frequency'] == 250
        lengths = [row['end_sample'] - row['start_sample'] for row in data.reader.rows]
        vocab = prior.read(asset / 'vocabulary.json', ready['files']['vocabulary.json'])['words']
        prior.set_seed(expected['seed'])
        model = prior.namespace('ada8_t5seq12_temp16')['Models'](
            manifest['family'], expected['seed'], base.ROOT, vocab, torch.device('cpu'))
        base.load_models(model, checkpoint, expected['model_state_sha256'])
        routes = {'contextual_semantic': (0, 8), 'lexical_semantic': (8, 20), 'temporal': (20, 36)}
        yield model, model.predict, lambda i: np.asarray(data.reader[i], dtype=np.float32), lengths, panel, routes
    finally:
        for handle in data.reader.files.values():
            handle.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cell', choices=held.CELLS)
    args = parser.parse_args()
    base.OUT = OUT
    base.libribrain = validation
    base.registered_conditions = held.conditions
    admission = base.read(OUT / 'admission.json')
    assert admission['jobs'][args.cell] == os.environ['SLURM_JOB_ID']
    base.run(args.cell, admission)
