"""Replay fixed late-ramp guidance on the existing resegmented Sherlock 8 panel."""
import gzip
import json
import os
from pathlib import Path

import evaluate_66k_guidance_schedules_20261216 as dev
import evaluate_scaling_shortspan_holdout_20261215 as held
from brainncm import soft_prefix_cfg

prior, torch, ROOT = held.prior, dev.torch, dev.ROOT
OUT = ROOT / 'campaign-status/66k_late_guidance_sh8_20261217'
GROUP = '0:6:Sherlock8:1'
PARENT = ROOT / 'experiment-plans/t5_held_recordings_20261215.json'
SHARED_LOCK = ROOT / 'experiment-plans/t5_ar66_e23_sherlock8_shortspans_20261216.json'


@torch.inference_mode()
def main():
    job = os.environ['SLURM_JOB_ID']
    assert not torch.cuda.is_available()
    os.umask(0o077)
    torch.set_num_threads(4)
    prior.configure()
    lock = prior.read(PARENT, '863031b4d409e9437c5fc60987e854c7f91473b96ae36948262b8a32dda88a25')
    comparison = prior.read(SHARED_LOCK, '0c1ce1eea88c0e6a188a380a7f46d491bb9dbc7b9246a5194871209b58f4fa14')
    cell = next(c for c in lock['checkpoints'] if c['experiment'] == 'NCM-539')
    development = prior.read(dev.OUT / 'aggregate.json')
    assert development['status'] == 'COMPLETED_FIXED_DEVELOPMENT_GUIDANCE_SWEEP'
    assert development['checkpoint'] == cell and development['rows'] == 1026
    assert prior.sha(soft_prefix_cfg.__file__) == development['guidance_source_sha256']
    assert list(dev.SCHEDULES['late_ramp']) == development['schedules']['late_ramp']['guidance']
    assert prior.sha(Path(dev.__file__)) == development['script_sha256']
    manifest, checkpoint, archived_dev = prior.bind(cell)
    assert (cell['experiment'], cell['seed'], cell['epoch'], cell['update']) == ('NCM-539', 84, 28, 233968)

    receipt = prior.read(held.ASSET / 'preparation_receipt.json', comparison['preparation_receipt_sha256'])
    for name, digest in receipt['file_sha256'].items():
        assert prior.sha(held.ASSET / name) == digest
    with gzip.open(held.ASSET / 'shortspans.jsonl.gz', 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    spec = prior.read(held.ASSET / 'signals.json')
    assert len(rows) == len(spec['rows']) == 1648
    assert all(all(a[k] == b[k] for k in ('group', 'h5', 'start_sample', 'end_sample'))
               for a, b in zip(rows, spec['rows'], strict=True))
    archived = prior.read(held.OUT / 'private_panel.json', comparison['66k_panel_sha256'])
    assert archived['targets'] == [row['exact_text'] for row in rows]
    assert archived['groups'] == [row['group'] for row in rows]
    assert archived['maps'] == prior.read(held.ASSET / 'controls.json')
    ids = [i for i, row in enumerate(rows) if row['group'] == GROUP]
    assert len(ids) == 1220
    refs = [archived['targets'][i] for i in ids]
    inverse = {i: j for j, i in enumerate(ids)}
    maps = {name: [inverse[archived['maps'][name][i]] for i in ids]
            for name in ('circular', 'shuffled', 'duration_matched')}
    t5 = prior.read(ROOT / 'campaign-status/t5_ar66_e23_sherlock8_shortspans_20261216/private_panel.json')
    assert (t5['group'], t5['targets'], t5['control_maps']) == (GROUP, refs, maps)

    asset = Path(manifest['data_root'])
    ready = prior.read(asset / 'READY.json', manifest['asset_ready_sha256'])
    norm = prior.read(asset / 'train/signals.json', ready['files']['train/signals.json'])
    assert all(spec[key] == norm[key] for key in ('channel_means', 'channel_stds', 'sample_frequency', 'padded_samples'))
    dev_signals = asset / 'validation/signals.json'
    assert prior.sha(dev_signals) == ready['files']['validation/signals.json']
    prior.set_seed(cell['seed'])
    vocab = prior.read(asset / 'vocabulary.json', ready['files']['vocabulary.json'])['words']
    model = held.Models(manifest['family'], cell['seed'], ROOT, vocab, torch.device('cpu'))
    weights = torch.load(checkpoint, map_location='cpu', weights_only=False)['models']
    assert prior.model_hash(weights) == cell['model_state_sha256']
    prior.load_model_state_exact(model, weights)
    del weights
    for module in model.modules + [model.vq]:
        module.eval().requires_grad_(False)

    def predict(reader, batch):
        signals = torch.stack([torch.as_tensor(reader[i], dtype=torch.float32) for i in batch])
        lengths = [reader.rows[i]['end_sample'] - reader.rows[i]['start_sample'] for i in batch]
        return model.predict(signals, lengths)

    reader = dev.LazySignals(dev_signals, max_cache_gb=0)
    for i in (0, 512):
        assert model.generate(predict(reader, range(i, i + 8)), profile='native') == archived_dev['outputs']['matched'][i:i+8]
    for handle in reader.files.values():
        handle.close()
    print('DEVELOPMENT_REPLAY_PASSED', flush=True)
    OUT.mkdir(mode=0o700)
    reader = dev.LazySignals(held.ASSET / 'signals.json', max_cache_gb=0)
    guided, native = [], []
    decode = dev.scheduled_decoder(dev.SCHEDULES['late_ramp'])
    for i in range(0, len(ids), 8):
        batch = ids[i:i+8]
        values = predict(reader, batch)
        prefix, mask = model.bridge(values)
        null, null_mask = model.bridge(values, force_null=True)
        codes = decode(model.decoder, prefix, mask, null, null_mask, guidance_scale=1.)
        if i in (0, 512):
            assert torch.equal(codes, soft_prefix_cfg.generate_with_soft_prefix_cfg(
                model.decoder, prefix, mask, null, null_mask, guidance_scale=1.))
        guided.extend(dev.decode_codes(model.tk, codes))
        native.extend(model.generate(values, profile='native'))
        assert native[-len(batch):] == [archived['outputs']['matched'][j] for j in batch]
        if len(guided) % 128 == 0:
            prior.write(OUT / 'progress.json', {'rows': len(guided), 'total': len(ids), 'job_id': job})
    for handle in reader.files.values():
        handle.close()

    def conditions(values):
        return {'matched': values, **{name: [values[j] for j in donors] for name, donors in maps.items()},
                'absent': [archived['outputs']['absent'][ids[0]]] * len(ids),
                'frequency_prior': [archived['outputs']['frequency_prior'][ids[0]]] * len(ids)}

    prior.write(OUT / 'aggregate.json', {
        'status': 'COMPLETED_FIXED_SH8_LATE_GUIDANCE', 'job_id': job, 'rows': len(ids),
        'group': GROUP, 'checkpoint': cell, 'optimizer_updates': 0, 'native_exact_replay_rows': len(native),
        'new_guided_outputs': len(guided), 'development_guidance_sha256': prior.sha(dev.OUT / 'aggregate.json'),
        'native': held.summarize(conditions(native), refs), 'late_ramp': held.summarize(conditions(guided), refs),
    })


if __name__ == '__main__':
    main()
