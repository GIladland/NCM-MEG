"""Measure token-family responses to perturbations of the frozen validation MEG."""

import hashlib
import json
import os
from pathlib import Path

import h5py
from mne.channels import read_layout
import numpy as np
import torch

import evaluate_publication_attribution_20261221 as publication
from brainncm.final_varsity_routes import ROUTES
from brainncm.soft_prefix import generate_with_soft_prefix

ROOT = publication.ROOT
PRIOR = publication.PRIOR
OUTPUT = ROOT / 'campaign-status/meg_family_sensitivity_20261222/aggregate.json'
BANDS = ((4, 8), (8, 13), (13, 30), (30, 45))
TIME_WINDOWS = ('Early', 'Middle', 'Late')
QUADRANTS = ('Upper left', 'Upper right', 'Lower left', 'Lower right')
FAMILIES = tuple(route for route in ROUTES if route != 'Joint')


def sensor_layout(rows):
    layouts = []
    for name in sorted({row['h5'] for row in rows}):
        with h5py.File(name, 'r') as source:
            layouts.append(source.attrs['channel_names'].replace(',', ' ').split())
    names = layouts[0]
    if len(names) != 306 or len(set(names)) != 306 or any(other != names for other in layouts):
        raise ValueError('Sensor channel names or ordering differ across validation recordings')
    layout = read_layout('Vectorview-mag')
    xy = {name.replace(' ', '')[:-1]: (position[:2] + position[2:] / 2).tolist()
          for name, position in zip(layout.names, layout.pos, strict=True)}
    sites = sorted({name[:-1] for name in names})
    if len(sites) != 102 or set(xy) != set(sites):
        raise ValueError('Standard layout does not match the exact recorded sensor IDs')
    indices = {site: [names.index(site + suffix) for suffix in ('1', '2', '3')] for site in sites}
    by_x = sorted(sites, key=lambda site: (xy[site][0], site))
    left, right = [sorted(side, key=lambda site: (xy[site][1], site)) for side in (by_x[:51], by_x[51:])]
    groups = (left[25:], right[25:], left[:25], right[:25])
    if set(sum(groups, [])) != set(sites):
        raise ValueError('Location groups must partition the helmet layout')
    geometry = [{'name': site, 'x': xy[site][0], 'y': xy[site][1], 'group': label}
                for label, subset in zip(QUADRANTS, groups, strict=True) for site in subset]
    geometry.sort(key=lambda site: site['name'])
    generator = np.random.default_rng(20261222)

    def channels(subset):
        return [channel for site in subset for channel in indices[site]]

    controls = []
    for subset in groups:
        # Randomly redistribute the same number of complete triplets over the helmet.
        controls.append([channels(generator.choice(sites, size=len(subset), replace=False))
                         for _ in range(4)])
    channel_hash = hashlib.sha256(json.dumps(names).encode()).hexdigest()
    return geometry, [channels(subset) for subset in groups], controls, channel_hash


def gain_control(original, changed):
    power = np.sum(original ** 2, axis=-1, keepdims=True)
    target = np.sum(changed ** 2, axis=-1, keepdims=True)
    gain = np.sqrt(np.divide(target, power, out=np.zeros_like(power), where=power > 0))
    if np.any(gain > 1.000001):
        raise ValueError('Perturbation increased within-channel AC energy')
    return original * gain


def altered_crop(crop, condition, n, groups, controls):
    scope, index = condition
    if scope == 'Location':
        options = [groups[index], *controls[index]]
        return [np.where(np.isin(np.arange(len(crop)), choice)[:, None], 0, crop) for choice in options]
    if scope == 'Spectral':
        low, high = BANDS[index]
        freq = np.fft.rfftfreq(n, 1 / 250)
        spectrum = np.fft.rfft(crop, axis=-1)
        selected = (freq >= low) & (freq < high)
        if not selected.any():
            raise ValueError('No frequency bins in nominated band')
        spectrum[:, selected] = 0
        changed = np.fft.irfft(spectrum, n=n, axis=-1)
    else:
        start, stop = index * n // 3, (index + 1) * n // 3
        weights = np.ones(n)
        weights[start:stop] = 0
        edge = min(13, (stop - start) // 4)
        ramp = .5 * (1 + np.cos(np.pi * np.arange(1, edge + 1) / (edge + 1)))
        if start:
            weights[start:start + edge] = ramp
        if stop < n:
            weights[stop - edge:stop] = ramp[::-1]
        changed = crop * weights
        changed -= changed.mean(axis=-1, keepdims=True)
    return [changed, gain_control(crop, changed)]


def signals_for(original, lengths, condition, groups, controls):
    batches = []
    for row, n in zip(original.numpy(), lengths, strict=True):
        valid = row[:, :n].astype(np.float64)
        mean = valid.mean(axis=-1, keepdims=True)
        values = altered_crop(valid - mean, condition, n, groups, controls)
        padded = np.zeros((len(values), *row.shape), dtype=np.float32)
        padded[:, :, :n] = np.asarray(values) + mean
        batches.append(padded)
    return torch.from_numpy(np.stack(batches, axis=1))


def distance(native, perturbed, route):
    lo, hi = ROUTES[route]
    value = 1 - torch.nn.functional.cosine_similarity(
        native[:, lo:hi].double(), perturbed[:, lo:hi].double(), dim=-1)
    return value.clamp_min(0).mean(dim=-1).cpu().numpy() * 100


@torch.inference_mode()
def main():
    job = os.environ['SLURM_JOB_ID']
    os.umask(0o077)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    spec = PRIOR.read(ROOT / 'experiment-plans/t5_held_recordings_20261215.json', publication.CHECKPOINT_PLAN_SHA)
    cell, = [row for row in spec['checkpoints'] if row['experiment'] == 'NCM-526']
    manifest, checkpoint, archived = PRIOR.bind(cell)
    asset = Path(manifest['data_root'])
    ready = PRIOR.read(asset / 'READY.json', manifest['asset_ready_sha256'])
    vocab = PRIOR.read(asset / 'vocabulary.json', ready['files']['vocabulary.json'])['words']
    signal_path = asset / 'validation/signals.json'
    definition = PRIOR.read(signal_path, ready['files']['validation/signals.json'])
    path, _, refs, donors, predictions = publication.dataset('11k_validation', cell, manifest, archived, None)
    selected, _ = publication.top_rows(predictions, refs)
    selection = hashlib.sha256(json.dumps([selected, [donors[i] for i in selected]]).encode()).hexdigest()
    if (path != signal_path or definition['sample_frequency'] != 250 or len(selected) != 20
            or selection != '586ab21ce519307162948fe1ee2b7e39fbca22de5461c79a938374b10dcce4d7'):
        raise ValueError('Selection differs from the original 11k top-20 heatmap')
    rows = [definition['rows'][i] for i in selected]
    geometry, groups, controls, channel_hash = sensor_layout(definition['rows'])
    lengths = [row['end_sample'] - row['start_sample'] for row in rows]
    reader = publication.reference.LazySignals(path, max_cache_gb=0)
    try:
        original = torch.stack([torch.as_tensor(reader[i], dtype=torch.float32) for i in selected])
    finally:
        for handle in reader.files.values():
            handle.close()
    if any(n < 250 or torch.count_nonzero(row[:, n:]) for row, n in zip(original, lengths, strict=True)):
        raise ValueError('Expected full-length valid windows with unchanged zero padding')

    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    PRIOR.configure()
    PRIOR.set_seed(cell['seed'])
    device = torch.device('cpu')
    model = publication.Models(manifest['family'], cell['seed'], ROOT, vocab, device)
    weights = torch.load(checkpoint, map_location='cpu', weights_only=False)['models']
    if PRIOR.model_hash(weights) != cell['model_state_sha256']:
        raise ValueError('Checkpoint tensors changed')
    PRIOR.load_model_state_exact(model, weights)
    del weights
    for module in [*model.modules, model.vq]:
        module.eval().requires_grad_(False)

    def prefix(batch, decode=False):
        stages, texts = [], []
        for start in range(0, len(batch), 8):
            end = min(start + 8, len(batch))
            features, mask = model.bridge(model.predict(batch[start:end], lengths[start:end]))
            stages.append(features)
            if decode:
                codes = generate_with_soft_prefix(model.decoder, features, mask)
                texts.extend(publication.reference.decode_codes(model.tk, codes))
        return torch.cat(stages), texts

    native, replay = prefix(original, decode=True)
    if replay != [predictions[i] for i in selected]:
        raise ValueError('Exact archived text replay failed')
    repeated, _ = prefix(original)
    if not torch.equal(native, repeated):
        raise ValueError('Native token no-op is not exact')
    print('Exact replay for 20 rows and an exact native token no-op', flush=True)
    records = []
    conditions = {
        'Spectral': [f'{lo}–{hi} Hz' for lo, hi in BANDS],
        'Timing': TIME_WINDOWS,
        'Location': QUADRANTS,
    }
    for scope, labels in conditions.items():
        for index, label in enumerate(labels):
            data = signals_for(original, lengths, (scope, index), groups, controls)
            prefixes = [prefix(batch)[0] for batch in data]
            for route in FAMILIES:
                effects = [distance(native, value, route) for value in prefixes]
                control = np.mean(effects[1:], axis=0)
                records.append({'scope': scope, 'perturbation': label, 'family': route,
                                'perturbed': float(np.mean(effects[0])), 'control': float(np.mean(control)),
                                'paired_difference': float(np.mean(effects[0] - control))})
            print(f'Completed {scope} {label}', flush=True)
    report = {'status': 'COMPLETED_MEG_TOKEN_FAMILY_PERTURBATION', 'checkpoint': cell,
              'job': job, 'rows': len(selected), 'parent_rows': len(refs),
              'recordings': len({row['group'] for row in rows}), 'selection_sha256': selection,
              'signal_spec_sha256': PRIOR.sha(signal_path), 'ordered_channels_sha256': channel_hash, 'runner_sha256': PRIOR.sha(__file__),
              'native_text_replayed': True, 'exact_token_noop': True, 'sensor_layout': geometry,
              'sites_per_group': {label: len(group) // 3 for label, group in zip(QUADRANTS, groups)},
              'results': records}
    OUTPUT.parent.mkdir(exist_ok=True, mode=0o700)
    submit = OUTPUT.with_suffix('.tmp')
    submit.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    submit.replace(OUTPUT)


if __name__ == '__main__':
    main()
