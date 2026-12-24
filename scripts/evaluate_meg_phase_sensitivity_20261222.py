"""Measure shared Fourier phase sensitivity on the original top-20 validation panel."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

import evaluate_meg_family_sensitivity_20261222 as original
import evaluate_meg_window_jitter_20261222 as jitter
from brainncm.meg_property_perturbations import perturb

PRIOR, ROOT, PUBLICATION = original.PRIOR, original.ROOT, original.publication
OUTPUT = ROOT / 'campaign-status/meg_phase_sensitivity_20261222/aggregate.json'
SEEDS = tuple(range(101, 109))
DOSES = (1 / 3, 2 / 3, 1.0)
GRADED_OUTPUT = OUTPUT.with_name('graded_aggregate.json')


def phase_batches(signal, lengths, selected, doses):
    rows = signal.numpy()
    roundtrip = rows.copy()
    spectra = []
    for index, (row, length) in enumerate(zip(rows, lengths, strict=True)):
        if np.any(row[:, length:]):
            raise ValueError('Original padding contains nonzero samples')
        spectrum = np.fft.rfft(row[:, :length].astype(np.float64), axis=-1)
        spectra.append(spectrum)
        roundtrip[index, :, :length] = np.fft.irfft(spectrum, n=length, axis=-1)
    yield 0.0, None, torch.from_numpy(roundtrip)
    for dose in doses:
        for seed in SEEDS:
            altered = []
            for row, length, row_id, spectrum in zip(rows, lengths, selected, spectra, strict=True):
                generator = np.random.default_rng(np.random.SeedSequence([seed, row_id]))
                angles = generator.uniform(-np.pi, np.pi, size=spectrum.shape[-1]) * dose
                angles[0] = 0
                if length % 2 == 0:
                    angles[-1] = 0
                # One rotation per frequency, shared by every sensor channel.
                target = spectrum * np.exp(1j * angles)
                if dose == 1.0:
                    changed = perturb(row, length, 'phase_common', seed, row_id)
                else:
                    changed = row.copy()
                    changed[:, :length] = np.fft.irfft(target, n=length, axis=-1)
                if np.any(changed[:, length:]):
                    raise ValueError('Phase perturbation changed padding')
                new = np.fft.rfft(changed[:, :length].astype(np.float64), axis=-1)
                error = np.linalg.norm(new - target, axis=-1)
                if np.any(error > 1e-6 * np.maximum(np.linalg.norm(spectrum, axis=-1), 1e-12)):
                    raise ValueError('Shared phase rotation failed Fourier verification')
                altered.append(changed)
            yield dose, seed, torch.from_numpy(np.stack(altered))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graded', action='store_true')
    graded = parser.parse_args().graded
    output = GRADED_OUTPUT if graded else OUTPUT
    doses = DOSES if graded else (1.0,)
    job = os.environ['SLURM_JOB_ID']
    os.umask(0o077)
    if output.exists():
        raise FileExistsError(output)
    baseline, shifted = PRIOR.read(original.OUTPUT), PRIOR.read(jitter.OUTPUT)
    if (baseline['status'], shifted['status'], baseline['rows'], shifted['rows'],
            shifted['exact_native_text_replay'], shifted['duration_and_padding_preserved']) != (
            'COMPLETED_MEG_TOKEN_FAMILY_PERTURBATION', 'COMPLETED_MEG_WINDOW_JITTER', 20, 20, True, True):
        raise ValueError('Expected completed 20-row signal and shift results')
    cell = baseline['checkpoint']
    manifest, checkpoint, archived = PRIOR.bind(cell)
    asset = Path(manifest['data_root'])
    ready = PRIOR.read(asset / 'READY.json', manifest['asset_ready_sha256'])
    vocab = PRIOR.read(asset / 'vocabulary.json', ready['files']['vocabulary.json'])['words']
    path, _, refs, donors, predictions = PUBLICATION.dataset('11k_validation', cell, manifest, archived, None)
    spec = PRIOR.read(path, baseline['signal_spec_sha256'])
    selected, _ = PUBLICATION.top_rows(predictions, refs)
    selection = hashlib.sha256(json.dumps([selected, [donors[i] for i in selected]]).encode()).hexdigest()
    if (len(selected) != 20 or selection != baseline['selection_sha256']
            or selection != shifted['selection_sha256'] or shifted['checkpoint'] != cell
            or spec['sample_frequency'] != 250):
        raise ValueError('Phase conditions must share the frozen signal and shift panel')
    rows = [spec['rows'][i] for i in selected]
    lengths = [row['end_sample'] - row['start_sample'] for row in rows]
    reader = PUBLICATION.reference.LazySignals(path, max_cache_gb=0)
    try:
        signal = torch.stack([torch.as_tensor(reader[i], dtype=torch.float32) for i in selected])
    finally:
        for handle in reader.files.values():
            handle.close()

    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    PRIOR.configure()
    PRIOR.set_seed(cell['seed'])
    model = PUBLICATION.Models(manifest['family'], cell['seed'], ROOT, vocab, torch.device('cpu'))
    weights = torch.load(checkpoint, map_location='cpu', weights_only=False)['models']
    if PRIOR.model_hash(weights) != cell['model_state_sha256']:
        raise ValueError('Checkpoint weights changed')
    PRIOR.load_model_state_exact(model, weights)
    del weights
    for module in [*model.modules, model.vq]:
        module.eval().requires_grad_(False)

    def encode(batch, decode=False):
        features, texts = [], []
        for start in range(0, len(batch), 8):
            end = min(start + 8, len(batch))
            prefix, mask = model.bridge(model.predict(batch[start:end], lengths[start:end]))
            features.append(prefix)
            if decode:
                codes = original.generate_with_soft_prefix(model.decoder, prefix, mask)
                texts.extend(PUBLICATION.reference.decode_codes(model.tk, codes))
        return torch.cat(features), texts

    native, replay = encode(signal, decode=True)
    if replay != [predictions[i] for i in selected]:
        raise ValueError('Exact native text did not replay')
    records = []
    for dose, seed, batch in phase_batches(signal, lengths, selected, doses):
        changed, _ = encode(batch)
        for family in original.FAMILIES:
            distance = original.distance(native, changed, family)
            if seed is None and np.max(distance) > 1e-8:
                raise ValueError('The unmodified Fourier round trip changed token embeddings')
            if not np.isfinite(distance).all():
                raise ValueError('Non-finite token displacement')
            records.append({'seed': seed, 'family': family, 'strength': dose,
                            'mean_distance_x100': float(np.mean(distance))})
        print(f'Encoded all 20 crops at phase strength {dose:.3f}, draw {seed}', flush=True)
    if graded:
        prior = PRIOR.read(OUTPUT)
        if (prior['selection_sha256'], prior['checkpoint'], tuple(prior['seeds'])) != (selection, cell, SEEDS):
            raise ValueError('Prior full-strength comparison is from a different panel')
        expected = {(row['seed'], row['family']): row['mean_distance_x100'] for row in prior['phase']}
        for row in records:
            if row['strength'] in (0.0, 1.0) and not np.isclose(
                    row['mean_distance_x100'], expected[row['seed'], row['family']], rtol=0, atol=1e-8):
                raise ValueError('Round-trip or full phase results did not reproduce')
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps({
        'status': 'COMPLETED_MEG_PHASE_DOSE' if graded else 'COMPLETED_MEG_PHASE_SENSITIVITY', 'job_id': job, 'checkpoint': cell,
        'rows': len(selected), 'selection_sha256': selection, 'native_text_replayed': True,
        'fourier_roundtrip_verified': True, 'shared_phase_verified': True, 'seeds': SEEDS,
        'phase': records, 'strengths': doses, 'exact_endpoint_replay': graded,
    }, indent=2, allow_nan=False) + '\n')
    temporary.replace(output)


if __name__ == '__main__':
    main()
