"""Measure sensitivity to signed, duration-preserving MEG window shifts."""

import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

import evaluate_meg_family_sensitivity_20261222 as original

PRIOR, ROOT, PUBLICATION = original.PRIOR, original.ROOT, original.publication
OUTPUT = ROOT / 'campaign-status/meg_window_jitter_20261222/aggregate.json'
SHIFTS = (-320, -160, -80, -40, 0, 40, 80, 160, 320)


def windows(path, rows, selected, frequency):
    templates = [rows[i] for i in selected]
    sizes = {}
    for name in {row['h5'] for row in templates}:
        with h5py.File(name, 'r') as file:
            sizes[name] = file['data'].shape[-1]
    reader = PUBLICATION.reference.LazySignals(path, max_cache_gb=0)
    try:
        for ms in SHIFTS:
            samples = ms * frequency // 1000
            if samples * 1000 != ms * frequency:
                raise ValueError('The shift is not aligned to the data clock')
            changed = []
            for row in templates:
                start, end = row['start_sample'] + samples, row['end_sample'] + samples
                if not 0 <= start < end <= sizes[row['h5']]:
                    raise ValueError('Jitter would cross the recording boundary')
                changed.append({**row, 'start_sample': start, 'end_sample': end})
            for index, row in zip(selected, changed, strict=True):
                reader.rows[index] = row
            yield ms, torch.stack([torch.as_tensor(reader[i], dtype=torch.float32) for i in selected])
    finally:
        for file in reader.files.values():
            file.close()


@torch.inference_mode()
def main():
    job = os.environ['SLURM_JOB_ID']
    os.umask(0o077)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    baseline = PRIOR.read(original.OUTPUT)
    if (baseline['status'], baseline['rows'], baseline['parent_rows']) != (
            'COMPLETED_MEG_TOKEN_FAMILY_PERTURBATION', 20, 278):
        raise ValueError('Expected the original temporal attenuation analysis')
    cell = baseline['checkpoint']
    manifest, checkpoint, archived = PRIOR.bind(cell)
    asset = Path(manifest['data_root'])
    ready = PRIOR.read(asset / 'READY.json', manifest['asset_ready_sha256'])
    vocab = PRIOR.read(asset / 'vocabulary.json', ready['files']['vocabulary.json'])['words']
    path, _, refs, donors, predictions = PUBLICATION.dataset('11k_validation', cell, manifest, archived, None)
    reader_spec = PRIOR.read(path, baseline['signal_spec_sha256'])
    selected, _ = PUBLICATION.top_rows(predictions, refs)
    identity = hashlib.sha256(json.dumps([selected, [donors[i] for i in selected]]).encode()).hexdigest()
    if identity != baseline['selection_sha256'] or reader_spec['sample_frequency'] != 250:
        raise ValueError('Original judgment panel or sample clock changed')
    rows = reader_spec['rows']
    lengths = [rows[i]['end_sample'] - rows[i]['start_sample'] for i in selected]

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

    features = {}
    native_text = []
    for ms, signal in windows(path, rows, selected, 250):
        if any(torch.count_nonzero(row[:, n:]) for row, n in zip(signal, lengths, strict=True)):
            raise ValueError('Shift changed the original zero-padding convention')
        output = []
        for start in range(0, len(signal), 8):
            end = min(start + 8, len(signal))
            prefix, mask = model.bridge(model.predict(signal[start:end], lengths[start:end]))
            output.append(prefix)
            if ms == 0:
                codes = original.generate_with_soft_prefix(model.decoder, prefix, mask)
                native_text.extend(PUBLICATION.reference.decode_codes(model.tk, codes))
        features[ms] = torch.cat(output)
        print(f'Encoded all 20 validation crops at {ms:+} ms', flush=True)
    if native_text != [predictions[i] for i in selected]:
        raise ValueError('The zero-offset archived text did not replay exactly')

    records = []
    for shift in SHIFTS:
        for family in original.FAMILIES:
            difference = original.distance(features[0], features[shift], family)
            records.append({'shift_ms': shift, 'family': family, 'mean_distance_x100': float(np.mean(difference)),
                            'median_distance_x100': float(np.median(difference))})
    OUTPUT.parent.mkdir(mode=0o700, exist_ok=True)
    temporary = OUTPUT.with_suffix('.tmp')
    temporary.write_text(json.dumps({
        'status': 'COMPLETED_MEG_WINDOW_JITTER', 'job_id': job, 'checkpoint': cell,
        'rows': len(selected), 'selection_sha256': identity, 'exact_native_text_replay': True,
        'duration_and_padding_preserved': True, 'normalized_reader_reused': True,
        'result': records,
    }, indent=2, allow_nan=False) + '\n')
    temporary.replace(OUTPUT)


if __name__ == '__main__':
    main()
