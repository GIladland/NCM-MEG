"""Mask the frozen 66k lexical T5 slots, with exact paired baseline replay."""

import argparse
import json
import os
from pathlib import Path

import torch

import evaluate_publication_attribution_20261221 as publication
from brainncm.final_varsity_routes import LEVELS, ROUTES
from brainncm.soft_prefix_cfg import generate_with_soft_prefix_cfg
from evaluate_final_varsity_01_test_route_levels import bind_test

ROOT, PRIOR, REFERENCE = publication.ROOT, publication.PRIOR, publication.reference
STEM = ROOT / 'campaign-status/66k_no_t5_tokens_20261222'


def mask_t5(prefix, padding):
    lo, hi = ROUTES['Contextual T5']
    hidden, mask = prefix.clone(), padding.clone()
    hidden[:, lo:hi] = 0
    mask[:, lo:hi] = True
    return hidden, mask


def panel_data(name, cell, manifest, archived):
    if name == 'sherlock8':
        _, bound, path, signals, ids, refs, maps, _, whole = bind_test()
        if bound != cell:
            raise ValueError('Frozen Sherlock8 checkpoint identity changed')
        return path, signals, ids, refs, maps, whole, None
    path, ids, refs, _, _ = publication.dataset('66k_validation', cell, manifest, archived, None)
    guidance = PRIOR.read(REFERENCE.OUT / 'aggregate.json', publication.GUIDANCE_RESULT_SHA)
    if (guidance['checkpoint'] != cell or guidance['rows'] != 1026
            or guidance['schedules']['late_ramp']['guidance'] != list(REFERENCE.SCHEDULES['late_ramp'])):
        raise ValueError('Frozen development guidance identity changed')
    return (path, PRIOR.read(path), ids, refs, archived['control_maps'], None,
            guidance['schedules']['late_ramp']['levels'][-1])


def score(predictions, refs, maps):
    return {
        'matched': REFERENCE.metrics(predictions, refs),
        **{name: REFERENCE.metrics([predictions[index] for index in maps[name]], refs)
           for name in ('duration_matched', 'shuffled', 'circular')},
    }


@torch.inference_mode()
def main(name):
    job = os.environ['SLURM_JOB_ID']
    os.umask(0o077)
    output = STEM / name
    output.mkdir(mode=0o700)
    profile = PRIOR.read(ROOT / 'experiment-plans/t5_held_recordings_20261215.json', publication.CHECKPOINT_PLAN_SHA)
    cell, = [entry for entry in profile['checkpoints'] if entry['experiment'] == 'NCM-539']
    manifest, checkpoint, archived = PRIOR.bind(cell)
    if (cell['seed'], cell['epoch'], manifest['training_rows'], manifest['validation_rows']) != (84, 28, 66842, 1026):
        raise ValueError('Wrong 66k recipe')
    path, signal, ids, refs, maps, guided_texts, guided_scores = panel_data(name, cell, manifest, archived)
    if len(ids) != len(refs) or len(refs) != (1026 if name == 'validation1026' else 1220):
        raise ValueError('Unexpected paired panel population')
    asset = Path(manifest['data_root'])
    ready = PRIOR.read(asset / 'READY.json', manifest['asset_ready_sha256'])
    norm = PRIOR.read(asset / 'train/signals.json', ready['files']['train/signals.json'])
    if any(signal[key] != norm[key] for key in ('channel_means', 'channel_stds', 'sample_frequency', 'padded_samples')):
        raise ValueError('Normalization mismatch')
    vocab = PRIOR.read(asset / 'vocabulary.json', ready['files']['vocabulary.json'])['words']
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    PRIOR.configure()
    PRIOR.set_seed(cell['seed'])
    bound = publication.Models(manifest['family'], cell['seed'], ROOT, vocab, torch.device('cpu'))
    weights = torch.load(checkpoint, map_location='cpu', weights_only=False)['models']
    if PRIOR.model_hash(weights) != cell['model_state_sha256']:
        raise ValueError('Checkpoint tensors changed')
    PRIOR.load_model_state_exact(bound, weights)
    del weights
    for module in [*bound.modules, bound.vq]:
        module.eval().requires_grad_(False)
    reader = REFERENCE.LazySignals(path, max_cache_gb=0)
    own, ablated = [], []
    changes = torch.zeros(len(LEVELS), dtype=torch.int64)
    try:
        for start in range(0, len(ids), 8):
            chunk = ids[start:start + 8]
            batch = torch.stack([torch.as_tensor(reader[index], dtype=torch.float32) for index in chunk])
            lengths = [reader.rows[i]['end_sample'] - reader.rows[i]['start_sample'] for i in chunk]
            prediction = bound.predict(batch, lengths)
            context = bound.bridge(prediction)
            null = bound.bridge(prediction, force_null=True)
            original = generate_with_soft_prefix_cfg(bound.decoder, *context, *null, guidance_scale=1.)
            masked_context, masked_null = mask_t5(*context), mask_t5(*null)
            if not start:
                # A masked slot must be inert, even when its stored values change.
                changed = masked_context[0].clone()
                lo, hi = ROUTES['Contextual T5']
                changed[:, lo:hi] = 10
                control = generate_with_soft_prefix_cfg(bound.decoder, changed, masked_context[1],
                                                        *masked_null, guidance_scale=1.)
            masked = generate_with_soft_prefix_cfg(bound.decoder, *masked_context, *masked_null, guidance_scale=1.)
            if not start and not torch.equal(control, masked):
                raise ValueError('Masked T5 condition lets hidden values influence decoding')
            comparison = REFERENCE.decode_codes(bound.tk, original)
            if guided_texts is not None and comparison != guided_texts[start:start + len(chunk)]:
                raise ValueError('Archived guided held-out decoding failed exact replay')
            own.extend(comparison)
            ablated.extend(REFERENCE.decode_codes(bound.tk, masked))
            changes += torch.stack([level.sum() for level in (original != masked).split(LEVELS, dim=1)])
            if len(own) % 128 == 0 or len(own) == len(ids):
                print(f'{name}: {len(own)}/{len(ids)} replayed and ablated', flush=True)
    finally:
        for handle in reader.files.values():
            handle.close()
    baseline, effect = score(own, refs, maps), score(ablated, refs, maps)
    if guided_scores is not None:
        for key in ('matched', 'duration_matched'):
            publication.equal_metrics(baseline[key], guided_scores[key])
    report = {'status': 'COMPLETED_66K_NO_T5_TOKEN_DECODE', 'case': name, 'rows': len(refs),
              'job': job, 'checkpoint': cell, 'guidance': list(REFERENCE.SCHEDULES['late_ramp']),
              'baseline_replay': 'exact_text' if guided_texts is not None else 'exact_archived_metrics',
              'masked_slots_in_both_cfg_branches': list(range(*ROUTES['Contextual T5'])),
              'changed_code_fraction_by_level': [int(count) / (len(refs) * width)
                                                 for count, width in zip(changes, LEVELS, strict=True)],
              'changed_final_rows': sum(a != b for a, b in zip(own, ablated, strict=True)),
              'baseline': baseline, 'no_t5': effect, 'optimizer_updates': 0,
              'runner_sha256': PRIOR.sha(__file__)}
    pending = output / 'aggregate.tmp'
    pending.write_text(json.dumps(report, sort_keys=True, allow_nan=False) + '\n')
    pending.replace(output / 'aggregate.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('validation1026', 'sherlock8'))
    main(parser.parse_args().case)
