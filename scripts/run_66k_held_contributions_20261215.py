"""Frozen 66k prefix substitutions on the 345-row retrospective panel."""

from collections import Counter
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

import evaluate_t5_held_recordings_20261215 as prior
import numpy as np
import torch

from brainmosaic_sherlock_chunks import LazySignals
from brainncm.ada8_t5seq12_temp16_20261205 import Models
from brainncm.content_words_relational_v2 import content_overlap_metrics, content_tokens
from brainncm.generation_diagnostics import secondary_metrics
from brainncm.o768_hierarchy_20261120 import kernel, prefix_schedule
from brainncm.principled_runtime import LEVELS
from brainncm.soft_prefix import generate_with_soft_prefix
from render_66k_held_contributions_20261215 import render
from run_new_contender_contributions_20261211 import swap
from train_capacity import decode_codes

OUT = prior.ROOT / 'campaign-status/66k_held_contributions_20261215'
ROUTES = {'ADA': (0, 8), 'Contextual T5': (8, 20), 'Temporal': (20, 36), 'Joint': (0, 36)}
BATCH = 8


def status(phase, **details):
    prior.write(OUT / 'progress.json', {'phase': phase, 'job_id': os.environ['SLURM_JOB_ID'],
                                       'utc': datetime.now(timezone.utc).isoformat(), **details})
    print(phase, details, flush=True)


def encode(model, path, indices=None):
    reader = LazySignals(path, max_cache_gb=0)
    if indices is None:
        indices = range(len(reader))
    prefixes, masks = [], []
    try:
        for start in range(0, len(indices), BATCH):
            ids = indices[start:start+BATCH]
            signals = torch.stack([torch.as_tensor(reader[i], dtype=torch.float32) for i in ids])
            lengths = [reader.rows[i]['end_sample'] - reader.rows[i]['start_sample'] for i in ids]
            prefix, mask = model.bridge(model.predict(signals, lengths))
            prior.require(bool((~mask).sum(1).eq(36).all()), 'Unexpected active prefix width')
            prefixes.append(prefix.cpu())
            masks.append(mask.cpu())
    finally:
        for handle in reader.files.values():
            handle.close()
    return torch.cat(prefixes), torch.cat(masks)


def lexical(texts, refs):
    content = content_overlap_metrics(texts, refs)
    summary = secondary_metrics({'generation': texts}, refs)['generation']
    return {'content_f1': content['f1'], 'all_word_f1': summary['all_word_macro_f1'],
            'wer': summary['wer'],
            'content_hit_tokens': sum(sum(r['overlap_counts'].values()) for r in content['per_sample']),
            'content_hit_rows': sum(bool(r['overlap_counts']) for r in content['per_sample'])}


def recover(texts, refs, tokenize):
    return [Counter(tokenize(generation)) & Counter(tokenize(reference))
            for generation, reference in zip(texts, refs)]


def transitions(before, after):
    return {'lost': sum(sum((a - b).values()) for a, b in zip(before, after)),
            'gained': sum(sum((b - a).values()) for a, b in zip(before, after))}


def training_proof(model, fn, prefixes, masks, device):
    # Four batches of training rows, with no labels used by the model.
    for start in range(0, len(prefixes), BATCH):
        prefix = prefixes[start:start+BATCH].to(device)
        mask = masks[start:start+BATCH].to(device)
        baseline = generate_with_soft_prefix(model.decoder, prefix, mask)
        scheduled, _ = fn(model.decoder, prefix_schedule(prefix, prefix), mask)
        prior.require(torch.equal(baseline, scheduled), 'Scheduled kernel differs from native')
        donor = prefix.roll(1, 0)
        for route in ROUTES:
            changed = swap(prefix, donor, ROUTES, route)
            if route == 'Joint':
                prior.require(torch.equal(changed, donor), 'Joint prefix differs from donor')
        for level in range(len(LEVELS)):
            noop, _ = fn(model.decoder, prefix_schedule(prefix, prefix, level), mask)
            prior.require(torch.equal(noop, baseline), 'Same-prefix intervention changed codes')
        late, _ = fn(model.decoder, prefix_schedule(prefix, donor, 8), mask)
        earlier = sum(LEVELS[:-1])
        prior.require(torch.equal(late[:, :earlier], baseline[:, :earlier]),
                      'Late intervention changed earlier codes')


def score_groups(texts, refs, groups):
    result = {'pooled': lexical(texts, refs)}
    for group in sorted(set(groups)):
        ids = [i for i, key in enumerate(groups) if group == key]
        result[group] = lexical([texts[i] for i in ids], [refs[i] for i in ids])
    return result


@torch.inference_mode()
def run(lock, lock_sha):
    from brainncm.ncm_t5_failure_metrics_20261203 import words

    cell = lock['checkpoint']
    manifest, checkpoint, dev_panel = prior.bind(cell)
    prior.require(cell['experiment'] == 'NCM-539' and cell['epoch'] == 28, 'Incorrect frozen checkpoint')
    original = prior.read(prior.ROOT / 'experiment-plans/t5_held_recordings_20261215.json',
                          lock['held_evaluation_registration_sha256'])
    panel = prior.read(prior.OUT / 'NCM-539_private_panel.json', lock['held_panel_sha256'])
    signals_path = prior.OUT / 'NCM-539_signals.json'
    signals = prior.read(signals_path, lock['held_signals_sha256'])
    rows = prior.held_rows(original)
    refs, groups = [row['sentence'] for row in rows], [row['group'] for row in rows]
    prior.require(panel['cell'] == cell and panel['rows'] == len(rows) == 345
                  and panel['targets'] == refs and panel['groups'] == groups,
                  'Held reference or checkpoint binding differs')
    for a, b in zip(signals['rows'], rows, strict=True):
        prior.require(all(a[k] == b[k] for k in ('group', 'h5', 'start_sample', 'end_sample')),
                      'Held crop order or coordinates changed')
    archived = panel['outputs']['matched']
    donor = panel['control_maps']['shuffled']
    prior.require(sorted(donor) == list(range(345)) and
                  all(i != j and groups[i] == groups[j] for i, j in enumerate(donor)) and
                  [archived[j] for j in donor] == panel['outputs']['shuffled'],
                  'Donor assignment differs from earlier held-out evaluation')

    asset = Path(manifest['data_root'])
    ready = prior.read(asset / 'READY.json', manifest['asset_ready_sha256'])
    train = prior.read(asset / 'train/signals.json', ready['files']['train/signals.json'])
    prior.require(all(signals[k] == train[k] for k in ('channel_means','channel_stds',
                                                       'sample_frequency','padded_samples')),
                  'Holdout normalizer is not the frozen training normalizer')
    prior.require(torch.cuda.is_available() and 'L40S' in torch.cuda.get_device_name(),
                  'An ARC L40S allocation is required')
    device = torch.device('cuda')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(48)
    prior.configure()
    prior.set_seed(cell['seed'])
    vocab = prior.read(asset / 'vocabulary.json', ready['files']['vocabulary.json'])['words']
    model = Models(manifest['family'], cell['seed'], prior.ROOT, vocab, device)
    states = torch.load(checkpoint, map_location='cpu', weights_only=False)['models']
    prior.require(prior.model_hash(states) == cell['model_state_sha256'], 'Frozen weights changed')
    prior.load_model_state_exact(model, states)
    del states
    for module in model.modules + [model.vq]:
        module.eval().requires_grad_(False)
    fn, kernel_sha = kernel()

    status('TRAINING32_KERNEL_PROOF')
    probes = asset / 'capacity32_indices.npy'
    prior.require(prior.sha(probes) == ready['files']['capacity32_indices.npy'],
                  'Training proof rows changed')
    train_ids = np.load(probes, allow_pickle=False).tolist()
    prior.require(len(train_ids) == 32 and len(set(train_ids)) == 32, 'Unexpected training probe')
    training_proof(model, fn, *encode(model, asset / 'train/signals.json', train_ids), device)
    dev = asset / 'validation/signals.json'
    prior.require(prior.sha(dev) == ready['files']['validation/signals.json'], 'Development input changed')
    for start in (0, cell['replay_second_start']):
        prefix, mask = encode(model, dev, range(start, start + BATCH))
        native_codes = generate_with_soft_prefix(model.decoder, prefix.to(device), mask.to(device))
        prior.require(decode_codes(model.tk, native_codes) == dev_panel['outputs']['matched'][start:start+BATCH],
                      'GPU failed frozen development replay')

    status('HELD_OUT_BASELINE_REPLAY')
    prefixes, masks = encode(model, signals_path)
    baseline_codes, matched = [], []
    for start in range(0, len(prefixes), BATCH):
        prefix, mask = prefixes[start:start+BATCH].to(device), masks[start:start+BATCH].to(device)
        codes, _ = fn(model.decoder, prefix_schedule(prefix, prefix), mask)
        prior.require(torch.equal(codes, generate_with_soft_prefix(model.decoder, prefix, mask)),
                      'GPU native and scheduled held-out code mismatch')
        baseline_codes.append(codes.cpu())
        matched.extend(decode_codes(model.tk, codes))
    baseline_codes = torch.cat(baseline_codes)
    prior.require(matched == archived, 'GPU does not exactly replay all 345 archived held-out strings')
    baseline = score_groups(matched, refs, groups)
    baseline_content = recover(matched, refs, content_tokens)
    baseline_words = recover(matched, refs, words)
    result = {'status': 'ANALYSIS_RUNNING', 'job_id': os.environ['SLURM_JOB_ID'], 'rows': len(rows),
              'groups': dict(Counter(groups)), 'checkpoint': cell, 'protocol_sha256': lock_sha,
              'kernel_sha256': kernel_sha, 'baseline': baseline, 'exact_archived_replay_rows': 345,
              'optimizer_updates': 0, 'route_token_counts': {r: b-a for r, (a,b) in ROUTES.items()},
              'interventions': []}
    scenarios = [(route, None) for route in ROUTES] + [
        (route, level) for route in ROUTES for level in range(len(LEVELS))]
    for route, level in scenarios:
        status('ROUTE_INTERVENTION', route=route, level=None if level is None else level + 1,
               completed=len(result['interventions']), total=len(scenarios))
        outputs, code_batches = [], []
        for start in range(0, len(prefixes), BATCH):
            end = min(start + BATCH, len(prefixes))
            prefix, mask = prefixes[start:end].to(device), masks[start:end].to(device)
            changed = swap(prefix, prefixes[donor[start:end]].to(device), ROUTES, route)
            codes, _ = fn(model.decoder, prefix_schedule(prefix, changed, level), mask)
            if level is not None:
                earlier = sum(LEVELS[:level])
                prior.require(torch.equal(codes[:, :earlier].cpu(), baseline_codes[start:end, :earlier]),
                              'Intervening at one level changed earlier codes')
            outputs.extend(decode_codes(model.tk, codes))
            code_batches.append(codes.cpu())
        if route == 'Joint' and level is None:
            prior.require(outputs == panel['outputs']['shuffled'], 'Joint swap differs from frozen shuffled control')
        changed_codes = torch.cat(code_batches) != baseline_codes
        after_words = recover(outputs, refs, words)
        after_content = recover(outputs, refs, content_tokens)
        result['interventions'].append({
            'route': route, 'level': None if level is None else level + 1,
            'generations_changed': sum(a != b for a, b in zip(matched, outputs)),
            'code_fraction_changed': float(changed_codes.float().mean()),
            'code_fraction_changed_by_level': [float(t.float().mean()) for t in changed_codes.split(LEVELS, dim=1)],
            'metrics': score_groups(outputs, refs, groups),
            'content_hits': transitions(baseline_content, after_content),
            'all_word_hits': transitions(baseline_words, after_words),
        })
        prior.write(OUT / 'aggregate.json', result)
        if len(result['interventions']) == len(ROUTES):
            render(result, OUT / 'whole_route_preview.png')
    state = {name: getattr(model, name).state_dict() for name in ('encoder','bridge','decoder')}
    prior.require(prior.model_hash(state) == cell['model_state_sha256'], 'Frozen parameters changed')
    result['status'] = 'COMPLETED_66K_HELD_CONTRIBUTIONS'
    render(result, OUT / 'contributions.png')
    render(result, OUT / 'contributions.svg')
    result['plot_sha256'] = {name: prior.sha(OUT / name) for name in ('contributions.png', 'contributions.svg')}
    prior.write(OUT / 'aggregate.json', result)
    status('COMPLETED', interventions=len(scenarios))


def main():
    registration = Path(sys.argv[1])
    lock = prior.read(registration, sys.argv[2])
    admission = prior.read(OUT / 'submission.json')
    prior.require(admission['job_id'] == os.environ['SLURM_JOB_ID']
                  and admission['protocol_sha256'] == sys.argv[2], 'Job admission mismatch')
    for name, sha in lock['source_sha256'].items():
        prior.require(prior.sha(prior.ROOT / name) == sha, f'Frozen analysis source changed: {name}')
    prior.require(not (OUT / 'progress.json').exists(), 'Preserve the original diagnostic attempt')
    os.umask(0o077)
    try:
        run(lock, sys.argv[2])
    except Exception as error:
        status('FAILED', error_type=type(error).__name__)
        raise


if __name__ == '__main__':
    main()
