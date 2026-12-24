"""Frozen CPU free-generation controls on already evaluated MEG holdouts."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / 'campaign-status'
OUT = STATUS / 'held_meg_controls_cpu_20261220'
CELLS = ('libri_e28', 'libri_e36', 'armeni_003')

# Read the headline comparison first, then run the remaining seeds and controls.
FIRST = [('standard', 17), ('statmatched', 17), ('channel_shuffle', 101),
         ('time_shift', 101), ('phase_randomized', 101), ('phase_common', 101),
         ('remove_beta', 49), ('energy_beta', 49)]


def registered_conditions():
    from brainncm.meg_property_perturbations import conditions
    from brainncm.ncm513_e40_exact_noise_20261206 import SEEDS

    return list(dict.fromkeys(FIRST + [(kind, seed) for seed in SEEDS
                                      for kind in ('standard', 'statmatched')]
                              + [(name, seed) for name, seed in conditions() if name != 'intact']))


def save(path, payload):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(payload, allow_nan=False, indent=2) + '\n')
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def inputs_for(cell):
    protocol = ROOT / 'experiment-plans'
    if cell == 'armeni_003':
        return [STATUS/'armeni_loso_ncm_held003_evaluation_20261216'/name for name in
                ('aggregate.json', 'ncm_private_panel.json', 'start.json')]
    folder = STATUS / ('t5_held_recordings_20261215' if cell == 'libri_e28' else '66k_e36_held_20261216')
    return [protocol/'66k_held_contributions_20261215.json', protocol/'t5_held_recordings_20261215.json',
            folder/'NCM-539_private_panel.json', folder/'NCM-539_signals.json', folder/'aggregate.json']


@contextmanager
def libribrain(cell):
    import numpy as np
    import torch
    import evaluate_t5_held_recordings_20261215 as prior
    from brainmosaic_sherlock_chunks import LazySignals

    registration, protocol, panel_path, signal_path, summary_path = inputs_for(cell)
    lock = read(registration)
    source = prior.read(protocol, lock['held_evaluation_registration_sha256'])
    panel = read(panel_path)
    expected = lock['checkpoint'] if cell == 'libri_e28' else read(summary_path)['checkpoint']
    assert panel['cell'] == expected and expected['epoch'] == (28 if cell == 'libri_e28' else 36)
    if cell == 'libri_e28':
        assert prior.sha(panel_path) == lock['held_panel_sha256']
        assert prior.sha(signal_path) == lock['held_signals_sha256']
    manifest, checkpoint, _ = prior.bind(expected)
    rows = prior.held_rows(source)
    groups = [row['group'] for row in rows]
    refs = [row['sentence'] for row in rows]
    assert panel['targets'] == refs and panel['groups'] == groups and len(rows) == panel['rows'] == 345
    asset = Path(manifest['data_root'])
    ready = prior.read(asset/'READY.json', manifest['asset_ready_sha256'])
    train = prior.read(asset/'train/signals.json', ready['files']['train/signals.json'])
    vocab = prior.read(asset/'vocabulary.json', ready['files']['vocabulary.json'])['words']
    reader = LazySignals(signal_path, max_cache_gb=.6)
    try:
        assert all(reader.manifest[k] == train[k] for k in
                   ('channel_means', 'channel_stds', 'sample_frequency', 'padded_samples'))
        assert reader.manifest['sample_frequency'] == 250 and len(reader.rows) == len(rows)
        assert all(all(a[k] == b[k] for k in ('group', 'h5', 'start_sample', 'end_sample'))
                   for a, b in zip(reader.rows, rows, strict=True))
        lengths = [r['end_sample'] - r['start_sample'] for r in rows]
        prior.set_seed(expected['seed'])
        model = prior.namespace('ada8_t5seq12_temp16')['Models'](
            manifest['family'], expected['seed'], ROOT, vocab, torch.device('cpu'))
        load_models(model, checkpoint, expected['model_state_sha256'])
        routes = {'contextual_semantic': (0, 8), 'lexical_semantic': (8, 20), 'temporal': (20, 36)}
        yield model, model.predict, lambda i: np.asarray(reader[i], dtype=np.float32), lengths, panel, routes
    finally:
        for handle in reader.files.values():
            handle.close()


@contextmanager
def armeni():
    import numpy as np
    import torch
    import evaluate_armeni_ncm_held003_20261216 as original
    import prepare_armeni_loso_source_cache_20261213_v3 as loader
    from brainncm.content_words_relational_v2 import content_tokens

    scope = original.bind()
    (manifest, checkpoint, identity), = scope['frozen_cells']()
    binding = original.shared.resume.binding
    binding.bind()
    summary_path, panel_path, start_path = inputs_for('armeni_003')
    summary = read(summary_path)
    previous = read(panel_path)
    panel = previous['panel']
    start = read(start_path)
    assert (summary['status'], summary['subject'], summary['session'], summary['rows']) == (
        'COMPLETED_ARMENI_NCM_HELD003', '003', '009', 312)
    assert summary['session010_opened'] is False and summary['optimizer_updates'] == 0
    assert start['checkpoints'] == [identity]
    folds = loader.read(loader.FOLDS, binding.proof.FOLD_SHA)
    fold, = [x for x in folds['folds'] if x['held_subject'] == '003']
    assert fold['held_subject_evaluation_session'] == '009'
    ledger = loader.read(loader.LEDGER, folds['row_ledger_sha256'])
    normalizer = loader.read(loader.MOMENTS/'held_003_normalizer.json', binding.proof.NORM_SHA)
    assert tuple(normalizer['source_subjects']) == ('001', '002') and normalizer['fitting_role'] == 'training'
    source = loader.indexed_rows(fold, ledger)['training']
    assert len(source) == 5702 and {row['subject'] for row in source} == {'001', '002'}
    docs = Counter(word for row in source for word in set(content_tokens(row['text'])))
    vocabulary = sorted(word for word, count in docs.items() if count >= 2)
    held_subject = ledger['subjects']['003']
    by_id = {row['row_uid']: row for row in held_subject['development'] if row['session'] == '009'}
    ids = fold['evaluation_row_uids']
    rows = [by_id[key] for key in ids]
    assert ids == previous['row_uids'] and len(rows) == len(set(ids)) == 312
    assert all(row['subject'] == '003' and row['session'] == '009'
               and row['sfreq'] == 250 and row['channel_names'] == manifest['channel_names'] for row in rows)
    assert [r['text'] for r in rows] == panel['targets'] and [r['group'] for r in rows] == panel['groups']
    rec, = [r for r in held_subject['recordings'] if r['session'] == '009']
    namespace, family = binding.proof.runtime(manifest, None, None, None, None)
    model = namespace['Models'](family, 84, ROOT, vocabulary, torch.device('cpu'))
    load_models(model, checkpoint, identity['model_state_sha256'])
    scratch = Path(os.environ.get('SLURM_TMPDIR') or tempfile.gettempdir()).resolve()
    assert scratch.stat().st_dev != ROOT.stat().st_dev
    with tempfile.TemporaryDirectory(prefix='armeni003-meg-controls-', dir=scratch) as temp:
        path, offsets = loader.build_compact('held_evaluation', rows, {('003', '009'): rec},
                                              {}, Path(temp), normalizer)
        crops = np.load(path, mmap_mode='r', allow_pickle=False)
        lengths = np.diff(offsets).tolist()

        def crop(i):
            x = np.zeros((269, 2500), np.float32)
            x[:, :lengths[i]] = crops[offsets[i]:offsets[i+1]].T
            return x

        def predict(signals, batch_lengths):
            return model.encoder(signals, batch_lengths, ['003'] * len(signals), role='held_evaluation').float()

        yield model, predict, crop, lengths, panel, {'contextual_semantic': (0, 12), 'temporal': (12, 24)}


def load_models(model, checkpoint, expected):
    import torch
    from brainncm.principled_runtime import tensor_hash

    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['models']
    for name in ('encoder', 'bridge', 'decoder'):
        getattr(model, name).load_state_dict(state[name], strict=True)
    del state
    for module in (*model.modules, model.vq):
        module.eval().requires_grad_(False)
    digest = sha256(':'.join(tensor_hash(module) for module in model.modules).encode()).hexdigest()
    assert digest == expected, 'Frozen model state changed'


def summarize(text, panel):
    from brainncm.content_words_relational_v2 import content_overlap_metrics
    from brainncm.generation_diagnostics import secondary_metrics

    def score(ids):
        ref = [panel['targets'][i] for i in ids]
        hyp = [text[i] for i in ids]
        content = content_overlap_metrics(hyp, ref)
        secondary = secondary_metrics({'generation': hyp}, ref)['generation']
        counts = [sum(row['overlap_counts'].values()) for row in content['per_sample']]
        return {'rows': len(ids), 'content_f1': content['f1'], 'content_hit_rows': sum(n > 0 for n in counts),
                'content_hit_tokens': sum(counts), 'all_word_f1': secondary['all_word_macro_f1'],
                'wer': secondary['wer'], 'unique_generations': len(set(hyp))}

    groups = panel['groups']
    return {'pooled': score(range(len(text))),
            'per_recording': {g: score([i for i, k in enumerate(groups) if k == g]) for g in sorted(set(groups))}}


def run(cell, receipt):
    import numpy as np
    import torch
    from brainncm.deterministic_execution_20261210 import configure
    from brainncm.meg_property_perturbations import perturb
    from brainncm.ncm513_e40_exact_noise_20261206 import noise_array
    from brainncm.principled_runtime import LEVELS
    from brainncm.soft_prefix import generate_with_soft_prefix
    from torch.nn.functional import cosine_similarity
    from train_capacity import decode_codes
    from register_code_corruption import sha

    for path, digest in {**receipt['fixed_inputs'][cell], **receipt['source_sha256']}.items():
        assert sha(Path(path)) == digest, path
    assert not torch.cuda.is_available()
    torch.set_num_threads(4)
    configure()
    dest = OUT / cell
    dest.mkdir(mode=0o700, exist_ok=False)
    job = os.environ['SLURM_JOB_ID']
    start = time.monotonic()
    info = {'cell': cell, 'job_id': job, 'optimizer_updates': 0, 'session010_opened': False,
            'statuses_are_descriptive': True, 'conditions': {}}
    save(dest/'summary.json', {**info, 'status': 'LOADING_FROZEN_INPUTS'})
    source = armeni() if cell == 'armeni_003' else libribrain(cell)
    with torch.inference_mode(), source as (model, predict, crop, lengths, panel, routes):
        n = len(lengths)
        assert min(lengths) > 32 and max(lengths) <= 2500
        inputs = [crop(i) for i in range(n)]
        assert all(np.isfinite(x).all() and not np.count_nonzero(x[:, d:]) for x,d in zip(inputs, lengths))
        info.update(rows=n, routes=routes, padded_tail_zero=True, sample_rate_hz=250,
                    input_length_range=[min(lengths), max(lengths)],
                    saved_controls={name: summarize(panel['outputs'][name], panel)
                                    for name in ('shuffled', 'circular', 'duration_matched', 'absent')})

        def decode(name, seed, baseline=None):
            texts, codes, prefixes = [], [], []
            change = {route: [] for route in routes}
            for start_row in range(0, n, 8):
                ids = range(start_row, min(start_row+8, n))
                arrays = []
                for i in ids:
                    x, length = inputs[i], lengths[i]
                    if name in ('standard', 'statmatched'):
                        y, _ = noise_array(x, length, seed=seed, raw_row_index=i,
                                           role='development', kind=name)
                    elif name == 'intact':
                        y = x
                    else:
                        y = perturb(x, length, name, seed, i, 250.)
                    assert y.shape == x.shape and not np.count_nonzero(y[:, length:])
                    arrays.append(y)
                predicted = predict(torch.from_numpy(np.stack(arrays)), [lengths[i] for i in ids])
                prefix, mask = model.bridge(predicted)
                width = max(hi for _,hi in routes.values())
                assert bool((~mask).sum(1).eq(width).all())
                compact = prefix[:, :width].cpu()
                if baseline is None:
                    prefixes.append(compact)
                else:
                    counterpart = baseline[start_row:start_row + len(ids)]
                    for route, (lo, hi) in routes.items():
                        value = 1 - cosine_similarity(compact[:, lo:hi], counterpart[:, lo:hi], dim=-1)
                        change[route].extend(value.mean(dim=1).tolist())
                generated = generate_with_soft_prefix(model.decoder, prefix, mask)
                texts.extend(decode_codes(model.tk, generated))
                codes.append(generated.cpu())
            return texts, torch.cat(codes), torch.cat(prefixes) if prefixes else None, change

        matched, native_codes, prefix_bank, _ = decode('intact', 49)
        exact = sum(a == b for a,b in zip(matched, panel['outputs']['matched'], strict=True))
        info.update(native_replay_exact_rows=exact, baseline=summarize(matched, panel))
        save(dest/'summary.json', {**info, 'status': 'BASELINE_REPLAYED' if exact == n else 'REPLAY_MISMATCH'})
        if exact != n:
            raise ValueError(f'Native CPU replay matched {exact}/{n}; inspect before interpreting perturbations')
        print(f'{cell}: exact native CPU replay {exact}/{n}', flush=True)
        for name, seed in registered_conditions():
            started = time.monotonic()
            texts, codes, _, route_change = decode(name, seed, prefix_bank)
            metrics = summarize(texts, panel)
            baseline = info['baseline']['pooled']
            other = metrics['pooled']
            key = f'{name}_s{seed}'
            info['conditions'][key] = {
                'name': name, 'seed': seed, 'metrics': metrics,
                'matched_minus_control': {'content_f1': baseline['content_f1']-other['content_f1'],
                                          'all_word_f1': baseline['all_word_f1']-other['all_word_f1'],
                                          'wer_reduction': other['wer']-baseline['wer']},
                'changed_generation_rows': sum(a != b for a,b in zip(texts, matched, strict=True)),
                'changed_code_fraction_by_level': [float(x.float().mean()) for x in (codes != native_codes).split(LEVELS, dim=1)],
                'mean_prefix_cosine_distance': {k: float(np.mean(v)) for k,v in route_change.items()},
                'seconds': round(time.monotonic()-started, 2)}
            save(dest/'summary.json', {**info, 'status': 'RUNNING_CONTROLS'})
            print(f'{cell}: {key} completed', flush=True)
    save(dest/'summary.json', {**info, 'status': 'COMPLETED_HELD_MEG_CONTROLS_CPU',
                              'elapsed_seconds': round(time.monotonic()-start, 2)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cell', choices=CELLS)
    args = parser.parse_args()
    receipt = read(OUT/'admission.json')
    assert receipt['jobs'][args.cell] == os.environ['SLURM_JOB_ID']
    run(args.cell, receipt)
