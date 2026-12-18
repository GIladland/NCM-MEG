"""One-time, no-fit transfer evaluation on the original 345-row recording holdout."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), '/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts']

import numpy as np
import torch

from brainmosaic_sherlock_chunks import LazySignals
from brainncm.deterministic_execution_20261210 import configure
from brainncm.hierarchy_checkpoint_binding_20261121 import load_model_state_exact
from brainncm.qwen8b_11k_metrics_20261130 import CONTROLS, score_outputs
from frozen491_contribution_campaign_20261204 import model_hash
from prepare_principled_assets import CONFIRMATION, key, purge, sha, write
from train_capacity import set_seed
from train_principled import maps_for
from varsity_worker_20261205 import namespace

OUT = ROOT / 'campaign-status/t5_held_recordings_20261215'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, digest=None):
    require(digest is None or sha(path) == digest, f'Hash mismatch: {path.name}')
    return json.loads(path.read_text())


def held_rows(lock):
    asset = ROOT / 'artifacts/NCM-261'
    ready = read(asset / 'READY.json', lock['native_asset_ready_sha256'])
    authority = read(ROOT / 'experiment-manifests/NCM-261.json', ready['manifest_sha256'])
    parent = authority['parents']['raw_signals_manifest']
    source = read(Path(parent['path']), parent['sha256'])
    inventory = read(asset / 'confirmation_opaque_inventory.json',
                     ready['files']['confirmation_opaque_inventory.json'])
    rows = [row for row in source['rows'] if row['group'] in CONFIRMATION]
    ids = [{'group': row['group'],
            'opaque_row_id': sha256(':'.join(key(row)).encode()).hexdigest()} for row in rows]
    require(ids == inventory['rows'] and Counter(row['group'] for row in rows) == CONFIRMATION,
            'Ordered held-row identity mismatch')
    require(inventory['project_exposed'] and not inventory['untouched_final_test'],
            'Unexpected historical exposure classification')
    return rows


def physical(rows):
    paths = {Path(row['h5']).resolve(strict=True) for row in rows}
    return {(stat.st_dev, stat.st_ino) for stat in (path.stat() for path in paths)}


def bind(cell):
    exp, epoch, seed = cell['experiment'], cell['epoch'], cell['seed']
    manifest_path = ROOT / 'experiment-manifests' / f'{exp}.json'
    manifest = read(manifest_path, cell['manifest_sha256'])
    require(manifest['seed'] == seed and not manifest['confirmation_path'],
            'Wrong seed or prior confirmation path')
    for name, digest in manifest['sources'].items():
        require(sha(ROOT / name) == digest, f'Manifest source changed: {name}')
    run = ROOT / 'artifacts' / exp
    checkpoint = run / f'model_epoch_{epoch:03d}.pt'
    identity_path = checkpoint.with_suffix('.identity.json')
    identity = read(identity_path)
    panel = read(run / f"validation{manifest['validation_rows']}_native_epoch_{epoch:03d}.json")
    for record in (identity, panel):
        require(record['manifest_sha256'] == cell['manifest_sha256']
                and record['epoch'] == epoch and record['update'] == cell['update']
                and record['model_state_sha256'] == cell['model_state_sha256'],
                'Checkpoint or panel identity mismatch')
    require(sha(checkpoint) == identity['checkpoint_sha256'] == cell['checkpoint_sha256'],
            'Checkpoint bytes mismatch')
    return manifest, checkpoint, panel


def evaluate(cell, manifest, checkpoint, archived, rows, maps):
    root = Path(manifest['data_root'])
    ready = read(root / 'READY.json', manifest['asset_ready_sha256'])
    train = read(root / 'train/signals.json', ready['files']['train/signals.json'])
    dev = read(root / 'validation/signals.json', ready['files']['validation/signals.json'])
    require(all(train[k] == dev[k] for k in ('channel_means', 'channel_stds',
                                            'sample_frequency', 'padded_samples')),
            'Training normalizer does not match development')
    held_groups = set(CONFIRMATION)
    for split in (train, dev):
        require(held_groups.isdisjoint(row['group'] for row in split['rows'])
                and physical(rows).isdisjoint(physical(split['rows'])),
                'Held recording or physical alias in development or training')
    metadata_path = root / 'train/metadata.npz'
    require(sha(metadata_path) == ready['files']['train/metadata.npz'], 'Training text pack changed')
    with np.load(metadata_path, allow_pickle=False) as metadata:
        texts = metadata['sentence'].tolist()
    require(len(texts) == manifest['training_rows'] == len(train['rows']), 'Training population changed')
    train_text = [{'sentence': text, 'group': 'train', 'sentence_id': idx}
                  for idx, text in enumerate(texts)]
    _, removed = purge(rows, train_text)
    overlap = dict(Counter(hit['reason'] for hit in removed))

    vocab = read(root / 'vocabulary.json', ready['files']['vocabulary.json'])['words']
    set_seed(cell['seed'])
    model = namespace('ada8_t5seq12_temp16')['Models'](
        manifest['family'], cell['seed'], ROOT, vocab, torch.device('cpu'))
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)['models']
    require(model_hash(saved) == cell['model_state_sha256'], 'Model tensor digest changed')
    load_model_state_exact(model, saved)
    del saved
    for module in model.modules + [model.vq]:
        module.eval().requires_grad_(False)

    def decode(reader, start, end):
        signals = torch.stack([torch.as_tensor(reader[i], dtype=torch.float32)
                               for i in range(start, end)])
        lengths = [r['end_sample'] - r['start_sample'] for r in reader.rows[start:end]]
        return model.generate(model.predict(signals, lengths).cpu(), profile='native')

    with torch.inference_mode():
        dev_reader = LazySignals(root / 'validation/signals.json', max_cache_gb=1)
        for start in (0, cell['replay_second_start']):
            require(decode(dev_reader, start, start + 8) == archived['outputs']['matched'][start:start+8],
                    f"{cell['experiment']} archived development replay differs at {start}")
        print(f"{cell['experiment']} development replay passed", flush=True)
        del dev_reader

        signal_fields = ('group', 'h5', 'start_sample', 'end_sample')
        signal_spec = {k: train[k] for k in ('channel_means', 'channel_stds',
                                              'sample_frequency', 'padded_samples', 'normalization')}
        signal_spec['rows'] = [dict({k: row[k] for k in signal_fields}, domain='sherlock')
                               for row in rows]
        signal_path = OUT / f"{cell['experiment']}_signals.json"
        write(signal_path, signal_spec)
        reader = LazySignals(signal_path, max_cache_gb=1)
        matched = [text for start in range(0, len(rows), 8)
                   for text in decode(reader, start, min(start + 8, len(rows)))]
    require(len(matched) == len(rows), 'Missing predictions')
    outputs = {'matched': matched}
    for condition in ('circular', 'shuffled', 'duration_matched'):
        outputs[condition] = [matched[i] for i in maps[condition]]
    for condition in ('absent', 'mean_prediction', 'frequency_prior'):
        original = archived['outputs'][condition]
        require(len(set(original)) == 1, f'{condition} was not a fixed archived control')
        outputs[condition] = [original[0]] * len(rows)
    panel = score_outputs(outputs, [r['sentence'] for r in rows], [r['group'] for r in rows])
    for report in (panel, *panel['per_group'].values()):
        scores = report['strict_f1']
        worst = max(CONTROLS, key=scores.get)
        report.update(worst_control=worst, worst_control_f1=scores[worst],
                      margin=scores['matched'] - scores[worst],
                      primary_control_policy='capability_matched_epoch_selection_v2')
    panel.update(cell=cell, held_rows_with_training_text_overlap_by_first_reason=overlap,
                 train_recording_aliases=0, development_replays=16, control_maps=maps)
    write(OUT / f"{cell['experiment']}_private_panel.json", panel)
    return panel


def summarize(panel):
    secondary = panel['secondary_metrics']
    return {
        'rows': panel['rows'], 'content_f1': panel['strict_f1'],
        'all_word_f1': {c: v['all_word_macro_f1'] for c, v in secondary.items()},
        'wer': {c: v['wer'] for c, v in secondary.items()},
    }


def main():
    lock_path = Path(sys.argv[1])
    lock = read(lock_path, sys.argv[2])
    require(lock['worker_sha256'] == sha(Path(__file__)), 'Worker identity changed')
    require(os.environ.get('SLURM_JOB_ID') and not torch.cuda.is_available(), 'Expected CPU job')
    os.umask(0o077)
    OUT.mkdir(exist_ok=False)
    write(OUT / 'start.json', {'job': os.environ['SLURM_JOB_ID'], 'lock_sha256': sha(lock_path)})
    torch.set_num_threads(4)
    configure()
    # Validate all four checkpoint identities before opening the held reference inventory.
    bound = [(cell, *bind(cell)) for cell in lock['checkpoints']]
    rows = held_rows(lock)
    groups = [r['group'] for r in rows]
    sizes = [r['end_sample'] - r['start_sample'] for r in rows]
    require(all(0 < n <= 2500 for n in sizes), 'Unexpected held crop size')
    maps = maps_for(SimpleNamespace(groups=groups, durations=[n / 250 for n in sizes]))
    for condition in ('circular', 'shuffled', 'duration_matched'):
        donors = maps[condition]
        require(sorted(donors) == list(range(len(rows))) and all(
            i != j and groups[i] == groups[j] for i, j in enumerate(donors)),
            f'Invalid holdout donor map: {condition}')
    reports = {}
    for cell, manifest, checkpoint, archived in bound:
        panel = evaluate(cell, manifest, checkpoint, archived, rows, maps)
        reports[cell['experiment']] = {
            'pooled': summarize(panel),
            'per_recording': {g: summarize(p) for g, p in panel['per_group'].items()},
            'held_rows_with_training_text_overlap_by_first_reason':
                panel['held_rows_with_training_text_overlap_by_first_reason'],
            'development_replays': panel['development_replays'],
        }
    native = [reports[k]['pooled'] for k in ('NCM-520', 'NCM-523', 'NCM-526')]
    mean = {metric: {c: statistics.mean(v[metric][c] for v in native) for c in native[0][metric]}
            for metric in ('content_f1', 'all_word_f1', 'wer')}
    write(OUT / 'aggregate.json', {
        'status': 'COMPLETED_RETROSPECTIVE_RECORDING_TRANSFER', 'report': reports,
        'native_three_seed_mean': mean, 'groups': dict(Counter(groups)),
        'optimizer_updates': 0, 'lock_sha256': sha(lock_path),
    })


if __name__ == '__main__':
    main()
