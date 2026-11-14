#!/usr/bin/env python3
"""CPU-only, training-only encoder padding diagnostic; never generates text."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'experiment-manifests/NCM-158.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    p = path.with_suffix('.tmp.json')
    p.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    p.replace(path)


def register():
    if MANIFEST.exists():
        raise FileExistsError(MANIFEST)
    parent = read(ROOT / 'experiment-manifests/NCM-141.json')
    m = {'schema': 'brainncm_experiment_v1', 'experiment_id': 'NCM-158',
        'status': 'REGISTERED', 'stage': 'training-only-encoder-padding-diagnostic',
        'registration_date': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'user_authorization': 'Monitor, report and decide next; investigate the persistent short-MEG collapse mechanism.',
        'question': 'Does changing only trailing zero padding alter fixed encoder predictions or isolated training-mode temporal BatchNorm statistics on identical training MEG?',
        'principal_change': 'Diagnostic padding envelope only; no optimizer, training, text generation, target conditioning or model selection.',
        'lineage': ['NCM-141 fixed training probe', 'NCM-069 direct50', 'NCM-124 content30000', 'NCM-157 metadata hypothesis'],
        'models': parent['models'],
        'parents': {k: parent['parents'][k] for k in ('conformer_source', 'raw_signals_manifest', 'raw_train_indices')},
        'sources': {p: sha(ROOT / p) for p in ['scripts/probe_training_padding.py',
            'experiment-manifests/NCM-141.json', 'artifacts/NCM-141/probe_selection.json']},
        'artifact_root': str(ROOT / 'artifacts/NCM-158'),
        'data': {'assets': parent['data']['assets'], 'role': 'training only', 'rows': 8,
            'selection': 'From the frozen outcome-independent512 probe, choose first source-index candidate per sorted recording with valid length<=750 samples; first eight recordings. No development loader or targets.'},
        'model_config': {'in_channels': 306, 'out_channels': 1536, 'n_subjects': 1,
            'dropout': .3, 'aggregation': 'attention', 'attention_heads': 4,
            'use_project_head': True, 'norm_type': 'batch', 'conformer_dim': 192,
            'conformer_layers': 3, 'conformer_downsample': 8, 'conformer_ff_mult': 4,
            'conformer_conv_kernel': 31},
        'conditions': ['original2500 zero-padded samples', 'same valid signals/masks; maximum true length rounded to8 plus256 zero samples'],
        'modes': ['all modules eval', 'dropout off; only frontend and conformer temporal BatchNorm in train mode'],
        'controls': ['identical valid samples', 'identical true lengths', 'identical checkpoint state before each forward', 'exact state/buffer restoration after every forward', 'repeated original-padding forward'],
        'primary_metric': 'Per-row normalized predicted-ADA L2 difference and cosine, with full BatchNorm running-stat differences; diagnostic only, original generated strict-content endpoint unchanged.',
        'numerical_tolerance_l2': 1e-5, 'selection_rule': 'Report both models/modes/envelopes and all8 rows; no row removal, fitting or checkpoint promotion.',
        'completion_gate': 'Both frozen models, both modes and envelopes, repeated original replay, exact state restoration and raw training-prefix identity; store scalar diagnostics only.',
        'trainable_parameters': [], 'optimizer': {'optimizer_updates': 0},
        'no_exact_generation': True, 'test_lock_state': 'LOCKED_UNAVAILABLE', 'final_test_opened': False,
        'wandb': {'entry_role': 'disabled', 'reason': 'Encoder-only technical diagnostic; no generation, smoke entry or learning curve.'},
        'resources': {'gpu_count': 0, 'cpus': 4, 'memory_gb': 24, 'maximum_walltime_minutes': 30}}
    write(MANIFEST, m)
    print('Registered NCM-158; no job launched')


def execute():
    if ROOT != Path('/data/engs-pnpl/glandau/BrainNCM'):
        raise ValueError('ARC CPU worker required')
    m = read(MANIFEST)
    if m['trainable_parameters'] or m['optimizer']['optimizer_updates'] or m['final_test_opened']:
        raise ValueError('diagnostic-only boundary changed')
    for p, expected in m['sources'].items():
        if sha(ROOT / p) != expected:
            raise ValueError('source changed: ' + p)
    for spec in m['parents'].values():
        if sha(spec['path']) != spec['sha256']:
            raise ValueError('parent/source changed')
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch import nn
    sys.path[:0] = ['/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM',
                   '/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts']
    from brainmagick.brain_model import ConformerBrainModel
    from brainmosaic_sherlock_chunks import LazySignals
    torch.set_num_threads(4)
    torch.manual_seed(82)
    assets = Path(m['data']['assets'])
    selection = read(ROOT / 'artifacts/NCM-141/probe_selection.json')
    train = set(map(int, np.load(assets / 'train_indices.npy', allow_pickle=False)))
    source = read(assets / 'signals.json')
    candidates = {}
    for index in sorted(map(int, selection['source_indices'])):
        if index not in train:
            raise ValueError('non-training index rejected')
        row = source['rows'][index]
        length = int(row['end_sample'] - row['start_sample'])
        if 0 < length <= 750:
            candidates.setdefault(row['group'], index)
    ids = [candidates[g] for g in sorted(candidates)[:8]]
    if len(ids) != 8:
        raise ValueError('prespecified training subset unavailable')
    reader = LazySignals(assets / 'signals.json', max_cache_gb=.25)
    values = [torch.as_tensor(np.asarray(reader[i]).copy(), dtype=torch.float32) for i in ids]
    lengths = [int(source['rows'][i]['end_sample'] - source['rows'][i]['start_sample']) for i in ids]
    base = torch.stack(values)
    if base.shape != (8, 306, 2500):
        raise ValueError('unexpected original training shape')
    for x, length in zip(values, lengths):
        if not torch.equal(x[:, length:], torch.zeros_like(x[:, length:])):
            raise ValueError('original padding is not zero; do not silently alter preprocessing')
    small = ((max(lengths) + 7) // 8) * 8 + 256
    short = base[:, :, :small].clone()
    if any(not torch.equal(a[:, :length], b[:, :length]) for a, b, length in zip(base, short, lengths)):
        raise ValueError('valid training prefix changed')
    output = ROOT / 'artifacts/NCM-158'
    if (output / 'result.json').exists():
        raise FileExistsError('preserve completed diagnostic')
    write(output / 'runtime.json', {'experiment_id': 'NCM-158', 'manifest_sha256': sha(MANIFEST),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'device': 'cpu',
        'training_source_indices': ids, 'true_lengths': lengths, 'padding_envelopes': [2500, small],
        'development_or_test_loader_constructed': False, 'text_generation': False})
    models = {}
    for name, spec in m['models'].items():
        path = Path(spec['checkpoint']['path'])
        if sha(path) != spec['checkpoint']['sha256']:
            raise ValueError('fixed model changed')
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        if checkpoint['update'] != spec['update'] or checkpoint['manifest_sha256'] != spec['parent_manifest_sha256']:
            raise ValueError('wrong model lineage')
        model = ConformerBrainModel(**m['model_config']).cpu()
        model.load_state_dict(checkpoint['conformer'], strict=True)
        del checkpoint
        model.requires_grad_(False)
        pristine = {k: v.clone() for k, v in model.state_dict().items()}
        stats = [k for k in pristine if 'running_' in k]
        def forward(x, isolated_bn):
            model.load_state_dict(pristine, strict=True)
            model.eval()
            if isolated_bn:
                for key, layer in model.named_modules():
                    if isinstance(layer, nn.BatchNorm1d) and key.startswith(('frontend.', 'layers.')):
                        layer.train()
            with torch.no_grad():
                y = F.normalize(model(x, subjects=torch.zeros(8, dtype=torch.long),
                    functional=False, segments_length=lengths).float(), dim=-1)
            if not torch.isfinite(y).all():
                raise ValueError('nonfinite encoder output')
            state = {k: v.clone() for k, v in model.state_dict().items() if k in stats}
            model.load_state_dict(pristine, strict=True)
            if any(not torch.equal(v, pristine[k]) for k, v in model.state_dict().items()):
                raise ValueError('diagnostic fitted a parameter or buffer')
            return y, state
        modes = {}
        for label, bn in [('eval', False), ('isolated_temporal_batchnorm_train', True)]:
            original, original_stats = forward(base, bn)
            changed, changed_stats = forward(short, bn)
            replay, _ = forward(base, bn)
            if not torch.equal(original, replay):
                raise ValueError('original condition did not replay exactly')
            l2 = (original - changed).norm(dim=1)
            modes[label] = {'normalized_prediction_l2_by_row': l2.tolist(),
                'cosine_by_row': F.cosine_similarity(original, changed, dim=-1).tolist(),
                'all_l2_within_tolerance': bool((l2 <= m['numerical_tolerance_l2']).all()),
                'max_bn_stat_difference': max(float((original_stats[k] - changed_stats[k]).abs().max()) for k in stats),
                'per_bn_stat_max_difference': {k: float((original_stats[k] - changed_stats[k]).abs().max()) for k in stats},
                'original_replay_identical': True, 'all_checkpoint_state_restored': True}
        models[name] = {'parent_checkpoint_sha256': spec['checkpoint']['sha256'], 'modes': modes}
        write(output / (name + '_result.json'), models[name])
        del model, pristine
    write(output / 'result.json', {'experiment_id': 'NCM-158', 'status': 'COMPLETED_TRAINING_PADDING_DIAGNOSTIC',
        'manifest_sha256': sha(MANIFEST), 'models': models, 'training_source_indices': ids,
        'true_lengths': lengths, 'padding_envelopes': [2500, small], 'optimizer_updates': 0,
        'new_text_generations': 0, 'new_wandb_entries': 0, 'final_test_opened': False,
        'interpretation_limit': 'Mechanism diagnostic on8 fitted training examples, with dropout disabled and temporal BatchNorm isolated. Any sensitivity does not establish that padding caused development collapse or that a new normalization improves generated content.'})
    print('Completed both frozen encoders; all state restored; no training or generation')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['register', 'execute'])
    a = p.parse_args()
    {'register': register, 'execute': execute}[a.mode]()
