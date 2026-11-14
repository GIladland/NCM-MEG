#!/usr/bin/env python3
"""Frozen per-level teacher-forced MEG alignment; never generates text."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'vendor/ncm'),
    '/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM',
    '/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts']
LEVELS = (4, 6, 10, 14, 20, 26, 32, 40, 48)
MP = ROOT / 'experiment-manifests/NCM-260.json'
OUT = ROOT / 'artifacts/NCM-260'
SPECS = {
    'NCM206_exact_parent60000': (204, 60000, 'artifacts/NCM-204/held_full_400.json', True),
    'NCM192_retained60000': (192, 60000, 'artifacts/NCM-192/held_full_400.json', False),
    'NCM205_retained_epoch60': (205, 84900, 'artifacts/NCM-205/held_full_400.json', False),
    'ordered768_retained60000': (237, 60000, 'artifacts/NCM-237/held_full_400.json', False),
}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def level_row_nll(logits, labels):
    import torch
    import torch.nn.functional as F
    if logits.shape[:2] != labels.shape or labels.shape[1] != sum(LEVELS):
        raise ValueError('Expected all200 target code positions')
    losses = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction='none').view_as(labels)
    return torch.stack([v.mean(1) for v in losses.split(LEVELS, dim=1)], dim=1)


def ancestry(eid):
    from clean_contender_support import audit_parent
    if eid in (192, 204):
        return audit_parent(ROOT / f'experiment-manifests/NCM-{eid}.json', pending=False)
    if eid == 205:
        from clean_direct_extension_support import validate
        validate(ROOT / 'experiment-manifests/NCM-205.json', pending=False)
        return audit_parent(ROOT / 'experiment-manifests/NCM-204.json', pending=False)
    if eid == 237:
        from validate_ordered_prefix import audit
        return audit(ROOT / 'experiment-manifests/NCM-237.json', pending=False)
    raise ValueError(eid)


def inspect_model(name, require_ready=True):
    from supervise_registered_overnight import checkpoint_cursor
    eid, update, panel_rel, exact = SPECS[name]
    manifest = ROOT / f'experiment-manifests/NCM-{eid}.json'
    m = read(manifest)
    checkpoint = Path(m['artifact_root']) / 'resume.pt'
    panel_path = ROOT / panel_rel
    proof = ancestry(eid)
    cursor = checkpoint_cursor(checkpoint, sha(manifest), update, 'updates')
    ready = cursor['update'] == update and panel_path.is_file()
    if not ready:
        if require_ready:
            raise ValueError(f'{name}: exact registered endpoint not ready: {cursor}')
        return {'name': name, 'ready': False, 'required_update': update,
                'observed_cursor': cursor, 'lineage_audit': proof}
    panel = read(panel_path)
    if panel['update'] != update or panel['manifest_sha256'] != sha(manifest):
        raise ValueError('Panel/checkpoint lineage mismatch')
    if len(panel['targets']) != 400 or len(panel['groups']) != 400:
        raise ValueError('Not the complete development400')
    return {'name': name, 'ready': True, 'parent_id': eid, 'update': update,
            'epoch_cursor': cursor['epoch'], 'cursor': cursor, 'exact_varsity_point': exact,
            'manifest': str(manifest), 'manifest_sha256': sha(manifest),
            'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
            'native_panel': panel_rel, 'native_panel_sha256': sha(panel_path),
            'lineage_audit': proof}


def validate_registration():
    m = read(MP)
    if m['optimizer_updates'] or m['new_generations'] or m['trainable_parameter_groups'] or m['final_test_opened']:
        raise ValueError('Frozen diagnostic boundary changed')
    for rel, digest in m['source_sha256'].items():
        if sha(ROOT / rel) != digest:
            raise ValueError('Scientific source drift: ' + rel)
    return m


def run_model(name):
    m = validate_registration()
    folder = OUT / name
    if (folder / 'result.json').exists():
        raise FileExistsError('Preserve completed diagnostic')
    spec = inspect_model(name)
    registered = m['models'][name]
    if registered.get('ready'):
        for k in ['checkpoint_sha256', 'manifest_sha256', 'native_panel_sha256', 'update']:
            if spec[k] != registered[k]:
                raise ValueError('Registered endpoint changed: ' + k)
    else:
        if name != 'ordered768_retained60000' or spec['update'] != 60000:
            raise ValueError('Unregistered deferred endpoint')
    save(folder / 'seal.json', {**spec, 'diagnostic_manifest_sha256': sha(MP),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID')})

    import gc
    import numpy as np
    import torch
    import torch.nn.functional as F
    from brainmagick.brain_model import ConformerBrainModel
    from brainmosaic_sherlock_chunks import LazySignals
    from train_capacity import load_models, make_token_ids
    from train_validation_pilot import inputs_from_codes, encode_codes
    from brainncm.soft_prefix import forward_with_soft_prefix
    torch.set_num_threads(8)
    torch.manual_seed(82)
    device = torch.device('cpu')
    base = read(spec['manifest'])
    assets = Path(base['data']['assets'])
    selection = Path(base['data']['selection_root'])
    indices = np.load(assets / 'validation_indices.npy').astype(int)
    probes = np.load(selection / 'capacity32_indices.npy').astype(int)
    with np.load(assets / 'metadata.npz', allow_pickle=True) as z:
        targets = z['sentence'][indices].astype(str).tolist()
        probe_targets = z['sentence'][probes].astype(str).tolist()
        groups = z['group'][indices].astype(str).tolist()
    panel = read(ROOT / spec['native_panel'])
    if targets != panel['targets'] or groups != panel['groups']:
        raise ValueError('Ordered panel identity drift')
    reader = LazySignals(assets / 'signals.json', max_cache_gb=1.)
    _, tk, net, bridge = load_models(ROOT / 'artifacts/xsum', device)
    conformer = ConformerBrainModel(in_channels=306, out_channels=1536, n_subjects=1,
        dropout=.3, aggregation='attention', attention_heads=4, use_project_head=True,
        norm_type='batch', conformer_dim=192, conformer_layers=3, conformer_downsample=8,
        conformer_ff_mult=4, conformer_conv_kernel=31).cpu()
    if name.startswith('ordered768'):
        from brainncm.ordered_prefix import PackedMEG, HybridPrefix
        conformer = PackedMEG(conformer, 'ordered')
        bridge = HybridPrefix(bridge, 768)

    def load():
        state = torch.load(spec['checkpoint'], map_location='cpu', weights_only=False)
        if state['update'] != spec['update'] or state['manifest_sha256'] != spec['manifest_sha256']:
            raise ValueError('Wrong frozen checkpoint')
        for module, key in [(conformer, 'conformer'), (bridge, 'bridge'), (net, 'ncm')]:
            module.load_state_dict(state[key], strict=True)
        del state
        gc.collect()
        for module in [conformer, bridge, net, tk.vqvae]:
            module.eval()
            module.requires_grad_(False)

    @torch.inference_mode()
    def predictions(ids):
        values = []
        for start in range(0, len(ids), 8):
            part = ids[start:start + 8]
            x = torch.stack([torch.as_tensor(np.asarray(reader[int(i)]).copy(), dtype=torch.float32) for i in part])
            lengths = [int(reader.rows[int(i)]['end_sample'] - reader.rows[int(i)]['start_sample']) for i in part]
            p = conformer(x, subjects=torch.zeros(len(part), dtype=torch.long),
                          functional=False, segments_length=lengths).float()
            if not name.startswith('ordered768'):
                p = F.normalize(p, dim=-1)
            values.append(p)
            print(json.dumps({'model': name, 'MEG_rows': min(start + 8, len(ids)), 'total': len(ids)}), flush=True)
        return torch.cat(values)

    @torch.inference_mode()
    def score(values, codes, force_null=False):
        rows = []
        for start in range(0, len(values), 16):
            x = values[start:start + 16]
            target_codes = codes[start:start + 16]
            inputs, labels = inputs_from_codes(tk.vqvae, target_codes, net)
            prefix, mask = bridge(x, force_null=force_null)
            logits = forward_with_soft_prefix(net, inputs, prefix, mask)
            if labels.shape[1] != sum(LEVELS):
                raise ValueError('Missing code levels')
            rows.append(level_row_nll(logits, labels).double().numpy())
        a = np.concatenate(rows)
        if a.shape != (len(values), 9) or not np.isfinite(a).all():
            raise ValueError('Incomplete/nonfinite per-level loss')
        return a

    load()
    probe_codes = encode_codes(tk.vqvae, make_token_ids(tk.pre_tokenizer, probe_targets), device, 16)
    before_pred = predictions(probes)
    before = score(before_pred, probe_codes)
    load()
    after_pred = predictions(probes)
    after = score(after_pred, probe_codes)
    if not torch.equal(before_pred, after_pred) or not np.array_equal(before, after):
        raise ValueError('Training-only32 reload loss/prediction replay failed')
    save(folder / 'TRAIN_ONLY_REPLAY_PASSED.json', {'rows': 32,
        'prediction_and_per_level_loss_identical': True, 'new_generations': 0})
    prediction = predictions(indices)
    codes = encode_codes(tk.vqvae, make_token_ids(tk.pre_tokenizer, targets), device, 16)
    fixed_codes = codes.clone()
    circular = np.array(panel['circular_index'], dtype=int)
    shuffled = np.array(panel['shuffled_index'], dtype=int)
    for mapping in [circular, shuffled]:
        if sorted(mapping.tolist()) != list(range(400)) or (mapping == np.arange(400)).any():
            raise ValueError('Not a derangement')
        if any(groups[i] != groups[int(j)] for i, j in enumerate(mapping)):
            raise ValueError('Cross-recording control')
    duration = np.array(read(ROOT / 'artifacts/NCM-172/result.json')['map'], dtype=int)
    if sorted(duration.tolist()) != list(range(400)) or (duration == np.arange(400)).any():
        raise ValueError('Duration control drift')
    if any(groups[i] != groups[int(j)] for i, j in enumerate(duration)):
        raise ValueError('Duration control crosses recordings')
    routes = {'matched': prediction, 'shuffled': prediction[shuffled],
              'circular': prediction[circular], 'duration_matched': prediction[duration], 'absent': prediction}
    arrays = {}
    for condition, values in routes.items():
        arrays[condition] = score(values, codes, force_null=condition == 'absent')
        if not torch.equal(codes, fixed_codes):
            raise ValueError('Teacher codes mutated across MEG conditions')
        print(json.dumps({'model': name, 'condition_complete': condition}), flush=True)
    weights = np.asarray(LEVELS) / sum(LEVELS)
    matched_total = float((arrays['matched'] @ weights).mean())
    archived = float(panel['validation_teacher_forced_loss'])
    if abs(matched_total - archived) > 1e-4:
        raise ValueError(f'Archived matched code loss replay failed: {matched_total} vs {archived}')
    summary = {}
    for group in ['all400', *sorted(set(groups))]:
        ix = np.arange(400) if group == 'all400' else np.flatnonzero(np.asarray(groups) == group)
        means = {c: a[ix].mean(0) for c, a in arrays.items()}
        levels = []
        for level in range(9):
            levels.append({'level': level, 'positions': LEVELS[level],
                'NLL': {c: float(a[level]) for c, a in means.items()},
                'control_minus_matched_NLL': {c: float(a[level] - means['matched'][level]) for c, a in means.items() if c != 'matched'}})
        summary[group] = {'rows': len(ix), 'levels': levels,
            'position_weighted_NLL': {c: float(a @ weights) for c, a in means.items()},
            'equal_level_mean_NLL': {c: float(a.mean()) for c, a in means.items()}}
    save(folder / 'row_scores.json', {c: a.tolist() for c, a in arrays.items()})
    result = {'model': name, 'update': spec['update'], 'epoch_cursor': spec['epoch_cursor'],
        'exact_varsity_point': spec['exact_varsity_point'], 'scope': 'historical400 development-exposed',
        'teacher_codes_fixed_across_MEG_conditions': True, 'levels': list(LEVELS),
        'meaning_of_positive_effect': 'control_NLL-minus-matched_NLL: correctly aligned MEG improves prediction conditional on correct earlier teacher codes',
        'not_established': 'This is not free-generation attribution, a training trajectory, or a later-level-only causal intervention.',
        'archived_matched_loss': archived, 'recomputed_matched_loss': matched_total,
        'archived_replay_abs_error': abs(matched_total - archived),
        'summary': summary, 'original_saved_generation_metrics': {'strict_f1': panel['strict_f1'],
            'secondary_metrics': panel['secondary_metrics'], 'collapse_diagnostics': panel['collapse_diagnostics']},
        'loss_controls_not_computed': {'mean_prediction': 'Outside the prespecified fixed400 MEG alignment contrast; original generated mean-control metrics retained.',
            'frequency_prior': 'A fixed output-string lexical reference, not a MEG prefix; original generated metric retained.'},
        'diagnostic_manifest_sha256': sha(MP), 'checkpoint_sha256': spec['checkpoint_sha256'],
        'row_scores_sha256': sha(folder / 'row_scores.json'), 'new_generations': 0, 'optimizer_updates': 0,
        'final_test_opened': False}
    if sha(spec['checkpoint']) != spec['checkpoint_sha256']:
        raise ValueError('Frozen parent checkpoint changed')
    save(folder / 'result.json', result)
    print(json.dumps({'completed': name, 'all400': summary['all400']}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inventory', action='store_true')
    p.add_argument('--model', choices=list(SPECS))
    args = p.parse_args()
    if args.inventory:
        print(json.dumps({name: inspect_model(name, require_ready=False) for name in SPECS}, indent=2))
    elif args.model:
        run_model(args.model)
    else:
        p.error('Choose inventory or one frozen model')


if __name__ == '__main__':
    main()
