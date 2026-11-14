#!/usr/bin/env python3
"""Frozen MEG-property/level diagnostic on an isolated development55 panel."""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from diagnose_varsity_level_loss import sha, read, save, ancestry, level_row_nll, LEVELS
from brainncm.meg_property_perturbations import conditions, perturb


def validate():
    m = read(ROOT / 'experiment-manifests/NCM-294.json')
    for rel, digest in {**m['sources'], **m['data']['fingerprints']}.items():
        if sha(ROOT / rel) != digest:raise ValueError('Registered source/data drift: ' + rel)
    for path, digest in m['original_source_fingerprints'].items():
        if sha(path) != digest:raise ValueError('Ancestor/preparation source drift: ' + path)
    if sha(m['legacy_reference']['path']) != m['legacy_reference']['sha256']:
        raise ValueError('Legacy reference drift')
    if sha(Path(m['artifact_root']) / 'PREPARATION_PASSED.json') != m['preparation_sha256']:
        raise ValueError('Preparation changed')
    if m['new_generations'] or m['optimizer_updates'] or m['confirmation_opened'] or m['final_test_opened']:
        raise ValueError('Frozen/closed-panel boundary changed')
    if [(x['name'], x['seed']) for x in m['conditions']] != conditions():
        raise ValueError('Condition grid changed')
    p = read(Path(m['data']['root']) / 'panel.json')
    s = read(Path(m['data']['root']) / 'signals.json')
    if p['groups'] != ['0:11:Sherlock1:2'] * 55 or len(s['rows']) != 87:
        raise ValueError('Wrong population')
    if any(r['group'] in ['0:12:Sherlock1:2', '0:6:Sherlock8:1', '0:11:Sherlock9:1'] for r in s['rows']):
        raise ValueError('Protected recording in model-accessible manifest')
    receipt = read(Path(m['artifact_root']) / 'PREPARATION_PASSED.json')
    for info in receipt['raw_recording_metadata']:
        st = Path(info['path']).stat()
        if (st.st_ino, st.st_size, st.st_mtime_ns) != (info['inode'], info['size'], info['mtime_ns']):
            raise ValueError('Canonical raw recording drift')
    return m, p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    m, panel = validate()
    spec = m['models'][args.model]
    proof = ancestry(spec['parent_id'])
    if sha(spec['checkpoint']) != spec['checkpoint_sha256']:
        raise ValueError('Frozen checkpoint changed')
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
    folder = Path(m['artifact_root']) / args.model
    folder.mkdir(exist_ok=True)
    mh = sha(ROOT / 'experiment-manifests/NCM-294.json')
    if (folder / 'result.json').exists():
        raise FileExistsError('Preserve completed result')
    save(folder / 'worker_start.json', {'manifest_sha256': mh, 'checkpoint_sha256': spec['checkpoint_sha256'],
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'lineage_audit': proof, 'confirmation_opened': False})
    reader = LazySignals(Path(m['data']['root']) / 'signals.json', max_cache_gb=.5)
    signals = [np.asarray(reader[i], dtype=np.float32) for i in range(87)]
    lengths = [r['end_sample'] - r['start_sample'] for r in reader.rows]
    device = torch.device('cpu')
    _, tk, net, bridge = load_models(ROOT / 'artifacts/xsum', device)
    conformer = ConformerBrainModel(in_channels=306, out_channels=1536, n_subjects=1,
        dropout=.3, aggregation='attention', attention_heads=4, use_project_head=True,
        norm_type='batch', conformer_dim=192, conformer_layers=3, conformer_downsample=8,
        conformer_ff_mult=4, conformer_conv_kernel=31).cpu()
    if args.model.startswith('ordered768'):
        from brainncm.ordered_prefix import PackedMEG, HybridPrefix
        conformer = PackedMEG(conformer, 'ordered')
        bridge = HybridPrefix(bridge, 768)

    def load():
        state = torch.load(spec['checkpoint'], map_location='cpu', weights_only=False)
        if state['update'] != spec['update'] or state['manifest_sha256'] != spec['manifest_sha256']:
            raise ValueError('Wrong checkpoint lineage or update')
        for module, key in [(conformer, 'conformer'), (bridge, 'bridge'), (net, 'ncm')]:
            module.load_state_dict(state[key], strict=True)
        del state
        gc.collect()
        for module in [conformer, bridge, net, tk.vqvae]:module.eval();module.requires_grad_(False)

    @torch.inference_mode()
    def predict(ids, name, seed):
        out = []
        for start in range(0, len(ids), 8):
            part = ids[start:start + 8]
            original_ids = panel['original_row_ids'] + panel['probe_original_row_ids']
            x = torch.stack([torch.from_numpy(perturb(signals[i], lengths[i], name, seed, original_ids[i], 250)) for i in part])
            z = conformer(x, subjects=torch.zeros(len(part), dtype=torch.long), functional=False,
                segments_length=[lengths[i] for i in part]).float()
            if not args.model.startswith('ordered768'):z = F.normalize(z, dim=-1)
            out.append(z)
        return torch.cat(out)

    @torch.inference_mode()
    def score(prediction, codes, null=False):
        out = []
        for start in range(0, len(prediction), 16):
            inputs, labels = inputs_from_codes(tk.vqvae, codes[start:start + 16], net)
            prefix, mask = bridge(prediction[start:start + 16], force_null=null)
            logits = forward_with_soft_prefix(net, inputs, prefix, mask)
            out.append(level_row_nll(logits, labels).double().numpy())
        a = np.concatenate(out)
        if a.shape != (len(prediction), 9) or not np.isfinite(a).all():raise ValueError('Incomplete losses')
        return a

    load()
    probe_codes = encode_codes(tk.vqvae, make_token_ids(tk.pre_tokenizer, panel['probe_targets']), device, 16)
    probe_ids = list(range(55, 87))
    first = {name: predict(probe_ids, name, 101) for name in ['intact', 'phase_randomized']}
    first_loss = {name: score(z, probe_codes) for name, z in first.items()}
    load()
    for name, old in first.items():
        new = predict(probe_ids, name, 101)
        if not torch.equal(old, new) or not np.array_equal(first_loss[name], score(new, probe_codes)):
            raise ValueError('Training32 reload replay failed')
    save(folder / 'TRAIN_ONLY_REPLAY_PASSED.json', {'rows': 32, 'intact_and_perturbed_predictions_and_losses_identical': True})
    codes = encode_codes(tk.vqvae, make_token_ids(tk.pre_tokenizer, panel['targets']), device, 16)
    fixed = codes.clone()
    maps = {name: torch.tensor(panel[name + '_index'], dtype=torch.long) for name in ['shuffled', 'circular', 'duration_matched']}
    results = {}
    absent = None
    for name, seed in conditions():
        identity = f'{name}_seed{seed}'
        cached = folder / (identity + '.json')
        if cached.exists():
            record = read(cached)
            if record['manifest_sha256'] != mh:raise ValueError('Cannot resume different identity')
            arrays = {k: np.asarray(v) for k, v in record['row_losses'].items()}
            if any(v.shape != (55, 9) or not np.isfinite(v).all() for v in arrays.values()):raise ValueError('Invalid cached score')
            absent = arrays['absent']
        else:
            prediction = predict(list(range(55)), name, seed)
            arrays = {'matched': score(prediction, codes)}
            if name == 'intact':
                archived = np.asarray(read(Path(m['data']['root']) / (args.model + '_archived_matched55.json')))
                error = float(abs(arrays['matched'] - archived).max())
                if error > 1e-4:raise ValueError('Archived intact55 level replay failed: ' + str(error))
                save(folder / 'INTACT55_REPLAY_PASSED.json', {'max_abs_error': error, 'tolerance': 1e-4})
            for control, mapping in maps.items():arrays[control] = score(prediction[mapping], codes)
            if absent is None:absent = score(prediction, codes, null=True)
            arrays['absent'] = absent
            if not torch.equal(fixed, codes):raise ValueError('Teacher labels changed')
            np.save(folder / (identity + '_MEG_predictions.npy'), prediction.numpy())
            record = {'name': name, 'seed': seed, 'manifest_sha256': mh, 'row_losses': {k: v.tolist() for k, v in arrays.items()}}
            save(cached, record)
        means = {k: v.mean(0).tolist() for k, v in arrays.items()}
        results[identity] = {'name': name, 'seed': seed, 'absolute_NLL': means,
            'control_minus_matched_NLL': {k: (v - arrays['matched']).mean(0).tolist() for k, v in arrays.items() if k != 'matched'},
            'row_scores_file': str(cached.relative_to(ROOT)), 'row_scores_sha256': sha(cached)}
        save(folder / 'progress.json', {'completed': len(results), 'total': len(conditions()), 'latest_condition': identity,
            'manifest_sha256': mh, 'new_generations': 0, 'confirmation_opened': False})
        print(json.dumps({'model': args.model, 'completed': len(results), 'condition': identity}), flush=True)
    if sha(spec['checkpoint']) != spec['checkpoint_sha256']:raise ValueError('Frozen checkpoint changed after scoring')
    validate()
    save(folder / 'result.json', {'status': 'COMPLETED_FROZEN_DIAGNOSTIC', 'model': args.model,
        'update': spec['update'], 'epoch_cursor': spec['epoch_cursor'], 'exact_varsity_point': spec['exact_varsity_point'],
        'rows': 55, 'group': '0:11:Sherlock1:2', 'levels': list(LEVELS), 'conditions': results,
        'manifest_sha256': mh, 'checkpoint_sha256': spec['checkpoint_sha256'],
        'new_generations': 0, 'optimizer_updates': 0, 'confirmation_opened': False, 'final_test_opened': False})


if __name__ == '__main__':main()
