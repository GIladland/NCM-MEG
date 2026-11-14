#!/usr/bin/env python3
"""Read-only source audit and isolated55 asset preparation; no model inference."""
import hashlib
import json
from pathlib import Path
import sys
import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from diagnose_varsity_level_loss import ancestry, sha, read, save


def main():
    import numpy as np
    import h5py
    from brainncm.meg_property_perturbations import conditions
    destination = ROOT / 'artifacts/NCM-294'
    manifest = ROOT / 'experiment-manifests/NCM-294.json'
    if destination.exists() or manifest.exists():
        raise FileExistsError('Preserve existing study preparation')
    parent_diagnostic = read(ROOT / 'experiment-manifests/NCM-260.json')
    from diagnose_varsity_level_loss import validate_registration
    validate_registration()
    legacy = read(parent_diagnostic['models']['NCM206_exact_parent60000']['manifest'])
    old_assets = Path(legacy['data']['assets'])
    old_signals = read(old_assets / 'signals.json')
    new_root = ROOT / 'artifacts/NCM-261'
    ready = read(new_root / 'READY.json')
    if ready['status'] != 'PASSED':
        raise ValueError('Current isolated asset audit did not pass')
    current = read(new_root / 'validation/signals.json')
    key = lambda row: (str(Path(row['h5']).resolve()), row['start_sample'], row['end_sample'])
    old_lookup = {key(row): i for i, row in enumerate(old_signals['rows'])}
    with np.load(new_root / 'validation/metadata.npz', allow_pickle=True) as z:
        val_targets = z['sentence'].astype(str).tolist()
        val_groups = z['group'].astype(str).tolist()
    selected = [i for i, group in enumerate(val_groups) if group == '0:11:Sherlock1:2']
    if len(selected) != 55:
        raise ValueError('Not the fixed55 unprotected varsity development rows')
    old_order = np.load(old_assets / 'validation_indices.npy').astype(int).tolist()
    selected.sort(key=lambda i: old_order.index(old_lookup[key(current['rows'][i])]))
    original_ids = [old_lookup[key(current['rows'][i])] for i in selected]
    rows = [current['rows'][i] for i in selected]
    targets = [val_targets[i] for i in selected]
    if targets != [old_signals['rows'][i]['sentence'] for i in original_ids]:
        raise ValueError('Safe label/crop correspondence changed')
    probes = np.load(Path(legacy['data']['selection_root']) / 'capacity32_indices.npy').astype(int).tolist()
    if len(probes) != 32 or set(probes) & set(old_order):
        raise ValueError('Replay probes must be training only')
    excluded = {'0:12:Sherlock1:2', '0:6:Sherlock8:1', '0:11:Sherlock9:1', '0:11:Sherlock1:2'}
    if any(old_signals['rows'][i]['group'] in excluded for i in probes):
        raise ValueError('Replay probe from a held recording')
    safe_fields = ['domain', 'group', 'h5', 'start_sample', 'end_sample']
    all_rows = [{k: r[k] for k in safe_fields} for r in rows + [old_signals['rows'][i] for i in probes]]
    props = []
    for path in sorted({r['h5'] for r in all_rows}):
        with h5py.File(path, 'r') as h:
            info = {k: float(h.attrs[k]) for k in ['sample_frequency', 'lowpass_cutoff', 'highpass_cutoff']}
            if info['sample_frequency'] != 250 or info['lowpass_cutoff'] < 80 or info['highpass_cutoff'] > 8:
                raise ValueError('Input does not support registered bands: ' + path)
            if h['data'].shape[0] != 306:
                raise ValueError('Sensor layout changed')
        st = Path(path).stat()
        props.append({'path': str(Path(path).resolve()), 'inode': st.st_ino, 'size': st.st_size,
                      'mtime_ns': st.st_mtime_ns, **info})
    destination.mkdir()
    data = destination / 'data'
    data.mkdir()
    safe_signals = {k: old_signals[k] for k in ['channel_means', 'channel_stds', 'normalization', 'sample_frequency', 'padded_samples']}
    safe_signals['rows'] = all_rows
    save(data / 'signals.json', safe_signals)
    rng = np.random.default_rng(82)
    while True:
        shuffled = rng.permutation(55)
        if np.all(shuffled != np.arange(55)):
            break
    chronological = sorted(range(55), key=lambda i: rows[i]['start_sample'])
    circular = np.zeros(55, dtype=int)
    for i, j in enumerate(chronological):circular[j] = chronological[(i + 27) % 55]
    # Preserve the prespecified original duration-near pairing restricted to this recording.
    duration_full = read(ROOT / 'artifacts/NCM-172/result.json')['map']
    old_positions = [old_order.index(i) for i in original_ids]
    to_local = {pos: i for i, pos in enumerate(old_positions)}
    duration = [to_local[duration_full[pos]] for pos in old_positions]
    for m in [shuffled.tolist(), circular.tolist(), duration]:
        if sorted(m) != list(range(55)) or any(i == j for i, j in enumerate(m)):
            raise ValueError('Control is not a within-recording derangement')
    save(data / 'panel.json', {'targets': targets, 'groups': ['0:11:Sherlock1:2'] * 55,
        'original_row_ids': original_ids, 'old400_positions': old_positions,
        'probe_targets': [old_signals['rows'][i]['sentence'] for i in probes],
        'probe_original_row_ids': probes, 'shuffled_index': shuffled.tolist(),
        'circular_index': circular.tolist(), 'duration_matched_index': duration})
    models = {}
    diagnostic_sources = []
    for name in ['NCM206_exact_parent60000', 'ordered768_retained60000']:
        seal = read(ROOT / 'artifacts/NCM-260' / name / 'seal.json')
        audit = ancestry(seal['parent_id'])
        if sha(seal['manifest']) != seal['manifest_sha256'] or sha(seal['checkpoint']) != seal['checkpoint_sha256']:
            raise ValueError('Frozen diagnostic parent changed')
        diagnostic_root = ROOT / 'artifacts/NCM-260' / name
        prior = read(diagnostic_root / 'result.json')
        if prior['checkpoint_sha256'] != seal['checkpoint_sha256'] or sha(diagnostic_root / 'row_scores.json') != prior['row_scores_sha256']:
            raise ValueError('Archived NCM260 score provenance changed')
        diagnostic_sources.extend(diagnostic_root / file for file in ['seal.json', 'result.json', 'row_scores.json'])
        historical = read(diagnostic_root / 'row_scores.json')
        save(data / (name + '_archived_matched55.json'), [historical['matched'][i] for i in old_positions])
        models[name] = {**seal, 'fresh_lineage_audit': audit}
    source_files = ['experiment-plans/meg_properties_to_refinement_v1.md', 'brainncm/meg_property_perturbations.py', 'tests/test_meg_property_perturbations.py',
        'tests/test_meg_property_aggregation.py',
        'scripts/prepare_meg_property_study.py', 'scripts/diagnose_meg_properties.py',
        'scripts/report_meg_properties.py', 'scripts/submit_meg_property_study.py',
        'submit-jobs/meg_properties.sbatch', *parent_diagnostic['source_sha256']]
    fingerprints = {str(f.relative_to(ROOT)): sha(f) for f in sorted(data.iterdir())}
    original_sources = [new_root / 'READY.json', new_root / 'validation/signals.json',
        new_root / 'validation/metadata.npz', old_assets / 'signals.json',
        ROOT / 'artifacts/NCM-172/result.json', ROOT / 'experiment-manifests/NCM-260.json', *diagnostic_sources]
    legacy_source = Path('/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM/evaluation.py')
    preparation = {'status': 'PASSED', 'rows': 55, 'training_replay_rows': 32,
        'protected_signal_rows_read': 0, 'models': models, 'raw_recording_metadata': props,
        'normalization': 'Original frozen-varsity training-only105-recording normalizer, unchanged; not the new trials normalizer',
        'original_source_fingerprints': {str(p): sha(p) for p in original_sources},
        'legacy_reference': {'path': str(legacy_source), 'sha256': sha(legacy_source)},
        'new_generations': 0, 'optimizer_updates': 0, 'confirmation_opened': False}
    save(destination / 'PREPARATION_PASSED.json', preparation)
    m = {'schema': 'brainncm_experiment_v1', 'experiment_id': 'NCM-294', 'status': 'REGISTERED',
        'implementation_revision': 2,
        'prelaunch_revision_archive': 'campaign-status/meg_properties_20261110/prelaunch_revision1',
        'registered_at_utc': str(datetime.datetime.now(datetime.timezone.utc)),
        'user_authorization': 'User requests carrying out MEG-property contributions to refinement levels using the prior MEG2SEM analysis.',
        'campaign': 'meg_properties_to_refinement_v1', 'stage': 'frozen_development55_teacher_forced_diagnostic',
        'principal_change': 'Perturb only MEG properties before the frozen encoder and decompose the alignment benefit by refinement level.',
        'models': models, 'conditions': [{'name': n, 'seed': s} for n, s in conditions()],
        'data': {'rows': 55, 'group': '0:11:Sherlock1:2', 'root': str(data),
            'fingerprints': fingerprints, 'normalization': preparation['normalization'],
            'locked_confirmation_groups_excluded': ['0:12:Sherlock1:2', '0:6:Sherlock8:1'],
            'old188_excluded': '0:11:Sherlock9:1', 'reason_not_all400': '345 old development rows are now in the closed trials confirmation panel'},
        'preparation_sha256': sha(destination / 'PREPARATION_PASSED.json'),
        'sources': {p: sha(ROOT / p) for p in sorted(set(source_files))},
        'original_source_fingerprints': preparation['original_source_fingerprints'],
        'legacy_reference': preparation['legacy_reference'],
        'controls': ['matched', 'shuffled', 'circular', 'duration_matched', 'absent'],
        'measurement': {'levels': [4, 6, 10, 14, 20, 26, 32, 40, 48],
            'loss': 'Unsmoothed mean cross entropy over every true code position; row means at each level; eval mode; identical target teacher codes across all conditions',
            'alignment_benefit': 'control_NLL-minus-matched_NLL',
            'property_effect': 'intact_alignment_benefit-minus-perturbed_alignment_benefit; paired by target row',
            'stochastic_seed_aggregation': 'Mean over101,102,103; deterministic filters/windows evaluated once at49',
            'uncertainty': 'Paired row bootstrap2000, seed820294; pointwise95percent intervals conditional on this single recording and fixed perturbation seeds; no population-level or multiplicity-adjusted significance claims'},
        'primary_metric': 'Generated strict content F1 relative to strongest registered control remains scientific primary; this diagnostic measures loss dependence only and cannot promote a model',
        'trainable_parameter_groups': [], 'optimizer_updates': 0, 'new_generations': 0,
        'fitted_artifacts_loaded': 'Only hash-bound NCM-260 frozen parent states and their originally audited preprocessing; no MEG2SEM/ELF fitted weights reused',
        'perturbation_policy': 'Original MEG2SEM evaluation.py definitions: per-row sensor permutation, nonzero circular shifts uniform over plus/minus95percent true length, inclusive Fourier-bin removal alpha8-12/beta13-30/gamma30-80; stable row-specific numpy RNG is an explicit adaptation, not bitwise torch RNG replay. Apply to standardized/clipped true samples only, preserve zero pads. Additional early/middle/late thirds, matched per-channel mean/RMS broadband controls, and cross-spectrum-preserving common-phase offsets.',
        'completion_gate': 'Training32 reload predictions/per-level loss identical; intact55 per-level replay to NCM260 within1e-4; every25 condition/seed setting, all55rows/all9levels/all5routes finite; fixed labels; unchanged hashes before/after; preserve all negative and null effects',
        'resources': {'jobs': 2, 'maximum_concurrent_jobs': 2, 'cpus_each': 8, 'memory_GiB_each': 24, 'hours_each': 3, 'GPUs': 0, 'auto_retry': False},
        'wandb': {'entry_role': 'disabled_frozen_loss_diagnostic_no_training_or_new_epoch_trajectory'},
        'artifact_root': str(destination), 'public_pretraining_text_exposure': 'UNKNOWN',
        'final_test_opened': False, 'confirmation_opened': False,
        'limitations': ['One development recording only; not cross-session evidence',
            'Perturbations measure frozen-model sensitivity conditional on correct earlier codes, not word-level causal attribution',
            'Input perturbations can be out of distribution; energy and common-phase controls help interpret but do not eliminate this',
            'NCM206 uses exact weights but inherits recorded capacity32-incomplete early-transition status; ordered768 uses later endpoint, not epoch16',
            'Phase randomization with independent channels disrupts cross-channel phase as well as temporal phase',
            'Band effects overlap and are not additive information fractions; spectral filters act on already standardized/clipped model inputs']}
    save(manifest, m)
    print(json.dumps({'status': 'REGISTERED', 'manifest_sha256': sha(manifest), 'rows': 55, 'conditions': len(conditions()), 'models': list(models)}))


if __name__ == '__main__':main()
