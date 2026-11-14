#!/usr/bin/env python3
"""Register 24 fresh no-ADA stages against the audited PNT data/initializers."""
import copy
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
OUT = ROOT / 'campaign-status/no_ada_20261111'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    from brainncm.no_ada_source import transformed_main
    OUT.mkdir(exist_ok=True)
    destination = OUT / 'model_registration.json'
    if destination.exists():
        raise FileExistsError('Preserve existing registration')
    if shutil.disk_usage(ROOT / 'artifacts').free < 256 * 1024**3:
        raise ValueError('Insufficient storage reserve')
    old = json.loads((ROOT / 'experiment-manifests/NCM-262.json').read_text())
    for rel, expected in old['sources'].items():
        if sha(ROOT / rel) != expected:
            raise ValueError('Existing scientific source drift: ' + rel)
    for name, parent in old['parents'].items():
        if sha(parent['path']) != parent['sha256']:
            raise ValueError('Released/source ancestor drift: ' + name)
    ready = json.loads((Path(old['data_root']) / 'READY.json').read_text())
    if sha(Path(old['data_root']) / 'READY.json') != old['asset_ready_sha256'] or ready['status'] != 'PASSED':
        raise ValueError('Asset provenance mismatch')
    for rel, expected in ready['files'].items():
        if sha(Path(old['data_root']) / rel) != expected:
            raise ValueError('Audited derivative drift: ' + rel)
    additions = ['brainncm/no_ada_runtime.py', 'brainncm/no_ada_source.py', 'scripts/train_no_ada.py',
        'scripts/register_no_ada.py', 'scripts/dispatch_no_ada.py',
        'scripts/adopt_no_ada_routing.py', 'scripts/preflight_no_ada.py',
        'scripts/select_no_ada_epochs.py',
        'tests/test_no_ada_runtime.py', 'tests/test_no_ada_dispatch.py',
        'submit-jobs/no_ada_model.sbatch', 'submit-jobs/no_ada_dispatch.sbatch',
        'submit-jobs/no_ada_preflight.sbatch', 'experiment-plans/no_ada_v1.json']
    sources = {**old['sources'], **{p: sha(ROOT / p) for p in additions}}
    protocol = {
        'campaign': 'principled_no_ada_v1', 'status': 'REGISTERED_BEFORE_FITTING',
        'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'user_authorization': '2026-11-11: prioritize complete ADA removal in temporal/pooled/combined runs, alongside the current PrincipledNCM trials.',
        'sources': sources, 'maximum_GPU_jobs': 4, 'maximum_no_ADA_GPU_jobs': 1,
        'priority': 'First available segment-boundary slot to no-ADA; rotate three remaining slots across existing trials. No running model is interrupted. No-ADA seed82 gates across all three architectures precede full stages; seeds83 preserved.',
        'original_scientific_sources_modified': False,
        'original_CPU_controller_replacement': 'Cancel only validated zero-runtime PNT_route jobs after held replacement callbacks are registered. Existing model commands, identities, gates, full budgets and exact resumes are preserved.',
        'confirmation_automation': False, 'full_budget_epochs': 60,
        'infrastructure_retry_states': ['TIMEOUT', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL'],
        'infrastructure_attempts_per_segment': 2,
    }
    protocol_path = ROOT / 'experiment-manifests/no_ada_execution_v1.json'
    if protocol_path.exists():
        raise FileExistsError(protocol_path)
    families = ['NAD_COMBINED', 'NAD_POOLED', 'NAD_TEMPORAL']
    bases = {'NAD_COMBINED': ['NCM-262', 'NCM-263', 'NCM-264', 'NCM-265'],
             'NAD_POOLED': ['NCM-278', 'NCM-279', 'NCM-280', 'NCM-281'],
             'NAD_TEMPORAL': ['NCM-278', 'NCM-279', 'NCM-280', 'NCM-281']}
    descriptions = {
        'NAD_COMBINED': 'Same O768 16 pooled plus8 ordered tokens, remove ADA cosine/contrastive supervision only; retain strict head .2.',
        'NAD_POOLED': 'Same DIRECT 16 pooled tokens, remove ADA cosine/contrastive supervision only; retain no lexical auxiliary.',
        'NAD_TEMPORAL': 'Eight ordered true-length Conformer bins through the existing768 side bridge; no pooled route, ADA loss, or lexical auxiliary. New architecture ablation, not an exact recreation of old temporal cross-attention.',
    }
    eid = 295
    pending, arms = [], {}
    main_sha = hashlib.sha256(transformed_main().encode()).hexdigest()
    for family in families:
        arms[family] = {}
        for seed in (82, 83):
            previous = None
            arms[family][str(seed)] = []
            for base in bases[family]:
                m = copy.deepcopy(json.loads((ROOT / f'experiment-manifests/{base}.json').read_text()))
                identity = f'NCM-{eid}'
                eid += 1
                m.update(experiment_id=identity, family=family, seed=seed,
                    arm_set='principled_no_ada_v1', user_authorization=protocol['user_authorization'],
                    principal_change=descriptions[family],
                    artifact_root=str(ROOT / 'artifacts' / identity),
                    ADA_supervision={'cosine_weight': 0, 'contrastive_weight': 0,
                        'load_target_ADA': False, 'fitted_ADA_encoder_ancestor': False},
                    transformed_main_sha256=main_sha,
                    initialization='Released XSum plus independent fresh seed-matched encoder/bridge/head at each stage. No fitted model ancestor, no capacity warm start, no ADA pretraining.',
                    trainable_parameter_groups=['conformer', 'bridge', 'decoder'] + (
                        ['strict_word_head'] if family == 'NAD_COMBINED' else []),
                    frozen_unused_modules=['attention_pool', 'pooled_output_projection'] if family == 'NAD_TEMPORAL' else [],
                    comparison_base_full_manifest={'NAD_COMBINED': 'NCM-265',
                        'NAD_POOLED': 'NCM-281', 'NAD_TEMPORAL': None}[family],
                    sources={**sources, 'experiment-manifests/no_ada_execution_v1.json': ''})
                m['strict_weight'] = .2 if family == 'NAD_COMBINED' else 0
                for profile, key in [('native', 'wandb'), ('coarse12', 'coarse_wandb')]:
                    m[key] = {**m[key], 'run_id': f'pnt-noada-v1-{family.lower()}-{profile}-s{seed}',
                        'run_name': f'PrincipledNCM | noADA {family[4:]} | {profile} | seed{seed}'}
                m['prerequisite'] = {'manifest': f'experiment-manifests/{previous}.json',
                    'marker': str(ROOT / 'artifacts' / previous / 'gate_pass.json')} if previous else None
                path = ROOT / f'experiment-manifests/{identity}.json'
                if path.exists():
                    raise FileExistsError(path)
                pending.append((path, m))
                arms[family][str(seed)].append(identity)
                previous = identity
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + '\n')
    for path, m in pending:
        m['sources']['experiment-manifests/no_ada_execution_v1.json'] = sha(protocol_path)
        path.write_text(json.dumps(m, indent=2, sort_keys=True) + '\n')
    receipt = {'status': 'REGISTERED_BEFORE_FITTING', 'arms': arms,
        'manifest_sha256': {m['experiment_id']: sha(p) for p, m in pending},
        'execution_protocol_sha256': sha(protocol_path),
        'asset_ready_sha256': old['asset_ready_sha256'], 'full60_updates': 83220,
        'training_rows': 11092, 'validation_rows': 278, 'confirmation_opened': False,
        'maximum_total_GPU_jobs': 4, 'maximum_no_ADA_GPU_jobs': 1}
    destination.write_text(json.dumps(receipt, indent=2) + '\n')
    print(destination.read_text())


if __name__ == '__main__':
    main()
