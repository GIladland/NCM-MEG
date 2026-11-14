#!/usr/bin/env python3
"""Register separate CC10 stages and audited epoch30-delayed execution."""
import ast
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
OUT = ROOT / 'campaign-status/epoch30_code_corruption_20261113'
PLAN = 'experiment-plans/noada_conditioning_code_corruption_v1.json'
NEW_SOURCES = [PLAN, 'brainncm/conditioning_code_corruption.py',
    'brainncm/code_corruption_runtime.py', 'brainncm/code_corruption_source.py',
    'scripts/train_code_corruption.py', 'scripts/register_code_corruption.py',
    'scripts/monitor_epoch30_code_corruption.py', 'scripts/submit_epoch30_code_corruption.py',
    'tests/test_conditioning_code_corruption.py', 'tests/test_epoch30_code_corruption.py',
    'submit-jobs/code_corruption_model.sbatch', 'submit-jobs/epoch30_corruption_monitor.sbatch',
    'experiment-plans/capability_matched_epoch_selection_v2.json',
    'experiment-plans/ncm_vs_t5_capability_matched_v1.json']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + '\n')


def provenance_verify(path):
    """Execute the exact pinned provenance guard without importing GPU libraries."""
    from brainncm.recording_identity import training_identities, exclude_held
    source = (ROOT / 'scripts/train_principled.py').read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'verify')
    namespace = dict(ROOT=ROOT, Path=Path, json=json, sha=sha,
                     training_identities=training_identities, exclude_held=exclude_held)
    exec(compile(ast.get_source_segment(source, node), '<unchanged provenance guard>', 'exec'), namespace)
    return namespace['verify'](path)


def main():
    from brainncm.code_corruption_source import transformed_main
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / 'registration.json'
    if destination.exists():
        raise FileExistsError('Preserve the registered corruption experiment')
    for number in range(327, 335):
        if (ROOT / f'experiment-manifests/NCM-{number}.json').exists():
            raise FileExistsError(f'Experiment ID NCM-{number} already allocated')
    if shutil.disk_usage(ROOT / 'artifacts').free < 256 * 1024**3:
        raise ValueError('Original256GiB registration storage reserve unavailable')
    baseline = provenance_verify(ROOT / 'experiment-manifests/NCM-295.json')
    plan = read(ROOT / PLAN)
    sources = {**baseline['sources'], **{rel: sha(ROOT / rel) for rel in NEW_SOURCES}}
    start = dt.datetime.now(dt.timezone.utc)
    registration = {'status': 'REGISTERED_BEFORE_FITTING', 'campaign': plan['campaign'],
        'registered_at_utc': start.isoformat(), 'expires_at_utc': (start + dt.timedelta(days=14)).isoformat(),
        'user_authorization': plan['user_authorization'], 'sources': sources,
        'delay_until': plan['delayed_start'], 'monitor_experiments': plan['monitor_experiments_to_epoch30'],
        'resource_policy': plan['resource_policy'], 'monitor_policy': plan['monitor_policy'],
        'corruption': plan['conditioning_code_corruption'], 'active_seed': 82, 'deferred_seeds': [83],
        'arms': {}, 'manifest_sha256': {}, 'baseline_manifest_sha256': sha(ROOT / 'experiment-manifests/NCM-298.json'),
        'provenance_audit': 'Exact original guard passed: released parents, audited derivatives, training normalization and canonical held-recording aliases.',
        'confirmation_opened': False, 'final_test_opened': False}
    source_hash = hashlib.sha256(transformed_main().encode()).hexdigest()
    pending = []
    for seed in (82, 83):
        previous = None
        ids = []
        for index, base in enumerate(range(295, 299)):
            m = copy.deepcopy(read(ROOT / f'experiment-manifests/NCM-{base}.json'))
            eid = f'NCM-{327 + (seed - 82) * 4 + index}'
            m.update(experiment_id=eid, seed=seed, artifact_root=str(ROOT / 'artifacts' / eid),
                arm_set=plan['campaign'], sources=sources,
                principal_change=plan['principal_change'], user_authorization=plan['user_authorization'],
                conditioning_code_corruption=plan['conditioning_code_corruption'],
                transformed_main_sha256=source_hash, comparison_base_full_manifest='NCM-298',
                primary_metric=plan['primary_metric'], epoch_selection_override='experiment-plans/capability_matched_epoch_selection_v2.json',
                frozen_T5_comparator='experiment-plans/ncm_vs_t5_capability_matched_v1.json',
                telemetry_corruption_policy=plan['telemetry'])
            m['prerequisite'] = {'manifest': f'experiment-manifests/{previous}.json',
                'marker': str(ROOT / 'artifacts' / previous / 'gate_pass.json')} if previous else None
            for profile, key in [('native', 'wandb'), ('coarse12', 'coarse_wandb')]:
                m[key] = {**m[key], 'run_id': f'pnt-noada-cc10-v1-{profile}-s{seed}',
                    'run_name': f'PrincipledNCM | noADA COMBINED + conditioning-code corruption p10 | {profile} | seed{seed}'}
            # Use seed83's independently registered initializers, never seed82 state.
            if seed == 83:
                seed_base = read(ROOT / f'experiment-manifests/NCM-{base + 4}.json')
                m['initialization'] = seed_base['initialization']
            pending.append((ROOT / f'experiment-manifests/{eid}.json', m))
            ids.append(eid)
            previous = eid
        registration['arms'][str(seed)] = ids
    for path, m in pending:
        write_new(path, m)
        registration['manifest_sha256'][m['experiment_id']] = sha(path)
    write_new(destination, registration)
    print(json.dumps({'status': registration['status'], 'arms': registration['arms'],
                      'delay_until': registration['delay_until'], 'registration': str(destination)}, indent=2))


if __name__ == '__main__':
    main()
