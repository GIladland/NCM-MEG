#!/usr/bin/env python3
"""Register four independent contrastive CC10 stages before fitting."""
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
OUT = ROOT / 'campaign-status/contrastive_code_corruption_20261115'
PLAN = 'experiment-plans/contrastive_code_corruption_v1.json'
SOURCES = [PLAN,
    'brainncm/conditioning_code_corruption.py',
    'brainncm/contrastive_code_corruption_runtime.py',
    'brainncm/contrastive_code_corruption_source.py',
    'scripts/train_contrastive_code_corruption.py',
    'scripts/register_contrastive_code_corruption.py',
    'scripts/dispatch_contrastive_code_corruption.py',
    'scripts/submit_contrastive_code_corruption.py',
    'tests/test_contrastive_code_corruption.py',
    'tests/test_conditioning_code_corruption.py', 'tests/test_epoch30_code_corruption.py',
    'tests/test_loss_dynamics_v2.py',
    'submit-jobs/contrastive_corruption_model.sbatch',
    'submit-jobs/contrastive_corruption_route.sbatch',
    'submit-jobs/contrastive_corruption_preflight.sbatch',
    'scripts/register_code_corruption.py', 'scripts/monitor_epoch30_code_corruption.py',
    'brainncm/loss_dynamics_v2.py', 'brainncm/loss_dynamics_source.py',
    'experiment-plans/loss_dynamics_v2.json',
    'experiment-plans/capability_matched_epoch_selection_v2.json',
    'experiment-plans/ncm_vs_t5_capability_matched_v2.json']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    from register_code_corruption import provenance_verify
    from brainncm.contrastive_code_corruption_source import transformed_main
    from brainncm.loss_dynamics_v2 import validate_future_manifest
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'registration.json').exists():
        raise FileExistsError('Existing registration must be preserved')
    for number in range(339, 343):
        if (ROOT / f'experiment-manifests/NCM-{number}.json').exists():
            raise FileExistsError(f'NCM-{number} already allocated')
    if shutil.disk_usage(ROOT / 'artifacts').free < 256 * 1024**3:
        raise ValueError('Existing256GiB submission storage reserve unavailable')
    command = [sys.executable, '-m', 'unittest',
        'tests.test_contrastive_code_corruption', 'tests.test_conditioning_code_corruption',
        'tests.test_epoch30_code_corruption', 'tests.test_loss_dynamics_v2',
        'tests.test_contrastive_only']
    checked = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    preflight = {'status': 'PASSED' if checked.returncode == 0 else 'FAILED',
        'at_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'command': command,
        'stdout': checked.stdout, 'stderr': checked.stderr,
        'scientific_optimizer_updates': 0, 'new_generations': 0}
    receipt = OUT / 'preflight.json'
    if receipt.exists():
        n = len(list(OUT.glob('preflight_attempt_*.json'))) + 1
        shutil.copyfile(receipt, OUT / f'preflight_attempt_{n:02d}.json')
    receipt.write_text(json.dumps(preflight, indent=2, sort_keys=True)+'\n')
    if checked.returncode:
        raise ValueError('CPU protocol preflight failed: ' + checked.stderr)
    baseline = provenance_verify(ROOT / 'experiment-manifests/NCM-319.json')
    plan = read(ROOT / PLAN)
    comparator = read(ROOT / plan['T5_comparator_policy'])
    fixed = comparator['frozen_T5_comparator']
    if (fixed['epoch'], fixed['update']) != (32, 44384):
        raise ValueError('User-designated T5 comparator changed')
    if sha(ROOT / fixed['panel_path']) != fixed['panel_sha256']:
        raise ValueError('Frozen T5 development panel changed')
    sources = {**baseline['sources'], **{rel: sha(ROOT / rel) for rel in SOURCES}}
    digest = hashlib.sha256(transformed_main().encode()).hexdigest()
    registration = {
        'status': 'REGISTERED_BEFORE_FITTING', 'campaign': plan['campaign'],
        'at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'user_authorization': plan['user_authorization'], 'sources': sources,
        'arms': {'82': [f'NCM-{n}' for n in range(339, 343)]},
        'active_seed': 82, 'deferred_seeds': [83],
        'resource_policy': plan['resource_policy'], 'manifest_sha256': {},
        'baseline_manifest': 'experiment-manifests/NCM-322.json',
        'baseline_manifest_sha256': sha(ROOT / 'experiment-manifests/NCM-322.json'),
        'complete_lineage_provenance_guard': 'Original NCM261 released-ancestor, canonical recording/window/cache/normalization and source guard passed. Repeated before every submission and at worker start.',
        'old_noADA_CC10': 'Still deferred with unmet NCM298 epoch30 prerequisite; not modified or reused.',
        'confirmation_opened': False, 'final_test_opened': False,
    }
    pending = []
    previous = None
    for number, base in zip(range(339, 343), range(319, 323)):
        m = copy.deepcopy(read(ROOT / f'experiment-manifests/NCM-{base}.json'))
        eid = f'NCM-{number}'
        m.update(experiment_id=eid, family='CONTRASTIVE_CC10', arm_set=plan['campaign'],
            seed=82, artifact_root=str(ROOT / 'artifacts' / eid), sources=sources,
            principal_change=plan['principal_change'], user_authorization=plan['user_authorization'],
            conditioning_code_corruption=plan['conditioning_code_corruption'],
            transformed_main_sha256=digest, comparison_base_full_manifest='NCM-322',
            primary_metric=plan['selection'],
            epoch_selection_override='experiment-plans/capability_matched_epoch_selection_v2.json',
            frozen_T5_comparator=plan['T5_comparator_policy'],
            trainable_parameter_groups=['conformer', 'bridge', 'decoder', 'head'],
            telemetry_corruption_policy=plan['telemetry'])
        m['prerequisite'] = {'manifest': f'experiment-manifests/{previous}.json',
            'marker': str(ROOT / 'artifacts' / previous / 'gate_pass.json')} if previous else None
        for profile, key in [('native', 'wandb'), ('coarse12', 'coarse_wandb')]:
            m[key] = {**m[key], 'run_id': f'pnt-contrastive-cc10-v1-{profile}-s82',
                'run_name': f'PrincipledNCM | ADA contrastive only + conditioning-code corruption p10 | {profile} | seed82'}
        weights = dict(sorted(plan['objective'].items()))
        m['loss_telemetry'] = {
            'schema': 'loss_dynamics_v2', 'sample_every_updates': 50,
            'sample_namespace': 'loss_sampled', 'epoch_namespace': 'loss_dynamics',
            'epoch_scope': 'complete_training_epoch',
            'validation_scope': 'complete_registered_development_population',
            'source': 'brainncm/loss_dynamics_v2.py',
            'trainer_source': 'scripts/train_contrastive_code_corruption.py',
            'component_weights': weights, 'raw_and_weighted_components': list(weights),
            'model_kind': 'ncm', 'ncm_level_count': 9, 'wandb_epoch_aliases': True,
        }
        validate_future_manifest(m, ROOT)
        pending.append((ROOT / f'experiment-manifests/{eid}.json', m))
        previous = eid
    for path, manifest in pending:
        with path.open('x') as stream:
            stream.write(json.dumps(manifest, indent=2, sort_keys=True)+'\n')
        registration['manifest_sha256'][manifest['experiment_id']] = sha(path)
    with (OUT / 'registration.json').open('x') as stream:
        stream.write(json.dumps(registration, indent=2, sort_keys=True)+'\n')
    print(json.dumps({'status': registration['status'], 'arms': registration['arms'],
                      'manifest_sha256': registration['manifest_sha256']}, indent=2))


if __name__ == '__main__':
    main()
