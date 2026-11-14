#!/usr/bin/env python3
"""Register dual-encoder independent stages before any scientific fitting."""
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
OUT = ROOT / 'campaign-status/dual_encoder_parallel_20261114'
PLAN = 'experiment-plans/dual_encoder_parallel_v1.json'
SOURCES = [PLAN, 'experiment-plans/dual_encoder_after_contrastive_v1.json',
    'brainncm/dual_encoder_runtime.py', 'brainncm/dual_encoder_source.py',
    'scripts/train_dual_encoder.py', 'scripts/register_dual_encoder.py',
    'scripts/dispatch_dual_encoder.py', 'tests/test_dual_encoder.py',
    'submit-jobs/dual_encoder_model.sbatch', 'submit-jobs/dual_encoder_route.sbatch',
    'submit-jobs/dual_encoder_preflight.sbatch', 'scripts/train_principled_loss_v2.py',
    'brainncm/loss_dynamics_v2.py', 'brainncm/loss_dynamics_source.py',
    'experiment-plans/loss_dynamics_v2.json', 'scripts/register_code_corruption.py',
    'scripts/monitor_epoch30_code_corruption.py',
    'experiment-plans/capability_matched_epoch_selection_v2.json',
    'experiment-plans/ncm_vs_t5_capability_matched_v1.json']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''): h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    from register_code_corruption import provenance_verify
    from brainncm.dual_encoder_source import transformed_main
    from brainncm.loss_dynamics_v2 import validate_future_manifest
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'registration.json').exists(): raise FileExistsError('Registration already exists')
    previous_preflight = OUT / 'preflight.json'
    if previous_preflight.exists():
        attempt = len(list(OUT.glob('preflight_attempt_*.json'))) + 1
        shutil.copyfile(previous_preflight, OUT / f'preflight_attempt_{attempt:02d}.json')
    for number in range(335, 339):
        if (ROOT / f'experiment-manifests/NCM-{number}.json').exists():
            raise FileExistsError(f'NCM-{number} is already allocated')
    if shutil.disk_usage(ROOT / 'artifacts').free < 256 * 1024**3:
        raise ValueError('Registration requires the existing256GiB storage reserve')
    test_command = [sys.executable, '-m', 'unittest', 'tests.test_dual_encoder',
                    'tests.test_loss_dynamics_v2', 'tests.test_contrastive_only']
    checked = subprocess.run(test_command, cwd=ROOT, text=True, capture_output=True)
    preflight = {'status': 'PASSED' if checked.returncode == 0 else 'FAILED',
        'at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'command': test_command, 'stdout': checked.stdout, 'stderr': checked.stderr,
        'scientific_optimizer_updates': 0, 'new_generations': 0}
    (OUT / 'preflight.json').write_text(json.dumps(preflight, indent=2, sort_keys=True)+'\n')
    if checked.returncode:
        raise ValueError('Dual-encoder CPU preflight failed: '+checked.stderr)
    base = provenance_verify(ROOT / 'experiment-manifests/NCM-319.json')
    plan = read(ROOT / PLAN)
    sources = {**base['sources'], **{p: sha(ROOT / p) for p in SOURCES}}
    digest = hashlib.sha256(transformed_main().encode()).hexdigest()
    registration = {
        'status': 'REGISTERED_BEFORE_FITTING', 'campaign': plan['campaign'],
        'at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'user_authorization': plan['user_authorization'], 'sources': sources,
        'arms': {'82': [f'NCM-{i}' for i in range(335, 339)]},
        'active_seed': 82, 'deferred_seeds': [83],
        'resource_policy': plan['resource_policy'], 'manifest_sha256': {},
        'complete_lineage_provenance_guard': 'Original NCM261 ancestor, recording/window/normalization/derivative and source guard passed before registration and repeats for every submission and worker.',
        'confirmation_opened': False, 'final_test_opened': False,
    }
    pending = []
    previous = None
    for number, baseline in zip(range(335, 339), range(319, 323)):
        m = copy.deepcopy(read(ROOT / f'experiment-manifests/NCM-{baseline}.json'))
        eid = f'NCM-{number}'
        m.update(experiment_id=eid, family='DUAL_CONTRASTIVE', arm_set=plan['campaign'],
            seed=82, artifact_root=str(ROOT / 'artifacts' / eid), sources=sources,
            principal_change=plan['principal_change'], user_authorization=plan['user_authorization'],
            transformed_main_sha256=digest, comparison_base_full_manifest='NCM-322',
            primary_metric=plan['selection'], epoch_selection_override='experiment-plans/capability_matched_epoch_selection_v2.json',
            frozen_T5_comparator='experiment-plans/ncm_vs_t5_capability_matched_v1.json',
            trainable_parameter_groups=['conformer_semantic','conformer_temporal','bridge','decoder','strict_word_head'],
            frozen_unused_modules=['temporal.pool_attn','temporal.output_norm','temporal.output','temporal.projection_head','temporal.query'],
            dual_encoder_contract=plan['gradient_routing'], capacity_caveat=plan['capacity_caveat'])
        m['prerequisite'] = {'manifest': f'experiment-manifests/{previous}.json',
            'marker': str(ROOT / 'artifacts' / previous / 'gate_pass.json')} if previous else None
        for profile, key in [('native','wandb'),('coarse12','coarse_wandb')]:
            m[key] = {**m[key], 'run_id': f'pnt-dual-encoder-v1-{profile}-s82',
                'run_name': f'PrincipledNCM | dual semantic+temporal | ADA contrastive only | {profile} | seed82'}
        weights = dict(sorted(plan['objective'].items()))
        m['loss_telemetry'] = {
            'schema': 'loss_dynamics_v2', 'sample_every_updates':50,
            'sample_namespace':'loss_sampled', 'epoch_namespace':'loss_dynamics',
            'epoch_scope':'complete_training_epoch',
            'validation_scope':'complete_registered_development_population',
            'source':'brainncm/loss_dynamics_v2.py', 'trainer_source':'scripts/train_dual_encoder.py',
            'component_weights':weights, 'raw_and_weighted_components':list(weights),
            'model_kind':'ncm', 'ncm_level_count':9, 'wandb_epoch_aliases':True,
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
    print(json.dumps({'status':registration['status'],'arms':registration['arms'],
                      'manifest_sha256':registration['manifest_sha256']},indent=2))


if __name__ == '__main__': main()
