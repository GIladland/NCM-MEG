"""Run the matched 40-epoch 66k recipe at 75% of the auxiliary contrastive weights."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path

import control_paper_66k_ablations_20261222 as controller
import run_paper_66k_ablation_20261222 as paper
from brainncm.ada8_t5seq12_temp16_20261205 import prepare_training as prepare_native
from run_66k_no_t5_training_20261222 import bind


ARM = 'contrastive-075'
RUN_ID = paper.run_id(ARM)
CAMPAIGN = paper.ALLOCATION_ROOT / 'runs/66k_contrastive_075_telemetry_20261223'
WORK = CAMPAIGN / ARM
REGISTER = CAMPAIGN / 'registration.json'
STATE = CAMPAIGN / 'state.json'
LEDGER = CAMPAIGN / 'controller.json'
SOURCE = 'scripts/run_66k_contrastive_075_telemetry_20261223.py'
SCALE = 0.75
WEIGHTS = {name: weight * SCALE for name, weight in paper.COEFFICIENTS.items()}


def prepare_training(models, train, manifest, out, identity):
    if manifest['semantic_coefficients'] != WEIGHTS:
        raise ValueError('Expected both contrastive coefficients at 75% of the native weights')
    calibrated = {**manifest, 'semantic_coefficients': paper.COEFFICIENTS}
    cache_receipt = prepare_native(models, train, calibrated, out, identity)
    if models.semantic_coefficients != paper.COEFFICIENTS:
        raise ValueError('Canonical calibration did not replay')
    models.semantic_coefficients = dict(WEIGHTS)
    return cache_receipt


def public_config(manifest, identity):
    return {**paper.public_config(manifest, identity),
            'contrastive_multiplier': SCALE, 'baseline_semantic_coefficients': paper.COEFFICIENTS}


def namespace(manifest):
    return {**paper.parent.make_namespace(manifest),
            'prepare_training': prepare_training, 'public_config': public_config}


def check_policy(arm):
    if arm != ARM or not all(0 < WEIGHTS[key] < value for key, value in paper.COEFFICIENTS.items()):
        raise ValueError('Unexpected contrastive intervention')


def check_losses(folder, arm):
    check_policy(arm)
    samples = [json.loads(line) for line in (folder / 'training_samples.jsonl').read_text().splitlines()]
    if len(samples) != 4:
        raise ValueError('Expected one loss record per proof update')
    for sample in samples:
        components = sample['components']
        for key, loss in (('primary', 'contrastive'), ('secondary', 'secondary_contrastive')):
            raw = components[loss]
            if not math.isfinite(raw) or raw <= 0 or not math.isclose(
                    components['weighted_' + loss], WEIGHTS[key] * raw, rel_tol=1e-7, abs_tol=1e-9):
                raise ValueError(f'Proof did not bind the reduced {key} loss')
    print('Verified both 0.75-weight contrastive terms at all four proof updates', flush=True)


def register():
    baseline = paper.registered_parent()
    if baseline['full_epochs'] != 40 or baseline['phase'] != 'full':
        raise ValueError('Expected the complete 40-epoch canonical training schedule')
    check_policy(ARM)
    digest = paper.parent.source_sha(paper.source_for())
    files = {path: paper.parent.sha(paper.parent.ROOT / path) for path in (*paper.FILES, SOURCE)}
    manifest = {**baseline, 'ablation_arm': ARM, 'experiment_id': 'canonical-66k-contrastive-075',
                'experiment_group': 'ncm539-full-recipe', 'artifact_root': str(WORK / 'training'),
                'semantic_coefficients': WEIGHTS, 'transformed_main_sha256': digest,
                'principal_change': 'Multiply both contrastive coefficients by 0.75',
                'sources': {**baseline['sources'], **files},
                'wandb': {**baseline['wandb'], 'project': paper.PROJECT, 'run_id': RUN_ID,
                          'run_name': 'T5 scaling | 66,842 | seed84 | 0.75x contrastive'}}
    telemetry = baseline['loss_telemetry']
    manifest['loss_telemetry'] = {
        **telemetry,
        'component_weights': {**telemetry['component_weights'],
                              'contrastive': WEIGHTS['primary'],
                              'secondary_contrastive': WEIGHTS['secondary']},
    }
    manifest.pop('late_ramp', None)
    namespace(manifest)
    WORK.mkdir(mode=0o700, exist_ok=True)
    path = WORK / 'manifest.json'
    owner = {'allocation': 'engs-asr', 'run_id': RUN_ID}
    if path.exists():
        if paper.parent.read(path) != manifest or paper.parent.read(WORK / 'writer_owner.json') != owner:
            raise ValueError('Existing low-contrastive registration has different contents')
    else:
        paper.parent.save(path, manifest)
        paper.parent.save(WORK / 'writer_owner.json', owner)
    paper.parent.save(REGISTER, {'status': 'REGISTERED_CONTRASTIVE_075_TELEMETRY_CORRECTED',
                      'job_id': os.environ['SLURM_JOB_ID'],
                      'arms': {ARM: {'manifest_sha256': paper.parent.sha(path), 'wandb_run_id': RUN_ID}}})


def worker(action, start):
    manifest_path = WORK / 'manifest.json'
    registered = paper.parent.read(REGISTER)['arms'][ARM]
    manifest = paper.parent.read(manifest_path, registered['manifest_sha256'])
    paper.parent.read(paper.PARENT_WORK / 'manifest.json', paper.PARENT_MANIFEST_SHA256)
    for path, expected in manifest['sources'].items():
        if paper.parent.sha(paper.parent.ROOT / path) != expected:
            raise ValueError(f'Changed registered source {path}')
    if (manifest['wandb']['run_id'], manifest['semantic_coefficients'], manifest['transformed_main_sha256']) != (
            RUN_ID, WEIGHTS, paper.parent.source_sha(paper.source_for())):
        raise ValueError('Low-contrastive run identity changed')
    if action == 'prove':
        bind(paper.prove, namespace=namespace, verify_policy=check_policy,
             verify_loss_and_route=check_losses)(WORK, manifest)
    elif action == 'verify-wandb':
        paper.telemetry_readback(WORK, manifest)
    else:
        receipt = paper.parent.read(WORK / 'proof_pass.json')
        if not receipt.get('mask_losses_and_split_replay_verified'):
            raise ValueError('Exact replay and weight checks must pass first')
        bind(paper.parent.train, make_namespace=namespace, source_for=paper.source_for,
             RUN_ID=RUN_ID)(WORK, manifest, start)


def submit_worker(arm, action, at=0, gpu=None):
    if arm != ARM:
        raise ValueError('Unexpected lower-contrastive run')
    args = [str(Path(__file__).resolve()), action]
    options = ['--no-requeue']
    if action == 'prove':
        options += ['--cpus-per-task=4', '--mem=48G', '--time=01:00:00', '--time-min=00:20:00',
                    *controller.GPU_OPTIONS]
    elif action == 'train':
        gres, feature = controller.TYPES[gpu]
        options += [f'--gres=gpu:{gres}:1', f'--constraint={feature}', '--cpus-per-task=4',
                    '--mem=192G', '--time=12:00:00', '--time-min=03:00:00']
        args += ['--start', str(at)]
    else:
        options += ['--cpus-per-task=1', '--mem=8G', '--time=00:15:00']
    return submit(f'final-varsity-66k-contrastive-075-{action}', args, options)


submit = bind(controller.submit, CAMPAIGN=CAMPAIGN)
advance = bind(controller.advance, CAMPAIGN=CAMPAIGN, submit_arm=submit_worker)


def submit_controller(_name, args, options):
    return submit('final-varsity-66k-contrastive-075-controller', args, options)


next_controller = bind(controller.next_controller, __file__=__file__, CONTROLLER=LEDGER, submit=submit_controller)


def tick():
    with controller.LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        states = paper.parent.read(STATE) if STATE.exists() else {ARM: {}}
        advance(ARM, states[ARM], paper.parent.read(REGISTER)['arms'])
        paper.parent.save(STATE, states)
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('arm', 'watch', 'prove', 'train', 'verify-wandb'))
    parser.add_argument('--start', type=int, default=0)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID', '').isdecimal():
        raise ValueError('Use allocated ARC compute')
    os.umask(0o077)
    if args.action == 'arm':
        if LEDGER.exists():
            raise FileExistsError(LEDGER)
        register()
    if args.action in {'arm', 'watch'}:
        # The shared controller supplies the bounded callback budget and polling loop.
        bind(controller.main, CONTROLLER=LEDGER, tick=tick, next_controller=next_controller)()
    else:
        worker(args.action, args.start)


if __name__ == '__main__':
    main()
