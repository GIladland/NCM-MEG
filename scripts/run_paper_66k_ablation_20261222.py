"""Register, prove and train canonical 66k paper arms with one controlled change."""

import argparse
import gc
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import types

import numpy as np
import torch

import run_final_varsity_66k_late_ramp as parent
from brainncm.clean_development1026_20261211 import resize_function, technical_source
from brainncm.equal12_resident_execution_20261129 import ResidentObjects
from brainncm.final_varsity_66k_late_ramp_training import BASELINE_MANIFEST_SHA256, BASELINE_SOURCE_SHA256
from brainncm.paper_66k_ablation_20261222 import ARMS, COEFFICIENTS, ablated_namespace, coefficients, hide_slots
from proof_ada8_t5seq12_temp16_20261205 import NullRun
from run_66k_no_t5_training_20261222 import ALLOCATION_ROOT, PARENT_MANIFEST_SHA256, PARENT_WORK, bind

CAMPAIGN = ALLOCATION_ROOT / 'runs/paper_66k_ablations_20261222'
PROJECT = 'BrainNCM_66k_Ablations'
REFERENCE = 'ncm539-66842-s84-full-recipe-reference'
FILES = ('brainncm/paper_66k_ablation_20261222.py', 'scripts/run_paper_66k_ablation_20261222.py')


def run_id(arm):
    return f'ncm539-66842-s84-{arm}'


def source_for():
    from brainncm.clean_development1026_20261211 import production_source as native

    source = native(1026)
    if parent.source_sha(source) != BASELINE_SOURCE_SHA256:
        raise ValueError('The original 66k training source changed')
    before = "w=m['wandb'];run=wandb.init(entity=w['entity'],project=w['project'],id=w['run_id'],name=w['run_name'],group=m['experiment_group'],resume='allow',config=m)"
    after = "w=m['wandb'];run=wandb.init(entity=w['entity'],project=w['project'],id=w['run_id'],name=w['run_name'],group=m['experiment_group'],job_type='paper-ablation',tags=['seed84',m['ablation_arm']],resume='must' if resume.exists() else 'allow',config=public_config(m,identity))"
    if source.count(before) != 1:
        raise ValueError('The original W&B binding changed')
    source = source.replace(before, after)
    compile(source, '<canonical-66k-paper-ablation>', 'exec')
    return source


def public_config(manifest, identity):
    keys = ('ablation_arm', 'seed', 'training_rows', 'validation_rows', 'updates', 'full_epochs',
            'batch_size', 'optimizer', 'semantic_coefficients', 'experiment_group')
    values = {key: manifest[key] for key in keys}
    return {**values, 'training_objective': 'canonical_native_training', 'comparison_run_id': REFERENCE,
            'baseline_manifest_sha256': BASELINE_MANIFEST_SHA256, 'manifest_sha256': identity}


def namespace(manifest):
    result = ablated_namespace(parent.make_namespace(manifest), manifest['ablation_arm'])
    result['public_config'] = public_config
    return result


def verify_policy(arm):
    slots, no_ada, no_t5 = ARMS[arm]
    prefix = torch.ones(2, 512, 384, requires_grad=True)
    padding = (torch.arange(512)[None, :] >= 36).expand(2, -1)
    hidden, mask = hide_slots(prefix, padding, slots)
    initial_mask = padding.clone()
    if slots is not None:
        initial_mask[:, slice(*slots)] = True
    if not torch.equal(mask, initial_mask) or not torch.equal(hidden[~mask], prefix[~mask]):
        raise ValueError('Intervention changed a retained slot or its position')
    hidden.sum().backward()
    if slots is not None and torch.count_nonzero(prefix.grad[:, slice(*slots)]):
        raise ValueError('Gradient passed through a masked slot')
    weights = coefficients(arm)
    if (weights['primary'] == 0, weights['secondary'] == 0) != (no_ada, no_t5):
        raise ValueError('Intervention did not bind the exact loss policy')


def registered_parent():
    parent.read(PARENT_WORK / 'manifest.json', PARENT_MANIFEST_SHA256)
    relocated = parent.verify(PARENT_WORK)
    if (relocated['baseline_manifest_sha256'], relocated['training_rows'], relocated['validation_rows'],
            relocated['seed'], relocated['updates'], relocated['semantic_coefficients']) != (
            BASELINE_MANIFEST_SHA256, 66842, 1026, 84, 334240, COEFFICIENTS):
        raise ValueError('The relocated original baseline inputs changed')
    return relocated


def register():
    baseline = registered_parent()
    source_digest = parent.source_sha(source_for())
    files = {path: parent.sha(parent.ROOT / path) for path in FILES}
    registrations = {}
    for arm in ARMS:
        verify_policy(arm)
        work = CAMPAIGN / arm
        work.mkdir(mode=0o700, exist_ok=True)
        manifest = {**baseline, 'experiment_id': f'canonical-66k-{arm}', 'experiment_group': 'ncm539-full-recipe',
                    'ablation_arm': arm, 'artifact_root': str(work / 'training'),
                    'semantic_coefficients': coefficients(arm), 'transformed_main_sha256': source_digest,
                    'principal_change': f'Canonical paper ablation {arm}',
                    'sources': {**baseline['sources'], **files},
                    'wandb': {**baseline['wandb'], 'project': PROJECT, 'run_id': run_id(arm),
                              'run_name': f'66k | seed84 | {arm}'}}
        manifest.pop('late_ramp', None)
        if ARMS[arm][2]:
            manifest.pop('semantic_targets', None)
        namespace(manifest)
        path = work / 'manifest.json'
        owner = {'allocation': 'engs-asr', 'run_id': run_id(arm)}
        if path.exists():
            if parent.read(path) != manifest or parent.read(work / 'writer_owner.json') != owner:
                raise ValueError(f'Prior registration changed for {arm}')
        else:
            parent.save(path, manifest)
            parent.save(work / 'writer_owner.json', owner)
        registrations[arm] = {'manifest_sha256': parent.sha(path), 'wandb_run_id': run_id(arm)}
    parent.save(CAMPAIGN / 'registration.json', {
        'status': 'REGISTERED_FIVE_CANONICAL_66K_ARMS', 'arms': registrations, 'job_id': os.environ['SLURM_JOB_ID'],
        'baseline_manifest_sha256': BASELINE_MANIFEST_SHA256, 'mirror_run_id': REFERENCE,
        'source_sha256': source_digest})
    print('Registered five native-objective paper ablations', flush=True)


def validate(arm):
    work = CAMPAIGN / arm
    record = parent.read(CAMPAIGN / 'registration.json')['arms'][arm]
    manifest = parent.read(work / 'manifest.json', record['manifest_sha256'])
    parent.read(PARENT_WORK / 'manifest.json', PARENT_MANIFEST_SHA256)
    for file in FILES:
        if parent.sha(parent.ROOT / file) != manifest['sources'][file]:
            raise ValueError(f'Changed registered ablation source: {file}')
    if (manifest['ablation_arm'], manifest['wandb']['run_id'], manifest['transformed_main_sha256']) != (
            arm, run_id(arm), parent.source_sha(source_for())):
        raise ValueError('Unexpected ablation coordinates')
    return work, manifest


def verify_loss_and_route(folder, arm):
    _, no_ada, no_t5 = ARMS[arm]
    samples = [json.loads(line) for line in (folder / 'training_samples.jsonl').read_text().splitlines()]
    if len(samples) != 4:
        raise ValueError('Expected a telemetry sample for every proof update')
    for row in samples:
        components = row['components']
        if no_ada and (components['contrastive'] != 0 or components['weighted_contrastive'] != 0):
            raise ValueError('The ADA objective survived its intervention')
        if no_t5 and (components['secondary_contrastive'] != 0 or components['weighted_secondary_contrastive'] != 0):
            raise ValueError('The T5 objective survived its intervention')
    if arm == 'no-t5-family':
        diagnostic = parent.read(folder / 'secondary_route_shuffled_epoch_001.json')
        outputs = diagnostic['generated_panel']['outputs']
        if outputs['matched'] != outputs['secondary_route_shuffled']:
            raise ValueError('The disabled T5 prefix still affects native decoded text')


def prove(work, manifest):
    import train_principled as original

    arm = manifest['ablation_arm']
    verify_policy(arm)
    scratch = Path(os.environ.get('SLURM_TMPDIR') or os.environ.get('TMPDIR') or '/tmp')
    if not torch.cuda.is_available() or shutil.disk_usage(scratch).free < 4 * 2**30:
        raise ValueError('Proof requires an allocated GPU and room for two scratch resumes')
    definitions = namespace(manifest)
    asset = Path(manifest['data_root'])
    training = definitions['Rows'](asset / 'train', np.load(asset / 'capacity32_indices.npy', allow_pickle=False))
    if len(training) != 32:
        raise ValueError('Expected the frozen training32 proof panel')
    definitions['calculate_dev_objective'] = resize_function(definitions['calculate_dev_objective'])
    definitions['telemetry_row'] = resize_function(original.telemetry_row)
    source = technical_source(source_for())
    offline = types.ModuleType('wandb')
    offline.init = lambda **kwargs: NullRun()
    previous = sys.modules.get('wandb')
    sys.modules['wandb'] = offline
    try:
        with TemporaryDirectory(prefix='paper-66k-proof-', dir=scratch) as scratch_dir:
            root = Path(scratch_dir)
            maps = root / 'controls.json'
            parent.save(maps, original.maps_for(training))
            checkpoints, panels = [], []
            for label, ends in (('uninterrupted', [4]), ('split', [2, 4])):
                destination = root / label
                path = root / f'{label}.json'
                fixture = {**manifest, 'artifact_root': str(destination), 'phase': 'technical_training32',
                           'training_rows': 32, 'validation_rows': 32, 'updates': 4, 'segment_ends': ends,
                           'validation_controls_path': str(maps), 'cache_budget_bytes': 2 * 2**30}
                parent.save(path, fixture)
                resident = ResidentObjects(lambda folder, indices=None: training, definitions['Models'])
                bound = {**definitions, 'verify': lambda selected: parent.read(selected),
                         'Rows': resident.rows, 'Models': resident.model}
                for end in ends:
                    parent.run_segment(bound, source, path, end)
                result = parent.read(destination / 'result.json')
                if (result['status'] != 'COMPLETED_TECHNICAL4' or result['update'] != 4
                        or not all(result['gradient_seen'].values())):
                    raise ValueError('The exact four-update replay proof failed')
                verify_loss_and_route(destination, arm)
                checkpoints.append(torch.load(destination / 'resume.pt', map_location='cpu', weights_only=False))
                panels.append(parent.read(destination / 'validation1026_native_epoch_001.json'))
                del bound, resident
                gc.collect()
                torch.cuda.empty_cache()
            keys = ('models', 'optimizer', 'scheduler', 'state', 'python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng')
            if any(not parent.exact(checkpoints[0][key], checkpoints[1][key]) for key in keys):
                raise ValueError('Replay state changed after split resume')
            if any(panels[0][key] != panels[1][key] for key in ('outputs', 'control_maps')):
                raise ValueError('Replay decoding changed after split resume')
    finally:
        if previous is None:
            sys.modules.pop('wandb', None)
        else:
            sys.modules['wandb'] = previous
    parent.save(work / 'proof_pass.json', {
        'status': 'PASSED', 'manifest_sha256': parent.sha(work / 'manifest.json'),
        'gpu': torch.cuda.get_device_name(), 'job_id': os.environ['SLURM_JOB_ID'],
        'updates': 4, 'mask_losses_and_split_replay_verified': True})


def telemetry_readback(work, manifest):
    import math
    import time
    import wandb
    from brainncm.clean_development1026_20261211 import namespace as native_namespace

    panel = Path(manifest['artifact_root']) / 'validation1026_native_epoch_001.json'
    saved = parent.read(panel)
    identity = parent.sha(work / 'manifest.json')
    if (saved['manifest_sha256'], saved['epoch'], saved['update']) != (identity, 1, 8356):
        raise ValueError('Epoch-one native validation provenance changed')
    values = {key: value for key, value in native_namespace(1026)['telemetry_row'](saved, 1, 8356).items()
              if key.startswith(('validation1026/', 'validation1026_legacy_v1/'))}
    if len(values) != 102:
        raise ValueError('Canonical 1026 metric schema changed')
    tracking = manifest['wandb']
    path = '/'.join(tracking[k] for k in ('entity', 'project', 'run_id'))
    for _ in range(12):
        run = wandb.Api(timeout=30).run(path)
        rows = [p for p in run.scan_history(keys=['epoch', *values], page_size=100) if p['epoch'] == 1]
        if len(rows) == 1 and all(math.isclose(rows[0][k], value, rel_tol=1e-9, abs_tol=1e-11)
                                  for k, value in values.items()):
            parent.save(work / 'wandb_epoch01.json', {'status': 'VERIFIED_ONLINE', 'epoch': 1, 'rows': 1026,
                        'metrics_verified': 102, 'manifest_sha256': identity, 'run_url': run.url})
            return
        time.sleep(5)
    raise ValueError('Canonical W&B epoch-one history did not match the saved panel')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'prove', 'train', 'verify-wandb'))
    parser.add_argument('--arm', choices=tuple(ARMS))
    parser.add_argument('--start', type=int, default=0)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID', '').isdecimal():
        raise ValueError('Use allocated ARC compute')
    os.umask(0o077)
    if args.action == 'register':
        register()
        return
    work, manifest = validate(args.arm)
    if args.action == 'prove':
        prove(work, manifest)
    elif args.action == 'verify-wandb':
        telemetry_readback(work, manifest)
    else:
        if not parent.read(work / 'proof_pass.json').get('mask_losses_and_split_replay_verified'):
            raise ValueError('The actual no-family replay proof must pass before training')
        bind(parent.train, make_namespace=namespace, source_for=source_for,
             RUN_ID=run_id(args.arm))(work, manifest, args.start)


if __name__ == '__main__':
    main()
