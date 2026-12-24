"""Run the native winning T5-NCM recipe on the registered Podcast split."""

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from register_code_corruption import read, sha, write_new

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'artifacts/podcast_t5_ncm_20261221'
WORK = ROOT / 'campaign-status/podcast_t5_ncm_training_20261221'
DEST = ROOT / 'artifacts/podcast-t5-ncm-s84'
PARENT = ROOT / 'experiment-manifests/NCM-520.json'
MANIFEST = WORK / 'manifest.json'
EPOCHS = 40
DEV = 758
TRAIN = 5142
STEPS = math.ceil(TRAIN / 8)
TOTAL = EPOCHS * STEPS
ENDS = [STEPS, *range(2500, TOTAL, 2500), TOTAL]
FLOOR = 34 * 2**30
RUN_ID = 'libribrain-podcast-t5-ncm-native-s84-v1'


def storage_needed(start, end):
    # Measured probe sizes were 1.307 GB per resume and 0.437 GB per snapshot.
    # Reserve both copies during the atomic replacement, plus the new snapshots.
    new_epochs = end // STEPS - start // STEPS
    return FLOOR + 2_650_000_000 + new_epochs * 450_000_000 + 128 * 2**20


def sources():
    from brainncm.t5_scaling_runtime_20261207 import production_source
    from proof_ada8_t5seq12_temp16_20261205 import technical_source
    base = production_source(278)
    return base.replace('278', str(DEV)), technical_source(base).replace('validation278', 'validation32')


def namespace(rows):
    from brainncm import t5_scaling_runtime_20261207 as training
    from brainncm.principled_runtime import telemetry_row as legacy
    from brainncm.resume_loader_rng_20261210 import loader_factory

    result = training.namespace(rows)
    if rows == DEV:
        scorer = training.composed_function(training.score_outputs, [('1027', str(rows))], 'podcast-score')
        route = result['calculate_secondary_route_diagnostic']
        result['score_outputs'] = scorer
        result['calculate_secondary_route_diagnostic'] = training.compile_function(
            inspect.getsource(route), {**route.__globals__, 'score_outputs': scorer}, 'podcast-route-score')
    old = training.composed_function(legacy, [('278', str(rows))], 'podcast-legacy-telemetry')
    telemetry = result['telemetry_row']
    source = inspect.getsource(telemetry).replace('1027', str(rows))
    result['telemetry_row'] = training.compile_function(
        source, {**telemetry.__globals__, 'legacy_telemetry': old}, 'podcast-telemetry')
    result['DataLoader'] = loader_factory(result['DataLoader'], False)
    return result


def bound_parent():
    parent = read(PARENT)
    if parent['seed'] != 84 or parent['family'] != 'ADA8_T5SEQ12_TEMP16_CC05_NOAUX':
        raise ValueError('Unrecognized winning recipe')
    for name, digest in parent['sources'].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f'Winning recipe source changed: {name}')
    return parent


def checked_data():
    ready = read(ASSET / 'READY.json')
    if (ready['status'] != 'PASSED' or ready['rows'] != {'training': TRAIN, 'development': DEV}
            or ready['confirmation_opened']):
        raise ValueError('Unreleased or foreign Podcast inputs')
    for name, digest in ready['files'].items():
        if sha(ASSET / name) != digest:
            raise ValueError(f'Podcast asset changed: {name}')


def initial_manifest(calibration):
    parent = bound_parent()
    ready = ASSET / 'READY.json'
    main, _ = sources()
    weights = {**parent['loss_telemetry']['component_weights'], 'contrastive': calibration['coefficients']['primary'],
               'secondary_contrastive': calibration['coefficients']['secondary']}
    return {**parent, 'experiment_id': 'libribrain-podcast-t5-ncm-native-s84-v1', 'artifact_root': str(DEST),
            'data_root': str(ASSET), 'asset_ready_sha256': sha(ready), 'prerequisite': None,
            'validation_controls_path': str(ASSET / 'validation_controls.json'),
            'semantic_targets': read(ASSET / 'semantic_targets.json'), 'semantic_coefficients': calibration['coefficients'],
            'semantic_calibration': {'path': str(WORK / 'calibration.json'), 'sha256': sha(WORK / 'calibration.json')},
            'loss_telemetry': {**parent['loss_telemetry'], 'component_weights': weights},
            'teacher_comparison': 'native', 'experiment_group': 'LibriBrain PODCAST', 'phase': 'full',
            'updates': TOTAL, 'segment_ends': ENDS, 'training_rows': TRAIN, 'validation_rows': DEV, 'full_epochs': EPOCHS,
            'transformed_main_sha256': hashlib.sha256(main.encode()).hexdigest(), 'worker_sha256': sha(__file__),
            'parent_manifest_sha256': sha(PARENT), 'confirmation_path': None,
            'initialization': 'Fresh seed 84, released XSum initialization, training-only 32-row calibration',
            'wandb': {**parent['wandb'], 'run_id': RUN_ID, 'run_name': 'LibriBrain PODCAST | T5 NCM | seed84',
                      'namespace': f'validation{DEV}', 'expected_rows': DEV}}


def proof(folder=None):
    import numpy as np
    import torch
    import train_principled as prior
    from brainncm.equal12_resident_execution_20261129 import ResidentObjects
    from proof_ada8_t5seq12_temp16_20261205 import NullRun, verify_corruption_route
    from run_final_varsity_66k_late_ramp import exact, run_segment
    from varsity_worker_20261205 import calibrate
    from unittest.mock import patch

    checked_data()
    parent = bound_parent()
    WORK.mkdir(exist_ok=True)
    folder = folder or WORK / 'proof'
    folder.mkdir()
    rows = prior.Rows(ASSET / 'train', np.load(ASSET / 'capacity32_indices.npy', allow_pickle=False))
    n = namespace(32)
    n['set_seed'](84)
    model = n['Models'](parent['family'], 84, ROOT, read(ASSET / 'vocabulary.json')['words'], torch.device('cuda'))
    calibration_inputs = {**parent, 'semantic_targets': read(ASSET / 'semantic_targets.json')}
    calibrate({'recipe': 'ada8_t5seq12_temp16', 'seed': 84,
               'manifest_sha256': sha(ASSET / 'READY.json')}, calibration_inputs, rows, model, WORK)
    manifest = initial_manifest(read(WORK / 'calibration.json'))
    inputs, _, _, lengths = prior.collate([rows[0], rows[1]])
    with torch.no_grad():
        prediction = model.predict(inputs, lengths)
        teacher = model.labels(rows.sentences[:2])
    corruption = verify_corruption_route(model, prediction, teacher)
    del model, prediction, teacher
    torch.cuda.empty_cache()
    write_new(MANIFEST, manifest)
    maps = folder / 'controls.json'
    write_new(maps, prior.maps_for(rows))
    _, source = sources()
    checkpoints = []
    outputs = []
    with patch('wandb.init', side_effect=lambda **_: NullRun()):
        for name, ends in (('uninterrupted', [4]), ('split', [2, 4])):
            dest = folder / name
            fixture = folder / f'{name}.json'
            write_new(fixture, {**manifest, 'artifact_root': str(dest), 'training_rows': 32, 'validation_rows': 32,
                                'phase': 'technical_training32', 'updates': 4, 'segment_ends': ends,
                                'validation_controls_path': str(maps), 'cache_budget_bytes': 2 * 2**30})
            resident = ResidentObjects(lambda folder, indices=None: rows, n['Models'])
            bound = {**n, 'Rows': resident.rows, 'Models': resident.model, 'verify': lambda path: read(path)}
            for end in ends:
                run_segment(bound, source, fixture, end)
            result = read(dest / 'result.json')
            if result['status'] != 'COMPLETED_TECHNICAL4' or not all(result['gradient_seen'].values()):
                raise ValueError('The actual training32 proof did not complete')
            checkpoints.append(torch.load(dest / 'resume.pt', map_location='cpu', weights_only=False))
            panel = read(dest / 'validation32_native_epoch_001.json')
            outputs.append((panel['outputs'], panel['control_maps']))
            del resident, bound
            torch.cuda.empty_cache()
    keys = ('models', 'optimizer', 'scheduler', 'state', 'python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng')
    if outputs[0] != outputs[1] or any(not exact(checkpoints[0][key], checkpoints[1][key]) for key in keys):
        raise ValueError('Training-only four-update split replay differs')
    write_new(WORK / 'proof_pass.json', {'status': 'PASSED', 'manifest_sha256': sha(MANIFEST),
              'job': os.environ['SLURM_JOB_ID'], 'gpu': torch.cuda.get_device_name(),
              'held_opened': False, 'updates': 4, 'corruption': corruption,
              'technical_result_sha256': {name: sha(folder / name / 'result.json')
                                          for name in ('uninterrupted', 'split')}})


def train(start):
    import torch
    from brainncm.equal12_resident_execution_20261129 import ResidentObjects
    from run_final_varsity_66k_late_ramp import run_segment

    checked_data()
    bound_parent()
    identity = sha(MANIFEST)
    manifest = read(MANIFEST)
    if os.environ.get('WANDB_MODE') != 'online' or manifest['wandb']['run_id'] != RUN_ID:
        raise ValueError('Full Podcast training requires the registered online W&B run')
    proof_receipt = read(WORK / 'proof_pass.json')
    source, _ = sources()
    if (proof_receipt['status'] != 'PASSED' or proof_receipt['manifest_sha256'] != identity
            or proof_receipt['gpu'] != torch.cuda.get_device_name()
            or manifest['worker_sha256'] != sha(__file__) or manifest['parent_manifest_sha256'] != sha(PARENT)
            or manifest['asset_ready_sha256'] != sha(ASSET / 'READY.json')
            or manifest['transformed_main_sha256'] != hashlib.sha256(source.encode()).hexdigest()):
        raise ValueError('Podcast proof, allocation or registered source differs')
    end = ENDS[[0, *ENDS].index(start)]
    if shutil.disk_usage(ROOT).free < storage_needed(start, end):
        raise ValueError('Storage headroom is below the checkpoint floor')
    n = namespace(DEV)
    resident = ResidentObjects(n['Rows'], n['Models'])
    n.update(Rows=resident.rows, Models=resident.model, verify=lambda path: manifest)
    run_segment(n, source, MANIFEST, end)
    record = read(DEST / ('result.json' if end == TOTAL else f'SEGMENT_{end:06d}.json'))
    if (record['manifest_sha256'], record['update']) != (identity, end):
        raise ValueError('Expected the next committed Podcast segment')
    write_new(WORK / f'segment_{end:06d}.json', {'job': os.environ['SLURM_JOB_ID'], 'update': end,
              'manifest_sha256': identity, 'status': record['status'], 'utc': datetime.now(timezone.utc).isoformat()})


def verify_wandb():
    import wandb

    manifest = read(MANIFEST)
    tracking = manifest['wandb']
    update = math.ceil(TRAIN / 8)
    panel_path = DEST / f'validation{DEV}_native_epoch_001.json'
    panel = read(panel_path)
    if (tracking['run_id'] != RUN_ID or tracking['namespace'] != f'validation{DEV}'
            or panel['rows'] != DEV or (panel['manifest_sha256'], panel['epoch'], panel['update']) != (
                sha(MANIFEST), 1, update)):
        raise ValueError('First Podcast panel does not match the registered online run')
    expected = namespace(DEV)['telemetry_row'](panel, 1, update)
    path = '/'.join(tracking[key] for key in ('entity', 'project', 'run_id'))
    run = wandb.Api(timeout=40).run(path)
    count = 0
    for prefix in (f'validation{DEV}/', f'validation{DEV}_legacy_v1/'):
        values = {key: value for key, value in expected.items() if key.startswith(prefix)}
        if not values:
            raise ValueError(f'No validation metrics for {prefix}')
        rows = [row for row in run.scan_history(keys=['epoch', 'optimizer_update', *values], page_size=100)
                if row['epoch'] == 1]
        if (len(rows) != 1 or rows[0]['optimizer_update'] != update or any(
                not math.isclose(rows[0][key], value, rel_tol=1e-9, abs_tol=1e-10)
                for key, value in values.items())):
            raise ValueError(f'First-epoch online history differs for {prefix}')
        count += len(values)
    receipt = {'status': 'VERIFIED_ONLINE', 'wandb_path': path, 'wandb_url': run.url, 'epoch': 1,
               'optimizer_update': update, 'rows': DEV, 'metrics_verified': count,
               'manifest_sha256': sha(MANIFEST), 'panel_sha256': sha(panel_path)}
    write_new(WORK / 'wandb_epoch01.json', receipt)
    print(receipt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'proof', 'train', 'verify-wandb'))
    parser.add_argument('--start', type=int, default=0)
    args = parser.parse_args()
    if args.action == 'check':
        for rows, source in zip((DEV, 32), sources(), strict=True):
            compile(source, f'<podcast-{rows}>', 'exec')
            namespace(rows)
        print(f'Compiled Podcast production and proof for {TRAIN} training and {DEV} validation rows')
        return
    if not os.environ.get('SLURM_JOB_ID', '').isdecimal():
        raise ValueError('Use allocated ARC compute')
    if args.action == 'verify-wandb':
        verify_wandb()
        return
    from brainncm.deterministic_execution_20261210 import configure
    configure()
    if args.action == 'proof':
        scratch = os.environ.get('SLURM_TMPDIR') or os.environ.get('TMPDIR') or '/tmp'
        if shutil.disk_usage(scratch).free < 4 * 2**30:
            raise ValueError('Node scratch cannot hold both technical replay checkpoints')
        with TemporaryDirectory(prefix='podcast-proof-', dir=scratch) as temp:
            proof(Path(temp) / 'replay')
    else:
        train(args.start)


if __name__ == '__main__':
    main()
