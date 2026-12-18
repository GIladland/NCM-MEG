"""Register an independent, cohort-matched 66k autoregressive T5 experiment."""
import argparse
import datetime as dt
import fcntl
import gc
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'vendor/ncm')]

from brainncm.t5_ar_scaling66_20261216 import END, EPOCHS, EPOCH_UPDATES, FAMILY, training_source
from brainncm.slurm_inventory_20261201 import gpu_inventory
from extend_66k_to50_20261216 import verify_wandb
from load_ahead_queue_20261130 import now, run, save
from monitor_epoch30_code_corruption import TERMINAL, account
from register_code_corruption import read, sha, write_new

OUT = ROOT / 'campaign-status/t5_ar_scaling66_20261216'
REG, STATE, PROOF = (OUT / f'{name}.json' for name in ('registration', 'state', 'proof'))
MAN = ROOT / 'experiment-manifests/t5-ar-scaling66842-s84.json'
NCM = ROOT / 'experiment-manifests/NCM-539.json'
BASELINE = ROOT / 'experiment-manifests/NCM-479.json'
DEST = ROOT / 'artifacts/t5-ar-scaling66842-s84'
BATCH = ROOT / 'submit-jobs/t5_ar_scaling66_20261216.sbatch'
LOCK = ROOT / 'campaign-status/no_ada_20261111/dispatcher.lock'
NCM_OUT = ROOT / 'campaign-status/66k_epoch50_20261216'
PARENT_DIR = ROOT / 'campaign-status/boilerplate_train_clean_dev_20261211/binding_v2'
NAME = 'PNT_t5_ar_scaling66842_s84'
FLOOR = 34 * 2**30
PROOF_BYTES = 5 * 2**30
ENDS = [*range(5000, END, 5000), END]


def digest(source):
    return hashlib.sha256(source.encode()).hexdigest()


def check_source(r):
    for rel, expected in r['files'].items():
        if sha(ROOT / rel) != expected:
            raise ValueError(f'Registered source or artifact changed: {rel}')
    for proof, key in [(False, 'production_sha256'), (True, 'proof_source_sha256')]:
        if digest(training_source(proof=proof)) != r[key]:
            raise ValueError(f'Compiled source drift: {key}')
    if sha(MAN) != r['manifest_sha256']:
        raise ValueError('Autoregressive manifest drift')


def deadline(r):
    return dt.datetime.fromisoformat(r['expires_utc']).timestamp()


def submit_controller(state, dependency=None):
    args = ['sbatch', '-M', 'htc', '--parsable', f'--job-name={NAME}_ctl']
    if dependency:
        args.append(f'--dependency=afterany:{dependency}')
    jid = int(run([*args, str(BATCH), 'watch']).split(';')[0])
    state['controllers'].append(jid)
    save(STATE, state)


def register():
    os.environ['T5_NEW_SCALE'] = '66842'
    import parallel_clean_scaling_admission_20261211 as original
    parent = original.namespace()
    parent['install']()
    r = parent['verify_root']()
    m = parent['c'].verify(NCM)
    assert (m['experiment_id'], m['seed'], m['updates'], m['training_rows'], m['validation_rows'],
            m['optimizer']['cosine_horizon'], m['batch_size']) == ('NCM-539', 84, 334240, 66842, 1026, 360000, 8)
    assert m['profiles'] == ['native'] and m['coarse_wandb'] is None and m['strict_weight'] == 0
    parent_wandb = NCM_OUT / 'wandb_epoch01.json'
    known = read(parent_wandb)
    assert known['epoch'] == 1 and known['metrics_verified'] == 102
    assert sha(Path(m['artifact_root']) / 'validation1026_native_epoch_001.json') == known['panel_sha256']
    t5_files = {k: v for k, v in read(BASELINE)['parents'].items() if k.startswith('released_t5_')}
    assert len(t5_files) == 6
    for value in t5_files.values():
        assert Path(value['path']).parent == ROOT / 'artifacts/t5-small'
        assert sha(value['path']) == value['sha256']
    ready_path = Path(m['data_root']) / 'READY.json'
    immutable = [NCM, BASELINE, parent_wandb, parent['REG'], ready_path,
                 Path(m['validation_controls_path']), Path(m['semantic_calibration']['path']),
                 Path(__file__).resolve(), BATCH, ROOT / 'brainncm/t5_ar_scaling66_20261216.py',
                 ROOT / 'scripts/extend_66k_to50_20261216.py']
    files = {**r['sources'], **r['input_bindings'], **{str(p.relative_to(ROOT)): sha(p) for p in immutable}}
    files.update({str(Path(v['path']).relative_to(ROOT)): v['sha256'] for v in t5_files.values()})
    source = training_source()
    assert "run.define_metric('validation1026/*',step_metric='epoch')" in source
    # Check instantiated telemetry and exact naming against the existing panel before registration.
    from brainncm.t5_ar_scaling66_20261216 import namespace
    panel = read(Path(m['artifact_root']) / 'validation1026_native_epoch_001.json')
    telem = namespace()['telemetry_row'](panel, 1, EPOCH_UPDATES)
    assert len([k for k in telem if k.startswith(('validation1026/', 'validation1026_legacy_v1/'))]) == 102
    m.update(experiment_id=MAN.stem, artifact_root=str(DEST), family=FAMILY, updates=END,
             segment_ends=ENDS, full_epochs=EPOCHS, conditioning_code_corruption=None,
             initialization='Released T5-small, fresh seed-84 shared MEG encoder and 36-slot bridge',
             parent_ncm_manifest_sha256=sha(NCM), baseline_t5_manifest_sha256=sha(BASELINE),
             transformed_main_sha256=digest(source), sources=files,
             parents={**m['parents'], **t5_files})
    m['loss_telemetry'] = {**m['loss_telemetry'], 'model_kind': 't5'}
    m['wandb'] = {**m['wandb'], 'run_id': 't5-ar-scaling-66842-boilerplate-cleandev1026-s84-v1',
                  'run_name': 'Autoregressive T5-small | 66842 | ADA8+T5seq12+temporal16 | seed84'}
    start = dt.datetime.now(dt.timezone.utc)
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if OUT.exists() or MAN.exists() or DEST.exists():
            raise FileExistsError('Existing autoregressive registration or artifact directory')
        OUT.mkdir()
        write_new(MAN, m)
        write_new(REG, {'authorization': 'User requested the matched 66k autoregressive T5 run on 2026-12-16.',
                        'utc': start.isoformat(), 'expires_utc': (start + dt.timedelta(days=10)).isoformat(),
                        'manifest_sha256': sha(MAN), 'files': files, 'production_sha256': digest(source),
                        'proof_source_sha256': digest(training_source(proof=True)), 'wandb': m['wandb'],
                        'target_epochs': EPOCHS, 'target_updates': END, 'matched_epoch40_update': 334240,
                        'cohort_rows': 66842, 'validation_rows': 1026, 'restored_training_boilerplate_rows': 290,
                        'controls_sha256': sha(m['validation_controls_path']),
                        'first_ncm_wandb_panel_verified_sha256': sha(parent_wandb),
                        'gpu_cap': 4, 'protected_opened': False})
        state = {'status': 'WAITING_PROOF', 'update': 0, 'gpu': None, 'jobs': [], 'controllers': [], 'utc': now()}
        save(STATE, state)
        submit_controller(state)
    print(state, flush=True)


def audit_inputs(m):
    asset = Path(m['data_root'])
    ready = read(asset / 'READY.json')
    assert ready['status'] == 'PASSED'
    for name, identity in ready['files'].items():
        if sha(asset / name) != identity:
            raise ValueError(f'Frozen cohort asset changed: {name}')
    return asset


def execution_namespace(*, proof):
    import numpy as np
    import torch
    from brainncm import qwen8b_11k_runtime_20261130 as cache
    from brainncm.deterministic_execution_20261210 import configure
    from brainncm.grouped_signal_cache import warm_grouped_rows
    from brainncm.t5_ar_scaling66_20261216 import namespace
    from proof_ada8_t5seq12_temp16_20261205 import rng_bytes

    if 'L40S' not in torch.cuda.get_device_name():
        raise ValueError('Expected registered L40S device')
    configure()
    torch.set_num_threads(4)

    def warm(data, *, budget_bytes):
        before = rng_bytes(np, torch)
        receipt = warm_grouped_rows(data, budget_bytes=budget_bytes)
        if rng_bytes(np, torch) != before:
            raise ValueError('Grouped input warming changed RNG')
        return {**receipt, 'RNG_unchanged': True}

    cache.warm_rows = warm
    return namespace(proof=proof)


def execute(n, source, end):
    sys.argv = [NAME, '--manifest', str(MAN), '--end-update', str(end)]
    exec(compile(source, '<matched-ar-t5-66k>', 'exec'), n)
    n['main']()


def verify_resume(root, r, update):
    from brainncm.checkpoint_metadata_20261128 import read_metadata
    record, _ = read_metadata(root / 'resume.pt')
    assert (record['state']['update'], record['scheduler']['last_epoch'],
            record['manifest_sha256']) == (update, update, r['manifest_sha256'])


def proof(r, m, asset):
    import numpy as np
    import torch
    from scaling_armeni_gpu_20261210 import equal
    from train_principled import Rows, maps_for
    original = execution_namespace(proof=True)
    source = training_source(proof=True)
    selected = np.load(asset / 'capacity32_indices.npy')
    assert len(selected) == len(set(selected.tolist())) == 32
    raw = Rows(asset / 'train', selected)
    maps = maps_for(raw)
    with tempfile.TemporaryDirectory(dir=OUT, prefix='technical-training32-') as work:
        tmp = Path(work)
        control = tmp / 'controls.json'
        save(control, maps)
        results = []
        for name, ends in [('direct', [4]), ('reload', [2, 4])]:
            folder = tmp / name
            fixture = {**m, 'phase': 'technical_training32', 'updates': 4, 'segment_ends': [2, 4],
                       'artifact_root': str(folder), 'validation_controls_path': str(control)}
            # The production loader runs solely on exact training32 for both roles.
            def rows_factory(path, indices=None):
                assert Path(path) in (asset / 'train', asset / 'validation')
                return Rows(asset / 'train', selected)

            def verify(path):
                assert Path(path).resolve() == MAN
                return fixture

            for end in ends:
                execute({**original, 'Rows': rows_factory, 'verify': verify}, source, end)
                gc.collect()
                torch.cuda.empty_cache()
            verify_resume(folder, r, 4)
            checkpoint = torch.load(folder / 'resume.pt', map_location='cpu', weights_only=False)
            state = checkpoint['state']
            assert (state['update'], state['epoch'], state['cursor']) == (4, 1, 0)
            assert not state['order'] and all(state['grad_seen'].values())
            assert read(folder / 'result.json')['status'] == 'COMPLETED_TECHNICAL4'
            panel = read(folder / 'validation32_native_epoch_001.json')
            assert panel['rows'] == 32 and len(panel['outputs']) == 7
            results.append((checkpoint, panel['outputs']))
        if not equal(*[item[0] for item in results]) or results[0][1] != results[1][1]:
            raise ValueError('Uninterrupted and fresh-object resumed trajectories differ')
        measured = {'model_snapshot_bytes': (folder / 'model_epoch_001.pt').stat().st_size,
                    'resume_bytes': (folder / 'resume.pt').stat().st_size}
    write_new(PROOF, {'status': 'PASSED', 'job_id': os.environ['SLURM_JOB_ID'],
                     'utc': now(), 'registration_sha256': sha(REG), 'training_fixture_rows': 32,
                     'uninterrupted_vs_resumed_updates': [4, [2, 4]], 'matching_weights_optimizer_scheduler_rng': True,
                     'identical_7_control_generations': True, 'protected_opened': False,
                     'proof_weights_promoted': False, **measured})


def train(r, m, previous):
    from brainncm.equal12_resident_execution_20261129 import ResidentObjects, enough_time
    p = read(PROOF)
    assert p['status'] == 'PASSED' and p['registration_sha256'] == sha(REG)
    if previous:
        verify_resume(DEST, r, previous)
    else:
        assert not DEST.exists()
    n = execution_namespace(proof=False)
    objects = ResidentObjects(n['Rows'], n['Models'])

    def verify(path):
        assert Path(path).resolve() == MAN
        return m

    atomic = n['atomic_checkpoint']

    def guarded_checkpoint(value, path):
        if shutil.disk_usage(ROOT).free < obligations() + FLOOR + p['resume_bytes']:
            raise ValueError('Storage floor would be crossed during atomic checkpoint')
        return atomic(value, path)

    n.update(Rows=objects.rows, Models=objects.model, verify=verify, atomic_checkpoint=guarded_checkpoint)
    job = os.environ['SLURM_JOB_ID']
    detail = run(['scontrol', '-M', 'htc', 'show', 'job', job, '-o'])
    stop = next(word.split('=', 1)[1] for word in detail.split() if word.startswith('EndTime='))
    stop = min(dt.datetime.fromisoformat(stop).replace(tzinfo=dt.timezone.utc).timestamp(), deadline(r))
    if stop - time.time() < 2 * 3600:
        raise ValueError('Insufficient time for grouped cache startup and an optimizer segment')
    source = training_source()
    bounds = [0, *ENDS]
    for end in bounds[bounds.index(previous) + 1:]:
        execute(dict(n), source, end)
        gc.collect()
        verify_resume(DEST, r, end)
        result = read(DEST / ('result.json' if end == END else f'SEGMENT_{end:06d}.json'))
        assert result['update'] == end and all(result['gradient_seen'].values())
        save(OUT / f'allocation_{job}.json', {'update': end, 'utc': now(), 'job_id': job})
        if end == END:
            break
        next_end = bounds[bounds.index(end) + 1]
        estimate = result['runtime_seconds'] * (next_end - end) / result['updates_this_allocation']
        if not enough_time(stop - time.time(), estimate):
            break


def obligations():
    paths = [PARENT_DIR / f'scale_{size}/training_state.json' for size in (55750, 66842)]
    paths += [ROOT / 'campaign-status' / rel for rel in [
        't5_scaling_20261207/training_state.json', 't5_scaling_44k_20261208/training_state.json',
        'new_contenders_full_report_20261211/contribution_state.json']]
    total = sum(read(path).get('outstanding_bytes', 0) for path in paths if path.exists())
    report = ROOT / 'campaign-status/66k_held_contributions_20261215/submission.json'
    if report.exists():
        total += read(report)['reserved_output_bytes']
    if (NCM_OUT / 'state.json').exists():
        extension = read(NCM_OUT / 'state.json')
        if not extension['status'].startswith(('STOPPED', 'COMPLETED')):
            from extend_66k_to50_20261216 import reserve_needed
            total += reserve_needed()
    return total


def space(proof_only):
    if proof_only:
        reserve = PROOF_BYTES
    else:
        p = read(PROOF)
        epochs_left = EPOCHS - len(list(DEST.glob('model_epoch_*.pt')))
        resume_count = 1 if (DEST / 'resume.pt').exists() else 2
        reserve = epochs_left * p['model_snapshot_bytes'] + resume_count * p['resume_bytes'] + 512 * 2**20
    return shutil.disk_usage(ROOT).free, FLOOR + obligations() + reserve


def submit_gpu(state, *, proof_only):
    if len(state['jobs']) >= 100:
        raise ValueError('Registered allocation cap reached')
    if len(gpu_inventory(ROOT, runner=run)) >= 4:
        return
    memory = '32G' if proof_only else '192G'
    duration = '01:00:00' if proof_only else '12:00:00'
    cmd = ['sbatch', '-M', 'htc', '--parsable', '--hold', '--partition=short',
           f'--job-name={NAME}', '--cpus-per-task=4', f'--mem={memory}', f'--time={duration}',
           '--gres=gpu:l40s:1', '--constraint=gpu_sku:L40S&os:redhat9&os_version:9.4&os_flavour:AlmaLinux']
    if not proof_only:
        cmd.append('--time-min=04:00:00')
    action = 'proof' if proof_only else 'train'
    jid = int(run([*cmd, str(BATCH), action, str(state['update'])]).split(';')[0])
    state['jobs'].append({'job_id': jid, 'action': action})
    state.update(gpu=jid, status='HELD_VERIFICATION')
    save(STATE, state)
    detail = run(['scontrol', '-M', 'htc', 'show', 'job', str(jid), '-o'])
    fields = dict(part.split('=', 1) for part in detail.split() if '=' in part)
    expected = {'JobName': NAME, 'JobState': 'PENDING', 'Reason': 'JobHeldUser', 'QOS': 'standard',
                'NumCPUs': '4', 'MinMemoryNode': memory, 'WorkDir': str(ROOT), 'Requeue': '0',
                'TresPerNode': 'gpu:l40s:1', 'TimeLimit': duration}
    if any(fields.get(key) != value for key, value in expected.items()) or len(gpu_inventory(ROOT, runner=run)) > 4:
        raise ValueError('Autoregressive GPU request remains held after verification failed')
    run(['scontrol', '-M', 'htc', 'release', str(jid)])
    state['status'] = 'SUBMITTED_PROOF' if proof_only else 'SUBMITTED_TRAIN'


def tick(r, state):
    first_receipt = OUT / 'wandb_epoch01.json'
    first_panel = DEST / 'validation1026_native_epoch_001.json'
    first_segment = DEST / 'SEGMENT_010000.json'
    if first_segment.exists() and first_panel.exists() and not first_receipt.exists():
        receipt = verify_wandb(r, DEST, 1)
        if receipt:
            save(first_receipt, receipt)
    jid = state.get('gpu')
    if jid:
        status = account(jid)
        state['gpu_accounting'] = status
        if status[0] not in TERMINAL:
            return
        if status != ('COMPLETED', '0:0'):
            raise ValueError(f'Autoregressive worker {jid} reached {status}')
        if state['jobs'][-1]['action'] == 'proof':
            receipt = read(PROOF)
            assert receipt['status'] == 'PASSED' and int(receipt['job_id']) == jid
            assert receipt['registration_sha256'] == sha(REG)
        else:
            last = read(OUT / f'allocation_{jid}.json')['update']
            assert last in ENDS and last > state['update']
            verify_resume(DEST, r, last)
            state['update'] = last
        state['gpu'] = None
    if state['update'] >= 10000 and not first_receipt.exists():
        state['status'] = 'WAITING_FIRST_WANDB_READBACK'
        return
    if state['update'] == END:
        final = read(DEST / 'result.json')
        assert final['status'] == 'COMPLETED_FIXED50' and final['epoch'] == EPOCHS
        final_receipt = verify_wandb(r, DEST, EPOCHS)
        if not final_receipt:
            state['status'] = 'WAITING_FINAL_WANDB_READBACK'
            return
        save(OUT / 'wandb_epoch50.json', final_receipt)
        state['status'] = 'COMPLETED_FIXED50'
        return
    if deadline(r) - time.time() < 4 * 3600:
        state['status'] = 'STOPPED_REGISTRATION_WINDOW'
        return
    proof_only = not PROOF.exists()
    free, required = space(proof_only)
    state.update(free_bytes=free, required_bytes=required)
    if free < required:
        state['status'] = 'WAITING_PROOF_STORAGE' if proof_only else 'WAITING_TRAINING_STORAGE'
        return
    state['status'] = 'WAITING_GPU_SLOT'
    submit_gpu(state, proof_only=proof_only)


def watch():
    r = read(REG)
    jid = int(os.environ['SLURM_JOB_ID'])
    end = time.monotonic() + 25 * 60
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(STATE)
        if state['controllers'][-1] != jid or state['status'].startswith(('COMPLETED', 'STOPPED')):
            return
        if len(state['controllers']) >= 600:
            raise ValueError('Registered controller cap reached')
        submit_controller(state, jid)
    while time.monotonic() < end:
        with LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = read(STATE)
            if state['status'].startswith(('COMPLETED', 'STOPPED')):
                return
            try:
                tick(r, state)
            except Exception as exc:
                state.update(status='STOPPED_EXECUTION_FAILURE', error=str(exc))
                raise
            finally:
                state['utc'] = now()
                save(STATE, state)
        time.sleep(60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'register', 'watch', 'proof', 'train'])
    parser.add_argument('cursor', type=int, nargs='?')
    args = parser.parse_args()
    if args.action == 'check':
        print(digest(training_source()), digest(training_source(proof=True)))
    elif args.action == 'register':
        register()
    elif args.action == 'watch':
        watch()
    else:
        registration = read(REG)
        if deadline(registration) <= time.time():
            raise ValueError('Expired run')
        check_source(registration)
        manifest = read(MAN)
        free, need = space(args.action == 'proof')
        if free < need:
            raise ValueError(f'Storage changed while queued: {free} < {need}')
        data = audit_inputs(manifest)
        if args.action == 'proof':
            proof(registration, manifest, data)
        else:
            train(registration, manifest, args.cursor)
