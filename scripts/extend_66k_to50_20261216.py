"""Continue the committed NCM-539 epoch-40 run through epoch 50."""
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
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'vendor/ncm')]
from brainncm.balanced16_40_training_source_20261203 import replace_once
from load_ahead_queue_20261130 import now, run, save
from monitor_epoch30_code_corruption import TERMINAL, account
from register_code_corruption import read, sha

OUT = ROOT / 'campaign-status/66k_epoch50_20261216'
REG = OUT / 'registration.json'
STATE = OUT / 'state.json'
PARENT = ROOT / 'artifacts/NCM-539'
DEST = ROOT / 'artifacts/NCM-539-epoch50'
MANIFEST = ROOT / 'experiment-manifests/NCM-539.json'
BATCH = ROOT / 'submit-jobs/extend_66k_to50_20261216.sbatch'
KEY = 'scaling_66842_s84'
START, END, PER_EPOCH = 334240, 417800, 8356
ENDS = [START, *range(START + 5000, END, 5000), END]
FLOOR = 34 * 2**30
MAX_GPU, MAX_CPU = 20, 190
GPU_NAME = 'PNT_t5_66842_epoch50'
FINAL = 'continuation50_result.json'


def digest(source):
    return hashlib.sha256(source.encode()).hexdigest()


def source_for(*, proof):
    from brainncm.clean_development1026_20261211 import production_source
    source = production_source(1026)
    assert "run.define_metric('validation1026/*',step_metric='epoch')" in source
    assert "horizon=int(m['optimizer']['cosine_horizon']) if full else total" in source
    source = replace_once(source, "total=m['updates'];end=args.end_update",
                          f"total={START + 4 if proof else END};end=args.end_update")
    assert source.count("out/'result.json'") == 3
    source = source.replace("out/'result.json'", f"out/'{FINAL}'")
    boundaries = [START, START + 2, START + 4] if proof else ENDS
    source = replace_once(source, "expected_previous=m['segment_ends'].index(end)",
                          f"boundaries={boundaries!r}\n    expected_previous=boundaries.index(end)")
    source = replace_once(source, "previous=m['segment_ends'][expected_previous-1];marker=out/f'SEGMENT_{previous:06d}.json'",
                          "previous=boundaries[expected_previous-1];marker=parent_artifacts/'result.json' if previous==boundaries[0] else out/f'SEGMENT_{previous:06d}.json'")
    source = replace_once(source, "            for path in required:\n",
                          "            for path in required:\n                if epoch<=40:path=parent_artifacts/path.name\n")
    source = replace_once(source, "(out/f'loss_epoch_{e:03d}.json').read_text()",
                          "((parent_artifacts if e<=40 else out)/f'loss_epoch_{e:03d}.json').read_text()")
    source = replace_once(source, 'COMPLETED_FIXED40', 'COMPLETED_FIXED50')
    if proof:
        source = replace_once(source, '    import wandb', '    wandb=types.SimpleNamespace(init=lambda **kwargs:NullRun())')
    else:
        source = replace_once(source, "resume='allow',config=m)",
                              "resume='must',config=parent_run_config)")
    compile(source, '<66k-exact-state-extension>', 'exec')
    return source


def setup():
    os.environ.update(T5_NEW_SCALE='66842', WANDB_INIT_TIMEOUT='600')
    import parallel_clean_scaling_admission_20261211 as parent
    ns = parent.namespace()
    ns['install']()
    return ns


def registration_payload(ns):
    import ada8_t5seq12_temp16_campaign_20261205 as ada
    import varsity_campaign_20261205 as varsity
    c = ns['c']
    r = ns['verify_root']()
    cell = ns['owncell'](r)
    m = c.verify(MANIFEST)
    assert cell['experiment_id'] == 'NCM-539'
    assert (m['updates'], m['optimizer']['cosine_horizon'], m['validation_rows'],
            m['training_rows'], m['full_epochs'], m['seed']) == (START, 360000, 1026, 66842, 40, 84)
    assert Path(m['artifact_root']) == PARENT and m['wandb']['namespace'] == 'validation1026'
    binding = ns['OUT'] / KEY / 'full_static_binding.json'
    cleanup = ROOT / 'campaign-status/checkpoint_cleanup_66k_pre_epoch9_20261212/receipt.json'
    lineage = [ns['REG'], ada.OUT / 'registration.json', varsity.MAN]
    payload = {
        'authorization': 'User requested continued 66k training past epoch 40 on 2026-12-16.',
        'epoch_target': 50, 'boundaries': ENDS, 'seed': 84, 'training_rows': 66842,
        'validation_rows': 1026, 'lr_horizon': 360000,
        'expires_utc': min((read(p)['expires_utc'] for p in lineage), key=dt.datetime.fromisoformat),
        'manifest_sha256': cell['manifest_sha256'], 'static_binding_sha256': sha(binding),
        'parent_sources': {str(p.relative_to(ROOT)): sha(p) for p in [*lineage, cleanup]},
        'parent_source_sha256': m['transformed_main_sha256'],
        'source_sha256': digest(source_for(proof=False)), 'proof_source_sha256': digest(source_for(proof=True)),
        'extension_files': {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__).resolve(), BATCH]},
        'wandb': m['wandb'], 'gpu_cap': 4, 'own_gpu_limit': MAX_GPU, 'own_cpu_limit': MAX_CPU,
        'disk_floor': FLOOR, 'protected_evaluation': False,
    }
    return payload, m, cell


def live_registration():
    r = read(REG)
    for rel, identity in {**r['parent_sources'], **r['extension_files']}.items():
        if sha(ROOT / rel) != identity:
            raise ValueError(f'Registered file changed: {rel}')
    if sha(MANIFEST) != r['manifest_sha256']:
        raise ValueError('Original manifest changed')
    return r


def verify_wandb(r, folder, epoch):
    import wandb
    from brainncm.clean_development1026_20261211 import namespace
    from publish_scaling_validation1026_wandb_20261212 import equal, scan
    panel_path = folder / f'validation1026_native_epoch_{epoch:03d}.json'
    panel = read(panel_path)
    assert (panel['rows'], panel['epoch'], panel['update'], panel['manifest_sha256']) == (
        1026, epoch, epoch * PER_EPOCH, r['manifest_sha256'])
    expected = namespace(1026)['telemetry_row'](panel, epoch, panel['update'])
    expected = {key: value for key, value in expected.items()
                if key.startswith(('validation1026/', 'validation1026_legacy_v1/'))}
    w = r['wandb']
    path = '/'.join(w[k] for k in ('entity', 'project', 'run_id'))
    actual_run = wandb.Api(timeout=45).run(path)
    assert list(actual_run.path) == path.split('/')
    anchors = scan(actual_run, keys=['_step', 'epoch', 'validation1026/f1_content'])
    steps = [row['_step'] for row in anchors if row['epoch'] == epoch]
    if not steps:
        return None
    if len(steps) != 1:
        raise ValueError(f'Duplicate W&B panel for epoch {epoch}')
    rows = scan(actual_run, min_step=steps[0], max_step=steps[0] + 1)
    if len(rows) != 1 or rows[0].get('optimizer_update') != epoch * PER_EPOCH:
        raise ValueError('W&B epoch and optimizer-update axes do not match')
    if not all(equal(rows[0].get(key), value) for key, value in expected.items()):
        raise ValueError('W&B values differ from the committed panel')
    return {'epoch': epoch, 'optimizer_update': epoch * PER_EPOCH, 'wandb_step': steps[0],
            'metrics_verified': len(expected), 'panel_sha256': sha(panel_path), 'wandb_path': path}


def reserve_needed():
    snapshot = (PARENT / 'model_epoch_001.identity.json')
    model_bytes = read(snapshot)['bytes']
    resume_bytes = (PARENT / 'resume.pt').stat().st_size
    done = len(list(DEST.glob('model_epoch_*.pt')))
    # Four resume-size slots cover two proof trajectories and atomic writes.
    return (10 - done) * model_bytes + 4 * resume_bytes + 512 * 2**20


def space(ns, *, admission):
    report = ROOT / 'campaign-status/66k_held_contributions_20261215/submission.json'
    supplement = read(report)['reserved_output_bytes'] if report.exists() else 0
    needed = FLOOR + ns['other_outstanding']() + supplement
    if admission:
        needed += reserve_needed()
    return shutil.disk_usage(ROOT).free, needed


def verify_resume(path, r, update):
    from brainncm.checkpoint_metadata_20261128 import read_metadata
    state, _ = read_metadata(path)
    if (state['manifest_sha256'], state['scaling_static_binding_sha256'], state['state']['update'],
            state['scheduler']['last_epoch']) != (r['manifest_sha256'], r['static_binding_sha256'], update, update):
        raise ValueError('Resume identity or optimizer clock differs')
    return state['state']


def ready_parent(ns, r):
    p = read(ns['STATE'])
    cell = p['cells'][KEY]
    if p['status'] != 'TERMINAL':
        return False
    if cell['status'] != 'COMPLETED_FIXED40':
        raise ValueError(f"Parent stopped at {cell['status']}")
    if not all(job['processed'] for job in p['jobs']):
        return False
    if account(cell['job_id']) != ('COMPLETED', '0:0'):
        return False
    result = read(PARENT / 'result.json')
    assert (result['status'], result['epoch'], result['update'], result['manifest_sha256']) == (
        'COMPLETED_FIXED40', 40, START, r['manifest_sha256'])
    state = verify_resume(PARENT / 'resume.pt', r, START)
    assert state['epoch'] == 40 and state['cursor'] == 0 and not state['order']
    panel = read(PARENT / 'validation1026_native_epoch_040.json')
    identity = read(PARENT / 'model_epoch_040.identity.json')
    assert panel['rows'] == 1026 and panel['model_state_sha256'] == identity['model_state_sha256']
    return True


def install_worker(ns, m, cell, r):
    import numpy as np
    import torch
    import train_principled as p
    import t5_scaling_worker_20261207 as scaling
    from brainncm import qwen8b_11k_runtime_20261130 as cache
    from brainncm.archived_66k_checkpoint_metadata_20261213 import reader_for_66k_history
    from brainncm.checkpoint_io import atomic_checkpoint
    from brainncm.deterministic_execution_20261210 import configure
    from brainncm.grouped_signal_cache import warm_grouped_rows
    from brainncm.resume_loader_rng_20261210 import loader_factory
    from brainncm.t5_scaling_runtime_20261207 import namespace
    from proof_ada8_t5seq12_temp16_20261205 import NullRun, rng_bytes

    assert 'L40S' in torch.cuda.get_device_name()
    configure()
    torch.set_num_threads(4)
    scaling.install_rows(cell)
    base = namespace(1026)
    base['DataLoader'] = loader_factory(base['DataLoader'], False)
    base.update(Rows=p.Rows, parent_artifacts=PARENT, parent_run_config=m, types=types, NullRun=NullRun,
                read_checkpoint_metadata=reader_for_66k_history(ROOT, r['manifest_sha256']))

    def checkpoint(value, path):
        free, required = space(ns, admission=False)
        if free < required + (PARENT / 'resume.pt').stat().st_size:
            raise ValueError('Storage floor would be crossed during atomic resume')
        return atomic_checkpoint({**value, 'scaling_static_binding_sha256': r['static_binding_sha256']}, path)

    def grouped(data, *, budget_bytes):
        before = rng_bytes(np, torch)
        receipt = warm_grouped_rows(data, budget_bytes=budget_bytes)
        if rng_bytes(np, torch) != before:
            raise ValueError('Grouped cache changed RNG state')
        return {**receipt, 'RNG_unchanged': True}

    def cold(data, *, budget_bytes):
        data.reader.limit = 0
        return {'scope': 'ISOLATED_CONTINUATION_PROOF', 'rows': len(data), 'bytes': 0}

    def for_destination(destination, *, proof):
        cache.warm_rows = cold if proof else grouped

        def verify(path):
            if Path(path).resolve() != MANIFEST:
                raise ValueError('Foreign manifest supplied')
            return {**m, 'artifact_root': str(destination)}

        return {**base, 'verify': verify, 'atomic_checkpoint': checkpoint}

    return for_destination


def run_segment(namespace, source, end):
    sys.argv = ['ncm539-extension', '--manifest', str(MANIFEST), '--end-update', str(end)]
    exec(compile(source, '<ncm539-epoch50>', 'exec'), namespace)
    namespace['main']()


def prove(for_destination, r):
    import torch
    from scaling_armeni_gpu_20261210 import equal
    source = source_for(proof=True)
    if digest(source) != r['proof_source_sha256']:
        raise ValueError('Proof compiler drift')
    origin = PARENT / 'resume.pt'
    before = origin.stat()
    with tempfile.TemporaryDirectory(dir=OUT, prefix='own-proof-') as work:
        payloads = []
        for label, endpoints in [('direct', [START + 4]), ('reload', [START + 2, START + 4])]:
            dest = Path(work) / label
            dest.mkdir()
            os.link(origin, dest / 'resume.pt')
            for end in endpoints:
                run_segment(for_destination(dest, proof=True), source, end)
                gc.collect()
                torch.cuda.empty_cache()
            verify_resume(dest / 'resume.pt', r, START + 4)
            payloads.append(torch.load(dest / 'resume.pt', map_location='cpu', weights_only=False))
        if not equal(*payloads):
            raise ValueError('Real uninterrupted and reloaded trajectories differ')
        assert payloads[0]['state']['epoch'] == 41 and payloads[0]['state']['cursor'] == 32
    after = origin.stat()
    assert (before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_ino, after.st_size, after.st_mtime_ns)
    save(OUT / 'proof.json', {'status': 'PASSED', 'job_id': os.environ['SLURM_JOB_ID'],
                              'registration_sha256': sha(REG), 'utc': now(),
                              'start_update': START, 'end_update': START + 4,
                              'exact_optimizer_scheduler_models_all_rng_and_cursor': True})


def worker(ns, previous):
    from brainncm.equal12_resident_execution_20261129 import ResidentObjects, enough_time
    r = live_registration()
    current, m, cell = registration_payload(ns)
    assert current == r and previous in ENDS[:-1] and ready_parent(ns, r)
    free, required = space(ns, admission=True)
    if free < required:
        raise ValueError(f'Extension storage admission changed: {free} < {required}')
    job = os.environ['SLURM_JOB_ID']
    fields = dict(word.split('=', 1) for word in run(
        ['scontrol', '-M', 'htc', 'show', 'job', job, '-o']).split() if '=' in word)
    limit = min(dt.datetime.fromisoformat(fields['EndTime']).replace(tzinfo=dt.timezone.utc),
                dt.datetime.fromisoformat(r['expires_utc'])).timestamp()
    if limit - time.time() < 2 * 3600:
        raise ValueError('Less than two hours for safe proof or cache startup')
    for_destination = install_worker(ns, m, cell, r)
    proof = OUT / 'proof.json'
    if previous == START:
        assert not proof.exists() and not DEST.exists()
        prove(for_destination, r)
        DEST.mkdir()
        os.link(PARENT / 'resume.pt', DEST / 'resume.pt')
    assert read(proof)['registration_sha256'] == sha(REG) and read(proof)['status'] == 'PASSED'
    verify_resume(DEST / 'resume.pt', r, previous)
    namespace = for_destination(DEST, proof=False)
    objects = ResidentObjects(namespace['Rows'], namespace['Models'])
    namespace.update(Rows=objects.rows, Models=objects.model)
    source = source_for(proof=False)
    assert digest(source) == r['source_sha256']
    for end in ENDS[ENDS.index(previous) + 1:]:
        run_segment(dict(namespace), source, end)
        gc.collect()
        marker = DEST / (FINAL if end == END else f'SEGMENT_{end:06d}.json')
        result = read(marker)
        assert (result['manifest_sha256'], result['update']) == (r['manifest_sha256'], end)
        verify_resume(DEST / 'resume.pt', r, end)
        save(OUT / f'allocation_{job}.json', {'job_id': job, 'update': end, 'utc': now()})
        if end == END:
            break
        next_step = ENDS[ENDS.index(end) + 1]
        estimate = (result['runtime_seconds'] * (next_step - end)
                    / max(1, result['updates_this_allocation']))
        if not enough_time(limit - time.time(), estimate):
            break


def submit_controller(state, dependency=None):
    if len(state['controllers']) >= MAX_CPU:
        raise ValueError('Extension controller budget exhausted')
    command = ['sbatch', '-M', 'htc', '--parsable', '--job-name=PNT_t5_66k_to50_ctl']
    if dependency:
        command.append(f'--dependency=afterany:{dependency}')
    jid = int(run([*command, str(BATCH), 'watch']).split(';')[0])
    state['controllers'].append(jid)
    save(STATE, state)


def submit_gpu(ns, state):
    gpu_inventory = ns['c'].gpu_inventory
    if len(state['gpu_jobs']) >= MAX_GPU:
        raise ValueError('Extension GPU allocation budget exhausted')
    if len(gpu_inventory(ROOT, runner=run)) >= 4:
        return
    command = ['sbatch', '-M', 'htc', '--parsable', '--hold', '--partition=short',
               f'--job-name={GPU_NAME}', '--cpus-per-task=4', '--mem=192G', '--time=12:00:00',
               '--time-min=04:00:00', '--gres=gpu:l40s:1',
               '--constraint=gpu_sku:L40S&os:redhat9&os_version:9.4&os_flavour:AlmaLinux',
               str(BATCH), 'worker', str(state['last_update'])]
    jid = int(run(command).split(';')[0])
    state['gpu_jobs'].append(jid)
    state.update(status='HELD_VERIFICATION', gpu_job=jid)
    save(STATE, state)
    detail = run(['scontrol', '-M', 'htc', 'show', 'job', str(jid), '-o'])
    fields = dict(word.split('=', 1) for word in detail.split() if '=' in word)
    expected = {'JobName': GPU_NAME, 'JobState': 'PENDING', 'Reason': 'JobHeldUser', 'QOS': 'standard',
                'NumCPUs': '4', 'MinMemoryNode': '192G', 'WorkDir': str(ROOT), 'Requeue': '0',
                'TresPerNode': 'gpu:l40s:1', 'TimeLimit': '12:00:00'}
    if any(fields.get(key) != value for key, value in expected.items()) or len(gpu_inventory(ROOT, runner=run)) > 4:
        raise ValueError('Extension GPU request remains held after resource verification failed')
    save(OUT / f'gated_gpu_{jid}.json', {'job_id': jid, 'parent_update': state['last_update'], 'resources': expected})
    run(['scontrol', '-M', 'htc', 'release', str(jid)])
    state['status'] = 'GPU_SUBMITTED'


def tick(ns, r, state):
    jid = state.get('gpu_job')
    if jid:
        accounting = account(jid)
        state['gpu_accounting'] = accounting
        if accounting[0] not in TERMINAL:
            return
        if accounting != ('COMPLETED', '0:0'):
            raise ValueError(f'Extension worker {jid} reached {accounting}')
        last = read(OUT / f'allocation_{jid}.json')['update']
        assert last in ENDS and last > state['last_update']
        verify_resume(DEST / 'resume.pt', r, last)
        state.update(last_update=last, gpu_job=None, status='BETWEEN_ALLOCATIONS')
    if state['last_update'] >= 41 * PER_EPOCH and not (OUT / 'wandb_epoch41.json').exists():
        receipt = verify_wandb(r, DEST, 41)
        if receipt is None:
            state['status'] = 'WAITING_WANDB_READBACK'
            return
        save(OUT / 'wandb_epoch41.json', receipt)
    if state['last_update'] == END:
        final = read(DEST / FINAL)
        assert (final['status'], final['epoch'], final['update']) == ('COMPLETED_FIXED50', 50, END)
        for epoch in range(41, 51):
            panel = read(DEST / f'validation1026_native_epoch_{epoch:03d}.json')
            assert (panel['rows'], panel['epoch'], panel['update'], panel['manifest_sha256']) == (
                1026, epoch, epoch * PER_EPOCH, r['manifest_sha256'])
        receipt = verify_wandb(r, DEST, 50)
        if receipt is None:
            state['status'] = 'WAITING_WANDB_READBACK'
            return
        save(OUT / 'wandb_epoch50.json', receipt)
        state['status'] = 'COMPLETED_FIXED50'
        return
    remaining = (dt.datetime.fromisoformat(r['expires_utc']) - dt.datetime.now(dt.timezone.utc)).total_seconds()
    if remaining < 4 * 3600:
        state['status'] = 'STOPPED_REGISTRATION_WINDOW'
        return
    if not ready_parent(ns, r):
        state['status'] = 'WAITING_PARENT_EPOCH40'
        return
    free, required = space(ns, admission=True)
    state.update(free_bytes=free, required_bytes=required)
    if free < required:
        state['status'] = 'WAITING_STORAGE'
        return
    state['status'] = 'WAITING_GPU_SLOT'
    submit_gpu(ns, state)


def stopped(state):
    return state['status'].startswith(('STOPPED', 'COMPLETED'))


def watch(ns):
    r = live_registration()
    job = int(os.environ['SLURM_JOB_ID'])
    with ns['c'].LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(STATE)
        if stopped(state) or state['controllers'][-1] != job:
            return
        submit_controller(state, job)
    deadline = time.monotonic() + 25 * 60
    while time.monotonic() < deadline:
        with ns['c'].LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = read(STATE)
            if stopped(state):
                return
            try:
                tick(ns, r, state)
            except Exception as exc:
                state.update(status='STOPPED_EXECUTION_FAILURE', error=str(exc))
                raise
            finally:
                state['utc'] = now()
                save(STATE, state)
        time.sleep(60)


def register(ns):
    r, _, _ = registration_payload(ns)
    receipt = verify_wandb(r, PARENT, 1)
    if receipt is None:
        raise ValueError('Original first committed panel missing from W&B')
    with ns['c'].LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        OUT.mkdir(exist_ok=False)
        save(REG, r)
        save(OUT / 'wandb_epoch01.json', receipt)
        state = {'status': 'WAITING_PARENT_EPOCH40', 'utc': now(), 'last_update': START,
                 'controllers': [], 'gpu_jobs': [], 'gpu_job': None}
        save(STATE, state)
        submit_controller(state)
    print(state, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'register', 'watch', 'worker'])
    parser.add_argument('previous', type=int, nargs='?')
    args = parser.parse_args()
    if args.action == 'check':
        for proof in (False, True):
            print(proof, digest(source_for(proof=proof)))
    else:
        namespace = setup()
        if args.action == 'register':
            register(namespace)
        elif args.action == 'watch':
            watch(namespace)
        else:
            worker(namespace, args.previous)
