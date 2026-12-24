"""Run the released LibriBrain TIMIT cohort with the native Lamina recipe."""

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import shutil
from tempfile import TemporaryDirectory
import time
from types import FunctionType

from brainncm.checkpoint_metadata_20261128 import read_metadata
import control_podcast_t5_ncm_20261221 as admission
import run_podcast_t5_ncm_20261221 as podcast

ROOT = podcast.ROOT
ASSET = ROOT / 'artifacts/libribrain_timit_ncm_20261222'
WORK = ROOT / 'campaign-status/libribrain_timit_ncm_20261222/training'
DEST = ROOT / 'artifacts/libribrain-timit-t5-ncm-s84'
MANIFEST = WORK / 'manifest.json'
READY_SHA = 'd630654ce16030131be7ba7880466c3a766adfc4cfd5e481f1aa7a03c44b64b0'
STATE = WORK / 'state.json'
LEDGER = WORK / 'controller.json'
RUN_ID = 'libribrain-timit-t5-ncm-native-s84-v1'
TRAIN, DEV, EPOCHS = 4620, 150, 40
STEPS = math.ceil(TRAIN / 8)
TOTAL = EPOCHS * STEPS
ENDS = [STEPS, *range(5 * STEPS, TOTAL, 5 * STEPS), TOTAL]
SOURCE = Path(__file__).resolve()
FLOOR = podcast.FLOOR
read, sha, write_new = podcast.read, podcast.sha, podcast.write_new
run, save = admission.run, admission.save


def bind(function, scope):
    return FunctionType(function.__code__, scope, function.__name__, function.__defaults__)


def panel_for(epoch):
    path = DEST / f'validation{DEV}_native_epoch_{epoch:03d}.json'
    panel = read(path)
    assert (panel['epoch'], panel['update'], panel['rows'], panel['manifest_sha256']) == (
        epoch, epoch * STEPS, DEV, sha(MANIFEST))
    return path, panel


def signature(path):
    stat = path.lstat()
    assert path.is_file() and not path.is_symlink() and stat.st_uid == os.getuid()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_nlink


def checkpoint_identity(path, panel):
    sidecar = path.with_suffix('.identity.json')
    identity = read(sidecar)
    assert identity['checkpoint'] == str(path)
    for key in ('epoch', 'update', 'model_state_sha256', 'manifest_sha256'):
        assert identity[key] == panel[key]
    return sidecar, identity


def history(path):
    path = Path(path)
    if path.exists():
        return read_metadata(path)
    assert path.parent == DEST and path.suffix == '.pt' and not path.is_symlink()
    epoch = int(path.stem.rsplit('_', 1)[1])
    panel_path, panel = panel_for(epoch)
    sidecar, identity = checkpoint_identity(path, panel)
    receipt = read(WORK / 'retired' / f'epoch_{epoch:03d}.json')
    assert receipt == {'panel_sha256': sha(panel_path), 'sidecar_sha256': sha(sidecar),
                       'checkpoint_sha256': identity['checkpoint_sha256']}
    return identity, None


def retain(end):
    # Keep the leading checkpoint for each reporting metric, plus first and latest.
    latest = end // STEPS
    panels = {epoch: panel_for(epoch) for epoch in range(1, latest + 1)}
    candidates = (
        lambda panel: panel['strict_f1']['matched'] - panel['strict_f1']['duration_matched'],
        lambda panel: panel['strict_f1']['matched'],
        lambda panel: panel['secondary_metrics']['matched']['all_word_macro_f1'],
        lambda panel: -panel['secondary_metrics']['matched']['wer'],
    )
    winners = {max(panels, key=lambda epoch: (metric(panels[epoch][1]), -epoch)) for metric in candidates}
    keep = {1, latest, *winners}
    directory = WORK / 'retired'
    directory.mkdir(exist_ok=True)
    for epoch, (panel_path, panel) in panels.items():
        weight = DEST / f'model_epoch_{epoch:03d}.pt'
        if epoch in keep:
            assert weight.is_file() and not weight.is_symlink()
        elif not weight.exists():
            history(weight)
        else:
            sidecar, identity = checkpoint_identity(weight, panel)
            before = signature(weight)
            assert before[1] == identity['bytes'] and before[-1] == 1
            assert sha(weight) == identity['checkpoint_sha256']
            receipt = directory / f'epoch_{epoch:03d}.json'
            record = {'panel_sha256': sha(panel_path), 'sidecar_sha256': sha(sidecar),
                      'checkpoint_sha256': identity['checkpoint_sha256']}
            if receipt.exists():
                assert read(receipt) == record
            else:
                write_new(receipt, record)
            assert signature(weight) == before
            weight.unlink()
    save(WORK / 'retained.json', {'latest_epoch': latest, 'retained_epochs': sorted(keep),
                                 'duration_gain_winner': max(
                                     panels, key=lambda e: (candidates[0](panels[e][1]), -e))})


def worker_scope():
    scope = {**vars(podcast), '__file__': str(SOURCE), 'ASSET': ASSET, 'WORK': WORK, 'DEST': DEST,
             'MANIFEST': MANIFEST, 'RUN_ID': RUN_ID, 'TRAIN': TRAIN, 'DEV': DEV,
             'TOTAL': TOTAL, 'ENDS': ENDS, 'STEPS': STEPS}
    for name in ('sources', 'namespace', 'bound_parent', 'checked_data', 'initial_manifest',
                 'proof', 'train', 'verify_wandb', 'storage_needed'):
        scope[name] = bind(getattr(podcast, name), scope)
    shared_check = scope['checked_data']
    shared_namespace = scope['namespace']
    shared_manifest = scope['initial_manifest']

    def checked_data():
        if sha(ASSET / 'READY.json') != READY_SHA:
            raise ValueError('TIMIT input release was modified')
        shared_check()

    def namespace(rows):
        n = shared_namespace(rows)
        if rows == DEV:
            n['read_checkpoint_metadata'] = history
        return n

    def initial_manifest(calibration):
        m = shared_manifest(calibration)
        return {**m, 'experiment_id': RUN_ID, 'experiment_group': 'LibriBrain TIMIT',
                'checkpoint_retention': 'first, latest and each reporting-metric winner',
                'wandb': {**m['wandb'], 'run_name': 'LibriBrain TIMIT | T5 NCM | seed84'}}

    scope.update(checked_data=checked_data, namespace=namespace, initial_manifest=initial_manifest)
    return scope


def submit(stage, start=0, dependency=None):
    options = ['--cpus-per-task=4', '--mem=56G']
    if stage == 'proof':
        options += ['--gres=gpu:1', '--constraint=gpu_sku:L40S|gpu_sku:RTX8000',
                    '--time=01:00:00', '--time-min=00:25:00']
    elif stage == 'train':
        gpu = read(WORK / 'proof_pass.json')['gpu']
        kind = {'NVIDIA L40S': 'l40s', 'Quadro RTX 8000': 'rtx8000'}[gpu]
        options += [f'--gres=gpu:{kind}:1', '--time=04:00:00', '--time-min=01:15:00']
    elif stage == 'watch':
        options = ['--cpus-per-task=1', '--mem=4G', '--time=00:28:00']
    else:
        options = ['--cpus-per-task=2', '--mem=8G', '--time=00:15:00']
    env = [f'PYTHONPATH={ROOT}:{ROOT}/scripts:{ROOT}/vendor/ncm', 'PYTHONNOUSERSITE=1',
           'PYTHONUNBUFFERED=1', 'OMP_NUM_THREADS=4', 'CUBLAS_WORKSPACE_CONFIG=:4096:8',
           'HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1', 'WANDB_INIT_TIMEOUT=600', 'WANDB_MODE=online']
    command = shlex.join(['env', *env, str(admission.PYTHON), str(SOURCE), stage, '--start', str(start)])
    return int(run(['sbatch', '-M', 'htc', '-A', 'engs-pnpl', '-p', 'short,interactive',
                    '--qos=standard', '--parsable', '--no-requeue', f'--job-name=PNT_LibriTIMIT_{stage}',
                    f'--output={WORK}/%x-%j.log', *options,
                    *([f'--dependency=afterany:{dependency}'] if dependency else []),
                    f'--wrap=umask 077 && exec {command}']).split(';')[0])


def advance(state, scope):
    if state.get('status') in ('FAILED', 'COMPLETED_FIXED40'):
        return None
    if 'proof_job' not in state:
        state['status'] = 'WAITING_GPU_PROOF_SLOT'
        if len(admission.shared_gpu_inventory(ROOT, runner=run)) < 4:
            state['proof_job'] = submit('proof')
        else:
            return None
    proof = state['proof_job']
    result = admission.accounting(proof)
    if result != ('COMPLETED', '0:0'):
        state['status'] = 'FAILED' if result[0] in admission.TERMINAL else 'WAITING_PROOF'
        state['accounting'] = result
        return None if state['status'] == 'FAILED' else proof
    receipt = read(WORK / 'proof_pass.json')
    assert (receipt['status'], int(receipt['job']), receipt['manifest_sha256']) == ('PASSED', proof, sha(MANIFEST))
    jobs = state.setdefault('training_jobs', [])
    if jobs:
        job, target = jobs[-1]
        result = admission.accounting(job)
        if result != ('COMPLETED', '0:0'):
            state['status'] = 'FAILED' if result[0] in admission.TERMINAL else 'WAITING_TRAIN'
            state['accounting'] = result
            return None if state['status'] == 'FAILED' else job
        segment = read(WORK / f'segment_{target:06d}.json')
        assert (int(segment['job']), segment['update'], segment['manifest_sha256']) == (job, target, sha(MANIFEST))
        state['update'] = target
        if 'wandb_job' not in state:
            state['wandb_job'] = submit('verify-wandb')
        if target == TOTAL:
            state['status'] = 'COMPLETED_FIXED40'
            return None
    start = state.get('update', 0)
    end = next(end for end in ENDS if end > start)
    needed = scope['storage_needed'](start, end)
    if shutil.disk_usage(ROOT).free < needed:
        state.update(status='WAITING_STORAGE', required_bytes=needed)
        return None
    if len(admission.shared_gpu_inventory(ROOT, runner=run)) >= 4:
        state['status'] = 'WAITING_GPU_TRAIN_SLOT'
        return None
    job = submit('train', start)
    jobs.append([job, end])
    state['status'] = 'SUBMITTED_TRAIN'
    return job


def append_controller(ledger, after=None):
    assert len(ledger['watchers']) < 384
    job = submit('watch', dependency=after)
    ledger['watchers'].append(job)
    save(LEDGER, ledger)


def watch(scope):
    own = int(os.environ['SLURM_JOB_ID'])
    ledger = read(LEDGER)
    if ledger['watchers'][-1] != own:
        raise ValueError('Superseded TIMIT controller')
    deadline = datetime.fromisoformat(ledger['deadline'])
    for _ in range(22):
        if datetime.now(timezone.utc) >= deadline:
            break
        with admission.LOCK.open('r+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = read(STATE) if STATE.exists() else {}
            after = advance(state, scope)
            save(STATE, state)
        if state['status'] in ('FAILED', 'COMPLETED_FIXED40'):
            return
        if after:
            append_controller(ledger, after)
            return
        time.sleep(60)
    if datetime.now(timezone.utc) < deadline:
        append_controller(ledger, own)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('check', 'launch', 'watch', 'proof', 'train', 'verify-wandb'))
    p.add_argument('--start', type=int, default=0)
    args = p.parse_args()
    os.umask(0o077)
    assert ROOT.cwd() == ROOT
    scope = worker_scope()
    if args.action == 'check':
        scope['checked_data']()
        scope['bound_parent']()
        for source in scope['sources']():
            compile(source, '<TIMIT recipe>', 'exec')
        assert scope['namespace'](DEV)['read_checkpoint_metadata'] is history
        print(f'Verified released inputs and compiled TIMIT recipe for {TOTAL} updates', flush=True)
        return
    if args.action == 'launch':
        WORK.mkdir(parents=True, exist_ok=True)
        with (WORK / 'launch.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not LEDGER.exists():
                append_controller({'deadline': (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(),
                                   'watchers': []})
        print(json.dumps(read(LEDGER)), flush=True)
        return
    assert os.environ['SLURM_JOB_ID'].isdecimal()
    if args.action == 'watch':
        watch(scope)
    elif args.action == 'verify-wandb':
        scope['verify_wandb']()
    else:
        from brainncm.deterministic_execution_20261210 import configure
        configure()
        if args.action == 'proof':
            scratch = os.environ.get('SLURM_TMPDIR') or os.environ.get('TMPDIR') or '/tmp'
            assert shutil.disk_usage(scratch).free >= 4 * 2**30
            with TemporaryDirectory(prefix='timit-proof-', dir=scratch) as tmp:
                scope['proof'](Path(tmp) / 'replay')
        else:
            scope['train'](args.start)
            retain(ENDS[[0, *ENDS].index(args.start)])


if __name__ == '__main__':
    main()
