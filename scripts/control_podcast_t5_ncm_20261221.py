"""Admit the fixed Podcast release, exact GPU proof, and sequential training."""

import fcntl
import json
from pathlib import Path
import shlex
import shutil

from load_ahead_queue_20261130 import run, save
from register_code_corruption import read
from resume_armeni_loso_held002_20261221 import shared_gpu_inventory
from continue_podcast_t5_ncm_storage_20261222 import storage_needed
from run_podcast_t5_ncm_20261221 import FLOOR

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / 'campaign-status/podcast_t5_ncm_physical_20261221'
WORK = ROOT / 'campaign-status/podcast_t5_ncm_training_20261221'
ASSET = ROOT / 'artifacts/podcast_t5_ncm_20261221'
PYTHON = ROOT.parent / 'conda/envs/meg2sem/bin/python'
LOCK = ROOT / 'campaign-status/no_ada_20261111/dispatcher.lock'
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED', 'DEADLINE'}


def accounting(job):
    rows = run(['sacct', '-M', 'htc', '-X', '-nP', '-j', str(job), '-o', 'JobID,State,ExitCode'])
    for row in rows.splitlines():
        seen, state, code = row.split('|')
        if seen == str(job):
            return state.split()[0].rstrip('+'), code
    return 'UNKNOWN', ''


def submit(stage, update=0):
    worker = ROOT / 'scripts/run_podcast_t5_ncm_20261221.py'
    args = [stage]
    options = ['--cpus-per-task=4', '--no-requeue']
    if stage == 'release':
        worker = ROOT / 'scripts/release_podcast_t5_ncm_data_20261221.py'
        args = []
        options += ['--mem=12G', '--time=00:30:00']
    elif stage == 'verify-wandb':
        options += ['--mem=8G', '--time=00:12:00']
    else:
        options += ['--mem=56G']
        if stage == 'proof':
            options += ['--gres=gpu:1', '--constraint=gpu_sku:L40S|gpu_sku:RTX8000',
                        '--time=01:00:00', '--time-min=00:25:00']
        else:
            if update:
                worker = ROOT / 'scripts/continue_podcast_t5_ncm_storage_20261222.py'
            model = read(WORK / 'proof_pass.json')['gpu']
            gres, feature = {'NVIDIA L40S': ('l40s', 'L40S'), 'Quadro RTX 8000': ('rtx8000', 'RTX8000')}[model]
            options += [f'--gres=gpu:{gres}:1', f'--constraint=gpu_sku:{feature}',
                        '--time=04:00:00', '--time-min=01:00:00']
            args += ['--start', str(update)]
    env = [f'PYTHONPATH={ROOT}:{ROOT}/scripts:{ROOT}/vendor/ncm', 'PYTHONNOUSERSITE=1', 'PYTHONUNBUFFERED=1',
           'CUBLAS_WORKSPACE_CONFIG=:4096:8', 'OMP_NUM_THREADS=4', 'WANDB_INIT_TIMEOUT=600',
           'HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1', 'WANDB_MODE=online']
    wrap = f'cd {shlex.quote(str(ROOT))} && umask 077 && exec ' + shlex.join(
        ['env', *env, str(PYTHON), str(worker), *args])
    return int(run(['sbatch', '-M', 'htc', '-A', 'engs-pnpl', '-p', 'short,interactive', '--qos=standard', '--parsable',
                    f'--job-name=PNT_Podcast_{stage}', f'--output={WORK}/%x-%j.log', *options, f'--wrap={wrap}'])
               .split(';')[0])


def check_wandb(state):
    receipt = WORK / 'wandb_epoch01.json'
    if receipt.exists():
        state['wandb_epoch01'] = read(receipt)
        state['wandb_readback_status'] = 'VERIFIED_ONLINE'
        return
    attempts = state.setdefault('wandb_checks', [])
    if attempts and accounting(attempts[-1])[0] not in TERMINAL:
        state['wandb_readback_status'] = 'PENDING'
        return
    if len(attempts) >= 3:
        state['wandb_readback_status'] = 'CHECK_FAILED'
        return
    attempts.append(submit('verify-wandb'))
    state['wandb_readback_status'] = 'PENDING'


def advance(state):
    if state.get('status') == 'COMPLETED_FIXED40':
        check_wandb(state)
        return
    if state.get('status') == 'FAILED':
        return
    for stage, gate in (('release', ASSET / 'READY.json'), ('proof', WORK / 'proof_pass.json')):
        key = f'{stage}_job'
        if stage == 'release' and not gate.exists():
            if not (INPUTS / 'frozen_local_targets/READY.json').exists():
                state['status'] = 'WAITING_LOCAL_TEACHER_TARGETS'
                return
            if not (INPUTS / 'ada_targets/READY.json').exists():
                state['status'] = 'WAITING_EXACT_ADA_LABELS'
                return
        if key not in state and not gate.exists():
            if stage == 'proof' and len(shared_gpu_inventory(ROOT, runner=run)) >= 4:
                state['status'] = 'WAITING_GPU_PROOF_SLOT'
                return
            if shutil.disk_usage(ROOT).free < FLOOR + 512 * 2**20:
                state['status'] = 'WAITING_STORAGE'
                return
            state[key] = submit(stage)
        if key in state:
            result = accounting(state[key])
            if result != ('COMPLETED', '0:0'):
                state.update(status='FAILED' if result[0] in TERMINAL else f'WAITING_{stage.upper()}',
                             stage_accounting=list(result))
                return
        if not gate.exists():
            raise ValueError(f'Missing completed Podcast {stage} receipt')
    manifest = read(WORK / 'manifest.json')
    update = state.get('update', 0)
    if update:
        check_wandb(state)
    jobs = state.setdefault('training_jobs', [])
    if jobs:
        job, target = jobs[-1]
        result = accounting(job)
        if result != ('COMPLETED', '0:0'):
            state.update(status='FAILED' if result[0] in TERMINAL else 'WAITING_TRAIN', stage_accounting=list(result))
            return
        receipt = read(WORK / f'segment_{target:06d}.json')
        if int(receipt['job']) != job or receipt['update'] != target:
            raise ValueError('Missing own completed segment')
        update = state['update'] = target
        check_wandb(state)
        if target == manifest['updates']:
            state['status'] = 'COMPLETED_FIXED40'
            return
    if len(shared_gpu_inventory(ROOT, runner=run)) >= 4:
        state['status'] = 'WAITING_GPU_TRAIN_SLOT'
        return
    target = next(end for end in manifest['segment_ends'] if end > update)
    required = storage_needed(update, target)
    if shutil.disk_usage(ROOT).free < required:
        state.update(status='WAITING_TRAIN_STORAGE', required_bytes=required)
        return
    jobs.append([submit('train', update), target])
    state.pop('required_bytes', None)
    state['status'] = 'SUBMITTED_TRAIN'


def main(server=False):
    WORK.mkdir(exist_ok=True)
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = WORK / 'state.json'
        state = read(path) if path.exists() else {}
        if server or not (WORK / 'arc_continuation.json').exists():
            advance(state)
            save(path, state)
        print(json.dumps(state))


if __name__ == '__main__':
    main()
