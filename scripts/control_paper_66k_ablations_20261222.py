"""Admit the registered paper arms without exceeding the shared ARC GPU cap."""

from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import run_paper_66k_ablation_20261222 as paper
from brainncm.paper_66k_ablation_20261222 import ARMS

ROOT = paper.ALLOCATION_ROOT
RUNTIME = paper.parent.ROOT
CAMPAIGN = paper.CAMPAIGN
PYTHON = ROOT / '.venv-arc-20261221/bin/python'
CONTROLLER = CAMPAIGN / 'controller.json'
STATE = CAMPAIGN / 'state.json'
LOCK = paper.PARENT_WORK / 'controller.lock'
REGISTER = CAMPAIGN / 'registration.json'
DEFERRED = {'9687951', '9729331'}
DEFERRED_ARMS = {'no-ada-loss', 'no-t5-loss'}
FAILED_PROOFS = {'no-t5-family': 9741704, 'no-ada-family': 9741790}
TYPES = {'NVIDIA H100 PCIe': ('h100', 'gpu_sku:H100&cpu_sku:Gold_6342'),
         'NVIDIA L40S': ('l40s', 'gpu_sku:L40S')}
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED',
            'DEADLINE', 'REVOKED'}
GPU_OPTIONS = ('--gres=gpu:1', '--constraint=(gpu_sku:H100&cpu_sku:Gold_6342)|gpu_sku:L40S')


def call(*args):
    return subprocess.check_output(args, text=True, timeout=40).strip()


def account(job):
    rows = call('sacct', '-M', 'htc', '-X', '-nP', '-j', str(job), '-o', 'JobID,State,ExitCode')
    for row in rows.splitlines():
        job_id, status, code = row.split('|')
        if job_id == str(job):
            return status.split()[0].rstrip('+'), code
    return 'UNKNOWN', ''


def gpu_inventory():
    rows = call('squeue', '-M', 'htc', '-A', 'engs-asr,engs-pnpl', '-h', '-o', '%u|%i|%j|%b|%Q')
    return sum(user in {'glandau', 'jesu4761'} and 'gpu' in resources
               and name.startswith(('PNT_', 'NAD_', 'final-varsity-', 'brainncm-ib2t-setup'))
               and (job not in DEFERRED or priority != '0')
               for user, job, name, resources, priority in (row.split('|') for row in rows.splitlines()))


def submit_arm(arm, action, at=0, gpu=None):
    args = [str(RUNTIME / 'scripts/run_paper_66k_ablation_20261222.py'), action, '--arm', arm]
    options = ['--no-requeue']
    if action == 'prove':
        args[0] = str(RUNTIME / 'scripts/prove_paper_66k_json_binding_20261222.py')
        options += ['--cpus-per-task=4', '--mem=48G', '--time=01:00:00', '--time-min=00:20:00', *GPU_OPTIONS]
    elif action == 'train':
        gres, feature = TYPES[gpu]
        options += [f'--gres=gpu:{gres}:1', f'--constraint={feature}', '--cpus-per-task=4',
                    '--mem=192G', '--time=12:00:00', '--time-min=03:00:00']
        args += ['--start', str(at)]
    else:
        options += ['--cpus-per-task=1', '--mem=8G', '--time=00:15:00']
    return submit(f'final-varsity-paper66k-{arm}-{action}', args, options)


def submit(name, args, options):
    paths = ':'.join(map(str, (RUNTIME, RUNTIME / 'scripts', RUNTIME / 'vendor/ncm', ROOT.parent / 'IB2T/vendor')))
    env = [f'PYTHONPATH={paths}', 'PYTHONNOUSERSITE=1', 'WANDB_MODE=online', 'PYTHONUNBUFFERED=1',
           'CUBLAS_WORKSPACE_CONFIG=:4096:8', 'HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1']
    wrap = f'cd {shlex.quote(str(RUNTIME))} && umask 077 && exec ' + shlex.join(
        ['env', *env, str(PYTHON), *args])
    return int(call('sbatch', '-M', 'htc', '-A', 'engs-asr', '-p', 'short,interactive', '--qos=standard',
                    '--parsable', f'--job-name={name}', f'--output={CAMPAIGN}/logs/%x-%j.log',
                    *options, f'--wrap={wrap}').split(';')[0])


def allow_gpu(storage):
    return (gpu_inventory() < 4 and shutil.disk_usage(CAMPAIGN).free >= storage)


def advance(arm, state, hashes):
    work = CAMPAIGN / arm
    if state.get('status') in {'FAILED', 'COMPLETED_FIXED40'}:
        return
    jobs = state.setdefault('jobs', [])
    if 'proof' not in state:
        state['status'] = 'WAITING_FOR_GPU_PROOF_SLOT'
        if allow_gpu(paper.parent.STORAGE_FLOOR + 4 * 2**30):
            state.update(status='SUBMITTED_PROOF', proof=submit_arm(arm, 'prove'))
        return
    proof_state, code = account(state['proof'])
    if (proof_state, code) != ('COMPLETED', '0:0'):
        state['status'] = 'FAILED' if proof_state in TERMINAL else 'WAITING_FOR_PROOF'
        state['proof_accounting'] = [proof_state, code]
        return
    proof = paper.parent.read(work / 'proof_pass.json')
    if (proof.get('manifest_sha256'), proof.get('job_id'), proof.get('mask_losses_and_split_replay_verified')) != (
            hashes[arm]['manifest_sha256'], str(state['proof']), True) or proof.get('gpu') not in TYPES:
        state.update(status='FAILED', reason='The canonical ablation proof has incorrect lineage')
        return
    start = 0
    if jobs:
        training_status, exit_code = account(jobs[-1])
        if (training_status, exit_code) != ('COMPLETED', '0:0'):
            state['status'] = 'FAILED' if training_status in TERMINAL else 'WAITING_FOR_TRAIN'
            state['training_accounting'] = [training_status, exit_code]
            return
        receipt = paper.parent.read(work / 'last_segment.json')
        if (receipt['job_id'], receipt['manifest_sha256']) != (str(jobs[-1]), hashes[arm]['manifest_sha256']):
            state.update(status='FAILED', reason='Missing exact own segment receipt')
            return
        start = state['committed_update'] = receipt['update']
    if start >= 8356 and not (work / 'wandb_epoch01.json').exists():
        if 'wandb_check' not in state:
            state['wandb_check'] = submit_arm(arm, 'verify-wandb')
        elif account(state['wandb_check'])[0] in TERMINAL:
            state.update(status='FAILED', reason='The first saved validation panel did not pass W&B readback')
            return
        state['status'] = 'WAITING_FOR_WANDB_READBACK'
        return
    if start == 334240:
        if receipt['status'] != 'COMPLETED_FIXED40':
            raise ValueError('The final 334240-update segment was not committed')
        state['status'] = 'COMPLETED_FIXED40'
        return
    if len(jobs) >= 160:
        state.update(status='FAILED', reason='Allocation limit reached')
        return
    state['status'] = 'WAITING_FOR_GPU_TRAIN_SLOT'
    retained = sum(path.stat().st_size for path in (work / 'training').glob('*.pt') if path.is_file())
    required = paper.parent.STORAGE_FLOOR + max(0, paper.parent.FULL_RESERVE - retained)
    if allow_gpu(required):
        jobs.append(submit_arm(arm, 'train', start, proof['gpu']))
        state['status'] = 'SUBMITTED_TRAIN'


def tick():
    hashes = paper.parent.read(REGISTER)['arms']
    states = paper.parent.read(STATE) if STATE.exists() else {arm: {} for arm in ARMS}
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for arm in ARMS:
            if arm in DEFERRED_ARMS:
                states[arm]['status'] = 'DEFERRED_BY_USER'
            else:
                advance(arm, states[arm], hashes)
            paper.parent.save(STATE, states)
    return states


def next_controller(ledger, after):
    if len(ledger['jobs']) >= 384:
        raise ValueError('Bounded ARC controller budget reached')
    job = submit('final-varsity-paper66k-controller', [str(Path(__file__).resolve()), 'watch'],
                 ['--cpus-per-task=1', '--mem=3G', '--time=00:27:00', f'--dependency=afterany:{after}'])
    ledger['jobs'].append(job)
    paper.parent.save(CONTROLLER, ledger)


def migrate():
    """Replace only the old CPU watcher and reopen the two exact failed proofs."""
    receipt = CAMPAIGN / 'family_scope_amendment.json'
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            raise FileExistsError(receipt)
        ledger = paper.parent.read(CONTROLLER)
        old = ledger['jobs'][-1]
        active = call('squeue', '-M', 'htc', '-h', '-j', str(old), '-o', '%i|%u|%j|%b|%T')
        fields = active.split('|')
        if fields[:4] != [str(old), 'jesu4761', 'final-varsity-paper66k-controller', 'N/A']:
            raise ValueError('Expected the single existing CPU-only campaign controller')
        state = paper.parent.read(STATE)
        for arm in DEFERRED_ARMS:
            if state[arm].get('jobs') or state[arm].get('proof'):
                raise ValueError('A loss-only arm was admitted. Inspect it before changing its state.')
        for arm, failed in FAILED_PROOFS.items():
            row = state[arm]
            log = CAMPAIGN / 'logs' / f'final-varsity-paper66k-{arm}-prove-{failed}.log'
            text = log.read_text()
            if (row.get('proof'), row['status'], account(failed)) != (failed, 'FAILED', ('FAILED', '1:0')):
                raise ValueError(f'Unexpected failed proof accounting for {arm}')
            if row.get('jobs') or "NameError: name 'json' is not defined" not in text or 'COMPLETED_TECHNICAL4' not in text:
                raise ValueError(f'Unexpected proof failure type for {arm}')
            row.setdefault('previous_proofs', []).append(
                {'job': row.pop('proof'), 'reason': 'Missing JSON import in proof verifier'})
            row.pop('proof_accounting', None)
            row['status'] = 'WAITING_FOR_GPU_PROOF_SLOT'
        for arm in DEFERRED_ARMS:
            state[arm]['status'] = 'DEFERRED_BY_USER'
        next_controller(ledger, old)
        paper.parent.save(STATE, state)
        call('scancel', '-M', 'htc', str(old))
        value = {'status': 'ACTIVATED_THREE_PAPER_FAMILIES', 'previous_controller': old,
                 'controller': ledger['jobs'][-1], 'deferred_arms': sorted(DEFERRED_ARMS),
                 'reopened_failed_proofs': FAILED_PROOFS}
        paper.parent.save(receipt, value)
        print(json.dumps(value), flush=True)


def main():
    own = int(os.environ['SLURM_JOB_ID'])
    if sys.argv[1:] == ['arm']:
        if CONTROLLER.exists():
            raise FileExistsError(CONTROLLER)
        ledger = {'jobs': [own], 'deadline': (datetime.now(timezone.utc) + timedelta(days=7)).isoformat()}
        paper.parent.save(CONTROLLER, ledger)
    else:
        ledger = paper.parent.read(CONTROLLER)
    if ledger['jobs'][-1] != own:
        raise ValueError('Superseded ablation controller')
    deadline = datetime.fromisoformat(ledger['deadline'])
    stop = time.monotonic() + 24 * 60
    while time.monotonic() < stop and datetime.now(timezone.utc) < deadline:
        state = tick()
        print(json.dumps(state, sort_keys=True), flush=True)
        if all(row['status'] in {'FAILED', 'COMPLETED_FIXED40', 'DEFERRED_BY_USER'} for row in state.values()):
            return
        time.sleep(60)
    if datetime.now(timezone.utc) < deadline:
        next_controller(ledger, own)


if __name__ == '__main__':
    if sys.argv[1:] == ['migrate']:
        migrate()
    else:
        main()
