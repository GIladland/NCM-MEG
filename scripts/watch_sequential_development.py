#!/usr/bin/env python3
"""Bounded CPU dependency chain enforcing the user's experiment order."""
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
OUT = ROOT / 'campaign-status/sequential_20261115'
LANES = {'NCM-322': ROOT / 'campaign-status/no_ada_20261111/lane_NAD_CONTRASTIVE.json',
         'NCM-342': ROOT / 'campaign-status/contrastive_code_corruption_20261115/lane_seed82.json'}
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'NODE_FAIL', 'BOOT_FAIL',
            'OUT_OF_MEMORY', 'PREEMPTED', 'REVOKED', 'DEADLINE'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    return subprocess.check_output(args, cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()


def save(path, value):
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def account(job):
    raw = run(['sacct', '--clusters=htc', '-n', '-X', '-P', '-j', str(job), '--format=JobIDRaw,State,ExitCode'])
    rows = [line.split('|') for line in raw.splitlines() if line.split('|')[0] == str(job)]
    if len(rows) != 1:
        raise ValueError('Unresolved scheduler accounting: ' + str(job))
    return rows[0][1].split()[0].rstrip('+'), rows[0][2]


def complete(eid, ledger):
    manifest_path = ROOT / f'experiment-manifests/{eid}.json'
    m = read(manifest_path)
    result = Path(m['artifact_root']) / 'result.json'
    if not result.exists():
        return False
    r = read(result)
    if r['manifest_sha256'] != sha(manifest_path):
        raise ValueError('Foreign completion result: ' + eid)
    if (r['status'], r['epoch'], r['update']) != ('COMPLETED_FIXED60', 60, m['updates']):
        raise ValueError('Not the registered successful full endpoint: ' + eid)
    last = ledger['jobs'][-1]
    if last['experiment_id'] != eid or last['end_update'] != m['updates']:
        raise ValueError('Completion does not match final request')
    if account(last['job_id']) != ('COMPLETED', '0:0'):
        raise ValueError('Final model allocation is not successfully complete')
    return True


def callback(state, parent):
    if len(state.get('callbacks', [])) >= 64:
        raise ValueError('Bounded callback count exhausted')
    status, _ = account(parent)
    if status in TERMINAL:
        raise ValueError('No live continuation to wait for; inspect scientific/infrastructure result')
    command = ['sbatch', '--clusters=htc', '--hold', '--parsable',
        '--dependency=afterany:' + str(parent), 'submit-jobs/sequential_development_watch.sbatch']
    jid = int(run(command).split(';')[0])
    raw = run(['scontrol', '--clusters=htc', 'show', 'job', str(jid), '-o'])
    for expected in ['JobState=PENDING', 'RunTime=00:00:00',
                     'Command=' + str(ROOT / command[-1]), 'WorkDir=' + str(ROOT), 'afterany:' + str(parent)]:
        if expected not in raw:
            raise ValueError('Leave new watcher held: ' + raw)
    if 'gres/gpu' in raw or 'TresPerNode=gpu:' in raw:
        raise ValueError('Leave watcher held: CPU-only required')
    state.setdefault('callbacks', []).append({'job_id': jid, 'parent_controller_job_id': parent, 'command': command})
    save(OUT / 'state.json', state)
    run(['scontrol', '--clusters=htc', 'release', str(jid)])


def main():
    registration = read(OUT / 'controller_registration.json')
    for rel, expected in registration['sources'].items():
        if sha(ROOT / rel) != expected:
            raise ValueError('Sequential controller source drift: ' + rel)
    for eid, expected in registration['preserved_scientific_manifest_sha256'].items():
        if sha(ROOT / f'experiment-manifests/{eid}.json') != expected:
            raise ValueError('Original scientific manifest drift: ' + eid)
    if dt.datetime.now(dt.timezone.utc) > dt.datetime.fromisoformat(registration['expires_at_utc']):
        raise ValueError('Bounded sequential controller expired')
    with (ROOT / 'campaign-status/no_ada_20261111/dispatcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(OUT / 'state.json')
        if state['status'] in {'DUAL_TASK_REGISTRATION_NEXT', 'BLOCKED_REQUIRES_REVIEW'}:
            print(json.dumps(state)); return
        try:
            baseline = read(LANES['NCM-322'])
            if not complete('NCM-322', baseline):
                state['status'] = 'WAITING_FOR_ADA_CONTRASTIVE_FULL60'
                callback(state, baseline['jobs'][-1]['controller_job_id'])
            else:
                corruption = read(LANES['NCM-342'])
                if not state.get('corruption_released'):
                    from brainncm.native_only_execution import verify_registration
                    from register_code_corruption import provenance_verify
                    from monitor_epoch30_code_corruption import gpu_jobs
                    verify_registration()
                    provenance_verify(ROOT / 'experiment-manifests/NCM-342.json')
                    jobs = gpu_jobs()
                    if len(jobs) > 4 or sum(name.startswith('NAD_') for _, name in jobs) > 3:
                        raise ValueError('Leave corruption held: global resource cap exceeded')
                    held = read(OUT / 'adoption.json')['held_corruption']
                    last = corruption['jobs'][-1]
                    if any(last[key] != held[key] for key in ['job_id', 'controller_job_id', 'end_update', 'attempt']):
                        raise ValueError('Held corruption request changed')
                    raw = run(['scontrol', '--clusters=htc', 'show', 'job', str(last['job_id']), '-o'])
                    for expected in ['JobState=PENDING', 'RunTime=00:00:00', 'Reason=JobHeldUser',
                                     'Command=' + str(ROOT / 'submit-jobs/native_only_model.sbatch')]:
                        if expected not in raw:
                            raise ValueError('Expected exact held fresh corruption request: ' + raw)
                    state['status'] = 'RELEASING_CORRUPTION_AFTER_BASELINE_FULL60'
                    save(OUT / 'state.json', state)
                    run(['scontrol', '--clusters=htc', 'release', str(last['job_id'])])
                    state['corruption_released'] = True
                    corruption['sequential_execution']['released_after_NCM322_full60'] = True
                    save(LANES['NCM-342'], corruption)
                if complete('NCM-342', corruption):
                    state.update(status='DUAL_TASK_REGISTRATION_NEXT',
                        next_architecture='Semantic ADA contrastive plus temporal phoneme/subword CTC; requires new independent scientific registration and stage gates.',
                        new_dual_task_jobs_submitted=0)
                    save(OUT / 'state.json', state)
                else:
                    state['status'] = 'WAITING_FOR_CORRUPTION_FULL60'
                    callback(state, corruption['jobs'][-1]['controller_job_id'])
        except Exception as error:
            state.update(status='BLOCKED_REQUIRES_REVIEW', error=repr(error))
            save(OUT / 'state.json', state)
            raise
        print(json.dumps(state, indent=2))


if __name__ == '__main__':
    main()
