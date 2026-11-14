#!/usr/bin/env python3
"""Operational replacement for CPU routing; scientific PNT sources stay fixed.

One global lock, at most four submitted GPU jobs, at most one no-ADA job.
All running jobs finish normally. Registered exact resumes, gates and retry
limits apply independently to every arm. No confirmation is opened here.
"""
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'campaign-status/no_ada_20261111'
OLD = ROOT / 'campaign-status/principled_start_20261110'
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'NODE_FAIL',
            'PREEMPTED', 'BOOT_FAIL', 'OUT_OF_MEMORY', 'DEADLINE', 'REVOKED'}
RETRY = {'TIMEOUT', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL'}


def run(args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def account(job):
    raw = run(['sacct', '--clusters=htc', '-n', '-X', '-P', '-j', str(job),
               '--format=JobIDRaw,State,ExitCode'])
    rows = [s.split('|') for s in raw.splitlines() if s.split('|')[0] == str(job)]
    if len(rows) != 1:
        raise ValueError('Missing accounting: ' + str(job))
    return rows[0][1].split()[0].rstrip('+'), rows[0][2]


def next_request(prior, state, exitcode, sequences):
    """Pure gate/segment transition; failure never silently promotes a stage."""
    eid = prior['experiment_id']
    m = read(ROOT / f'experiment-manifests/{eid}.json')
    end = prior['end_update']
    marker = Path(m['artifact_root']) / (
        'result.json' if end == m['updates'] else f'SEGMENT_{end:06d}.json')
    record = read(marker) if marker.exists() else None
    ok = state == 'COMPLETED' and exitcode == '0:0' and record is not None
    if ok:
        if record['manifest_sha256'] != sha(ROOT / f'experiment-manifests/{eid}.json') or record['update'] != end:
            raise ValueError('Completion identity mismatch: ' + eid)
        ok = record['status'] in {'PASSED', 'SEGMENT_COMPLETE', 'COMPLETED_FIXED60'}
    if not ok and state in RETRY and prior['attempt'] == 1:
        return {'experiment_id': eid, 'end_update': end, 'attempt': 2}, record
    if ok and end < m['updates']:
        return {'experiment_id': eid,
                'end_update': m['segment_ends'][m['segment_ends'].index(end) + 1],
                'attempt': 1}, record
    sequence = sequences[str(m['seed'])]
    index = sequence.index(eid)
    if ok and index < 3:
        eid = sequence[index + 1]
    elif m['seed'] == 82:
        eid = sequences['83'][0]
    else:
        return None, record
    m = read(ROOT / f'experiment-manifests/{eid}.json')
    return {'experiment_id': eid, 'end_update': m['segment_ends'][0], 'attempt': 1}, record


def gpu_queue():
    jobs = []
    raw = run(['squeue', '--clusters=htc', '-h', '-u', 'glandau', '-o', '%i|%j|%Z'])
    for line in raw.splitlines():
        jid, name, workdir = line.split('|')
        if workdir != str(ROOT):
            continue
        detail = run(['scontrol', '--clusters=htc', 'show', 'job', jid, '-o'])
        if 'gres/gpu' in detail or 'TresPerNode=gpu:' in detail:
            if not name.startswith(('PNT_', 'NAD_')):
                raise ValueError('Unregistered competing GPU writer: ' + name)
            jobs.append((jid, name))
    if len(jobs) > 4:
        raise ValueError('Global four-GPU width exceeded')
    if sum(name.startswith('NAD_') for _, name in jobs) > 1:
        raise ValueError('No-ADA allocation width exceeded')
    return jobs


def callback(job):
    cmd = ['sbatch', '--clusters=htc', '--hold', '--parsable',
           f'--dependency=afterany:{job}', '--job-name=NAD_dispatch',
           'submit-jobs/no_ada_dispatch.sbatch']
    cid = int(run(cmd).split(';')[0])
    run(['scontrol', '--clusters=htc', 'release', str(cid)])
    return cid


def main():
    protocol = read(ROOT / 'experiment-manifests/no_ada_execution_v1.json')
    for rel, h in protocol['sources'].items():
        if sha(ROOT / rel) != h:
            raise ValueError('Operational source drift: ' + rel)
    registration = read(OUT / 'model_registration.json')
    for eid, h in registration['manifest_sha256'].items():
        if sha(ROOT / f'experiment-manifests/{eid}.json') != h:
            raise ValueError('No-ADA registration drift: ' + eid)
    if not (OUT / 'routing_adoption.json').exists():
        raise ValueError('Existing controllers must be safely adopted first')
    with (OUT / 'dispatcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        registrations = [(OLD, read(OLD / 'model_registration.json')),
                         (OUT, registration)]
        ready = []
        for folder, reg in registrations:
            for family, sequences in reg['arms'].items():
                path = folder / f'lane_{family}.json'
                ledger = read(path) if path.exists() else {'family': family, 'jobs': [], 'events': []}
                if not ledger['jobs']:
                    eid = sequences['82'][0]
                    m = read(ROOT / f'experiment-manifests/{eid}.json')
                    ledger['next_request'] = {'experiment_id': eid, 'end_update': m['segment_ends'][0], 'attempt': 1}
                    ledger.setdefault('ready_at_utc', datetime.datetime.now(datetime.timezone.utc).isoformat())
                else:
                    prior = ledger['jobs'][-1]
                    if ledger.get('processed_job_id') != prior['job_id']:
                        state, exitcode = account(prior['job_id'])
                        if state not in TERMINAL:
                            continue
                        request, record = next_request(prior, state, exitcode, sequences)
                        ledger['events'].append({'job_id': prior['job_id'], 'experiment_id': prior['experiment_id'],
                            'state': state, 'exitcode': exitcode, 'record_status': (record or {}).get('status'),
                            'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
                        ledger['processed_job_id'] = prior['job_id']
                        ledger['next_request'] = request
                        ledger['ready_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                ledger['status'] = 'READY_FOR_GLOBAL_SLOT' if ledger.get('next_request') else 'LANE_FINISHED'
                save(path, ledger)
                if ledger.get('next_request'):
                    m = read(ROOT / f'experiment-manifests/{ledger["next_request"]["experiment_id"]}.json')
                    ready.append((folder, path, ledger, m))
        jobs = gpu_queue()
        while len(jobs) < 4 and ready:
            nad_active = any(n.startswith('NAD_') for _, n in jobs)
            candidates = [r for r in ready if r[0] == OLD or not nad_active]
            if not candidates:
                break
            # Reserve the first available slot for the requested no-ADA study.
            # The other three rotate existing arms at exact segment boundaries.
            candidates.sort(key=lambda r: (
                0 if r[0] == OUT and not nad_active else 1,
                r[3]['seed'],
                {'smoke': 0, 'capacity4': 1, 'capacity32': 2, 'full': 3}[r[3]['phase']] if r[0] == OUT else 0,
                r[2]['ready_at_utc'],
                {'NAD_COMBINED': 0, 'NAD_POOLED': 1, 'NAD_TEMPORAL': 2}.get(r[2]['family'], 0)))
            folder, path, ledger, m = candidates[0]
            request = ledger['next_request']
            if len(gpu_queue()) >= 4:
                break
            no_ada = folder == OUT
            name = ('NAD_' if no_ada else 'PNT_') + f'{m["family"]}_s{m["seed"]}_{m["phase"]}_{request["end_update"]}_a{request["attempt"]}'
            cmd = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--job-name=' + name,
                   '--time=' + ('00:45:00' if m['phase'] == 'smoke' else '12:00:00' if m['phase'] == 'capacity32' else '08:00:00'),
                   f'--export=ALL,PNT_MANIFEST=experiment-manifests/{m["experiment_id"]}.json,PNT_END={request["end_update"]}',
                   'submit-jobs/no_ada_model.sbatch' if no_ada else 'submit-jobs/principled_model.sbatch']
            job = int(run(cmd).split(';')[0])
            entry = {**request, 'job_id': job, 'command': cmd, 'released': False}
            ledger['jobs'].append(entry)
            ledger['next_request'] = None
            ledger['status'] = 'HELD_PROOF'
            save(path, ledger)
            proof = gpu_queue()
            if len(proof) > 4:
                raise ValueError('Leave new job held: resource proof failed')
            entry['controller_job_id'] = callback(job)
            entry['global_GPU_jobs_held'] = [j for j, _ in proof]
            save(path, ledger)
            run(['scontrol', '--clusters=htc', 'release', str(job)])
            entry['released'] = True
            ledger['status'] = 'SCHEDULED'
            save(path, ledger)
            ready.remove(candidates[0])
            jobs = gpu_queue()
        save(OUT / 'dispatcher_latest.json', {
            'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'gpu_jobs': jobs, 'waiting_families': [r[2]['family'] for r in ready],
            'confirmation_opened': False})
        for script in ('select_principled_epochs.py', 'select_no_ada_epochs.py'):
            subprocess.run([sys.executable, str(ROOT / 'scripts' / script)], cwd=ROOT, check=True)
        print((OUT / 'dispatcher_latest.json').read_text())


if __name__ == '__main__':
    main()
