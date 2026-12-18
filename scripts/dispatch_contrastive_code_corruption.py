#!/usr/bin/env python3
"""One independent, gated contrastive CC10 lane under the global GPU lock."""
import datetime as dt
import fcntl
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
OUT = ROOT / 'campaign-status/contrastive_code_corruption_20261115'
from register_contrastive_code_corruption import read, sha
from register_code_corruption import provenance_verify
from monitor_epoch30_code_corruption import next_request, account, gpu_jobs, TERMINAL
from brainncm.loss_dynamics_v2 import validate_future_manifest


def run(args):
    return subprocess.check_output(args, cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()


def save(path, value):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    tmp.replace(path)


def has_capacity(jobs):
    return len(jobs) < 4 and sum(name.startswith('NAD_') for _, name in jobs) < 3


def main():
    reg = read(OUT / 'registration.json')
    for rel, expected in reg['sources'].items():
        if sha(ROOT / rel) != expected:
            raise ValueError('Registered source drift: ' + rel)
    for eid, expected in reg['manifest_sha256'].items():
        if sha(ROOT / f'experiment-manifests/{eid}.json') != expected:
            raise ValueError('Registered manifest drift: ' + eid)
    if sha(ROOT / reg['baseline_manifest']) != reg['baseline_manifest_sha256']:
        raise ValueError('Comparator baseline manifest changed')
    if read(OUT / 'preflight.json')['status'] != 'PASSED':
        raise ValueError('CPU preflight missing')
    with (ROOT / reg['resource_policy']['shared_dispatcher_lock']).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = OUT / 'lane_seed82.json'
        ledger = read(path) if path.exists() else {'family': 'CONTRASTIVE_CC10',
            'jobs': [], 'events': [], 'next_request': {'experiment_id': 'NCM-339', 'end_update': 2, 'attempt': 1}}
        if ledger.get('status') == 'TERMINAL':
            print(json.dumps(ledger)); return
        if ledger['jobs']:
            prior = ledger['jobs'][-1]
            state, exitcode = account(prior['job_id'])
            if state not in TERMINAL:
                print(json.dumps({'status': 'ALREADY_ACTIVE', 'job': prior, 'scheduler_state': state})); return
            if ledger.get('processed_job_id') != prior['job_id']:
                request, record = next_request(prior, state, exitcode, reg)
                ledger['processed_job_id'] = prior['job_id']
                ledger['next_request'] = request
                ledger['events'].append({'job_id': prior['job_id'], 'state': state,
                    'exitcode': exitcode, 'record_status': (record or {}).get('status'),
                    'at_utc': dt.datetime.now(dt.timezone.utc).isoformat()})
                if request is None:
                    ledger['status'] = 'TERMINAL'; ledger['terminal_record'] = record
                    save(path, ledger); print(json.dumps(ledger)); return
        jobs = gpu_jobs()
        if not has_capacity(jobs):
            ledger['status'] = 'WAITING_FOR_GLOBAL_GPU_SLOT'
            callbacks = ledger.setdefault('resource_wait_callbacks', [])
            if len(callbacks) >= 144:
                save(path, ledger)
                raise ValueError('Bounded24-hour resource wait exhausted; review required')
            command = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--begin=now+10minutes',
                '--job-name=NAD_acc10_route', 'submit-jobs/contrastive_corruption_route.sbatch']
            jid = int(run(command).split(';')[0])
            callbacks.append(jid); save(path, ledger)
            run(['scontrol', '--clusters=htc', 'release', str(jid)])
            print(json.dumps({'status': ledger['status'], 'retry_job': jid})); return
        request = ledger['next_request']
        manifest = ROOT / f'experiment-manifests/{request["experiment_id"]}.json'
        m = provenance_verify(manifest); validate_future_manifest(m, ROOT)
        if m['seed'] != 82 or m['family'] != 'CONTRASTIVE_CC10':
            raise ValueError('Wrong arm/seed')
        wall = '00:45:00' if m['phase'] == 'smoke' else '12:00:00' if m['phase'] == 'capacity32' else '08:00:00'
        name = f'NAD_ACC10_s82_{m["phase"]}_{request["end_update"]}_a{request["attempt"]}'
        command = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--job-name='+name, '--time='+wall,
            f'--export=ALL,PNT_MANIFEST=experiment-manifests/{m["experiment_id"]}.json,PNT_END={request["end_update"]}',
            'submit-jobs/contrastive_corruption_model.sbatch']
        jid = int(run(command).split(';')[0])
        entry = {**request, 'job_id': jid, 'command': command, 'released': False}
        ledger['jobs'].append(entry); ledger['next_request'] = None
        ledger['status'] = 'HELD_FOR_RESOURCE_PROOF'; save(path, ledger)
        proof = gpu_jobs()
        if len(proof) > 4 or sum(n.startswith('NAD_') for _, n in proof) > 3:
            raise ValueError('Leave new job held: global resource proof failed')
        callback = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--dependency=afterany:'+str(jid),
            '--job-name=NAD_acc10_route', 'submit-jobs/contrastive_corruption_route.sbatch']
        cid = int(run(callback).split(';')[0])
        entry['controller_job_id'] = cid
        entry['global_GPU_jobs_at_submission'] = proof; save(path, ledger)
        run(['scontrol', '--clusters=htc', 'release', str(cid)])
        run(['scontrol', '--clusters=htc', 'release', str(jid)])
        entry['released'] = True; ledger['status'] = 'SCHEDULED'; save(path, ledger)
        print(json.dumps({'status': ledger['status'], 'new_job': entry}, indent=2))


if __name__ == '__main__':
    main()
