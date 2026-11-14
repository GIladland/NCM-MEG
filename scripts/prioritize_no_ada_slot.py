#!/usr/bin/env python3
"""One-time priority deferral of an unused T5 allocation; preserve exact resume.

This does not change any scientific source, manifest, update budget or stage.
Run only after the user requests priority for the registered no-ADA arms.
"""
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'campaign-status/no_ada_20261111'
LEDGER = ROOT / 'campaign-status/principled_start_20261110/lane_T5O768.json'


def run(args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def detail(job):
    return run(['scontrol', '--clusters=htc', 'show', 'job', str(job), '-o'])


def save(path, data):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def main():
    path = OUT / 'priority_deferral_20261111.json'
    if path.exists():
        raise FileExistsError('Priority deferral already recorded; inspect its outcome')
    with (OUT / 'dispatcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        protocol = json.loads((ROOT / 'experiment-manifests/no_ada_execution_v1.json').read_text())
        for rel, expected in protocol['sources'].items():
            if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != expected:
                raise ValueError('Registered source drift: ' + rel)
        ledger = json.loads(LEDGER.read_text())
        prior = ledger['jobs'][-1]
        m = json.loads((ROOT / f'experiment-manifests/{prior["experiment_id"]}.json').read_text())
        if m['family'] != 'T5O768' or m['seed'] != 82 or m['phase'] != 'full':
            raise ValueError('Only the seed82 full T5 continuation is eligible')
        job, controller = prior['job_id'], prior['controller_job_id']
        before, callback = detail(job), detail(controller)
        if ('JobState=PENDING ' not in before or 'RunTime=00:00:00 ' not in before
                or 'JobName=PNT_T5O768_s82_full_' not in before or 'UserId=glandau(' not in before):
            raise ValueError('T5 has started or identity changed; do not interrupt it')
        if ('JobState=PENDING ' not in callback or 'RunTime=00:00:00 ' not in callback
                or f'Dependency=afterany:{job}' not in callback):
            raise ValueError('Callback has started or dependency changed')
        previous = m['segment_ends'][m['segment_ends'].index(prior['end_update']) - 1]
        marker = json.loads((Path(m['artifact_root']) / f'SEGMENT_{previous:06d}.json').read_text())
        manifest_sha = hashlib.sha256((ROOT / f'experiment-manifests/{prior["experiment_id"]}.json').read_bytes()).hexdigest()
        if marker['manifest_sha256'] != manifest_sha or marker['update'] != previous or marker['status'] != 'SEGMENT_COMPLETE':
            raise ValueError('Missing exact prior committed segment')
        request = {k: prior[k] for k in ['experiment_id', 'end_update', 'attempt']}
        receipt = {'status': 'PREPARED', 'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'user_authorization': 'User2026-11-11: priority now to non-ADA runs; cosine later.',
            'deferred_zero_runtime_GPU_job': job, 'unused_CPU_controller': controller,
            'before_GPU_job': before, 'before_CPU_controller': callback,
            'exact_resubmission_request': request, 'previous_committed_update': previous,
            'manifest_sha256': manifest_sha, 'running_model_jobs_interrupted': 0,
            'scientific_budget_changed': False, 'retry_attempt_consumed': False,
            'confirmation_opened': False, 'original_ledger': ledger}
        save(path, receipt)
        run(['scontrol', '--clusters=htc', 'hold', str(job)])
        held = detail(job)
        if 'JobState=PENDING ' not in held or 'RunTime=00:00:00 ' not in held:
            raise ValueError('Race: inspect held job; do not cancel a running model')
        run(['scontrol', '--clusters=htc', 'hold', str(controller)])
        held_callback = detail(controller)
        if 'JobState=PENDING ' not in held_callback or 'RunTime=00:00:00 ' not in held_callback:
            raise ValueError('Callback started during priority handoff')
        # Mark the exact same request ready BEFORE cancellation so no global
        # callback can interpret this administrative deferral as a failed fit.
        ledger['processed_job_id'] = job
        ledger['next_request'] = request
        ledger['ready_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        ledger['status'] = 'READY_FOR_GLOBAL_SLOT'
        prior['administratively_deferred_before_start'] = str(path)
        ledger['events'].append({'job_id': job, 'experiment_id': prior['experiment_id'],
            'state': 'ADMINISTRATIVE_ZERO_RUNTIME_DEFERRAL', 'exitcode': None,
            'at_utc': receipt['at_utc'], 'exact_request_preserved': request})
        save(LEDGER, ledger)
        run(['scancel', '--clusters=htc', str(controller)])
        run(['scancel', '--clusters=htc', str(job)])
        receipt['status'] = 'DEFERRED_EXACT_REQUEST_PRESERVED'
        save(path, receipt)
    subprocess.run(['python', 'scripts/dispatch_no_ada.py'], cwd=ROOT, check=True)
    receipt['status'] = 'PRIORITY_DISPATCH_COMPLETED'
    save(path, receipt)
    print(json.dumps({k: receipt[k] for k in ['status', 'deferred_zero_runtime_GPU_job',
        'previous_committed_update', 'exact_resubmission_request', 'running_model_jobs_interrupted']}))


if __name__ == '__main__':
    main()
