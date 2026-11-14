#!/usr/bin/env python3
"""Release the registered eight additional CPU-only NCM170 observer windows."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def main():
    manifest = ROOT / 'experiment-manifests/NCM-170.json'
    m = json.loads(manifest.read_text())
    out = ROOT / 'campaign-status/persistent_failure_followup_v2/observer_extension_jobs.json'
    if out.exists():
        raise RuntimeError('Observer submission already recorded; inspect instead of duplicating')
    amendment = json.loads((ROOT / 'campaign-status/persistent_failure_followup_v2/observer_extension_registration.json').read_text())
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != amendment['original_manifest_sha256']:
        raise RuntimeError('Original observer manifest changed')
    for rel, digest in amendment['sources'].items():
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Observer extension source changed')
    initial_state = ROOT / 'artifacts/NCM-170/state.json'
    state = json.loads(initial_state.read_text()) if initial_state.exists() else None
    if state is not None and state['alerts']:
        raise RuntimeError('Resolve immutable-panel alerts before scheduled observation')
    receipt = {'experiment_id': 'NCM-170', 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
               'submitter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'jobs': [], 'gpu_count': 0, 'new_wandb_entries': 0, 'status': 'SUBMITTING_HELD',
               'initial_cache_exists': initial_state.exists()}

    def save():
        out.write_text(json.dumps(receipt, indent=2) + '\n')

    save()
    old = json.loads((ROOT / 'campaign-status/persistent_failure_followup_v2/observer_jobs.json').read_text())
    if old['status'] != 'RELEASED':
        raise RuntimeError('Original CPU windows not fully released')
    previous = old['jobs'][-1]['job_id']
    for i in range(amendment['additional_windows']):
        command = (f'cd {ROOT} && export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 '
                   f'PYTHONPATH={ROOT}:{ROOT}/scripts && exec '
                   '/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python '
                   'scripts/monitor_persistent_content_rescue.py --iterations 6 --interval-seconds 600')
        args = ['sbatch', '--clusters=htc', '--parsable', '--hold', '--partition=short,interactive',
                '--account=engs-pnpl', '--qos=standard', '--cpus-per-task=1', '--mem=8G',
                '--exclude=htc-g010', '--time=01:00:00', f'--job-name=NCM170_followup_{i:02d}',
                '--output=submit-jobs/%x-%j.out', '--error=submit-jobs/%x-%j.err']
        dependency = f'afterany:{previous}' if previous else None
        if dependency:
            args.append('--dependency=' + dependency)
        job = int(run([*args, '--wrap=' + command]).split(';')[0])
        receipt['jobs'].append({'job_id': job, 'dependency': dependency, 'window': i})
        save()
        previous = job
    for job in receipt['jobs']:
        detail = run(['scontrol', '--clusters=htc', 'show', 'job', str(job['job_id']), '-o'])
        if 'JobState=PENDING' not in detail or 'gres/gpu' in detail:
            raise RuntimeError('Held CPU resource audit failed: ' + detail)
        job['held_resource_audit'] = detail
    receipt['status'] = 'REGISTERED_HELD_VERIFIED'
    save()
    for job in receipt['jobs']:
        run(['scontrol', '--clusters=htc', 'release', str(job['job_id'])])
        job['released'] = True
        save()
    receipt['status'] = 'RELEASED'
    save()
    print(json.dumps({'status': receipt['status'], 'jobs': [j['job_id'] for j in receipt['jobs']]}))


if __name__ == '__main__':
    main()
