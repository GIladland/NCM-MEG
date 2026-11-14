#!/usr/bin/env python3
"""Renew bounded CPU-only NCM204 observations, preserving scientific jobs."""
import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from submit_joint_lexical import live, run, save
from validate_clean_direct import sha
from supervise_registered_overnight import job_states
OUT = ROOT / 'campaign-status/ncm204_tracking_20261106'


def main():
    if str(ROOT) != '/data/engs-pnpl/glandau/BrainNCM': raise ValueError('ARC only')
    reg = json.loads((OUT / 'registration.json').read_text())
    for rel, digest in reg['source_sha256'].items():
        if sha(ROOT / rel) != digest: raise ValueError('Tracking source drift')
    path = OUT / 'jobs.json'
    if path.exists(): raise FileExistsError('Inspect existing tracking receipt; never duplicate')
    queue = run(['squeue', '--clusters=htc', '-u', 'glandau', '-h', '-o', '%i|%j|%T'])
    if any('NCM204_track_' in row for row in queue.splitlines()): raise ValueError('Tracking already active')
    prior = job_states(reg['prior_observer_jobs'])
    if len(prior) != len(reg['prior_observer_jobs']) or any(v['state'] != 'COMPLETED' for v in prior.values()):
        raise ValueError('Prior observations not all confirmed completed')
    receipt = {'submitted_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'prior_observers': prior, 'jobs': [], 'gpus': 0, 'released': False,
        'scientific_job_mutations': 0, 'final_test_opened': False}
    save(path, receipt)
    predecessor = None
    command = ('cd /data/engs-pnpl/glandau/BrainNCM && exec env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 '
        '/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/watch_ncm204_tracking.py')
    for i in range(reg['windows']):
        args = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--partition=short',
            '--qos=standard', '--account=engs-pnpl', '--cpus-per-task=1', '--mem=2G',
            '--time=01:10:00', '--constraint=cpu&os:redhat9&os_version:9.4&os_flavour:AlmaLinux',
            '--job-name=NCM204_track_' + str(i), '--output=submit-jobs/%x-%j.out',
            '--error=submit-jobs/%x-%j.err']
        if predecessor: args += ['--dependency=afterany:' + str(predecessor)]
        jid = int(run(args + ['--wrap=' + command]).split(';')[0])
        receipt['jobs'].append(jid); save(path, receipt)
        d = live(jid)
        if d['JobState'] != 'PENDING' or 'gres/gpu' in d['TRES'] or d['NumCPUs'] != '1':
            raise ValueError('Held CPU-only observation allocation failed')
        predecessor = jid
    for jid in receipt['jobs']: run(['scontrol', '--clusters=htc', 'release', str(jid)])
    receipt['released'] = True; save(path, receipt)
    print(json.dumps({'released': True, 'jobs': receipt['jobs'], 'gpus': 0,
        'expires_at_utc': reg['expires_at_utc'], 'scientific_job_mutations': 0}))


if __name__ == '__main__': main()
