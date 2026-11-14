#!/usr/bin/env python3
"""Submit the registered bounded CPU-only overnight observation windows."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from submit_joint_lexical import live, run, save
from validate_clean_direct import sha
OUT = ROOT / 'campaign-status/clean_direct_overnight_20261106'

if __name__ == '__main__':
    if str(ROOT) != '/data/engs-pnpl/glandau/BrainNCM': raise ValueError('ARC only')
    r = json.loads((OUT / 'observer_registration.json').read_text())
    if sha(ROOT / r['source']) != r['source_sha256']: raise ValueError('Observer source drift')
    if not json.loads((OUT / 'execution.json').read_text())['released']:
        raise ValueError('Scientific queue handoff not complete')
    path = OUT / 'observer_jobs.json'
    if path.exists(): raise FileExistsError('Do not duplicate observation windows')
    receipt = {'jobs': [], 'gpus': 0, 'released': False, 'scientific_work': False}
    save(path, receipt)
    previous = None
    command = ('cd /data/engs-pnpl/glandau/BrainNCM && exec '
               '/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python '
               'scripts/watch_clean_direct_overnight.py')
    for i in range(r['windows']):
        cmd = ['sbatch', '--clusters=htc', '--partition=short', '--qos=standard',
            '--account=engs-pnpl', '--hold', '--parsable', '--time=' + r['wall_time_per_window'],
            '--cpus-per-task=1', '--mem=2G', '--job-name=NCM204_observe_' + str(i),
            '--constraint=cpu&os:redhat9&os_version:9.4&os_flavour:AlmaLinux',
            '--output=submit-jobs/%x-%j.out', '--error=submit-jobs/%x-%j.err']
        if previous: cmd += ['--dependency=afterany:' + str(previous)]
        cmd += ['--wrap=' + command]
        jid = int(run(cmd).split(';')[0]); previous = jid
        receipt['jobs'].append(jid); save(path, receipt)
        d = live(jid)
        if d['JobState'] != 'PENDING' or 'gres/gpu' in d['TRES']:
            raise ValueError('CPU-only held resource check failed')
    for jid in receipt['jobs']: run(['scontrol', '--clusters=htc', 'release', str(jid)])
    receipt['released'] = True; save(path, receipt)
    print(json.dumps(receipt, indent=2))
