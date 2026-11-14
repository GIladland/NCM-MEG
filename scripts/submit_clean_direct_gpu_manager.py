#!/usr/bin/env python3
"""Submit serial, bounded CPU windows for pending-only GPU routing."""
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
    r = json.loads((OUT / 'gpu_routing_registration.json').read_text())
    if sha(ROOT / r['source']) != r['source_sha256']: raise ValueError('Router source drift')
    path = OUT / 'gpu_manager_jobs.json'
    if path.exists(): raise FileExistsError('Do not duplicate manager windows')
    receipt = {'jobs': [], 'gpus': 0, 'released': False, 'scientific_work': False}
    save(path, receipt)
    previous = None
    for i in range(r['windows']):
        cmd = ['sbatch', '--clusters=htc', '--partition=short', '--qos=standard',
            '--account=engs-pnpl', '--hold', '--parsable', '--time=' + r['wall_time'],
            '--cpus-per-task=1', '--mem=2G', '--job-name=NCM204_route_' + str(i),
            '--constraint=cpu&os:redhat9&os_version:9.4&os_flavour:AlmaLinux',
            '--output=submit-jobs/%x-%j.out', '--error=submit-jobs/%x-%j.err']
        if previous: cmd += ['--dependency=afterany:' + str(previous)]
        cmd += ['--wrap=cd /data/engs-pnpl/glandau/BrainNCM && exec '
            '/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/manage_clean_direct_gpus.py']
        jid = int(run(cmd).split(';')[0]); previous = jid
        receipt['jobs'].append(jid); save(path, receipt)
        d = live(jid)
        if d['JobState'] != 'PENDING' or 'gres/gpu' in d['TRES']:
            raise ValueError('CPU-only held manager check failed')
    for jid in receipt['jobs']: run(['scontrol', '--clusters=htc', 'release', str(jid)])
    receipt['released'] = True; save(path, receipt)
    print(json.dumps(receipt, indent=2))
