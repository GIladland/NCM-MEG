#!/usr/bin/env python3
"""Run the three existing registered observers in one bounded CPU allocation."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / 'campaign-status/monitor_continue_20261104'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--iterations', type=int, default=6)
    a = p.parse_args()
    if not 1 <= a.iterations <= 6:
        raise ValueError('Observation budget exceeded')
    contract = json.loads((STATUS / 'registration.json').read_text())
    for rel, expected in contract['sources'].items():
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != expected:
            raise ValueError('Registered observer source changed: ' + rel)
    base = ROOT / 'campaign-status/overnight_20261102'
    config = json.loads((base / 'supervision/active_config.json').read_text())
    if config['max_exact_retries'] != 2:
        raise ValueError('Existing exact-recovery budget changed')
    common = ['--iterations', str(a.iterations), '--interval-seconds', '600']
    commands = {
        'supervisor': ['scripts/supervise_registered_overnight.py', '--config', str(base / 'supervisor_config.json'),
                       '--output-dir', str(base / 'supervision'), '--execute-recoveries', *common],
        'metrics': ['scripts/monitor_registered_campaign.py', '--config', str(base / 'monitor_config.json'),
                    '--output-dir', str(base / 'observations'), *common],
        'collapse': ['scripts/monitor_persistent_content_rescue.py', *common],
    }
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = STATUS / ('window_' + os.environ.get('SLURM_JOB_ID', 'manual') + '_' + stamp)
    out.mkdir(parents=True, exist_ok=False)
    children = {}
    with_handles = []
    for name, command in commands.items():
        stdout = (out / (name + '.out')).open('w')
        stderr = (out / (name + '.err')).open('w')
        with_handles.extend([stdout, stderr])
        children[name] = subprocess.Popen([sys.executable, *command], cwd=ROOT, stdout=stdout, stderr=stderr)
    exits = {name: child.wait() for name, child in children.items()}
    for handle in with_handles:
        handle.close()
    paths = {'supervisor': base / 'supervision/latest.json', 'metrics': base / 'observations/latest.json',
             'collapse': ROOT / 'artifacts/NCM-170/state.json'}
    checks = {}
    for name, path in paths.items():
        d = json.loads(path.read_text()) if path.exists() else {}
        checks[name] = {'observed_at_utc': d.get('observed_at_utc'),
                        'error': d.get('supervisor_error') or d.get('monitor_error'), 'alerts': d.get('alerts', [])}
    receipt = {'exit_codes': exits, 'checks': checks, 'new_scientific_recipe': False,
               'new_wandb_entries': 0, 'final_test_opened': False}
    (out / 'completion.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)
    return int(any(exits.values()) or any(v['error'] or v['alerts'] for v in checks.values()))


if __name__ == '__main__':
    raise SystemExit(main())
