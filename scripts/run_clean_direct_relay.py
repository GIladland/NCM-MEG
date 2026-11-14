#!/usr/bin/env python3
"""Reuse one GPU allocation across independent, mandatory direct stages."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_clean_direct import sha


def capacity_passed(root=ROOT):
    path = root / 'artifacts/NCM-203/PASSED_FITTED.json'
    if not path.is_file(): return False
    d = json.loads(path.read_text())
    return (d.get('status') == 'PASSED_FITTED' and d.get('updates_completed') == 10000
        and d.get('checkpoint_reload_identical') is True
        and d.get('manifest_sha256') == sha(root / 'experiment-manifests/NCM-203.json'))


def run_stages(invoke, passed):
    # Separate child processes reset seed/state and release all fitted GPU weights.
    invoke('NCM-203', 10000)
    if not passed(): return 'STOPPED_UNPASSED_CAPACITY32'
    invoke('NCM-204', 5000)
    return 'RELAY_SEGMENT_FINISHED'


def main():
    registration = ROOT / 'campaign-status/clean_direct_overnight_20261106/relay_registration.json'
    r = json.loads(registration.read_text())
    for rel, expected in r['sources'].items():
        if sha(ROOT / rel) != expected: raise ValueError('Relay source drift: ' + rel)
    previous = os.environ.get('NCM_RELAY_PREVIOUS')
    if previous:
        from supervise_registered_overnight import job_states
        state = job_states([int(previous)]).get(int(previous), {}).get('state')
        if state not in {'TIMEOUT', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL'}:
            print(json.dumps({'status': 'RETRY_SKIPPED', 'previous_state': state})); return
    def invoke(eid, end):
        runner = 'run_clean_direct_cached.py' if eid == 'NCM-203' else 'run_clean_direct_guarded.py'
        subprocess.run([sys.executable, str(ROOT / 'scripts' / runner),
            '--manifest', str(ROOT / f'experiment-manifests/{eid}.json'),
            '--end-update', str(end)], check=True)
    status = run_stages(invoke, capacity_passed)
    print(json.dumps({'status': status, 'fresh_process_per_stage': True,
                      'capacity_weights_promoted': False, 'final_test_opened': False}), flush=True)


if __name__ == '__main__': main()
