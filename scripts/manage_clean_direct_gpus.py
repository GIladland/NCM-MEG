#!/usr/bin/env python3
"""Bounded pending-only GPU routing for the registered clean-direct chain."""
import datetime
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from submit_joint_lexical import live, run, save
from validate_clean_direct import sha
OUT = ROOT / 'campaign-status/clean_direct_overnight_20261106'
BROAD = 'gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB&os:redhat9&os_version:9.4&os_flavour:AlmaLinux'


def route_once():
    reg = json.loads((OUT / 'gpu_routing_registration.json').read_text())
    if sha(__file__) != reg['source_sha256']:
        raise ValueError('Routing source drift')
    execution = json.loads((OUT / 'execution.json').read_text())
    ledger_path = OUT / 'gpu_routing_execution.json'
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {'changes': []}
    ids = {j['job_id'] for j in execution['new_jobs']}
    queue = run(['squeue', '--clusters=htc', '-u', 'glandau', '-h', '-o', '%i|%T|%R'])
    now = datetime.datetime.now(datetime.timezone.utc)
    for row in queue.splitlines():
        jid, state, reason = row.split('|', 2)
        if not jid.isdigit() or int(jid) not in ids or state != 'PENDING': continue
        if reason not in {'(Priority)', '(Resources)', '(None)'}: continue
        jid = int(jid)
        before = live(jid)
        if before['JobState'] != 'PENDING' or before['Partition'] == 'interactive,short': continue
        def parsed(key):
            try: return datetime.datetime.fromisoformat(before[key]).replace(tzinfo=datetime.timezone.utc)
            except (KeyError, ValueError): return None
        eligible, start = parsed('EligibleTime'), parsed('StartTime')
        waited = eligible is not None and (now - eligible).total_seconds() >= reg['fast_pool_wait_seconds']
        late = start is not None and (start - now).total_seconds() >= reg['unacceptable_start_seconds']
        if not (waited or late): continue
        entry = {'registered_at_utc': now.isoformat(), 'job_id': jid,
            'before': before, 'reason': 'fast-pool wait/late-start fallback',
            'scientific_change': False, 'final_test_opened': False}
        ledger['changes'].append(entry); save(ledger_path, ledger)
        # Every dependency, time/update target, retry and runtime scientific gate survives.
        run(['scontrol', '--clusters=htc', 'update', f'JobId={jid}',
             'Partition=interactive,short', 'Features=' + BROAD])
        after = live(jid)
        if after['JobState'] == 'PENDING':
            for key in ('Dependency', 'TimeLimit', 'NumCPUs', 'MinMemoryNode', 'Command'):
                if after[key] != before[key]: raise ValueError('Unexpected routing drift: ' + key)
        entry['after'] = after; save(ledger_path, ledger)
        print(json.dumps({'routed_job': jid, 'reason': entry['reason']}), flush=True)
    save(OUT / 'gpu_routing_heartbeat.json', {'observed_at_utc': now.isoformat(),
        'changes': len(ledger['changes']), 'only_pending_hardware_eligibility_changes': True})


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--once', action='store_true'); a = p.parse_args()
    reg = json.loads((OUT / 'gpu_routing_registration.json').read_text())
    for i in range(1 if a.once else reg['polls_per_window']):
        route_once()
        if not a.once and i + 1 < reg['polls_per_window']: time.sleep(reg['interval_seconds'])
