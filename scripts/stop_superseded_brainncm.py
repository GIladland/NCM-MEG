#!/usr/bin/env python3
"""User-authorized cancellation of the superseded BrainNCM scheduler workload.

Scopes cancellation to this account and the exact BrainNCM work directory.
Keeps all checkpoints, scientific records, scripts and other projects intact.
"""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import time

ROOT = Path('/data/engs-pnpl/glandau/BrainNCM')


def command(args):
    p = subprocess.run(args, text=True, capture_output=True)
    return {'args': args, 'returncode': p.returncode,
            'stdout': p.stdout, 'stderr': p.stderr}


def queue():
    result = command(['squeue', '--clusters=htc', '-h', '-u', 'glandau',
                      '-o', '%i|%j|%T|%Z'])
    if result['returncode']:
        raise RuntimeError(result)
    rows = []
    for line in result['stdout'].splitlines():
        parts = line.split('|')
        if len(parts) != 4:
            raise ValueError('Unrecognized scheduler identity: ' + line)
        jid, name, state, workdir = parts
        rows.append(dict(job_id=jid, name=name, state=state, workdir=workdir))
    return rows


def scoped(rows):
    return [r for r in rows if Path(r['workdir']) == ROOT]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    if Path.cwd() != ROOT:
        raise ValueError('Run only from the registered remote project root')
    now = datetime.datetime.now(datetime.timezone.utc)
    receipt = {'authorization': 'User2026-11-10: stop everything currently running and start PrincipledNCM Trials now.',
               'scope': str(ROOT), 'account': 'glandau',
               'observed_at_utc': now.isoformat(), 'execute': args.execute,
               'before': queue(), 'actions': [], 'artifacts_deleted': 0,
               'new_scientific_jobs': 0}
    target = scoped(receipt['before'])
    if not args.execute:
        print(json.dumps({'target_jobs': target, 'other_jobs': [r for r in receipt['before'] if r not in target]}, indent=2))
        return
    folder = ROOT / 'campaign-status/principled_start_20261110'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ('stop_' + now.strftime('%Y%m%dT%H%M%SZ') + '.json')
    if path.exists():
        raise FileExistsError(path)

    def save():
        path.write_text(json.dumps(receipt, indent=2) + '\n')

    save()
    # Hold pending successors before stopping writers; afterany chains must not
    # start another old experiment as a side effect of this cancellation.
    pending = [r['job_id'] for r in target if r['state'] == 'PENDING']
    if pending:
        receipt['actions'].append(command(['scontrol', '--clusters=htc', 'hold', ','.join(pending)]))
        save()
        receipt['actions'].append(command(['scancel', '--clusters=htc', *pending]))
        save()
    active = [r['job_id'] for r in target if r['state'] != 'PENDING']
    if active:
        receipt['actions'].append(command(['scancel', '--clusters=htc', *active]))
        save()
    for _ in range(4):
        time.sleep(3)
        receipt['after'] = queue()
        remaining = scoped(receipt['after'])
        save()
        if not remaining:
            break
        receipt['actions'].append(command(['scancel', '--clusters=htc', *[r['job_id'] for r in remaining]]))
        save()
    receipt['remaining_scoped_jobs'] = scoped(receipt['after'])
    receipt['status'] = 'STOPPED_BY_USER' if not receipt['remaining_scoped_jobs'] else 'STOP_REQUESTED_STILL_TERMINATING'
    receipt['checkpoint_inventory'] = []
    for eid in [192, 204, 205, 212, 220, 226, 233, 237, 241, 248, 249, 257, 258]:
        for name in ['resume.pt', 'last.pt', 'result.json']:
            f = ROOT / f'artifacts/NCM-{eid}' / name
            if f.exists():
                st = f.stat()
                receipt['checkpoint_inventory'].append({'path': str(f), 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns})
    save()
    print(json.dumps({'status': receipt['status'], 'receipt': str(path),
                     'running_jobs_stopped': len(active), 'pending_jobs_cancelled': len(pending),
                     'remaining_scoped_jobs': receipt['remaining_scoped_jobs'],
                     'other_project_jobs_preserved': len(receipt['after']) - len(receipt['remaining_scoped_jobs']),
                     'checkpoint_files_preserved': len(receipt['checkpoint_inventory'])}, indent=2))


if __name__ == '__main__':
    main()
