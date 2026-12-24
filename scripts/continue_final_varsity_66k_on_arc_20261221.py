"""Continue the sole 66k trainer from ARC after each allocation finishes."""

from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import sys
import time

import control_final_varsity_66k_late_ramp as base
import resume_final_varsity_66k_h100_pcie_20261221 as continuation

LEDGER = base.WORK / 'pcie_arc_controller.json'
LOCK = base.WORK / 'pcie_arc_controller.lock'
FIRST = 9732378


def save(value):
    tmp = LEDGER.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')
    tmp.replace(LEDGER)


def callback(ledger, dependency):
    if len(ledger['jobs']) >= 384:
        raise ValueError('Bounded ARC callback budget reached')
    args = [sys.executable, str(Path(__file__).resolve()), 'watch']
    wrap = f'cd {shlex.quote(str(base.ROOT))} && env PYTHONNOUSERSITE=1 ' + shlex.join(args)
    job = int(base.run('sbatch', '-M', 'htc', '--parsable', '-A', 'engs-asr', '-p', 'short,interactive',
                       '--qos=standard', '--cpus-per-task=1', '--mem=4G', '--time=00:27:00',
                       '--job-name=final-varsity-66k-pcie-controller', f'--dependency=afterany:{dependency}',
                       f'--output={base.WORK}/logs/pcie-controller-%j.log', f'--wrap={wrap}').split(';')[0])
    ledger['jobs'].append(job)
    save(ledger)


def arm():
    if not LEDGER.exists():
        state = base.read(base.WORK / 'state.json')
        if (base.ACCOUNT != 'engs-asr' or continuation.MARKER.exists() is False
                or state['training_jobs'][-1] != FIRST):
            raise ValueError('The registered PCIe continuation must own the writer')
        ledger = {'jobs': [], 'deadline': (datetime.now(timezone.utc) + timedelta(days=7)).isoformat()}
        callback(ledger, FIRST)
    print(LEDGER.read_text())


def watch():
    ledger = base.read(LEDGER)
    own = int(os.environ['SLURM_JOB_ID'])
    if ledger['jobs'][-1] != own:
        raise ValueError('Foreign or superseded ARC callback')
    deadline = datetime.fromisoformat(ledger['deadline'])
    until = time.monotonic() + 25 * 60
    while time.monotonic() < until and datetime.now(timezone.utc) < deadline:
        continuation.main()
        state = base.read(base.WORK / 'state.json')
        if state['status'] in {'FAILED', 'COMPLETED_FIXED40'}:
            return
        if state['status'] == 'SUBMITTED_TRAIN':
            callback(ledger, state['training_jobs'][-1])
            return
        if state['status'] == 'WAITING_FOR_TRAIN' and base.account(state['training_jobs'][-1])[0] in {'RUNNING', 'PENDING'}:
            callback(ledger, state['training_jobs'][-1])
            return
        time.sleep(60)
    if datetime.now(timezone.utc) < deadline:
        callback(ledger, own)


if __name__ == '__main__':
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {'arm': arm, 'watch': watch}[sys.argv[1]]()
