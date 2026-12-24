"""Run the single Podcast continuation from ARC between GPU allocations."""

from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import sys
import time

import control_podcast_t5_ncm_20261221 as podcast

LEDGER = podcast.WORK / 'arc_continuation.json'
LOCK = podcast.WORK / 'arc_continuation.lock'
STATE = podcast.WORK / 'state.json'
CURRENT = 9739166


def queue_controller(ledger, after):
    if len(ledger['callbacks']) >= 384:
        raise ValueError('ARC continuation callback budget reached')
    root = podcast.ROOT
    env = [f'PYTHONPATH={root}:{root}/scripts:{root}/vendor/ncm', 'PYTHONNOUSERSITE=1',
           'PYTHONUNBUFFERED=1']
    command = f'cd {shlex.quote(str(root))} && umask 077 && exec ' + shlex.join(
        ['env', *env, str(podcast.PYTHON), str(Path(__file__).resolve()), 'watch'])
    job = int(podcast.run(['sbatch', '-M', 'htc', '-A', 'engs-pnpl', '-p', 'short,interactive',
                           '--qos=standard', '--parsable', '--cpus-per-task=1', '--mem=4G',
                           '--time=00:28:00', '--no-requeue', '--job-name=PNT_Podcast_controller',
                           f'--dependency=afterany:{after}', f'--output={podcast.WORK}/controller-%j.log',
                           f'--wrap={command}']).split(';')[0])
    ledger['callbacks'].append({'job': job, 'after': after})
    podcast.save(LEDGER, ledger)


def arm():
    if not LEDGER.exists():
        with podcast.LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = podcast.read(STATE)
            if state['training_jobs'][-1] != [CURRENT, 2500]:
                raise ValueError('The current Podcast continuation has changed')
            ledger = {'deadline': (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(), 'callbacks': []}
            queue_controller(ledger, CURRENT)
    print(json.dumps(podcast.read(LEDGER)), flush=True)


def watch():
    own = int(os.environ['SLURM_JOB_ID'])
    ledger = podcast.read(LEDGER)
    if ledger['callbacks'][-1]['job'] != own:
        raise ValueError('Podcast ARC callback has been superseded')
    deadline = datetime.fromisoformat(ledger['deadline'])
    limit = time.monotonic() + 25 * 60
    while time.monotonic() < limit and datetime.now(timezone.utc) < deadline:
        podcast.main(server=True)
        state = podcast.read(STATE)
        if state['status'] in {'COMPLETED_FIXED40', 'FAILED'}:
            return
        training, _ = state['training_jobs'][-1]
        if state['status'] in {'SUBMITTED_TRAIN', 'WAITING_TRAIN'} and (
                podcast.accounting(training)[0] not in podcast.TERMINAL):
            queue_controller(ledger, training)
            return
        time.sleep(60)
    if datetime.now(timezone.utc) < deadline:
        queue_controller(ledger, own)


if __name__ == '__main__':
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {'arm': arm, 'watch': watch}[sys.argv[1]]()
