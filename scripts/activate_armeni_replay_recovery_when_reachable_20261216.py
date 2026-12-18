"""Retry ARC transport until the single verified Armeni replay repair is staged."""
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'campaign-status/armeni_loso_ncm_held003_evaluation_20261216'
ARC = '/data/engs-pnpl/glandau/BrainNCM'
FLAGS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8']
WORKER = 'scripts/recover_armeni_loso_replay_json_20261216.py'
BATCH = 'submit-jobs/armeni_loso_replay_json_20261216.sbatch'
ACTIVATE = f'cd {ARC} && PYTHONPATH=.:scripts:vendor/ncm /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python {WORKER} activate'


def now():
    return datetime.now(timezone.utc)


def record(value):
    value['observed_utc'] = now().isoformat()
    path = OUT / 'recovery_activation.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def activate():
    OUT.mkdir(exist_ok=True, mode=0o700)
    with (OUT / 'recovery_transport.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = now() + timedelta(hours=8)
        commands = [
            ['scp', *FLAGS, '-q', WORKER, f'arc:{ARC}/scripts/'],
            ['scp', *FLAGS, '-q', BATCH, f'arc:{ARC}/submit-jobs/'],
            ['ssh', *FLAGS, 'arc', ACTIVATE],
        ]
        for index, command in enumerate(commands):
            while now() < deadline:
                try:
                    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
                except subprocess.TimeoutExpired:
                    record({'status': 'WAITING_FOR_ARC', 'pid': os.getpid(), 'stage': index,
                            'deadline_utc': deadline.isoformat(), 'reason': 'transport timed out'})
                    time.sleep(60)
                    continue
                if not result.returncode:
                    if index == len(commands) - 1:
                        record({'status': 'ACTIVATED', 'pid': os.getpid(),
                                'arc_state': json.loads(result.stdout.strip().splitlines()[-1])})
                    break
                if result.returncode != 255:
                    record({'status': 'ACTIVATION_BLOCKED', 'pid': os.getpid(), 'stage': index,
                            'exit_code': result.returncode, 'detail': result.stderr[-1800:]})
                    return
                record({'status': 'WAITING_FOR_ARC', 'pid': os.getpid(), 'stage': index,
                        'deadline_utc': deadline.isoformat(), 'reason': result.stderr.strip()[-400:]})
                time.sleep(60)
            else:
                record({'status': 'TRANSPORT_WINDOW_EXPIRED', 'pid': os.getpid(), 'stage': index})
                return


if __name__ == '__main__':
    activate()
