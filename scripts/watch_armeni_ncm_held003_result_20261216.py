"""Collect the held-subject Armeni NCM aggregate after the ARC job completes."""
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

OUT = Path(__file__).resolve().parents[1] / 'campaign-status/armeni_loso_ncm_held003_evaluation_20261216'
REMOTE = """
from pathlib import Path
import json
import subprocess
root = Path('/data/engs-pnpl/glandau/BrainNCM') / 'campaign-status'
training = root / 'armeni_loso_storage_resume_20261216'
evaluation = root / 'armeni_loso_ncm_held003_evaluation_20261216'
def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}
def account(job):
    if not job:
        return None
    raw = subprocess.check_output(['sacct','-M','htc','-X','-j',str(job),'-nP',
                                   '-o','JobIDRaw,State,ExitCode'], text=True, timeout=12)
    return next((line.split('|')[1:] for line in raw.splitlines()
                 if line.split('|')[0] == str(job)), None)
train = read(training / 'state.json')
state = read(evaluation / 'state.json')
selection = read(training / 'frozen_source_selection.json')
aggregate = read(evaluation / 'aggregate.json')
print(json.dumps({'training':train, 'evaluation':state, 'selection':selection,
                  'training_accounting':account(train.get('gpu')),
                  'eval_accounting':account(state.get('eval_job')), 'aggregate':aggregate}))
"""


def now():
    return datetime.now(timezone.utc)


def save(name, value):
    target = OUT / name
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(target)


def watch():
    OUT.mkdir(exist_ok=True, mode=0o700)
    with (OUT / 'collector.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = now() + timedelta(days=8)
        save('collector.json', {'pid': os.getpid(), 'deadline_utc': deadline.isoformat(), 'poll_seconds': 180})
        while now() < deadline:
            try:
                raw = subprocess.check_output(
                    ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'arc', 'python3 -'],
                    input=REMOTE, text=True, timeout=45, stderr=subprocess.PIPE)
                result = json.loads(raw)
                aggregate = result.pop('aggregate')
                result['observed_utc'] = now().isoformat()
                save('latest.json', result)
                if aggregate and result['eval_accounting'] == ['COMPLETED', '0:0']:
                    assert aggregate['status'] == 'COMPLETED_ARMENI_NCM_HELD003'
                    assert (aggregate['subject'], aggregate['session'], aggregate['rows']) == ('003', '009', 312)
                    assert aggregate['job_id'] == result['evaluation']['eval_job']
                    assert aggregate['optimizer_updates'] == 0
                    assert aggregate['session010_opened'] is False
                    assert aggregate['results']['ncm']['epoch'] == result['selection']['epoch']
                    assert set(aggregate['results']) == {'ncm'}
                    save('aggregate.json', aggregate)
                    return
                if result['training'].get('status', '').startswith('STOPPED'):
                    save('blocked.json', result)
                accounting = result['eval_accounting']
                if accounting and accounting[0].split()[0] in {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL'}:
                    save('blocked.json', result)
            except (subprocess.SubprocessError, OSError, KeyError, ValueError, AssertionError) as error:
                save('collector_error.json', {'observed_utc': now().isoformat(), 'error': str(error)})
            time.sleep(180)
        save('collector_expired.json', {'observed_utc': now().isoformat()})


if __name__ == '__main__':
    watch()
