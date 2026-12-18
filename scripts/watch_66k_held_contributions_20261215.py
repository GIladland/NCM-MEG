"""Bounded read-only collector for the ARC contribution plot and aggregate."""

import base64
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time

OUT = Path(__file__).resolve().parents[1] / 'campaign-status/66k_held_contributions_20261215'
REMOTE = r'''
from pathlib import Path
import base64, json, subprocess
root=Path('/data/engs-pnpl/glandau/BrainNCM')
out=root/'campaign-status/66k_held_contributions_20261215'
receipt=json.loads((out/'submission.json').read_text())
assert receipt['job_id']==job and receipt['protocol_sha256']==protocol
raw=subprocess.check_output(['sacct','-M','htc','-X','-j',job,'-n','-P',
  '-o','JobIDRaw,State,ExitCode,Elapsed'],text=True,timeout=15)
records=[line.split('|') for line in raw.splitlines() if line.split('|')[0]==job]
accounting=records[0] if records else [job,'UNKNOWN',None,None]
p=out/'progress.json'
progress=json.loads(p.read_text()) if p.is_file() else {}
payload={}
names=[]
if (out/'whole_route_preview.png').is_file():
 names.append('whole_route_preview.png')
if accounting[1:3]==['COMPLETED','0:0']:
 names.extend(('aggregate.json','contributions.png','contributions.svg'))
for name in names:
 path=out/name
 if path.stat().st_size>5_000_000:raise ValueError('Unexpected artifact size')
 payload[name]=base64.b64encode(path.read_bytes()).decode()
print(json.dumps({'accounting':accounting,'progress':progress,'files':payload}))
'''
TERMINAL = {'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY',
            'NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}


def atomic(path, raw):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(raw)
    temporary.replace(path)


def save(name, data):
    atomic(OUT / name, (json.dumps(data, indent=2) + '\n').encode())


def collect():
    receipt = json.loads((OUT / 'submission.json').read_text())
    job, protocol = receipt['job_id'], receipt['protocol_sha256']
    expires = datetime.fromisoformat(receipt['collector_expires_utc'])
    save('observer_receipt.json', {'pid': __import__('os').getpid(), 'job_id': job,
                                  'expires_utc': expires.isoformat(), 'poll_seconds': 120})
    source = f'job={job!r}\nprotocol={protocol!r}\n' + REMOTE
    while datetime.now(timezone.utc) < expires:
        try:
            reply = json.loads(subprocess.check_output(
                ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','arc','python3 -'],
                input=source, text=True, timeout=40, stderr=subprocess.DEVNULL))
            _, state, exit_code, elapsed = reply['accounting']
            progress = reply['progress']
            files = reply['files']
            save('status.json', {'job_id': job, 'state': state, 'exit_code': exit_code,
                                 'elapsed': elapsed, 'progress': progress,
                                 'observed_utc': datetime.now(timezone.utc).isoformat()})
            if 'whole_route_preview.png' in files and not (OUT / 'whole_route_preview.png').is_file():
                preview = base64.b64decode(files['whole_route_preview.png'], validate=True)
                assert preview.startswith(b'\x89PNG\r\n\x1a\n')
                atomic(OUT / 'whole_route_preview.png', preview)
            if (state, exit_code) == ('COMPLETED', '0:0'):
                raw = base64.b64decode(files['aggregate.json'], validate=True)
                result = json.loads(raw)
                assert result['status'] == 'COMPLETED_66K_HELD_CONTRIBUTIONS'
                assert result['protocol_sha256'] == protocol and result['job_id'] == job
                assert result['rows'] == result['exact_archived_replay_rows'] == 345
                assert result['checkpoint']['experiment'] == 'NCM-539' and result['checkpoint']['epoch'] == 28
                assert result['optimizer_updates'] == 0 and len(result['interventions']) == 40
                for name in ('contributions.png', 'contributions.svg'):
                    image = base64.b64decode(files[name], validate=True)
                    assert hashlib.sha256(image).hexdigest() == result['plot_sha256'][name]
                    atomic(OUT / name, image)
                atomic(OUT / 'aggregate.json', raw)
                save('completion.json', {'job_id': job, 'status': 'PLOT_COLLECTED_AND_HASH_VERIFIED',
                                         'plot_sha256': result['plot_sha256']})
                return
            if state.split()[0].rstrip('+') in TERMINAL:
                save('failure.json', {'job_id': job, 'state': state, 'exit_code': exit_code,
                                      'progress': progress})
                return
        except (subprocess.SubprocessError, OSError, ValueError, KeyError, AssertionError) as exc:
            save('observer_access_error.json', {'job_id': job, 'type': type(exc).__name__,
                                                'utc': datetime.now(timezone.utc).isoformat()})
        time.sleep(120)
    save('observer_expired.json', {'job_id': job, 'expires_utc': expires.isoformat()})


if __name__ == '__main__':
    with (OUT / 'observer.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect()
