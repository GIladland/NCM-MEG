"""Read-only collector for the re-segmented holdout aggregate."""
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

OUT = Path(__file__).resolve().parents[1] / 'campaign-status/scaling_shortspan_holdout_20261215_decode'
REMOTE = r'''
from pathlib import Path
import json,subprocess
out=Path('/data/engs-pnpl/glandau/BrainNCM/campaign-status/scaling_shortspan_holdout_20261215_decode')
status=subprocess.check_output(['sacct','-M','htc','-X','-j',job,'-n','-P','-o','State,ExitCode,Elapsed'],
                               text=True,timeout=15).strip()
reply={'accounting':status}
if (out/'progress.json').is_file():
 reply['progress']=json.loads((out/'progress.json').read_text())
if status.startswith('COMPLETED|0:0|'):
 reply['result']=json.loads((out/'aggregate.json').read_text())
print(json.dumps(reply))
'''


def save(name, payload):
    p = OUT / name
    temp = p.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2)+'\n')
    temp.replace(p)


def watch():
    submitted=json.loads((OUT/'submission.json').read_text())
    job=submitted['job_id']
    end=datetime.now(timezone.utc)+timedelta(hours=24)
    save('observer.json', {'job_id':job,'pid':os.getpid(),'expires_utc':end.isoformat()})
    while datetime.now(timezone.utc)<end:
        try:
            raw=subprocess.check_output(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',
                                         'arc','python3 -'],input=f'job={job!r}\n'+REMOTE,
                                         text=True,timeout=30,stderr=subprocess.DEVNULL)
            reply=json.loads(raw)
            result=reply.pop('result',None)
            save('status.json',{'job_id':job,'utc':datetime.now(timezone.utc).isoformat(),**reply})
            if result is not None:
                assert result['protocol_sha256']==submitted['protocol_sha256'] and result['job_id']==job
                assert result['status']=='COMPLETED_SCALING_STYLE_HELD_EVALUATION'
                assert result['rows']==1648 and result['scopes']['pooled']['rows']==1648
                assert result['development_replay_rows']==16 and result['optimizer_updates']==0
                save('aggregate.json',result)
                return
            if reply['accounting'].startswith(('FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','CANCELLED')):
                return
        except (subprocess.SubprocessError,OSError,ValueError,AssertionError) as error:
            save('observer_access_error.json',{'job_id':job,'error_type':type(error).__name__})
        time.sleep(90)

if __name__=='__main__':
    with (OUT/'observer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch()
