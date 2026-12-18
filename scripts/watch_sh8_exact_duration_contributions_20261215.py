"""Collect numeric results from the equal-duration route interventions."""
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

OUT=Path(__file__).resolve().parents[1]/'campaign-status/sh8_exact_duration_contributions_20261215'
REMOTE=r'''
from pathlib import Path
import json,subprocess
out=Path('/data/engs-pnpl/glandau/BrainNCM/campaign-status/sh8_exact_duration_contributions_20261215')
state=subprocess.check_output(['sacct','-M','htc','-X','-j',job,'-n','-P','-o','State,ExitCode,Elapsed'],
                              text=True,timeout=15).strip()
r={'accounting':state}
if (out/'progress.json').exists():r['progress']=json.loads((out/'progress.json').read_text())
if state.startswith('COMPLETED|0:0|'):r['aggregate']=json.loads((out/'aggregate.json').read_text())
print(json.dumps(r))
'''


def save(name,obj):
    dest=OUT/name
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(dest)


def watch():
    submission=json.loads((OUT/'submission.json').read_text())
    job=submission['job_id']; expiry=datetime.now(timezone.utc)+timedelta(hours=48)
    save('observer.json',{'pid':os.getpid(),'job_id':job,'expires_utc':expiry.isoformat()})
    while datetime.now(timezone.utc)<expiry:
        try:
            a=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',
                'arc','python3 -'],input=f'job={job!r}\n'+REMOTE,text=True,timeout=30,stderr=subprocess.DEVNULL))
            result=a.pop('aggregate',None)
            save('status.json',{'utc':datetime.now(timezone.utc).isoformat(),'job_id':job,**a})
            if result:
                assert result['status']=='COMPLETED_SH8_EXACT_DURATION_CONTRIBUTIONS'
                assert result['rows']==1017 and result['protocol_sha256']==submission['protocol_sha256']
                assert result['checkpoint']['experiment']=='NCM-539' and result['job_id']==job
                assert result['exact_matched_replay_rows']==result['exact_joint_donor_replay_rows']==32
                assert set(result['route_effects'])=={'ADA','Contextual T5','Temporal','Joint'}
                save('aggregate.json',result)
                return
            if a['accounting'].startswith(('FAILED','CANCELLED','OUT_OF_MEMORY','TIMEOUT','NODE_FAIL')):
                return
        except (subprocess.SubprocessError,OSError,ValueError,KeyError,AssertionError) as error:
            save('observer_access_error.json',{'job_id':job,'type':type(error).__name__})
        time.sleep(90)


if __name__=='__main__':
    with (OUT/'observer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch()
