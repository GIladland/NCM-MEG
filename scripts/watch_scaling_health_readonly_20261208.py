"""Bounded read-only scaling health watch after manual CPU transport recovery.

No scheduler writes, optimizer/science retries, file deletion or W&B mutation.
Local desktop alerts are not a guaranteed visible delivery or later chat push.
"""
import datetime as dt,fcntl,json,subprocess,time,os,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'campaign-status/scaling_health_20261208'
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def save(name,v):
 p=OUT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n');t.replace(p)
def notice(kind,text):
 marker=OUT/('notice_'+kind+'.json')
 if marker.exists():return
 try:
  r=subprocess.run(['osascript','-e','display notification '+json.dumps(text)+' with title "BrainNCM scaling"'],capture_output=True,text=True,timeout=15);save(marker.name,{'utc':now(),'command_returncode':r.returncode,'visible_delivery_not_verified':True})
 except Exception as e:save(marker.name,{'utc':now(),'error':repr(e),'visible_delivery_not_verified':True})
def query():
 code="""import json,pathlib,subprocess
root=pathlib.Path('/data/engs-pnpl/glandau/BrainNCM');s=json.loads((root/'campaign-status/t5_scaling_20261207/training_state.json').read_text());out={'state_utc':s['utc'],'status':s['status'],'cells':s['cells'],'watch_jobs':s['watch_jobs'],'results':{}}
for key,eid,total in [('scaling_11092_s84','NCM-527',55480),('scaling_22184_s84','NCM-528',110920),('scaling_33276_s84','NCM-529',166400)]:
 p=root/'artifacts'/eid/'result.json'
 if p.exists():
  r=json.loads(p.read_text());assert r['manifest_sha256']==__import__('hashlib').sha256((root/'experiment-manifests'/(eid+'.json')).read_bytes()).hexdigest();assert (r['status'],r['epoch'],r['update'])==('COMPLETED_FIXED40',40,total);out['results'][key]={'epoch':40,'update':total,'status':r['status']}
raw=subprocess.check_output(['squeue','-M','htc','-h','-u','glandau','-o','%i|%j|%T'],text=True);out['scheduler']=[v.split('|') for v in raw.splitlines()];print(json.dumps(out))
"""
 r=subprocess.run(['ssh','-o','ConnectTimeout=15','arc','/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python','-'],input=code,text=True,capture_output=True,timeout=120)
 if r.returncode:raise RuntimeError(r.stderr[-2000:])
 return json.loads(r.stdout)
def main():
 OUT.mkdir(exist_ok=True)
 with (OUT/'watch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);end=dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=72);save('registration.json',{'utc':now(),'expires_utc':end.isoformat(),'pid':os.getpid(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'poll_seconds':120,'read_only':True,'no_scheduler_writes_or_science_retry':True,'notification':'Local desktop command only, visibility not guaranteed'})
  bad=errors=0
  while dt.datetime.now(dt.timezone.utc)<end:
   try:
    s=query();errors=0;live={int(v[0]) for v in s['scheduler'] if v[0].isdigit() and v[1]=='PNT_t5_scale_watch'};callbacks=live.intersection(s['watch_jobs']);all_done=len(s['results'])==3
    bad=0 if callbacks or all_done else bad+1;s.update(utc=now(),active_CPU_callbacks=sorted(callbacks),consecutive_missing_callback_polls=bad,all3_actual_fixed40_completed=all_done);save('latest.json',s)
    if all_done:notice('complete','11k,22k and33k all completed40epochs; verified terminal receipts.');save('completion.json',s);return
    if any(v['status']=='STOPPED_EXECUTION_FAILURE' for v in s['cells'].values()):notice('science_stop','A scaling worker stopped on failure. Results preserved; manual review needed, no automatic science retry.')
    if bad>=3:notice('CPU_chain','Scaling continuation CPU callbacks are absent. Existing GPU may still run; manual review needed.')
   except Exception as e:
    errors+=1;save('access_error.json',{'utc':now(),'error':repr(e),'consecutive_access_failures':errors,'no_mutation':True})
    if errors>=8:notice('access','ARC status access unavailable for multiple checks; live scaling progress cannot be verified.')
   time.sleep(120)
  save('expired.json',{'utc':now(),'status':'BOUNDED72H_READONLY_WATCH_EXPIRED'})
if __name__=='__main__':main()
