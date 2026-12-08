"""One pending-only TimeMin edit; same4h max, frozen worker, no new requests."""
import datetime as dt,fcntl,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import t5_scaling_33k_admission_20261207 as a
c=a.c;OUT=c.OUT/'early_33k_20261207/timemin_backfill_20261208';KEY=a.KEY

def fields(x):return dict(v.split('=',1) for v in x.split() if '=' in v)
def guard(f,j):
 expected={'JobId':str(j),'JobName':'PNT_t5_'+KEY,'WorkDir':str(ROOT),'JobState':'PENDING','RunTime':'00:00:00','Restarts':'0','Requeue':'0','QOS':'standard','NumCPUs':'4','MinMemoryNode':'96G','TresPerNode':'gpu:l40s:1','TimeLimit':'04:00:00'}
 if any(f.get(k)!=v for k,v in expected.items()):raise ValueError('Pending request identity changed')

def main():
 a.verify();OUT.mkdir(exist_ok=False)
 with c.LOCK.open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);s=c.read(c.STATE);sp=s['cells'][KEY];jid=sp['job_id'];assert jid==9633642 and sp['end']==95000 and sp['status']=='SUBMITTED_TRAIN'
  before=c.run(['scontrol','-M','htc','show','job',str(jid),'-o']);f=fields(before);guard(f,jid)
  if f['Reason']=='JobHeldUser':raise ValueError('Pre-existing hold cannot be released')
  if f.get('TimeMin')!='N/A':raise ValueError('Existing TimeMin must be reviewed first')
  segs=[c.read(p) for p in (ROOT/'artifacts/NCM-529').glob('SEGMENT_*.json')];assert len(segs)==18 and max(v['update'] for v in segs)==90000
  latest=max(segs,key=lambda v:v['update']);assert latest['manifest_sha256']==c.sha(ROOT/'experiment-manifests/NCM-529.json')
  assert max(v['runtime_seconds'] for v in segs)*3+600<5400
  if len(c.gpu_inventory(ROOT,runner=c.run))>4:raise ValueError('GPU cap exceeded')
  registration={'utc':c.now(),'authorization':'User Dec8 explicitly asks to continue33k scaling; safe pending-only backfill scheduling within original4h max.','job_id':jid,'same_job_and_resume':True,'minimum_wall_minutes':90,'maximum_wall_minutes':240,'empirical_max5000_update_segment_seconds':max(v['runtime_seconds'] for v in segs),'minimum_margin_rule':'90min exceeds3xobserved max complete segment+10min startup reserve','worker_reads_actual_EndTime_before_starting_another_segment':True,'sources':{p:c.sha(ROOT/p) for p in ['scripts/route_t5_33k_timemin_20261208.py','scripts/varsity_worker_20261205.py','brainncm/equal12_resident_execution_20261129.py']},'original33k_registration_sha256':c.sha(a.REG),'no_new_GPU_or_science_retry':True}
  c.write_new(OUT/'registration.json',registration);c.write_new(OUT/'before.json',{'detail':before,'latest_boundary':latest})
  c.run(['scontrol','-M','htc','hold',str(jid)])
  try:
   held=c.run(['scontrol','-M','htc','show','job',str(jid),'-o']);hf=fields(held);guard(hf,jid);assert hf['Reason']=='JobHeldUser'
   c.run(['scontrol','-M','htc','update','JobId='+str(jid),'TimeMin=01:30:00'])
   after=c.run(['scontrol','-M','htc','show','job',str(jid),'-o']);af=fields(after);guard(af,jid);assert af['TimeMin']=='01:30:00' and af['SubmitTime']==f['SubmitTime']
   c.write_new(OUT/'held_edit.json',{'detail':after,'same_submission_time':True,'maximum_unchanged':True})
  finally:
   # Release only this utility's verified own temporary hold, even if edit fails.
   d=fields(c.run(['scontrol','-M','htc','show','job',str(jid),'-o']))
   if d.get('JobState')=='PENDING' and d.get('Reason')=='JobHeldUser' and d.get('WorkDir')==str(ROOT):c.run(['scontrol','-M','htc','release',str(jid)])
  released=c.run(['scontrol','-M','htc','show','job',str(jid),'-o']);c.write_new(OUT/'receipt.json',{'utc':c.now(),'status':'SAME_PENDING_JOB_MINIMUM_BACKFILL_WINDOW_ENABLED','job_id':jid,'new_GPU_requests':0,'checkpoint_update':90000,'frozen_budget_updates':166400,'detail':released});print(json.dumps(c.read(OUT/'receipt.json')),flush=True)
if __name__=='__main__':main()
