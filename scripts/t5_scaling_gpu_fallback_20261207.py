"""Explicitly authorized primary-scaling GPU fallback; original science immutable.

Move only a never-started pending proof. No failed science retry, extra seed,
checkpoint deletion or larger-scale admission. The native paired teacher arm
keeps its original RTX8000 route. Primary proof/full/resumes use L40S/FP32.
"""
import argparse,datetime,fcntl,hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import t5_scaling_campaign_20261207 as c
OUT=c.OUT/'gpu_fallback_v1';REG=OUT/'registration.json';CPU='submit-jobs/t5_scaling_fallback_cpu_20261207.sbatch';GPU='submit-jobs/t5_scaling_fallback_gpu_20261207.sbatch'
FILES=['scripts/t5_scaling_gpu_fallback_20261207.py',CPU,GPU,'tests/test_t5_scaling_gpu_fallback_20261207.py','experiment-plans/t5_scaling_gpu_fallback_20261207.json']
KEY='scaling_11092_s84'
def write(p,v):c.write_new(p,v)
def fields(detail):return dict(x.split('=',1) for x in detail.split() if '=' in x)
def validate_pending(f,cell,job):
 if f.get('JobId')!=str(job) or f.get('JobName')!='PNT_t5_'+cell['key'] or f.get('WorkDir')!=str(ROOT) or f.get('JobState')!='PENDING' or f.get('StartTime') not in ['Unknown','N/A'] or f.get('RunTime')!='00:00:00' or f.get('Restarts')!='0':raise ValueError('Only the exact never-started pending own proof may migrate')
 if f.get('QOS')!='standard' or f.get('NumCPUs')!='4' or f.get('MinMemoryNode')!='48G':raise ValueError('Original request identity drift')
def verify_registration(review=True):
 r=c.read(REG)
 if r['original_registration_sha256']!=c.sha(c.MAN):raise ValueError('Original campaign changed')
 c.sources_check(c.read(c.MAN))
 for p,h in r['sources'].items():
  if c.sha(ROOT/p)!=h:raise ValueError('Fallback source changed: '+p)
 if review:
  v=c.read(OUT/'root_review.json')
  if v['registration_sha256']!=c.sha(REG) or v['sources_match'] is not True:raise ValueError('Fallback root review absent')
 return r

def register():
 OUT.mkdir(exist_ok=True)
 if REG.exists():raise FileExistsError('Preserve fallback registration')
 r=c.read(c.MAN);c.sources_check(r);cell=next(x for x in r['cells'] if x['key']==KEY)
 c.verify(ROOT/cell['manifest'],require_proof=False)
 s=c.read(c.STATE);sp=s['cells'][KEY];job=sp['job_id'];j=next(x for x in s['jobs'] if x['job_id']==job)
 if j['action']!='proof' or j['processed'] or sp['status']!='SUBMITTED_PROOF':raise ValueError('Migration only before original proof execution')
 detail=c.run(['scontrol','-M','htc','show','job',str(job),'-o']);validate_pending(fields(detail),cell,job)
 if (c.OUT/KEY).exists() or (ROOT/'artifacts'/cell['experiment_id']).exists():raise ValueError('Science outputs exist; do not migrate')
 write(REG,{'status':'REGISTERED_EXECUTION_FALLBACK_BEFORE_ANY_PRIMARY_GPU_EXECUTION','utc':c.now(),'authorization':'User2026-12-07 explicitly asks to ensure scaling starts and be creative about GPU shortage.','original_registration_sha256':c.sha(c.MAN),'original_pending_job':job,'original_pending_detail':detail,'primary_manifest_sha256':cell['manifest_sha256'],'sources':{p:c.sha(ROOT/p) for p in FILES},'policy':c.read(ROOT/'experiment-plans/t5_scaling_gpu_fallback_20261207.json'),'no_scientific_source_or_manifest_changes':True,'old_pending_job_ran':False})
 print(json.dumps({'status':'AWAITING_ROOT_REVIEW','registration_sha256':c.sha(REG)}),flush=True)

def submit_primary(s,cell,action):
 verify_registration();c.verify(ROOT/cell['manifest'],require_proof=action=='train')
 if cell['key']!=KEY or cell['kind']!='scaling' or cell['training_rows']!=11092:raise ValueError('Only primary11k fallback authorized here')
 if len(s['jobs'])>=128:raise ValueError('Original allocation budget exhausted')
 oldreview=c.read(c.OUT/'training_root_review.json')
 if oldreview['registration_sha256']!=c.sha(c.MAN) or oldreview['sources_match'] is not True:raise ValueError('Original root review changed')
 if len(c.gpu_inventory(ROOT,runner=c.run))>=4:return False
 if action=='train':
  p=c.read(c.OUT/KEY/'GPU_PROFILE_PROOF.json')
  if p['status']!='PASSED' or p['execution_profile_sha256']!=c.sha(REG) or p['proof_sha256']!=c.sha(c.OUT/KEY/'proof.json'):raise ValueError('Exact L40S production proof required')
 spec=s['cells'][cell['key']];minutes=60 if action=='proof' else 240
 cmd=['sbatch','-M','htc','--hold','--parsable','--no-requeue','--job-name=PNT_t5_'+cell['key'],'--nice=0','--mem='+str(cell['host_GiB'])+'G','--time='+str(minutes),'--export=ALL,T5_CELL='+cell['key']+',T5_ACTION='+action+',VARSITY_END='+str(spec['end'])+',T5_EXECUTION_PROFILE_SHA='+c.sha(REG),GPU]
 job=int(c.run(cmd).split(';')[0]);entry={'job_id':job,'cell':cell['key'],'action':action,'end':spec['end'],'processed':False,'command':cmd,'execution_profile_sha256':c.sha(REG)};s['jobs'].append(entry);spec.update(status='SUBMITTED_'+action.upper(),job_id=job);c.save(c.STATE,s)
 inv=c.gpu_inventory(ROOT,runner=c.run);detail=c.run(['scontrol','-M','htc','show','job',str(job),'-o']);f=fields(detail)
 expected={'JobState':'PENDING','Reason':'JobHeldUser','QOS':'standard','NumCPUs':'4','TimeLimit':'01:00:00' if action=='proof' else '04:00:00','MinMemoryNode':str(cell['host_GiB'])+'G','WorkDir':str(ROOT),'Requeue':'0'}
 if any(f.get(k)!=v for k,v in expected.items()) or f.get('TresPerNode')!='gpu:l40s:1' or f.get('ReqNodeList')!='(null)':raise ValueError('Fallback held-resource guard failed; new job remains held')
 if len(inv)>4:raise ValueError('Original project4cap exceeded; remain held')
 entry.update(admission_inventory=inv,held_detail=detail);c.save(c.STATE,s);c.run(['scontrol','-M','htc','release',str(job)]);return True

def install():
 verify_registration();old=c.submit_gpu
 def submit(s,cell,action):return submit_primary(s,cell,action) if cell['key']==KEY else old(s,cell,action)
 c.submit_gpu=submit;c.CPU=CPU

def migrate():
 verify_registration();r=c.read(REG);cell=next(x for x in c.read(c.MAN)['cells'] if x['key']==KEY)
 with c.LOCK.open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);s=c.read(c.STATE);job=r['original_pending_job'];detail=c.run(['scontrol','-M','htc','show','job',str(job),'-o']);validate_pending(fields(detail),cell,job)
  if (c.OUT/KEY).exists() or (ROOT/'artifacts'/cell['experiment_id']).exists():raise ValueError('Original worker started; stop migration')
  if (OUT/'migration_intent.json').exists():raise ValueError('Migration intent exists; inspect before any continuation')
  # A held never-started GPU cannot start between cancellation and ledger repair.
  c.run(['scontrol','-M','htc','hold',str(job)]);held=c.run(['scontrol','-M','htc','show','job',str(job),'-o']);validate_pending(fields(held),cell,job)
  if fields(held).get('Reason')!='JobHeldUser':raise ValueError('Never-started hold not proven')
  live=[]
  for jid in s['watch_jobs']:
   if c.account(jid)[0] in c.TERMINAL:continue
   d=fields(c.run(['scontrol','-M','htc','show','job',str(jid),'-o']))
   if d.get('WorkDir')!=str(ROOT) or d.get('JobName')!='PNT_t5_scale_watch' or d.get('TresPerNode','(null)')!='(null)':raise ValueError('Foreign CPU watcher; stop')
   live.append(jid)
  write(OUT/'migration_intent.json',{'utc':c.now(),'state_before':s,'held_old_GPU_detail':held,'own_CPU_watchers_to_replace':live,'new_execution_profile_sha256':c.sha(REG)})
  if live:c.run(['scancel','-M','htc',*map(str,live)])
  c.run(['scancel','-M','htc',str(job)])
  for j in s['jobs']:
   if j['job_id']==job:j.update(processed=True,superseded_before_worker_start=True,execution_fallback_sha256=c.sha(REG),manual_cancellation='User-authorized pending-only routing; no science ran')
  s['cells'][KEY].update(status='READY_PROOF');s['cells'][KEY].pop('job_id',None)
  s['events'].append({'utc':c.now(),'event':'USER_AUTHORIZED_NEVER_STARTED_PRIMARY_GPU_FALLBACK','old_job':job,'execution_profile_sha256':c.sha(REG),'other_GPU_jobs_modified':False});c.save(c.STATE,s)
  install();new=c.submit_watch(s);write(OUT/'migration_receipt.json',{'status':'MIGRATED_PENDING_ONLY_NO_SCIENCE_RETRY','utc':c.now(),'old_GPU_job':job,'old_GPU_accounting':list(c.account(job)),'replaced_own_CPU_watchers':live,'new_CPU_controller':new,'lower_priority_GPU_untouched':True,'scientific_sources_manifests_and_budget_unchanged':True})
  print(json.dumps({'new_CPU_controller':new}),flush=True)

def worker():
 verify_registration();r=c.read(c.MAN);cell=next(x for x in r['cells'] if x['key']==os.environ['T5_CELL']);action=os.environ['T5_ACTION'];expected=c.sha(REG)
 if cell['key']!=KEY or os.environ.get('T5_EXECUTION_PROFILE_SHA')!=expected:raise ValueError('Unbound fallback worker')
 import torch
 if not torch.cuda.is_available() or 'L40S' not in torch.cuda.get_device_name():raise ValueError('Registered L40S required')
 torch.set_num_threads(4);torch.set_num_interop_threads(48);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 if torch.get_num_interop_threads()!=48 or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:raise ValueError('FP32/thread execution profile mismatch')
 artifact=ROOT/'artifacts'/cell['experiment_id'];original_verify=c.verify
 def verify(path,*,require_proof=True):
  m=original_verify(path,require_proof=require_proof)
  resume=artifact/'resume.pt'
  if require_proof and resume.exists():
   from brainncm.checkpoint_metadata_20261128 import read_metadata
   if read_metadata(resume)[0].get('scaling_GPU_execution_profile_sha256')!=expected:raise ValueError('Resume hardware/numerical profile differs')
  m['execution_GPU_profile']={'registration_sha256':expected,'GPU':torch.cuda.get_device_name(),'intraop':4,'interop':48,'TF32_matmul':False,'TF32_cudnn':False,'native_RTX_bitwise_replication_claimed':False}
  return m
 c.verify=verify
 import brainncm.checkpoint_io as io
 import train_principled as production
 atomic=io.atomic_checkpoint
 def checkpoint(value,target):
  if Path(target).parent==artifact:value={**value,'scaling_GPU_execution_profile_sha256':expected}
  return atomic(value,target)
 io.atomic_checkpoint=checkpoint;production.atomic_checkpoint=checkpoint
 receipt={'execution_profile_sha256':expected,'GPU':torch.cuda.get_device_name(),'capability':list(torch.cuda.get_device_capability()),'torch':torch.__version__,'intraop':4,'interop':48,'TF32_matmul':False,'TF32_cudnn':False,'manifest_sha256':cell['manifest_sha256'],'job_id':os.environ['SLURM_JOB_ID'],'action':action,'native_RTX_bitwise_replication_claimed':False}
 OUT.mkdir(exist_ok=True);write(OUT/('worker_'+os.environ['SLURM_JOB_ID']+'.json'),receipt)
 import t5_scaling_worker_20261207 as original
 original.worker()
 if action=='proof':
  p=c.OUT/KEY/'proof.json'
  if c.read(p)['status']!='PASSED':raise ValueError('No passing implementation proof')
  write(c.OUT/KEY/'GPU_PROFILE_PROOF.json',{'status':'PASSED','execution_profile_sha256':expected,'proof_sha256':c.sha(p),'manifest_sha256':cell['manifest_sha256'],'GPU':receipt['GPU'],'original_all7_all9_exact_replay_guards_retained':True,'proof_weights_promoted':False})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['register','migrate','watch','worker']);a=p.parse_args()
 if a.action=='register':register()
 elif a.action=='migrate':migrate()
 elif a.action=='worker':worker()
 else:install();c.watch()
