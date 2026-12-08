#!/usr/bin/env python3
"""User-authorized four-slot admission and short completion-driven handoffs."""
import ast,datetime,fcntl,hashlib,importlib,inspect,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from register_code_corruption import read,sha,write_new,provenance_verify
from monitor_epoch30_code_corruption import account,gpu_jobs,TERMINAL
OUT=ROOT/'campaign-status/load_ahead_20261130';CACHE=ROOT/'artifacts/clean11k_training_input_pack_20261130'
LANES={'qwen':'qwen8b_11k_campaign_20261130','combined':'combined_ctc40_campaign_20261130'}
FILES=['scripts/load_ahead_queue_20261130.py','scripts/prepare_load_ahead_cache_20261130.py','scripts/run_load_ahead_20261130.py','brainncm/load_ahead_20261130.py','tests/test_load_ahead_20261130.py','submit-jobs/load_ahead_gpu_20261130.sbatch','submit-jobs/load_ahead_cpu_20261130.sbatch','experiment-plans/load_ahead_20261130.json']
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp.json');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def run(c):return subprocess.check_output(c,cwd=ROOT,text=True,stderr=subprocess.STDOUT,timeout=300).strip()
def amended_sources(lane):
 mod=importlib.import_module(LANES[lane]);route=inspect.getsource(mod.route);submit=inspect.getsource(mod.submit)
 # Only the operational three-training-request sublimit changes; hardtotal4 stays.
 changed=0
 for variable in ['n','name']:
  expr=f"sum({variable}.startswith('NAD_') for _,{variable} in jobs)"
  for old,new in [('<3','<4'),('>=3','>=4')]:
   if expr+old in route:route=route.replace(expr+old,expr+new);changed+=1
  if expr+'>3' in submit:submit=submit.replace(expr+'>3',expr+'>4');changed+=1
 if changed!=2:raise ValueError('Resource admission source-site drift')
 start=route.index("  if s['status'] not in ['BLOCKED'");end=route.index("  s['observed_utc']",start)
 route=route[:start]+route[end:]
 if lane=='qwen':
  before="if len(jobs)<4 and sum(n.startswith('NAD_') for _,n in jobs)<4:";after=before[:-1]+" and _load_ahead_stage_inputs_ready(s['next_request']):"
 else:
  before="if len(active)>=2 or len(jobs)>=4 or sum(name.startswith('NAD_') for _,name in jobs)>=4:continue";after=before.replace(':continue'," or not _load_ahead_stage_inputs_ready(req):continue")
 if route.count(before)!=1:raise ValueError('Input-readiness admission site drift')
 route=route.replace(before,after)
 old='submit-jobs/'+('qwen8b_11k_gpu_20261130.sbatch' if lane=='qwen' else 'combined_ctc40_gpu_20261130.sbatch')
 if submit.count(old)!=1:raise ValueError('Worker command source-site drift')
 submit=submit.replace(old,'submit-jobs/load_ahead_gpu_20261130.sbatch')
 var='export' if lane=='qwen' else 'exp';needle="'--export='+"+var
 if submit.count(needle)!=1:raise ValueError('Worker export source-site drift')
 submit=submit.replace(needle,needle+"+',LOAD_AHEAD_LANE="+lane+"'")
 submit=submit.replace(' m=read('," if kind!='train':raise ValueError('Only existing registered fitting stages')\n m=read(",1)
 compile(route,'<registered-fast-route>','exec');compile(submit,'<registered-four-slot-submit>','exec');return route,submit

def verify_registration(full_lineage=False):
 r=read(OUT/'registration.json')
 if sha(OUT/'original_complete_training_cache_receipt.json')!=r['original_training_cache_receipt_sha256']:raise ValueError('Original input digest receipt changed')
 for p,h in r['sources'].items():
  if sha(ROOT/p)!=h:raise ValueError('Execution amendment source drift '+p)
 for eid,h in r['scientific_manifests'].items():
  if sha(ROOT/'experiment-manifests'/f'{eid}.json')!=h:raise ValueError('Scientific manifest drift '+eid)
 for lane,spec in r['lanes'].items():
  mod=importlib.import_module(LANES[lane])
  if sha(mod.OUT/'registration.json')!=spec['registration_sha256'] or sha(mod.OUT/'scientific_registration.json')!=spec['scientific_registration_sha256']:raise ValueError('Original campaign binding drift')
  for p,h in read(mod.OUT/'registration.json')['sources'].items():
   if sha(ROOT/p)!=h:raise ValueError('Original scientific source drift '+p)
  a,b=amended_sources(lane)
  if hashlib.sha256(a.encode()).hexdigest()!=spec['route_sha256'] or hashlib.sha256(b.encode()).hexdigest()!=spec['submit_sha256']:raise ValueError('Registered operational composition drift')
  if full_lineage:mod.verify_registration()
 if full_lineage:provenance_verify(ROOT/'experiment-manifests/NCM-435.json')
 return r

def install(lane):
 mod=importlib.import_module(LANES[lane]);a,b=amended_sources(lane);exec(compile(b,'<registered-four-slot-submit>','exec'),vars(mod));exec(compile(a,'<registered-fast-route>','exec'),vars(mod))
 original_submit=mod.submit
 def submit(state,kind,req=None):
  original_submit(state,kind,req)
  state['jobs'][-1]['execution_resource_and_input_pack_amendment_sha256']=sha(OUT/'registration.json');mod.save(mod.OUT/'state.json',state)
 mod.submit=submit;mod._load_ahead_stage_inputs_ready=stage_inputs_ready;return mod

def register():
 OUT.mkdir(exist_ok=True)
 if (OUT/'registration.json').exists():raise FileExistsError('Preserve execution registration')
 m=provenance_verify(ROOT/'experiment-manifests/NCM-435.json');asset=Path(m['data_root']);old_cache=read(Path(m['artifact_root'])/'signal_cache.json')
 if old_cache['manifest_sha256']!=sha(ROOT/'experiment-manifests/NCM-435.json') or old_cache['rows']!=11092 or old_cache['predictions_cached']:raise ValueError('Unbound original complete training cache')
 if shutil.disk_usage(ROOT/'artifacts').free<64*1024**3:raise MemoryError('Cache plus epoch-checkpoint reserve')
 write_new(OUT/'original_complete_training_cache_receipt.json',old_cache)
 lanes={};manifests={'NCM-435':sha(ROOT/'experiment-manifests/NCM-435.json')}
 for lane,name in LANES.items():
  mod=importlib.import_module(name);mod.verify_registration();sr=read(mod.OUT/'scientific_registration.json');a,b=amended_sources(lane)
  lanes[lane]={'registration_sha256':sha(mod.OUT/'registration.json'),'scientific_registration_sha256':sha(mod.OUT/'scientific_registration.json'),'route_sha256':hashlib.sha256(a.encode()).hexdigest(),'submit_sha256':hashlib.sha256(b.encode()).hexdigest()};manifests.update(sr['manifests'])
 r={'status':'REGISTERED_USER_AUTHORIZED_OPERATIONAL_OVERLAP','utc':now(),'authorization':'User2026-11-30 asks next experiments to proceed before last experiment finishes and avoid loading downtime. Use fourth existing projectGPU for concurrenttraining; amend training-request sublimit3to4 within unchanged hardtotal4. CPU preparation of identical training inputs overlaps ongoing optimization.','scope':'Existing approved Qwen449/450/451 and combined440..447 only. No new scientific recipe, seed, task or budget; active jobs continue unchanged.','resources':{'project_GPU_cap':4,'training_GPU_cap':4,'prior_training_GPU_cap':3,'per_training_GPU':1,'per_training_CPU':4,'per_training_memory_GiB':48,'QoS':'standard'},'sources':{p:sha(ROOT/p) for p in FILES},'scientific_manifests':manifests,'lanes':lanes,'training_signals_sha256':sha(asset/'train/signals.json'),'training_indices_sha256':sha(asset/'train_indices.npy'),'original_asset_ready_sha256':m['asset_ready_sha256'],'expected_original_ordered_signal_sha256':old_cache['ordered_signal_sha256'],'original_training_cache_receipt_sha256':sha(OUT/'original_complete_training_cache_receipt.json'),'cache_policy':'Original training-only LazySignals outputs serialized bit-identical float16; all11092-row ordered digest must exactly equal archived original worker receipt. Original normalization, row order and indices retained. No predictions, labels, development/protected values or fitted normalizer in pack. Worker verifies complete file hash, data-source binding and actual cold/packed32-row tensor/RNG parity.','gates':'Original independent fresh stages and exact original prerequisites, numeric gates, completion records, scheduler0:0 requirements and checkpoints remain unchanged. No fitted capacity/proof weights promoted.','handoff':'Check terminal job accounting every15seconds; invoke unchanged scientific transitions with only registered four-slot submission and worker/cache wrapper. Never replay active or failed stages.','poll_seconds':15,'watch_allocation_minutes':55,'max_watch_allocations':368,'expires_utc':(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(days=14)).isoformat(),'protected_opened':False}
 with (ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);snap={};cancelled=[]
  for lane,name in LANES.items():
   mod=importlib.import_module(name);s=read(mod.OUT/'state.json')
   if s['status']=='SUBMISSION_IN_PROGRESS':raise ValueError('Ambiguous original submission; no adoption')
   snap[lane]=s
  write_new(OUT/'registration.json',r);write_new(OUT/'adopted_states.json',snap)
  live=set(run(['squeue','-M','htc','-h','-u','glandau','-o','%i']).splitlines())
  for lane,s in snap.items():
   for jid in s['callbacks']:
    if str(jid) not in live:continue
    detail=run(['scontrol','-M','htc','show','job',str(jid),'-o'])
    expected='PNT_qwen8b11k_route' if lane=='qwen' else 'PNT_combinedCTC40_route'
    if 'gres/gpu' in detail or 'JobName='+expected not in detail:raise ValueError('Unexpected old controller; no cancellation')
    run(['scancel','-M','htc',str(jid)]);cancelled.append({'job_id':jid,'lane':lane,'detail':detail})
   s['load_ahead_execution_amendment']=str(OUT/'registration.json');save(importlib.import_module(LANES[lane]).OUT/'state.json',s)
  write_new(OUT/'cancelled_cpu_callbacks.json',cancelled);save(OUT/'state.json',{'status':'ACTIVE','watch_jobs':[],'events':[]})
  cmd=['sbatch','-M','htc','--hold','--parsable','--job-name=PNT_pack_clean11k_inputs','--export=ALL,LOAD_AHEAD_ACTION=pack','submit-jobs/load_ahead_cpu_20261130.sbatch','pack'];jid=int(run(cmd).split(';')[0]);detail=run(['scontrol','-M','htc','show','job',str(jid),'-o'])
  if 'gres/gpu' in detail:raise ValueError('Packing must be CPU only')
  write_new(OUT/'cache_submission.json',{'job_id':jid,'command':cmd,'detail':detail});run(['scontrol','-M','htc','release',str(jid)])
  submit_watch()
 print(json.dumps({'status':'REGISTERED','cache_job':jid,'cancelled_old_cpu_callbacks':len(cancelled)}),flush=True)

def submit_watch():
 s=read(OUT/'state.json')
 if len(s['watch_jobs'])>=368:raise ValueError('Bounded watch allocation budget exhausted')
 cmd=['sbatch','-M','htc','--hold','--parsable','--mem=4G','--time=01:00:00','--job-name=PNT_load_ahead_queue','--export=ALL,LOAD_AHEAD_ACTION=watch','submit-jobs/load_ahead_cpu_20261130.sbatch','watch'];jid=int(run(cmd).split(';')[0]);s['watch_jobs'].append(jid);save(OUT/'state.json',s);run(['scontrol','-M','htc','release',str(jid)]);return jid

def stage_inputs_ready(req):
 if not req:return False
 m=read(ROOT/'experiment-manifests'/f"{req['experiment_id']}.json")
 if m['phase']!='full':return True
 return (CACHE/'READY.json').exists() and account(read(OUT/'cache_submission.json')['job_id'])==('COMPLETED','0:0')

def needs_route(mod):
 s=read(mod.OUT/'state.json')
 if s['status'] in ['BLOCKED','COMPLETED_FIXED40','FINISHED_WITH_FAILURE']:return False
 own=[j for j in s['jobs'] if j['kind']=='train'];latest={}
 for j in own:latest[(j.get('request') or {}).get('experiment_id')]=j
 if any(j['job_id'] not in s['processed'] and account(j['job_id'])[0] in TERMINAL for j in latest.values()):return True
 jobs=gpu_jobs()
 if len(jobs)>=4:return False
 if hasattr(mod,'FAMILIES'):
  active=0;eligible=False
  for family,arm in s['arms'].items():
   seq=read(mod.OUT/'scientific_registration.json')['arms'][family];js=[j for j in own if j['request']['experiment_id'] in seq]
   if js and account(js[-1]['job_id'])[0] not in TERMINAL:active+=1
   elif stage_inputs_ready(arm.get('next_request')):eligible=True
  return active<2 and eligible
 if own and account(own[-1]['job_id'])[0] not in TERMINAL:return False
 return stage_inputs_ready(s.get('next_request'))

def watch():
 r=verify_registration();mods={k:install(k) for k in LANES};start=time.monotonic();path=OUT/'state.json';s=read(path)
 try:
  while time.monotonic()-start<55*60:
   if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime.fromisoformat(r['expires_utc']):raise ValueError('14day execution expiry')
   for lane in ['qwen','combined']:
    mod=mods[lane]
    if needs_route(mod):
     save(OUT/'watch_progress.json',{'status':'VERIFYING_AND_ROUTING','lane':lane,'utc':now()});mod.route()
   statuses={k:read(m.OUT/'state.json')['status'] for k,m in mods.items()};save(OUT/'watch_progress.json',{'status':'WATCHING_ACTIVE_JOBS','campaigns':statuses,'cache_ready':(CACHE/'READY.json').exists(),'utc':now(),'global_GPU_jobs':gpu_jobs()})
   if all(v in ['BLOCKED','COMPLETED_FIXED40','FINISHED_WITH_FAILURE'] for v in statuses.values()):s=read(path);s.update(status='ALL_EXISTING_LANES_TERMINAL',observed_utc=now());save(path,s);return
   time.sleep(15)
  with (ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX);submit_watch()
 except Exception as exc:
  s=read(path);s.update(status='BLOCKED',reason=repr(exc));s['events'].append({'utc':now(),'error':repr(exc)});save(path,s);raise
if __name__=='__main__':{'register':register,'watch':watch}[sys.argv[1]]()
