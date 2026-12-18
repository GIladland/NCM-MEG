#!/usr/bin/env python3
"""Bounded user-authorized 12/12 baseline queue; never bypass scientific gates."""
import copy,datetime,fcntl,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from register_code_corruption import sha,read,write_new,provenance_verify
from monitor_epoch30_code_corruption import gpu_jobs,account,next_request,TERMINAL
from brainncm.equal12_objective_source_20261125 import transformed_main
from brainncm.future_equal12_o768_guard_20261125 import verify_manifest
from brainncm.loss_dynamics_v2 import validate_future_manifest
OUT=ROOT/'campaign-status/equal12_baseline_queue_20261125';PROOF=ROOT/'campaign-status/equal12_worker_proof_20261125'
FILES=['scripts/equal12_baseline_queue_20261125.py','submit-jobs/equal12_baseline_queue_20261125.sbatch','submit-jobs/equal12_baseline_model_20261125.sbatch','scripts/train_future_equal12_o768_20261125.py','scripts/train_equal12_stage_reference_20261125.py','brainncm/future_o768_equal_12_20261125.py','brainncm/future_equal12_o768_guard_20261125.py','brainncm/equal12_validation_objective_20261125.py','brainncm/equal12_objective_source_20261125.py']
IDS=['NCM-405','NCM-406','NCM-407','NCM-408'];BASE=['NCM-381','NCM-382','NCM-383','NCM-384']
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def run(c):return subprocess.check_output(c,cwd=ROOT,text=True,stderr=subprocess.STDOUT,timeout=120).strip()
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def setup():
 OUT.mkdir(parents=True,exist_ok=True);m=provenance_verify(ROOT/'experiment-manifests/NCM-384.json')
 if m['phase']!='full' or m['family']!='O768_CC05_NOAUX':raise ValueError('Reference mismatch')
 reg={'status':'QUEUE_REGISTERED_BEFORE_SCIENTIFIC_STAGES','created':now(),'user_instruction':'Prioritize fresh shared O768 12/12 p05/ADA-contrastive2 baseline through at least45 epochs; original stage gates and fixed60 budget retained.','user_validation_override':'278-row validation278 for new 12/12 arms','sources':{x:sha(ROOT/x) for x in FILES},'reference_manifest_sha256':{x:sha(ROOT/'experiment-manifests'/f'{x}.json') for x in BASE},'planned_ids':IDS,'scientific_registration':'Wait for complete equal12 training-only worker proof; stage manifests are not registered until proof passes.','protected_opened':False,'max_callbacks':432}
 with (ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('a') as l:
  fcntl.flock(l,fcntl.LOCK_EX)
  if (OUT/'registration.json').exists():raise FileExistsError('Already registered')
  if any((ROOT/'experiment-manifests'/f'{x}.json').exists() for x in IDS):raise ValueError('Proposed experiment IDs occupied')
  write_new(OUT/'registration.json',reg);write_new(OUT/'state.json',{'status':'WAITING_FOR_TRAINING_ONLY_WORKER_PROOF','jobs':[],'callbacks':[],'events':[]})
 route()
def verify(reg):
 for p,h in reg['sources'].items():
  if sha(ROOT/p)!=h:raise ValueError('Queue source drift '+p)
 for eid,h in reg['reference_manifest_sha256'].items():
  if sha(ROOT/'experiment-manifests'/f'{eid}.json')!=h:raise ValueError('Reference stage drift '+eid)
 provenance_verify(ROOT/'experiment-manifests/NCM-384.json')
def register_stages(reg):
 proof_path=PROOF/'result.json';proof=read(proof_path)
 if proof.get('status')!='PASSED' or proof.get('schema')!='equal12_o768_training_only_preflight_v1' or proof.get('protected_opened') is not False or proof.get('development_opened') is not False:raise ValueError('Full preflight did not pass')
 if any((ROOT/'experiment-manifests'/f'{x}.json').exists() for x in IDS):raise FileExistsError('Some planned stage IDs already exist')
 base=read(ROOT/'experiment-manifests/NCM-384.json');source=transformed_main();sourcehash=hashlib.sha256(source.encode()).hexdigest();pins={};pending=[]
 if proof['base_transformed_main_sha256']!=sourcehash:raise ValueError('Worker proof trainer mismatch')
 for i,(eid,bid) in enumerate(zip(IDS,BASE)):
  m=copy.deepcopy(read(ROOT/'experiment-manifests'/f'{bid}.json'));m['sources'].update(reg['sources']);m.update(experiment_id=eid,family='O768_EQUAL12_CC05_NOAUX',arm_set='o768_equal12_p05_20261125_v1',seed=82,artifact_root=str(ROOT/'artifacts'/eid),profiles=['native'],
   principal_change='Preserve 24 active prefix slots while reallocating 16 semantic + 8 temporal to 12 semantic + 12 temporal in the shared O768 p05/no-aux/ADAcontrastive2 recipe.',
   balanced_prefix={'schema':'future_equal_o768_12_12_v1','semantic_tokens':12,'temporal_tokens':12,'input_temporal_bins':8,'temporal_hidden':768,'temporal_mode':'mixed','prefix_length':512},
   balanced_reference_manifest_sha256=reg['reference_manifest_sha256']['NCM-384'],stage_reference_manifest_sha256=reg['reference_manifest_sha256'][bid],balanced_training_only_preflight={'path':str(proof_path),'sha256':sha(proof_path)},
   validation_contract_override='user_20261125_clean_278_validation278',validation_objective_telemetry={'schema':'equal12_dev_objective_v1','contrastive_batch_size':8,'temperature':.07,'epoch_namespace':'validation_objective','all_components_required':True},
   transformed_main_sha256=sourcehash,trainable_parameter_groups=['conformer','bridge','decoder'],user_authorization='2026-11-25: prioritize 12/12 shared baseline and all validation loss components; 278-row exception')
  m['wandb'].update(run_id='pnt-o768-equal12-p05-noaux-v1-native-s82',run_name='PrincipledNCM | O768 equal12+12 p05 contrastive | native | seed82')
  m['loss_telemetry']['trainer_source']='scripts/train_future_equal12_o768_20261125.py'
  m['prerequisite']={'manifest':f'experiment-manifests/{IDS[i-1]}.json','marker':str(ROOT/'artifacts'/IDS[i-1]/'gate_pass.json')} if i else None
  validate_future_manifest(m,ROOT);pending.append((eid,m))
 # Validate the first scientific stage before writing any stage manifests.
 verify_manifest(pending[0][1],ROOT,read(ROOT/'experiment-manifests/NCM-381.json'),source)
 # Write all immutable manifests under one lock; never alter stage sources in place.
 for eid,m in pending:write_new(ROOT/'experiment-manifests'/f'{eid}.json',m);pins[eid]=sha(ROOT/'experiment-manifests'/f'{eid}.json')
 write_new(OUT/'scientific_registration.json',{'status':'REGISTERED_BEFORE_FITTING','created':now(),'manifest_sha256':pins,'proof_sha256':sha(proof_path),'queue_registration_sha256':sha(OUT/'registration.json'),'arms':{'82':IDS},'primary_endpoint':'generated strict content F1 against strongest capability-matched control','final_test_opened':False})
 return {'experiment_id':IDS[0],'end_update':2,'attempt':1}
def route():
 reg=read(OUT/'registration.json');verify(reg)
 with (ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('a') as l:
  fcntl.flock(l,fcntl.LOCK_EX);s=read(OUT/'state.json')
  if s['status'] in ('MILESTONE45_COMPLETE','BLOCKED'):print(json.dumps(s));return
  if s['status']=='SUBMISSION_IN_PROGRESS':s.update(status='BLOCKED',reason='Ambiguous interrupted submission; inspect scheduler');save(OUT/'state.json',s);return
  try:
   if not (OUT/'scientific_registration.json').exists():
    if (PROOF/'result.json').exists():s['next_request']=register_stages(reg);s['status']='READY';save(OUT/'state.json',s)
    elif (PROOF/'state.json').exists() and read(PROOF/'state.json')['status']=='BLOCKED':raise ValueError('Training-only worker proof blocked; preserve original failure')
    else:s['status']='WAITING_FOR_TRAINING_ONLY_WORKER_PROOF'
   if (OUT/'scientific_registration.json').exists():
    sr=read(OUT/'scientific_registration.json')
    for eid,h in sr['manifest_sha256'].items():
     if sha(ROOT/'experiment-manifests'/f'{eid}.json')!=h:raise ValueError('Stage manifest changed')
    if s['jobs']:
     prior=s['jobs'][-1];st,code=account(prior['job_id']);s['accounting']=[st,code]
     if st not in TERMINAL:s['status']='MODEL_ACTIVE'
     elif s.get('processed_job_id')!=prior['job_id']:
      req,record=next_request(prior,st,code,sr);s.update(processed_job_id=prior['job_id'],next_request=req,last_endpoint=record)
      if prior['experiment_id']==IDS[-1] and prior['end_update']==65000 and st=='COMPLETED' and code=='0:0' and record and record.get('status')=='SEGMENT_COMPLETE':
       pp=Path(read(ROOT/'experiment-manifests'/f'{IDS[-1]}.json')['artifact_root'])/'validation278_native_epoch_045.json';lp=pp.parent/'loss_epoch_045.json';p=read(pp);loss=read(lp)
       if p['epoch']!=45 or p['update']!=62415 or p['rows']!=278 or p['manifest_sha256']!=sr['manifest_sha256'][IDS[-1]] or p['model_state_sha256']!=loss['model_state_sha256'] or p['update']!=loss['update']:raise ValueError('Unpaired epoch45 evidence')
       s.update(status='MILESTONE45_COMPLETE',next_request=None)
      elif req is None:raise ValueError('Stage or execution did not pass; no bypass')
      else:s['status']='READY'
    if s.get('status')=='READY':
     req=s['next_request'];eid=req['experiment_id'];mp=ROOT/'experiment-manifests'/f'{eid}.json';m=provenance_verify(mp);verify_manifest(m,ROOT,read(ROOT/'experiment-manifests'/f"{BASE[IDS.index(eid)]}.json"),transformed_main());validate_future_manifest(m,ROOT)
     if m['phase']=='full' and req['end_update']>65000:raise ValueError('Stop boundary exceeded')
     jobs=gpu_jobs()
     if len(jobs)<4 and sum(n.startswith('NAD_') for _,n in jobs)<3:
      reserve=256 if not(Path(m['artifact_root'])/'resume.pt').exists() else 16
      if shutil.disk_usage(ROOT/'artifacts').free<reserve*1024**3:raise ValueError('Storage reserve unavailable')
      wall='00:45:00' if m['phase']=='smoke' else '12:00:00' if m['phase']=='capacity32' else '08:00:00'
      cmd=['sbatch','--clusters=htc','--hold','--parsable','--job-name=NAD_equal12_'+eid,'--time='+wall,'--export=ALL,PNT_MANIFEST=experiment-manifests/'+eid+'.json,PNT_END='+str(req['end_update']),'submit-jobs/equal12_baseline_model_20261125.sbatch']
      s.update(status='SUBMISSION_IN_PROGRESS',command=cmd);save(OUT/'state.json',s)
      jid=int(run(cmd).split(';')[0]);entry={**req,'job_id':jid,'command':cmd,'released':False};s['jobs'].append(entry);s.update(status='HELD_FOR_RESOURCE_PROOF',next_request=None);save(OUT/'state.json',s)
      proof=gpu_jobs();detail=run(['scontrol','--clusters=htc','show','job',str(jid),'-o'])
      if len(proof)>4 or sum(n.startswith('NAD_') for _,n in proof)>3 or 'JobState=PENDING' not in detail or 'QOS=standard' not in detail:raise ValueError('Leave held: resource proof failed')
      entry.update(resource_proof=proof,held_resources=detail);save(OUT/'state.json',s);run(['scontrol','--clusters=htc','release',str(jid)]);entry['released']=True;s['status']='MODEL_ACTIVE'
     else:s['status']='WAITING_FOR_GPU_CAP'
    elif s.get('status')=='WAITING_FOR_GPU_CAP':s['status']='READY'
  except Exception as e:s.update(status='BLOCKED',reason=repr(e));s['events'].append({'at_utc':now(),'error':repr(e)})
  if s['status'] not in ('MILESTONE45_COMPLETE','BLOCKED'):
   current=int(os.environ.get('SLURM_JOB_ID','0'));live=[j for j in s['callbacks'] if j!=current and account(j)[0] not in TERMINAL]
   if not live:
    if len(s['callbacks'])>=reg['max_callbacks']:raise ValueError('Callback budget exhausted')
    jid=int(run(['sbatch','--clusters=htc','--hold','--parsable','--begin=now+10minutes','--job-name=NAD_equal12_queue_route','submit-jobs/equal12_baseline_queue_20261125.sbatch','route']).split(';')[0]);s['callbacks'].append(jid);save(OUT/'state.json',s);run(['scontrol','--clusters=htc','release',str(jid)])
  s['observed_utc']=now();save(OUT/'state.json',s);print(json.dumps({'status':s['status'],'reason':s.get('reason'),'jobs':s['jobs'][-1:],'callback':s['callbacks'][-1:]}))
if __name__=='__main__':
 if sys.argv[1:]==['setup']:setup()
 elif sys.argv[1:]==['route']:route()
 else:raise ValueError('Choose setup or route')
