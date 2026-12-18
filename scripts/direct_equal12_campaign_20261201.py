"""Register and route the capacity-matched pooled-only 12+12 control."""
import copy,datetime,fcntl,gc,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from register_code_corruption import read,sha,write_new,provenance_verify
from load_ahead_queue_20261130 import save,now,run
from monitor_epoch30_code_corruption import account,TERMINAL,RETRY
from brainncm.slurm_inventory_20261201 import gpu_inventory
from brainncm.direct_equal12_source_20261201 import training_main,proof_main
from brainncm.loss_dynamics_v2 import validate_future_manifest
OUT=ROOT/'campaign-status/direct_equal12_20261201';FAMILY='DIRECT_EQUAL12_POOLED_P05_38';END=52706
BASE=['NCM-405','NCM-406','NCM-407','NCM-408'];LOCK=ROOT/'campaign-status/no_ada_20261111/dispatcher.lock'
PLAN='experiment-plans/direct_equal12_pooled_20261201.json'
TRAINER='scripts/train_direct_equal12_20261201.py'
FILES=['scripts/direct_equal12_campaign_20261201.py', TRAINER, 'scripts/run_direct_equal12_20261201.py',
 'brainncm/direct_equal12_source_20261201.py', 'brainncm/direct_equal12_20261201.py',
 'submit-jobs/direct_equal12_gpu_20261201.sbatch','submit-jobs/direct_equal12_cpu_20261201.sbatch',
 PLAN,'scripts/proof_qwen8b_11k_20261130.py','brainncm/ada_slow_screen_source_20261201.py',
 'brainncm/qwen8b_11k_source_20261130.py','brainncm/qwen8b_11k_runtime_20261130.py',
 'brainncm/qwen8b_11k_metrics_20261130.py','brainncm/content_words_relational_v2.py',
 'brainncm/load_ahead_20261130.py','brainncm/equal12_ctc_fast_20261128.py',
 'brainncm/equal12_resident_execution_20261129.py','brainncm/slurm_inventory_20261201.py']


def verify_registration():
 r=read(OUT/'registration.json')
 for p,h in r['sources'].items():
  if sha(ROOT/p)!=h:raise ValueError('Source drift '+p)
 for eid,h in r['references'].items():
  if sha(ROOT/'experiment-manifests'/f'{eid}.json')!=h:raise ValueError('Original baseline manifest drift')
 if hashlib.sha256(training_main().encode()).hexdigest()!=r['transformed_main_sha256'] or hashlib.sha256(proof_main(ROOT).encode()).hexdigest()!=r['proof_source_sha256']:raise ValueError('Production/proof composition drift')
 if sha(ROOT/'campaign-status/ada_decoder_adaptation_20261201/audit_receipt.json')!=r['readiness_audit_sha256']:raise ValueError('Readiness audit changed')
 if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime.fromisoformat(r['expires_utc']):raise ValueError('Execution expiry')
 return r


def register():
 OUT.mkdir(exist_ok=True);m=provenance_verify(ROOT/'experiment-manifests/NCM-408.json');plan=read(ROOT/PLAN)
 audit=read(ROOT/'campaign-status/ada_decoder_adaptation_20261201/audit_receipt.json')
 if audit['status']!='PASSED_BASELINE_AND_INPUT_PROVENANCE_ONLY' or audit['protected_opened'] or audit['optimizer_updates']:raise ValueError('Baseline/input audit has not passed')
 if account(audit['job_id'])!=('COMPLETED','0:0'):raise ValueError('Readiness producer not complete0:0')
 if shutil.disk_usage(ROOT/'artifacts').free<64*1024**3:raise MemoryError('Checkpoint reserve')
 sources={**m['sources'],**{p:sha(ROOT/p) for p in FILES}}
 r={'status':'REGISTERED_BEFORE_TRAINING_ONLY_PROOF','utc':now(),
  'authorization':plan['authorization'],
  'question':plan['question'],
  'principal_change':plan['principal_change'],
  'sources':sources,'references':{eid:sha(ROOT/'experiment-manifests'/f'{eid}.json') for eid in BASE},
  'readiness_audit_sha256':sha(ROOT/'campaign-status/ada_decoder_adaptation_20261201/audit_receipt.json'),
  'transformed_main_sha256':hashlib.sha256(training_main().encode()).hexdigest(),'proof_source_sha256':hashlib.sha256(proof_main(ROOT).encode()).hexdigest(),
  'primary_metric':plan['primary_endpoint'],
  'comparison':'Fixed existing408 same ordered278 rows, complete trajectory1..38; common38 endpoint and34/36/38 window, descriptive best lexical checkpoints. Olde25 weights unavailable, frozen generated outputs retained. Exposed development, single seed; no confirmation/test claim.',
  'full_epochs':38,'full_updates':END,'seed':82,'gates':plan['gates'],
  'trainable_parameter_groups':['conformer','bridge','decoder'],'WandB':{'entity':m['wandb']['entity'],'project':m['wandb']['project'],'run_id':'pnt-direct-equal12-pooled-p05-38-v1-native-s82','run_name':'PrincipledNCM | O768 DIRECT pooled 12+12 p05 contrastive | native | seed82'},
  'artifact_root':str(OUT),'retention':'Every completed epoch snapshot; full own optimizer/scheduler/allRNG/order/cursor. No automatic prune.',
  'resources':{'project_GPU_cap':4,'this_campaign_GPU_requests':1,'GPU':1,'CPU':4,'host_GiB':48,'allocation_hours':8,'QoS':'standard'},
  'max_GPU_allocations':30,'max_watch_allocations':192,'expires_utc':(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(days=7)).isoformat(),'protected_opened':False}
 # Validate the real trainer's telemetry binding before allocating a GPU proof.
 probe=copy.deepcopy(m);probe['sources']=sources;probe['loss_telemetry']['trainer_source']=TRAINER
 validate_future_manifest(probe,ROOT)
 with LOCK.open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);write_new(OUT/'registration.json',r)
  save(OUT/'state.json',{'status':'WAITING_FOR_PROOF','jobs':[],'processed':[],'watch_jobs':[],'successors':[],'next_request':None,'events':[]})
  submit_watch()
 print(json.dumps({'registered':True,'campaign':str(OUT)}),flush=True)


def verify_stage(m):
 r=verify_registration();spec=read(OUT/'scientific_registration.json');eid=m['experiment_id']
 if eid not in spec['ids'] or sha(ROOT/'experiment-manifests'/f'{eid}.json')!=spec['manifests'][eid]:raise ValueError('Unregistered scientific stage')
 base=read(ROOT/'experiment-manifests'/f"{BASE[spec['ids'].index(eid)]}.json")
 for key in ['data_root','asset_ready_sha256','parents','initialization','conditioning_code_corruption','ADA_supervision','batch_size','training_rows','validation_rows','controls','confirmation_path','no_exact_generation','validation_contract_override','test_lock_state']:
  if m.get(key)!=base.get(key):raise ValueError('Scientific recipe/ancestry drift '+key)
 expected=base['optimizer']
 if m['balanced_prefix']!={**base['balanced_prefix'],'temporal_mode':'pooled_repeat8'}:raise ValueError('Pooled-only bridge contract changed')
 if m['optimizer']!=expected or m['family']!=FAMILY or m['seed']!=82 or m['profiles']!=['native'] or m['strict_weight']!=0 or m['trainable_parameter_groups']!=r['trainable_parameter_groups']:raise ValueError('Only the intended pooled route change is permitted')
 if m['sources']!=r['sources'] or Path(m['artifact_root'])!=ROOT/'artifacts'/eid or m['final_test_opened'] or m['confirmation_opened']:raise ValueError('Source/artifact/protected scope drift')
 idx=spec['ids'].index(eid)
 if m['phase']!=['smoke','capacity4','capacity32','full'][idx]:raise ValueError('Stage order changed')
 expected_prerequisite=None if idx==0 else {'manifest':f"experiment-manifests/{spec['ids'][idx-1]}.json",'marker':str(ROOT/'artifacts'/spec['ids'][idx-1]/'gate_pass.json')}
 if m['prerequisite']!=expected_prerequisite:raise ValueError('Independent stage lineage changed')
 proof=read(OUT/'proof.json')
 if proof['status']!='PASSED' or proof['registration_sha256']!=sha(OUT/'registration.json') or proof['weights_promoted'] or proof['development_opened'] or proof['protected_opened'] or proof['actual_production_updates']!=4 or proof['resume_boundaries']!=[2,4]:raise ValueError('Actual-production proof incomplete')
 if proof['sources']!=r['sources'] or m['worker_proof_sha256']!=sha(OUT/'proof.json') or m['transformed_main_sha256']!=r['transformed_main_sha256']:raise ValueError('Unbound proof/source')
 for field in ['pool_capture_exact_repeat8','ordered_side_inputs_distinct','semantic_predictions_and_tokens_exact','same_24_active_prefix_positions_and_null']:
  if proof['pooled_route'].get(field) is not True:raise ValueError('Missing pooled route proof '+field)
 for field in ['fresh_core_state_hashes_exact','trainable_group_counts_exact']:
  if proof['capacity_identity'].get(field) is not True:raise ValueError('Missing capacity identity '+field)
 for flag in ['cache_optimizer_loss_RNG_parity_exact','all7control_generation_reload_exact','all9level_control_loss_reload_exact','full_optimizer_scheduler_RNG_cursor_checkpoint','early_odd_model_snapshot_preserved','both_metric_versions_and_truthful278_namespace']:
  if not proof.get(flag):raise ValueError('Missing production proof '+flag)
 expected_updates=END if m['phase']=='full' else base['updates']
 if m['updates']!=expected_updates or m['gate']!=base['gate']:raise ValueError('Gate/budget changed')
 ends=list(range(5000,50001,5000))+[END] if m['phase']=='full' else base['segment_ends']
 if m['segment_ends']!=ends:raise ValueError('Segment boundaries changed')
 if m['loss_telemetry']['component_weights']!=base['loss_telemetry']['component_weights']:raise ValueError('Objective telemetry weights changed')
 validate_future_manifest(m,ROOT)


def register_stages():
 r=verify_registration();first=max(int(p.stem[4:]) for p in (ROOT/'experiment-manifests').glob('NCM-*.json') if p.stem[4:].isdigit())+1
 ids=[f'NCM-{first+i}' for i in range(4)];spec={'ids':ids,'manifests':{}}
 for i,(eid,bid) in enumerate(zip(ids,BASE)):
  m=copy.deepcopy(read(ROOT/'experiment-manifests'/f'{bid}.json'));m.update(experiment_id=eid,family=FAMILY,arm_set='direct_equal12_20261201',
   artifact_root=str(ROOT/'artifacts'/eid),sources=r['sources'],principal_change=r['principal_change'],user_authorization=r['authorization'],
   transformed_main_sha256=r['transformed_main_sha256'],trainable_parameter_groups=r['trainable_parameter_groups'],
   cache_signals=True,cache_budget_bytes=20*1024**3,profiles=['native'],coarse_wandb=None,strict_weight=0,
   worker_proof_sha256=sha(OUT/'proof.json'),o768_training_only_preflight={'path':str(OUT/'proof.json'),'sha256':sha(OUT/'proof.json')},
   content_metric_version='core_lexical_relational_v2',checkpoint_retention=r['retention'],primary_metric=r['primary_metric'])
  m['balanced_prefix']['temporal_mode']='pooled_repeat8'
  m['comparison_principal_change']=r['principal_change']
  m['wandb'].update(r['WandB'],namespace='validation278',expected_rows=278)
  if m['phase']=='full':m.update(updates=END,segment_ends=list(range(5000,50001,5000))+[END],full_epochs=38,full_budget_override='Full data common38 endpoint against existing408; original60000LR horizon retained.')
  m['prerequisite']={'manifest':f'experiment-manifests/{ids[i-1]}.json','marker':str(ROOT/'artifacts'/ids[i-1]/'gate_pass.json')} if i else None
  m['loss_telemetry']['trainer_source']=TRAINER
  m['loss_telemetry']['component_weights']=dict(sorted(m['loss_telemetry']['component_weights'].items()));m['loss_telemetry']['raw_and_weighted_components']=list(m['loss_telemetry']['component_weights'])
  p=ROOT/'experiment-manifests'/f'{eid}.json';write_new(p,m);spec['manifests'][eid]=sha(p)
 write_new(OUT/'scientific_registration.json',spec)
 for eid in ids:verify_stage(read(ROOT/'experiment-manifests'/f'{eid}.json'))
 return {'experiment_id':ids[0],'end':2,'attempt':1}


def submit_watch(parent=None):
 s=read(OUT/'state.json')
 edges=[e['child'] for e in s['successors'] if e['parent']==parent]
 if edges:return edges[0]
 if len(s['watch_jobs'])>=192:raise ValueError('Bounded CPU watch budget exhausted')
 cmd=['sbatch','-M','htc','--hold','--parsable','--job-name=PNT_DIRECT_equal12_watch','--export=ALL']
 if parent:cmd+=['--dependency=afterany:'+str(parent)]
 cmd+=['submit-jobs/direct_equal12_cpu_20261201.sbatch'];jid=int(run(cmd).split(';')[0]);s['watch_jobs'].append(jid);s['successors'].append({'parent':parent,'child':jid});save(OUT/'state.json',s);run(['scontrol','-M','htc','release',str(jid)]);return jid


def submit(s,kind,req=None):
 if len(s['jobs'])>=30:raise ValueError('Bounded GPU budget exhausted')
 if len(gpu_inventory(ROOT,runner=run))>=4:return
 if any(account(j['job_id'])[0] not in TERMINAL for j in s['jobs']):return
 if shutil.disk_usage(ROOT/'artifacts').free<16*1024**3:raise MemoryError('Atomic checkpoint reserve')
 if req:provenance_verify(ROOT/'experiment-manifests'/f"{req['experiment_id']}.json");verify_stage(read(ROOT/'experiment-manifests'/f"{req['experiment_id']}.json"))
 else:provenance_verify(ROOT/'experiment-manifests/NCM-408.json')
 env='ALL,DIRECT_EQUAL12_ACTION='+kind
 if req:env+=f",PNT_MANIFEST=experiment-manifests/{req['experiment_id']}.json,PNT_FIRST_END={req['end']},PNT_ATTEMPT={req['attempt']}"
 cmd=['sbatch','-M','htc','--hold','--parsable','--job-name='+('PNT_DIRECT_equal12_proof' if kind=='proof' else 'PNT_DIRECT_equal12_'+req['experiment_id']),'--export='+env,'submit-jobs/direct_equal12_gpu_20261201.sbatch']
 s.update(status='SUBMISSION_IN_PROGRESS',command=cmd);save(OUT/'state.json',s)
 jid=int(run(cmd).split(';')[0]);s['jobs'].append({'job_id':jid,'kind':kind,'request':req});save(OUT/'state.json',s)
 detail=run(['scontrol','-M','htc','show','job',str(jid),'-o'])
 if len(gpu_inventory(ROOT,runner=run))>4 or 'JobState=PENDING' not in detail or 'QOS=standard' not in detail:raise ValueError('Leave held: admission validation failed')
 run(['scontrol','-M','htc','release',str(jid)]);s['status']='ACTIVE';save(OUT/'state.json',s)


def route():
 verify_registration()
 with LOCK.open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);s=read(OUT/'state.json')
  if s['status'] in ['BLOCKED','COMPLETED_FIXED38','STOPPED_EXECUTION_FAILURE']:return
  try:
   if s['status']=='SUBMISSION_IN_PROGRESS':raise ValueError('Ambiguous submission; no duplicate')
   if not s['jobs']:submit(s,'proof');return
   job=s['jobs'][-1];status,code=account(job['job_id'])
   if status not in TERMINAL:return
   if job['job_id'] not in s['processed']:
    if (status,code)!=('COMPLETED','0:0'):
     if job['kind']=='train' and status in RETRY and job['request']['attempt']==1:
      req=dict(job['request']);req['attempt']=2;s['next_request']=req
     else:s.update(status='STOPPED_EXECUTION_FAILURE',reason={'scheduler':status,'exitcode':code});save(OUT/'state.json',s);return
    elif job['kind']=='proof':
     if read(OUT/'proof.json')['status']!='PASSED':raise ValueError('Proof did not pass')
     s['next_request']=register_stages()
    else:
     req=dict(job['request']);mp=ROOT/'experiment-manifests'/f"{req['experiment_id']}.json";m=read(mp);alloc=read(OUT/'allocations'/f"{job['job_id']}.json")
     if alloc['manifest_sha256']!=sha(mp) or alloc['registration_sha256']!=sha(OUT/'registration.json') or alloc['status'] not in ['COMPLETED_STAGE','COMPLETED_ALLOCATION_BOUNDARY']:raise ValueError('Foreign/uncommitted allocation')
     end=alloc['last_completed_end'];marker=Path(m['artifact_root'])/('result.json' if m['phase']!='full' or end==END else f'SEGMENT_{end:06d}.json');rec=read(marker)
     if rec['manifest_sha256']!=sha(mp) or rec['update']!=end:raise ValueError('Wrong completion marker')
     if m['phase']=='full':
      if end==END:
       if rec['status']!='COMPLETED_FIXED38':raise ValueError('Invalid38 completion')
       s.update(status='COMPLETED_FIXED38',next_request=None)
      else:s['next_request']={'experiment_id':m['experiment_id'],'end':m['segment_ends'][m['segment_ends'].index(end)+1],'attempt':1}
     else:
      if rec['status']!='PASSED':s.update(status='BLOCKED',reason='COMPLETED_FAILED_SCIENTIFIC_GATE',next_request=None)
      else:
       if rec.get('early_capacity_pass') or end!=m['updates']:raise ValueError('Original fixed capacity budget not completed')
       ids=read(OUT/'scientific_registration.json')['ids'];nxt=ids[ids.index(m['experiment_id'])+1];nm=read(ROOT/'experiment-manifests'/f'{nxt}.json');s['next_request']={'experiment_id':nxt,'end':nm['segment_ends'][0],'attempt':1}
    s['processed'].append(job['job_id']);save(OUT/'state.json',s)
   if s.get('next_request') and s['status'] not in ['BLOCKED','COMPLETED_FIXED38','STOPPED_EXECUTION_FAILURE']:submit(s,'train',s['next_request'])
  except Exception as exc:s.update(status='BLOCKED',reason=repr(exc));save(OUT/'state.json',s);raise


def watch():
 verify_registration();current=int(os.environ['SLURM_JOB_ID'])
 with LOCK.open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);successor=submit_watch(current)
 start=time.monotonic()
 while time.monotonic()-start<55*60:
  route();s=read(OUT/'state.json');save(OUT/'progress.json',{'utc':now(),'status':s['status'],'reason':s.get('reason'),'last_job':s['jobs'][-1] if s['jobs'] else None,'successor':successor})
  if s['status'] in ['BLOCKED','COMPLETED_FIXED38','STOPPED_EXECUTION_FAILURE']:run(['scancel','-M','htc',str(successor)]);return
  time.sleep(20)


if __name__=='__main__':{'register':register,'watch':watch}[sys.argv[1]]()
