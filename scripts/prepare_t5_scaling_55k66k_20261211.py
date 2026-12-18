"""CPU source/clock audit and genuine cached-first labels for55k/66k."""
import datetime as dt,hashlib,inspect,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import prepare_t5_scaling_assets_20261207 as old
import prepare_t5_scaling_44k_20261208 as previous
OUT=ROOT/'campaign-status/t5_scaling_55k66k_20261211';ASSET=ROOT/'artifacts/t5_scaling_55k66k_20261211';COHORT=OUT
read=old.read;save=old.save;sha=old.sha
FILES=['scripts/prepare_scaling_55k66k_cohorts_20261211.py','scripts/prepare_t5_scaling_55k66k_20261211.py','scripts/t5_scaling_55k66k_20261211.py','submit-jobs/t5_scaling_55k66k_prepare_20261211.sbatch','submit-jobs/t5_scaling_55k66k_cpu_20261211.sbatch','submit-jobs/t5_scaling_55k66k_gpu_20261211.sbatch','tests/test_scaling_55k66k_20261211.py','experiment-plans/t5_scaling_55k66k_20261211.json','brainncm/deterministic_execution_20261210.py','brainncm/resume_loader_rng_20261210.py','brainncm/grouped_signal_cache.py']
def rows(name):return old.rows.__wrapped__(name) if hasattr(old.rows,'__wrapped__') else [json.loads(x) for x in __import__('gzip').decompress((OUT/'cohorts'/name).read_bytes()).decode().splitlines()]
def composed():
 a=inspect.getsource(old.audit).replace('[11092,22184,33276]','[55460,66552]').replace('cohorts[33276]','cohorts[66552]')
 f=inspect.getsource(old.finalize).replace('[11092,22184,33276]','[55460,66552]')
 site='  if n==11092:base_probe=list(probe)\n  else:probe=list(base_probe)';assert f.count(site)==1;f=f.replace(site,"  probe=np.load(ROOT/'artifacts/t5_scaling_20261207/scale_11092/capacity32_indices.npy').astype(int).tolist()")
 t=inspect.getsource(previous.teacher).replace('train_44368.jsonl.gz','train_66552.jsonl.gz').replace("prior=old.ASSET/'teacher'","prior=ROOT/'artifacts/t5_scaling_44k_20261208/teacher'")
 d=inspect.getsource(previous.ada).replace('train_44368.jsonl.gz','train_66552.jsonl.gz').replace("prior=old.ASSET/'ada'","prior=ROOT/'artifacts/t5_scaling_44k_20261208/ada'")
 d=d.replace(" key=os.environ.get('OPENAI_API_KEY')"," assert len(remaining)<=r['max_new_unique_ADA_texts'];key=os.environ.get('OPENAI_API_KEY')")
 return {'audit':a,'teacher':t,'ada':d,'finalize':f}
def register():
 p=OUT/'preparation_registration.json'
 if p.exists():raise FileExistsError('Existing preparation preserved')
 parent=read(previous.OUT/'preparation_registration.json');cohort=read(OUT/'effective_cohort_manifest.json');assert cohort['training_rows']==[55460,66552] and cohort['exact44k55k66k_prefix']
 inputs={str((OUT/'effective_cohort_manifest.json').relative_to(ROOT)):sha(OUT/'effective_cohort_manifest.json')}
 for n,h in cohort['cohorts'].items():assert sha(OUT/'cohorts'/n)==h;inputs[str((OUT/'cohorts'/n).relative_to(ROOT))]=h
 value={**parent,'status':'REGISTERED_55K66K_PREPARATION_BEFORE_NEW_LABELS','utc':dt.datetime.now(dt.timezone.utc).isoformat(),'parent44_preparation_registration_sha256':sha(previous.OUT/'preparation_registration.json'),'sources':{**parent['sources'],**{p:sha(ROOT/p) for p in FILES}},'inputs':{**parent['inputs'],**inputs},'composed':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in composed().items()},'authorization':'User2026-12-11 orders55k/66k training. Current CPU job is cache/data audit and local frozenT5 labels only. Any uncovered ADA text egress awaits separate approval after exact cache audit; no automatic GPU launch.','max_new_unique_ADA_texts':22391}
 save(p,value);print('PREPARATION_REGISTERED',sha(p),flush=True)
def verify():
 r=read(OUT/'preparation_registration.json');_,m=previous.verify();assert r['parent44_preparation_registration_sha256']==sha(previous.OUT/'preparation_registration.json')
 for p,h in {**r['sources'],**r['inputs']}.items():assert sha(ROOT/p)==h,p
 for k,v in composed().items():assert hashlib.sha256(v.encode()).hexdigest()==r['composed'][k],k
 return r,m
def phase(name,**kw):
 if shutil.disk_usage(ROOT/'artifacts').free<34*2**30:raise MemoryError('Preserve existing34GiB floor')
 save(OUT/'preparation_phase.json',{'utc':dt.datetime.now(dt.timezone.utc).isoformat(),'phase':name,**kw});print(name,json.dumps(kw),flush=True)
def run_phase(name):
 verify();namespace={**vars(previous),**vars(old),'ROOT':ROOT,'OUT':OUT,'ASSET':ASSET,'COHORT':COHORT,'read':read,'save':save,'sha':sha,'verify':verify,'rows':rows,'phase':phase,'old':old}
 exec(compile(composed()[name],'<55k66k-'+name+'>','exec'),namespace);namespace[name]()
def all_phases():
 try:
  if not (OUT/'preparation_registration.json').exists():register()
  for name in ['audit','teacher','ada','finalize']:run_phase(name)
  save(OUT/'preparation_complete_55k66k.json',{'status':'PASSED_55K66K_ASSETS_NOT_TRAINING','training_rows':[55460,66552],'READY':{str(n):sha(ASSET/f'scale_{n}/READY.json') for n in [55460,66552]},'protected_opened':False,'new_fitted_optimizer_updates':0})
 except BaseException as e:
  save(OUT/'preparation_failure.json',{'utc':dt.datetime.now(dt.timezone.utc).isoformat(),'error':repr(e),'automatic_retry':False});raise
def cache_audit():
 import numpy as np
 verify();rr=rows('train_66552.jsonl.gz')+rows('development_1027.jsonl.gz');texts=sorted({r['exact_text'] for r in rr});known=set()
 prior=ROOT/'artifacts/t5_scaling_44k_20261208/ada';ready=read(prior/'READY.json')
 for name,h in ready['files'].items():assert sha(prior/name)==h
 known.update(read(prior/'texts.json'))
 cache=ROOT/'artifacts/sherlock29k_v1/labels';cr=read(cache/'READY.json');assert cr['model']=='text-embedding-ada-002' and cr['test_texts_submitted']==0
 for name,h in cr['files'].items():assert sha(cache/name)==h
 source=[]
 for role in ['training','development']:
  sr=[json.loads(x) for x in (ROOT/'artifacts/sherlock29k_v1/data'/(role+'_spans.jsonl')).read_text().splitlines()];assert read(cache/(role+'_span_ids.json'))==[r['span_id'] for r in sr]
  source.extend((role,r['span_id'],r['exact_text']) for r in sr);known.update(r['exact_text'] for r in sr)
 assert hashlib.sha256(json.dumps(source,ensure_ascii=False).encode()).hexdigest()==cr['source_identity']
 missing=[t for t in texts if t not in known];counts={}
 for n in [55460,66552]:
  tt={r['exact_text'] for r in rows(f'train_{n}.jsonl.gz')+rows('development_1027.jsonl.gz')};counts[str(n)]={'unique_texts':len(tt),'cached':len(tt&known),'missing':len(tt-known)}
 save(OUT/'ADA_missing_texts_for_review.json',missing)
 result={'status':'EXACT_CACHE_AUDIT_NO_ENDPOINT_REQUESTS','utc':dt.datetime.now(dt.timezone.utc).isoformat(),'counts':counts,'unique_missing_total':len(missing),'missing_text_list_sha256':sha(OUT/'ADA_missing_texts_for_review.json'),'API_requests':0,'GPU_jobs_submitted':0,'full_training_submitted':False,'scope':'EligibleSherlocktrain/devstimulus text only; noMEG/IDs/protectedtext','approval_needed':bool(missing)}
 save(OUT/'ADA_cache_audit.json',result);print('CACHE_AUDIT',json.dumps(result),flush=True);return result

def safe_preparation():
 try:
  if not (OUT/'preparation_registration.json').exists():register()
  audit=cache_audit()
  run_phase('audit');run_phase('teacher')
  save(OUT/'safe_preparation_complete.json',{'status':'SOURCE_CLOCK_T5_READY_WAITING_ADA_PERMISSION' if audit['approval_needed'] else 'SOURCE_CLOCK_T5_READY_CACHED_ADA_ONLY_PENDING_FINALIZE','API_requests':0,'GPU_jobs_submitted':0,'new_missing_ADA_texts':audit['unique_missing_total']})
 except BaseException as e:
  save(OUT/'preparation_failure.json',{'utc':dt.datetime.now(dt.timezone.utc).isoformat(),'error':repr(e),'automatic_retry':False});raise

if __name__=='__main__':safe_preparation()
