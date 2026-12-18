"""Approved44k CPU preparation; exact-prefix source audit and genuine labels only."""
import collections,datetime as dt,gzip,hashlib,inspect,json,os,shutil,sys,urllib.request,urllib.error,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import prepare_t5_scaling_assets_20261207 as old
OUT=ROOT/'campaign-status/t5_scaling_44k_20261208';ASSET=ROOT/'artifacts/t5_scaling_44k_20261208';COHORT=OUT;TEACHER=old.TEACHER
read=old.read;save=old.save;sha=old.sha

def verify():
 r=read(OUT/'preparation_registration.json')
 for p,h in {**r['sources'],**r['inputs']}.items():assert sha(ROOT/p)==h,p
 assert r['parent_preparation_registration_sha256']==sha(old.OUT/'preparation_registration.json')
 _,m=old.verify()
 return r,m

def phase(name,**kw):
 state=read(old.OUT/'training_state.json');floor=34*2**30+state['outstanding_bytes']
 if shutil.disk_usage(ROOT/'artifacts').free<floor:raise MemoryError('Preserve34GiBfloor plus existing scaling obligations during44k preparation')
 save(OUT/'preparation_phase.json',{'utc':dt.datetime.now(dt.timezone.utc).isoformat(),'phase':name,**kw});print(name,json.dumps(kw),flush=True)

def rows(name):return [json.loads(l) for l in gzip.decompress((COHORT/'cohorts'/name).read_bytes()).decode().splitlines()]
def composed():
 audit=inspect.getsource(old.audit).replace('[11092,22184,33276]','[44368]').replace('cohorts[33276]','cohorts[44368]')
 finalize=inspect.getsource(old.finalize).replace('[11092,22184,33276]','[44368]')
 site='  if n==11092:base_probe=list(probe)\n  else:probe=list(base_probe)';assert finalize.count(site)==1
 finalize=finalize.replace(site,"  probe=np.load(ROOT/'artifacts/t5_scaling_20261207/scale_11092/capacity32_indices.npy').astype(int).tolist()")
 return audit,finalize

def audit():
 verify();rr=rows('train_44368.jsonl.gz');prior=old.rows('train_33276.jsonl.gz');assert rr[:33276]==prior and len(rr)==44368
 excluded={x['span_id'] for x in read(old.OUT/'custodian_excluded_training_spans.json')};assert not excluded&{r['span_id'] for r in rr}
 a,f=composed();r=read(OUT/'preparation_registration.json');assert hashlib.sha256(a.encode()).hexdigest()==r['composed_audit_sha256']
 ns={**vars(old),'OUT':OUT,'COHORT':COHORT,'ASSET':ASSET,'verify':verify,'phase':phase,'rows':rows};exec(compile(a,'<44k-unchanged-audit-math>','exec'),ns);ns['audit']()

def teacher():
 import numpy as np,torch
 from transformers import AutoTokenizer,T5EncoderModel
 from brainncm.ada8_t5seq12_temp16_20261205 import token_sequence_targets
 verify();assert read(ASSET/'data_audit.json')['status'].startswith('PASSED_')
 release=read(ROOT/'campaign-status/ada_t5_sequence36_20261204/teacher_release.json');assert release['revision']=='df1b051c49625cf57a3d0d8d3863ed4d13564fe4'
 for n,h in release['files'].items():assert sha(TEACHER/n)==h
 rr=rows('train_44368.jsonl.gz')+rows('development_1027.jsonl.gz');texts=sorted({r['exact_text'] for r in rr});dest=ASSET/'teacher';dest.mkdir(exist_ok=False);save(dest/'texts.json',texts)
 prior=old.ASSET/'teacher';ready=read(prior/'READY.json')
 for n,h in ready['files'].items():assert sha(prior/n)==h
 oldtexts=read(prior/'texts.json');lookup={t:i for i,t in enumerate(oldtexts)};oldvalues=np.load(prior/'ordered12.npy',mmap_mode='r');a=np.lib.format.open_memmap(dest/'ordered12.npy',mode='w+',dtype=np.float32,shape=(len(texts),12,512));missing=[]
 for i,t in enumerate(texts):
  if t in lookup:a[i]=oldvalues[lookup[t]]
  else:missing.append(i)
 a.flush();torch.set_num_threads(4);tok=AutoTokenizer.from_pretrained(TEACHER,local_files_only=True,trust_remote_code=False);model=T5EncoderModel.from_pretrained(TEACHER,local_files_only=True,torch_dtype=torch.float32).eval().requires_grad_(False)
 for start in range(0,len(missing),16):
  ids=missing[start:start+16];x=tok([texts[i] for i in ids],padding=True,truncation=False,return_special_tokens_mask=True,return_tensors='pt');assert x['input_ids'].shape[1]<=512;special=x.pop('special_tokens_mask')
  with torch.inference_mode():v=token_sequence_targets(model(**x).last_hidden_state,x['attention_mask'],special)
  a[ids]=v.numpy();a.flush()
  if start%512==0:phase('FROZEN_T5_NEW_LABELS',new_completed=start+len(ids),new_total=len(missing),exact_cached=len(texts)-len(missing))
 assert np.isfinite(a).all();del a,model
 save(dest/'READY.json',{'status':'PASSED_FROZEN_ORDERED12_T5_LABELS_REUSED_PREFIX_AND_SAME_PRODUCER_NEW_TEXT','teacher_release_sha256':sha(ROOT/'campaign-status/ada_t5_sequence36_20261204/teacher_release.json'),'parent_teacher_READY_sha256':sha(prior/'READY.json'),'files':{n:sha(dest/n) for n in ['texts.json','ordered12.npy']},'rows':len(texts),'exact_cached':len(texts)-len(missing),'new_labels':len(missing),'model_fit_updates':0,'protected_texts_read':False,'label_role_only':True})
 phase('T5_TARGETS_READY',unique_texts=len(texts))

def ada():
 import numpy as np
 r,_=verify();rr=rows('train_44368.jsonl.gz')+rows('development_1027.jsonl.gz');texts=sorted({r['exact_text'] for r in rr});dest=ASSET/'ada';dest.mkdir(exist_ok=False);save(dest/'texts.json',texts);a=np.lib.format.open_memmap(dest/'values.npy',mode='w+',dtype=np.float32,shape=(len(texts),1536))
 prior=old.ASSET/'ada';ready=read(prior/'READY.json')
 for n,h in ready['files'].items():assert sha(prior/n)==h
 lookup={t:i for i,t in enumerate(read(prior/'texts.json'))};oldvalues=np.load(prior/'values.npy',mmap_mode='r');missing=[]
 for i,t in enumerate(texts):
  if t in lookup:a[i]=oldvalues[lookup[t]]
  else:missing.append(i)
 # Reuse the independently registered genuineADA29k cache before endpoint calls.
 cache=ROOT/'artifacts/sherlock29k_v1/labels';cr=read(cache/'READY.json');assert cr['status']=='PASSED' and cr['model']=='text-embedding-ada-002' and cr['test_texts_submitted']==0
 assert cr['full_local_label_registry_sha256']==r['trusted_ADA_cache_full_local_registry_sha256']
 for n,h in cr['files'].items():assert sha(cache/n)==h
 extra={};arrays=[];src=[]
 for role in ['training','development']:
  sr=[json.loads(l) for l in (ROOT/'artifacts/sherlock29k_v1/data'/(role+'_spans.jsonl')).open()];assert read(cache/(role+'_span_ids.json'))==[v['span_id'] for v in sr];ar=np.load(cache/(role+'_ada.npy'),mmap_mode='r');assert ar.shape==(len(sr),1536);arrays.append(ar)
  for i,v in enumerate(sr):extra.setdefault(v['exact_text'],(len(arrays)-1,i));src.append((role,v['span_id'],v['exact_text']))
 assert hashlib.sha256(json.dumps(src,ensure_ascii=False).encode()).hexdigest()==cr['source_identity'];remaining=[]
 for i in missing:
  if texts[i] in extra:j,k=extra[texts[i]];a[i]=arrays[j][k]
  else:remaining.append(i)
 key=os.environ.get('OPENAI_API_KEY') or Path(r['credential_file']).read_text().strip();assert key
 for start in range(0,len(remaining),192):
  ids=remaining[start:start+192];payload=json.dumps({'model':'text-embedding-ada-002','input':[texts[i] for i in ids],'encoding_format':'float'}).encode()
  # Transport retry only; never repeat failed scientific inference/training.
  for attempt in range(6):
   try:
    req=urllib.request.Request('https://api.openai.com/v1/embeddings',data=payload,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(req,timeout=120) as f:body=json.load(f)
    v=np.asarray([v['embedding'] for v in sorted(body['data'],key=lambda z:z['index'])],dtype=np.float32);assert v.shape==(len(ids),1536) and np.isfinite(v).all();v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12);break
   except urllib.error.HTTPError as e:
    if e.code not in [429,500,502,503,504] or attempt==5:raise RuntimeError('ADA endpoint failed HTTP'+str(e.code)) from None
    time.sleep(min(30,2**attempt))
   except (TimeoutError,urllib.error.URLError):
    if attempt==5:raise RuntimeError('ADA transport failed; preserve partial production') from None
    time.sleep(min(30,2**attempt))
  a[ids]=v;a.flush();phase('GENUINE_ADA_LABELS',new_completed=start+len(ids),new_total=len(remaining),exact_cached=len(texts)-len(remaining))
 assert np.isfinite(a).all() and np.allclose(np.linalg.norm(a,axis=1),1.,atol=1e-4);del key,a
 save(dest/'READY.json',{'status':'PASSED_GENUINE_ADA_LABELS_ONLY','model':'text-embedding-ada-002','files':{n:sha(dest/n) for n in ['texts.json','values.npy']},'parent_ADA_READY_sha256':sha(prior/'READY.json'),'trusted_cache_READY_sha256':sha(cache/'READY.json'),'exact_cached':len(texts)-len(remaining),'new_endpoint_labels':len(remaining),'new_protected_texts_submitted':0,'MEG_or_participant_metadata_submitted':False,'labels_only':True});phase('ADA_TARGETS_READY')

def finalize():
 verify();_,f=composed();assert hashlib.sha256(f.encode()).hexdigest()==read(OUT/'preparation_registration.json')['composed_finalize_sha256']
 ns={**vars(old),'OUT':OUT,'COHORT':COHORT,'ASSET':ASSET,'verify':verify,'phase':phase,'rows':rows};exec(compile(f,'<44k-unchanged-finalize-math-common-original32>','exec'),ns);ns['finalize']()
 # Original template's historical status string/scales list are superseded only
 # in this new44k receipt; all actual target/header/control/source checks retained.
 save(OUT/'preparation_complete_44k.json',{'status':'APPROVED_44K_ASSETS_READY_NOT_TRAINING','training_rows':44368,'development_rows':1027,'READY_sha256':sha(ASSET/'scale_44368/READY.json'),'protected_model_evaluation':False,'new_optimizer_steps':0})

if __name__=='__main__':
 try:
  for fn in [audit,teacher,ada,finalize]:fn()
 except BaseException as e:
  save(OUT/'preparation_failure.json',{'utc':dt.datetime.now(dt.timezone.utc).isoformat(),'error':repr(e),'no_automatic_scientific_retry':True});raise
