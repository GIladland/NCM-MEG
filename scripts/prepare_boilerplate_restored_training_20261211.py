"""Prepare restored data using exact parent labels and small delta caches."""
import collections,datetime as dt,gzip,hashlib,inspect,json,os,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import prepare_t5_scaling_assets_20261207 as old
import prepare_t5_scaling_55k66k_20261211 as parent
OUT=ROOT/'campaign-status/boilerplate_restored_training_20261211';ASSET=ROOT/'artifacts/boilerplate_restored_training_20261211';COHORT=OUT;TEACHER=old.TEACHER
SCALES=[55750,66842];BASES={55750:55460,66842:66552}
read=old.read;save=old.save;sha=old.sha
FILES=['scripts/reconstruct_boilerplate_restoration_arc_20261211.py','scripts/restore_boilerplate_training_20261211.py','scripts/prepare_boilerplate_restored_training_20261211.py','scripts/boilerplate_restored_campaign_20261211.py','scripts/boilerplate_restored_handoff_20261211.py','submit-jobs/boilerplate_restored_prepare_20261211.sbatch','submit-jobs/boilerplate_restored_cpu_20261211.sbatch','submit-jobs/boilerplate_restored_gpu_20261211.sbatch','submit-jobs/boilerplate_restored_handoff_20261211.sbatch','experiment-plans/boilerplate_restored_training_20261211.json','tests/test_boilerplate_restored_training_20261211.py']
def rows(name):return [json.loads(x) for x in gzip.decompress((OUT/'cohorts'/name).read_bytes()).decode().splitlines()]
def audit_source():return inspect.getsource(old.audit).replace('[11092,22184,33276]',repr(SCALES)).replace('cohorts[33276]','cohorts[66842]')
def register():
 assert not (OUT/'preparation_registration.json').exists();parent.verify();m=read(OUT/'restoration_manifest.json');assert m['restored_training_rows']==290 and m['training_rows']==SCALES
 save(OUT/'preparation_registration.json',{'status':'REGISTERED_RESTORED_BOILERPLATE_BEFORE_LABELS','utc':dt.datetime.now(dt.timezone.utc).isoformat(),'sources':{p:sha(ROOT/p) for p in FILES},'inputs':{str((OUT/p).relative_to(ROOT)):h for p,h in m['files'].items()},'restoration_manifest_sha256':sha(OUT/'restoration_manifest.json'),'effective_cohort_manifest_sha256':sha(OUT/'effective_cohort_manifest.json'),'parent_preparation_registration_sha256':sha(parent.OUT/'preparation_registration.json'),'parent_training_registrations':{str(n):sha(parent.OUT/f'scale_{n}/training_registration.json') for n in BASES.values()},'audit_source_sha256':hashlib.sha256(audit_source().encode()).hexdigest(),'authorization':'User explicitly restores boilerplate now, superseding after66k deferral. Original prepared cohorts/results remain immutable; fresh training uses55750/66842 restored versions. No unrelated text-overlap restoration.','label_policy':'Reuse byte-identical verified parent labels; compute only delta frozenT5 on CPU. Cache audit before any ADA endpoint request.','max_additional_unique_ADA_texts':290,'original_ADA_approval':str(parent.OUT/'ADA_user_approval_20261211.json')})
def verify():
 r=read(OUT/'preparation_registration.json');_,m=parent.verify()
 for p,h in {**r['sources'],**r['inputs']}.items():assert sha(ROOT/p)==h,p
 assert sha(OUT/'effective_cohort_manifest.json')==r['effective_cohort_manifest_sha256'];assert sha(OUT/'restoration_manifest.json')==r['restoration_manifest_sha256'] and sha(parent.OUT/'preparation_registration.json')==r['parent_preparation_registration_sha256']
 for n,h in r['parent_training_registrations'].items():assert sha(parent.OUT/f'scale_{n}/training_registration.json')==h
 assert hashlib.sha256(audit_source().encode()).hexdigest()==r['audit_source_sha256'];return r,m

def obligations():
 paths=[ROOT/'campaign-status/new_contenders_full_report_20261211/contribution_state.json',ROOT/'campaign-status/t5_scaling_44k_20261208/training_state.json',ROOT/'campaign-status/t5_scaling_20261207/training_state.json']
 return sum(read(p).get('outstanding_bytes',0) for p in paths if p.exists())
def phase(name,**kw):
 save(OUT/'preparation_phase.json',{'utc':dt.datetime.now(dt.timezone.utc).isoformat(),'phase':name,**kw});print(name,json.dumps(kw),flush=True)
def audit():
 verify();namespace={**vars(old),'OUT':OUT,'ASSET':ASSET,'COHORT':OUT,'verify':verify,'rows':rows,'phase':phase};exec(compile(audit_source(),'<restored-native-source-clock-audit>','exec'),namespace);namespace['audit']()
def delta_rows():return [json.loads(x) for x in gzip.decompress((OUT/'restored_boilerplate_training.jsonl.gz').read_bytes()).decode().splitlines()]
def validate_cache(folder):
 ready=read(folder/'READY.json')
 for p,h in ready['files'].items():assert sha(folder/p)==h,p
 return ready

def teacher():
 import numpy as np,torch
 from transformers import AutoTokenizer,T5EncoderModel
 from brainncm.ada8_t5seq12_temp16_20261205 import token_sequence_targets
 verify();assert read(ASSET/'data_audit.json')['status'].startswith('PASSED_');texts=sorted({r['exact_text'] for r in delta_rows()});prior=parent.ASSET/'teacher';validate_cache(prior);lookup={t:i for i,t in enumerate(read(prior/'texts.json'))};base=np.load(prior/'ordered12.npy',mmap_mode='r');dest=ASSET/'teacher_delta';dest.mkdir(exist_ok=False);save(dest/'texts.json',texts);values=np.empty((len(texts),12,512),np.float32);missing=[]
 for i,t in enumerate(texts):
  if t in lookup:values[i]=base[lookup[t]]
  else:missing.append(i)
 release=read(ROOT/'campaign-status/ada_t5_sequence36_20261204/teacher_release.json');assert release['revision']=='df1b051c49625cf57a3d0d8d3863ed4d13564fe4'
 for p,h in release['files'].items():assert sha(TEACHER/p)==h
 torch.set_num_threads(4);tok=AutoTokenizer.from_pretrained(TEACHER,local_files_only=True);model=T5EncoderModel.from_pretrained(TEACHER,local_files_only=True,torch_dtype=torch.float32).eval().requires_grad_(False)
 for start in range(0,len(missing),16):
  ids=missing[start:start+16];x=tok([texts[i] for i in ids],padding=True,truncation=False,return_special_tokens_mask=True,return_tensors='pt');assert x['input_ids'].shape[1]<=512;special=x.pop('special_tokens_mask')
  with torch.inference_mode():values[ids]=token_sequence_targets(model(**x).last_hidden_state,x['attention_mask'],special).numpy()
 assert np.isfinite(values).all();np.save(dest/'ordered12.npy',values);save(dest/'READY.json',{'status':'PASSED_DELTA_FROZEN_T5','new_labels':len(missing),'exact_parent_cached':len(texts)-len(missing),'parent_READY_sha256':sha(prior/'READY.json'),'teacher_release_sha256':sha(ROOT/'campaign-status/ada_t5_sequence36_20261204/teacher_release.json'),'files':{p:sha(dest/p) for p in ['texts.json','ordered12.npy']}});phase('DELTA_T5_READY',new_labels=len(missing))

def ada_cache():
 import numpy as np
 verify();texts=sorted({r['exact_text'] for r in delta_rows()});prior=parent.ASSET/'ada';validate_cache(prior);base=np.load(prior/'values.npy',mmap_mode='r');lookup={t:(base,i) for i,t in enumerate(read(prior/'texts.json'))}
 cache=ROOT/'artifacts/sherlock29k_v1/labels';cr=validate_cache(cache);assert cr['model']=='text-embedding-ada-002' and cr['test_texts_submitted']==0;src=[]
 for role in ['training','development']:
  rr=[json.loads(x) for x in (ROOT/'artifacts/sherlock29k_v1/data'/(role+'_spans.jsonl')).read_text().splitlines()];assert read(cache/(role+'_span_ids.json'))==[r['span_id'] for r in rr];array=np.load(cache/(role+'_ada.npy'),mmap_mode='r');assert array.shape==(len(rr),1536)
  for i,r in enumerate(rr):lookup.setdefault(r['exact_text'],(array,i));src.append((role,r['span_id'],r['exact_text']))
 assert hashlib.sha256(json.dumps(src,ensure_ascii=False).encode()).hexdigest()==cr['source_identity']
 missing=[t for t in texts if t not in lookup];save(OUT/'ADA_missing_texts.json',missing);save(OUT/'ADA_cache_audit.json',{'status':'EXACT_TEXT_CACHE_AUDIT_NO_ENDPOINT_CALLS','unique_restored_texts':len(texts),'exact_cached':len(texts)-len(missing),'missing':len(missing),'missing_texts_sha256':sha(OUT/'ADA_missing_texts.json'),'API_requests':0,'scope':'Restored public training stimulus text only, noMEG/IDs/protected contents'})
 if missing:phase('WAITING_MISSING_ADA_RELEASE',missing=len(missing));return False
 dest=ASSET/'ada_delta';dest.mkdir(exist_ok=False);save(dest/'texts.json',texts);values=np.stack([lookup[t][0][lookup[t][1]] for t in texts]);assert values.shape==(len(texts),1536) and np.isfinite(values).all() and np.allclose(np.linalg.norm(values,axis=1),1,atol=1e-4);np.save(dest/'values.npy',values);save(dest/'READY.json',{'status':'PASSED_GENUINE_CACHED_ADA_DELTA','API_requests':0,'files':{p:sha(dest/p) for p in ['texts.json','values.npy']},'parent_READY_sha256':sha(prior/'READY.json'),'trusted29k_READY_sha256':sha(cache/'READY.json')});return True

def finalize():
 import numpy as np
 from brainncm.strict_content_words import strict_content_tokens
 verify()
 if not (ASSET/'ada_delta/READY.json').exists():return False
 if (OUT/'preparation_complete_55k66k.json').exists():return True
 estimate=sum((n*12*512*4+n*1536*4+16*2**20) for n in SCALES)+256*2**20;free=shutil.disk_usage(ROOT).free;need=34*2**30+obligations()+estimate
 if free<need:phase('WAITING_RESTORED_ASSET_STORAGE',free_bytes=free,required_bytes=need,additional_shortfall_bytes=need-free);return False
 # One new attempt only; partial construction is retained on failure.
 attempt=ASSET/'FINALIZE_STARTED.json';assert not attempt.exists(),'Preserve partial construction, no automatic retry';save(attempt,{'utc':dt.datetime.now(dt.timezone.utc).isoformat(),'estimated_new_bytes':estimate})
 tr=ASSET/'teacher_delta';ar=ASSET/'ada_delta';validate_cache(tr);validate_cache(ar);tmap={t:i for i,t in enumerate(read(tr/'texts.json'))};amap={t:i for i,t in enumerate(read(ar/'texts.json'))};tvalues=np.load(tr/'ordered12.npy',mmap_mode='r');avalues=np.load(ar/'values.npy',mmap_mode='r');delta={r['span_id']:r for r in delta_rows()};auditdata=read(ASSET/'data_audit.json')
 for n in SCALES:
  base=parent.ASSET/f'scale_{BASES[n]}';validate_cache(base);root=ASSET/f'scale_{n}';root.mkdir(exist_ok=False);rr=rows(f'train_{n}.jsonl.gz');oldrows=[json.loads(x) for x in gzip.decompress((base/'train/source_spans.jsonl.gz').read_bytes()).decode().splitlines()];index={r['span_id']:i for i,r in enumerate(oldrows)};p=root/'train';p.mkdir();roles={}
  for name,width,shape,vmap,delta_values in [('embeddings_ada.npy',1536,(),amap,avalues),('contextual_sequence.npy',512,(12,),tmap,tvalues)]:
   original=np.load(base/'train'/name,mmap_mode='r');dest=np.lib.format.open_memmap(p/name,mode='w+',dtype=np.float32,shape=(n,*shape,width));base_ids=[(i,index[r['span_id']]) for i,r in enumerate(rr) if r['span_id'] in index];delta_ids=[i for i,r in enumerate(rr) if r['span_id'] in delta];assert len(base_ids)+len(delta_ids)==n
   for start in range(0,len(base_ids),1024):
    chunk=base_ids[start:start+1024];dest[[i for i,j in chunk]]=original[[j for i,j in chunk]]
   for i in delta_ids:dest[i]=delta_values[vmap[rr[i]['exact_text']]]
   dest.flush()
   for start in range(0,len(base_ids),1024):
    chunk=base_ids[start:start+1024];assert np.array_equal(dest[[i for i,j in chunk]],original[[j for i,j in chunk]])
   assert all(np.array_equal(dest[i],delta_values[vmap[rr[i]['exact_text']]]) for i in delta_ids);del dest
  shutil.copyfile(OUT/'cohorts'/f'train_{n}.jsonl.gz',p/'source_spans.jsonl.gz');np.save(p/'embedding_positions.npy',np.arange(n,dtype=np.int64));np.save(p/'source_indices.npy',np.arange(n,dtype=np.int64));np.savez_compressed(p/'metadata.npz',sentence=np.asarray([r['exact_text'] for r in rr]),group=np.asarray([r['group'] for r in rr]),domain=np.full(n,'sherlock'))
  signal=read(base/'train/signals.json');save(p/'signals.json',{**signal,'rows':[{'domain':'sherlock','group':r['group'],'h5':r['h5'],'start_sample':r['start_sample'],'end_sample':r['end_sample']} for r in rr]})
  v=root/'validation';v.mkdir()
  for source in (base/'validation').iterdir():
   if source.is_file():os.link(source,v/source.name)
  for role,folder in [('training',p),('development',v)]:
   meta=np.load(folder/'metadata.npz',allow_pickle=False);count=len(meta['sentence']);roles[role]={'path':str(folder/'contextual_sequence.npy'),'sha256':sha(folder/'contextual_sequence.npy'),'rows':count,'shape':[count,12,512],'row_ids_path':str(folder/'embedding_positions.npy'),'row_ids_sha256':sha(folder/'embedding_positions.npy'),'base_row_ids_path':str(folder/'embedding_positions.npy'),'base_row_ids_sha256':sha(folder/'embedding_positions.npy'),'original_metadata_sha256':sha(folder/'metadata.npz'),'ordered_group_text_sha256':hashlib.sha256(json.dumps(list(zip(meta['group'].astype(str).tolist(),meta['sentence'].astype(str).tolist())),ensure_ascii=False).encode()).hexdigest()}
  for name in ['capacity4_indices.npy','capacity32_indices.npy','validation_controls.json']:os.link(base/name,root/name)
  np.save(root/'train_indices.npy',np.arange(n,dtype=np.int64));counts=collections.Counter(w for r in rr for w in strict_content_tokens(r['exact_text']));docs=collections.Counter(w for r in rr for w in set(strict_content_tokens(r['exact_text'])));budget=max(1,int(np.median([len(strict_content_tokens(r['exact_text'])) for r in rr])));save(root/'vocabulary.json',{'words':sorted(w for w,c in docs.items() if c>=2),'training_rows':n,'minimum_document_frequency':2,'validation_used':False});save(root/'frequency_prior.json',{'text':' '.join(w for w,c in counts.most_common(budget)),'training_rows':n,'output_budget':budget});save(root/'target_receipt.json',{'status':'PASSED_GENUINE_FROZEN_T5_SEQUENCE_AND_ADA_TARGETS','role':'labels_only',**roles,'teacher_READY_sha256':sha(tr/'READY.json'),'ADA_READY_sha256':sha(ar/'READY.json'),'protected_opened':False});save(root/'audit.json',{**auditdata,'train_rows':n,'validation_rows':1027,'unchanged_parent_label_rows_byte_exact':True,'restored_boilerplate_rows':290,'protected_model_evaluation':False});save(root/'READY.json',{'status':'PASSED','files':{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()},'preparation_registration_sha256':sha(OUT/'preparation_registration.json'),'cleared_cohort_manifest_sha256':sha(OUT/'effective_cohort_manifest.json'),'protected_model_evaluation':False})
 save(OUT/'preparation_complete_55k66k.json',{'status':'PASSED_RESTORED_BOILERPLATE_ASSETS_NOT_TRAINING','training_rows':SCALES,'READY':{str(n):sha(ASSET/f'scale_{n}/READY.json') for n in SCALES},'protected_opened':False,'new_fitted_optimizer_updates':0});phase('RESTORED_ASSETS_READY');return True

def main():
 try:
  register();ASSET.mkdir(exist_ok=False);audit();teacher();cached=ada_cache()
  if cached:finalize()
  save(OUT/'safe_preparation_complete.json',{'status':'CPU_AUDIT_AND_DELTA_T5_DONE','ADA_cache_only_ready':cached,'API_requests':0})
 except BaseException as e:save(OUT/'preparation_failure.json',{'error':repr(e),'automatic_retry':False});raise
if __name__=='__main__':main()
