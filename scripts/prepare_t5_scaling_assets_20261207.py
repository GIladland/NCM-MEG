"""Source-bound CPU-only T5 scaling/pooled-label preparation; never trains models."""
import argparse,collections,csv,datetime,decimal,gzip,hashlib,io,json,math,os,shutil,sys,urllib.request,urllib.error,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
OUT=ROOT/'campaign-status/t5_scaling_20261207';COHORT=OUT/'cleared_cohorts';ASSET=ROOT/'artifacts/t5_scaling_20261207';TEACHER=ROOT/'artifacts/t5_small_df1b051c_sequence_teacher'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp.json');t.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');t.replace(p)
def rows(name):return [json.loads(l) for l in gzip.decompress((COHORT/'cohorts'/name).read_bytes()).decode().splitlines()]
def phase(name,**kw):
 if shutil.disk_usage(ROOT/'artifacts').free<32*2**30:raise MemoryError('Shared32GiBfloor reached during CPU preparation')
 save(OUT/'preparation_phase.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'phase':name,**kw});print(name,json.dumps(kw),flush=True)
def verify():
 reg=read(OUT/'preparation_registration.json')
 for name,h in reg['sources'].items():
  if sha(ROOT/name)!=h:raise ValueError('Preparation source drift: '+name)
 for name,h in reg['inputs'].items():
  if sha(ROOT/name)!=h:raise ValueError('Preparation input drift: '+name)
 import varsity_campaign_20261205 as parent
 m=parent.verify(ROOT/'experiment-manifests/NCM-520.json');assert m['seed']==84 and m['family']=='ADA8_T5SEQ12_TEMP16_CC05_NOAUX'
 return reg,m

def audit():
 import numpy as np,h5py
 from transformers import AutoTokenizer
 from brainncm.recording_identity import training_identities,exclude_held
 reg,m=verify();phase('CANONICAL_AND_TOKENIZER_AUDIT')
 old=Path(m['data_root']);native=read(old/'audit.json');original=read(old/'train/signals.json');devoriginal=read(old/'validation/signals.json');assert original['channel_means']==devoriginal['channel_means'] and original['channel_stds']==devoriginal['channel_stds']
 ids=training_identities(native['training_recording_identities']);nativegroups={r['group'] for r in original['rows']};assert len(nativegroups)==104
 cohorts={n:rows(f'train_{n}.jsonl.gz') for n in [11092,22184,33276]};dev=rows('development_1027.jsonl.gz');assert len(dev)==1027 and {r['group'] for r in dev}=={'0:11:Sherlock1:2','0:3:Sherlock9:1'}
 for n,rr in cohorts.items():
  assert len(rr)==n and {r['group'] for r in rr}==nativegroups and len({r['span_id'] for r in rr})==n
  assert rr==cohorts[33276][:n]
 exclude_held(ids,{r['h5'] for r in dev})
 allowed={str(Path(r['path']).resolve()) for r in native['training_recording_identities']};assert {str(Path(r['h5']).resolve()) for r in cohorts[33276]}==allowed
 events={}
 for row in [*cohorts[33276],*dev]:
  path=row['source_event_path']
  if path not in events:
   assert sha(path)==row['source_event_sha256']
   with Path(path).open(encoding='utf-8-sig') as stream:events[path]={i:r for i,r in enumerate(csv.DictReader(stream,delimiter='\t'),2)}
  ws=[events[path][i] for i in row['original_event_rows']]
  assert all(w['kind']=='word' for w in ws) and ' '.join(w['segment'] for w in ws)==row['exact_text']
  assert [w['wordidx'] for w in ws]==row['original_word_indices']
  start=int((decimal.Decimal(ws[0]['timemeg'])*250).to_integral_value(rounding=decimal.ROUND_CEILING))
  end=int(((decimal.Decimal(ws[-1]['timemeg'])+decimal.Decimal(ws[-1]['duration']))*250).to_integral_value(rounding=decimal.ROUND_CEILING))
  assert row['start_sample']==start and row['speech_end_sample']==end
 header={}
 for r in [*cohorts[33276],*dev]:
  assert r['end_sample']-r['speech_end_sample']==125 and r['response_tail_samples']==125 and r['sample_frequency']==250 and 0<=r['start_sample']<r['end_sample'] and r['end_sample']-r['start_sample']<=2500
  if r['h5'] not in header:
   with h5py.File(r['h5'],'r') as f:header[r['h5']]=list(f['data'].shape)
   if header[r['h5']][0]!=306:raise ValueError('Wrong native channels')
  assert r['end_sample']<=header[r['h5']][1]
 gpt=AutoTokenizer.from_pretrained(ROOT/'artifacts/xsum/gpt2',local_files_only=True,trust_remote_code=False);teacher=AutoTokenizer.from_pretrained(TEACHER,local_files_only=True,trust_remote_code=False)
 texts=[r['exact_text'] for r in [*cohorts[33276],*dev]];bad=[];gmax=tmax=0
 for start in range(0,len(texts),256):
  batch=texts[start:start+256];gs=gpt(batch,add_special_tokens=False,truncation=False,return_attention_mask=False)['input_ids'];ts=teacher(batch,truncation=False,return_attention_mask=False)['input_ids']
  for j,(g,t) in enumerate(zip(gs,ts)):
   gmax=max(gmax,len(g)+1);tmax=max(tmax,len(t))
   if len(g)+1>48 or len(t)>512:bad.append(start+j)
 if bad:
  save(OUT/'tokenizer_ineligible_selected_rows.json',{'indices':bad,'selected_rows':len(texts)});raise ValueError('Overlength selected row; rebuild all cohorts, never truncate/drop silently')
 ASSET.mkdir(exist_ok=True)
 result={'status':'PASSED_CANONICAL_TRAIN_ONLY_NORMALIZER_HEADERS_AND_ALL_ROW_TOKENIZERS','original_native_manifest_sha256':sha(ROOT/'experiment-manifests/NCM-520.json'),'original_READY_sha256':sha(old/'READY.json'),'original_audit_sha256':sha(old/'audit.json'),'training_recording_identities':native['training_recording_identities'],'training_recordings':104,'development_recordings':2,'channel_means':original['channel_means'],'channel_stds':original['channel_stds'],'normalizer':'Exact existing clean104-training-recording moments; canonical ancestors rechecked; fixed across scales','clean_normalizer_reused':True,'contaminated_or_unknown_normalizer_reused':False,'normalization_includes_development':False,'cohort_manifest_sha256':sha(COHORT/'effective_cohort_manifest.json'),'headers':header,'GPT2_max_with_EOS':gmax,'T5_encoder_max_tokens':tmax,'rows_checked':len(texts),'protected_signal_arrays_read':False,'signal_values_read':False,'no_truncation':True,'source_event_text_word_indices_and_sample_clock_exact':True}
 save(ASSET/'data_audit.json',result);phase('DATA_AUDIT_PASSED',rows=len(texts),GPT2_max=gmax,T5_max=tmax)

def teacher_labels():
 import numpy as np,torch
 from transformers import AutoTokenizer,T5EncoderModel
 from brainncm.ada8_t5seq12_temp16_20261205 import token_sequence_targets
 _,m=verify();assert read(ASSET/'data_audit.json')['status'].startswith('PASSED_')
 from brainncm.global_t5_targets_20261207 import global_contextual_target,isometric1536
 release=read(ROOT/'campaign-status/ada_t5_sequence36_20261204/teacher_release.json');assert release['repo']=='google-t5/t5-small' and release['revision']=='df1b051c49625cf57a3d0d8d3863ed4d13564fe4'
 for name,h in release['files'].items():assert sha(TEACHER/name)==h
 native=Path(m['data_root']);extra=[]
 for role in ['train','validation']:
  with np.load(native/role/'metadata.npz',allow_pickle=False) as z:extra.extend(z['sentence'].astype(str).tolist())
 rr=[*rows('train_33276.jsonl.gz'),*rows('development_1027.jsonl.gz')];texts=sorted({*[r['exact_text'] for r in rr],*extra});dest=ASSET/'teacher';dest.mkdir(exist_ok=False)
 save(dest/'texts.json',texts);torch.set_num_threads(4);tokenizer=AutoTokenizer.from_pretrained(TEACHER,local_files_only=True,trust_remote_code=False);model=T5EncoderModel.from_pretrained(TEACHER,local_files_only=True,torch_dtype=torch.float32).eval().requires_grad_(False)
 seq=np.lib.format.open_memmap(dest/'ordered12.npy',mode='w+',dtype=np.float32,shape=(len(texts),12,512));global_=np.lib.format.open_memmap(dest/'global512.npy',mode='w+',dtype=np.float32,shape=(len(texts),512))
 for start in range(0,len(texts),16):
  x=tokenizer(texts[start:start+16],padding=True,truncation=False,return_special_tokens_mask=True,return_tensors='pt');assert x['input_ids'].shape[1]<=512;special=x.pop('special_tokens_mask');keep=x['attention_mask'].bool()&~special.bool();assert keep.any(1).all()
  with torch.inference_mode():
   h=model(**x).last_hidden_state;ordered=token_sequence_targets(h,x['attention_mask'],special);pooled=global_contextual_target(h,x['attention_mask'],special)
  seq[start:start+len(pooled)]=ordered.numpy();global_[start:start+len(pooled)]=pooled.numpy();seq.flush();global_.flush()
  if start%512==0:phase('FROZEN_T5_LABELS',completed=start+len(pooled),total=len(texts))
 del seq,global_,model
 save(dest/'READY.json',{'status':'PASSED_FROZEN_T5_SEQUENCE_AND_GLOBAL_MEAN_LABELS','teacher_release_sha256':sha(ROOT/'campaign-status/ada_t5_sequence36_20261204/teacher_release.json'),'files':{n:sha(dest/n) for n in ['texts.json','ordered12.npy','global512.npy']},'rows':len(texts),'special_and_padding_excluded':True,'global_pooling':'Mean all non-special contextual token states thenL2; not mean of normalized ordered slots','model_fit_updates':0,'protected_texts_read':False,'label_role_only':True})
 # Fixed isometric embedding keeps every MEG predictor/bridge parameter identical
 # to paired NCM520. It preserves all inner products and adds no teacher information.
 values=np.load(dest/'global512.npy',mmap_mode='r');lookup={s:i for i,s in enumerate(texts)};pooled_root=ASSET/'pooled_native';pooled_root.mkdir(exist_ok=False);files={}
 for role in ['train','validation']:
  with np.load(native/role/'metadata.npz',allow_pickle=False) as z:ordered_texts=z['sentence'].astype(str).tolist()
  a=np.asarray(values[[lookup[s] for s in ordered_texts]],dtype=np.float32);lifted=isometric1536(a);assert np.allclose(np.linalg.norm(lifted,axis=1),1.,atol=1e-5);np.save(pooled_root/(role+'_global_t5_1536.npy'),lifted);files[role]={'path':str(pooled_root/(role+'_global_t5_1536.npy')),'sha256':sha(pooled_root/(role+'_global_t5_1536.npy')),'rows':len(a),'original_metadata_sha256':sha(native/role/'metadata.npz')}
 save(pooled_root/'READY.json',{'status':'PASSED_GLOBAL_T5_PRIMARY_LABELS_ONLY','files':files,'intrinsic_teacher_width':512,'model_primary_width':1536,'fixed_lift':'concat(v,v,v)/sqrt(3), norm/inner-product preserving; no fitted projection or added information','normalizer_or_MEG_inputs_changed':False,'original_native_READY_sha256':sha(native/'READY.json'),'teacher_READY_sha256':sha(dest/'READY.json')});phase('T5_TARGETS_READY',unique_texts=len(texts))

def ada_labels():
 import numpy as np
 verify();assert read(ASSET/'data_audit.json')['status'].startswith('PASSED_');rr=[*rows('train_33276.jsonl.gz'),*rows('development_1027.jsonl.gz')];texts=sorted({r['exact_text'] for r in rr});dest=ASSET/'ada';dest.mkdir(exist_ok=False);save(dest/'texts.json',texts)
 values=np.lib.format.open_memmap(dest/'values.npy',mode='w+',dtype=np.float32,shape=(len(texts),1536));cache=ROOT/'artifacts/sherlock29k_v1/labels';ready=read(cache/'READY.json');assert ready['status']=='PASSED' and ready['model']=='text-embedding-ada-002' and ready['test_texts_submitted']==0
 for name,h in ready['files'].items():assert sha(cache/name)==h
 reg=read(OUT/'preparation_registration.json');assert ready.get('full_local_label_registry_sha256')==reg['trusted_ADA_cache_full_local_registry_sha256']
 source_rows=[];oldtexts=[];oldvalues=[]
 for role in ['training','development']:
  rr=[json.loads(line) for line in (ROOT/'artifacts/sherlock29k_v1/data'/(role+'_spans.jsonl')).open()];ids=read(cache/(role+'_span_ids.json'));assert ids==[r['span_id'] for r in rr]
  a=np.load(cache/(role+'_ada.npy'),mmap_mode='r');assert a.shape==(len(rr),1536)
  oldtexts.extend(r['exact_text'] for r in rr);oldvalues.extend(a);source_rows.extend((role,r['span_id'],r['exact_text']) for r in rr)
 assert hashlib.sha256(json.dumps(source_rows,ensure_ascii=False).encode()).hexdigest()==ready['source_identity']
 old=np.asarray(oldvalues,dtype=np.float32);index={}
 for i,s in enumerate(oldtexts):
  if s in index:assert np.array_equal(old[index[s]],old[i])
  else:index[s]=i
 missing=[];reused=0
 for i,s in enumerate(texts):
  if s in index:values[i]=old[index[s]];reused+=1
  else:missing.append(i)
 key=os.environ.get('OPENAI_API_KEY') or Path(read(OUT/'preparation_registration.json')['credential_file']).read_text().strip();assert key
 for start in range(0,len(missing),192):
  ids=missing[start:start+192];payload=json.dumps({'model':'text-embedding-ada-002','input':[texts[i] for i in ids],'encoding_format':'float'}).encode()
  for attempt in range(6):
   try:
    req=urllib.request.Request('https://api.openai.com/v1/embeddings',data=payload,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(req,timeout=120) as f:body=json.load(f)
    a=np.asarray([v['embedding'] for v in sorted(body['data'],key=lambda v:v['index'])],dtype=np.float32);assert a.shape==(len(ids),1536) and np.isfinite(a).all();a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12);break
   except urllib.error.HTTPError as exc:
    if exc.code not in [429,500,502,503,504] or attempt==5:raise RuntimeError('ADA endpoint failed HTTP'+str(exc.code)) from None
    time.sleep(min(30,2**attempt))
   except (TimeoutError,urllib.error.URLError):
    if attempt==5:raise RuntimeError('ADA transport failed; preserve partial label production') from None
    time.sleep(min(30,2**attempt))
  values[ids]=a;values.flush();phase('ADA_LABELS',new_completed=start+len(ids),new_total=len(missing),trusted_cached=reused)
 assert np.isfinite(values).all() and np.allclose(np.linalg.norm(values,axis=1),1.,atol=1e-4)
 del key,values
 save(dest/'READY.json',{'status':'PASSED_GENUINE_ADA_LABELS_ONLY','model':'text-embedding-ada-002','files':{n:sha(dest/n) for n in ['texts.json','values.npy']},'trusted_cache_READY_sha256':sha(cache/'READY.json'),'trusted_cache_reused':reused,'new_endpoint_labels':len(missing),'new_protected_texts_submitted':0,'MEG_or_participant_metadata_submitted':False,'roles':['training','development'],'labels_only':True})

def finalize():
 import numpy as np
 from brainncm.strict_content_words import strict_content_tokens
 from prepare_principled_assets import controls
 verify();audit=read(ASSET/'data_audit.json');tr=ASSET/'teacher';ar=ASSET/'ada';tready=read(tr/'READY.json');aready=read(ar/'READY.json')
 for base,ready in [(tr,tready),(ar,aready)]:
  for name,h in ready['files'].items():assert sha(base/name)==h
 tmap={s:i for i,s in enumerate(read(tr/'texts.json'))};amap={s:i for i,s in enumerate(read(ar/'texts.json'))};seq=np.load(tr/'ordered12.npy',mmap_mode='r');ada=np.load(ar/'values.npy',mmap_mode='r');dev=rows('development_1027.jsonl.gz')
 for n in [11092,22184,33276]:
  root=ASSET/f'scale_{n}';root.mkdir(exist_ok=False);train=rows(f'train_{n}.jsonl.gz')
  roles={}
  for role,rr in [('train',train),('validation',dev)]:
   p=root/role;p.mkdir();shutil.copyfile(COHORT/'cohorts'/(f'train_{n}.jsonl.gz' if role=='train' else 'development_1027.jsonl.gz'),p/'source_spans.jsonl.gz');np.save(p/'embedding_positions.npy',np.arange(len(rr),dtype=np.int64));np.save(p/'source_indices.npy',np.arange(len(rr),dtype=np.int64));np.save(p/'embeddings_ada.npy',np.asarray(ada[[amap[r['exact_text']] for r in rr]],dtype=np.float32));np.save(p/'contextual_sequence.npy',np.asarray(seq[[tmap[r['exact_text']] for r in rr]],dtype=np.float32));np.savez_compressed(p/'metadata.npz',sentence=np.asarray([r['exact_text'] for r in rr]),group=np.asarray([r['group'] for r in rr]),domain=np.full(len(rr),'sherlock'))
   save(p/'signals.json',{'rows':[{'domain':'sherlock','group':r['group'],'h5':r['h5'],'start_sample':r['start_sample'],'end_sample':r['end_sample']} for r in rr],'channel_means':audit['channel_means'],'channel_stds':audit['channel_stds'],'sample_frequency':250,'padded_samples':2500,'response_tail_samples':125,'normalization':'Exact clean NCM261 full104training-recording moments, fixed across scales; no held statistics'})
   roles['training' if role=='train' else 'development']={'path':str(p/'contextual_sequence.npy'),'sha256':sha(p/'contextual_sequence.npy'),'rows':len(rr),'shape':[len(rr),12,512],'row_ids_path':str(p/'embedding_positions.npy'),'row_ids_sha256':sha(p/'embedding_positions.npy'),'base_row_ids_path':str(p/'embedding_positions.npy'),'base_row_ids_sha256':sha(p/'embedding_positions.npy'),'original_metadata_sha256':sha(p/'metadata.npz'),'ordered_group_text_sha256':hashlib.sha256(json.dumps([(r['group'],r['exact_text']) for r in rr],ensure_ascii=False).encode()).hexdigest()}
  by=collections.defaultdict(list)
  for i,r in enumerate(train):
   if len(set(strict_content_tokens(r['exact_text'])))>=2:by[r['group']].append(i)
  for g,ii in by.items():ii.sort(key=lambda i:hashlib.sha256(('82:'+train[i]['span_id']).encode()).hexdigest())
  order=sorted(by,key=lambda g:hashlib.sha256(('82:'+g).encode()).hexdigest());probe=[]
  for cursor in range(32):
   for g in order:
    if cursor<len(by[g]) and len(probe)<32:probe.append(by[g][cursor])
   if len(probe)==32:break
  if n==11092:base_probe=list(probe)
  else:probe=list(base_probe)
  assert len(probe)==32 and max(probe)<11092
  for name,ids in [('train',list(range(n))),('capacity4',probe[:4]),('capacity32',probe)]:np.save(root/(name+'_indices.npy'),np.asarray(ids,dtype=np.int64))
  counts=collections.Counter(w for r in train for w in strict_content_tokens(r['exact_text']));docs=collections.Counter(w for r in train for w in set(strict_content_tokens(r['exact_text'])));budget=max(1,int(np.median([len(strict_content_tokens(r['exact_text'])) for r in train])));save(root/'vocabulary.json',{'words':sorted(w for w,c in docs.items() if c>=2),'training_rows':n,'minimum_document_frequency':2,'validation_used':False});save(root/'frequency_prior.json',{'text':' '.join(w for w,c in counts.most_common(budget)),'training_rows':n,'output_budget':budget});save(root/'validation_controls.json',controls([{'group':r['group'],'start_sample':r['start_sample'],'end_sample':r['end_sample']} for r in dev]));save(root/'target_receipt.json',{'status':'PASSED_GENUINE_FROZEN_T5_SEQUENCE_AND_ADA_TARGETS','role':'labels_only',**roles,'teacher_READY_sha256':sha(tr/'READY.json'),'ADA_READY_sha256':sha(ar/'READY.json'),'protected_opened':False});save(root/'audit.json',{**audit,'train_rows':n,'validation_rows':1027,'development_sample_values_read':False,'metadata_and_label_preparation_only':True})
  files={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()};save(root/'READY.json',{'status':'PASSED','files':files,'preparation_registration_sha256':sha(OUT/'preparation_registration.json'),'cleared_cohort_manifest_sha256':sha(COHORT/'effective_cohort_manifest.json'),'protected_model_evaluation':False})
  phase('SCALE_ASSET_READY',training_rows=n,development_rows=1027)
 save(OUT/'preparation_complete.json',{'status':'ALL3_SCALING_ASSETS_AND_POOLED_NATIVE_LABELS_READY_NOT_TRAINING','scales':[11092,22184,33276],'development_rows':1027,'new_model_fitting':False,'protected_model_evaluation':False});phase('PREPARATION_COMPLETED')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['audit','teacher','ada','finalize','all']);a=p.parse_args()
 if a.action=='all':
  for fn in [audit,teacher_labels,ada_labels,finalize]:fn()
 else:{'audit':audit,'teacher':teacher_labels,'ada':ada_labels,'finalize':finalize}[a.action]()
