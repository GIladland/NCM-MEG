#!/usr/bin/env python3
"""Frozen saved-text semantic scoring; zero MEG/model generation or fitting."""
import argparse,copy,datetime,hashlib,json,os,sys
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',MPLCONFIGDIR='/private/tmp/brainncm491-semantics-mpl',XDG_CACHE_HOME='/private/tmp/brainncm491-semantics-cache')
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
OUT=ROOT/'campaign-status/ncm513_e40_semantics_20261205'
BASE=ROOT/'campaign-status/ada_qwen491_e39_report_20261204/source'
MAN=ROOT/'experiment-manifests/ncm513_e40_semantics_20261205.json'
MODEL='beec70bdb82ba56c89a027ce7f4be007ff322d489125f48a75f0276710ab34a2'
CONTROLS=['matched','shuffled','circular','duration_matched','absent','mean_prediction','frequency_prior']
EXTRA='Qwen_route_shuffled'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);t=p.with_suffix('.tmp.json');t.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');t.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def panels():
 p=read(ROOT/'campaign-status/ncm513_e40_fast_review_20261205/snapshot/artifacts/NCM-513/validation278_native_epoch_040.json')
 assert (p['epoch'],p['update'],p['rows'],p['model_state_sha256'])==(40,55480,278,MODEL)
 assert set(p['outputs'])==set(CONTROLS)
 assert p['manifest_sha256']==sha(ROOT/'experiment-manifests/NCM-513.json')
 return p,{c:p['outputs'][c] for c in CONTROLS}

def register():
 OUT.mkdir(exist_ok=True)
 p,outputs=panels();old=read(ROOT/'experiment-manifests/ada_qwen491_e39_semantics_20261204.json')
 paths=[ROOT/'campaign-status/ncm513_e40_fast_review_20261205/snapshot/artifacts/NCM-513/validation278_native_epoch_040.json',ROOT/'experiment-manifests/NCM-513.json',ROOT/'campaign-status/o768_e38_t5e32_semantics_20261120/row_scores.json',ROOT/'campaign-status/o768_p05_e38_t5e32_20261120/O768_e38_frozen_panel.json']
 sources=[Path(__file__),ROOT/'brainncm/content_words_relational_v2.py']
 for metric,key in [('sbert','model_snapshot'),('bertscore','snapshot')]:
  for f,d in old['metrics'][metric]['asset_sha256'].items():assert sha(Path(old['metrics'][metric][key])/f)==d
 m={'status':'REGISTERED_BEFORE_FROZEN_SAVED_TEXT_SCORING','utc':now(),'user_authorization':'User asks exact NCM513e40 WER, BERTScore/SBERT uplift and easy sentence-structure measurement.',
 'checkpoint':{'experiment':'NCM-513','epoch':40,'update':55480,'model_state_sha256':MODEL,'panel_sha256':sha(paths[0])},
 'fixed_inputs':{str(f.relative_to(ROOT)):sha(f) for f in paths},'sources':{str(f.relative_to(ROOT)):sha(f) for f in sources},'metrics':copy.deepcopy(old['metrics']),
 'conditions':list(outputs),'rows':278,'metric_role':'Secondary exploratory exposed-development diagnostics; no selection or gate changes.',
 'reference_use':'Scoring only, never generation input; no MEG/generation-model weight access.',
 'statistics':copy.deepcopy(old['statistics']),'replay':copy.deepcopy(old['replay']),
 'subgroups':['All278 rows','Matched content-v2 zero-hit rows, fixed identically across controls; outcome-informed descriptive subgroup'],
 'new_generations':0,'optimizer_updates':0,'protected_opened':False,'external_text_API_calls':0,'resources':{'local_CPU_threads':4,'GPU_jobs':0,'network':'OFFLINE'}}
 with MAN.open('x') as f:json.dump(m,f,indent=2,sort_keys=True);f.write('\n')
 print('REGISTERED',MAN,flush=True)

def run():
 import numpy as np,torch,transformers,bert_score
 from transformers import AutoModel,AutoTokenizer
 from bert_score import BERTScorer
 from brainncm.content_words_relational_v2 import content_overlap_metrics
 m=read(MAN)
 for rel,d in {**m['sources'],**m['fixed_inputs']}.items():assert sha(ROOT/rel)==d,rel
 for metric,key in [('sbert','model_snapshot'),('bertscore','snapshot')]:
  for f,d in m['metrics'][metric]['asset_sha256'].items():assert sha(Path(m['metrics'][metric][key])/f)==d
 p,outputs=panels();torch.set_num_threads(4);torch.manual_seed(82)
 def phase(s,**kw):save(OUT/'phase.json',{'phase':s,'utc':now(),**kw});print(s,json.dumps(kw),flush=True)
 phase('LOADING_HASH_PINNED_SBERT')
 tokenizer=AutoTokenizer.from_pretrained(m['metrics']['sbert']['model_snapshot'],local_files_only=True)
 model=AutoModel.from_pretrained(m['metrics']['sbert']['model_snapshot'],local_files_only=True).eval().requires_grad_(False)
 def embed(texts,batch=32):
  chunks=[]
  with torch.inference_mode():
   for start in range(0,len(texts),batch):
    enc=tokenizer(texts[start:start+batch],padding=True,truncation=False,return_tensors='pt');assert enc['input_ids'].shape[1]<=256
    h=model(**enc).last_hidden_state;mask=enc['attention_mask'].unsqueeze(-1).to(h.dtype)
    chunks.append(torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1),p=2,dim=1).cpu().numpy())
  return np.concatenate(chunks).astype(np.float64)
 old=read(ROOT/'campaign-status/o768_p05_e38_t5e32_20261120/O768_e38_frozen_panel.json');past=read(ROOT/'campaign-status/o768_e38_t5e32_semantics_20261120/row_scores.json');probes=m['replay']['rows'];tol=m['replay']['tolerance']
 v=embed([old['targets'][i] for i in probes]+[old['outputs']['matched'][i] for i in probes],8)
 fresh=(v[:4]*v[4:]).sum(1);minierror=float(np.max(np.abs(fresh-np.asarray(past['sbert']['O768_e38']['matched'])[probes])))
 save(OUT/'SBERT_replay.json',{'max_error':minierror,'tolerance':tol,'passed':minierror<=tol});assert minierror<=tol,'SBERT_REPLAY_FAILED'
 strings=list(dict.fromkeys([*p['targets'],*[s for texts in outputs.values() for s in texts]]));vs=embed(strings);lookup={s:i for i,s in enumerate(strings)};refs=vs[[lookup[s] for s in p['targets']]]
 vectors={c:vs[[lookup[s] for s in texts]] for c,texts in outputs.items()};scores={'sbert':{c:(v*refs).sum(1).tolist() for c,v in vectors.items()}}
 overlap=content_overlap_metrics(outputs['matched'],p['targets'])['per_sample'];nohit=[i for i,v in enumerate(overlap) if not v['overlap_counts']];assert len(nohit)==257
 def ci(d):
  d=np.asarray(d,dtype=np.float64);rng=np.random.default_rng(82);means=[]
  for _ in range(20):means.extend(d[rng.integers(len(d),size=(1000,len(d)))].mean(1))
  return np.quantile(means,[.025,.975]).tolist()
 def summarise(arr,ids):
  arrays={c:np.asarray(v,dtype=np.float64)[ids] for c,v in arr.items()};a=arrays['matched'];eligible=[c for c in CONTROLS if c not in ['matched','frequency_prior']];strongest=max(eligible,key=lambda c:float(arrays[c].mean()))
  return {'rows':len(ids),'all_conditions':{c:float(v.mean()) for c,v in arrays.items()},'matched_minus_condition':{c:{'uplift':float((a-v).mean()),'paired_row_CI95':ci(a-v)} for c,v in arrays.items() if c!='matched'},'strongest_capability_control':strongest,'strongest_control_margin':float((a-arrays[strongest]).mean())}
 def summarize_all(arr):
  return {'all_rows':summarise(arr,list(range(278))),'zero_content_v2_hits':summarise(arr,nohit),'by_recording':{g:{'all_rows':summarise(arr,[i for i,x in enumerate(p['groups']) if x==g]),'zero_content_v2_hits':summarise(arr,[i for i,x in enumerate(p['groups']) if x==g and i in nohit])} for g in sorted(set(p['groups']))}}
 assignment={}
 for scope,ids in [('all_rows',list(range(278))),('zero_content_v2_hits',nohit)]:
  assignment[scope]={}
  for c,v in vectors.items():
   observed=float(np.asarray(scores['sbert'][c])[ids].mean());expected=0.;by={}
   for g in sorted(set(p['groups'])):
    ix=[i for i in ids if p['groups'][i]==g];e=float((v[ix]@refs[ix].T).sum())/len(ix)/len(ix);o=float(np.asarray(scores['sbert'][c])[ix].mean());expected+=e*len(ix)/len(ids);by[g]={'rows':len(ix),'observed':o,'expected_random_pairing':e,'alignment_surplus':o-e}
   assignment[scope][c]={'observed':observed,'expected_random_pairing':expected,'alignment_surplus':observed-expected,'by_recording':by}
 sbert=summarize_all(scores['sbert']);save(OUT/'sbert_result.json',{'summary':sbert,'random_assignment':assignment,'rows':scores['sbert'],'nohit_rows':nohit});phase('SBERT_COMPLETED',matched=sbert['all_rows']['all_conditions']['matched'],shuffled=sbert['all_rows']['all_conditions']['shuffled'],uplift=sbert['all_rows']['matched_minus_condition']['shuffled']['uplift'])
 del model,vs,vectors
 import gc;gc.collect()
 phase('LOADING_HASH_PINNED_BERTSCORE')
 bert=BERTScorer(model_type=m['metrics']['bertscore']['snapshot'],num_layers=17,idf=False,lang='en',rescale_with_baseline=False,device='cpu',batch_size=16,nthreads=4);bert._model.requires_grad_(False)
 assert not bert._model.training
 maxlen=max(len(bert._tokenizer.encode(s,add_special_tokens=True)) for s in strings);assert maxlen<=bert._tokenizer.model_max_length
 fresh=bert.score([old['outputs']['matched'][i] for i in probes],[old['targets'][i] for i in probes],batch_size=4)[2].numpy();berterror=float(np.max(np.abs(fresh-np.asarray(past['bertscore']['O768_e38']['matched'])[probes])))
 save(OUT/'BERTScore_replay.json',{'max_error':berterror,'tolerance':tol,'passed':berterror<=tol});assert berterror<=tol,'BERTSCORE_REPLAY_FAILED'
 pairs=list(dict.fromkeys((s,r) for texts in outputs.values() for s,r in zip(texts,p['targets'])));raw=[]
 for start in range(0,len(pairs),128):
  batch=pairs[start:start+128];raw.append(np.stack([v.numpy() for v in bert.score([s for s,r in batch],[r for s,r in batch],batch_size=16)],axis=1).astype(np.float64));phase('BERTSCORE_SCORING',completed=min(start+128,len(pairs)),total=len(pairs))
 raw=np.concatenate(raw);assert np.isfinite(raw).all();index={v:i for i,v in enumerate(pairs)}
 scores['bertscore']={};pr={}
 for c,texts in outputs.items():
  values=raw[[index[s,r] for s,r in zip(texts,p['targets'])]];scores['bertscore'][c]=values[:,2].tolist();pr[c]={'P':float(values[:,0].mean()),'R':float(values[:,1].mean()),'F1':float(values[:,2].mean())}
 for metric,arr in scores.items():assert all(len(v)==278 and np.isfinite(v).all() for v in arr.values())
 save(OUT/'row_scores.json',scores)
 result={'status':'COMPLETED_EXACT513_E40_FROZEN_SEMANTIC_SCORING','utc':now(),'manifest_sha256':sha(MAN),'checkpoint':m['checkpoint'],'metrics':{'sbert':sbert,'bertscore':summarize_all(scores['bertscore'])},'BERTScore_PRF1':pr,'SBERT_random_assignment':assignment,'zero_content_v2_rows':nohit,'scorer_replay':{'SBERT_max_error':minierror,'BERTScore_max_error':berterror,'tolerance':tol},'environment':{'python':sys.executable,'numpy':np.__version__,'torch':torch.__version__,'transformers':transformers.__version__,'bert_score':bert_score.__version__,'BERTScore_hash':bert.hash,'no_truncation':True,'BERTScore_max_tokens':maxlen},'new_generations':0,'optimizer_updates':0,'protected_opened':False,'external_text_API_calls':0}
 save(OUT/'result.json',result);phase('COMPLETED',result_sha256=sha(OUT/'result.json'))
 print(json.dumps(result['metrics'],indent=2),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['register','run']);a=p.parse_args();register() if a.action=='register' else run()
