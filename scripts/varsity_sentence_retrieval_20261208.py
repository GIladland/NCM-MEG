"""Frozen saved-generation SBERT retrieval, nine preselected varsity checkpoints.

No new generation/fitting/MEG arrays/GPU/protected data. Binary relevance from
original source pairing, within-recording full candidate banks, exact tie means.
"""
import collections,csv,datetime as dt,gzip,hashlib,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
OUT=ROOT/'campaign-status/varsity_sentence_retrieval_20261208';REG=OUT/'registration.json'
CONDITIONS=['matched','shuffled','circular','duration_matched','absent','mean_prediction','frequency_prior']
METRICS=['ndcg10','recall1','recall5','recall10','mrr','percentile']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n');t.replace(p)
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def rank_rewards(scores):
 """Per-candidate expected rewards under uniform ordering inside exact ties."""
 import numpy as np
 scores=np.asarray(scores,dtype=float);assert scores.ndim==1 and len(scores)>1 and np.isfinite(scores).all()
 n=len(scores);order=np.argsort(-scores,kind='stable');out=np.zeros((n,len(METRICS)));start=0
 while start<n:
  end=start+1
  while end<n and scores[order[end]]==scores[order[start]]:end+=1
  ranks=np.arange(start+1,end+1,dtype=float)
  reward=[np.where(ranks<=10,1/np.log2(ranks+1),0).mean(),(ranks<=1).mean(),(ranks<=5).mean(),(ranks<=10).mean(),(1/ranks).mean(),100*(n-ranks.mean())/(n-1)]
  out[order[start:end]]=reward;start=end
 return out

def prepare():
 if OUT.exists():assert not REG.exists() and not (OUT/'attempt.json').exists()
 OUT.mkdir(exist_ok=True)
 bundlepath=ROOT/'campaign-status/varsity_auto_selection_20261206/inputs_complete.json.gz';decisionpath=bundlepath.parent/'decision.json'
 b=json.loads(gzip.decompress(bundlepath.read_bytes()));d=read(decisionpath);assert hashlib.sha256(gzip.decompress(bundlepath.read_bytes())).hexdigest()==d['input_bundle_sha256']
 original=read(ROOT/'campaign-status/ncm513_e40_fast_review_20261205/snapshot/artifacts/NCM-513/validation278_native_epoch_040.json')
 selected=[]
 for item in b['cells']:
  c=item['cell'];e=d['recipes'][c['recipe']]['best_matched_lexical_epoch_by_seed'][str(c['seed'])]['epoch'];p=item['panels'][str(e)]
  assert p['targets']==original['targets'] and p['groups']==original['groups'] and p['rows']==278
  assert p['epoch']==e and p['manifest_sha256']==c['manifest_sha256']
  assert max(item['panels'].values(),key=lambda p:p['strict_f1']['matched'])['strict_f1']['matched']==p['strict_f1']['matched']
  key=f'{c["experiment_id"]}_s{c["seed"]}_e{e:02d}';dest=OUT/key;dest.mkdir();save(dest/'panel.json',p)
  selected.append({'key':key,'experiment':c['experiment_id'],'recipe':c['recipe'],'seed':c['seed'],'epoch':e,'update':p['update'],'model_state_sha256':p['model_state_sha256'],'manifest_sha256':p['manifest_sha256'],'panel_sha256':sha(dest/'panel.json')})
 assert len(selected)==9 and {x['seed'] for x in selected}=={84,85,86}
 assets=read(ROOT/'experiment-manifests/ncm513_e40_semantics_20261205.json')['metrics']['sbert']
 inputs=[ROOT/'experiment-manifests/ncm513_e40_semantics_20261205.json',bundlepath,decisionpath,ROOT/'campaign-status/o768_p05_e38_t5e32_20261120/O768_e38_frozen_panel.json',ROOT/'campaign-status/o768_e38_t5e32_semantics_20261120/row_scores.json',ROOT/'campaign-status/ncm513_e40_semantics_20261205/row_scores.json',ROOT/'campaign-status/ncm513_e40_fast_review_20261205/snapshot/artifacts/NCM-513/validation278_native_epoch_040.json']
 save(REG,{'utc':now(),'authorization':'User Dec8 authorizes generated-sentence retrieval trial on varsity candidates; SBERT first as proposed.','status':'REGISTERED_BEFORE_RETRIEVAL','selected':selected,'selection':'Previously saved per-run lexical-best epochs, frozen before retrieval; no semantic/retrieval checkpoint search. Descriptive9-run comparison, not a new registered recipe winner.','sources':{'scripts/varsity_sentence_retrieval_20261208.py':sha(__file__),'tests/test_varsity_sentence_retrieval_20261208.py':sha(ROOT/'tests/test_varsity_sentence_retrieval_20261208.py')},'inputs':{str(p.relative_to(ROOT)):sha(p) for p in inputs},'sbert':assets,'conditions':CONDITIONS,'candidate_banks':{g:original['groups'].count(g) for g in sorted(set(original['groups']))},'relevance':'Original paired reference1, allother same-recording references0; references used only in offline evaluation.','tie_policy':'Mean reward over exact tied positions; no source-order tie break','metrics':METRICS,'probes':{'four_rows':read(ROOT/'experiment-manifests/ncm513_e40_semantics_20261205.json')['replay']['rows'],'tolerance':2e-6,'prior_full_e40_all7_diagonal_required':True},'bootstrap':{'paired_row_samples':20000,'seed':82,'role':'Descriptive:2correlated exposed recordings and posthoc lexical selection; not independent inference'},'pairing_null':{'within_recording_permutations':10000,'seed':82,'role':'Conditional pairing-null distribution, not independent neural attribution or calibrated timing removal'},'new_generation':False,'GPU_jobs':0,'CPU_threads':4,'offline':True,'no_automatic_retry':True})

def run():
 import numpy as np,torch
 from transformers import AutoModel,AutoTokenizer
 r=read(REG)
 if (OUT/'attempt.json').exists():raise FileExistsError('No automatic scientific retry')
 for rel,h in {**r['sources'],**r['inputs']}.items():assert sha(ROOT/rel)==h,rel
 for s in r['selected']:assert sha(OUT/s['key']/'panel.json')==s['panel_sha256']
 for rel,h in r['sbert']['asset_sha256'].items():assert sha(Path(r['sbert']['model_snapshot'])/rel)==h,rel
 save(OUT/'attempt.json',{'utc':now(),'registration_sha256':sha(REG),'CPU_threads':4,'network':'OFFLINE'})
 torch.set_num_threads(4);torch.manual_seed(82)
 tokenizer=AutoTokenizer.from_pretrained(r['sbert']['model_snapshot'],local_files_only=True);model=AutoModel.from_pretrained(r['sbert']['model_snapshot'],local_files_only=True).eval().requires_grad_(False)
 def embed(texts,batch=32):
  parts=[]
  with torch.inference_mode():
   for start in range(0,len(texts),batch):
    enc=tokenizer(texts[start:start+batch],padding=True,truncation=False,return_tensors='pt');assert enc['input_ids'].shape[1]<=256
    h=model(**enc).last_hidden_state;mask=enc['attention_mask'].unsqueeze(-1).to(h.dtype);parts.append(torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1),p=2,dim=1).cpu().numpy())
  return np.concatenate(parts).astype(np.float64)
 old=read(ROOT/'campaign-status/o768_p05_e38_t5e32_20261120/O768_e38_frozen_panel.json');past=read(ROOT/'campaign-status/o768_e38_t5e32_semantics_20261120/row_scores.json');probes=[0,1,130,193]
 # Match the original registered probe rows, not this report's chosen examples.
 original_manifest=read(ROOT/'experiment-manifests/ncm513_e40_semantics_20261205.json');probes=original_manifest['replay']['rows'];tol=2e-6
 v=embed([old['targets'][i] for i in probes]+[old['outputs']['matched'][i] for i in probes],8);fresh=(v[:4]*v[4:]).sum(1);error=float(np.max(np.abs(fresh-np.asarray(past['sbert']['O768_e38']['matched'])[probes])))
 assert error<=tol;save(OUT/'four_row_probe.json',{'status':'PASSED','rows':probes,'max_error':error,'tolerance':tol})
 prior=read(ROOT/'campaign-status/ncm513_e40_fast_review_20261205/snapshot/artifacts/NCM-513/validation278_native_epoch_040.json');saved=read(ROOT/'campaign-status/ncm513_e40_semantics_20261205/row_scores.json')['sbert']
 texts=list(dict.fromkeys([*prior['targets'],*[x for c in CONDITIONS for x in prior['outputs'][c]]]))
 ev=embed(texts);lookup={s:ev[i] for i,s in enumerate(texts)};refs=np.stack([lookup[x] for x in prior['targets']]);errors={}
 for c in CONDITIONS:
  scores=(np.stack([lookup[x] for x in prior['outputs'][c]])*refs).sum(1);errors[c]=float(np.max(np.abs(scores-np.array(saved[c]))))
 assert max(errors.values())<=tol;save(OUT/'prior_all7_replay.json',{'status':'PASSED','max_errors':errors,'tolerance':tol})
 panels={s['key']:read(OUT/s['key']/'panel.json') for s in r['selected']}
 texts=list(dict.fromkeys([*prior['targets'],*[x for p in panels.values() for c in CONDITIONS for x in p['outputs'][c]]]))
 save(OUT/'phase.json',{'utc':now(),'phase':'EMBEDDING_FIXED_SAVED_TEXT','unique_texts':len(texts)})
 ev=embed(texts);lookup={s:ev[i] for i,s in enumerate(texts)};allcases=[];csvrows=[]
 for spec in r['selected']:
  p=panels[spec['key']];n=len(p['targets']);assert n==278 and p['targets']==prior['targets'] and p['groups']==prior['groups']
  metric_rows={c:np.zeros((n,len(METRICS))) for c in CONDITIONS};all_scores={};group_results={};chance_rows=np.zeros((n,len(METRICS)));null=np.zeros(10000)
  for group in sorted(set(p['groups'])):
   ids=np.array([i for i,g in enumerate(p['groups']) if g==group]);targets=[p['targets'][i] for i in ids];assert len(set(targets))==len(targets)
   rv=np.stack([lookup[t] for t in targets]);N=len(ids);chance=np.array([sum(1/math.log2(i+1) for i in range(1,min(10,N)+1))/N,1/N,min(5,N)/N,min(10,N)/N,sum(1/i for i in range(1,N+1))/N,50]);chance_rows[ids]=chance
   group_results[group]={'rows':N,'candidate_reference_indices':ids.tolist(),'conditions':{},'chance':dict(zip(METRICS,chance.tolist()))};all_scores[group]={}
   matched_rewards=None
   for c in CONDITIONS:
    qv=np.stack([lookup[p['outputs'][c][i]] for i in ids]);matrix=qv@rv.T;all_scores[group][c]=matrix.tolist()
    rewards=np.stack([rank_rewards(row) for row in matrix]);metric_rows[c][ids]=rewards[np.arange(N),np.arange(N)]
    if c=='matched':matched_rewards=rewards[:,:,0]
    group_results[group]['conditions'][c]=dict(zip(METRICS,metric_rows[c][ids].mean(0).tolist()))
    if len(set(p['outputs'][c][i] for i in ids))==1:assert np.max(np.abs(metric_rows[c][ids].mean(0)-chance))<1e-10,'Constant baseline must have exact chance mean'
    for j,i in enumerate(ids):
     row=metric_rows[c][i];score=matrix[j,j];greater=int((matrix[j]>score).sum());equal=int((matrix[j]==score).sum());best=np.argsort(-matrix[j],kind='stable')[:10]
     csvrows.append({'case':spec['key'],'recipe':spec['recipe'],'seed':spec['seed'],'epoch':spec['epoch'],'row':int(i),'recording':group,'condition':c,'candidate_count':N,'reference':p['targets'][i],'generation':p['outputs'][c][i],'correct_reference_similarity':float(score),'best_possible_rank':greater+1,'worst_possible_rank':greater+equal,**dict(zip(METRICS,row.tolist())),'top10_reference_indices':json.dumps(ids[best].tolist())})
   rng=np.random.default_rng(82)
   for start in range(0,10000,200):
    perms=np.stack([rng.permutation(N) for _ in range(200)]);null[start:start+200]+=matched_rewards[np.arange(N)[None,:],perms].mean(1)*N/n
  summaries={c:dict(zip(METRICS,v.mean(0).tolist())) for c,v in metric_rows.items()};uplifts={}
  for c in CONDITIONS:
   if c=='matched':continue
   delta=metric_rows['matched']-metric_rows[c];rng=np.random.default_rng(82);boot=[]
   for start in range(0,20000,200):boot.append(delta[rng.integers(n,size=(200,n))].mean(1))
   ci=np.quantile(np.concatenate(boot),[.025,.975],axis=0)
   uplifts[c]={m:{'difference':float(delta[:,j].mean()),'descriptive_paired_row_CI95':ci[:,j].tolist()} for j,m in enumerate(METRICS)}
  result={**spec,'rows':n,'candidate_banks':r['candidate_banks'],'conditions':summaries,'matched_minus_control':uplifts,'chance':dict(zip(METRICS,chance_rows.mean(0).tolist())),'per_recording':group_results,'matched_correct_reference_percentile_quantiles':dict(zip(['min','q25','median','q75','q90','max'],np.quantile(metric_rows['matched'][:,5],[0,.25,.5,.75,.9,1]).tolist())),'pairing_null_ndcg10':{'mean':float(null.mean()),'interval95':np.quantile(null,[.025,.975]).tolist(),'observed':summaries['matched']['ndcg10']},'full_score_matrix_file':'full_same_recording_scores.json.gz'}
  dest=OUT/spec['key'];save(dest/'result.json',result);(dest/'full_same_recording_scores.json.gz').write_bytes(gzip.compress(json.dumps(all_scores,separators=(',',':')).encode()));allcases.append(result);save(OUT/'phase.json',{'utc':now(),'phase':'SCORED_CASE','case':spec['key'],'completed_cases':len(allcases)});print(spec['key'],json.dumps({'ndcg10':summaries['matched']['ndcg10'],'shuffle_uplift':uplifts['shuffled']['ndcg10']['difference']}),flush=True)
 with (OUT/'all_query_control_ranks.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
 recipes={}
 for name in sorted(set(s['recipe'] for s in r['selected'])):
  cases=[x for x in allcases if x['recipe']==name];assert len(cases)==3
  recipes[name]={'seeds':[x['seed'] for x in cases],'selected_epochs':[x['epoch'] for x in cases],'conditions':{c:{m:{'mean':float(np.mean([x['conditions'][c][m] for x in cases])),'sample_SD':float(np.std([x['conditions'][c][m] for x in cases],ddof=1))} for m in METRICS} for c in CONDITIONS},'matched_minus_control':{c:{m:float(np.mean([x['matched_minus_control'][c][m]['difference'] for x in cases])) for m in METRICS} for c in CONDITIONS if c!='matched'}}
 save(OUT/'summary.json',{'utc':now(),'metric':'Same pinned SBERT full within-recording sentence retrieval','cases':allcases,'recipes':recipes,'chance':allcases[0]['chance'],'prior_all7_replay':'PASSED','selection_status_unchanged':read(ROOT/'campaign-status/varsity_auto_selection_20261206/decision.json')['status'],'limitations':['Preselected lexical peaks on exposed development; retrieval did not select checkpoints.','Nine fresh runs,3seeds per recipe, same2recordings; seed means descriptive, no new recipe winner.','Ranks identify original pairing, not all possible semantically valid paraphrases.','Same-recording restriction removes recording-ID shortcut but not annotation timing/length cues.','Paired-row uncertainty is descriptive under correlated rows; no independenttest or calibrated neural attribution.'],'new_generations':0,'BERTScore_retrieval':'Not run: SBERT first trial as proposed.'})
 save(OUT/'completion.json',{'status':'COMPLETED_9_FIXED_CHECKPOINTS_ALL278_ALL7_SBERT_RETRIEVAL','utc':now(),'query_control_rows':len(csvrows),'source_registration_sha256':sha(REG),'new_generations':0,'GPU_jobs':0})
if __name__=='__main__':
 try:prepare() if sys.argv[1]=='prepare' else run()
 except BaseException as e:
  if OUT.exists():save(OUT/'failure.json',{'utc':now(),'error':repr(e),'automatic_retry':False})
  raise
