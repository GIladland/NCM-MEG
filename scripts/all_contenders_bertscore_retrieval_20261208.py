"""Additive13-contender extension to unchanged running9-varsity BERT retrieval.

Wait for exact completed first job; reuse all264019 cached pair measurements.
Same full same-recording banks, fixed lexical peaks, no new training/generation/
GPU/protected access or automatic scientific retry.
"""
import datetime as dt,gzip,hashlib,json,os,sys,time,collections,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
from varsity_sentence_retrieval_20261208 import rank_rewards,CONDITIONS,METRICS
BASE=ROOT/'campaign-status/varsity_bertscore_retrieval_20261208';OUT=ROOT/'campaign-status/all_contenders_bertscore_retrieval_20261208';REVIEW=ROOT/'campaign-status/global_t5_lexical_review_20261208'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');t.replace(p)
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def prepare():
 OUT.mkdir(exist_ok=False);review=read(REVIEW/'summary.json');base=read(BASE/'registration.json');existing={c['experiment']:c for c in base['cases']};panels={};specs=[];oldpairs=[tuple(x) for x in json.loads(gzip.decompress((BASE/'pair_inventory.json.gz').read_bytes()))];assert sha(BASE/'pair_inventory.json.gz')==base['pair_inventory_sha256'];seen=set(oldpairs);new=[]
 order=sorted(review['contenders_ranked_by_matched_F1'],key=lambda c:(c['experiment']!='NCM-530',-c['matched_F1']))
 for c in order:
  eid=c['experiment'];e=c['epoch']
  if eid in existing:
   old=existing[eid];assert old['epoch']==e;specs.append({**old,'reuse_original_case':True,'role':c['role']});continue
  key=f'{eid}_e{e:02d}';dest=OUT/key;dest.mkdir()
  if eid=='NCM-530':panel=json.loads(gzip.decompress((REVIEW/'saved_panels.json.gz').read_bytes()))['panels'][str(e)]
  else:
   suffix=f'/{eid}/validation278_native_epoch_{e:03d}.json';paths=[p for p in review['sources'] if p.endswith(suffix)];assert len(paths)==1;path=ROOT/paths[0];assert sha(path)==review['sources'][paths[0]];panel=read(path)
  assert panel['model_state_sha256']==c['model_state_sha256'] and panel['manifest_sha256']==c['manifest_sha256']
  reference=read(ROOT/'campaign-status/varsity_sentence_retrieval_20261208'/base['cases'][0]['key']/'panel.json');assert panel['targets']==reference['targets'] and panel['groups']==reference['groups'] and len(panel['targets'])==278
  save(dest/'panel.json',panel);panels[key]=panel
  for group in sorted(set(panel['groups'])):
   ids=[i for i,g in enumerate(panel['groups']) if g==group];refs=list(dict.fromkeys(panel['targets'][i] for i in ids));queries=list(dict.fromkeys(panel['outputs'][cond][i] for cond in CONDITIONS for i in ids))
   for q in queries:
    for t in refs:
     pair=(q,t)
     if pair not in seen:seen.add(pair);new.append(pair)
  specs.append({'key':key,'experiment':eid,'epoch':e,'update':panel['update'],'role':c['role'],'model_state_sha256':c['model_state_sha256'],'manifest_sha256':c['manifest_sha256'],'panel_sha256':sha(dest/'panel.json'),'reuse_original_case':False,'new_pair_prefix_end':len(new)})
 assert len(specs)==22 and sum(not c['reuse_original_case'] for c in specs)==13
 (OUT/'new_pair_inventory.json.gz').write_bytes(gzip.compress(json.dumps(new,separators=(',',':')).encode()))
 save(OUT/'registration.json',{'utc':now(),'authorization':'User Dec8 asks BERTScore-based nDCG for all contenders; extend to fixed22 lexical-peak set without changing running9-case study.','cases':specs,'old_case_count':9,'new_case_count':13,'cached_pairs':len(oldpairs),'additional_unique_pairs':len(new),'source_original_registration_sha256':sha(BASE/'registration.json'),'original_pair_inventory_sha256':sha(BASE/'pair_inventory.json.gz'),'new_pair_inventory_sha256':sha(OUT/'new_pair_inventory.json.gz'),'comparison_summary_sha256':sha(REVIEW/'summary.json'),'sources':{'scripts/all_contenders_bertscore_retrieval_20261208.py':sha(__file__),'scripts/varsity_sentence_retrieval_20261208.py':sha(ROOT/'scripts/varsity_sentence_retrieval_20261208.py')},'expires_utc':(dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=30)).isoformat(),'new_scoring_max_hours':12,'CPU_threads':4,'GPU_jobs':0,'new_generation':False,'protected_access':False,'offline':True,'same_full55_223_banks':True,'exact_tie_policy':True,'no_automatic_retry':True})

def score():
 import numpy as np,torch
 from bert_score import BERTScorer
 r=read(OUT/'registration.json')
 if (OUT/'attempt.json').exists():raise FileExistsError('Existing extension attempt, no automatic retry')
 for rel,h in r['sources'].items():assert sha(ROOT/rel)==h
 assert sha(BASE/'registration.json')==r['source_original_registration_sha256'] and sha(BASE/'pair_inventory.json.gz')==r['original_pair_inventory_sha256'] and sha(OUT/'new_pair_inventory.json.gz')==r['new_pair_inventory_sha256']
 while not (BASE/'completion.json').exists():
  if (BASE/'failure.json').exists():raise RuntimeError('Original9-case science failed; stop extension')
  if dt.datetime.now(dt.timezone.utc)>=dt.datetime.fromisoformat(r['expires_utc']):raise TimeoutError('Bounded extension wait expired')
  save(OUT/'phase.json',{'utc':now(),'phase':'WAITING_ORIGINAL9_COMPLETE','original_phase':read(BASE/'phase.json') if (BASE/'phase.json').exists() else None});time.sleep(30)
 assert read(BASE/'prior_full_all7_replay.json')['passed'] and read(BASE/'four_row_probe.json')['passed'];time.sleep(20)
 save(OUT/'attempt.json',{'utc':now(),'registration_sha256':sha(OUT/'registration.json'),'source_completion_sha256':sha(BASE/'completion.json')})
 oldpairs=[tuple(p) for p in json.loads(gzip.decompress((BASE/'pair_inventory.json.gz').read_bytes()))];old=np.empty((len(oldpairs),3),dtype=np.float64);cursor=0;ledger={}
 for p in sorted((BASE/'chunks').glob('*.json.gz')):
  start,end=map(int,p.name.split('.')[0].split('_'));assert start==cursor;a=np.asarray(json.loads(gzip.decompress(p.read_bytes())));assert a.shape==(end-start,3) and np.isfinite(a).all();old[start:end]=a;cursor=end;ledger[str(p.relative_to(ROOT))]=sha(p)
 assert cursor==len(oldpairs)==r['cached_pairs'];save(OUT/'cache_reuse_receipt.json',{'old_pairs':cursor,'all_chunk_hashes':ledger,'source_original_completion':read(BASE/'completion.json')})
 newpairs=[tuple(p) for p in json.loads(gzip.decompress((OUT/'new_pair_inventory.json.gz').read_bytes()))];new=np.empty((len(newpairs),3),dtype=np.float64);indices={p:(False,i) for i,p in enumerate(oldpairs)};indices.update({p:(True,i) for i,p in enumerate(newpairs)});assert len(indices)==len(oldpairs)+len(newpairs)
 modelreg=read(BASE/'registration.json');b=modelreg['bert']
 for rel,h in b['asset_sha256'].items():assert sha(Path(b['snapshot'])/rel)==h
 torch.set_num_threads(4);torch.manual_seed(82);model=BERTScorer(model_type=b['snapshot'],num_layers=17,idf=False,lang='en',rescale_with_baseline=False,device='cpu',batch_size=16,nthreads=4);model._model.requires_grad_(False);assert not model._model.training
 maxlen=max(len(model._tokenizer.encode(text,add_special_tokens=True)) for text in set(t for pair in newpairs for t in pair));assert maxlen<=model._tokenizer.model_max_length
 save(OUT/'token_length_audit.json',{'max_tokens':maxlen,'model_limit':model._tokenizer.model_max_length,'no_truncation':True})
 prior=read(ROOT/'campaign-status/o768_p05_e38_t5e32_20261120/O768_e38_frozen_panel.json');saved=read(ROOT/'campaign-status/o768_e38_t5e32_semantics_20261120/row_scores.json');ids=modelreg['probes']['rows'];v=model.score([prior['outputs']['matched'][i] for i in ids],[prior['targets'][i] for i in ids],batch_size=4)[2].numpy();error=float(np.max(np.abs(v-np.array(saved['bertscore']['O768_e38']['matched'])[ids])));save(OUT/'four_row_probe.json',{'passed':error<=2e-6,'max_error':error,'tolerance':2e-6});assert error<=2e-6
 # The inherited complete all7 replay is source-/cache-bound; recheck the same
 # original model session on all old513 diagonal pairs before new full banks.
 p=read(ROOT/'campaign-status/ncm513_e40_fast_review_20261205/snapshot/artifacts/NCM-513/validation278_native_epoch_040.json');arch=read(ROOT/'campaign-status/ncm513_e40_semantics_20261205/row_scores.json')['bertscore'];pairs=list(dict.fromkeys((q,t) for c in CONDITIONS for q,t in zip(p['outputs'][c],p['targets'])));values=[]
 for start in range(0,len(pairs),128):
  batch=pairs[start:start+128];values.extend(model.score([p[0] for p in batch],[p[1] for p in batch],batch_size=16)[2].numpy().astype(float).tolist())
 look=dict(zip(pairs,values));errors={c:max(abs(look[q,t]-v) for q,t,v in zip(p['outputs'][c],p['targets'],arch[c])) for c in CONDITIONS};save(OUT/'prior_full_all7_replay.json',{'passed':max(errors.values())<=2e-6,'tolerance':2e-6,'max_errors':errors});assert max(errors.values())<=2e-6
 pending=[c for c in r['cases'] if not c['reuse_original_case']];finished=[];(OUT/'chunks').mkdir();started=time.monotonic();deadline=started+12*3600
 def pairscore(pair):
  isnew,i=indices[pair];return new[i,2] if isnew else old[i,2]
 def publish(spec):
  panel=read(OUT/spec['key']/'panel.json');assert sha(OUT/spec['key']/'panel.json')==spec['panel_sha256'];metrics={c:np.zeros((278,len(METRICS))) for c in CONDITIONS};matrices={};groups={}
  for g in sorted(set(panel['groups'])):
   ids=np.array([i for i,v in enumerate(panel['groups']) if v==g]);refs=[panel['targets'][i] for i in ids];N=len(ids);groups[g]={'rows':N,'conditions':{}};matrices[g]={}
   for c in CONDITIONS:
    matrix=np.array([[pairscore((panel['outputs'][c][i],t)) for t in refs] for i in ids]);matrices[g][c]=matrix.tolist();rewards=np.stack([rank_rewards(row) for row in matrix]);metrics[c][ids]=rewards[np.arange(N),np.arange(N)];groups[g]['conditions'][c]=dict(zip(METRICS,metrics[c][ids].mean(0).tolist()))
  summaries={c:dict(zip(METRICS,v.mean(0).tolist())) for c,v in metrics.items()};uplifts={}
  for c in CONDITIONS:
   if c=='matched':continue
   delta=metrics['matched']-metrics[c];rng=np.random.default_rng(82);boot=[]
   for j in range(0,20000,200):boot.append(delta[rng.integers(278,size=(200,278))].mean(1))
   ci=np.quantile(np.concatenate(boot),[.025,.975],axis=0);uplifts[c]={m:{'difference':float(delta[:,j].mean()),'descriptive_paired_row_CI95':ci[:,j].tolist()} for j,m in enumerate(METRICS)}
  chance=read(BASE/modelreg['cases'][0]['key']/'result.json')['chance']
  for c in ['absent','mean_prediction','frequency_prior']:
   for m,v in summaries[c].items():assert abs(v-chance[m])<1e-10
  result={**spec,'rows':278,'conditions':summaries,'matched_minus_control':uplifts,'per_recording':groups,'chance':chance,'metric':'Exact full-bank BERTScoreF1 nDCG/retrieval','new_generation':False};dest=OUT/spec['key'];save(dest/'result.json',result);(dest/'full_same_recording_scores.json.gz').write_bytes(gzip.compress(json.dumps(matrices,separators=(',',':')).encode()));finished.append(result);save(OUT/'partial_summary.json',{'utc':now(),'completed_additional_cases':len(finished),'cases':finished});print(spec['key'],summaries['matched']['ndcg10'],flush=True)
 for start in range(0,len(newpairs),128):
  if time.monotonic()>deadline:raise TimeoutError('Bounded12h additional scoring expiry')
  batch=newpairs[start:start+128];a=np.stack([x.numpy() for x in model.score([p[0] for p in batch],[p[1] for p in batch],batch_size=16)],axis=1).astype(np.float64);assert np.isfinite(a).all();end=start+len(batch);new[start:end]=a;(OUT/'chunks'/f'{start:06d}_{end:06d}.json.gz').write_bytes(gzip.compress(json.dumps(a.tolist(),separators=(',',':')).encode()))
  elapsed=time.monotonic()-started;save(OUT/'phase.json',{'utc':now(),'phase':'ADDITIONAL_FULL_BANK_SCORING','completed_new_pairs':end,'total_new_pairs':len(newpairs),'cached_original_pairs':len(oldpairs),'seconds':elapsed,'estimated_remaining_seconds':elapsed*(len(newpairs)-end)/end,'completed_new_cases':len(finished)})
  while len(finished)<len(pending) and pending[len(finished)]['new_pair_prefix_end']<=end:publish(pending[len(finished)])
 allcases=[read(BASE/c['key']/'result.json') if c['reuse_original_case'] else read(OUT/c['key']/'result.json') for c in r['cases']];assert len(allcases)==22
 save(OUT/'summary.json',{'utc':now(),'cases':allcases,'count':22,'metric':'BERTScoreF1 exact full-bank retrieval, all22fixedcontenders','scope':'Same278ordereddevelopment rows,55/223banks,all7controls; preselected lexical peaks, unequalhistoricalsearch/budgets; not a new recipe winner or independenttest.','new_generation':False,'protected_access':False})
 save(OUT/'completion.json',{'status':'COMPLETED_ALL22_FIXED_CONTENDERS_BERTSCORE_RETRIEVAL','utc':now(),'cached_pairs_reused':len(oldpairs),'additional_pairs':len(newpairs),'new_generation':False})
 try:subprocess.run(['osascript','-e','display notification "BERTScore retrieval for all22 contenders is ready." with title "BrainNCM"'],capture_output=True,timeout=15)
 except Exception:pass
if __name__=='__main__':
 try:prepare() if sys.argv[1]=='prepare' else score()
 except BaseException as e:
  if OUT.exists():save(OUT/'failure.json',{'utc':now(),'error':repr(e),'automatic_retry':False})
  raise
