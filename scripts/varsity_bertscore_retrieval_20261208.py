"""Exact full-bank BERTScore retrieval of fixed nine varsity candidates.

Same pinned RoBERTa17/noIDF/rawF1; 4CPU/offline/no new generation, training,
MEG/model arrays, GPU, external API or automatic failed-science retry.
"""
import datetime as dt,gzip,hashlib,json,math,os,sys,time,subprocess,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
from varsity_sentence_retrieval_20261208 import rank_rewards,CONDITIONS,METRICS
SOURCE=ROOT/'campaign-status/varsity_sentence_retrieval_20261208';OUT=ROOT/'campaign-status/varsity_bertscore_retrieval_20261208'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');t.replace(p)
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def inventory():
 reg=read(SOURCE/'registration.json');pairs={};cases=[]
 for c in reg['selected']:
  panel=read(SOURCE/c['key']/'panel.json');start=len(pairs)
  for g in sorted(set(panel['groups'])):
   ids=[i for i,v in enumerate(panel['groups']) if v==g];refs=list(dict.fromkeys(panel['targets'][i] for i in ids));queries=list(dict.fromkeys(panel['outputs'][k][i] for k in CONDITIONS for i in ids))
   for q in queries:
    for t in refs:
     if (q,t) not in pairs:pairs[q,t]=len(pairs)
  cases.append({**c,'pair_prefix_end':len(pairs),'additional_pairs':len(pairs)-start})
 return reg,list(pairs),cases

def prepare():
 OUT.mkdir(exist_ok=False);r,pairs,cases=inventory();assert len(pairs)==264019
 base=read(ROOT/'experiment-manifests/ncm513_e40_semantics_20261205.json');inputs=[SOURCE/'registration.json',ROOT/'experiment-manifests/ncm513_e40_semantics_20261205.json',ROOT/'campaign-status/ncm513_e40_semantics_20261205/row_scores.json',ROOT/'campaign-status/ncm513_e40_fast_review_20261205/snapshot/artifacts/NCM-513/validation278_native_epoch_040.json',ROOT/'campaign-status/o768_e38_t5e32_semantics_20261120/row_scores.json',ROOT/'campaign-status/o768_p05_e38_t5e32_20261120/O768_e38_frozen_panel.json']
 (OUT/'pair_inventory.json.gz').write_bytes(gzip.compress(json.dumps(pairs,separators=(',',':')).encode()))
 save(OUT/'registration.json',{'utc':now(),'expires_utc':(dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=12)).isoformat(),'authorization':'User Dec8 explicitly requests BERTScore retrieval as well, same varsity candidates.','cases':cases,'total_unique_pairs':len(pairs),'pair_inventory_sha256':sha(OUT/'pair_inventory.json.gz'),'sources':{'scripts/varsity_bertscore_retrieval_20261208.py':sha(__file__),'scripts/varsity_sentence_retrieval_20261208.py':sha(ROOT/'scripts/varsity_sentence_retrieval_20261208.py')},'inputs':{str(p.relative_to(ROOT)):sha(p) for p in inputs},'bert':base['metrics']['bertscore'],'probes':base['replay'],'ranking':'Exact full55/223 candidate banks; original binary pair labels; same exact-tie means as SBERT. All278/all7, no candidate shortlist.','CPU_threads':4,'pair_chunk':128,'batch_size':16,'paired_row_bootstrap':20000,'seed':82,'no_automatic_retry':True,'new_generations':0,'GPU_jobs':0,'protected_opened':False,'network':'OFFLINE'})

def run():
 import numpy as np,torch
 from bert_score import BERTScorer
 r=read(OUT/'registration.json')
 if (OUT/'attempt.json').exists():raise FileExistsError('No automatic scorer retry')
 for p,h in {**r['sources'],**r['inputs']}.items():assert sha(ROOT/p)==h,p
 assert sha(OUT/'pair_inventory.json.gz')==r['pair_inventory_sha256']
 for c in r['cases']:assert sha(SOURCE/c['key']/'panel.json')==c['panel_sha256']
 for p,h in r['bert']['asset_sha256'].items():assert sha(Path(r['bert']['snapshot'])/p)==h,p
 save(OUT/'attempt.json',{'utc':now(),'registration_sha256':sha(OUT/'registration.json'),'one_attempt':True});torch.set_num_threads(4);torch.manual_seed(82)
 model=BERTScorer(model_type=r['bert']['snapshot'],num_layers=17,idf=False,lang='en',rescale_with_baseline=False,device='cpu',batch_size=16,nthreads=4);model._model.requires_grad_(False);assert not model._model.training
 old=read(ROOT/'campaign-status/o768_p05_e38_t5e32_20261120/O768_e38_frozen_panel.json');past=read(ROOT/'campaign-status/o768_e38_t5e32_semantics_20261120/row_scores.json');ids=r['probes']['rows'];tol=2e-6
 values=model.score([old['outputs']['matched'][i] for i in ids],[old['targets'][i] for i in ids],batch_size=4)[2].numpy();err=float(np.max(np.abs(values-np.array(past['bertscore']['O768_e38']['matched'])[ids])));save(OUT/'four_row_probe.json',{'max_error':err,'tolerance':tol,'passed':err<=tol});assert err<=tol
 prior=read(ROOT/'campaign-status/ncm513_e40_fast_review_20261205/snapshot/artifacts/NCM-513/validation278_native_epoch_040.json');arch=read(ROOT/'campaign-status/ncm513_e40_semantics_20261205/row_scores.json')['bertscore'];pp=list(dict.fromkeys((q,t) for c in CONDITIONS for q,t in zip(prior['outputs'][c],prior['targets'])));pv=[]
 for start in range(0,len(pp),128):
  batch=pp[start:start+128];pv.extend(model.score([p[0] for p in batch],[p[1] for p in batch],batch_size=16)[2].numpy().astype(float).tolist());save(OUT/'phase.json',{'utc':now(),'phase':'FULL_PRIOR_REPLAY','completed':min(start+128,len(pp)),'total':len(pp)})
 lookup=dict(zip(pp,pv));errors={c:max(abs(lookup[q,t]-v) for q,t,v in zip(prior['outputs'][c],prior['targets'],arch[c])) for c in CONDITIONS};passed=max(errors.values())<=tol;save(OUT/'prior_full_all7_replay.json',{'passed':passed,'tolerance':tol,'max_errors':errors});assert passed,'Full prior BERTScore replay failed; preserve attempt, no automatic retry'
 pairs=[tuple(x) for x in json.loads(gzip.decompress((OUT/'pair_inventory.json.gz').read_bytes()))];ix={p:i for i,p in enumerate(pairs)};scores=np.empty((len(pairs),3),dtype=np.float64)
 strings=set(x for pair in pairs for x in pair);maxlen=max(len(model._tokenizer.encode(s,add_special_tokens=True)) for s in strings);assert maxlen<=model._tokenizer.model_max_length
 (OUT/'chunks').mkdir();cases=[];started=time.monotonic();published=0
 for start in range(0,len(pairs),128):
  if dt.datetime.now(dt.timezone.utc)>=dt.datetime.fromisoformat(r['expires_utc']):raise TimeoutError('Bounded12h scoring expiry; preserve outputs')
  batch=pairs[start:start+128];raw=np.stack([x.numpy() for x in model.score([p[0] for p in batch],[p[1] for p in batch],batch_size=16)],axis=1).astype(np.float64);assert np.isfinite(raw).all();end=start+len(batch);scores[start:end]=raw
  chunk=OUT/'chunks'/f'{start:06d}_{end:06d}.json.gz';chunk.write_bytes(gzip.compress(json.dumps(raw.tolist(),separators=(',',':')).encode()))
  elapsed=time.monotonic()-started;save(OUT/'phase.json',{'utc':now(),'phase':'FULL_BANK_PAIR_SCORING','completed_pairs':end,'total_pairs':len(pairs),'seconds':elapsed,'estimated_remaining_seconds':elapsed*(len(pairs)-end)/end,'published_cases':published})
  while published<len(r['cases']) and r['cases'][published]['pair_prefix_end']<=end:
   spec=r['cases'][published];p=read(SOURCE/spec['key']/'panel.json');dest=OUT/spec['key'];dest.mkdir();rows={c:np.zeros((278,len(METRICS))) for c in CONDITIONS};matrices={};groups={};diagonals={}
   for g in sorted(set(p['groups'])):
    ids=np.array([i for i,x in enumerate(p['groups']) if x==g]);refs=[p['targets'][i] for i in ids];N=len(ids);groups[g]={'rows':N,'conditions':{}};matrices[g]={}
    for c in CONDITIONS:
     matrix=np.array([[scores[ix[p['outputs'][c][i],t],2] for t in refs] for i in ids]);assert matrix.shape==(N,N);matrices[g][c]=matrix.tolist();rewards=np.stack([rank_rewards(row) for row in matrix]);rows[c][ids]=rewards[np.arange(N),np.arange(N)];groups[g]['conditions'][c]=dict(zip(METRICS,rows[c][ids].mean(0).tolist()))
   summary={c:dict(zip(METRICS,a.mean(0).tolist())) for c,a in rows.items()};uplifts={}
   for c in CONDITIONS:
    if c=='matched':continue
    d=rows['matched']-rows[c];rng=np.random.default_rng(82);boot=[]
    for j in range(0,20000,200):boot.append(d[rng.integers(278,size=(200,278))].mean(1))
    ci=np.quantile(np.concatenate(boot),[.025,.975],axis=0);uplifts[c]={m:{'difference':float(d[:,j].mean()),'descriptive_paired_row_CI95':ci[:,j].tolist()} for j,m in enumerate(METRICS)}
   prior_sbert=read(SOURCE/spec['key']/'result.json')
   for c in ['absent','mean_prediction','frequency_prior']:
    for m,v in summary[c].items():assert abs(v-prior_sbert['chance'][m])<1e-10
   result={**spec,'conditions':summary,'matched_minus_control':uplifts,'per_recording':groups,'chance':prior_sbert['chance'],'rows':278,'metric':'BERTScore rawF1 RoBERTa17/noIDF exact full bank','new_generations':0,'prior_full_replay':'PASSED','numerical_replay_tolerance':tol,'BERTScore_max_tokens':maxlen,'BERTScore_hash':model.hash};save(dest/'result.json',result);(dest/'full_same_recording_scores.json.gz').write_bytes(gzip.compress(json.dumps(matrices,separators=(',',':')).encode()));cases.append(result);published+=1
   save(OUT/'partial_summary.json',{'utc':now(),'completed_cases':published,'cases':cases,'remaining_cases':len(r['cases'])-published});print(spec['key'],summary['matched']['ndcg10'],flush=True)
 recipes={}
 for recipe in sorted(set(x['recipe'] for x in cases)):
  cs=[x for x in cases if x['recipe']==recipe];assert len(cs)==3;recipes[recipe]={'conditions':{c:{m:{'mean':float(np.mean([x['conditions'][c][m] for x in cs])),'sample_SD':float(np.std([x['conditions'][c][m] for x in cs],ddof=1))} for m in METRICS} for c in CONDITIONS},'matched_minus_control':{c:{m:float(np.mean([x['matched_minus_control'][c][m]['difference'] for x in cs])) for m in METRICS} for c in CONDITIONS if c!='matched'}}
 save(OUT/'summary.json',{'utc':now(),'cases':cases,'recipes':recipes,'chance':cases[0]['chance'],'metric':'BERTScore full-bank retrieval','new_generations':0,'limitations':'Fixed prior lexical peaks, exposed278dev/2correlatedrecordings; no new recipe selection or independenttest; rowCIs descriptive only.'});save(OUT/'completion.json',{'status':'COMPLETED_9_ALL278_ALL7_BERTSCORE_FULL_BANK_RETRIEVAL','utc':now(),'pairs':len(pairs),'prior_all7_replay':'PASSED','four_row_probe':'PASSED','new_generations':0})
 try:subprocess.run(['osascript','-e','display notification "Nine-candidate BERTScore retrieval finished; local results are ready." with title "BrainNCM retrieval"'],capture_output=True,timeout=15)
 except Exception:pass
if __name__=='__main__':
 try:prepare() if sys.argv[1]=='prepare' else run()
 except BaseException as e:
  if OUT.exists():save(OUT/'failure.json',{'utc':now(),'error':repr(e),'automatic_retry':False})
  raise
