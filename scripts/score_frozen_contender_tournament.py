#!/usr/bin/env python3
"""Registered all-control semantic/lexical comparison of immutable400-row panels."""
import argparse
from collections import Counter
import datetime
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brainncm.frozen_text_metrics import row_metrics,aggregate
from brainncm.collapse_diagnostics import collapse_diagnostics


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def save(path,d):
    tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(path)
def fingerprint(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def pair_key(g,r):return fingerprint([g,r])


def render(out,result,panels,arrays):
    e=lambda x:html.escape(str(x))
    b='<!doctype html><meta charset="utf-8"><title>Contender comparison</title><style>body{max-width:1700px;margin:32px auto;padding:0 20px;font:15px/1.5 system-ui}table{border-collapse:collapse;width:100%;margin:24px 0}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}details{margin:20px 0}</style><h1>Frozen contender comparison</h1><p>Same400 development-exposed rows. Raw BERTScore uses the unchanged RoBERTa-large/layer17/no-IDF recipe. Uplifts use the identical reference and row under every condition. BLEU1 is word-regex/lowercase with brevity penalty, reported as corpus and mean sentence scores; ROUGE1 uses lowercase alphanumeric tokens without stemming. These are consistent comparisons, not a claim of matching an unknown historical paper implementation. All original controls remain; duration-near shuffle is additional. No new training or generation.</p>'
    for subset in ['all400','persistent71','other329']:
        b+='<h2>'+e(subset)+'</h2><table><tr>'+''.join('<th>'+e(x)+'</th>' for x in ['Arm / fixed point','BERT raw','Δcircular','Δshuffle','Δduration','BLEU1 corpus','ROUGE1 F1','All-word F1','StrictF1','Hit rows / words / types','Unique / repetition'])+'</tr>'
        for name,p in result['panels'].items():
            s=p['subsets'][subset];x=s['scores']['matched'];u=s['uplifts'];c=s['collapse']['matched']
            values=[name,f"{x['bertscore_raw_f1']:.6f}",f"{u['circular']['bertscore_raw_f1']:+.6f}",f"{u['shuffled']['bertscore_raw_f1']:+.6f}",f"{u['duration_matched']['bertscore_raw_f1']:+.6f}",f"{x['bleu1_corpus']:.5f}",f"{x['rouge1_f1']:.5f}",f"{x['f1_words']:.5f}",f"{x['f1_content']:.5f}",f"{x['rows_hit']}/{x['rows']} / {x['words_hit']} / {x['different_words_hit']}",f"{c['unique_outputs']} / {c['adjacent_repeat_row_fraction']:.3f}"]
            b+='<tr>'+''.join('<td>'+e(v)+'</td>' for v in values)+'</tr>'
        b+='</table>'
    b+='<h2>Metric leaders</h2><pre>'+e(json.dumps(result['leaders'],indent=2))+'</pre><p>No metric leader is automatically a joint content/collapse winner. BERTScore can reward generic similarity; literal content, control uplift and complete failure slices remain visible. Bootstrap intervals are descriptive paired-row intervals on exposed correlated data.</p>'
    for name,p in panels.items():
        b+='<details><summary>'+e(name)+' — same fixed qualitative rows</summary><table><tr><th>Row / reference</th><th>Matched</th><th>Circular / shuffled</th><th>Strict words / BERT Δshuffle</th></tr>'
        for i in result['qualitative_rows']:
            x=row_metrics(p['outputs']['matched'][i],p['targets'][i]);delta=arrays[name]['matched'][i,2]-arrays[name]['shuffled'][i,2]
            values=[str(i)+' / '+p['targets'][i],p['outputs']['matched'][i],p['outputs']['circular'][i]+' / '+p['outputs']['shuffled'][i],str(x['content_overlap'])+' / '+f'{delta:+.5f}']
            b+='<tr>'+''.join('<td>'+e(v)+'</td>' for v in values)+'</tr>'
        b+='</table></details>'
    (out/'report.html').write_text(b+'<p><a href="result.json">All controls, per-recording operands and intervals</a></p>')


def main():
    a=argparse.ArgumentParser();a.add_argument('--manifest',type=Path,required=True);args=a.parse_args()
    m=read(args.manifest)
    for rel,h in m['sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Scoring source changed: '+rel)
    for rel,h in m['fixed_inputs'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Scoring input changed: '+rel)
    out=ROOT/m['output_relative'];out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():raise FileExistsError('Preserve completed comparison')
    control=read(ROOT/'artifacts/NCM-172/result.json');mapping=control['map']
    frozen=[r['row'] for r in read(ROOT/'artifacts/NCM-138/result.json')['rows'] if r['mode_collision_epochs']>=6]
    if len(frozen)!=71:raise ValueError('Frozen slice differs')
    panels={};seals={}
    # Fixed pending upstream endpoints are bound before any scoring; never pick
    # a favorable epoch or silently omit an unavailable/negative endpoint.
    deadline=time.monotonic()+m['upstream_wait_seconds']
    for name,spec in m['panels'].items():
        p=ROOT/spec['path']
        while not p.exists():
            if time.monotonic()>deadline:raise TimeoutError('Registered input still incomplete: '+str(p))
            time.sleep(10)
        d=read(p);digest=sha(p)
        if spec.get('sha256') and digest!=spec['sha256']:raise ValueError('Frozen panel changed')
        if d['manifest_sha256']!=spec['generation_manifest_sha256']:raise ValueError('Generation lineage differs')
        if spec.get('update') is not None and d['update']!=spec['update']:raise ValueError('Wrong fixed update')
        if len(d['targets'])!=400 or set(d['outputs'])!=set(m['original_controls']) or any(len(v)!=400 for v in d['outputs'].values()):raise ValueError('Incomplete400/control panel')
        if any(fingerprint(d[k])!=m['data_fingerprints'][k] for k in ['targets','groups']):raise ValueError('Row alignment differs')
        d['outputs']['duration_matched']=[d['outputs']['matched'][j] for j in mapping]
        panels[name]=d;seals[name]={'path':spec['path'],'sha256':digest,'generation_manifest_sha256':d['manifest_sha256'],'epoch':d.get('epoch'),'update':d['update']}
    save(out/'input_seal.json',seals)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    import numpy as np
    import torch
    from bert_score import BERTScorer
    torch.set_num_threads(4)
    if sha(Path(m['metric']['model_snapshot'])/'config.json')!=m['metric']['config_sha256']:raise ValueError('Semantic model config differs')
    scorer=BERTScorer(model_type='roberta-large',num_layers=17,idf=False,lang='en',rescale_with_baseline=True,device='cpu',batch_size=32,nthreads=4)
    if scorer._model.config._commit_hash!=m['metric']['model_revision']:raise ValueError('Semantic model revision differs')
    baseline=scorer.baseline_vals.numpy().astype(np.float64)
    cache_path=out/'pair_cache.json'
    cache=read(cache_path) if cache_path.exists() else None
    if cache is not None and (cache['manifest_sha256']!=sha(args.manifest) or cache['torch_version']!=torch.__version__):
        raise ValueError('Partial scorer cache belongs to another manifest/runtime')
    pairs=cache['pairs'] if cache is not None else {}
    historical={};max_conflict=0.
    for name,spec in m['row_caches'].items():
        p=ROOT/spec['path']
        if sha(p)!=spec['sha256']:raise ValueError('Historical semantic rows changed')
        old=read(p);d=panels[name]
        for c in m['original_controls']:
            values=np.asarray(old[c]['raw'])
            if values.shape!=(400,3):raise ValueError('Historical score shape differs')
            for i,v in enumerate(values):
                key=pair_key(d['outputs'][c][i],d['targets'][i])
                if key in historical:max_conflict=max(max_conflict,float(np.abs(np.asarray(historical[key])-v).max()))
                else:historical[key]=v.tolist()
    first=next(iter(m['row_caches']));d=panels[first];ids=m['metric']['cache_probe_rows']
    fresh=scorer.score([d['outputs']['matched'][i] for i in ids],[d['targets'][i] for i in ids])
    fresh=np.stack([x.numpy() for x in fresh],axis=1)*(1-baseline)+baseline
    expected=np.asarray([historical[pair_key(d['outputs']['matched'][i],d['targets'][i])] for i in ids])
    cache_error=float(np.abs(fresh-expected).max())
    reuse=cache_error<=m['metric']['cache_tolerance'] and max_conflict<=m['metric']['cache_tolerance']
    if reuse:
        for key,v in historical.items():pairs.setdefault(key,v)
    elif cache is None:pairs={}
    save(out/'cache_audit.json',{'probe_max_error':cache_error,'historical_max_conflict':max_conflict,'reuse':reuse,'hash_code':scorer.hash,'torch_version':torch.__version__})
    missing={}
    for d in panels.values():
        for outputs in d['outputs'].values():
            for g,r in zip(outputs,d['targets']):
                key=pair_key(g,r)
                if key not in pairs:missing.setdefault(key,(g,r))
    todo=list(missing.items());print(json.dumps({'unique_missing_pairs':len(todo),'historical_pairs_reused':len(pairs),'panels':len(panels)}),flush=True)
    for start in range(0,len(todo),256):
        batch=todo[start:start+256];values=scorer.score([v[0] for k,v in batch],[v[1] for k,v in batch])
        raw=np.stack([v.numpy() for v in values],axis=1).astype(np.float64)*(1-baseline)+baseline
        if not np.isfinite(raw).all():raise ValueError('Nonfinite BERTScore')
        for (key,_),v in zip(batch,raw):pairs[key]=v.tolist()
        save(cache_path,{'manifest_sha256':sha(args.manifest),'torch_version':torch.__version__,'pairs':pairs})
        print(json.dumps({'unique_pairs_done':min(start+256,len(todo)),'total_missing':len(todo)}),flush=True)
    groups=next(iter(panels.values()))['groups']
    subsets={'all400':list(range(400)),'persistent71':frozen,'other329':sorted(set(range(400))-set(frozen))}
    subsets.update({g:[i for i,v in enumerate(groups) if v==g] for g in sorted(set(groups))})
    draws={k:np.random.default_rng(82).integers(0,len(ids),size=(20000,len(ids))) for k,ids in subsets.items() if k in ['all400','persistent71','other329']}
    result={'experiment_id':m['experiment_id'],'status':'COMPLETED_FROZEN_COMPARISON','manifest_sha256':sha(args.manifest),'input_seals':seals,'metric':m['metric'],'panels':{},'qualitative_rows':m['qualitative_rows'],'new_generations':0,'optimizer_updates':0,'new_wandb_entries':0,'final_test_opened':False};arrays={}
    for name,d in panels.items():
        arrays[name]={c:np.asarray([pairs[pair_key(g,r)] for g,r in zip(v,d['targets'])]) for c,v in d['outputs'].items()}
        lexical={c:[row_metrics(g,r) for g,r in zip(v,d['targets'])] for c,v in d['outputs'].items()}
        summary={}
        for sub,ids in subsets.items():
            scores={};coll={}
            for c,outputs in d['outputs'].items():
                x=aggregate(lexical[c],ids);raw=arrays[name][c][ids];x.update(bertscore_raw_f1=float(raw[:,2].mean()),bertscore_rescaled_f1=float(((raw[:,2]-baseline[2])/(1-baseline[2])).mean()))
                scores[c]=x;coll[c]=collapse_diagnostics({c:[outputs[i] for i in ids]})[c]
                counts=Counter(outputs);coll[c]['global_mode_rows']=sum(counts[outputs[i]]>=5 for i in ids)
            uplift={}
            for c in d['outputs']:
                if c=='matched':continue
                delta=arrays[name]['matched'][ids,2]-arrays[name][c][ids,2]
                uplift[c]={'bertscore_raw_f1':float(delta.mean()),**{k:scores['matched'][k]-scores[c][k] for k in ['bleu1_corpus','rouge1_f1','f1_words','f1_content']}}
                if sub in draws:uplift[c]['paired_row_descriptive_95ci']=np.quantile(delta[draws[sub]].mean(1),[.025,.975]).tolist()
            summary[sub]={'scores':scores,'collapse':coll,'uplifts':uplift}
        result['panels'][name]={'source':seals[name],'subsets':summary}
        save(out/(name+'_row_scores.json'),{c:{'raw':x.tolist()} for c,x in arrays[name].items()})
    allp={n:p['subsets']['all400'] for n,p in result['panels'].items()}
    leaders={k:max(allp,key=lambda n:allp[n]['scores']['matched'][k]) for k in ['bertscore_raw_f1','bleu1_corpus','rouge1_f1','f1_words','f1_content','rows_hit','words_hit']}
    leaders['bertscore_robust_input_uplift']=max(allp,key=lambda n:min(allp[n]['uplifts'][c]['bertscore_raw_f1'] for c in ['circular','shuffled','duration_matched']))
    result['leaders']=leaders;save(out/'result.json',result);render(out,result,panels,arrays);print(json.dumps({'status':result['status'],'leaders':leaders}),flush=True)


if __name__=='__main__':main()
