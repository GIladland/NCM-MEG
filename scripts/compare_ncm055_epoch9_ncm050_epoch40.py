#!/usr/bin/env python3
"""Post-hoc comparison of saved generations on exactly 94 shared references."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def validate(path):
    m=json.loads(path.read_text())
    assert m['experiment_id']=='NCM-057' and m['test_lock_state']=='CLOSED'
    assert m['selection_role']=='diagnostic_only_never_selects_or_stops'
    assert m['trainable_parameter_groups']==[] and sha(__file__)==m['source']['sha256']
    data={}
    for name,p in m['parents'].items():
        assert sha(p['path'])==p['sha256'],name
        data[name]=json.loads(Path(p['path']).read_text())
    raw,old=data['raw400'],data['legacy425']
    assert (raw['epoch'],raw['update'],len(raw['targets']))==(9,12735,400)
    assert (old['experiment_id'],old['epoch'],len(old['targets']))==('NCM-050',40,425)
    lookup={}
    for i,(s,t) in enumerate(zip(old['session'],old['targets'])):
        key=(str(s),t)
        assert key not in lookup
        lookup[key]=i
    ri=[i for i,g in enumerate(raw['groups']) if g.split(':')[1] in ('11','12') and g.split(':')[2]=='Sherlock1']
    oi=[lookup[(raw['groups'][i].split(':')[1],raw['targets'][i])] for i in ri]
    assert len(ri)==len(set(oi))==94
    assert all(raw['targets'][i]==old['targets'][j] for i,j in zip(ri,oi))
    assert all(len(old['outputs'][c])==425 for c in m['controls'])
    return m,data,ri,oi


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    m,d,ri,oi=validate(a.manifest)
    if a.preflight_only:
        print('NCM-057 preflight passed: 94 unique identical reference pairs',flush=True);return
    out=Path(m['artifact_root'])/'result.json'
    if out.exists():raise FileExistsError(out)
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    import numpy as np
    import torch
    import bert_score
    from bert_score import BERTScorer
    from brainncm.generation_diagnostics import secondary_metrics
    from brainncm.strict_content_words import strict_content_overlap_metrics
    torch.set_num_threads(4)
    scorer=BERTScorer(model_type='roberta-large',num_layers=17,idf=False,lang='en',rescale_with_baseline=True,device='cpu',batch_size=32,nthreads=4)
    assert getattr(scorer._model.config,'_commit_hash',None)==m['metric']['model_revision']
    assert scorer.hash==d['raw_result']['metric']['hash_code']
    baseline=scorer.baseline_vals.numpy().astype(np.float64)
    refs=[d['raw400']['targets'][i] for i in ri]
    arrays={'e2e_epoch9':{c:{scale:np.asarray(d['raw_rows'][c][scale])[ri] for scale in ['raw','rescaled']} for c in m['controls']},'legacy_epoch40':{}}
    preds={name:{c:[d[parent]['outputs'][c][i] for i in ids] for c in m['controls']} for name,parent,ids in [('e2e_epoch9','raw400',ri),('legacy_epoch40','legacy425',oi)]}
    cache={}
    for c in m['controls']:
        key=tuple(preds['legacy_epoch40'][c])
        if key not in cache:
            print('Scoring legacy epoch40 shared94 '+c,flush=True)
            values=scorer.score(list(key),refs)
            scaled=np.stack([v.numpy() for v in values],axis=1).astype(np.float64)
            cache[key]={'rescaled':scaled,'raw':scaled*(1-baseline)+baseline}
        arrays['legacy_epoch40'][c]=cache[key]
    result={'experiment_id':'NCM-057','status':'COMPLETED','rows':94,'evidence_label':m['evidence_label'],'selection_role':m['selection_role'],
            'manifest_sha256':sha(a.manifest),'parents':m['parents'],'metric':m['metric'],'scorer_hash':scorer.hash,
            'models':{},'paired_model_comparison':{},'row_mapping':{'raw400_indices':ri,'legacy425_indices':oi},
            'no_training_or_generation':True,'controls_note':'Each lineage retains its original registered control assignments; only matched rows and references are directly aligned.'}
    rng=np.random.default_rng(82);samples=rng.integers(0,94,size=(20000,94))
    for name in arrays:
        result['models'][name]={'secondary_metrics':secondary_metrics(preds[name],refs),
          'strict_f1':{c:strict_content_overlap_metrics(preds[name][c],refs)['f1'] for c in m['controls']},
          'bertscore':{c:{scale:{k:float(v[:,j].mean()) for j,k in enumerate(['precision','recall','f1'])} for scale,v in arrays[name][c].items()} for c in m['controls']}}
    for scale in ['raw','rescaled']:
        diff=arrays['e2e_epoch9']['matched'][scale][:,2]-arrays['legacy_epoch40']['matched'][scale][:,2]
        result['paired_model_comparison'][scale]={'e2e_minus_legacy':float(diff.mean()),'paired_row_bootstrap_95ci':np.quantile(diff[samples].mean(1),[.025,.975]).tolist(),'rows_e2e_greater':int((diff>0).sum())}
    rows_path=out.parent/'row_scores.json';rows_path.write_text(json.dumps({n:{c:{s:v.tolist() for s,v in vv.items()} for c,vv in cc.items()} for n,cc in arrays.items()})+'\n')
    result['row_scores_sha256']=sha(rows_path)
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');tmp.replace(out)
    print(json.dumps({'models':result['models'],'paired_model_comparison':result['paired_model_comparison']},indent=2),flush=True)


if __name__=='__main__':main()
