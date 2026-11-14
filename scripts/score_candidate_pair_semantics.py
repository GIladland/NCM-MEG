#!/usr/bin/env python3
"""Manifest-bound offline scoring of two immutable development generation panels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brainncm.strict_content_words import strict_content_overlap_metrics

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fingerprint(values):return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()
def save(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n');temporary.replace(path)

def validate(path):
    m=json.loads(path.read_text())
    assert m['experiment_id']=='NCM-150' and m['test_lock_state']=='CLOSED'
    assert m['trainable_parameter_groups']==[] and m['optimizer'] is None
    assert sha(__file__)==m['source']['sha256']
    assert sha(ROOT/'brainncm/strict_content_words.py')==m['strict_definition_sha256']
    assert sha(Path(m['metric']['model_snapshot'])/'config.json')==m['metric']['config_sha256']
    panels={}
    for name,parent in m['parents'].items():
        assert sha(parent['path'])==parent['sha256']
        d=json.loads(Path(parent['path']).read_text())
        assert len(d['targets'])==400 and len(d['groups'])==400
        assert set(d['outputs'])==set(m['controls'])
        assert all(len(v)==400 for v in d['outputs'].values())
        assert d['manifest_sha256']==parent['generation_manifest_sha256']
        for field in ['targets','groups']:assert fingerprint(d[field])==m['data_fingerprints'][field]
        panels[name]=d
    return m,panels

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True,type=Path);p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    m,panels=validate(a.manifest)
    if a.preflight_only:print('VALID NCM-150',flush=True);return
    out=Path(m['artifact_root']);out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():raise FileExistsError('preserve completed diagnostic')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    import numpy as np
    import torch
    import bert_score
    from bert_score import BERTScorer
    torch.set_num_threads(m['metric']['cpu_threads'])
    scorer=BERTScorer(model_type='roberta-large',num_layers=17,idf=False,lang='en',
        rescale_with_baseline=True,device='cpu',batch_size=32,nthreads=m['metric']['cpu_threads'])
    assert getattr(scorer._model.config,'_commit_hash',None)==m['metric']['model_revision']
    baseline=scorer.baseline_vals.numpy().astype(np.float64)
    draws=np.random.default_rng(82).integers(0,400,size=(20000,400))
    result={'experiment_id':'NCM-150','manifest_sha256':sha(a.manifest),'status':'COMPLETED',
        'metric':{**m['metric'],'hash_code':scorer.hash,'baseline_sha256':sha(scorer.baseline_path),
                  'bert_score_version':bert_score.__version__,'torch_version':torch.__version__},
        'panels':{},'no_training_or_generation':True,'final_test_opened':False,
        'inference':'Post-hoc exposed-development diagnostics; row intervals are descriptive, not recording-level replication.'}
    for name,d in panels.items():
        scores={};arrays={}
        for condition in m['controls']:
            print(f'{name}: BERTScore {condition}',flush=True)
            values=scorer.score(d['outputs'][condition],d['targets'])
            scaled=np.stack([v.cpu().numpy() for v in values],axis=1).astype(np.float64)
            raw=scaled*(1-baseline)+baseline
            assert np.isfinite(raw).all() and np.isfinite(scaled).all()
            arrays[condition]={'raw':raw,'rescaled':scaled}
            strict=strict_content_overlap_metrics(d['outputs'][condition],d['targets'])
            samples=strict['per_sample'];secondary=d['secondary_metrics'][condition]
            scores[condition]={'bertscore_raw_f1':float(raw[:,2].mean()),'bertscore_rescaled_f1':float(scaled[:,2].mean()),
                'strict_f1':strict['f1'],'rows_hit':sum(s['f1']>0 for s in samples),
                'words_hit':sum(sum(s['overlap_counts'].values()) for s in samples),
                'different_words_hit':len({w for s in samples for w in s['overlap_counts']}),
                'secondary_metrics':secondary,'collapse':d['collapse_diagnostics'][condition]}
        comparisons={}
        for condition in m['controls']:
            if condition=='matched':continue
            diff=arrays['matched']['raw'][:,2]-arrays[condition]['raw'][:,2]
            matched=scores['matched'];control=scores[condition]
            comparisons[condition]={'bertscore_raw_f1_uplift':float(diff.mean()),
                'paired_row_bootstrap_95ci':np.quantile(diff[draws].mean(1),[.025,.975]).tolist(),
                'strict_f1_uplift':matched['strict_f1']-control['strict_f1'],
                'wer_reduction':control['secondary_metrics']['wer']-matched['secondary_metrics']['wer']}
        groups=np.asarray(d['groups'])
        per_group={g:{'rows':int((groups==g).sum()),'bertscore_raw_f1':{
            c:float(arrays[c]['raw'][groups==g,2].mean()) for c in m['controls']}} for g in sorted(set(groups))}
        result['panels'][name]={'parent':m['parents'][name],'scores':scores,'matched_minus_control':comparisons,'per_group':per_group}
        save(out/f'{name}_row_scores.json',{c:{s:v.tolist() for s,v in vv.items()} for c,vv in arrays.items()})
        save(out/f'{name}_result.json',result['panels'][name])
        print(json.dumps({'panel':name,'scores':{c:{k:v for k,v in s.items() if k not in ['secondary_metrics','collapse']} for c,s in scores.items()}}),flush=True)
    save(out/'result.json',result)

if __name__=='__main__':main()
