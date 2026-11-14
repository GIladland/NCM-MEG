#!/usr/bin/env python3
"""Publish semantic/overlap summaries only to the two completed real arm entries."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    import wandb
    p=ROOT/'artifacts/NCM-180/result.json';d=read(p)
    if d['status']!='COMPLETED_FROZEN_COMPARISON' or d['manifest_sha256']!=sha(ROOT/'experiment-manifests/NCM-180.json') or d['final_test_opened']:raise ValueError('Incomplete comparison')
    api=wandb.Api(timeout=60);receipt={'source_sha256':sha(p),'new_entries':0,'history_points':0,'runs':[]}
    for eid,name in [(178,'conditional_code12'),(179,'coarse_guidance14')]:
        m=read(ROOT/f'experiment-manifests/NCM-{eid}.json');rid=m['wandb']['run_id'];a=d['panels'][name]['subsets']['all400'];s=a['scores']['matched']
        run=api.run(m['wandb']['entity']+'/'+m['wandb']['project']+'/'+rid)
        if run.id!=rid or run.state=='running':raise ValueError('Wrong/active frozen arm')
        values={'comparison_source':'NCM-180','comparison_sha256':sha(p),
                **{k:s[k] for k in ['bertscore_raw_f1','bleu1_corpus','rouge1_f1']},
                'f1_all_words':s['f1_words']}
        for c in ['circular','shuffled','duration_matched']:
            values['bertscore_uplift_vs_'+c]=a['uplifts'][c]['bertscore_raw_f1']
        for k,v in values.items():run.summary['validation400/'+k]=v
        run.summary.update();receipt['runs'].append({'id':rid,'url':run.url,'values':values})
    fresh=wandb.Api(timeout=60)
    for r in receipt['runs']:
        run=fresh.run('giladland-university-of-oxford/Principled_BrainNCM/'+r['id'])
        for k,v in r['values'].items():
            actual=run.summary.get('validation400/'+k)
            if (isinstance(v,float) and (actual is None or abs(actual-v)>1e-10)) or (not isinstance(v,float) and actual!=v):raise ValueError('W&B readback differs')
    receipt['status']='COMPLETED_READBACK_VERIFIED';(p.parent/'wandb_publication.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__':main()
