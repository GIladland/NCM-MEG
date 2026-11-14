#!/usr/bin/env python3
"""Scorer-only12/14 candidate availability and both actual decisions on400/71."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from brainncm.strict_content_words import strict_content_overlap_metrics

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    mpath=ROOT/'experiment-manifests/NCM-181.json';m=read(mpath)
    for rel,h in {**m['sources'],**m['fixed_inputs']}.items():
        if sha(ROOT/rel)!=h:raise ValueError('Registered coverage source/input changed')
    marker=read(ROOT/'artifacts/coarse_followup_v1/COMPLETED.json')
    if (marker.get('status')!='COMPLETED_HISTORICAL_DIAGNOSTIC' or not marker.get('all_400_rows')
        or not marker.get('all_six_conditions') or not marker.get('train_only_replay_passed')
        or marker.get('final_test_opened',True)):raise ValueError('Complete pair required')
    pp=ROOT/'artifacts/coarse_followup_v1/candidate_pools.json';pool=read(pp)
    if pool['implementation_sha256']!=m['driver_sha256']:raise ValueError('Pool source differs')
    if pool['seal_sha256']!=sha(ROOT/'artifacts/meg_lexical_rerank_v1/update_060000/seal.json'):raise ValueError('Parent seal differs')
    paths=[ROOT/f'artifacts/NCM-{i}/update_060000/validation400.json' for i in [178,179]]
    panels=[read(p) for p in paths];targets=panels[0]['targets']
    if len(targets)!=400 or panels[1]['targets']!=targets:raise ValueError('Panel alignment differs')
    for i,panel in zip([178,179],panels):
        if panel['manifest_sha256']!=sha(ROOT/f'experiment-manifests/NCM-{i}.json'):raise ValueError('Arm lineage differs')
        if any(pool['maps'][k]!=panel[k] for k in ['circular_index','shuffled_index']):raise ValueError('Control maps differ')
        for k,h in m['data_fingerprints'].items():
            if hashlib.sha256(json.dumps(panel[k],sort_keys=True).encode()).hexdigest()!=h:raise ValueError('Data fingerprint differs')
    frozen=[r['row'] for r in read(ROOT/'artifacts/NCM-138/result.json')['rows'] if r['mode_collision_epochs']>=6]
    slices={'all400':list(range(400)),'persistent71':frozen,'other329':sorted(set(range(400))-set(frozen))}
    if len(frozen)!=71 or set(pool['routes'])!={'matched','circular','shuffled','absent','mean_prediction'}:raise ValueError('Wrong complete slices/routes')
    result={'experiment_id':'NCM-181','status':'COMPLETED_SCORER_ONLY_COVERAGE','manifest_sha256':sha(mpath),
            'candidate_pool_sha256':sha(pp),'conditions':{},'final_test_opened':False,
            'interpretation':'Candidate availability only, never an oracle choice or model performance. Preserve all14 and actual12-selector/14-guidance decisions.'}
    for c,rows in pool['routes'].items():
        if len(rows)!=400:raise ValueError('Incomplete route')
        per=[]
        for i,row in enumerate(rows):
            texts=[r['text'] for r in row['candidates']]
            if len(texts)!=14 or any(p['outputs'][c][i]!=row[k] for p,k in zip(panels,['control_text','lexical_text'])):raise ValueError('Decision/pool differs')
            scores=strict_content_overlap_metrics(texts,[targets[i]]*14)['per_sample']
            per.append({'row':i,'any12':any(s['f1']>0 for s in scores[:12]),'any14':any(s['f1']>0 for s in scores),
                        'selector_hit':scores[row['control_index']]['f1']>0,'guided_hit':scores[row['lexical_index']]['f1']>0,
                        'baseline_hit':scores[row['baseline_index']]['f1']>0,'distinct12':len(set(texts[:12])),'distinct14':len(set(texts))})
        result['conditions'][c]={'rows':per,'summary':{name:{'rows':len(ids),**{k:sum(per[i][k] for i in ids) for k in ['any12','any14','selector_hit','guided_hit','baseline_hit']}} for name,ids in slices.items()}}
    f=strict_content_overlap_metrics(panels[0]['outputs']['frequency_prior'],targets)['per_sample']
    result['frequency_prior']={name:{'rows':len(ids),'rows_hit':sum(f[i]['f1']>0 for i in ids)} for name,ids in slices.items()}
    out=ROOT/'artifacts/NCM-181';out.mkdir(exist_ok=True)
    if (out/'result.json').exists():raise FileExistsError('Preserve completed coverage')
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['conditions']['matched']['summary']))

if __name__=='__main__':main()
