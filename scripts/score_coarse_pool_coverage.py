#!/usr/bin/env python3
"""NCM177: reference-only candidate availability; never deploys an oracle choice."""
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brainncm.strict_content_words import strict_content_overlap_metrics


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())


def main():
    m=read(ROOT/'experiment-manifests/NCM-177.json')
    for rel,h in m['sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Coverage source changed')
    for rel,h in m['inputs'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Coverage lineage changed')
    out=ROOT/'artifacts/NCM-177';out.mkdir(exist_ok=True)
    if (out/'result.json').exists():raise FileExistsError('Completed coverage preserved')
    cache=ROOT/'artifacts/coarse_branch_night_v1/candidate_pools.json'
    panel_path=ROOT/'artifacts/NCM-175/update_060000/validation400.json'
    marker=ROOT/'artifacts/coarse_branch_night_v1/COMPLETED.json'
    complete=read(marker) if marker.exists() else {}
    valid=(complete.get('status')=='COMPLETED_HISTORICAL_DIAGNOSTIC' and complete.get('update')==60000
           and complete.get('all_six_conditions') and complete.get('all_400_rows') and complete.get('train_only_replay_passed')
           and not complete.get('final_test_opened',True))
    if not valid or not cache.exists() or not panel_path.exists():
        (out/'BLOCKED_UPSTREAM.json').write_text(json.dumps({'status':'UPSTREAM_INCOMPLETE_NO_ANALYSIS','final_test_opened':False})+'\n')
        raise RuntimeError('New paired experiment incomplete')
    pool=read(cache);panel=read(panel_path);seal=read(ROOT/'artifacts/meg_lexical_rerank_v1/update_060000/seal.json')
    if set(pool['routes'])!={'matched','circular','shuffled','absent','mean_prediction'}:raise ValueError('Original conditions differ')
    if pool['implementation_sha256']!=m['driver_sha256'] or pool['seal_sha256']!=sha(ROOT/'artifacts/meg_lexical_rerank_v1/update_060000/seal.json'):
        raise ValueError('Candidate pool lineage changed')
    if panel['manifest_sha256']!=m['lexical_manifest_sha256'] or panel['update']!=60000 or seal['checkpoint_sha256']!=m['parent_checkpoint_sha256']:
        raise ValueError('Frozen parent changed')
    targets=panel['targets'];frozen=[r['row'] for r in read(ROOT/'artifacts/NCM-138/result.json')['rows'] if r['mode_collision_epochs']>=6]
    if len(targets)!=400 or len(frozen)!=71:raise ValueError('Wrong complete panel')
    for field,expected in m['data_fingerprints'].items():
        if hashlib.sha256(json.dumps(panel[field],sort_keys=True).encode()).hexdigest()!=expected:raise ValueError('Row identity differs')
    if any(pool['maps'][key]!=panel[key] for key in ['circular_index','shuffled_index']):raise ValueError('Control maps differ')
    slices={'all400':list(range(400)),'persistent71':frozen,'other329':sorted(set(range(400))-set(frozen))}
    result={'experiment_id':'NCM-177','status':'COMPLETED_SCORER_ONLY_COVERAGE','manifest_sha256':sha(ROOT/'experiment-manifests/NCM-177.json'),
            'candidate_pool_sha256':sha(cache),'panel_sha256':sha(panel_path),'conditions':{},
            'interpretation':'Any-candidate counts are scorer-only availability, not a reference-selected model output or achieved performance. Original4 anchors and selected code/lexical decisions remain unchanged.',
            'new_generations':0,'optimizer_updates':0,'final_test_opened':False}
    for condition,rows in pool['routes'].items():
        if len(rows)!=400 or any(len(r['candidates'])!=12 for r in rows):raise ValueError('Partial proposal pool')
        per=[]
        for i,row in enumerate(rows):
            texts=[c['text'] for c in row['candidates']]
            if texts[row['lexical_index']]!=panel['outputs'][condition][i]:raise ValueError('Selected output and pool differ')
            scores=strict_content_overlap_metrics(texts,[targets[i]]*12)['per_sample']
            per.append({'row':i,'any4':any(x['f1']>0 for x in scores[:4]),'any12':any(x['f1']>0 for x in scores),
                        'selected_code_hit':scores[row['control_index']]['f1']>0,'selected_lexical_hit':scores[row['lexical_index']]['f1']>0,
                        'distinct_texts4':len(set(texts[:4])),'distinct_texts12':len(set(texts))})
        summaries={}
        for name,ids in slices.items():
            summaries[name]={'rows':len(ids),**{k:sum(per[i][k] for i in ids) for k in ['any4','any12','selected_code_hit','selected_lexical_hit']},
                             'newly_available_hit_rows':[i for i in ids if per[i]['any12'] and not per[i]['any4']],
                             'distinct_text_count12_histogram':dict(Counter(per[i]['distinct_texts12'] for i in ids))}
        result['conditions'][condition]={'summary':summaries,'rows':per}
    # Frequency prior is retained as the original singleton diagnostic.
    f=strict_content_overlap_metrics(panel['outputs']['frequency_prior'],targets)['per_sample']
    result['frequency_prior']={name:{'rows':len(ids),'rows_hit':sum(f[i]['f1']>0 for i in ids)} for name,ids in slices.items()}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    e=lambda x:html.escape(str(x))
    b='<!doctype html><meta charset="utf-8"><title>Coarse proposal coverage</title><style>body{max-width:1200px;margin:32px auto;padding:0 20px;font:16px/1.5 system-ui}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:left}</style><h1>Did coarse branching put missing words into the candidate pool?</h1><p>'+e(result['interpretation'])+'</p><table><tr><th>Condition / slice</th><th>Original4 any hit</th><th>Expanded12 any hit</th><th>Code selected hits</th><th>Lexical selected hits</th></tr>'
    for c,d in result['conditions'].items():
        for name,x in d['summary'].items():b+='<tr>'+''.join('<td>'+e(v)+'</td>' for v in [c+' / '+name,x['any4'],x['any12'],x['selected_code_hit'],x['selected_lexical_hit']])+'</tr>'
    (out/'report.html').write_text(b+'</table><p><a href="result.json">All rows, conditions, diversity and frequency prior</a> · <a href="../collapse_night_20261104/index.html">Contender decision</a></p>')
    print(json.dumps({'status':result['status'],'matched':result['conditions']['matched']['summary']}),flush=True)


if __name__=='__main__':main()
