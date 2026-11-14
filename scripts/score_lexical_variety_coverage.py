#!/usr/bin/env python3
"""NCM187: available words versus actual choices, including noncollapsed71 hits."""
from collections import Counter
import hashlib,html,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from brainncm.strict_content_words import strict_content_overlap_metrics
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    mp=ROOT/'experiment-manifests/NCM-187.json';m=read(mp)
    for rel,h in {**m['sources'],**m['fixed_inputs']}.items():
        if sha(ROOT/rel)!=h:raise ValueError('Coverage source/input differs')
    marker=read(ROOT/'artifacts/lexical_variety_v1/COMPLETED.json')
    if marker.get('status')!='COMPLETED_HISTORICAL_DIAGNOSTIC' or not all(marker.get(k) for k in ['all_400_rows','all_six_conditions','train_only_replay_passed']) or marker.get('final_test_opened',True):raise ValueError('Completed factorial required')
    pp=ROOT/'artifacts/lexical_variety_v1/candidate_pools.json';pool=read(pp)
    if pool['implementation_sha256']!=m['driver_sha256'] or pool['seal_sha256']!=sha(ROOT/'artifacts/meg_lexical_rerank_v1/update_060000/seal.json'):raise ValueError('Pool parent/source differs')
    panels={}
    for eid,key in [(183,'idf12'),(184,'expanded'),(185,'idf20')]:
        p=read(ROOT/f'artifacts/NCM-{eid}/update_060000/validation400.json')
        if p['manifest_sha256']!=sha(ROOT/f'experiment-manifests/NCM-{eid}.json'):raise ValueError('Arm lineage differs')
        for field,h in m['data_fingerprints'].items():
            if hashlib.sha256(json.dumps(p[field],sort_keys=True).encode()).hexdigest()!=h:raise ValueError('Row identity differs')
        if any(p[k]!=pool['maps'][k] for k in ['circular_index','shuffled_index']):raise ValueError('Control maps differ')
        panels[key]=p
    targets=panels['idf12']['targets'];groups=panels['idf12']['groups']
    hard=[r['row'] for r in read(ROOT/'artifacts/NCM-138/result.json')['rows'] if r['mode_collision_epochs']>=6]
    if len(targets)!=400 or len(hard)!=71:raise ValueError('Full population differs')
    slices={'all400':list(range(400)),'persistent71':hard,'other329':sorted(set(range(400))-set(hard))}
    mapping=read(ROOT/'artifacts/NCM-172/result.json')['map'];routes={**pool['routes'],'duration_matched':[pool['routes']['matched'][i] for i in mapping]}
    if set(pool['routes'])!={'matched','circular','shuffled','absent','mean_prediction'}:raise ValueError('Original routes differ')
    result={'experiment_id':'NCM-187','status':'COMPLETED_SCORER_ONLY_COVERAGE','manifest_sha256':sha(mp),'candidate_pool_sha256':sha(pp),
        'interpretation':'Available candidate word types/rows are diagnostics, never oracle model performance. Clean hit means strict hit, output shared by fewer than5 whole-panel rows, and no casefolded adjacent repeat; not a readability certificate.',
        'conditions':{},'new_generations':0,'optimizer_updates':0,'final_test_opened':False}
    for c,rows in routes.items():
        if len(rows)!=400:raise ValueError('Partial candidate route')
        per=[];choices={key:[] for key in ['baseline','idf12','expanded','idf20']}
        for i,r in enumerate(rows):
            texts=[x['text'] for x in r['candidates']]
            if len(texts)!=20:raise ValueError('Partial20 pool')
            scores=strict_content_overlap_metrics(texts,[targets[i]]*20)['per_sample']
            row={'row':i,'available12':sorted({w for s in scores[:12] for w in s['overlap_counts']}),'available20':sorted({w for s in scores for w in s['overlap_counts']})}
            for key in choices:
                index=r[key+'_index'];text=r[key+'_text']
                if texts[index]!=text:raise ValueError('Selected candidate differs')
                if key!='baseline' and c!='duration_matched' and panels[key]['outputs'][c][i]!=text:raise ValueError('Panel/pool decision differs')
                choices[key].append(text);row[key+'_words']=list(scores[index]['overlap_counts']);row[key+'_tokens']=sum(scores[index]['overlap_counts'].values())
            per.append(row)
        counts={key:Counter(texts) for key,texts in choices.items()}
        def clean(key,i):
            words=choices[key][i].casefold().split()
            return bool(per[i][key+'_words']) and counts[key][choices[key][i]]<5 and not any(a==b for a,b in zip(words,words[1:]))
        summaries={}
        for name,ids in slices.items():
            d={'rows':len(ids),'available_hit_rows12':sum(bool(per[i]['available12']) for i in ids),'available_hit_rows20':sum(bool(per[i]['available20']) for i in ids),
               'available_word_types12':len({w for i in ids for w in per[i]['available12']}),'available_word_types20':len({w for i in ids for w in per[i]['available20']})}
            for key in choices:
                d[key]={'hit_rows':sum(bool(per[i][key+'_words']) for i in ids),'words_hit':sum(per[i][key+'_tokens'] for i in ids),'matched_types':len({w for i in ids for w in per[i][key+'_words']}),'clean_hit_rows':[i for i in ids if clean(key,i)]}
            summaries[name]=d
        result['conditions'][c]={'rows':per,'summary':summaries}
    freq=strict_content_overlap_metrics(panels['idf12']['outputs']['frequency_prior'],targets)['per_sample']
    result['frequency_prior']={name:{'rows':len(ids),'hit_rows':sum(freq[i]['f1']>0 for i in ids),'matched_types':len({w for i in ids for w in freq[i]['overlap_counts']})} for name,ids in slices.items()}
    out=ROOT/'artifacts/NCM-187';out.mkdir(exist_ok=True)
    if (out/'result.json').exists():raise FileExistsError('Preserve completed audit')
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    e=lambda x:html.escape(str(x));body='<!doctype html><meta charset="utf-8"><title>Lexical variety coverage</title><style>body{font:15px/1.5 system-ui;max-width:1400px;margin:30px auto}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}</style><h1>Word availability and selected content</h1><p>'+e(result['interpretation'])+'</p><table><tr><th>Condition / subset</th><th>Available hit rows12 /20</th><th>Available types12 /20</th><th>Actual selector counts</th></tr>'
    for c,d in result['conditions'].items():
        for name,s in d['summary'].items():
            body+='<tr>'+''.join('<td>'+e(x)+'</td>' for x in [c+' / '+name,str(s['available_hit_rows12'])+' / '+str(s['available_hit_rows20']),str(s['available_word_types12'])+' / '+str(s['available_word_types20']),json.dumps({k:s[k] for k in ['baseline','idf12','expanded','idf20']})])+'</tr>'
    (out/'report.html').write_text(body+'</table><p><a href="result.json">Every row/control and clean-hit identity</a></p>');print(json.dumps(result['conditions']['matched']['summary']))

if __name__=='__main__':main()
