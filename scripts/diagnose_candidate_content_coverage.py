#!/usr/bin/env python3
"""Scorer-only candidate availability; never use references for model selection."""
import argparse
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
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')


def validate():
    m=read(ROOT/'experiment-manifests/NCM-169.json')
    if m['experiment_id']!='NCM-169' or m['optimizer']['optimizer_updates'] or m['final_test_opened']:
        raise ValueError('scorer-only boundary changed')
    for p,h in m['sources'].items():
        if sha(ROOT/p)!=h:raise ValueError('source changed: '+p)
    return m


def export():
    m=validate()
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('original artifact export requires ARC')
    for v in m['parents'].values():
        if sha(v['path'])!=v['sha256']:raise ValueError('input changed')
    cache=read(m['parents']['candidate_cache']['path']);panel=read(m['parents']['panel']['path'])
    if cache['seal_sha256']!=m['parents']['seal']['sha256']:raise ValueError('wrong candidate seal')
    if len(panel['targets'])!=400 or any(len(x)!=400 for x in cache['routes'].values()):raise ValueError('partial source')
    routes={}
    for condition,values in cache['routes'].items():
        routes[condition]=[]
        for i,value in enumerate(values):
            if len(value['candidates'])!=4 or [x['cfg_scale'] for x in value['candidates']]!=[0.,.5,1.,2.]:raise ValueError('wrong fixed pool')
            if value['lexical_text']!=panel['outputs'][condition][i]:raise ValueError('source decision/panel identity')
            row={k:v for k,v in value.items() if k!='candidates'}
            row['candidates']=[{k:v for k,v in c.items() if k!='generated_codes'} for c in value['candidates']]
            routes[condition].append(row)
    routes['frequency_prior']=[{'lexical_index':0,'control_index':0,'lexical_text':t,'control_text':t,
        'candidates':[{'text':t,'cfg_scale':None}]} for t in panel['outputs']['frequency_prior']]
    save(ROOT/'artifacts/NCM-169/candidate_texts.json',{'manifest_sha256':sha(ROOT/'experiment-manifests/NCM-169.json'),
        'parent_hashes':{k:v['sha256'] for k,v in m['parents'].items()},'routes':routes,'targets':panel['targets'],'groups':panel['groups'],
        'new_generation':False,'reference_based_ranking':False})
    print('Exported unchanged cached candidate texts and original decisions; no generation or reference-based choice.')


def analyze():
    m=validate();out=ROOT/'artifacts/NCM-169'
    if (out/'result.json').exists():raise FileExistsError('preserve completed diagnostic')
    exported=read(out/'candidate_texts.json');audit=read(ROOT/'artifacts/NCM-138/result.json')
    if sha(ROOT/'artifacts/NCM-138/result.json')!=m['parents']['audit']['sha256']:raise ValueError('frozen audit changed')
    if exported['manifest_sha256']!=sha(ROOT/'experiment-manifests/NCM-169.json'):raise ValueError('export identity changed')
    if exported['parent_hashes']!={k:v['sha256'] for k,v in m['parents'].items()}:raise ValueError('parent hashes changed')
    if exported['targets']!=[r['reference'] for r in audit['rows']] or exported['groups']!=[r['group'] for r in audit['rows']]:raise ValueError('400-row alignment differs')
    frozen=[r['row'] for r in audit['rows'] if r['mode_collision_epochs']>=6];other=[i for i in range(400) if i not in set(frozen)]
    if len(frozen)!=71:raise ValueError('frozen71 differs')
    result={'experiment_id':'NCM-169','status':'COMPLETED_SCORER_ONLY_DIAGNOSTIC','manifest_sha256':sha(ROOT/'experiment-manifests/NCM-169.json'),
        'conditions':{},'direct71_adjacent_repeat_epoch_histogram':{str(k):sum(audit['rows'][i]['repetition_epochs']==k for i in frozen) for k in range(9)},
        'new_generations':0,'optimizer_updates':0,'reference_based_generation_or_ranking':False,'final_test_opened':False,
        'interpretation':'Any-candidate coverage is a scorer-only availability upper bound, not deployable performance or a reference-selected output. No selection weights, outputs, row sets or model are changed.'}
    for condition,rows in exported['routes'].items():
        k=len(rows[0]['candidates']);texts=[c['text'] for row in rows for c in row['candidates']]
        refs=[target for target in exported['targets'] for _ in range(k)]
        scores=strict_content_overlap_metrics(texts,refs)['per_sample']
        scale_counts=[Counter(row['candidates'][j]['text'] for row in rows) for j in range(k)]
        details=[]
        for i,row in enumerate(rows):
            scored=scores[i*k:(i+1)*k];hits=[s['f1']>0 for s in scored]
            def repeated(text):
                words=text.casefold().split();return any(a==b for a,b in zip(words,words[1:]))
            eligible_clean=[hits[j] and scale_counts[j][row['candidates'][j]['text']]<5 and not repeated(row['candidates'][j]['text']) for j in range(k)]
            details.append({'row':i,'group':exported['groups'][i],'any_candidate_content_hit':any(hits),
                'any_clean_candidate_content_hit':any(eligible_clean),'lexical_selected_hit':hits[row['lexical_index']],
                'code_selected_hit':hits[row['control_index']],'greedy_hit':hits[0],
                'unique_candidate_texts':len({c['text'] for c in row['candidates']}),
                'all_candidates_repetitive':all(repeated(c['text']) for c in row['candidates']),
                'candidate_overlap_words':[s['overlap_counts'] for s in scored]})
        def summary(indices):
            keys=['any_candidate_content_hit','any_clean_candidate_content_hit','lexical_selected_hit','code_selected_hit','greedy_hit','all_candidates_repetitive']
            return {'rows':len(indices),**{key:sum(details[i][key] for i in indices) for key in keys},
                'missed_available_content':sum(details[i]['any_candidate_content_hit'] and not details[i]['lexical_selected_hit'] for i in indices),
                'unique_candidate_histogram':{str(j):sum(details[i]['unique_candidate_texts']==j for i in indices) for j in range(1,k+1)}}
        result['conditions'][condition]={'candidate_count':k,'all400':summary(range(400)),'frozen71':summary(frozen),'other329':summary(other),'rows':details}
    save(out/'result.json',result)
    body='<!doctype html><meta charset="utf-8"><title>Can the71 be rescued by ranking?</title><style>body{max-width:1200px;margin:32px auto;padding:0 20px;font:16px/1.5 system-ui}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}</style><h1>Do the existing candidates contain the missing content?</h1><p>Same400 development-exposed rows and frozen71 direct-mode failures. All cached four CFG candidates and original decisions are unchanged. Reference words are consulted only by this scorer; no counterfactual reference-based selection is deployed or reported as model performance.</p><table><tr><th>Condition</th><th>71: any candidate hit</th><th>71: lexical selected hit</th><th>71: any clean candidate hit</th><th>400: any candidate hit</th><th>400: selected hit</th></tr>'
    for condition,s in result['conditions'].items():
        a=s['frozen71'];b=s['all400'];body+='<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in [condition,a['any_candidate_content_hit'],a['lexical_selected_hit'],a['any_clean_candidate_content_hit'],b['any_candidate_content_hit'],b['lexical_selected_hit']])+'</tr>'
    body+='</table><p>Clean candidate means a content hit with no adjacent repetition and no exact-string multiplicity≥5 in that candidate-scale400-row panel. Coverage is an availability diagnostic, not an achieved model score.</p><p>Of the71,41 never repeat adjacent tokens in the eight direct checkpoints. Shared generic-output collapse and adjacent repetition are distinct. Stronger repetition penalties alone cannot create absent content words.</p><p><a href="result.json">All400 rows, every condition, availability and original-choice counts</a></p>'
    (out/'report.html').write_text(body)
    print(json.dumps({k:{'frozen71':v['frozen71'],'all400':v['all400']} for k,v in result['conditions'].items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['export','analyze']);a=p.parse_args()
    {'export':export,'analyze':analyze}[a.mode]()
