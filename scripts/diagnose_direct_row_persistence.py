#!/usr/bin/env python3
"""Scorer-only persistence analysis of eight saved deterministic direct panels."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import html
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brainncm.strict_content_words import strict_content_overlap_metrics, strict_content_tokens
from brainncm.wandb_validation_contract import CONTROLS, panel_metrics, validate_manifest

EPOCHS=list(range(43,51))
DEFINITIONS={
    'mode_collision':'Exact generated string shared by at least5 of400 rows at that epoch; no reference used.',
    'repetition':'At least one adjacent casefold-equal whitespace-word pair.',
    'null_or_mean_equal':'Matched output exactly equals that row\u2019s absent or training-mean output.',
    'hit':'Nonzero core_lexical_v1 strict content-word F1.',
    'persistence':'Count epochs per fixed input row; primary persistent threshold6 of8; also report8 of8.',
    'null':'5000 seed82 independent within-recording row permutations per epoch, preserving all per-epoch flags; descriptive row-exchangeability only.',
    'hit_stratified_null':'Also preserve recording, reference frequency-prior hit status and strict reference-length bin0/1/2-3/4-7/8+; scorer-only.',
    'caveat':'Eight checkpoints of one run are not independent subjects/recordings. These null distributions do not establish a MEG cause or recording-level replication.',
}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def summarize_flags(matrix):
    matrix=np.asarray(matrix,dtype=bool)
    counts=matrix.sum(0);epochs,rows=matrix.shape
    pairs=[]
    for first in range(epochs):
        for second in range(first+1,epochs):
            union=(matrix[first]|matrix[second]).sum()
            pairs.append(float((matrix[first]&matrix[second]).sum()/union) if union else 1.)
    return {'epochs':epochs,'rows':rows,'per_epoch_count':matrix.sum(1).tolist(),
            'row_epoch_count_histogram':{str(k):int((counts==k).sum()) for k in range(epochs+1)},
            'always':int((counts==epochs).sum()),'at_least6':int((counts>=6).sum()),
            'never':int((counts==0).sum()),'ever':int((counts>0).sum()),
            'mean_pairwise_jaccard':float(np.mean(pairs))}


def permutation_summary(flags,strata,draws=5000,seed=82):
    names=list(flags);matrix=np.asarray([flags[n] for n in names],dtype=bool)
    if matrix.ndim!=3 or len(strata)!=matrix.shape[-1]:raise ValueError('flag/stratum shape mismatch')
    rng=np.random.default_rng(seed)
    groups=[np.flatnonzero(np.asarray(strata,dtype=str)==g) for g in sorted(set(strata))]
    null={name:{'always':[],'at_least6':[],'never':[]} for name in names}
    for _ in range(draws):
        permuted=np.empty_like(matrix)
        for epoch in range(matrix.shape[1]):
            permutation=np.arange(matrix.shape[-1])
            for rows in groups:permutation[rows]=rng.permutation(rows)
            permuted[:,epoch,:]=matrix[:,epoch,permutation]
        counts=permuted.sum(1)
        statistics={'always':(counts==matrix.shape[1]).sum(1),'at_least6':(counts>=6).sum(1),'never':(counts==0).sum(1)}
        for k,name in enumerate(names):
            for statistic,values in statistics.items():null[name][statistic].append(int(values[k]))
    output={}
    for name in names:
        observed=summarize_flags(flags[name]);output[name]={}
        for statistic,values in null[name].items():
            vv=np.asarray(values)
            output[name][statistic]={'observed':observed[statistic],'null_mean':float(vv.mean()),
                'null_95_range':np.quantile(vv,[.025,.975]).tolist(),
                'descriptive_upper_tail_fraction':float((1+(vv>=observed[statistic]).sum())/(draws+1))}
    return output


def register():
    output=ROOT/'experiment-manifests/NCM-138.json'
    if output.exists():raise FileExistsError(output)
    root=ROOT/'artifacts/NCM-138'
    paths=[root/f'inputs/held_full_400_epoch_{e:03d}.json' for e in EPOCHS]
    if not all(p.is_file() for p in paths):raise ValueError('missing prespecified saved panels')
    m={'schema':'brainncm_experiment_v1','experiment_id':'NCM-138','stage':'scorer-only-row-persistence',
       'status':'REGISTERED','registration_date':'2026-11-02',
       'user_authorization':'User asks whether the same sentences always collapse in the main direct arm and how to improve it.',
       'question':'Do fixed input rows repeatedly enter generic exact-output modes or repetition, and do the same generated strings recur across deterministic epochs43-50?',
       'principal_change':'Offline longitudinal scoring only; no new model generation, fitting, calibration, sampling weights or checkpoint selection.',
       'artifact_root':str(root),'no_exact_generation':True,'test_lock_state':'LOCKED_UNAVAILABLE',
       'data':{'rows':400,'role':'development-exposed historical panel','epochs':EPOCHS,
               'dropout_active_NCM055_epochs_excluded':True,'references':'scorer-only descriptive strata/examples'},
       'definitions':DEFINITIONS,'controls':list(CONTROLS),
       'parents':{'epoch_'+str(e):{'path':str(p),'sha256':sha(p)} for e,p in zip(EPOCHS,paths)},
       'sources':{relative:sha(ROOT/relative) for relative in ['scripts/diagnose_direct_row_persistence.py',
           'brainncm/strict_content_words.py','brainncm/wandb_validation_contract.py','brainncm/collapse_diagnostics.py',
           'experiment-manifests/NCM-069.json']},
       'trainable_parameters':[],'optimizer':{'optimizer_updates':0},
       'primary_metric':'Original generated strict F1 minus strongest control unchanged; persistence statistics are descriptive diagnostics.',
       'completion_gate':'All8 epochs,400 aligned rows,all6 conditions,per-row persistence,null comparisons and deterministic good/medium/bad examples.',
       'selection_rule':'No selection or alteration of the direct baseline or current training; no validation row IDs become training weights.',
       'wandb':{'entry_role':'disabled','reason':'Offline analysis; preserve the single existing direct experiment entry.'},
       'final_test_opened':False}
    validate_manifest(m);dump(output,m)
    print('REGISTERED NCM-138 '+sha(output))


def validate(path):
    m=json.loads(path.read_text());validate_manifest(m)
    if m['experiment_id']!='NCM-138' or m['definitions']!=DEFINITIONS or m['data']['epochs']!=EPOCHS:
        raise ValueError('diagnostic recipe changed')
    if m['trainable_parameters'] or m['final_test_opened'] or m['test_lock_state']!='LOCKED_UNAVAILABLE':
        raise ValueError('fitting/test boundary changed')
    for relative,digest in m['sources'].items():
        if sha(ROOT/relative)!=digest:raise ValueError('source changed: '+relative)
    panels={}
    for epoch in EPOCHS:
        parent=m['parents']['epoch_'+str(epoch)];p=Path(parent['path'])
        if sha(p)!=parent['sha256']:raise ValueError('saved generation changed')
        value=json.loads(p.read_text())
        if value['epoch']!=epoch or len(value['targets'])!=400 or set(value['outputs'])!=set(CONTROLS):raise ValueError('wrong panel')
        if any(len(rows)!=400 for rows in value['outputs'].values()):raise ValueError('partial condition')
        panels[epoch]=value
    first=panels[EPOCHS[0]]
    if any((p['groups'],p['targets'])!=(first['groups'],first['targets']) for p in panels.values()):
        raise ValueError('row identity or order differs across epochs')
    parent_hash=sha(ROOT/'experiment-manifests/NCM-069.json')
    if any(p.get('manifest_sha256')!=parent_hash for p in panels.values()):raise ValueError('wrong direct lineage')
    return m,panels


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true')
    p.add_argument('--manifest',type=Path,default=ROOT/'experiment-manifests/NCM-138.json')
    a=p.parse_args()
    if a.register:register();return
    m,panels=validate(a.manifest);root=Path(m['artifact_root'])
    if (root/'result.json').exists():raise FileExistsError('diagnostic already completed')
    first=panels[43];groups=first['groups'];targets=first['targets']
    metrics={e:panel_metrics(panels[e],'validation400',expected_rows=400) for e in EPOCHS}
    strict={e:{c:strict_content_overlap_metrics(panels[e]['outputs'][c],targets)['per_sample'] for c in CONTROLS} for e in EPOCHS}
    frequencies={e:Counter(panels[e]['outputs']['matched']) for e in EPOCHS}
    flags={key:[] for key in ['mode_collision','repetition','null_or_mean_equal','hit','shuffled_hit']}
    def repeat(text):
        tokens=text.split();return sum(a.casefold()==b.casefold() for a,b in zip(tokens,tokens[1:]))
    for epoch in EPOCHS:
        outputs=panels[epoch]['outputs'];matched=outputs['matched']
        flags['mode_collision'].append([frequencies[epoch][text]>=5 for text in matched])
        flags['repetition'].append([repeat(text)>0 for text in matched])
        flags['null_or_mean_equal'].append([text==outputs['absent'][i] or text==outputs['mean_prediction'][i] for i,text in enumerate(matched)])
        flags['hit'].append([r['f1']>0 for r in strict[epoch]['matched']])
        flags['shuffled_hit'].append([r['f1']>0 for r in strict[epoch]['shuffled']])
    summaries={name:summarize_flags(value) for name,value in flags.items()}
    null=permutation_summary(flags,groups)
    def length_bin(text):
        n=len(strict_content_tokens(text));return 0 if n==0 else 1 if n==1 else 2 if n<=3 else 3 if n<=7 else 4
    strata=[g+'|priorhit='+str(strict[43]['frequency_prior'][i]['f1']>0)+'|lengthbin='+str(length_bin(targets[i])) for i,g in enumerate(groups)]
    conditional_null=permutation_summary({n:flags[n] for n in ['hit','shuffled_hit']},strata)
    array={n:np.asarray(v,dtype=bool) for n,v in flags.items()}
    rows=[]
    for i,target in enumerate(targets):
        row={'row':i,'group':groups[i],'reference':target,'reference_strict_words':strict_content_tokens(target),
             'prior_hit':strict[43]['frequency_prior'][i]['f1']>0,
             'distinct_generated_strings':len({panels[e]['outputs']['matched'][i] for e in EPOCHS}),
             **{n+'_epochs':int(v[:,i].sum()) for n,v in array.items()},
             'epochs':{str(e):{'output':panels[e]['outputs']['matched'][i],
                 'output_multiplicity':frequencies[e][panels[e]['outputs']['matched'][i]],
                 'strict_f1':strict[e]['matched'][i]['f1'],'overlap_counts':strict[e]['matched'][i]['overlap_counts']}
                 for e in EPOCHS}}
        rows.append(row)
    modes=Counter(text for e in EPOCHS for text in panels[e]['outputs']['matched'])
    modes_table=[]
    for text,occurrences in sorted(modes.items(),key=lambda item:(-item[1],item[0]))[:20]:
        indices=sorted({i for e in EPOCHS for i,t in enumerate(panels[e]['outputs']['matched']) if t==text})
        modes_table.append({'text':text,'row_epoch_occurrences':occurrences,'distinct_input_rows':len(indices),
                            'epoch_counts':{str(e):frequencies[e][text] for e in EPOCHS},'input_rows':indices})
    examples={}
    for epoch in EPOCHS:
        scores=strict[epoch]['matched'];order=sorted(range(400),key=lambda i:(-scores[i]['f1'],i))
        bad=sorted((i for i in order if scores[i]['f1']==0),key=lambda i:(-repeat(panels[epoch]['outputs']['matched'][i]),i))[:2]
        examples[str(epoch)]=[{'label':label,'row':i,'reference':targets[i],'generation':panels[epoch]['outputs']['matched'][i],
            'strict_f1':scores[i]['f1'],'overlap_counts':scores[i]['overlap_counts']}
            for label,indices in [('good',order[:2]),('medium',order[199:201]),('bad',bad)] for i in indices]
    shared={}
    for name in ['mode_collision','repetition','null_or_mean_equal']:
        selected=array[name].sum(0)>=6
        shared[name]={'rows':int(selected.sum()),'never_hit_rows':int((selected&(array['hit'].sum(0)==0)).sum()),
                      'matched_hits_in_all_selected_row_epochs':int(array['hit'][:,selected].sum()),
                      'shuffled_hits_in_all_selected_row_epochs':int(array['shuffled_hit'][:,selected].sum())}
    result={'experiment_id':'NCM-138','status':'COMPLETED_HISTORICAL_DIAGNOSTIC','manifest_sha256':sha(a.manifest),
            'definitions':DEFINITIONS,'metrics':metrics,'persistence':summaries,'recording_conditioned_null':null,
            'reference_stratified_hit_null':conditional_null,'persistent_collapse_content':shared,
            'distinct_strings_per_input_histogram':dict(sorted(Counter(r['distinct_generated_strings'] for r in rows).items())),
            'top_recurring_outputs':modes_table,'examples':examples,'rows':rows,'final_test_opened':False,
            'model_generation_performed':False,'scientific_promotion':False}
    dump(root/'result.json',result)
    with (root/'row_persistence.csv').open('w',newline='') as f:
        columns=['row','group','reference','prior_hit','distinct_generated_strings',*[n+'_epochs' for n in flags]]
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        writer.writerows({k:r[k] for k in columns} for r in rows)
    esc=lambda v:html.escape(str(v))
    body='<!doctype html><meta charset="utf-8"><title>Direct persistent collapse</title><style>body{max-width:1350px;margin:32px auto;font:15px/1.5 system-ui}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}.note{background:#eef2f6;padding:16px}details{margin:20px 0}</style><h1>Direct: persistent collapse, epochs43–50</h1><p class="note">Offline scoring of eight saved deterministic400-row development panels. No training or generation. No protected test opened. These checkpoints are correlated; the permutation results are descriptive, conditional on observed recording/epoch rates.</p>'
    body+='<h2>Per-epoch metrics</h2><table><tr><th>Epoch</th><th>F1</th><th>Rows hit</th><th>Words/types hit</th><th>Unique outputs</th><th>Rows in ≥5-way modes</th><th>Repetitive rows</th></tr>'
    for e in EPOCHS:
        mm=metrics[e];k=lambda n:mm['validation400/'+n]
        vals=[e,f'{k("f1_content"):.6f}',f'{k("rows_hit")}/400 ({100*k("rows_hit_fraction"):.2f}%)',f'{k("words_hit")}/{k("different_words_hit")}',k('collapse_unique_outputs'),summaries['mode_collision']['per_epoch_count'][e-43],summaries['repetition']['per_epoch_count'][e-43]]
        body+='<tr>'+''.join('<td>'+esc(v)+'</td>' for v in vals)+'</tr>'
    body+='</table><h2>Same rows across epochs?</h2><table><tr><th>Flag</th><th>Always8/8</th><th>≥6/8</th><th>≥6 null mean [95% range]</th><th>Never</th></tr>'
    for name,summary in summaries.items():
        n=null[name]['at_least6'];vals=[name,summary['always'],summary['at_least6'],f'{n["null_mean"]:.2f} {n["null_95_range"]}',summary['never']]
        body+='<tr>'+''.join('<td>'+esc(v)+'</td>' for v in vals)+'</tr>'
    body+='</table><p>Hit persistence is also compared against the scorer-only reference-stratified null in result.json. A no-hit row is not automatically a collapsed row.</p><h2>Recurring exact generated sentences</h2><table><tr><th>Generation</th><th>Occurrences /3200</th><th>Distinct MEG rows</th><th>Epoch counts43…50</th></tr>'
    for mode in modes_table:body+='<tr>'+''.join('<td>'+esc(v)+'</td>' for v in [mode['text'],mode['row_epoch_occurrences'],mode['distinct_input_rows'],list(mode['epoch_counts'].values())])+'</tr>'
    body+='</table><h2>Fixed generation examples</h2><p>For every epoch: two highest strict-F1 rows, ranks200/201 in descending F1, two zero-F1 rows with most adjacent repeated whitespace words; ties by original zero-based row index. “Good” means highest F1 in that panel.</p>'
    for e,items in examples.items():
        body+='<details><summary>Epoch'+e+'</summary><table><tr><th>Label/row</th><th>Reference</th><th>Generation</th><th>Overlap/F1</th></tr>'
        for x in items:body+='<tr>'+''.join('<td>'+esc(v)+'</td>' for v in [x['label']+'/'+str(x['row']),x['reference'],x['generation'],str(x['overlap_counts'])+' / '+str(x['strict_f1'])])+'</tr>'
        body+='</table></details>'
    body+='<p><a href="result.json">Complete metrics, null results, every row and provenance</a> · <a href="row_persistence.csv">Row summary CSV</a></p>'
    (root/'report.html').write_text(body)
    print(json.dumps({k:result[k] for k in ['persistence','recording_conditioned_null','reference_stratified_hit_null','persistent_collapse_content','distinct_strings_per_input_histogram','top_recurring_outputs']},indent=2))


if __name__=='__main__':main()
