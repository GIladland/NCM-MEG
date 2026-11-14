#!/usr/bin/env python3
"""Scorer-only comparison of persistent rows and output modes across runs."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from brainncm.strict_content_words import strict_content_overlap_metrics, strict_content_tokens
from brainncm.wandb_validation_contract import CONTROLS, panel_metrics, validate_manifest

LABELS={'direct':'Direct','temporal_cross_attention':'Temporal cross-attention',
        'temporal_soft_prefix':'Temporal prefix','temporal_margin':'Temporal margin',
        'prefix10':'Prefix-only10s','bilateral5s':'Bilateral5s (closed)',
        'plain_moth':'Plain MOTH','indicator_moth':'Indicator MOTH',
        'content_only':'Content-only (ongoing)','legacy56':'Legacy56'}
POLICY={
    'windows':'Latest8 complete consecutive epoch panels per run at the frozen inventory cutoff; different budgets/stages remain descriptive.',
    'primary_population':'Identical ordered400 development-exposed rows; legacy excluded from this matrix.',
    'legacy_population':'Separate exact94 (group,target) projection for all runs including legacy425; never mix425/400 denominators.',
    'legacy_controls':'Retain each lineage\u2019s original control assignments; only matched row identities are directly aligned across different source panels.',
    'mode_collision_400':'Exact output shared by>=5 rows within that400-row panel.',
    'mode_collision_94':'Exact output shared by>=2 rows within the identical94-row projection for every compared run.',
    'persistence':'Mode collision on>=6 of8 epochs. Repetition, no-content-hit and stable exact strings reported separately.',
    'direct_error_slice':'The exact71 rows from frozen NCM-138, used for scoring only.',
    'content_recovery':'Report hits on>=1 and>=2 epochs; clean recovery requires content hit, no mode collision and no adjacent repetition on>=2 epochs.',
    'null':'5000 seed82 independent per-run within-recording row permutations, preserving each run\u2019s persistent-set size within recording; descriptive only.',
    'degenerate_runs':'A run with all rows persistent carries no row-specific overlap evidence; observed overlap is interpreted against its baseline rate.',
    'output_comparison':'Exact string agreement primary; sorted unique strict generated-word signatures supplementary, with empty signatures separate.',
    'caveats':'Shared initialization/decoder, different optimization budgets and correlated checkpoints prevent causal attribution or independent-recording claims.',
}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):Path(path).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def project_common_rows(panel,keys):
    lookup={}
    for i,key in enumerate(zip(panel['groups'],panel['targets'])):
        lookup.setdefault(key,[]).append(i)
    if any(key not in lookup for key in keys):raise ValueError('missing exact common row')
    if any(len(lookup[key])!=1 for key in keys):raise ValueError('ambiguous group/target mapping')
    indices=[lookup[key][0] for key in keys]
    return {'epoch':panel['epoch'],'update':panel.get('update',panel.get('global_step')),
            'targets':[panel['targets'][i] for i in indices],'groups':[panel['groups'][i] for i in indices],
            'outputs':{c:[rows[i] for i in indices] for c,rows in panel['outputs'].items()}}


def repeated_pairs(text):
    words=text.casefold().split();return sum(a==b for a,b in zip(words,words[1:]))


def event_flags(panel,multiplicity):
    texts=panel['outputs']['matched'];counts=Counter(texts)
    scores=strict_content_overlap_metrics(texts,panel['targets'])['per_sample']
    return {'mode':np.array([counts[t]>=multiplicity for t in texts]),
            'repeat':np.array([repeated_pairs(t)>0 for t in texts]),
            'hit':np.array([r['f1']>0 for r in scores]),'strict_rows':scores}


def overlap_null(flags,groups,draws=5000,seed=82):
    flags=np.asarray(flags,dtype=bool);size=flags.sum(1)
    # int16 avoids uint8 overflow when a degenerate run covers all400 rows.
    observed=flags.astype(np.int16)@flags.astype(np.int16).T
    strata=[np.flatnonzero(np.asarray(groups)==g) for g in sorted(set(groups))]
    expected=np.zeros((len(flags),len(flags)),dtype=float)
    for ids in strata:
        counts=flags[:,ids].sum(1);expected+=np.outer(counts,counts)/len(ids)
    np.fill_diagonal(expected,size)
    rng=np.random.default_rng(seed);null=np.empty((draws,len(flags),len(flags)),dtype=np.int16)
    for draw in range(draws):
        permuted=np.empty_like(flags)
        for run in range(len(flags)):
            permutation=np.arange(flags.shape[1])
            for ids in strata:permutation[ids]=rng.permutation(ids)
            permuted[run]=flags[run,permutation]
        values=permuted.astype(np.int16);null[draw]=values@values.T
    bounds=np.quantile(null,[.025,.975],axis=0)
    return observed,expected,bounds


def fixed_examples(panel,scores):
    n=len(scores);order=sorted(range(n),key=lambda i:(-scores[i]['f1'],i))
    bad=sorted((i for i in order if scores[i]['f1']==0),key=lambda i:(-repeated_pairs(panel['outputs']['matched'][i]),i))[:2]
    middle=order[n//2-1:n//2+1]
    return [{'label':label,'row':i,'reference':panel['targets'][i],'generation':panel['outputs']['matched'][i],
             'strict_f1':scores[i]['f1'],'overlap_counts':scores[i]['overlap_counts']}
            for label,indices in [('good',order[:2]),('medium',middle),('bad',bad)] for i in indices]


def window_summary(panels,multiplicity,prefix):
    n=len(panels[0]['targets']);events=[event_flags(p,multiplicity) for p in panels]
    arrays={key:np.stack([e[key] for e in events]) for key in ['mode','repeat','hit']}
    texts=np.asarray([p['outputs']['matched'] for p in panels],dtype=object)
    dominant=[];support=[]
    for i in range(n):
        counts=Counter(texts[:,i]);top=max(counts,key=counts.get)
        dominant.append(top);support.append(counts[top])
    generated_words=Counter(word for row in texts for text in row for word in strict_content_tokens(text))
    matched_words=Counter()
    for event in events:
        for row in event['strict_rows']:matched_words.update(row['overlap_counts'])
    mode_counts=Counter(text for row in texts for text in row)
    common=[{'text':text,'occurrences':count,
             'distinct_input_rows':sum(any(t==text for t in texts[:,i]) for i in range(n))}
            for text,count in sorted(mode_counts.items(),key=lambda x:(-x[1],x[0]))[:10]]
    counts={key:array.sum(0) for key,array in arrays.items()}
    summary={'epochs':[p['epoch'] for p in panels],'rows':n,
        'metrics_by_epoch':{str(p['epoch']):panel_metrics(p,prefix,expected_rows=n) for p in panels},
        'persistent_mode_rows':int((counts['mode']>=6).sum()),'always_mode_rows':int((counts['mode']==8).sum()),
        'persistent_repetitive_rows':int((counts['repeat']>=6).sum()),'never_hit_rows':int((counts['hit']==0).sum()),
        'ever_hit_rows':int((counts['hit']>0).sum()),'hit_at_least2_epochs':int((counts['hit']>=2).sum()),
        'same_exact_output_all8':sum(len(set(texts[:,i]))==1 for i in range(n)),
        'same_exact_wrong_output_all8':sum(len(set(texts[:,i]))==1 and counts['hit'][i]==0 for i in range(n)),
        'mode_epoch_histogram':{str(k):int((counts['mode']==k).sum()) for k in range(9)},
        'top_recurring_outputs':common,'decoded_content_vocabulary_size':len(generated_words),
        'matched_content_vocabulary_size':len(matched_words),'matched_word_counts':dict(matched_words),
        'examples_by_epoch':{str(p['epoch']):fixed_examples(p,e['strict_rows']) for p,e in zip(panels,events)}}
    return summary,arrays,dominant,np.asarray(support),counts


def analyze_scope(panels_by_arm,multiplicity,prefix,direct_slice=None):
    names=list(panels_by_arm);first=panels_by_arm[names[0]][0]
    groups=first['groups'];n=len(groups);summaries={};private={}
    for name,panels in panels_by_arm.items():
        if len(panels)!=8 or any((p['groups'],p['targets'])!=(groups,first['targets']) for p in panels):
            raise ValueError('unaligned or incomplete comparison window')
        summary,arrays,dominant,support,counts=window_summary(panels,multiplicity,prefix)
        summaries[name]=summary;private[name]=(arrays,dominant,support,counts)
        if direct_slice is not None:
            indices=np.asarray(direct_slice,dtype=int)
            clean=((arrays['hit'])&~arrays['mode']&~arrays['repeat']).sum(0)
            summary['direct_error_slice']={'rows':len(indices),
                'still_persistent_mode':int((counts['mode'][indices]>=6).sum()),
                'ever_hit':int((counts['hit'][indices]>0).sum()),
                'hit_at_least2_epochs':int((counts['hit'][indices]>=2).sum()),
                'clean_hit_at_least2_epochs':int((clean[indices]>=2).sum()),
                'hit_at_least2_row_ids':indices[counts['hit'][indices]>=2].tolist(),
                'clean_hit_at_least2_row_ids':indices[clean[indices]>=2].tolist()}
    flags=np.stack([private[name][3]['mode']>=6 for name in names])
    observed,expected,bounds=overlap_null(flags,groups)
    pairwise={}
    for i,left in enumerate(names):
        pairwise[left]={}
        for j,right in enumerate(names):
            size_left=int(flags[i].sum());size_right=int(flags[j].sum());intersection=int(observed[i,j])
            union=size_left+size_right-intersection
            denom=min(size_left,size_right)-expected[i,j]
            aa,ad,asupport,ac=private[left];bb,bd,bsupport,bc=private[right]
            stable_wrong=(asupport>=6)&(bsupport>=6)&(ac['hit']==0)&(bc['hit']==0)
            exact=sum(bool(stable_wrong[k]) and ad[k]==bd[k] for k in range(n))
            semantic=empty=0
            for k in np.flatnonzero(stable_wrong):
                one=set(strict_content_tokens(ad[k]));two=set(strict_content_tokens(bd[k]))
                if one==two:
                    if one:semantic+=1
                    else:empty+=1
            pairwise[left][right]={'persistent_intersection':intersection,
                'expected_within_recording_intersection':float(expected[i,j]),
                'descriptive_null_95_range':bounds[:,i,j].tolist(),
                'jaccard':intersection/union if union else None,
                'adjusted_overlap':float((intersection-expected[i,j])/denom) if denom>1e-9 else None,
                'uninformative_all_rows':size_left==n or size_right==n,
                'same_stable_wrong_exact_string':exact,'same_stable_wrong_nonempty_content_signature':semantic,
                'both_stable_wrong_empty_content_signature':empty}
    informative=[name for name in names if summaries[name]['persistent_mode_rows']<n]
    persistent=np.stack([private[name][3]['mode']>=6 for name in informative])
    never=np.stack([private[name][3]['hit']==0 for name in informative])
    rows=[]
    for i,target in enumerate(first['targets']):
        details={name:{'mode_epochs':int(private[name][3]['mode'][i]),'hit_epochs':int(private[name][3]['hit'][i]),
                       'repetitive_epochs':int(private[name][3]['repeat'][i]),
                       'dominant_generation':private[name][1][i],'dominant_generation_epochs':int(private[name][2][i])}
                 for name in names}
        rows.append({'row':i,'group':groups[i],'reference':target,
            'persistent_methods':[name for name in informative if details[name]['mode_epochs']>=6],
            'ever_hit_methods':[name for name in informative if details[name]['hit_epochs']>0],
            'methods':details})
    return {'rows':n,'mode_multiplicity_threshold':multiplicity,'methods':summaries,'pairwise':pairwise,
            'non_global_collapse_methods':informative,
            'persistent_in_all_non_global_methods':int(persistent.all(0).sum()),
            'never_hit_in_any_non_global_method':int(never.all(0).sum()),
            'persistent_method_count_histogram':{str(k):int((persistent.sum(0)==k).sum()) for k in range(len(informative)+1)},
            'row_details':rows}


def register():
    path=ROOT/'experiment-manifests/NCM-140.json'
    if path.exists():raise FileExistsError(path)
    root=ROOT/'artifacts/NCM-140';inventory=json.loads((root/'inventory.json').read_text())
    m={'schema':'brainncm_experiment_v1','experiment_id':'NCM-140','stage':'scorer-only-cross-run-persistence',
       'status':'REGISTERED','registration_date':'2026-11-02','artifact_root':str(root),
       'user_authorization':'User asks to check other runs for the same collapse.',
       'question':'Are the same input rows and generic generated defaults persistently wrong across the registered methods?',
       'principal_change':'CPU-only aligned longitudinal scoring of saved generations across runs; no model/training/decoding change.',
       'policy':POLICY,'inventory_sha256':sha(root/'inventory.json'),
       'sources':{relative:sha(ROOT/relative) for relative in ['scripts/compare_cross_run_persistence.py',
          'scripts/stage_cross_run_persistence.py','brainncm/strict_content_words.py',
          'brainncm/wandb_validation_contract.py','brainncm/collapse_diagnostics.py']},
       'reference_audit_sha256':sha(ROOT/'artifacts/NCM-138/result.json'),
       'controls':list(CONTROLS),'trainable_parameters':[],'optimizer':{'optimizer_updates':0},
       'no_exact_generation':True,'test_lock_state':'LOCKED_UNAVAILABLE','final_test_opened':False,
       'primary_metric':'Original full-population generated strict F1 minus strongest control unchanged; overlap is descriptive.',
       'completion_gate':'All eligible frozen8-epoch windows, all controls, exact400 and separate94 alignment, overlap nulls, fixed examples and explicit unavailable arms.',
       'selection_rule':'No generation/model selection, row filtering or adaptive training from these development identities.',
       'wandb':{'entry_role':'disabled','reason':'Scorer-only analysis; retain existing one-entry-per-arm W&B identities.'}}
    validate_manifest(m);dump(path,m);print('REGISTERED NCM-140 '+sha(path))


def load_inputs(manifest):
    root=Path(manifest['artifact_root']);inventory_path=root/'inventory.json'
    if sha(inventory_path)!=manifest['inventory_sha256'] or manifest['policy']!=POLICY:raise ValueError('inventory/policy changed')
    validate_manifest(manifest)
    if manifest['trainable_parameters'] or manifest['final_test_opened'] or manifest['test_lock_state']!='LOCKED_UNAVAILABLE':raise ValueError('scorer/test boundary changed')
    for relative,digest in manifest['sources'].items():
        if sha(ROOT/relative)!=digest:raise ValueError('source changed: '+relative)
    audit_path=ROOT/'artifacts/NCM-138/result.json'
    if sha(audit_path)!=manifest['reference_audit_sha256']:raise ValueError('original fixed error slice changed')
    audit=json.loads(audit_path.read_text());inventory=json.loads(inventory_path.read_text());panels={}
    for eid,record in inventory['manifests'].items():
        if sha(root/record['path'])!=record['sha256']:raise ValueError('original generation manifest changed')
    for name,description in inventory['arms'].items():
        if description['status']!='AVAILABLE_FULL_WINDOW':continue
        epochs=description['window_epochs']
        if epochs!=list(range(epochs[-1]-7,epochs[-1]+1)):raise ValueError('nonconsecutive window')
        values=[]
        for record in description['files']:
            path=root/record['path']
            if sha(path)!=record['sha256']:raise ValueError('saved input changed')
            panel=json.loads(path.read_text());n=description['native_rows']
            if len(panel['targets'])!=n or set(panel['outputs'])!=set(CONTROLS) or any(len(t)!=n for t in panel['outputs'].values()):raise ValueError('incomplete panel')
            if panel['epoch']!=record['epoch'] or panel.get('manifest_sha256')!=inventory['manifests'][record['experiment_id']]['sha256']:
                raise ValueError('generation lineage mismatch: '+str(path))
            values.append(panel)
        panels[name]=values
    if 'direct' not in panels:raise ValueError('missing direct reference')
    expected=([r['group'] for r in audit['rows']],[r['reference'] for r in audit['rows']])
    for name,values in panels.items():
        if name!='legacy56' and any((p['groups'],p['targets'])!=expected for p in values):raise ValueError('400-row alignment differs: '+name)
    return inventory,panels,audit


def render(result,path):
    esc=lambda v:html.escape(str(v))
    body='<!doctype html><meta charset="utf-8"><title>Cross-run persistent collapse</title><style>body{max-width:1600px;margin:30px auto;padding:0 18px;font:15px/1.5 system-ui}table{border-collapse:collapse;width:100%;margin:18px 0}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}.note{background:#edf2f6;padding:14px}.matrix{font-size:12px}.matrix th{max-width:120px}details{margin:16px 0}a{color:#195c91}</style><h1>Is collapse shared across runs?</h1><p class="note">Saved generations only. The400 rows are development-exposed. Each run uses its latest8 complete epochs at the frozen cutoff; budgets and architectures differ. Shared ancestors and correlated checkpoints prevent causal attribution. Bilateral5s is globally collapsed and supplies no row-specific overlap evidence. Legacy is compared only on the separately aligned94 rows. Original control assignments are preserved; only matched row identities are directly aligned across different source panels.</p>'
    for scope,prefix in [('primary400','validation400'),('common94','validation94')]:
        data=result[scope];n=data['rows'];body+=f'<h2>{scope}: same {n} rows</h2><p>Mode means exact output shared by≥{data["mode_multiplicity_threshold"]} rows; persistent means≥6/8 epochs.</p>'
        body+='<table><tr><th>Run/window</th><th>Final complete epoch F1</th><th>Hit rows</th><th>Words/types</th><th>Unique</th><th>Persistent modes</th><th>Direct71 overlap / hit≥2 / clean hit≥2</th></tr>'
        for name,summary in data['methods'].items():
            epoch=summary['epochs'][-1];metrics=summary['metrics_by_epoch'][str(epoch)];k=lambda v:metrics[prefix+'/'+v]
            sl=summary.get('direct_error_slice');slice_text=(f'{sl["still_persistent_mode"]} / {sl["hit_at_least2_epochs"]} / {sl["clean_hit_at_least2_epochs"]}' if sl else 'separate94 population')
            values=[LABELS[name]+' · '+str(summary['epochs'][0])+'–'+str(epoch),f'{k("f1_content"):.6f}',
                f'{k("rows_hit")}/{n} ({100*k("rows_hit_fraction"):.2f}%)',f'{k("words_hit")}/{k("different_words_hit")}',
                k('collapse_unique_outputs'),f'{summary["persistent_mode_rows"]}/{n}',slice_text]
            body+='<tr>'+''.join('<td>'+esc(v)+'</td>' for v in values)+'</tr>'
        body+='</table><p>Direct71 columns: still persistently in a shared mode; strict hits on≥2 epochs; clean strict hits on≥2 epochs. A clean hit has no shared-mode collision or adjacent repetition at that epoch.</p>'
        body+='<h3>Persistent-row intersections: observed / expected within recording</h3><p>Hover for Jaccard and descriptive95% null range. Overlap with an all-row collapse is uninformative.</p><table class="matrix"><tr><th></th>'+''.join('<th>'+esc(LABELS[name])+'</th>' for name in data['methods'])+'</tr>'
        for left in data['methods']:
            body+='<tr><th>'+esc(LABELS[left])+'</th>'
            for right in data['methods']:
                p=data['pairwise'][left][right];title=f'Jaccard {p["jaccard"]}; null95 {p["descriptive_null_95_range"]}; all-row uninformative {p["uninformative_all_rows"]}'
                body+='<td title="'+esc(title)+'">'+str(p['persistent_intersection'])+' / '+f'{p["expected_within_recording_intersection"]:.1f}'+'</td>'
            body+='</tr>'
        body+='</table><p>Persistent in every non-globally-collapsed method: '+str(data['persistent_in_all_non_global_methods'])+'/'+str(n)+'. Never a literal hit in any of those methods across their windows: '+str(data['never_hit_in_any_non_global_method'])+'/'+str(n)+'. No-hit and mode collapse are distinct.</p>'
        for name,summary in data['methods'].items():
            body+='<details><summary>'+esc(LABELS[name])+': recurring outputs and deterministic examples</summary><table><tr><th>Generation</th><th>Occurrences /'+str(8*n)+'</th><th>Distinct inputs</th></tr>'
            for row in summary['top_recurring_outputs'][:5]:body+='<tr>'+''.join('<td>'+esc(v)+'</td>' for v in [row['text'],row['occurrences'],row['distinct_input_rows']])+'</tr>'
            body+='</table><p>Examples: two highest strict F1, two middle-ranked, two zero-F1 rows with most adjacent repetitions; ties by original row index. All windows/controls retained in result.json.</p>'
            for epoch,examples in summary['examples_by_epoch'].items():
                body+='<details><summary>Epoch'+epoch+'</summary><table><tr><th>Label/row</th><th>Reference</th><th>Generation</th><th>Overlap/F1</th></tr>'
                for x in examples:body+='<tr>'+''.join('<td>'+esc(v)+'</td>' for v in [x['label']+'/'+str(x['row']),x['reference'],x['generation'],str(x['overlap_counts'])+' / '+str(x['strict_f1'])])+'</tr>'
                body+='</table></details>'
            body+='</details>'
    body+='<h2>Unavailable at cutoff</h2><pre>'+esc(json.dumps(result['unavailable'],indent=2))+'</pre><p><a href="result.json">Every row, all canonical metrics, overlap nulls, sources and output-word evidence</a></p>'
    path.write_text(body)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');a=p.parse_args()
    if a.register:register();return
    manifest_path=ROOT/'experiment-manifests/NCM-140.json';m=json.loads(manifest_path.read_text())
    inventory,panels,audit=load_inputs(m);root=Path(m['artifact_root'])
    if (root/'result.json').exists():raise FileExistsError('comparison already complete')
    primary={name:p for name,p in panels.items() if name!='legacy56'}
    direct_rows=[r['row'] for r in audit['rows'] if r['mode_collision_epochs']>=6]
    primary_result=analyze_scope(primary,5,'validation400',direct_rows)
    if primary_result['methods']['direct']['persistent_mode_rows']!=71:raise ValueError('direct reference set no longer matches original audit')
    keys=[(g,t) for g,t in zip(primary['direct'][0]['groups'],primary['direct'][0]['targets'])
          if g.split(':')[2]=='Sherlock1' and g.split(':')[1] in {'11','12'}]
    if len(keys)!=94:raise ValueError('wrong94 population')
    common={name:[project_common_rows(p,keys) for p in values] for name,values in panels.items()}
    small=analyze_scope(common,2,'validation94')
    result={'experiment_id':'NCM-140','status':'COMPLETED_HISTORICAL_DIAGNOSTIC','manifest_sha256':sha(manifest_path),
            'inventory_sha256':m['inventory_sha256'],'frozen_at_utc':inventory['frozen_at_utc'],'policy':POLICY,
            'primary400':primary_result,'common94':small,'unavailable':{
                'epoch_series':{name:value['status'] for name,value in inventory['arms'].items() if value['status']!='AVAILABLE_FULL_WINDOW'},
                'new_decoding_checkpoints':inventory['single_checkpoints']},
            'optimizer_updates':0,'new_generations':0,'formal_scientific_pass':False,'final_test_opened':False}
    dump(root/'result.json',result);render(result,root/'report.html')
    compact={'status':result['status'],'cutoff':result['frozen_at_utc'],
             'primary400':{k:{key:v[key] for key in ['epochs','persistent_mode_rows','ever_hit_rows','same_exact_wrong_output_all8','direct_error_slice']} for k,v in primary_result['methods'].items()},
             'direct_pairwise':primary_result['pairwise']['direct'],
             'universal_persistent':primary_result['persistent_in_all_non_global_methods'],
             'universal_no_hit':primary_result['never_hit_in_any_non_global_method'],
             'legacy94':small['methods'].get('legacy56')}
    dump(root/'summary.json',compact)
    print(json.dumps({k:v for k,v in compact.items() if k!='legacy94'},indent=2))


if __name__=='__main__':main()
