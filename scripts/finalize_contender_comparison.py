#!/usr/bin/env python3
"""Conservative development shortlist plus compact summaries on existing W&B runs."""
import argparse
import hashlib
import html
import json
from pathlib import Path
from collections import Counter
import sys
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brainncm.strict_content_words import strict_content_overlap_metrics
CONTROL_TRIPLE=['circular','shuffled','duration_matched']


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def semantic_uplift(s):return min(s['uplifts'][c]['bertscore_raw_f1'] for c in CONTROL_TRIPLE)


def dominates(a,b):
    x,y=a['scores']['matched'],b['scores']['matched'];cx,cy=a['collapse']['matched'],b['collapse']['matched']
    pairs=[(x[k],y[k]) for k in ['f1_content','rows_hit','words_hit','different_words_hit']]
    pairs += [(cx[k],cy[k]) for k in ['unique_outputs','effective_modes']]
    pairs += [(-cx[k],-cy[k]) for k in ['top1_fraction','adjacent_repeat_row_fraction','empty_fraction']]
    return all(u>=v-1e-12 for u,v in pairs) and any(u>v+1e-12 for u,v in pairs)


def main():
    p=argparse.ArgumentParser();p.add_argument('--result',required=True,type=Path);p.add_argument('--publish-wandb',action='store_true');a=p.parse_args()
    d=read(a.result);eid=d['experiment_id'];out=a.result.parent
    if eid not in ['NCM-173','NCM-176'] or d['status']!='COMPLETED_FROZEN_COMPARISON' or d['final_test_opened']:
        raise ValueError('Incomplete or wrong comparison')
    if sha(ROOT/f'experiment-manifests/{eid}.json')!=d['manifest_sha256']:raise ValueError('Comparison registration differs')
    allp={n:p['subsets']['all400'] for n,p in d['panels'].items()};hard={n:p['subsets']['persistent71'] for n,p in d['panels'].items()}
    # Anchors are controls for the new experiment, never promoted as its result.
    methods=[n for n in allp if not n.startswith('coarse_anchor_')]
    shortlist='lexical60k';base=allp[shortlist]
    eligible=[n for n in methods if dominates(allp[n],base) and
              all(allp[n]['uplifts'][c]['f1_content']>0 for c in CONTROL_TRIPLE)]
    if eligible:shortlist=max(eligible,key=lambda n:allp[n]['scores']['matched']['f1_content'])
    leaders={}
    for sub,data in [('all400',allp),('persistent71',hard)]:
        leaders[sub]={k:max(methods,key=lambda n:data[n]['scores']['matched'][k]) for k in
                      ['bertscore_raw_f1','bleu1_corpus','rouge1_f1','f1_words','f1_content','rows_hit','words_hit']}
        leaders[sub]['robust_bertscore_uplift']=max(methods,key=lambda n:semantic_uplift(data[n]))
    direct=allp['direct44'];joint=[]
    for n in methods:
        x=allp[n]['scores']['matched'];b=direct['scores']['matched'];cx=allp[n]['collapse']['matched'];cb=direct['collapse']['matched']
        if (all(x[k]>b[k] for k in ['f1_content','rows_hit','words_hit','different_words_hit']) and
            all(cx[k]>=cb[k] for k in ['unique_outputs','effective_modes']) and
            all(cx[k]<=cb[k] for k in ['top1_fraction','adjacent_repeat_row_fraction','empty_fraction'])):joint.append(n)
    decision={'source_result_sha256':sha(a.result),'main_development_shortlist':shortlist,'joint_direct_winners':joint,
              'rule':'Keep user-shortlisted lexical60k unless a method Pareto-dominates its content/count/collapse operands and has positive strict uplift over circular/shuffle/duration controls. Original formal gates are unchanged.',
              'leaders':leaders,'formal_scientific_pass':False,
              'qualitative':'Fixed matched/reference/circular/shuffle examples are in report.html; raw BERTScore is not a readability or semantic-recovery certificate.',
              'semantic71_leader':hard[leaders['persistent71']['robust_bertscore_uplift']],
              'final_test_opened':False}
    frozen=[r['row'] for r in read(ROOT/'artifacts/NCM-138/result.json')['rows'] if r['mode_collision_epochs']>=6]
    recovery={}
    for name,record in d['panels'].items():
        source=ROOT/record['source']['path']
        if not source.exists():source=ROOT/'artifacts/NCM-173/inputs'/record['source']['path']
        if sha(source)!=record['source']['sha256']:raise ValueError('Scored generation panel changed')
        panel=read(source);texts=panel['outputs']['matched'];counts=Counter(texts)
        strict=strict_content_overlap_metrics(texts,panel['targets'])['per_sample']
        def repeat(text):
            words=text.casefold().split();return any(a==b for a,b in zip(words,words[1:]))
        hits=[i for i in frozen if strict[i]['f1']>0]
        clean=[i for i in hits if counts[texts[i]]<5 and not repeat(texts[i])]
        recovery[name]={'content_hit_rows':hits,'clean_content_hit_rows':clean,
                        'shared_mode_rows':sum(counts[texts[i]]>=5 for i in frozen),
                        'adjacent_repetitive_rows':sum(repeat(texts[i]) for i in frozen),
                        'bertscore_raw_f1':hard[name]['scores']['matched']['bertscore_raw_f1'],
                        'bertscore_uplift_vs_duration':hard[name]['uplifts']['duration_matched']}
    decision['recovery71']=recovery
    save(out/'decision.json',decision)
    bookmark=ROOT/'artifacts/collapse_night_20261104';bookmark.mkdir(exist_ok=True)
    e=lambda x:html.escape(str(x))
    body='<!doctype html><meta charset="utf-8"><title>Overnight contender decision</title><style>body{max-width:1200px;margin:32px auto;padding:0 20px;font:16px/1.5 system-ui}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:left}</style><h1>Overnight contender decision</h1><p>Latest complete comparison: '+e(eid)+'. Main development shortlist: <strong>'+e(shortlist)+'</strong>. Joint direct winners: '+e(joint)+'. No formal scientific promotion.</p><table><tr><th>Metric</th><th>All400 leader</th><th>Frozen71 leader</th></tr>'
    for metric in leaders['all400']:body+='<tr>'+''.join('<td>'+e(x)+'</td>' for x in [metric,leaders['all400'][metric],leaders['persistent71'][metric]])+'</tr>'
    body+='</table><p>Semantic uplift is the minimum matched-minus-circular/shuffled/duration-matched raw BERTScore. Point-estimate leaders and row intervals remain descriptive. Strict content and all controls remain visible even when zero.</p><p><a href="../'+eid+'/report.html">Full metrics, controls,71/329 slices and fixed qualitative examples</a> · <a href="../'+eid+'/decision.json">Decision operands</a> · <a href="../NCM-173/report.html">Initial16-contender comparison</a></p>'
    body+='<table><tr><th>Arm</th><th>71 content hits</th><th>71 clean hits</th><th>71 shared modes</th><th>71 adjacent repetition</th><th>BERT Δduration</th></tr>'
    for name,x in recovery.items():
        body+='<tr>'+''.join('<td>'+e(v)+'</td>' for v in [name,len(x['content_hit_rows']),len(x['clean_content_hit_rows']),x['shared_mode_rows'],x['adjacent_repetitive_rows'],round(x['bertscore_uplift_vs_duration']['bertscore_raw_f1'],6)])+'</tr>'
    body+='</table>'
    tmp=bookmark/'index.tmp.html';tmp.write_text(body);tmp.replace(bookmark/'index.html')
    print(json.dumps({'shortlist':shortlist,'leaders':leaders,'joint_winners':joint}),flush=True)
    if not a.publish_wandb:return
    import wandb
    api=wandb.Api(timeout=60);manifest_by_hash={sha(p):read(p) for p in (ROOT/'experiment-manifests').glob('NCM-*.json')}
    grouped={};writer_ids={}
    for name,record in d['panels'].items():
        gm=manifest_by_hash[record['source']['generation_manifest_sha256']]
        w=gm.get('execution_wandb') or gm['wandb']
        if not w.get('run_id'):raise ValueError('Missing existing model W&B identity')
        grouped.setdefault(w['run_id'],[]).append(name)
        writer_ids.setdefault(w['run_id'],set()).add(gm['experiment_id'].split('-')[1])
        match=re.match(r'ncm(\d{3})',w['run_id'])
        if match:writer_ids[w['run_id']].add(match.group(1))
    queue=subprocess.check_output(['squeue','--clusters=htc','-u','glandau','-h','-t','RUNNING,COMPLETING','-o','%j'],text=True)
    active_ids={match.group(1) for name in queue.splitlines() if (match:=re.search(r'NCM-?(\d{3})',name))}
    receipt={'source_result_sha256':sha(a.result),'new_wandb_entries':0,'history_points_written':0,'runs':[],'deferred_active_runs':[]}
    save(out/'wandb_publication.json',receipt)
    for run_id,names in grouped.items():
        available=[n for n in names if not n.startswith('coarse_anchor_')]
        if not available:continue
        # A model's primary snapshot is selected only by registered strictF1;
        # its separate semantic snapshot is explicitly labelled.
        primary=max(available,key=lambda n:allp[n]['scores']['matched']['f1_content'])
        semantic=max(available,key=lambda n:semantic_uplift(allp[n]))
        x=allp[primary]['scores']['matched'];c=allp[primary]['collapse']['matched'];h=hard[primary]
        values={'source_experiment':eid,'source_result_sha256':sha(a.result),'primary_snapshot':primary,
                'semantic_snapshot':semantic,'checkpoint_update':d['panels'][primary]['source']['update'],
                'bertscore_raw_f1':x['bertscore_raw_f1'],'bertscore_robust_uplift':semantic_uplift(allp[primary]),
                'best_semantic_snapshot_robust_uplift':semantic_uplift(allp[semantic]),
                **{k:x[k] for k in ['bleu1_corpus','rouge1_f1','f1_words','f1_content','rows_hit','words_hit','different_words_hit','wer']},
                'unique_outputs':c['unique_outputs'],'repetitive_rows_fraction':c['adjacent_repeat_row_fraction'],
                'rows71_content_hits':h['scores']['matched']['rows_hit'],'rows71_robust_bertscore_uplift':semantic_uplift(h),
                'rows71_f1_words':h['scores']['matched']['f1_words'],'rows71_bleu1':h['scores']['matched']['bleu1_corpus'],
                'rows71_rouge1':h['scores']['matched']['rouge1_f1']}
        for condition in CONTROL_TRIPLE:values['bertscore_uplift_vs_'+condition]=allp[primary]['uplifts'][condition]['bertscore_raw_f1']
        run=api.run('giladland-university-of-oxford/Principled_BrainNCM/'+run_id)
        if run.id!=run_id:raise ValueError('Wrong existing run')
        if run.state=='running' or writer_ids[run_id].intersection(active_ids):
            receipt['deferred_active_runs'].append({'run_id':run_id,'values':values,'reason':'Native active writer owns summaries; full frozen comparison retained in artifacts.'})
            save(out/'wandb_publication.json',receipt);continue
        for key,value in values.items():run.summary['comparison_20261104/'+key]=value
        run.summary.update();receipt['runs'].append({'run_id':run_id,'url':run.url,'values':values});save(out/'wandb_publication.json',receipt)
    fresh=wandb.Api(timeout=60)
    for row in receipt['runs']:
        run=fresh.run('giladland-university-of-oxford/Principled_BrainNCM/'+row['run_id'])
        for key,expected in row['values'].items():
            actual=run.summary.get('comparison_20261104/'+key)
            if isinstance(expected,(int,float)):
                if actual is None or abs(actual-expected)>1e-10:raise ValueError('W&B summary readback differs')
            elif actual!=expected:raise ValueError('W&B summary identity readback differs')
    receipt['status']='COMPLETED_READBACK_VERIFIED_WITH_ACTIVE_DEFERRED' if receipt['deferred_active_runs'] else 'COMPLETED_READBACK_VERIFIED'
    save(out/'wandb_publication.json',receipt)


if __name__=='__main__':main()
