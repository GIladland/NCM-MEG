#!/usr/bin/env python3
"""Apply the frozen validation278 rule; never opens confirmation or fits."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def window(rows,t):
    points=[rows[seed][e] for seed in [82,83] for e in [t-4,t-2,t]]
    conditions=list(points[0]['strict_f1'])
    mean=lambda values:sum(values)/len(values)
    strict={c:mean([p['strict_f1'][c] for p in points]) for c in conditions}
    allword={c:mean([p['secondary_metrics'][c]['all_word_macro_f1'] for p in points]) for c in conditions}
    result={'epoch':t,'strict_F1':strict,'all_word_F1':allword,
        'primary_margin':strict['matched']-max(v for c,v in strict.items() if c!='matched'),
        'retention_metrics':[strict['matched'],strict['matched']-strict['shuffled'],
                             allword['matched'],allword['matched']-allword['shuffled']]}
    collapse_ok=True;endpoint_ok=True;top1=[];top10=[]
    for seed in [82,83]:
        ps=[rows[seed][e] for e in [t-4,t-2,t]]
        conc=[p['whole_sentence_concentration']['matched']['case_whitespace_normalized'] for p in ps]
        first=mean([p['top1_fraction'] for p in conc]);ten=mean([p['top10_fraction'] for p in conc])
        top1.append(first);top10.append(ten)
        collapse_ok &= first<=.15 and ten<=.40 and all(p['collapse_diagnostics']['matched']['empty_fraction']==0 for p in ps)
        actual=conc[-1]
        collapse_ok &= actual['top1_fraction']<=.15 and actual['top10_fraction']<=.40
        p=ps[-1]
        endpoint_ok &= p['strict_f1']['matched']>p['strict_f1']['shuffled'] and p['secondary_metrics']['matched']['all_word_macro_f1']>p['secondary_metrics']['shuffled']['all_word_macro_f1']
    recording_ok=True
    for group in points[0]['per_group']:
        sc=mean([p['per_group'][group]['strict_f1']['matched']-p['per_group'][group]['strict_f1']['shuffled'] for p in points])
        aw=mean([p['per_group'][group]['secondary_metrics']['matched']['all_word_macro_f1']-p['per_group'][group]['secondary_metrics']['shuffled']['all_word_macro_f1'] for p in points])
        recording_ok &= sc>0 and aw>0
    result.update(collapse_pass=bool(collapse_ok),recording_uplift_pass=bool(recording_ok),
                  each_seed_endpoint_uplift_pass=bool(endpoint_ok),normalized_top1_mean=mean(top1),normalized_top10_mean=mean(top10))
    return result


def select(rows):
    grid=list(range(10,61,2))
    if any(any(e not in rows[s] for e in grid) for s in [82,83]):
        return {'status':'INCOMPLETE_COMMON_GRID'}
    windows=[window(rows,t) for t in range(14,61,2)]
    primary=max(windows,key=lambda w:(w['primary_margin'],w['strict_F1']['matched'],-w['epoch']))
    maxima=[max(w['retention_metrics'][i] for w in windows) for i in range(4)]
    candidates=[w for w in windows if w['collapse_pass'] and w['recording_uplift_pass'] and w['each_seed_endpoint_uplift_pass']
        and all(best<=0 or value>=.9*best for value,best in zip(w['retention_metrics'],maxima))]
    joint=max(candidates,key=lambda w:(w['primary_margin'],-w['normalized_top10_mean'],-w['normalized_top1_mean'],-w['epoch'])) if candidates else None
    return {'status':'JOINT_CANDIDATE' if joint else 'NO_JOINT_CANDIDATE',
            'formal_primary':primary,'joint':joint,'positive_best_retention_values':maxima,
            'fixed60':window(rows,60),'all_windows':windows,
            'confirmation_permission':False,
            'scientific_gate_note':'Practical epoch choice only. Original scientific thresholds, saturation/replication and lock prerequisites remain; no automatic confirmation access.'}


def main():
    out=ROOT/'campaign-status/principled_start_20261110';registration=out/'model_registration.json'
    if not registration.exists():return
    registered=json.loads(registration.read_text());report={'campaign':'principledNCMtests_v1','confirmation_opened':False,'families':{}}
    lines=['# PrincipledNCM Trials live report','','Only the registered validation278 population is used for selection. Confirmation stays locked.','']
    for family,seeds in registered['arms'].items():
        item={'seeds':{},'profiles':{}};report['families'][family]=item
        complete=True
        for seed,ids in seeds.items():
            statuses=[]
            for eid in ids:
                path=ROOT/'artifacts'/eid/'result.json'
                statuses.append({'experiment':eid,'result':json.loads(path.read_text()) if path.exists() else None})
            item['seeds'][seed]=statuses
            complete &= bool(statuses[-1]['result'] and statuses[-1]['result']['status']=='COMPLETED_FIXED60')
        lines.extend([f'## {family}',''])
        if not complete:
            item['status']='NOT_ALL_FULL_RUNS_COMPLETE'
            for seed,states in item['seeds'].items():
                lines.append(f"- Seed{seed}: "+'; '.join(f"{r['experiment']}: {r['result']['status'] if r['result'] else 'not complete'}" for r in states))
            lines.append('');continue
        for profile in ['native']+([] if family=='T5O768' else ['coarse12']):
            rows={}
            for seed in [82,83]:
                folder=ROOT/'artifacts'/seeds[str(seed)][-1]
                rows[seed]={e:json.loads((folder/f'validation278_{profile}_epoch_{e:03d}.json').read_text()) for e in range(10,61,2)}
            decision=select(rows);item['profiles'][profile]=decision
            lines.extend([f"{profile}: {decision['status']}",''])
            if 'formal_primary' not in decision:continue
            for label in ['formal_primary','joint','fixed60']:
                selected=decision[label]
                if selected is None:continue
                epoch=selected['epoch'];a=selected['strict_F1'];b=selected['all_word_F1']
                lines.append(f"{label}, epoch{epoch}: content matched/shuffled/uplift {a['matched']:.8f}/{a['shuffled']:.8f}/{a['matched']-a['shuffled']:+.8f}; all-word {b['matched']:.8f}/{b['shuffled']:.8f}/{b['matched']-b['shuffled']:+.8f}; strongest-control margin {selected['primary_margin']:+.8f}. Values are the registered three-point/two-seed means.")
                selected['endpoint_panels']={str(s):str(ROOT/'artifacts'/seeds[str(s)][-1]/f'validation278_{profile}_epoch_{epoch:03d}.json') for s in [82,83]}
                for seed in [82,83]:
                    checkpoint=ROOT/'artifacts'/seeds[str(seed)][-1]/f'model_epoch_{epoch:03d}.pt'
                    if not checkpoint.exists():raise FileNotFoundError('Selected weights were not retained:'+str(checkpoint))
            lines.append('')
    (out/'live_report.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'live_report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
