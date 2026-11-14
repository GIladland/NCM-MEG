#!/usr/bin/env python3
"""Bounded scorer-only tracking of the frozen71 and all other329 rows."""
import argparse
from collections import Counter
import fcntl
import hashlib
import html
import json
from pathlib import Path
import sys
import time
import datetime

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from brainncm.strict_content_words import strict_content_overlap_metrics
from brainncm.wandb_validation_contract import panel_metrics


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');tmp.replace(p)


def summarize(panel,frozen,baseline_hits):
    if len(panel['targets'])!=400 or set(panel['outputs'])!={'matched','circular','shuffled','absent','mean_prediction','frequency_prior'} or any(len(v)!=400 for v in panel['outputs'].values()):raise ValueError('partial400/control panel')
    scored={c:strict_content_overlap_metrics(v,panel['targets'])['per_sample'] for c,v in panel['outputs'].items()}
    texts=panel['outputs']['matched'];counts=Counter(texts);rows=scored['matched']
    def repeat(text):
        t=text.casefold().split();return any(a==b for a,b in zip(t,t[1:]))
    hits={i for i,x in enumerate(rows) if x['f1']>0};modes={i for i,t in enumerate(texts) if counts[t]>=5};repetitive={i for i,t in enumerate(texts) if repeat(t)}
    def subset(indices):
        s=set(indices)
        return {'rows':len(s),'rows_hit':len(s&hits),'words_hit':sum(sum(rows[i]['overlap_counts'].values()) for i in s),
            'different_words_hit':len({w for i in s for w in rows[i]['overlap_counts']}),
            'content_f1':sum(rows[i]['f1'] for i in s)/len(s),'mode_collision_rows':len(s&modes),'adjacent_repetitive_rows':len(s&repetitive),
            'clean_content_hit_rows':len((s&hits)-modes-repetitive),
            'escaped_modes_without_content':len(s-modes-hits),
            'new_hit_rows_vs_direct44':sorted((s&hits)-baseline_hits),'lost_hit_rows_vs_direct44':sorted((s&baseline_hits)-hits),
            'control_rows_hit':{c:sum(scored[c][i]['f1']>0 for i in s) for c in scored},
            'control_content_f1':{c:sum(scored[c][i]['f1'] for i in s)/len(s) for c in scored}}
    order=sorted(range(400),key=lambda i:(-rows[i]['f1'],i))
    def repcount(i):
        words=texts[i].split();return sum(a==b for a,b in zip(words,words[1:]))
    bad=sorted((i for i in order if rows[i]['f1']==0),key=lambda i:(-repcount(i),i))[:2]
    examples=[{'label':label,'row':i,'reference':panel['targets'][i],'generation':texts[i],
        'strict_f1':rows[i]['f1'],'overlap_counts':rows[i]['overlap_counts']}
        for label,ids in [('good',order[:2]),('medium',order[199:201]),('bad',bad)] for i in ids]
    return {'epoch':panel.get('epoch'),'update':panel['update'],'full400':panel_metrics(panel,'validation400',expected_rows=400),
        'frozen71':subset(frozen),'other329':subset(set(range(400))-set(frozen)),
        'frozen71_hit_row_ids':sorted(set(frozen)&hits),'frozen71_clean_hit_row_ids':sorted((set(frozen)&hits)-modes-repetitive),
        'examples':examples}


def observe(m,state):
    audit=read(ROOT/'artifacts/NCM-138/result.json');baseline=read(ROOT/'artifacts/NCM-138/inputs/held_full_400_epoch_044.json')
    frozen=[r['row'] for r in audit['rows'] if r['mode_collision_epochs']>=6]
    if len(frozen)!=71:raise ValueError('frozen set changed')
    original=[r['reference'] for r in audit['rows']];groups=[r['group'] for r in audit['rows']]
    base_scored=strict_content_overlap_metrics(baseline['outputs']['matched'],baseline['targets'])['per_sample']
    baseline_hits={i for i,r in enumerate(base_scored) if r['f1']>0}
    arms={};alerts=[]
    for name,description in m['arms'].items():
        frames=[]
        for source in description['sources']:
            eid=source['experiment_id']
            if sha(ROOT/f'experiment-manifests/{eid}.json')!=source['manifest_sha256']:raise ValueError('scientific manifest changed')
            for pattern in source['patterns']:
                for path in sorted((ROOT/f'artifacts/{eid}').glob(pattern)):
                    if '.tmp' in path.name:continue
                    relative=str(path.relative_to(ROOT));raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
                    cached=state['cache'].get(relative)
                    if cached is not None and cached['sha256']!=digest:
                        alerts.append({'source':relative,'alert':'PREVIOUS_COMPLETE_PANEL_CHANGED_PRESERVED_OLD_DIAGNOSTIC'});continue
                    if cached is None:
                        panel=json.loads(raw)
                        if panel['targets']!=original or panel['groups']!=groups or panel['manifest_sha256']!=source['manifest_sha256']:raise ValueError('row/lineage alignment differs')
                        cached={'sha256':digest,'source':relative,**summarize(panel,frozen,baseline_hits)}
                        state['cache'][relative]=cached
                    frames.append(cached)
        frames=sorted({f['source']:f for f in frames}.values(),key=lambda f:(f['update'],f['source']))
        if not frames:arms[name]={'status':'NO_COMPLETE_DEVELOPMENT_PANEL_YET'};continue
        # Distinct optimizer updates prevent endpoint/epoch file aliases from
        # counting as repeated recovery at the same model state.
        unique={f['update']:f for f in frames};hist=list(unique.values())
        hit_counts=Counter(i for f in hist for i in f['frozen71_hit_row_ids'])
        clean_counts=Counter(i for f in hist for i in f['frozen71_clean_hit_row_ids'])
        arms[name]={'status':'SAVED_DEVELOPMENT_DIAGNOSTIC','complete_points':len(hist),'latest':frames[-1],
            'frozen71_hit_at_two_distinct_updates':sorted(i for i,c in hit_counts.items() if c>=2),
            'frozen71_clean_hit_at_two_distinct_updates':sorted(i for i,c in clean_counts.items() if c>=2),
            'trajectory':[{'epoch':f['epoch'],'update':f['update'],'source':f['source'],'frozen71':f['frozen71'],'other329':f['other329']} for f in hist]}
    state.update(experiment_id='NCM-170',observed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        arms=arms,alerts=alerts,new_generation_or_training=False,new_wandb_entries=0,final_test_opened=False)
    return state


def render(path,state):
    e=lambda x:html.escape(str(x))
    b='<!doctype html><meta charset="utf-8"><title>Persistent71 recovery tracker</title><style>body{max-width:1500px;margin:32px auto;padding:0 20px;font:15px/1.5 system-ui}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}</style><h1>Are the frozen71 recovering?</h1><p>Read-only scoring of complete saved400-row development panels. Generic shared-output modes and adjacent repetition are separate. A content-free escape is not a rescue. The71 IDs never become training weights/prompts; all other329 rows and all controls remain visible. Same-update aliases are not repeated recovery.</p><p>ObservedUTC: '+e(state['observed_at_utc'])+'</p><table><tr><th>Arm / point</th><th>Full400 F1 / hits</th><th>71 content hits / words / types</th><th>71 clean hits / mode rows / repeat rows</th><th>71 hits≥2 updates</th><th>329 new/lost hits vs direct44</th></tr>'
    for name,arm in state['arms'].items():
        if 'latest' not in arm:b+='<tr><td>'+e(name)+'</td><td colspan="5">No complete development panel yet</td></tr>';continue
        x=arm['latest'];s=x['frozen71'];other=x['other329'];mm=x['full400'];vals=[name+' / '+str(x['update']),f"{mm['validation400/f1_content']:.6f} / {mm['validation400/rows_hit']}/400 ({100*mm['validation400/rows_hit_fraction']:.2f}%)",f"{s['rows_hit']}/71 / {s['words_hit']} / {s['different_words_hit']}",f"{s['clean_content_hit_rows']} / {s['mode_collision_rows']} / {s['adjacent_repetitive_rows']}",len(arm['frozen71_hit_at_two_distinct_updates']),f"{len(other['new_hit_rows_vs_direct44'])}/{len(other['lost_hit_rows_vs_direct44'])}"]
        b+='<tr>'+''.join('<td>'+e(v)+'</td>' for v in vals)+'</tr>'
    b+='</table><p>Examples use two highest strictF1, two median-ranked and two zeroF1 with most adjacent repeats; ties by original row index. Full controls and per-update71/complement trajectories are in state.json. These diagnostics never replace whole400 generated strict-content selection.</p>'
    for name,arm in state['arms'].items():
        if 'latest' not in arm:continue
        b+='<details><summary>'+e(name)+' latest fixed examples</summary><table><tr><th>Label/row</th><th>Reference</th><th>Generation</th><th>Words/F1</th></tr>'
        for x in arm['latest']['examples']:
            b+='<tr>'+''.join('<td>'+e(v)+'</td>' for v in [x['label']+'/'+str(x['row']),x['reference'],x['generation'],str(x['overlap_counts'])+' / '+str(x['strict_f1'])])+'</tr>'
        b+='</table></details>'
    path.write_text(b+'<p><a href="state.json">Every observation, source fingerprint, control and row-count diagnostic</a></p>')


def main():
    p=argparse.ArgumentParser();p.add_argument('--iterations',type=int,default=1);p.add_argument('--interval-seconds',type=int,default=600);a=p.parse_args()
    if not 1<=a.iterations<=6 or a.interval_seconds<600:raise ValueError('bounded scorer duration only')
    m=read(ROOT/'experiment-manifests/NCM-170.json')
    for rel,h in m['sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('scorer source changed')
    for rel,h in m['frozen_inputs'].items():
        if sha(ROOT/rel)!=h:raise ValueError('frozen audit changed')
    out=ROOT/'artifacts/NCM-170';out.mkdir(exist_ok=True)
    with (out/'scorer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=out/'state.json';state=read(path) if path.exists() else {'cache':{}}
        for i in range(a.iterations):
            state=observe(m,state);save(path,state);render(out/'report.html',state)
            print(json.dumps({'observed_at_utc':state['observed_at_utc'],'cached_complete_panels':len(state['cache']),'alerts':state['alerts']}),flush=True)
            if i+1<a.iterations:time.sleep(a.interval_seconds)


if __name__=='__main__':main()
