#!/usr/bin/env python3
"""Bounded read-only observation of the new lineages; no model/scorer/API writes."""
import argparse,datetime,hashlib,json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'campaign-status/joint_lexical_20261105'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def snapshot():
    ledger=read(OUT/'jobs.json');contract=read(ROOT/'experiment-manifests/joint_lexical_v1.contract.json')
    ids=','.join(str(j['job_id']) for j in ledger['new_jobs'])
    raw=subprocess.check_output(['sacct','--clusters=htc','-n','-X','-P','-j',ids,'--format=JobIDRaw,State,ExitCode,Elapsed'],text=True)
    states=[dict(zip(['job_id','state','exit_code','elapsed'],row.split('|')[:4])) for row in raw.splitlines() if row.split('|')[0].isdigit()]
    arms={}
    for name,arm in contract['arms'].items():
        stages=[]
        for eid in arm['experiments']:
            root=ROOT/'artifacts'/eid;result=root/'result.json';evals=sorted(root.glob('eval_*.json'))
            stages.append({'experiment_id':eid,'result':read(result) if result.exists() else None,
                           'latest_fitted_evaluation':str(evals[-1]) if evals else None,'resumable_state_exists':(root/'resume.pt').is_file()})
        full=ROOT/'artifacts'/arm['experiments'][3]
        paths=list(full.glob('held_full_400_epoch_*.json'))+list(full.glob('held_full_400.json'))
        latest=max((read(p) for p in paths),key=lambda p:p['update'],default=None)
        entry={'stages':stages,'latest_complete_validation400':None}
        if latest is not None:
            if len(latest['targets'])!=400 or any(len(g)!=400 for g in latest['outputs'].values()):raise ValueError('Incomplete validation panel')
            allword={c:s['all_word_macro_f1'] for c,s in latest['secondary_metrics'].items()};content=latest['strict_f1'];collapse=latest['collapse_diagnostics']['matched']
            t=contract['joint_descriptive_challenge']
            passed=(allword['matched']>t['all_word_f1_gt'] and content['matched']>t['strict_content_f1_gt']
                    and collapse['unique_outputs']>=t['unique_outputs_min'] and collapse['adjacent_repeat_row_fraction']<=t['adjacent_repeat_fraction_max']
                    and collapse['effective_modes']>=t['effective_modes_min'] and collapse['top1_fraction']<=t['top1_fraction_max']
                    and collapse['empty_fraction']<=t['empty_fraction_max'])
            entry['latest_complete_validation400']={'epoch':latest['epoch'],'update':latest['update'],'f1_all_words':allword,'f1_content':content,
                'all_word_uplifts':{c:allword['matched']-v for c,v in allword.items() if c!='matched'},
                'content_uplifts':{c:content['matched']-v for c,v in content.items() if c!='matched'},
                'collapse':collapse,'joint_saved_frontier_challenge':passed,'formal_scientific_pass':False}
        runtime=full/'runtime.json'
        if runtime.exists():entry['full_runtime']=read(runtime)
        arms[name]=entry
    return {'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'jobs':states,'arms':arms,
        'alerts':[s for s in states if s['state'].split()[0] in ['FAILED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','CANCELLED']],
        'final_test_opened':False,'new_generations':0,'optimizer_updates':0,'wandb_writes':0}
def main():
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args()
    reg=read(OUT/'observer_registration.json')
    if sha(__file__)!=reg['source_sha256']:raise ValueError('Observer source changed')
    for i in range(1 if a.once else reg['observations']):
        result=snapshot();save(OUT/'observations'/f'observation_{i:03d}.json',result);save(OUT/'observations/latest.json',result)
        print(json.dumps({'observed_at_utc':result['observed_at_utc'],'observation':i,'alerts':len(result['alerts'])}),flush=True)
        if i+1<(1 if a.once else reg['observations']):time.sleep(reg['interval_seconds'])
if __name__=='__main__':main()
