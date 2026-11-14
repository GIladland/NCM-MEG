#!/usr/bin/env python3
"""Append provenance-labelled diagnostic summaries to two existing W&B entries."""
import argparse
import hashlib
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--result',required=True,type=Path);p.add_argument('--sha256',required=True);p.add_argument('--receipt',required=True,type=Path);a=p.parse_args()
    if hashlib.sha256(a.result.read_bytes()).hexdigest()!=a.sha256:raise ValueError('scored result changed')
    d=json.loads(a.result.read_text())
    if d['experiment_id']!='NCM-150' or d['status']!='COMPLETED' or not d['no_training_or_generation'] or d['final_test_opened']:raise ValueError('unvalidated result')
    import wandb
    api=wandb.Api(timeout=60);written=[]
    for name,run_id,coordinate in [('temporal_prefix_e50','ncm094-temporal-prefix-full50-s82',{'epoch':50,'checkpoint_update':70750}),
                                  ('content_lexical_30k','ncm137-meg-lexical-rank-s82',{'checkpoint_update':30000})]:
        run=api.run('giladland-university-of-oxford/Principled_BrainNCM/'+run_id)
        if run.id!=run_id:raise ValueError('wrong W&B identity')
        panel=d['panels'][name];values={**coordinate,'source_result_sha256':a.sha256,'source_experiment_id':'NCM-150',
            'generation_artifact_sha256':panel['parent']['sha256'],'scoring_role':'Frozen400-row development diagnostic; no new trajectory point.'}
        for c,s in panel['scores'].items():
            for key in ['bertscore_raw_f1','bertscore_rescaled_f1']:values[key+'_'+c]=s[key]
        for c,comparison in panel['matched_minus_control'].items():values['bertscore_raw_uplift_vs_'+c]=comparison['bertscore_raw_f1_uplift']
        for k,v in values.items():run.summary['semantic400/'+k]=v
        if name=='content_lexical_30k':
            run.summary['development_shortlist/status']='User-designated promising candidate, 2026-11-02'
            run.summary['development_shortlist/checkpoint_update']=30000
        run.summary.update();written.append({'run_id':run_id,'url':run.url,'summary_keys_written':len(values)})
    a.receipt.write_text(json.dumps({'status':'COMPLETED','existing_runs':written,'new_wandb_runs_created':0,
        'training_history_or_steps_modified':False,'source_result_sha256':a.sha256,'final_test_opened':False},indent=2)+'\n')
    print(json.dumps(written),flush=True)
if __name__=='__main__':main()
