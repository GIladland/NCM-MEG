#!/usr/bin/env python3
"""Bounded saved-artifact observations; no model loading or scheduler changes."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from clean_contender_support import OUT,registration
from validate_clean_direct import sha
from submit_joint_lexical import save
from supervise_registered_overnight import checkpoint_cursor,job_states


def observe():
    reg=registration();receipt=json.loads((OUT/'execution.json').read_text())
    from brainncm.wandb_validation_contract import panel_metrics
    from brainncm.frozen_text_metrics import row_metrics,aggregate
    snapshot={'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'experiments':{},
        'jobs':job_states([e['job_id'] for e in receipt['new_jobs']]),'final_test_opened':False}
    duration=json.loads((ROOT/'artifacts/NCM-172/result.json').read_text())['map']
    for n in [191,192,195,196,199,200,204,205,206,207,208]:
        eid=f'NCM-{n}';folder=ROOT/'artifacts'/eid;item={'exists':folder.exists()};snapshot['experiments'][eid]=item
        manifest=ROOT/f'experiment-manifests/{eid}.json';digest=sha(manifest)
        resume=folder/'resume.pt'
        if resume.exists() and n<206:
            try:item['checkpoint']=checkpoint_cursor(resume,digest,84900 if n==205 else 10000 if n in [191,195,199] else 60000,'updates')
            except (ValueError,FileNotFoundError) as exc:item['checkpoint_observation_error']=str(exc)
        if (folder/'result.json').exists():item['result']=json.loads((folder/'result.json').read_text())
        if n in [191,195,199]:
            panels=sorted(folder.glob('eval_*.json'))
            if panels:
                panel=json.loads(panels[-1].read_text());item['latest_fitted']={k:panel[k] for k in ['update','strict_f1','margin','secondary_metrics','collapse_diagnostics'] if k in panel}
            continue
        for path in sorted(folder.glob('held_full_400_epoch_*.json'))+([folder/'held_full_400.json'] if (folder/'held_full_400.json').exists() else [])+([folder/'validation400.json'] if (folder/'validation400.json').exists() else []):
            panel=json.loads(path.read_text())
            if panel['manifest_sha256']!=digest:raise ValueError('Observer panel lineage drift')
            if len(panel['targets'])!=400:raise ValueError('Incomplete trajectory panel')
            artifact_digest=sha(path);row={'experiment_id':eid,'artifact':str(path),'artifact_sha256':artifact_digest,
                'update':panel['update'],'epoch':panel.get('epoch'),**panel_metrics(panel,'validation400',expected_rows=400),
                'strict_all_conditions':panel['strict_f1'],'secondary_all_conditions':panel['secondary_metrics'],
                'collapse_all_conditions':panel['collapse_diagnostics']}
            scores={c:aggregate([row_metrics(g,r) for g,r in zip(gs,panel['targets'])],range(400)) for c,gs in panel['outputs'].items()}
            scores['duration_matched']=aggregate([row_metrics(panel['outputs']['matched'][int(j)],r) for j,r in zip(duration,panel['targets'])],range(400))
            row['paired_all_word_content_scores']=scores
            row['strict_margin_all_registered_controls']=scores['matched']['f1_content']-max(s['f1_content'] for c,s in scores.items() if c!='matched')
            dest=OUT/'trajectory'/eid/(path.stem+'.json')
            if dest.exists() and json.loads(dest.read_text())['artifact_sha256']!=artifact_digest:raise ValueError('Published complete panel mutated')
            if not dest.exists():save(dest,row)
            item['latest_development']=row
    save(OUT/'latest.json',snapshot)
    return snapshot


def main():
    p=argparse.ArgumentParser();p.add_argument('--window',type=int,required=True);p.add_argument('--once',action='store_true');a=p.parse_args()
    reg=registration();spec=reg['observer']
    if a.window not in range(spec['windows']):raise ValueError('Unregistered observer window')
    expires=datetime.datetime.fromisoformat(spec['expires_at_utc'])
    for i in range(1 if a.once else spec['observations_per_window']):
        if datetime.datetime.now(datetime.timezone.utc)>=expires:return
        snapshot=observe();save(OUT/'observations'/f'window{a.window:02d}_{i}.json',snapshot)
        done=all(snapshot['experiments'][f'NCM-{n}'].get('result') for n in [192,196,200,206,207,208])
        if done:return
        if not a.once and i+1<spec['observations_per_window']:time.sleep(spec['interval_seconds'])


if __name__=='__main__':main()
