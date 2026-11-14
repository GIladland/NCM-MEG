#!/usr/bin/env python3
"""Append the registered exact-state duration extension on the existing GPU lane."""
import datetime
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from submit_joint_lexical import live,run,save
from clean_direct_extension_support import OUT,validate,ENDS
from start_ncm204_early_transition import graph


def main():
    if str(ROOT)!='/data/engs-pnpl/glandau/BrainNCM':raise ValueError('ARC only')
    r=json.loads((OUT/'registration.json').read_text())
    if (OUT/'jobs.json').exists():raise FileExistsError('Inspect existing extension jobs; never duplicate')
    validate(ROOT/'experiment-manifests/NCM-205.json',pending=True)
    tail=live(9274900)
    if tail['JobState']!='PENDING' or tail['JobName']!='NCM204_fast_60000_a2':
        raise ValueError('Original60k tail changed; inspect first')
    receipt={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'parent_tail':tail,'new_jobs':[],'cpu_observers':[],'released':False,
        'existing_model_job_mutations':0,'final_test_opened':False}
    path=OUT/'jobs.json';save(path,receipt);predecessor=9274900
    for end in ENDS[1:]:
        primary=None
        for attempt in [1,2]:
            env='ALL,NCM_EXTENSION_END='+str(end)
            if attempt==2:env+=',NCM_EXTENSION_PREVIOUS='+str(primary)
            cmd=['sbatch','--clusters=htc','--hold','--parsable','--time=06:00:00',
                '--job-name=NCM205_ext'+str(end)+'_a'+str(attempt),'--export='+env,
                '--dependency=afterany:'+str(predecessor),'submit-jobs/clean_direct_extension.sbatch']
            jid=int(run(cmd).split(';')[0]);d=live(jid)
            receipt['new_jobs'].append({'job_id':jid,'experiment_id':'NCM-205','end_update':end,
                'attempt':attempt,'predecessor':predecessor,'held_state':d});save(path,receipt)
            if d['JobState']!='PENDING' or 'gres/gpu=1' not in d['TRES'] or d['RunTime']!='00:00:00':
                raise ValueError('Held GPU resource audit failed')
            if attempt==1:primary=jid
            predecessor=jid
    track=json.loads((OUT/'tracking/registration.json').read_text())
    predecessor=None
    command=('cd /data/engs-pnpl/glandau/BrainNCM && exec env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 '
        '/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/watch_clean_direct_extension.py')
    for i in range(track['windows']):
        dependency='afterany:'+str(predecessor) if predecessor else 'after:'+str(receipt['new_jobs'][0]['job_id'])
        cmd=['sbatch','--clusters=htc','--hold','--parsable','--partition=short','--qos=standard',
            '--account=engs-pnpl','--time=01:10:00','--cpus-per-task=1','--mem=2G',
            '--constraint=cpu&os:redhat9&os_version:9.4&os_flavour:AlmaLinux',
            '--job-name=NCM205_track_'+str(i),'--dependency='+dependency,
            '--output=submit-jobs/%x-%j.out','--error=submit-jobs/%x-%j.err','--wrap='+command]
        jid=int(run(cmd).split(';')[0]);d=live(jid)
        receipt['cpu_observers'].append(jid);save(path,receipt)
        if d['JobState']!='PENDING' or 'gres/gpu' in d['TRES']:raise ValueError('CPU observer requested a GPU')
        predecessor=jid
    proof=graph();receipt['graph_held']=proof;save(path,receipt)
    if proof['maximum_gpu_antichain']>4:raise ValueError('Extension exceeds four GPU lanes')
    for jid in [*(d['job_id'] for d in receipt['new_jobs']),*receipt['cpu_observers']]:
        run(['scontrol','--clusters=htc','release',str(jid)])
    receipt['released']=True;save(path,receipt)
    print(json.dumps({'status':'RELEASED_60_EPOCH_CONTINUATION','first':receipt['new_jobs'][0]['job_id'],
        'last':receipt['new_jobs'][-1]['job_id'],'additional_updates':24900,'absolute_endpoint':84900,
        'completed_epoch_target':60,'gpu_graph_width':proof['maximum_gpu_antichain'],
        'observer_windows':len(receipt['cpu_observers']),'existing_model_job_mutations':0}),flush=True)


if __name__=='__main__':main()
