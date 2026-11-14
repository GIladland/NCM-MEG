#!/usr/bin/env python3
"""Inherit the terminal margin GPU lane and renew bounded existing observers."""
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'campaign-status/coarse_followup_20261104'
BASE=ROOT/'campaign-status/overnight_20261102'
PYTHON='/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python'
def run(args):return subprocess.check_output(args,cwd=ROOT,text=True).strip()
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    tmp=Path(p).with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def live(j):
    raw=run(['scontrol','--clusters=htc','show','job',str(j),'-o'])
    return {'raw':raw,**dict(re.findall(r'(\S+?)=(\S+)',raw))}

def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC only')
    OUT.mkdir(exist_ok=True);path=OUT/'jobs.json'
    if path.exists():raise FileExistsError('Inspect existing submission receipt instead of duplicating')
    registration=read(OUT/'registration.json')
    if registration['submitter_sha256']!=sha(__file__):raise ValueError('Operator source differs')
    for eid,h in registration['manifest_sha256'].items():
        if sha(ROOT/f'experiment-manifests/NCM-{eid}.json')!=h:raise ValueError('Manifest differs')
    preflight=run([PYTHON,'scripts/run_coarse_followups.py','--preflight-only'])
    queued=run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T|%b'])
    if any('_supervisor_' in l or '_metrics_' in l or 'NCM170_' in l or 'NCM_observe_bundle_' in l for l in queued.splitlines()):
        raise ValueError('Existing observer remains active or queued')
    with (BASE/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=read(BASE/'supervision/active_config.json')
        if config['max_exact_retries']!=2:raise ValueError('Existing recovery budget differs')
        specs=[s for s in config['jobs'] if s['experiment_id']=='NCM-131']
        last=max(specs,key=lambda s:s['completion_updates'])
        if last['completion_updates']!=60000:raise ValueError('Not the registered terminal margin segment')
        predecessor=last['job_id'];before=live(predecessor)
        if before['JobState'] not in {'RUNNING','COMPLETING','COMPLETED','PENDING'}:
            raise ValueError('Terminal lane requires state review')
        save(OUT/'supervision_before.json',config)
        monitor=read(BASE/'monitor_config.json');save(OUT/'monitor_before.json',monitor)
        receipt={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'preflight':preflight,
                 'submitter_sha256':sha(__file__),'campaign_gpu_cap':4,'terminal_margin_predecessor':predecessor,
                 'predecessor_before':before,'queue_before':queued.splitlines(),'new_jobs':[],'released':False,
                 'active_scientific_writers_interrupted':0,'final_test_opened':False}
        save(path,receipt)
        def submit(args,role):
            jid=int(run(['sbatch','--clusters=htc','--hold','--parsable',*args]).split(';')[0])
            receipt['new_jobs'].append({'job_id':jid,'role':role});save(path,receipt);return jid
        first=submit(['--job-name=NCM178_coarse_followups','--dependency=afterok:'+str(predecessor),'submit-jobs/coarse_followups.sbatch'],'frozen_pair_attempt1')
        retry=submit(['--job-name=NCM178_infra_retry_only','--dependency=afterany:'+str(first),
                      '--export=ALL,NCM_FOLLOWUP_PREVIOUS_ATTEMPT='+str(first),'submit-jobs/coarse_followups.sbatch'],'single_serial_infrastructure_retry_or_skip')
        scorer=submit(['--job-name=NCM180_181_comparison','--dependency=afterany:'+str(retry),'submit-jobs/coarse_followup_metrics.sbatch'],'guarded_coverage_semantic_comparison_and_existing_entry_publication')
        for entry in receipt['new_jobs']:
            d=live(entry['job_id'])
            if d['JobState']!='PENDING' or d['RunTime']!='00:00:00':raise ValueError('Held job changed state')
            gpu='gres/gpu=1' in d.get('TRES','')
            if gpu!=(entry['job_id'] in [first,retry]):raise ValueError('Held GPU resource mismatch')
            entry['held_resource_audit']=d
        receipt['graph_verified']=True;save(path,receipt)
        # Allows exact recovery to replace the terminal predecessor edge before
        # the new allocation can start. Frozen inference has its own single retry.
        config['extra_dependency_jobs']=sorted(set(config.get('extra_dependency_jobs',[])+[first,retry,scorer]))
        config['coarse_followup_registration']=str(OUT/'registration.json')
        save(BASE/'supervision/active_config.json',config)
        monitor['job_ids']=sorted(set(monitor['job_ids']+[first,retry,scorer]))
        save(BASE/'monitor_config.json',monitor)
        for entry in receipt['new_jobs']:
            run(['scontrol','--clusters=htc','release',str(entry['job_id'])]);entry['released']=True;save(path,receipt)
        receipt['released']=True;save(path,receipt)
    # Unmodified observation worker, new separately registered bounded window
    # allocation receipts. Its original source and runtime contract stay intact.
    sys.path.insert(0,str(ROOT/'scripts'))
    import submit_registered_observation_bundle as bundles
    bundles.STATUS=OUT/'observations'
    bundles.main()
    receipt['observation_jobs']=read(bundles.STATUS/'jobs.json')['jobs'];save(path,receipt)
    print(json.dumps({'new_jobs':receipt['new_jobs'],'observation_count':len(receipt['observation_jobs'])}))

if __name__=='__main__':main()
