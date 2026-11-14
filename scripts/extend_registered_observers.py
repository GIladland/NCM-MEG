#!/usr/bin/env python3
"""Append separately registered CPU windows after the existing terminal observer."""
import argparse,datetime,hashlib,json,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def run(args):return subprocess.check_output(args,cwd=ROOT,text=True).strip()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p);tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def live(j):
    raw=run(['scontrol','--clusters=htc','show','job',str(j),'-o'])
    return {'raw':raw,**dict(re.findall(r'(\S+?)=(\S+)',raw))}

def main():
    p=argparse.ArgumentParser();p.add_argument('--registration',required=True,type=Path);a=p.parse_args()
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC only')
    reg=read(a.registration);out=a.registration.parent;receipt_path=out/'jobs.json'
    if receipt_path.exists():raise FileExistsError('Existing extension receipt; inspect instead of duplicating')
    if sha(__file__)!=reg['submitter_sha256'] or reg['windows']!=8:raise ValueError('Unregistered extension/source')
    for rel,h in reg['sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Original observer source changed: '+rel)
    base=ROOT/'campaign-status/overnight_20261102';config=read(base/'supervision/active_config.json')
    if config['max_exact_retries']!=2:raise ValueError('Training recovery budget changed')
    predecessor=reg['after_job'];old=live(predecessor)
    if old['JobState'] not in {'RUNNING','COMPLETING','COMPLETED'}:raise ValueError('Existing terminal window needs review')
    rows=run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T'])
    for line in rows.splitlines():
        jid,name,state=line.split('|')
        if any(s in name for s in ['NCM_observe_bundle_','NCM_observe_ext_','_supervisor_','_metrics_','NCM170_']) and int(jid)!=predecessor:
            raise ValueError('Another observation window is pending/active: '+line)
    receipt={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'registration_sha256':sha(a.registration),
             'predecessor':old,'status':'SUBMITTING_HELD','jobs':[],'new_scientific_runs':0,'gpu_count':0,'final_test_opened':False}
    save(receipt_path,receipt)
    for i in range(8):
        cmd=(f'cd {ROOT} && export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONPATH={ROOT}:{ROOT}/scripts '
             '&& exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/run_registered_observation_bundle.py')
        job=int(run(['sbatch','--clusters=htc','--hold','--parsable','--partition=short,interactive','--account=engs-pnpl','--qos=standard',
                     '--cpus-per-task=1','--mem=8G','--exclude=htc-g010','--time=01:10:00',f'--job-name=NCM_observe_ext_{i:02d}',
                     '--output=submit-jobs/%x-%j.out','--error=submit-jobs/%x-%j.err','--dependency=afterany:'+str(predecessor),'--wrap='+cmd]).split(';')[0])
        receipt['jobs'].append({'job_id':job,'dependency':'afterany:'+str(predecessor)});save(receipt_path,receipt);predecessor=job
    for entry in receipt['jobs']:
        d=live(entry['job_id'])
        if d['JobState']!='PENDING' or d['RunTime']!='00:00:00' or 'gres/gpu' in d.get('TRES',''):raise ValueError('Held CPU resource audit failed')
        entry['held_resource_audit']=d
    receipt['status']='HELD_RESOURCES_AND_SERIAL_GRAPH_VERIFIED';save(receipt_path,receipt)
    for entry in receipt['jobs']:
        run(['scontrol','--clusters=htc','release',str(entry['job_id'])]);entry['released']=True;save(receipt_path,receipt)
    receipt['status']='RELEASED';save(receipt_path,receipt)
    print(json.dumps({'status':receipt['status'],'jobs':[j['job_id'] for j in receipt['jobs']],'after_job':reg['after_job']}))

if __name__=='__main__':main()
