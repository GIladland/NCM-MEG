#!/usr/bin/env python3
"""Independent p05 architecture stages under the original shared global lock."""
import datetime as dt,fcntl,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from register_direct_o768_p05_20261118 import read,sha
from register_code_corruption import provenance_verify
from monitor_epoch30_code_corruption import next_request,account,gpu_jobs,TERMINAL
from brainncm.loss_dynamics_v2 import validate_future_manifest
OUT=ROOT/'campaign-status/direct_o768_p05_20261118'

def run(args):return subprocess.check_output(args,cwd=ROOT,text=True,stderr=subprocess.STDOUT).strip()
def save(p,v):
    t=p.with_suffix('.tmp.json');t.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n');t.replace(p)
def room(jobs):return len(jobs)<4 and sum(n.startswith('NAD_') for _,n in jobs)<3

def main():
    reg=read(OUT/'registration.json')
    for rel,h in reg['sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Source drift: '+rel)
    for eid,h in reg['manifest_sha256'].items():
        if sha(ROOT/f'experiment-manifests/{eid}.json')!=h:raise ValueError('Manifest drift')
    if read(OUT/'preflight.json')['status']!='PASSED':raise ValueError('Preflight missing')
    with (ROOT/reg['resource_policy']['shared_dispatcher_lock']).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);ready=[]
        for family,seeds in reg['arms'].items():
            p=OUT/f'lane_{family}.json';l=read(p) if p.exists() else {'family':family,'jobs':[],'events':[],'next_request':{'experiment_id':seeds['82'][0],'end_update':2,'attempt':1}}
            if l.get('status')=='TERMINAL':continue
            if l['jobs']:
                prior=l['jobs'][-1];state,exitcode=account(prior['job_id'])
                if state not in TERMINAL:continue
                if l.get('processed_job_id')!=prior['job_id']:
                    request,record=next_request(prior,state,exitcode,{'arms':seeds});l['processed_job_id']=prior['job_id'];l['next_request']=request
                    l['events'].append({'job_id':prior['job_id'],'state':state,'exitcode':exitcode,'record_status':(record or {}).get('status')})
                    if request is None:l.update(status='TERMINAL',terminal_record=record);save(p,l);continue
            l['status']='READY_FOR_GLOBAL_SLOT';l.setdefault('ready_at_utc',dt.datetime.now(dt.timezone.utc).isoformat());save(p,l)
            if l.get('next_request'):
                m=read(ROOT/f'experiment-manifests/{l["next_request"]["experiment_id"]}.json');ready.append((p,l,m))
        ready.sort(key=lambda x:({'smoke':0,'capacity4':1,'capacity32':2,'full':3}[x[2]['phase']],x[1]['ready_at_utc'],x[1]['family']))
        while ready and room(gpu_jobs()):
            p,l,m=ready.pop(0);request=l['next_request'];provenance_verify(ROOT/f'experiment-manifests/{m["experiment_id"]}.json');validate_future_manifest(m,ROOT)
            wall='00:45:00' if m['phase']=='smoke' else '12:00:00' if m['phase']=='capacity32' else '08:00:00'
            slug='DIRECT05' if m['family']=='DIRECT_CC05' else 'O768NOAUX05'
            cmd=['sbatch','--clusters=htc','--hold','--parsable',f'--job-name=NAD_{slug}_s82_{m["phase"]}_{request["end_update"]}_a{request["attempt"]}','--time='+wall,f'--export=ALL,PNT_MANIFEST=experiment-manifests/{m["experiment_id"]}.json,PNT_END={request["end_update"]}','submit-jobs/direct_o768_p05_model_20261118.sbatch']
            jid=int(run(cmd).split(';')[0]);entry={**request,'job_id':jid,'command':cmd,'released':False};l['jobs'].append(entry);l.update(next_request=None,status='HELD_FOR_RESOURCE_PROOF');save(p,l)
            proof=gpu_jobs()
            if len(proof)>4 or sum(n.startswith('NAD_') for _,n in proof)>3:raise ValueError('Leave held: resource cap')
            cb=['sbatch','--clusters=htc','--hold','--parsable','--dependency=afterany:'+str(jid),'--job-name=NAD_p05_pair_route','submit-jobs/direct_o768_p05_route_20261118.sbatch'];cid=int(run(cb).split(';')[0]);entry['controller_job_id']=cid;entry['resource_proof']=proof;save(p,l)
            run(['scontrol','--clusters=htc','release',str(cid)]);run(['scontrol','--clusters=htc','release',str(jid)]);entry['released']=True;l['status']='SCHEDULED';save(p,l)
        if ready:
            waiting=read(OUT/'resource_wait.json') if (OUT/'resource_wait.json').exists() else {'jobs':[]}
            live=[j for j in waiting['jobs'] if j!=int(os.environ.get('SLURM_JOB_ID','0')) and account(j)[0] not in TERMINAL]
            if not live:
                if len(waiting['jobs'])>=432:raise ValueError('Bounded resource wait exhausted')
                cmd=['sbatch','--clusters=htc','--hold','--parsable','--begin=now+10minutes','--job-name=NAD_p05_pair_wait','submit-jobs/direct_o768_p05_route_20261118.sbatch'];jid=int(run(cmd).split(';')[0]);waiting['jobs'].append(jid);save(OUT/'resource_wait.json',waiting);run(['scontrol','--clusters=htc','release',str(jid)])
        print(json.dumps({'status':'DISPATCHED_WITH_GATES_AND_CAPS','waiting':[l['family'] for _,l,_ in ready]}))
if __name__=='__main__':main()
