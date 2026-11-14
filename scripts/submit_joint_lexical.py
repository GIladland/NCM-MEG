#!/usr/bin/env python3
"""Submit a held, serial fourth lane; prove campaign GPU concurrency <=4."""
import datetime,hashlib,json,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'campaign-status/joint_lexical_20261105'
PYTHON='/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python'
def run(args):return subprocess.check_output(args,cwd=ROOT,text=True).strip()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def live(job):
    raw=run(['scontrol','--clusters=htc','show','job',str(job),'-o']);return {'raw':raw,**dict(re.findall(r'(\S+?)=(\S+)',raw))}
def graph_audit():
    queue=run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T|%R'])
    jobs={}
    for line in queue.splitlines():
        jid,name,state,reason=line.split('|',3)
        if not name.startswith('NCM') or reason=='(DependencyNeverSatisfied)':continue
        if not jid.isdigit():raise ValueError('Unexpected campaign array')
        jobs[int(jid)]=live(int(jid))
    edges={j:set() for j in jobs};gpus=[]
    for j,d in jobs.items():
        dependency=d.get('Dependency','')
        if '?' not in dependency:edges[j]={int(x) for x in re.findall(r'(?:afterok|afterany|afternotok):(\d+)',dependency) if int(x) in jobs}
        if 'gres/gpu=1' in d.get('TRES',''):gpus.append(j)
        elif re.search(r'gres/gpu=[2-9]',d.get('TRES','')):raise ValueError('Multi-GPU allocation not in campaign proof')
    def ancestors(j,seen=None):
        seen=set() if seen is None else seen
        for p in edges[j]:
            if p not in seen:seen.add(p);ancestors(p,seen)
        return seen
    order={j:ancestors(j)&set(gpus) for j in gpus};matching={}
    def augment(j,seen):
        for a in order[j]:
            if a in seen:continue
            seen.add(a)
            if a not in matching or augment(matching[a],seen):matching[a]=j;return True
        return False
    width=len(gpus)-sum(augment(j,set()) for j in gpus)
    return {'maximum_gpu_antichain':width,'gpu_jobs':gpus,'order':{str(j):sorted(v) for j,v in order.items()},'queue':queue.splitlines(),'jobs':jobs}

def main():
    if str(ROOT)!='/data/engs-pnpl/glandau/BrainNCM':raise ValueError('ARC only')
    if (OUT/'jobs.json').exists():raise FileExistsError('Inspect recorded jobs; never duplicate submission')
    reg=read(OUT/'lineages_registered.json')
    for n,h in reg['manifest_sha256'].items():
        if sha(ROOT/f'experiment-manifests/NCM-{n}.json')!=h:raise ValueError('Manifest changed')
    from validate_joint_lexical import validate
    first=validate(ROOT/'experiment-manifests/NCM-189.json',pending=True)
    for n in range(190,201):
        m=validate(ROOT/f'experiment-manifests/NCM-{n}.json',pending=True,sources_only=True)
        if m['parents']!=first['parents']:raise ValueError('Common fitted/data lineage differs')
    build=run([PYTHON,'scripts/run_joint_lexical.py','--build-only'])
    free=Path('/data/engs-pnpl/glandau/BrainNCM');disk=__import__('shutil').disk_usage(free)
    if disk.free<25*1024**3:raise ValueError('Less than25GiB free for three exact-state lineages')
    before=graph_audit()
    if before['maximum_gpu_antichain']>3:raise ValueError('No free fourth lane; preserve current work and inspect graph')
    # Existing terminal margin/variety lane must be finished; no live dependency
    # on a completed/purged scheduler ID is constructed.
    accounting=run(['sacct','--clusters=htc','-n','-X','-P','-j','9259504,9259505','--format=JobIDRaw,State,ExitCode'])
    rows=[x.split('|') for x in accounting.splitlines() if x.split('|')[0] in ['9259504','9259505']]
    if len(rows)!=2 or any(r[1:3]!=['COMPLETED','0:0'] for r in rows):raise ValueError('Terminal prior lane not complete')
    contract=read(ROOT/'experiment-manifests/joint_lexical_v1.contract.json');arms=list(contract['arms'].values());plan=[]
    for phase in range(3):
        for arm in arms:plan.append((arm['experiments'][phase],[2,5000,10000][phase],['00:30:00','08:00:00','12:00:00'][phase]))
    for end in range(5000,60001,5000):
        for arm in arms:plan.append((arm['experiments'][3],end,'06:00:00'))
    receipt={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'operator_sha256':sha(__file__),
        'new_serial_lanes':1,'max_campaign_gpus':4,'graph_before':before,'terminal_lane_accounting':accounting,
        'preflight':build,'free_bytes_before':disk.free,'plan':[{'experiment':eid,'end_update':end,'wall':wall} for eid,end,wall in plan],
        'new_jobs':[],'released':False,'existing_model_jobs_mutated':0,'existing_cpu_observers_interrupted':0,'final_test_opened':False}
    save(OUT/'jobs.json',receipt);predecessor=None
    try:
        for eid,end,wall in plan:
            primary=None
            for attempt in range(2):
                env=f'ALL,NCM_JOINT_ID={eid},NCM_JOINT_END={end}'
                if attempt:env+=',NCM_JOINT_PREVIOUS_ATTEMPT='+str(primary)
                cmd=['sbatch','--clusters=htc','--parsable','--hold','--time='+wall,
                     '--job-name='+eid.replace('-','')+f'_joint_{end}_a{attempt+1}',
                     '--export='+env]
                if predecessor:cmd+=['--dependency=afterany:'+str(predecessor)]
                cmd+=['submit-jobs/joint_lexical.sbatch']
                jid=int(run(cmd).split(';')[0])
                entry={'job_id':jid,'experiment_id':eid,'end_update':end,'attempt':attempt+1,'predecessor':predecessor,'released':False}
                receipt['new_jobs'].append(entry);save(OUT/'jobs.json',receipt)
                d=live(jid)
                if d['JobState']!='PENDING' or d['RunTime']!='00:00:00' or 'gres/gpu=1' not in d.get('TRES',''):raise ValueError('Held resource check failed')
                if predecessor and str(predecessor) not in d.get('Dependency',''):raise ValueError('Serial resource edge absent')
                entry['held_audit']=d;predecessor=jid
                if not attempt:primary=jid
        after=graph_audit()
        if after['maximum_gpu_antichain']>4:raise ValueError('Held resource graph exceeds four GPUs')
        receipt['graph_held']=after;receipt['graph_verified']=True;save(OUT/'jobs.json',receipt)
        for entry in receipt['new_jobs']:
            run(['scontrol','--clusters=htc','release',str(entry['job_id'])]);entry['released']=True;save(OUT/'jobs.json',receipt)
        receipt['released']=True;save(OUT/'jobs.json',receipt)
        print(json.dumps({'status':'RELEASED','primary_allocations':len(plan),'bounded_retry_or_skip_allocations':len(plan),'first_job':receipt['new_jobs'][0]['job_id'],'last_job':predecessor,'max_campaign_gpus':4}))
    except Exception as exc:
        receipt['operator_failure']=repr(exc);save(OUT/'jobs.json',receipt);raise
if __name__=='__main__':main()
