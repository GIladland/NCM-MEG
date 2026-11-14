"""Submit held stages, then interleave them in the existing indicator GPU lane."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from validate_content_word_auxiliary import validate
DEST=ROOT/'campaign-status/content_word_auxiliary_v1/jobs.json'

def run(args):return subprocess.check_output(args,text=True).strip()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def job(j):
    raw=run(['scontrol','--clusters=htc','show','job',str(j),'-o'])
    return {'raw':raw,**dict(re.findall(r'(\S+?)=(\S+)',raw))}

def main():
    if DEST.exists():raise FileExistsError('inspect existing submission')
    import validate_content_word_auxiliary as v
    cache={};real_sha=v.sha
    def cached(p):
        p=Path(p);s=p.stat();key=(str(p),s.st_size,s.st_mtime_ns)
        if key not in cache:cache[key]=real_sha(p)
        return cache[key]
    v.sha=cached
    for n in range(121,125):validate(ROOT/f'experiment-manifests/NCM-{n:03d}.json',pending=True)
    recovery=json.loads((ROOT/'campaign-status/sherlock_moth_indicator_v1/storage_recovery_20261030.json').read_text())
    if not recovery['released']:raise ValueError('MOTH recovery not released')
    indicator=next(x['job_id'] for x in recovery['jobs'] if x['experiment_id']=='NCM-117')
    # Existing own-arm scientific edges from the immutable submission receipts.
    own={}
    for rel in ['sherlock_moth_indicator_v1/jobs.json','overnight_content20_v1/jobs.json']:
        for row in json.loads((ROOT/'campaign-status'/rel).read_text())['jobs']:
            dep=row.get('dependency','')
            if dep.startswith('afterok:'):own[row['job_id']]=int(dep.split(':')[1])
            elif row.get('afterok') is not None:own[row['job_id']]=int(row['afterok'])
    own[9211656]=indicator
    existing=[9211656,9209410,9211657,9209411,9211658,9209412,*range(9211659,9211670)]
    r={'registered_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
       'campaign':'content_word_auxiliary_v1','authorization':'User requests one new content/anti-collapse experiment alongside recovery.',
       'submission_source_sha256':sha(Path(__file__)),
       'scientific_manifest_sha256':{f'NCM-{n:03d}':sha(ROOT/f'experiment-manifests/NCM-{n:03d}.json') for n in range(121,125)},
       'existing_manifest_sha256':{f'NCM-{n:03d}':sha(ROOT/f'experiment-manifests/NCM-{n:03d}.json') for n in [117,118,119,120,99]},
       'qos':'standard','campaign_gpu_limit':2,'jobs':[],'released':False,
       'policy':'Reuse indicator lane; both MOTH arms retain gates and first full5000 updates before auxiliary fitted gates. Plain lane and healthy older jobs unchanged.',
       'before':{str(j):job(j) for j in existing}}
    if any(x['JobState']!='PENDING' or x['RunTime']!='00:00:00' for x in r['before'].values()):raise ValueError('existing lane started; replan required')
    DEST.parent.mkdir(parents=True,exist_ok=True)
    def save():DEST.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    save()
    # Hold the existing unstarted lane before creating any intermediate graph.
    run(['scontrol','--clusters=htc','hold',','.join(map(str,existing))])
    phases={}
    for n in range(121,125):
        endpoints=list(range(5000,60001,5000)) if n==124 else [None]
        for endpoint in endpoints:
            jid=int(run(['sbatch','--clusters=htc','--hold','--parsable',
                '--time='+{121:'00:20:00',122:'03:00:00',123:'06:00:00',124:'03:30:00'}[n],
                f'--job-name=NCM{n}_content_words_{endpoint or "gate"}',
                f'--export=ALL,NCM_CONTENT_ID=NCM-{n:03d},NCM_CONTENT_END_UPDATE={endpoint or ""}',
                'submit-jobs/content_word_auxiliary.sbatch']).split(';')[0])
            phases[(n,endpoint)]=jid
            r['jobs'].append({'job_id':jid,'experiment_id':f'NCM-{n:03d}','target_update':endpoint});save()
    smoke=phases[(121,None)];cap4=phases[(122,None)];cap32=phases[(123,None)]
    own[cap4]=smoke;own[cap32]=cap4
    previous=cap32
    for endpoint in range(5000,60001,5000):
        jid=phases[(124,endpoint)];own[jid]=previous;previous=jid
    lane=[indicator,smoke,9211656,9209410,9211657,9209411,9211658,9209412,
          cap4,9211659,cap32,9211660]
    for index,endpoint in enumerate(range(5000,60001,5000)):
        lane.append(phases[(124,endpoint)])
        if index<9:lane.append(9211661+index)
    # All twelve content segments and all twelve existing indicator segments
    # occur once. The final indicator segments can finish before content does.
    if len(lane)!=len(set(lane)):raise ValueError('duplicate lane writer')
    positions={j:i for i,j in enumerate(lane)}
    for j,pred in own.items():
        if j in positions and pred in positions and positions[pred]>=positions[j]:raise ValueError('cycle')
    r['lane']=lane;r['own_scientific_predecessors']={str(j):p for j,p in own.items() if j in positions};save()
    affected=lane[1:]
    # Strip only obsolete pacing edges while all affected jobs are held.
    def dep(pred):
        try:s=job(pred)
        except subprocess.CalledProcessError:
            state=run(['sacct','--clusters=htc','-j',str(pred),'-n','-X','-P','-o','JobIDRaw,State'])
            if f'{pred}|COMPLETED' in state:return None
            raise
        if s['JobState']=='COMPLETED':return None
        return f'afterok:{pred}'
    for jid in affected:
        state=job(jid)
        if state['JobState']!='PENDING' or state['RunTime']!='00:00:00':raise ValueError('job changed')
        scientific=dep(own[jid]) if jid in own else None
        run(['scontrol','--clusters=htc','update',f'JobId={jid}','Dependency='+(scientific or '')])
    for index,jid in enumerate(lane[1:],1):
        scientific=dep(own[jid]) if jid in own else None
        pacing=lane[index-1]
        deps=([scientific] if scientific else [])
        if own.get(jid)!=pacing:deps.append(f'afterany:{pacing}')
        run(['scontrol','--clusters=htc','update',f'JobId={jid}','Dependency='+','.join(deps)])
        r.setdefault('after',{})[str(jid)]=job(jid);save()
    for key in ['scientific_manifest_sha256','existing_manifest_sha256']:
        for eid,digest in r[key].items():
            if sha(ROOT/f'experiment-manifests/{eid}.json')!=digest:raise ValueError('registration changed')
    run(['scontrol','--clusters=htc','release',','.join(map(str,affected))])
    r['released']=True;r['released_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
    print(json.dumps({'receipt':str(DEST),'jobs':r['jobs'],'released':True},indent=2))

if __name__=='__main__':main()
