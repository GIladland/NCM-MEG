"""Bounded shared admission for user33k-to50 and Armeni subject001-to40."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm')]
OUT=ROOT/'campaign-status/scaling_armeni_admission_20261210'
REG=OUT/'registration.json';STATE=OUT/'state.json'
LOCK=ROOT/'campaign-status/no_ada_20261111/dispatcher.lock'
FILES=['scripts/scaling_armeni_admission_20261210.py','scripts/scaling_armeni_gpu_20261210.py',
       'brainncm/scaling33_epoch50_20261210.py','tests/test_scaling33_epoch50_20261210.py',
       'tests/test_scaling_armeni_admission_20261210.py',
       'scripts/scaling_armeni_quality_20261210.py',
       'brainncm/development_quality_20261208.py',
       'campaign-status/scaling_armeni_reference_flags_20261210.json',
       'submit-jobs/scaling_armeni_cpu_20261210.sbatch','submit-jobs/scaling_armeni_gpu_20261210.sbatch']
TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE'}


def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def save(path,value):
    path=Path(path);temporary=path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)
def write_new(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
def run(command):return subprocess.check_output(command,cwd=ROOT,text=True,stderr=subprocess.STDOUT,timeout=180).strip()
def account(job):
    from monitor_epoch30_code_corruption import account as parent
    return parent(job)


def storage_required(other_outstanding,own_outstanding):
    return 34*2**30+other_outstanding+own_outstanding


def other_reserves():
    return sum(read(ROOT/'campaign-status'/x/'training_state.json')['outstanding_bytes']
               for x in ['t5_scaling_20261207','t5_scaling_44k_20261208'])


def own_reserve(state):
    # Subtract verified allocated bytes so completed snapshots are not charged
    # both against free space and again against remaining obligations.
    def size(paths):
        total=0
        for path in paths:
            try:
                if path.is_file() and not path.is_symlink():total+=path.stat().st_size
            except FileNotFoundError:pass  # atomic checkpoint rename
        return total
    used={'extension':size(OUT.rglob('*')) if OUT.exists() else 0,'armeni':0}
    destination=ROOT/'artifacts/NCM-529'
    for epoch in range(41,51):
        used['extension']+=size(destination.glob(f'*epoch_{epoch:03d}*'))
    for root in [ROOT/'campaign-status/armeni_ncm_pilot_20261210',ROOT/'artifacts/armeni_ncm_pilot_20261210']:
        if root.exists():used['armeni']+=size(root.rglob('*'))
    return sum(max(0,x['reserve_bytes']-used[name]) for name,x in state['arms'].items()
               if x['stage'] not in ['COMPLETED','STOPPED_EXECUTION_FAILURE'])


def check_space():
    state=read(STATE)
    needed=storage_required(other_reserves(),own_reserve(state))
    if shutil.disk_usage(ROOT/'artifacts').free<needed:
        raise ValueError('Shared floor plus scaling/extension/Armeni reservations not available')
    return needed


def verify_registration():
    r=read(REG)
    if dt.datetime.now(dt.timezone.utc)>=dt.datetime.fromisoformat(r['expires_utc']):
        raise ValueError('Seven-day admission expiry')
    for name,expected in r['sources'].items():
        if sha(ROOT/name)!=expected:raise ValueError('Admission source changed: '+name)
    if sha(ROOT/'experiment-manifests/NCM-529.json')!=r['extension']['manifest_sha256']:
        raise ValueError('Original33k manifest changed')
    from brainncm.scaling33_epoch50_20261210 import transformed_source
    for proof,key in [(False,'production_sha256'),(True,'proof_source_sha256')]:
        if hashlib.sha256(transformed_source(proof=proof).encode()).hexdigest()!=r['extension'][key]:
            raise ValueError('Continuation composed source changed')
    return r


def register():
    import t5_scaling_campaign_20261207 as parent
    from brainncm.scaling33_epoch50_20261210 import transformed_source
    from brainncm.checkpoint_metadata_20261128 import read_metadata
    mp=ROOT/'experiment-manifests/NCM-529.json';m=parent.verify(mp)
    root=Path(m['artifact_root']);result=read(root/'result.json');resume=root/'resume.pt'
    if (result['status'],result['update'],result['epoch'])!=('COMPLETED_FIXED40',166400,40):
        raise ValueError('Original exact40 not complete')
    if account(9643032)!=('COMPLETED','0:0'):raise ValueError('Original40 writer not terminal0:0')
    metadata,_=read_metadata(resume);state=metadata['state']
    if (state['update']!=166400 or state['epoch']!=40 or state['cursor']!=0 or state['order']
            or metadata['scheduler']['last_epoch']!=166400):raise ValueError('Exact40 resume boundary missing')
    if not {'models','optimizer','scheduler','python_rng','numpy_rng','torch_rng','cuda_rng'}<=metadata.keys():
        raise ValueError('Incomplete original resume')
    for epoch in range(1,41):
        for filename in [f'validation1027_native_epoch_{epoch:03d}.json',f'loss_epoch_{epoch:03d}.json',f'model_epoch_{epoch:03d}.pt']:
            if not (root/filename).exists():raise ValueError('Original history missing '+filename)
    OUT.mkdir(exist_ok=False)
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        from brainncm.slurm_inventory_20261201 import gpu_inventory
        inventory=gpu_inventory(ROOT,runner=run)
        if any('33276' in name or 'armeni' in name.lower() for _,name in inventory):
            raise ValueError('Existing science writer/request; no duplicate')
        state={'status':'ACTIVE','utc':now(),'jobs':[],'callbacks':[],
               'arms':{'extension':{'stage':'READY_PROOF','end':171400,'reserve_bytes':14*2**30},
                       'armeni':{'stage':'WAITING_DATA','end':5000,'reserve_bytes':26*2**30}},'events':[]}
        if shutil.disk_usage(ROOT/'artifacts').free<storage_required(other_reserves(),own_reserve(state)):
            raise ValueError('Joint reservation does not fit')
        archive=OUT/'original40';archive.mkdir()
        for filename in ['resume.pt','result.json','runtime.json','validation1027_native_epoch_040.json','loss_epoch_040.json']:
            shutil.copyfile(root/filename,archive/filename)
        initial_sha=sha(resume)
        if sha(archive/'resume.pt')!=initial_sha:raise ValueError('Archive checksum differs')
        r={'status':'REGISTERED_USER_AUTHORIZED_33K50_AND_ARMENI00140','utc':now(),
           'expires_utc':(dt.datetime.now(dt.timezone.utc)+dt.timedelta(days=7)).isoformat(),
           'authorization':'User Dec10 confirms33k50/44k40 and authorizes Armeni001 training with available GPU capacity.',
           'sources':{p:sha(ROOT/p) for p in FILES},
           'extension':{'manifest_sha256':sha(mp),'original_result_sha256':sha(root/'result.json'),
                        'initial_resume_sha256':initial_sha,'original40_snapshot_preserved':True,
                        'production_sha256':hashlib.sha256(transformed_source().encode()).hexdigest(),
                        'proof_source_sha256':hashlib.sha256(transformed_source(proof=True).encode()).hexdigest(),
                        'start_update':166400,'end_update':208000,'target_epochs':50,
                        'LR':'Original180000 cosine horizon/0.1floor; no scheduler reset or retiming',
                        'proof':'Actual e40 uninterrupted4 equals2+2 in isolated copies; proof weights not promoted'},
           'armeni':{'subject':'001','target_epochs':40,'seed':84,'recipe':'12ADA+12temporal,p05,noaux',
                     'data_release_required':True,'actual_training32_proof_required':True,
                     'scientific_capacity_pass_claimed':False,'scope':'User-authorized exploratory first native pilot after actual production proof; no long-capacity run or fabricated gate receipt.'},
           'GPU_cap_including_pending_held':4,'QoS':'standard','floor_GiB':34,
           'no_automatic_scientific_retry':True,'max_GPU_allocations':64,'max_CPU_callbacks':672,
           '44k_controller_unchanged':True,'protected_opened':False}
        # Bind every original Armeni source now, before any GPU proof.
        r['armeni_sources']={p:sha(ROOT/p) for p in ['scripts/armeni_ncm_pilot_20261210.py','brainncm/armeni_equal12_runtime_20261204.py','brainncm/armeni_ncm_data_20261204.py']}
        r['sources'].update(r['armeni_sources'])
        write_new(REG,r);save(STATE,state)
    print(json.dumps({'status':r['status'],'reserve_GiB':40,'registration_sha256':sha(REG)}),flush=True)


def submit_gpu(state,arm,action):
    from brainncm.slurm_inventory_20261201 import gpu_inventory
    verify_registration();check_space()
    inventory=gpu_inventory(ROOT,runner=run)
    if len(inventory)>=4:return
    if len(state['jobs'])>=64:raise ValueError('GPU allocation budget exhausted')
    if arm=='extension':
        m=read(ROOT/'experiment-manifests/NCM-529.json')
        if action=='train' and read(OUT/'extension_proof.json')['status']!='PASSED':raise ValueError('Extension proof missing')
    else:
        import armeni_ncm_pilot_20261210 as pilot
        m=pilot.verify(pilot.MANIFEST,require_proof=action=='train')
    minutes=240 if action=='proof' or arm=='armeni' else 720
    name='PNT_33k_to50_'+action if arm=='extension' else 'PNT_armeni001_'+action
    mem=96 if arm=='extension' and action=='train' else 48
    command=['sbatch','-M','htc','--hold','--parsable','--no-requeue','--job-name='+name,
             '--mem='+str(mem)+'G','--time='+str(minutes),
             'submit-jobs/scaling_armeni_gpu_20261210.sbatch',arm,action,str(state['arms'][arm]['end'])]
    state['submission_intent']={'arm':arm,'action':action,'command':command,'utc':now()};save(STATE,state)
    jid=int(run(command).split(';')[0])
    entry={'job_id':jid,'arm':arm,'action':action,'end':state['arms'][arm]['end'],'processed':False,'command':command}
    state['jobs'].append(entry);state['arms'][arm].update(stage='SUBMITTED_'+action.upper(),job_id=jid)
    state.pop('submission_intent',None);save(STATE,state)
    detail=run(['scontrol','-M','htc','show','job',str(jid),'-o'])
    fields=dict(x.split('=',1) for x in detail.split() if '=' in x)
    expected={'JobState':'PENDING','Reason':'JobHeldUser','QOS':'standard','NumCPUs':'4',
              'MinMemoryNode':str(mem)+'G','WorkDir':str(ROOT),'Requeue':'0','TresPerNode':'gpu:l40s:1'}
    if any(fields.get(k)!=v for k,v in expected.items()) or len(gpu_inventory(ROOT,runner=run))>4:
        raise ValueError('New GPU remains held: resource guard failed')
    entry['held_detail']=detail;save(STATE,state)
    run(['scontrol','-M','htc','release',str(jid)])


def tick():
    verify_registration()
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=read(STATE)
        if state['status']!='ACTIVE':return
        if state.get('submission_intent'):raise ValueError('Unresolved submission intent; no duplicate')
        for job in state['jobs']:
            if job['processed']:continue
            accounting=account(job['job_id'])
            if accounting[0] not in TERMINAL:continue
            job.update(processed=True,accounting=list(accounting));spec=state['arms'][job['arm']]
            if accounting!=('COMPLETED','0:0'):
                spec.update(stage='STOPPED_EXECUTION_FAILURE',failure=list(accounting));continue
            if job['action']=='proof':
                if job['arm']=='extension':
                    proof=read(OUT/'extension_proof.json')
                    if proof['status']!='PASSED' or proof['registration_sha256']!=sha(REG):raise ValueError('Unbound extension proof')
                else:
                    import armeni_ncm_pilot_20261210 as pilot
                    pilot.verify(pilot.MANIFEST,require_proof=True)
                spec['stage']='READY_TRAIN'
            elif job['arm']=='extension':
                from brainncm.scaling33_epoch50_20261210 import BOUNDARIES,END
                end=read(OUT/('completion_'+str(job['job_id'])+'.json'))['last_end']
                if end==END:
                    result=read(ROOT/'artifacts/NCM-529/continuation50_result.json')
                    if (result['status'],result['update'],result['epoch'])!=('COMPLETED_FIXED50',208000,50):raise ValueError('Invalid50 completion')
                    spec['stage']='COMPLETED'
                else:spec.update(stage='READY_TRAIN',end=BOUNDARIES[BOUNDARIES.index(end)+1])
            else:
                import armeni_ncm_pilot_20261210 as pilot
                manifest=pilot.verify(pilot.MANIFEST)
                end=job['end'];target=manifest['updates']
                result=read(pilot.RUN/('result.json' if end==target else f'SEGMENT_{end:06d}.json'))
                if result['update']!=end:raise ValueError('Missing native committed boundary')
                if end==target:
                    if result['status']!='COMPLETED_FIXED40' or result['epoch']!=40:raise ValueError('Invalid native40 completion')
                    spec['stage']='COMPLETED'
                else:spec.update(stage='READY_TRAIN',end=manifest['segment_ends'][manifest['segment_ends'].index(end)+1])
        spec=state['arms']['armeni']
        if spec['stage']=='WAITING_DATA':
            import armeni_ncm_pilot_20261210 as pilot
            if pilot.MANIFEST.exists():
                manifest=pilot.verify(pilot.MANIFEST,require_proof=False)
                if manifest['training_rows']!=3324 or manifest['validation_rows']!=312 or manifest['full_epochs']!=40:
                    raise ValueError('Unexpected actual Armeni counts/budget')
                write_new(OUT/'armeni_binding.json',{'manifest_sha256':sha(pilot.MANIFEST),'release_sha256':manifest['release_sha256'],
                         'registration_sha256':sha(REG),'updates':manifest['updates'],'utc':now()})
                spec.update(stage='READY_PROOF',target=manifest['updates'])
        save(STATE,state)
        for arm in ['extension','armeni']:
            stage=state['arms'][arm]['stage']
            if stage in ['READY_PROOF','READY_TRAIN']:
                try:submit_gpu(state,arm,'proof' if stage=='READY_PROOF' else 'train')
                except ValueError as error:
                    if 'reservations not available' in str(error):
                        state['events'].append({'utc':now(),'event':'WAITING_STORAGE','reason':str(error)});break
                    raise
        state.update(utc=now(),free_bytes=shutil.disk_usage(ROOT/'artifacts').free,
                     outstanding_bytes=own_reserve(state))
        if all(x['stage'] in ['COMPLETED','STOPPED_EXECUTION_FAILURE'] for x in state['arms'].values()):
            state['status']='TERMINAL'
        save(STATE,state)


def submit_cpu(state,dependency=None):
    if len(state['callbacks'])>=672:raise ValueError('CPU callback budget exhausted')
    command=['sbatch','-M','htc','--parsable','--job-name=PNT_scaling_armeni_watch']
    if dependency:command+=['--dependency=afterany:'+str(dependency)]
    jid=int(run(command+['submit-jobs/scaling_armeni_cpu_20261210.sbatch']).split(';')[0])
    state['callbacks'].append(jid);save(STATE,state);return jid


def watch():
    verify_registration();job=os.environ['SLURM_JOB_ID']
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=read(STATE)
        if state['status']!='ACTIVE':return
        submit_cpu(state,job)
    until=time.monotonic()+25*60
    while time.monotonic()<until:
        try:
            tick()
            from scaling_armeni_quality_20261210 import update
            update()
        except Exception as error:
            with LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX);state=read(STATE)
                state.update(status='STOPPED_CONTROLLER_ERROR',reason=repr(error),utc=now());save(STATE,state)
            raise
        if read(STATE)['status']!='ACTIVE':return
        time.sleep(30)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['register','start','watch','tick']);args=parser.parse_args()
    if args.action=='register':register()
    elif args.action=='watch':watch()
    elif args.action=='tick':tick()
    else:
        verify_registration()
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);state=read(STATE)
            if state['callbacks']:raise ValueError('Controller already exists; inspect, do not duplicate')
            print(submit_cpu(state),flush=True)
