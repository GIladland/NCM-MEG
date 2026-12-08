"""Fresh paired-seed varsity comparison; additive sources and bounded admission.

Old scientific manifests and writers remain unchanged. Each new seed must pass
an actual four-update production/reload proof before independent full training.
Storage is reserved for admitted cells; unreserved cells remain WAITING_STORAGE.
"""
import argparse
import copy
import datetime as dt
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from register_code_corruption import read,sha,write_new,provenance_verify
from load_ahead_queue_20261130 import save,now,run
from monitor_epoch30_code_corruption import account,TERMINAL
from brainncm.slurm_inventory_20261201 import gpu_inventory

ENTRY='varsity_20261205'
OUT=ROOT/'campaign-status'/ENTRY
LOCK=ROOT/'campaign-status/no_ada_20261111/dispatcher.lock'
PLAN='experiment-plans/varsity_20261205.json'
MAN=OUT/'registration.json'
STATE=OUT/'state.json'
CPU='submit-jobs/varsity_cpu_20261205.sbatch'
GPU='submit-jobs/varsity_gpu_20261205.sbatch'
SEEDS=(84,85,86)
RECIPES={'ada12_temp12':471,'ada12_qwen12_temp12':491,'ada8_t5seq12_temp16':513}
FILES=[PLAN,'scripts/varsity_campaign_20261205.py','scripts/varsity_worker_20261205.py',
       'tests/test_varsity_20261205.py',CPU,GPU,'submit-jobs/varsity_preflight_20261205.sbatch']
END=55480
ENDS=[*range(5000,END,5000),END]
FLOOR=32*2**30

def digest(s):return hashlib.sha256(s.encode()).hexdigest()

def source_for(recipe):
    if recipe=='ada12_temp12':
        from brainncm.balanced16_40_training_source_20261203 import training_main
    elif recipe=='ada12_qwen12_temp12':
        from brainncm.dual_semantic36_training_source_20261203 import training_main
    elif recipe=='ada8_t5seq12_temp16':
        from brainncm.ada8_t5seq12_temp16_worker_source_20261205 import training_main
    else:raise ValueError('Unknown frozen recipe')
    source=training_main()
    old="group='principledNCMtests_v1'"
    if source.count(old)!=2:raise ValueError('W&B grouping sites drift')
    source=source.replace(old,"group=m['varsity_recipe']")
    compile(source,'<varsity-unchanged-numerics>','exec')
    return source

def check_sources(r):
    for p,h in r['sources'].items():
        if sha(ROOT/p)!=h:raise ValueError('Source changed: '+p)
    for key,h in r['training_sources'].items():
        if digest(source_for(key))!=h:raise ValueError('Production composition drift')
    if dt.datetime.now(dt.timezone.utc)>=dt.datetime.fromisoformat(r['expires_utc']):
        raise ValueError('Campaign expired')

def verify_parent(recipe):
    eid=RECIPES[recipe];p=ROOT/f'experiment-manifests/NCM-{eid}.json'
    if eid==513:
        from t5_user_skip_capacity_20261205 import verify_full
        return verify_full(p,'ada8_t5seq12_temp16_20261205')
    provenance_verify(p)
    if eid==491:
        import dual_semantic36_campaign_20261203 as c
        # The already registered adapter checks the immutable complete fields,
        # then normalizes only validation-view component-list ordering. JSON
        # sorting never changes the original manifest or numerical objectives.
        from brainncm.dual_semantic36_schema_view_20261203 import validate_manifest_view
        c.validate_future_manifest=validate_manifest_view
        c.verify_stage(read(p))
    else:
        import ordered_equal12_seed83_20261202 as c
        c.verify_stage(read(p))
    return read(p)

def verify(path,*,require_proof=True):
    r=read(MAN);check_sources(r);path=Path(path)
    cell=next((x for x in r['cells'] if ROOT/x['manifest']==path.resolve()),None)
    if cell is None or sha(path)!=cell['manifest_sha256']:raise ValueError('Foreign/changed varsity manifest')
    parent=verify_parent(cell['recipe'])
    if sha(ROOT/f"experiment-manifests/NCM-{RECIPES[cell['recipe']]}.json")!=r['parents'][cell['recipe']]:
        raise ValueError('Original recipe manifest changed')
    m=provenance_verify(path)
    if m['seed']!=cell['seed'] or m['varsity_recipe']!=cell['recipe'] or m['updates']!=END or m['segment_ends']!=ENDS:
        raise ValueError('Cell/budget drift')
    for key in ['family','data_root','asset_ready_sha256','parents','batch_size','controls','validation_controls_path',
                'confirmation_path','no_exact_generation','test_lock_state','optimizer','conditioning_code_corruption',
                'training_rows','validation_rows','balanced_prefix','dual_semantic_prefix','semantic_targets']:
        if m.get(key)!=parent.get(key):raise ValueError('Frozen recipe/data field changed: '+key)
    if m['prerequisite'] is not None or m['wandb']['project']!=r['project'] or m['sources']!=r['sources']:
        raise ValueError('Stage/project/source boundary drift')
    if require_proof:
        proof=read(OUT/cell['key']/'proof.json')
        if proof.get('status')!='PASSED' or proof['manifest_sha256']!=sha(path) or proof['production_sha256']!=r['training_sources'][cell['recipe']]:
            raise ValueError('Exact new-seed production proof missing')
    calibration=OUT/cell['key']/'calibration.json'
    if calibration.exists() and cell['recipe']!='ada12_temp12':
        c=read(calibration)
        if c['seed']!=cell['seed'] or c['manifest_sha256']!=cell['manifest_sha256']:
            raise ValueError('Foreign seed calibration')
        m['semantic_coefficients']=c['coefficients']
        m['semantic_calibration']={'path':str(calibration),'sha256':sha(calibration)}
        m['ADA_supervision']['contrastive_weight']=c['coefficients']['primary']
        m['loss_telemetry']['component_weights']['contrastive']=c['coefficients']['primary']
        m['loss_telemetry']['component_weights']['secondary_contrastive']=c['coefficients']['secondary']
        m['execution_calibration_sha256']=sha(calibration)
    return m

def storage_need(checkpoint_bytes):
    # Forty immutable models, full resume plus atomic candidate, proof full
    # state and model, reports and conservative10% per-cell overhead.
    return int(checkpoint_bytes*(40+3*2+4+1)*1.1)+2*2**30

def storage_audit(parents):
    cells={}
    for recipe,m in parents.items():
        p=Path(m['artifact_root'])
        identity=read(sorted(p.glob('model_epoch_*.identity.json'))[-1])
        cells[recipe]={'epoch_model_bytes':identity['bytes'],'reserve_bytes':storage_need(identity['bytes'])}
    # Include current active513/517 remaining snapshots and their atomic writes.
    active=0
    for eid in [513,517]:
        p=ROOT/f'artifacts/NCM-{eid}';ids=list(p.glob('model_epoch_*.identity.json'))
        latest=max((read(f)['epoch'] for f in ids),default=0)
        size=max((read(f)['bytes'] for f in ids),default=500*2**20)
        active+=(max(0,40-latest)+6)*size
    free=shutil.disk_usage(ROOT/'artifacts').free
    total=3*sum(v['reserve_bytes'] for v in cells.values())+active+FLOOR
    return {'free_bytes':free,'existing_active_reserve_bytes':active,'floor_bytes':FLOOR,
            'cells':cells,'all_nine_required_bytes':total,'all_nine_fit':free>=total,
            'quota_home_not_used':True,'artifacts_deleted':False}

def register():
    OUT.mkdir(parents=True,exist_ok=True)
    if MAN.exists():raise FileExistsError('Preserve original registration')
    plan=read(ROOT/PLAN)
    parents={k:verify_parent(k) for k in RECIPES}
    sources={}
    for m in parents.values():
        for p,h in m['sources'].items():
            if p in sources and sources[p]!=h:raise ValueError('Parent source disagreement: '+p)
            sources[p]=h
    sources.update({p:sha(ROOT/p) for p in FILES})
    pre=read(OUT/'preflight.json')
    if pre['status']!='PASSED' or pre['files']!={p:sha(ROOT/p) for p in FILES}:raise ValueError('Preflight binding failed')
    audit=storage_audit(parents);write_new(OUT/'storage_audit.json',audit)
    started=dt.datetime.now(dt.timezone.utc)
    r={'status':'REGISTERED_BEFORE_FITTING','utc':now(),'authorization':plan['authorization'],
       'sources':sources,'training_sources':{k:digest(source_for(k)) for k in RECIPES},
       'parents':{k:sha(ROOT/f'experiment-manifests/NCM-{v}.json') for k,v in RECIPES.items()},
       'project':plan['wandb_project'],'entity':parents['ada12_temp12']['wandb']['entity'],
       'seeds':list(SEEDS),'cells':[],'expires_utc':(started+dt.timedelta(days=14)).isoformat(),
       'protected_opened':False,'scientific_capacity_pass_claimed':False,
       'entry_policy':'New direct-full replication after actual4update proof; no repeated long capacity trials, no capacity weights promoted.',
       'selection':plan['selection'],'storage_audit_sha256':sha(OUT/'storage_audit.json')}
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        numbers=[int(p.stem.split('-')[1]) for p in (ROOT/'experiment-manifests').glob('NCM-*.json') if p.stem.split('-')[1].isdigit()]
        number=max(numbers)+1
        for seed in SEEDS:
            for recipe,parent in parents.items():
                eid=f'NCM-{number}';number+=1;key=f'{recipe}_s{seed}'
                m=copy.deepcopy(parent);m.update(experiment_id=eid,seed=seed,
                    artifact_root=str(ROOT/'artifacts'/eid),arm_set=ENTRY,varsity_recipe=recipe,
                    varsity_plan=PLAN,prerequisite=None,updates=END,full_epochs=40,segment_ends=ENDS,
                    sources=sources,profiles=['native'],coarse_wandb=None,
                    transformed_main_sha256=r['training_sources'][recipe],
                    initialization=f'Independent released XSum generator/VQ and fresh seed{seed} encoder/bridges. No fitted local weights initialize full training.',
                    user_authorization=plan['authorization'],principal_change='Paired fresh training seed; frozen recipe and original11k data.',
                    epoch_selection_override=PLAN)
                m.pop('seed_initialization_identity',None)
                if recipe!='ada12_temp12':
                    m['semantic_coefficients']=None
                    m['semantic_calibration']={'path':str(OUT/key/'calibration.json'),'sha256':None}
                    m['semantic_calibration_rule']='Unfitted training32; equal head trunk norms, actual joint norm matches original ADAcontrastive2; measured independently per seed before proof/full.'
                m['wandb']={**m['wandb'],'project':r['project'],'run_id':f'varsity-{recipe}-s{seed}-v1',
                    'run_name':f'Varsity | {recipe} | native | seed{seed}','phase':'full','namespace':'validation278','expected_rows':278}
                path=ROOT/f'experiment-manifests/{eid}.json';write_new(path,m)
                r['cells'].append({'key':key,'recipe':recipe,'seed':seed,'experiment_id':eid,
                    'manifest':str(path.relative_to(ROOT)),'manifest_sha256':sha(path),
                    'reserve_bytes':audit['cells'][recipe]['reserve_bytes']})
        write_new(MAN,r)
        state={'status':'ACTIVE','utc':now(),'jobs':[],'watch_jobs':[],'cells':{c['key']:{'status':'WAITING_STORAGE','reserved':False,'end':5000} for c in r['cells']},'events':[]}
        save(STATE,state)
    print(json.dumps({'registered':True,'cells':r['cells'],'storage':audit}),flush=True)

def submit_watch(state,dependency=None):
    if len(state['watch_jobs'])>=672:raise ValueError('Bounded CPU allocation budget exhausted')
    cmd=['sbatch','-M','htc','--parsable','--job-name=PNT_varsity_watch']
    if dependency:cmd+=['--dependency=afterany:'+str(dependency)]
    jid=int(run(cmd+[CPU]).split(';')[0]);state['watch_jobs'].append(jid);save(STATE,state)
    return jid

def submit_gpu(state,cell,action):
    if len(state['jobs'])>=128:raise ValueError('Bounded GPU allocation budget exhausted')
    verify(ROOT/cell['manifest'],require_proof=action=='train')
    review=read(OUT/'root_review.json')
    if review['registration_sha256']!=sha(MAN) or review['sources_match'] is not True:
        raise ValueError('Root source review required before GPU admission')
    inventory=gpu_inventory(ROOT,runner=run)
    if len(inventory)>=4:return False
    spec=state['cells'][cell['key']]
    cmd=['sbatch','-M','htc','--hold','--parsable','--job-name=PNT_varsity_'+cell['key'],
        '--export=ALL,VARSITY_CELL='+cell['key']+',VARSITY_ACTION='+action+',VARSITY_END='+str(spec['end']),GPU]
    jid=int(run(cmd).split(';')[0]);job={'job_id':jid,'cell':cell['key'],'action':action,'end':spec['end'],'command':cmd,'processed':False}
    state['jobs'].append(job);spec.update(status='SUBMITTED_'+action.upper(),job_id=jid);save(STATE,state)
    live=gpu_inventory(ROOT,runner=run)
    if len(live)>4:raise ValueError('Project GPU cap exceeded; new job remains held')
    job['admission_inventory']=live;save(STATE,state)
    run(['scontrol','-M','htc','release',str(jid)])
    return True

def tick():
    r=read(MAN);check_sources(r)
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);s=read(STATE)
        for job in s['jobs']:
            if job['processed']:continue
            status,code=account(job['job_id'])
            if status not in TERMINAL:continue
            spec=s['cells'][job['cell']];cell=next(c for c in r['cells'] if c['key']==job['cell'])
            job.update(processed=True,accounting=[status,code])
            if (status,code)!=('COMPLETED','0:0'):
                spec.update(status='STOPPED_EXECUTION_FAILURE',failure=[status,code]);continue
            if job['action']=='proof':
                p=read(OUT/cell['key']/'proof.json')
                if p['status']!='PASSED' or p['manifest_sha256']!=cell['manifest_sha256']:raise ValueError('Proof receipt mismatch')
                spec['status']='READY_TRAIN'
            else:
                m=read(ROOT/cell['manifest']);p=Path(m['artifact_root'])
                completion=read(OUT/cell['key']/f'completion_{job["job_id"]}.json')
                end=completion['last_end']
                if completion['manifest_sha256']!=cell['manifest_sha256'] or end not in ENDS or end<job['end']:raise ValueError('Resident completion drift')
                result=read(p/('result.json' if end==END else f'SEGMENT_{end:06d}.json'))
                if result['manifest_sha256']!=cell['manifest_sha256'] or result['update']!=end:raise ValueError('Own exact boundary missing')
                if end==END:
                    if result['status']!='COMPLETED_FIXED40':raise ValueError('Uncompleted fixed40')
                    spec['status']='COMPLETED_FIXED40'
                else:spec.update(status='READY_TRAIN',end=ENDS[ENDS.index(end)+1])
        # Reserve a complete history before its first GPU request. All prior
        # reservations include remaining history, even while its GPU is idle.
        free=shutil.disk_usage(ROOT/'artifacts').free
        outstanding=0
        for cell in r['cells']:
            spec=s['cells'][cell['key']]
            if spec['reserved']:
                path=Path(read(ROOT/cell['manifest'])['artifact_root'])
                used=sum(f.stat().st_size for f in path.glob('*') if f.is_file()) if path.exists() else 0
                work=OUT/cell['key'];used+=sum(f.stat().st_size for f in work.rglob('*') if f.is_file()) if work.exists() else 0
                outstanding+=max(0,cell['reserve_bytes']-used)
        existing=storage_audit({k:read(ROOT/f'experiment-manifests/NCM-{v}.json') for k,v in RECIPES.items()})['existing_active_reserve_bytes']
        for cell in r['cells']:
            spec=s['cells'][cell['key']]
            if not spec['reserved'] and spec['status']=='WAITING_STORAGE':
                if free>=outstanding+existing+FLOOR+cell['reserve_bytes']:
                    spec.update(reserved=True,status='READY_PROOF');outstanding+=cell['reserve_bytes']
            if spec['status'] in ['READY_PROOF','READY_TRAIN']:
                action='proof' if spec['status']=='READY_PROOF' else 'train'
                if free<FLOOR:break
                submit_gpu(s,cell,action)
        s.update(utc=now(),storage_free_bytes=free,storage_outstanding_bytes=outstanding)
        if all(v['status'] in ['COMPLETED_FIXED40','STOPPED_EXECUTION_FAILURE'] for v in s['cells'].values()):s['status']='TERMINAL'
        save(STATE,s)

def watch():
    r=read(MAN);check_sources(r)
    jid=int(os.environ['SLURM_JOB_ID'])
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);s=read(STATE)
        # One serial bounded CPU chain, no login-node persistent process.
        if s['status']=='TERMINAL':return
        submit_watch(s,jid)
    end=time.monotonic()+25*60
    while time.monotonic()<end:
        tick()
        if read(STATE)['status']=='TERMINAL':return
        time.sleep(15)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['register','watch','tick','start']);a=p.parse_args()
    if a.action=='register':register()
    elif a.action=='watch':watch()
    elif a.action=='tick':tick()
    else:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);s=read(STATE)
            if s['watch_jobs']:raise ValueError('Controller already started')
            print(submit_watch(s))
