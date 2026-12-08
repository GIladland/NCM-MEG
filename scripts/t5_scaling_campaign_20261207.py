"""Guarded fresh-data pilot and lower-priority global-T5 teacher comparison.

No larger scale admission before a separate user review. No automatic retries.
"""
import argparse,copy,datetime as dt,fcntl,hashlib,json,os,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from register_code_corruption import read,sha,write_new
from load_ahead_queue_20261130 import save,now,run
from monitor_epoch30_code_corruption import account,TERMINAL
from brainncm.slurm_inventory_20261201 import gpu_inventory
import varsity_campaign_20261205 as parent
OUT=ROOT/'campaign-status/t5_scaling_20261207';MAN=OUT/'training_registration.json';STATE=OUT/'training_state.json'
PLAN='experiment-plans/t5_scaling_execution_20261207.json';LOCK=parent.LOCK
ASSET=ROOT/'artifacts/t5_scaling_20261207';FLOOR=32*2**30
CPU='submit-jobs/t5_scaling_watch_20261207.sbatch';GPU='submit-jobs/t5_scaling_gpu_20261207.sbatch'
FILES=[PLAN,'scripts/t5_scaling_campaign_20261207.py','scripts/t5_scaling_worker_20261207.py','brainncm/t5_scaling_runtime_20261207.py','brainncm/global_t5_targets_20261207.py','tests/test_t5_scaling_execution_20261207.py',CPU,GPU,'submit-jobs/t5_scaling_register_20261207.sbatch']
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def base():return parent.verify(ROOT/'experiment-manifests/NCM-520.json')
def sources_check(r):
    if dt.datetime.now(dt.timezone.utc)>=dt.datetime.fromisoformat(r['expires_utc']):raise ValueError('Campaign expired')
    for p,h in r['sources'].items():
        if sha(ROOT/p)!=h:raise ValueError('Registered source changed: '+p)
    from brainncm.t5_scaling_runtime_20261207 import production_source
    for rows,h in r['production'].items():
        if digest(production_source(int(rows)))!=h:raise ValueError('Production composition drift')
def assets_check(root):
    ready=read(root/'READY.json');assert ready['status']=='PASSED'
    for name,h in ready['files'].items():
        if sha(root/name)!=h:raise ValueError('Asset drift: '+name)
    audit=read(root/'audit.json');original=base();origdata=Path(original['data_root']);oa=read(origdata/'audit.json')
    if audit['training_recording_identities']!=oa['training_recording_identities'] or audit['normalization_includes_development'] or audit['contaminated_or_unknown_normalizer_reused']:
        raise ValueError('Canonical training-only normalization lineage changed')
    from brainncm.recording_identity import training_identities,exclude_held
    ids=training_identities(audit['training_recording_identities'])
    train=read(root/'train/signals.json');dev=read(root/'validation/signals.json');old=read(origdata/'train/signals.json')
    if train['channel_means']!=old['channel_means'] or train['channel_stds']!=old['channel_stds'] or any(train[k]!=dev[k] for k in ['channel_means','channel_stds']):raise ValueError('Normalizer mismatch')
    allowed={str(Path(x['path']).resolve()) for x in audit['training_recording_identities']}
    if {str(Path(x['h5']).resolve()) for x in train['rows']}!=allowed:raise ValueError('Training canonical recording set drift')
    exclude_held(ids,{x['h5'] for x in dev['rows']})
    if len(dev['rows'])!=1027:raise ValueError('Incomplete assigned development panel')
    prep=read(OUT/'preparation_registration.json')
    for p,h in {**prep['sources'],**prep['inputs']}.items():
        if sha(ROOT/p)!=h:raise ValueError('Preparation source or clearance drift: '+p)
    if ready['preparation_registration_sha256']!=sha(OUT/'preparation_registration.json'):raise ValueError('Data preparation identity changed')
    return ready

def verify(path,*,require_proof=True):
    r=read(MAN);sources_check(r);path=Path(path);cell=next(x for x in r['cells'] if ROOT/x['manifest']==path.resolve())
    if sha(path)!=cell['manifest_sha256']:raise ValueError('Foreign manifest')
    b=base();m=read(path)
    # All numeric/initialization fields outside this explicit data/registration
    # delta must remain byte-equivalent to the original adopted seed84 recipe.
    allowed=set(r['manifest_delta_fields'])
    if set(m)!=set(b)|allowed:raise ValueError('Manifest schema drift')
    for k,v in b.items():
        if k not in allowed and m[k]!=v:raise ValueError('Frozen recipe field changed: '+k)
    if m['sources']!=r['sources'] or m['seed']!=84 or m['phase']!='full' or m['updates']!=cell['updates'] or m['validation_rows']!=cell['validation_rows']:raise ValueError('Budget/source/seed boundary drift')
    if cell['kind']=='scaling':assets_check(Path(m['data_root']))
    else:
        p=ASSET/'pooled_native/READY.json';rr=read(p)
        if sha(p)!=r['pooled_READY_sha256']:raise ValueError('Pooled labels lineage changed')
        for v in rr['files'].values():
            if sha(v['path'])!=v['sha256']:raise ValueError('Global T5 label drift')
    for p,h in r['input_bindings'].items():
        if sha(ROOT/p)!=h:raise ValueError('Registered input changed: '+p)
    cal=OUT/cell['key']/'calibration.json'
    if cal.exists():
        v=read(cal)
        if v['seed']!=84 or v['manifest_sha256']!=cell['manifest_sha256']:raise ValueError('Calibration belongs to another manifest')
        m['semantic_coefficients']=v['coefficients'];m['semantic_calibration']={'path':str(cal),'sha256':sha(cal)}
        m['ADA_supervision']['contrastive_weight']=v['coefficients']['primary']
        m['loss_telemetry']['component_weights'].update(contrastive=v['coefficients']['primary'],secondary_contrastive=v['coefficients']['secondary'])
    if require_proof:
        p=read(OUT/cell['key']/'proof.json')
        if p['status']!='PASSED' or p['manifest_sha256']!=cell['manifest_sha256'] or p['production_sha256']!=r['production'][str(cell['validation_rows'])]:raise ValueError('Actual production32 proof absent/foreign')
        binding=read(OUT/cell['key']/'full_static_binding.json')
        if binding!={'manifest_sha256':cell['manifest_sha256'],'proof_sha256':sha(OUT/cell['key']/'proof.json'),'calibration_sha256':sha(cal),'coefficients':read(cal)['coefficients']}:raise ValueError('Frozen objective identity drift')
        resume=Path(m['artifact_root'])/'resume.pt'
        if resume.exists():
            from brainncm.checkpoint_metadata_20261128 import read_metadata
            if read_metadata(resume)[0].get('scaling_static_binding_sha256')!=sha(OUT/cell['key']/'full_static_binding.json'):raise ValueError('Own resume objective binding changed')
    return m

def register():
    from brainncm.t5_scaling_runtime_20261207 import production_source
    plan=read(ROOT/PLAN);b=base()
    if read(OUT/'preparation_complete.json')['status']!='ALL3_SCALING_ASSETS_AND_POOLED_NATIVE_LABELS_READY_NOT_TRAINING':raise ValueError('Assets incomplete')
    for n in [11092,22184,33276]:assets_check(ASSET/f'scale_{n}')
    if MAN.exists():raise FileExistsError('Existing registration preserved')
    sources=dict(b['sources']);sources.update({p:sha(ROOT/p) for p in FILES})
    from t5_scaling_worker_20261207 import proof_source
    sources['scripts/varsity_worker_20261205.py']=sha(ROOT/'scripts/varsity_worker_20261205.py')
    start=dt.datetime.now(dt.timezone.utc)
    inputs=['campaign-status/t5_scaling_20261207/preparation_registration.json','campaign-status/t5_scaling_20261207/cleared_cohorts/effective_cohort_manifest.json','campaign-status/t5_scaling_20261207/custodian_text_clearance.json','campaign-status/t5_scaling_20261207/custodian_excluded_training_spans.json']
    r={'status':'REGISTERED_BEFORE_NEW_MODEL_FITTING','utc':now(),'sources':sources,'input_bindings':{p:sha(ROOT/p) for p in inputs},'production':{str(n):digest(production_source(n)) for n in [278,1027]},'proof_sources':{str(n):digest(proof_source(n)) for n in [278,1027]},'project':plan['project'],'expires_utc':(start+dt.timedelta(days=14)).isoformat(),'cells':[],'pooled_READY_sha256':sha(ASSET/'pooled_native/READY.json'),'manifest_delta_fields':[],'protected_model_evaluation':False,'scientific_capacity_pass_claimed':False}
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        num=max(int(p.stem.split('-')[1]) for p in (ROOT/'experiment-manifests').glob('NCM-*.json') if p.stem.split('-')[1].isdigit())+1
        for n,kind in [(11092,'scaling'),(22184,'scaling'),(33276,'scaling'),(11092,'global_T5')]:
            eid=f'NCM-{num}';num+=1;key=f'{kind}_{n}_s84';m=copy.deepcopy(b);vrows=1027 if kind=='scaling' else 278;total=40*((n+7)//8)
            delta=dict(experiment_id=eid,artifact_root=str(ROOT/'artifacts'/eid),arm_set='t5_scaling_20261207',varsity_recipe='ada8_t5seq12_temp16',experiment_group='fresh_shortspans_11k22k33k' if kind=='scaling' else 'original11k_globalT5_replacement',scaling_plan=PLAN,teacher_comparison='ADA_plus_ordered_T5' if kind=='scaling' else 'global_T5_replaces_ADA',prerequisite=None,updates=total,full_epochs=40,segment_ends=[*range(5000,total,5000),total],sources=sources,transformed_main_sha256=r['production'][str(vrows)],initialization='Independent released XSum generator/VQ, fresh seed84 MEG/bridges; no fitted/proof weights initialize full.',user_authorization=plan['authorization'],principal_change='Fresh nested training scale' if kind=='scaling' else 'Global contextual T5 replaces ADA supervision with fixed paired coefficients; original native data retained',epoch_selection_override=PLAN,seed_initialization_identity=None,training_rows=n,validation_rows=vrows,semantic_coefficients=None,semantic_calibration={'path':str(OUT/key/'calibration.json'),'sha256':None},semantic_calibration_rule=plan['semantic_weights'] if kind=='scaling' else plan['lower_priority']['loss_policy'],loss_telemetry=copy.deepcopy(b['loss_telemetry']),wandb={**b['wandb'],'project':r['project'],'run_id':f't5-{kind}-{n}-s84-v1','run_name':f'T5 {kind} | {n} | seed84','namespace':f'validation{vrows}','expected_rows':vrows})
            delta['loss_telemetry']['trainer_source']='scripts/t5_scaling_worker_20261207.py'
            if kind=='scaling':
                root=ASSET/f'scale_{n}';targets=read(root/'target_receipt.json');delta.update(data_root=str(root),asset_ready_sha256=sha(root/'READY.json'),optimizer={**b['optimizer'],'cosine_horizon':plan['scales'][str(n)]['cosine_horizon']},validation_controls_path=str(root/'validation_controls.json'),cache_budget_bytes={11092:20,22184:40,33276:60}[n]*2**30,semantic_targets={**b['semantic_targets'],'training':targets['training'],'development':targets['development']})
            m.update(delta);r['manifest_delta_fields']=sorted(set(r['manifest_delta_fields'])|set(delta))
            path=ROOT/f'experiment-manifests/{eid}.json';write_new(path,m)
            size=read(ROOT/'artifacts/NCM-520/model_epoch_040.identity.json')['bytes']
            r['cells'].append({'key':key,'recipe':'ada8_t5seq12_temp16','kind':kind,'seed':84,'experiment_id':eid,'manifest':str(path.relative_to(ROOT)),'manifest_sha256':sha(path),'updates':total,'validation_rows':vrows,'training_rows':n,'reserve_bytes':parent.storage_need(size),'host_GiB':plan['scales'][str(n)]['host_GiB'] if kind=='scaling' else 48,'nice':0 if kind=='scaling' else 10000})
        # Global arm retains original values for fields shared with scaling delta.
        # The delta union is checked against each cell's frozen manifest hash.
        write_new(MAN,r)
        save(STATE,{'status':'ACTIVE','utc':now(),'jobs':[],'watch_jobs':[],'cells':{x['key']:{'status':'USER_REVIEW_DEFERRED' if x['kind']=='scaling' and x['training_rows']>11092 else 'WAITING_STORAGE','reserved':False,'end':5000} for x in r['cells']},'events':[]})
    for x in r['cells']:verify(ROOT/x['manifest'],require_proof=False)
    print(json.dumps({'status':'REGISTERED','cells':r['cells']}),flush=True)

def submit_watch(s,dependency=None):
    if len(s['watch_jobs'])>=672:raise ValueError('CPU budget exhausted')
    cmd=['sbatch','-M','htc','--parsable','--job-name=PNT_t5_scale_watch']
    if dependency:cmd+=['--dependency=afterany:'+str(dependency)]
    jid=int(run(cmd+[CPU]).split(';')[0]);s['watch_jobs'].append(jid);save(STATE,s);return jid

def submit_gpu(s,cell,action):
    if len(s['jobs'])>=128:raise ValueError('GPU budget exhausted')
    verify(ROOT/cell['manifest'],require_proof=action=='train')
    if cell['training_rows']>11092:raise ValueError('Larger scale remains review-deferred')
    review=read(OUT/'training_root_review.json')
    if review['registration_sha256']!=sha(MAN) or review['sources_match'] is not True:raise ValueError('Root review required')
    if len(gpu_inventory(ROOT,runner=run))>=4:return False
    spec=s['cells'][cell['key']]
    cmd=['sbatch','-M','htc','--hold','--parsable','--job-name=PNT_t5_'+cell['key'],'--nice='+str(cell['nice']),'--mem='+str(cell['host_GiB'])+'G','--export=ALL,T5_CELL='+cell['key']+',T5_ACTION='+action+',VARSITY_END='+str(spec['end']),GPU]
    jid=int(run(cmd).split(';')[0]);job={'job_id':jid,'cell':cell['key'],'action':action,'end':spec['end'],'processed':False,'command':cmd};s['jobs'].append(job);spec.update(status='SUBMITTED_'+action.upper(),job_id=jid);save(STATE,s)
    inv=gpu_inventory(ROOT,runner=run)
    detail=run(['scontrol','-M','htc','show','job',str(jid),'-o'])
    for needle in ['WorkDir='+str(ROOT),'QOS=standard','NumCPUs=4','TimeLimit=08:00:00','Reason=JobHeldUser','mem='+str(cell['host_GiB'])+'G']:
        if needle not in detail:raise ValueError('Held resource guard missing '+needle)
    if len(inv)>4:raise ValueError('Cap exceeded; job remains held')
    job['admission_inventory']=inv;job['held_detail']=detail;save(STATE,s);run(['scontrol','-M','htc','release',str(jid)]);return True

def bind(cell):
    work=OUT/cell['key'];value={'manifest_sha256':cell['manifest_sha256'],'proof_sha256':sha(work/'proof.json'),'calibration_sha256':sha(work/'calibration.json'),'coefficients':read(work/'calibration.json')['coefficients']};p=work/'full_static_binding.json'
    if p.exists():
        if read(p)!=value:raise ValueError('Frozen binding changed')
    else:write_new(p,value)

def tick():
    r=read(MAN);sources_check(r)
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);s=read(STATE)
        for j in s['jobs']:
            if j['processed']:continue
            a=account(j['job_id'])
            if a[0] not in TERMINAL:continue
            j.update(processed=True,accounting=list(a));cell=next(c for c in r['cells'] if c['key']==j['cell']);spec=s['cells'][j['cell']]
            if a!=('COMPLETED','0:0'):spec.update(status='STOPPED_EXECUTION_FAILURE',failure=list(a));continue
            if j['action']=='proof':
                p=read(OUT/cell['key']/'proof.json')
                if p['status']!='PASSED' or p['manifest_sha256']!=cell['manifest_sha256']:raise ValueError('Proof receipt mismatch')
                bind(cell);spec['status']='READY_TRAIN'
            else:
                cp=read(OUT/cell['key']/f'completion_{j["job_id"]}.json');m=read(ROOT/cell['manifest']);end=cp['last_end'];ends=m['segment_ends']
                if cp['manifest_sha256']!=cell['manifest_sha256'] or end not in ends or end<j['end']:raise ValueError('Completion boundary mismatch')
                p=read(Path(m['artifact_root'])/('result.json' if end==cell['updates'] else f'SEGMENT_{end:06d}.json'))
                if p['manifest_sha256']!=cell['manifest_sha256'] or p['update']!=end:raise ValueError('Own exact resume boundary absent')
                if end==cell['updates']:
                    if p['status']!='COMPLETED_FIXED40':raise ValueError('Incomplete fixed40')
                    spec['status']='COMPLETED_FIXED40'
                else:spec.update(status='READY_TRAIN',end=ends[ends.index(end)+1])
        free=shutil.disk_usage(ROOT/'artifacts').free;outstanding=0
        for cell in r['cells']:
            sp=s['cells'][cell['key']]
            if sp['reserved'] and sp['status'] not in ['COMPLETED_FIXED40','STOPPED_EXECUTION_FAILURE']:
                dest=ROOT/'artifacts'/cell['experiment_id'];work=OUT/cell['key'];used=sum(p.stat().st_size for root in [dest,work] if root.exists() for p in root.rglob('*') if p.is_file());outstanding+=max(0,cell['reserve_bytes']-used)
        for cell in r['cells']:
            sp=s['cells'][cell['key']]
            if sp['status']=='USER_REVIEW_DEFERRED':continue
            if sp['status']=='WAITING_STORAGE' and free>=FLOOR+outstanding+cell['reserve_bytes']:
                sp.update(status='READY_PROOF',reserved=True);outstanding+=cell['reserve_bytes']
            if sp['status'] in ['READY_PROOF','READY_TRAIN'] and free>=FLOOR:submit_gpu(s,cell,'proof' if sp['status']=='READY_PROOF' else 'train')
        s.update(utc=now(),free_bytes=free,outstanding_bytes=outstanding)
        if all(sp['status'] in ['COMPLETED_FIXED40','STOPPED_EXECUTION_FAILURE','USER_REVIEW_DEFERRED'] for sp in s['cells'].values()):s['status']='TERMINAL_INITIAL_WAVE_LARGER_SCALES_AWAIT_REVIEW'
        save(STATE,s)

def watch():
    sources_check(read(MAN));jid=int(os.environ['SLURM_JOB_ID'])
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);s=read(STATE)
        if s['status']!='ACTIVE':return
        submit_watch(s,jid)
    end=time.monotonic()+25*60
    while time.monotonic()<end:
        tick()
        if read(STATE)['status']!='ACTIVE':return
        time.sleep(15)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['register','watch','start','tick']);a=p.parse_args()
    if a.action=='register':register()
    elif a.action=='watch':watch()
    elif a.action=='tick':tick()
    else:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);s=read(STATE)
            if s['watch_jobs']:raise ValueError('Controller already submitted')
            print(submit_watch(s))
