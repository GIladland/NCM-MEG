"""User-authorized direct fresh full training; only capacity prerequisites waived.

Original source/manifests and failed/stopped gate records stay immutable. Fresh
implementation proof, all provenance and scientific training math stay intact.
"""
import ast
import datetime
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from register_code_corruption import read,sha,write_new,provenance_verify
from load_ahead_queue_20261130 import save,run,now
OUT=ROOT/'campaign-status/t5_user_skip_capacity_20261205'
STEMS=('ada8_t5seq12_temp16_20261205','ada12_t5seq12_temp16_20261205')
LABELS={STEMS[0]:'ada8',STEMS[1]:'ada12'}
MAN=OUT/'registration.json'
FILES=['submit-jobs/t5_user_skip_capacity_register_20261205.sbatch','scripts/t5_user_skip_capacity_20261205.py','tests/test_t5_user_skip_capacity_20261205.py','campaign-status/t5_user_skip_capacity_20261205/plan.json']
for label in LABELS.values():
    FILES += [f'submit-jobs/t5_user_skip_capacity_{label}_cpu_20261205.sbatch',f'submit-jobs/t5_user_skip_capacity_{label}_gpu_20261205.sbatch']


def guarded_source():
    """Drop exactly the prerequisite-marker block; retain every lineage guard."""
    source=(ROOT/'scripts/train_principled.py').read_text();tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify')
    original=ast.get_source_segment(source,node);body=ast.parse(original).body[0]
    blocks=[n for n in body.body if isinstance(n,ast.If) and ast.unparse(n.test)=="m.get('prerequisite')"]
    if len(blocks)!=1:raise ValueError('Exact capacity prerequisite guard site drift')
    block=blocks[0];lines=original.splitlines();removed=lines[block.lineno-1:block.end_lineno]
    changed='\n'.join(lines[:block.lineno-1]+lines[block.end_lineno:])
    restored='\n'.join(changed.splitlines()[:block.lineno-1]+removed+changed.splitlines()[block.lineno-1:])
    if ast.dump(ast.parse(restored))!=ast.dump(ast.parse(original)):raise ValueError('Nonreversible guard composition')
    return changed


def campaign(stem):
    if stem not in STEMS:raise ValueError('Only the two explicitly waived recipes')
    return importlib.import_module(stem.rsplit('_',1)[0]+'_campaign_20261205')


def verify_amendment(stem):
    r=read(MAN)
    if r['scope']!=list(STEMS) or sha(OUT/'plan.json')!=r['plan_sha256'] or sha(OUT/'stop_receipt.json')!=r['stop_receipt_sha256']:raise ValueError('User waiver/scope drift')
    for p,h in r['sources'].items():
        if sha(ROOT/p)!=h:raise ValueError('Waiver execution source drift: '+p)
    if hashlib.sha256(guarded_source().encode()).hexdigest()!=r['guard_sha256']:raise ValueError('Effective guard composition drift')
    c=campaign(stem)
    if sha(c.OUT/'registration.json')!=r['campaign_registrations'][stem]:raise ValueError('Original campaign registration drift')
    c.verify_registration(check_targets=True)
    return r,c


def bind_full(c,stem):
    """Must run under the common lock and only after original proof passes."""
    c.verify_proof(c.verify_registration(check_targets=True))
    spec=read(c.OUT/'scientific_registration.json')
    eid=spec['arms']['ada_t5'][-1];path=ROOT/'experiment-manifests'/f'{eid}.json';m=read(path)
    c.verify_stage(m)
    if m['phase']!='full' or m['updates']!=55480 or m['seed']!=82:raise ValueError('Not the exact original fresh full40')
    binding={'stem':stem,'experiment_id':eid,'manifest':str(path),'manifest_sha256':sha(path),'artifact_root':m['artifact_root'],'original_capacity_prerequisite':m['prerequisite'],'effective_capacity_prerequisite':'USER_WAIVED_NOT_PASSED','proof_sha256':sha(c.OUT/'proof.json'),'execution_amendment_sha256':sha(MAN),'weights_promoted':False}
    folder=OUT/stem;folder.mkdir(exist_ok=True);f=folder/'full_binding.json'
    if f.exists():
        if read(f)!=binding:raise ValueError('Original full binding changed')
    else:
        if (Path(m['artifact_root'])/'resume.pt').exists():raise ValueError('Unaccounted prior full state; do not reset/adopt')
        write_new(f,binding)
    return binding,m


def verify_full(path,stem):
    """All original actual-file/ancestry/raw/stat checks except waived marker."""
    _,c=verify_amendment(stem);binding=read(OUT/stem/'full_binding.json');path=Path(path)
    if str(path)!=binding['manifest'] or sha(path)!=binding['manifest_sha256'] or binding['execution_amendment_sha256']!=sha(MAN):raise ValueError('Waiver only applies to the exact bound full manifest')
    m=read(path);c.verify_stage(m)
    if m['prerequisite']!=binding['original_capacity_prerequisite'] or m['phase']!='full':raise ValueError('Waiver cannot change data/model or admit capacity')
    from brainncm.recording_identity import training_identities,exclude_held
    ns={'ROOT':ROOT,'Path':Path,'json':json,'sha':sha,'training_identities':training_identities,'exclude_held':exclude_held}
    exec(compile(guarded_source(),'<user-waived-capacity-marker-only>','exec'),ns)
    return ns['verify'](path)


def annotate(value,binding,path):
    if Path(path).resolve().parent!=Path(binding['artifact_root']).resolve():return value
    if not isinstance(value,dict):raise ValueError('Own full output must remain mapping')
    if 'manifest_sha256' in value and value['manifest_sha256']!=binding['manifest_sha256']:raise ValueError('Foreign model output')
    return {**value,'execution_amendment_sha256':binding['execution_amendment_sha256'],'effective_stage_entry':'USER_CAPACITY_WAIVER_DIRECT_FRESH_FULL'}


def install_controller(stem):
    _,c=verify_amendment(stem);label=LABELS[stem]
    c.CPU_BATCH=f'submit-jobs/t5_user_skip_capacity_{label}_cpu_20261205.sbatch'
    c.GPU_BATCH=f'submit-jobs/t5_user_skip_capacity_{label}_gpu_20261205.sbatch'
    original_submit=c.submit
    def guard(path):
        b=OUT/stem/'full_binding.json'
        if b.exists() and str(Path(path))==read(b)['manifest']:return verify_full(path,stem)
        return provenance_verify(path)
    c.provenance_verify=guard
    def submit(s,kind,request=None):
        b=read(OUT/stem/'full_binding.json')
        if kind!='train' or not request or request['experiment_id']!=b['experiment_id']:raise ValueError('No proof, smoke or capacity submission from this waiver')
        return original_submit(s,kind,request)
    c.submit=submit
    def route():
        verify_amendment(stem)
        with c.LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);s=read(c.OUT/'state.json')
            if s['status'] in c.STOPPED:return
            try:
                proofs=[j for j in s['jobs'] if j['kind']=='proof']
                if len(proofs)!=1:raise ValueError('Only existing one actual implementation proof is allowed')
                status,code=c.account(proofs[0]['job_id'])
                if status not in c.TERMINAL:return
                if (status,code)!=('COMPLETED','0:0'):raise ValueError('Original implementation proof failed; no automatic retry')
                c.verify_proof(c.verify_registration(check_targets=True))
                if not (c.OUT/'scientific_registration.json').exists():c.register_stages()
                binding,m=bind_full(c,stem);eid=binding['experiment_id']
                fulljobs=[j for j in s['jobs'] if j.get('request') and j['request']['experiment_id']==eid]
                if not fulljobs:
                    for job in s['jobs']:
                        if job.get('request'):
                            old=read(ROOT/'experiment-manifests'/f"{job['request']['experiment_id']}.json")
                            if old['phase']!='full':
                                if c.account(job['job_id'])[0] not in c.TERMINAL:raise ValueError('Own capacity writer still live; wait for explicit stop')
                                if job['job_id'] not in s['processed']:s['processed'].append(job['job_id'])
                    s['arms']['ada_t5']={'status':'READY','next_request':{'arm':'ada_t5','experiment_id':eid,'end':m['segment_ends'][0],'attempt':1},'capacity_completion':'USER_WAIVED_NOT_PASSED'}
                else:
                    active=c.process_arm(s,'ada_t5',read(c.OUT/'scientific_registration.json'))
                    if active:c.save(c.OUT/'state.json',s);return
                lane=s['arms']['ada_t5']
                if lane['status'] in c.ARM_STOPPED:
                    s['status']='COMPLETED_FIXED40' if lane['status']=='COMPLETED_FIXED40' else 'FINISHED_WITH_FAILURE'
                elif lane.get('next_request'):
                    s['status']='ACTIVE' if c.submit(s,'train',lane['next_request']) else 'WAITING_FOR_GPU_CAP'
                c.save(c.OUT/'state.json',s)
            except Exception as error:
                s.update(status='BLOCKED',reason=repr(error));s['events'].append({'utc':now(),'error':repr(error),'execution_amendment_sha256':sha(MAN)});c.save(c.OUT/'state.json',s);raise
    c.route=route
    return c


def register():
    if MAN.exists():raise FileExistsError('Preserve original waiver registration')
    stop=read(OUT/'stop_receipt.json')
    if stop['status']!='CAPACITY_AND_OLD_CPU_ROUTING_STOPPED_DIRECT_FULL_PENDING':raise ValueError('Capacity stop not adopted')
    registrations={}
    for stem in STEMS:
        c=campaign(stem);c.verify_registration(check_targets=True);registrations[stem]=sha(c.OUT/'registration.json')
        for jid in stop['arms'][stem]['targets']:
            if c.account(int(jid))[0] not in c.TERMINAL:raise ValueError('Old capacity/controller still live')
    import subprocess
    t=subprocess.run([sys.executable,'-m','unittest','tests.test_t5_user_skip_capacity_20261205'],capture_output=True,text=True,cwd=ROOT)
    write_new(OUT/'preflight.json',{'status':'PASSED' if t.returncode==0 else 'FAILED','stdout':t.stdout,'stderr':t.stderr,'job_id':os.environ.get('SLURM_JOB_ID')})
    if t.returncode:raise ValueError('Capacity-waiver boundary tests failed')
    r={'status':'REGISTERED_USER_CAPACITY_GATE_WAIVER','utc':now(),'scope':list(STEMS),'authorization':read(OUT/'plan.json')['authorization'],'sources':{f:sha(ROOT/f) for f in FILES},'campaign_registrations':registrations,'plan_sha256':sha(OUT/'plan.json'),'stop_receipt_sha256':sha(OUT/'stop_receipt.json'),'guard_sha256':hashlib.sha256(guarded_source().encode()).hexdigest(),'preflight_sha256':sha(OUT/'preflight.json'),'original_model_sources_manifests_and_training_math_unchanged':True,'capacity_pass_fabricated':False,'weights_promoted':False,'protected_opened':False}
    write_new(MAN,r)
    for stem in STEMS:
        c=install_controller(stem)
        with c.LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);s=read(c.OUT/'state.json')
            # New root avoids the old cancelled root's parent=None lookup.
            cmd=['sbatch','-M','htc','--hold','--parsable','--job-name=PNT_user_direct_full_'+LABELS[stem],c.CPU_BATCH]
            jid=int(run(cmd).split(';')[0]);s['watch_jobs'].append(jid);s['successors'].append({'parent':'USER_WAIVER_DIRECT_FULL_ROOT','child':jid});s['status']='USER_CAPACITY_WAIVER_WAIT_DIRECT_FULL';c.save(c.OUT/'state.json',s)
            folder=OUT/stem;folder.mkdir(exist_ok=True);save(folder/'controller_start.json',{'job_id':jid,'command':cmd,'execution_amendment_sha256':sha(MAN)})
            run(['scontrol','-M','htc','release',str(jid)])
    print(json.dumps({'status':r['status'],'manifest_sha256':sha(MAN)}),flush=True)


def worker(stem):
    _,c=verify_amendment(stem);binding=read(OUT/stem/'full_binding.json')
    if os.environ.get('DUAL_SEMANTIC36_ACTION')!='train' or str(ROOT/os.environ.get('PNT_MANIFEST',''))!=binding['manifest']:raise ValueError('Only bound full training accepted')
    verify_full(Path(binding['manifest']),stem)
    out=Path(binding['artifact_root']);out.mkdir(exist_ok=True)
    effective={**binding,'job_id':os.environ.get('SLURM_JOB_ID'),'capacity_weights_loaded':False}
    save(out/'effective_execution.json',effective)
    runner=importlib.import_module('run_'+stem);trainer=importlib.import_module('train_'+stem)
    c.provenance_verify=lambda path:verify_full(path,stem) if str(Path(path))==binding['manifest'] else provenance_verify(path)
    trainer.original.verify=lambda path:verify_full(path,stem)
    import brainncm.checkpoint_io as io
    original_atomic=io.atomic_checkpoint;original_save=trainer.original.save
    def atomic(value,path):return original_atomic(annotate(value,binding,path),path)
    def save_output(path,value):return original_save(path,annotate(value,binding,path))
    io.atomic_checkpoint=atomic;trainer.original.atomic_checkpoint=atomic;trainer.original.save=save_output
    runner.train()


if __name__=='__main__':
    action=sys.argv[1]
    if action=='register':register()
    elif action=='watch':install_controller(sys.argv[2]).watch()
    elif action=='worker':worker(sys.argv[2])
    else:raise ValueError('Unknown bounded waiver action')
