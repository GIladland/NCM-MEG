"""Exact33k continuation proof/full and native Armeni production entry points."""
import copy
import datetime as dt
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import types

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm')]
OUT=ROOT/'campaign-status/scaling_armeni_admission_20261210'


def equal(a,b):
    import numpy as np
    import torch
    if type(a) is not type(b):return False
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def extension_namespace(*,proof=False,destination=None):
    import t5_scaling_campaign_20261207 as parent
    from brainncm.t5_scaling_runtime_20261207 import namespace
    from proof_ada8_t5seq12_temp16_20261205 import NullRun
    from scaling_armeni_admission_20261210 import verify_registration,sha,read
    from brainncm.checkpoint_metadata_20261128 import read_metadata
    r=verify_registration();mp=ROOT/'experiment-manifests/NCM-529.json'
    m=parent.verify(mp)
    source_root=Path(m['artifact_root'])
    if sha(source_root/'result.json')!=r['extension']['original_result_sha256']:
        raise ValueError('Original40 result changed')
    state=read_metadata(source_root/'resume.pt')[0]['state']
    if not 166400<=state['update']<=208000:raise ValueError('Continuation cursor outside registered range')
    if not proof:
        receipt=read(OUT/'extension_proof.json')
        if receipt['status']!='PASSED' or receipt['registration_sha256']!=sha(OUT/'registration.json'):
            raise ValueError('Own actual extension proof required')
    def verify(path):
        if Path(path).resolve()!=mp:raise ValueError('Foreign continuation manifest')
        # Original scientific manifest/hash stays unchanged; only proof output is redirected.
        value=copy.deepcopy(m)
        if destination is not None:value['artifact_root']=str(destination)
        return value
    n=namespace(1027)
    n.update(verify=verify,types=types,NullRun=NullRun)
    binding=sha(parent.OUT/'scaling_33276_s84/full_static_binding.json')
    original_atomic=n['atomic_checkpoint']
    def atomic(value,path):
        return original_atomic({**value,'scaling_static_binding_sha256':binding},path)
    n['atomic_checkpoint']=atomic
    if proof:
        # Only cache warmup is skipped: exact rows/normalization/RNG and all
        # optimizer mathematics are unchanged. No full-cohort warmup for8 proof updates.
        import brainncm.qwen8b_11k_runtime_20261130 as cache
        def cold_cache(data,*,budget_bytes):
            data.reader.limit=0
            return {'scope':'ISOLATED_CONTINUATION_PROOF_COLD_LOADER','rows':len(data),'bytes':0}
        cache.warm_rows=cold_cache
    return n,m


def run_source(source,namespace,end):
    sys.argv=['exact33k-extension','--manifest',str(ROOT/'experiment-manifests/NCM-529.json'),
              '--end-update',str(end)]
    exec(compile(source,'<registered33k-epoch50>','exec'),namespace)
    namespace['main']()


def extension_proof():
    import numpy as np
    import torch
    from brainncm.scaling33_epoch50_20261210 import transformed_source
    from scaling_armeni_admission_20261210 import verify_registration,sha,read,write_new,now
    r=verify_registration();work=OUT/'extension_proof';work.mkdir(exist_ok=False)
    mp=ROOT/'experiment-manifests/NCM-529.json'
    original=Path(read(mp)['artifact_root']);archive=OUT/'original40'
    if sha(archive/'resume.pt')!=r['extension']['initial_resume_sha256']:
        raise ValueError('Immutable e40 archive drift')
    source=transformed_source(proof=True)
    for label,ends in [('uninterrupted',[166404]),('resumed',[166402,166404])]:
        dest=work/label;dest.mkdir()
        shutil.copyfile(archive/'resume.pt',dest/'resume.pt')
        shutil.copyfile(original/'result.json',dest/'result.json')
        for epoch in range(1,41):
            for name in [f'validation1027_native_epoch_{epoch:03d}.json',f'loss_epoch_{epoch:03d}.json']:
                shutil.copyfile(original/name,dest/name)
            # Immutable historical weights are read through symlinks solely for
            # the inherited trajectory verifier; never duplicate18GiB of data.
            name=f'model_epoch_{epoch:03d}.pt'
            (dest/name).symlink_to(original/name)
        for end in ends:
            n,m=extension_namespace(proof=True,destination=dest)
            # No object reuse across2+2: prove real module/optimizer/RNG reconstruction.
            run_source(source,n,end)
            del n;gc.collect();torch.cuda.empty_cache()
    first=torch.load(work/'uninterrupted/resume.pt',map_location='cpu',weights_only=False)
    second=torch.load(work/'resumed/resume.pt',map_location='cpu',weights_only=False)
    if not equal(first,second):raise ValueError('Actual resumed4 != uninterrupted4')
    if (first['state']['update']!=166404 or first['scheduler']['last_epoch']!=166404
            or first['state']['epoch']!=41 or first['state']['cursor']!=32):
        raise ValueError('Four actual own-state extension updates not proved')
    if sha(original/'resume.pt')!=r['extension']['initial_resume_sha256']:
        raise ValueError('Proof touched original full resume')
    write_new(OUT/'extension_proof.json',{'status':'PASSED','utc':now(),
        'registration_sha256':sha(OUT/'registration.json'),'job_id':os.environ['SLURM_JOB_ID'],
        'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
        'original_manifest_sha256':sha(mp),'unique_continuation_updates':4,
        'optimizer_updates_executed_across_both_trajectories':8,
        'exact_optimizer_scheduler_allRNG_cursor_reload':True,
        'original_e40_unchanged':True,'weights_promoted':False,'protected_opened':False})


def extension_train(end):
    import torch
    from brainncm.scaling33_epoch50_20261210 import transformed_source,BOUNDARIES,END
    from brainncm.equal12_resident_execution_20261129 import ResidentObjects,enough_time
    from scaling_armeni_admission_20261210 import verify_registration,run,read,save,now,check_space
    verify_registration();n,m=extension_namespace()
    if end not in BOUNDARIES[1:]:raise ValueError('Unregistered continuation boundary')
    objects=ResidentObjects(n['Rows'],n['Models']);n.update(Rows=objects.rows,Models=objects.model)
    detail=run(['scontrol','-M','htc','show','job',os.environ['SLURM_JOB_ID'],'-o'])
    deadline=dt.datetime.fromisoformat(next(x.split('=',1)[1] for x in detail.split() if x.startswith('EndTime='))).replace(tzinfo=dt.timezone.utc).timestamp()
    source=transformed_source();completed=[]
    while True:
        check_space()
        ns=dict(n);run_source(source,ns,end);del ns;gc.collect()
        root=Path(m['artifact_root'])
        result=read(root/('continuation50_result.json' if end==END else f'SEGMENT_{end:06d}.json'))
        if result['update']!=end:raise ValueError('Own continuation boundary missing')
        completed.append(end)
        if end==END:break
        nxt=BOUNDARIES[BOUNDARIES.index(end)+1]
        estimate=result['runtime_seconds']*(nxt-end)/max(1,result['updates_this_allocation'])
        if not enough_time(deadline-__import__('time').time(),estimate):break
        end=nxt
    save(OUT/('completion_'+os.environ['SLURM_JOB_ID']+'.json'),
         {'arm':'extension','last_end':end,'completed':completed,'utc':now()})


def main():
    from scaling_armeni_admission_20261210 import verify_registration,check_space,read,write_new,sha,now
    import torch
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or 'L40S' not in torch.cuda.get_device_name():
        raise ValueError('Allocated registered L40S required')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    verify_registration();check_space()
    arm,action=sys.argv[1:3];end=int(sys.argv[3])
    if arm=='extension':torch.set_num_interop_threads(48)
    starts=OUT/'worker_starts';starts.mkdir(exist_ok=True)
    write_new(starts/(os.environ['SLURM_JOB_ID']+'.json'),
        {'utc':now(),'arm':arm,'action':action,'end':end,'registration_sha256':sha(OUT/'registration.json')})
    if arm=='extension':
        if action=='proof':extension_proof()
        elif action=='train':extension_train(end)
        else:raise ValueError('Action')
    elif arm=='armeni':
        import armeni_ncm_pilot_20261210 as pilot
        pilot.gpu_action(action,end)
    else:raise ValueError('Arm')


if __name__=='__main__':main()
