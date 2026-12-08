"""Actual four-update production proof and independently fresh full training."""
import ast,copy,importlib,inspect,linecache,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import t5_scaling_campaign_20261207 as c

def proof_source(rows):
    import varsity_proof_prepare_repair_20261205 as repair
    source=repair.proof_source()
    before='technical_source,resize_function,NullRun,\n        verify_pack,rng_unchanged'
    after='NullRun,\n        rng_unchanged'
    if source.count(before)!=1:raise ValueError('Proof import site drift')
    source=source.replace(before,after)
    if rows==1027:source=source.replace('validation278','validation1027')
    # The source's single p.telemetry_row is the legacy helper; the shared
    # resize adapter understands original278 and new1027 function definitions.
    compile(source,'<new-data-production-proof>','exec');return source

def resize_function(function):
    from brainncm.t5_scaling_runtime_20261207 import composed_function
    source=inspect.getsource(inspect.unwrap(function));old='1027' if '1027' in source else '278'
    return composed_function(function,[(old,'32')],'new-data-training32-helper')

def calibrate(cell,m,data,model,work):
    import numpy as np,torch
    import train_principled as p
    from brainncm.ada8_t5seq12_temp16_20261205 import load_target_cache
    values,mapping=load_target_cache(m['semantic_targets']['training'])
    targets=torch.from_numpy(np.asarray(values[mapping[np.asarray(data.indices)]],dtype=np.float32).copy())
    if cell['kind']=='global_T5':
        parent=c.base();path=Path(parent['semantic_calibration']['path']);v=c.read(path)
        receipt={'policy':'HOLD_PAIRED_NATIVE84_COEFFICIENTS_FIXED','coefficients':v['coefficients'],'paired_original_manifest_sha256':c.sha(ROOT/'experiment-manifests/NCM-520.json'),'paired_original_calibration_sha256':c.sha(path),'scientific_optimizer_updates':0,'rows':32,'new_equal_gradient_budget_claimed':False,'seed':84,'manifest_sha256':cell['manifest_sha256'],'utc':c.now(),'job_id':os.environ['SLURM_JOB_ID']}
        c.write_new(work/'calibration.json',receipt)
    elif cell['training_rows']==11092:
        import varsity_worker_20261205 as old
        prior=old.c;old.c=c
        try:return old.calibrate(cell,m,data,model,work)
        finally:old.c=prior
    else:
        first=next(x for x in c.read(c.MAN)['cells'] if x['kind']=='scaling' and x['training_rows']==11092)
        path=c.OUT/first['key']/'calibration.json';v=c.read(path)
        # Exact common32 descriptors, primary targets, canonical source rows and
        # normalization are checked before adopting the original unfitted budget.
        original=c.read(ROOT/first['manifest']);source=Path(original['data_root'])
        oldids=np.load(source/'capacity32_indices.npy');newids=np.asarray(data.indices)
        if not np.array_equal(oldids,newids):raise ValueError('Common32 index mismatch')
        olddata=p.Rows(source/'train',oldids)
        for i in range(32):
            if not all(torch.equal(a,b) if torch.is_tensor(a) else a==b for a,b in zip(olddata[i],data[i])):raise ValueError('Common32 tensors differ')
        oldvalues,oldmap=load_target_cache(original['semantic_targets']['training'])
        if not np.array_equal(oldvalues[oldmap[oldids]],targets.numpy()):raise ValueError('Common32 T5 labels differ')
        v={**v,'manifest_sha256':cell['manifest_sha256'],'source_calibration_sha256':c.sha(path),'common32_tensor_labels_exact':True};c.write_new(work/'calibration.json',v)
    return targets

def install_rows(cell):
    import numpy as np
    import train_principled as p
    if cell['kind']!='global_T5':return
    Original=p.Rows;ready=c.read(c.ASSET/'pooled_native/READY.json');base=Path(c.base()['data_root'])
    class GlobalRows(Original):
        def __init__(self,folder,indices=None):
            super().__init__(folder,indices)
            role='train' if Path(folder)==base/'train' else 'validation' if Path(folder)==base/'validation' else None
            if role is None:raise ValueError('Foreign global-T5 data directory')
            d=ready['files'][role]
            if c.sha(d['path'])!=d['sha256'] or c.sha(Path(folder)/'metadata.npz')!=d['original_metadata_sha256']:raise ValueError('Pooled target metadata or bytes changed')
            self.ada=np.load(d['path'],mmap_mode='r');assert self.ada.shape==(d['rows'],1536)
    p.Rows=GlobalRows

def worker():
    import torch
    import varsity_worker_20261205 as original
    from brainncm.t5_scaling_runtime_20261207 import namespace,production_source,technical_source,verify_pack
    if not torch.cuda.is_available() or not os.environ.get('SLURM_JOB_ID'):raise ValueError('Allocated CUDA required')
    torch.set_num_threads(4)
    r=c.read(c.MAN);c.sources_check(r);cell=next(x for x in r['cells'] if x['key']==os.environ['T5_CELL']);action=os.environ['T5_ACTION']
    c.verify(ROOT/cell['manifest'],require_proof=action=='train');install_rows(cell)
    rows=cell['validation_rows'];c.source_for=lambda recipe:production_source(rows);source=proof_source(rows)
    if c.digest(source)!=r['proof_sources'][str(rows)]:raise ValueError('Proof composition changed')
    if action=='proof':
        ns={**vars(original),'c':c,'namespace':lambda recipe:namespace(rows),'calibrate':calibrate,'technical_source':technical_source,'resize_function':resize_function,'verify_pack':verify_pack}
        exec(compile(source,'<t5-scaling-actual-production32>','exec'),ns);ns['proof'](cell)
    elif action=='train':
        m=c.verify(ROOT/cell['manifest']);c.END=m['updates'];c.ENDS=m['segment_ends'];c.source_for=lambda recipe:production_source(rows)
        binding=c.OUT/cell['key']/'full_static_binding.json';expected=c.sha(binding)
        import brainncm.checkpoint_io as io
        import train_principled as p
        atomic=io.atomic_checkpoint;dest=Path(m['artifact_root'])
        def checkpoint(value,target):
            if Path(target).parent==dest:value={**value,'scaling_static_binding_sha256':expected}
            return atomic(value,target)
        io.atomic_checkpoint=checkpoint;p.atomic_checkpoint=checkpoint
        ns={**vars(original),'c':c,'namespace':lambda recipe:namespace(rows)}
        exec(compile(inspect.getsource(original.train),'<t5-scaling-fresh-full>','exec'),ns);ns['train'](cell)
    else:raise ValueError('Unregistered worker action')

if __name__=='__main__':worker()
