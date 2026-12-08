"""Actual production/reload proof and resident full training for varsity cells."""
import copy
import datetime as dt
import gc
import importlib
import json
import os
from pathlib import Path
import random
import sys
import types

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import varsity_campaign_20261205 as c

def namespace(recipe):
    import train_principled as production
    from brainncm.qwen8b_11k_metrics_20261130 import score_outputs,telemetry_row,legacy_gate_pass
    from brainncm.loss_dynamics_v2 import define_run_metrics,epoch_loss_dynamics_row,sampled_loss_dynamics_row
    from brainncm.balanced16_40_training_source_20261203 import retain_model_checkpoint
    from brainncm.checkpoint_metadata_20261128 import read_metadata
    n=dict(vars(production))
    n.update(score_outputs=score_outputs,telemetry_row=telemetry_row,legacy_gate_pass=legacy_gate_pass,
             retain_model_checkpoint=retain_model_checkpoint,read_checkpoint_metadata=read_metadata,
             define_loss_dynamics_metrics=define_run_metrics,epoch_loss_dynamics_row=epoch_loss_dynamics_row,
             sampled_loss_dynamics_row=sampled_loss_dynamics_row)
    if recipe=='ada12_temp12':
        from brainncm.future_o768_equal_12_20261125 import Models
        from brainncm.qwen8b_11k_runtime_20261130 import prepare_training
        from brainncm.equal12_validation_objective_20261125 import calculate
        n.update(Models=Models,prepare_training=prepare_training,calculate_dev_objective=calculate)
    else:
        stem='dual_semantic36_20261203' if recipe=='ada12_qwen12_temp12' else 'ada8_t5seq12_temp16_20261205'
        trainer=importlib.import_module('train_'+stem)
        n.update(trainer.proof_namespace())
    return n

def calibrate(cell,m,data,model,work):
    import numpy as np
    import torch
    import train_principled as p
    stem='brainncm.dual_semantic36_runtime_20261203' if cell['recipe']=='ada12_qwen12_temp12' else 'brainncm.ada8_t5seq12_temp16_20261205'
    runtime=importlib.import_module(stem)
    values,mapping=runtime.load_target_cache(m['semantic_targets']['training'])
    targets=torch.from_numpy(np.asarray(values[mapping[np.asarray(data.indices)]],dtype=np.float32).copy())
    cold=[data[i] for i in range(32)];signals,primary,_,lengths=p.collate(cold)
    receipt=runtime.calibrate_semantic_weights(model,signals,lengths,primary,targets,baseline_weight=2.)
    for flag in ['equal_head_shared_trunk_gradient_norms','joint_shared_trunk_gradient_matches_baseline','encoder_state_unchanged','training_RNG_unchanged']:
        if receipt.get(flag) is not True:raise ValueError('Fresh-seed calibration failed: '+flag)
    receipt.update(seed=cell['seed'],manifest_sha256=cell['manifest_sha256'],utc=c.now(),job_id=os.environ['SLURM_JOB_ID'])
    c.write_new(work/'calibration.json',receipt)
    return targets

def proof(cell):
    import numpy as np
    import torch
    import train_principled as p
    from train_capacity import set_seed
    from brainncm.principled_runtime import tensor_hash,evaluation,LEVELS
    from brainncm.equal12_resident_execution_20261129 import ResidentObjects
    from proof_ada8_t5seq12_temp16_20261205 import (technical_source,resize_function,NullRun,
        verify_pack,rng_unchanged,verify_corruption_route,verify_semantic_gradient_routes)
    work=c.OUT/cell['key'];work.mkdir(exist_ok=False)
    path=ROOT/cell['manifest'];m=c.verify(path,require_proof=False);asset=Path(m['data_root'])
    ids=np.load(asset/'capacity32_indices.npy');data=p.Rows(asset/'train',ids)
    cold,pack=verify_pack(data,asset,np,torch)
    n=namespace(cell['recipe']);factory=n['Models'];seed=cell['seed'];set_seed(seed)
    model=factory(m['family'],seed,ROOT,c.read(asset/'vocabulary.json')['words'],torch.device('cuda'))
    initial={k:tensor_hash(getattr(model,k)) for k in ['encoder','bridge','decoder']}
    vq=tensor_hash(model.vq)
    shared=asset/f'fresh_encoder_seed{seed}.json'
    if shared.exists() and c.read(shared)['encoder_sha256']!=model.initial_encoder_sha256:raise ValueError('New seed encoder identity disagrees')
    for oldseed in [82,83]:
        old=asset/f'fresh_encoder_seed{oldseed}.json'
        if old.exists() and c.read(old)['encoder_sha256']==model.initial_encoder_sha256:raise ValueError('New seed duplicates old initialization')
    secondary=None
    if cell['recipe']!='ada12_temp12':
        secondary=calibrate(cell,m,data,model,work);m=c.verify(path,require_proof=False)
    # Bind actual production prepare/target lookup and routing on training only.
    n['prepare_training'](model,data,m,work,cell['manifest_sha256'])
    signals,ada,_,lengths=p.collate(cold[:2]);teacher=model.labels(data.sentences[:2])
    with evaluation(model.modules):
        pred=model.predict(signals,lengths);generated=model.generate(pred.cpu())
        altered=torch.cat([(part+1)%embedding.num_embeddings for part,embedding in zip(teacher.split(LEVELS,dim=1),model.vq.vq.embeddings)],dim=1)
        model.logits(pred,altered)
        if not torch.equal(pred,model.predict(signals,lengths)) or generated!=model.generate(pred.cpu()):raise ValueError('Teacher labels reached generation')
    semantic_routes=None
    if secondary is not None:
        semantic_routes=verify_semantic_gradient_routes(model,signals,lengths,ada,secondary[:2],teacher=teacher)
        with evaluation(model.modules):
            model.semantic_losses(pred,ada.flip(0).to(model.device),-secondary[:2].to(model.device))
            if not torch.equal(pred,model.predict(signals,lengths)) or generated!=model.generate(pred.cpu()):raise ValueError('Semantic targets reached generation')
    corruption=verify_corruption_route(model,pred,teacher)
    # Use original architecture-specific route proof with same fresh seed.
    if cell['recipe']=='ada12_temp12':
        from brainncm.ordered_equal12_replay_20261201 import verify_ordered_route
        route=verify_ordered_route(model,signals,lengths)
    else:
        from brainncm.future_o768_equal_12_20261125 import Models as Reference
        set_seed(seed);ref=Reference('O768_EQUAL12_CC05_NOAUX',seed,ROOT,c.read(asset/'vocabulary.json')['words'],torch.device('cuda'))
        stem='brainncm.dual_semantic36_runtime_20261203' if cell['recipe']=='ada12_qwen12_temp12' else 'brainncm.ada8_t5seq12_temp16_20261205'
        route=importlib.import_module(stem).verify_prefix_route(model,signals,lengths,reference=ref)
        del ref
    if initial!={k:tensor_hash(getattr(model,k)) for k in initial}:raise ValueError('Unfitted checks mutated model')
    del model,pred,teacher,altered;gc.collect();torch.cuda.empty_cache()
    dest=work/'actual-production';dest.mkdir()
    maps=p.maps_for(data);c.write_new(work/'controls.json',maps)
    fixture=copy.deepcopy(m);fixture.update(experiment_id='TECHNICAL_'+cell['key'],phase='technical_training32',
        updates=4,segment_ends=[2,4],training_rows=32,validation_rows=32,artifact_root=str(dest),validation_controls_path=str(work/'controls.json'))
    fixture_path=work/'fixture.json';c.write_new(fixture_path,fixture);fixture_sha=c.sha(fixture_path)
    def guard(path):
        if Path(path)!=fixture_path or c.sha(path)!=fixture_sha:raise ValueError('Changed proof fixture')
        return fixture
    def rows(folder,indices=None):
        if Path(folder) not in [asset/'train',asset/'validation']:raise ValueError('Foreign proof data')
        return data
    def fresh(*args):
        set_seed(seed);result=factory(*args)
        if initial!={k:tensor_hash(getattr(result,k)) for k in initial}:raise ValueError('Actual production fresh core differs')
        return result
    objects=ResidentObjects(rows,fresh)
    source=technical_source(c.source_for(cell['recipe']))
    telemetry32=resize_function(p.telemetry_row)
    def technical_telemetry(panel,epoch,update):
        result=telemetry32(panel,epoch,update)
        legacy=copy.deepcopy(panel)
        for field,value in panel['legacy_core_lexical_v1'].items():legacy[field]=value
        for group,part in legacy['per_group'].items():
            for field,value in panel['per_group'][group]['legacy_core_lexical_v1'].items():part[field]=value
        for key,value in telemetry32(legacy,epoch,update).items():
            if key.startswith('validation32/'):result[key.replace('validation32/','validation32_legacy_v1/')]=value
        return result
    # Original primary helper has @torch.inference_mode decorator; its resized
    # copy preserves that decorator in its original module globals.
    n.update(Rows=objects.rows,Models=objects.model,verify=guard,
        telemetry_row=technical_telemetry,
        calculate_dev_objective=resize_function(n['calculate_dev_objective']))
    fake=types.ModuleType('wandb');fake.init=lambda **kwargs:NullRun()
    previous=sys.modules.get('wandb');argv=sys.argv;sys.modules['wandb']=fake
    try:
        for start,end in [(0,2),(2,4)]:
            ns=dict(n);sys.argv=['varsity-training32','--manifest',str(fixture_path),'--end-update',str(end)]
            exec(compile(source,'<varsity-actual-training32>','exec'),ns);ns['main']()
            if c.read(dest/'runtime.json')['start_update']!=start:raise ValueError('Own resume not exact')
            del ns;gc.collect()
    finally:
        sys.argv=argv
        if previous is None:sys.modules.pop('wandb',None)
        else:sys.modules['wandb']=previous
    checkpoint=torch.load(dest/'resume.pt',map_location='cpu',weights_only=False)
    result=c.read(dest/'result.json');state=checkpoint['state']
    if (state['update']!=4 or state['epoch']!=1 or state['cursor']!=0 or state['order']
        or checkpoint['scheduler']['last_epoch']!=4 or not checkpoint['optimizer']['state']
        or max(float(v['step']) for v in checkpoint['optimizer']['state'].values())!=4
        or result['status']!='COMPLETED_TECHNICAL4' or not all(result['gradient_seen'].values())
        or not (dest/'model_epoch_001.pt').exists()):raise ValueError('Production optimizer/resume/retention failed')
    model=next(iter(objects.models.values()))
    hashes={k:tensor_hash(getattr(model,k)) for k in checkpoint['models']}
    for name,weights in checkpoint['models'].items():getattr(model,name).load_state_dict(weights,strict=True)
    if hashes!={k:tensor_hash(getattr(model,k)) for k in hashes}:raise ValueError('Model reload differs')
    random.setstate(checkpoint['python_rng']);np.random.set_state(checkpoint['numpy_rng'])
    torch.set_rng_state(checkpoint['torch_rng']);torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    archived=c.read(dest/'validation278_native_epoch_001.json');loss=c.read(dest/'loss_epoch_001.json')
    if archived['targets']!=data.sentences or archived['control_maps']!=maps or loss['NCM_level_positions']!=list(LEVELS):raise ValueError('Proof cohort/code levels changed')
    with evaluation(model.modules):
        chunks=[]
        for i in range(0,32,8):
            batch,_,_,length=p.collate(cold[i:i+8]);chunks.append(model.predict(batch,length).cpu())
        prediction=torch.cat(chunks)
        mean=prediction.mean(0,keepdim=True);teachers=model.labels(data.sentences)
        def generate(values,null=False):
            return [s for i in range(0,len(values),8) for s in model.generate(values[i:i+8],force_null=null,profile='native')]
        matched=generate(prediction)
        outputs={'matched':matched,**{k:[matched[i] for i in maps[k]] for k in ['circular','shuffled','duration_matched']},
                 'absent':generate(prediction[:1],True)*32,'mean_prediction':generate(mean)*32,
                 'frequency_prior':[c.read(asset/'frequency_prior.json')['text']]*32}
        if outputs!=archived['outputs']:raise ValueError('All7 generation reload differs')
        for condition in ['matched','circular','shuffled','duration_matched','absent','mean_prediction']:
            values=prediction[maps[condition]] if condition in ['circular','shuffled','duration_matched'] else mean.expand(32,-1) if condition=='mean_prediction' else prediction
            nlls=[];counts=[]
            for i in range(0,32,8):
                logits,_=model.logits(values[i:i+8].to(model.device),teachers[i:i+8],force_null=condition=='absent')
                v,count=model.nll(logits,teachers[i:i+8]);nlls.append(v.cpu());counts.append(count.cpu())
            v,count=torch.cat(nlls),torch.cat(counts)
            observed={'aggregate':float(model.aggregate_nll(v,count)),'levels_or_token_row_mean':v.mean(0).tolist(),'denominator_positions_or_tokens':int(count.sum())}
            if observed!=loss['validation278']['pooled']['absolute_NLL'][condition]:raise ValueError('All9 code-loss exact reload differs: '+condition)
    if not rng_unchanged(checkpoint,np,torch) or tensor_hash(model.vq)!=vq:raise ValueError('RNG or frozen VQ mutated')
    if 'legacy_core_lexical_v1' not in archived:raise ValueError('Legacy metric missing')
    c.write_new(work/'proof.json',{'status':'PASSED','utc':c.now(),'job_id':os.environ['SLURM_JOB_ID'],
        'manifest_sha256':cell['manifest_sha256'],'production_sha256':c.digest(c.source_for(cell['recipe'])),
        'seed':seed,'initial_core':initial,'fresh_encoder_sha256':model.initial_encoder_sha256,
        'actual_production_updates':4,'resume_boundaries':[2,4],'all7control_generation_reload_exact':True,
        'all9level_control_loss_reload_exact':True,'full_optimizer_scheduler_RNG_cursor_checkpoint':True,
        'early_odd_epoch_snapshot_retained':True,'frozen_VQ_unchanged':True,'route':route,
        'semantic_gradient_routes':semantic_routes,'target_free_label_perturbations_exact':True,
        'corruption':corruption,'pack':pack,'development_opened':False,'protected_opened':False,'weights_promoted':False})

def train(cell):
    import torch
    import train_principled as p
    from brainncm.equal12_resident_execution_20261129 import ResidentObjects,enough_time
    path=ROOT/cell['manifest'];m=c.verify(path);n=namespace(cell['recipe'])
    objects=ResidentObjects(p.Rows,n['Models']);n.update(Rows=objects.rows,Models=objects.model,verify=c.verify)
    source=c.source_for(cell['recipe']);end=int(os.environ['VARSITY_END'])
    if end not in c.ENDS:raise ValueError('Unregistered boundary')
    detail=c.run(['scontrol','-M','htc','show','job',os.environ['SLURM_JOB_ID'],'-o'])
    stamp=next(x.split('=',1)[1] for x in detail.split() if x.startswith('EndTime='))
    deadline=dt.datetime.fromisoformat(stamp).replace(tzinfo=dt.timezone.utc).timestamp()
    completed=[]
    while True:
        if shutil_free()<c.FLOOR:raise ValueError('Atomic storage floor reached')
        sys.argv=['varsity-full','--manifest',str(path),'--end-update',str(end)]
        ns=dict(n);exec(compile(source,'<varsity-registered-production>','exec'),ns);ns['main']();gc.collect()
        dest=Path(m['artifact_root']);record=c.read(dest/('result.json' if end==c.END else f'SEGMENT_{end:06d}.json'))
        if record['manifest_sha256']!=cell['manifest_sha256'] or record['update']!=end:raise ValueError('Uncommitted own boundary')
        completed.append(end)
        c.save(c.OUT/cell['key']/('allocation_'+os.environ['SLURM_JOB_ID']+'.json'),{'completed_boundaries':completed,'utc':c.now(),'model_constructs':objects.model_constructs})
        if end==c.END:break
        nxt=c.ENDS[c.ENDS.index(end)+1]
        expected=record['runtime_seconds']*(nxt-end)/max(1,record['updates_this_allocation'])
        if not enough_time(deadline-__import__('time').time(),expected):break
        end=nxt
    # Controller reads actual last boundary, since a resident allocation may
    # complete more than the initially requested segment.
    c.save(c.OUT/cell['key']/('completion_'+os.environ['SLURM_JOB_ID']+'.json'),{'manifest_sha256':cell['manifest_sha256'],'last_end':end})

def shutil_free():
    import shutil
    return shutil.disk_usage(ROOT/'artifacts').free

if __name__=='__main__':
    import torch
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise ValueError('Allocated CUDA worker required')
    torch.set_num_threads(4)
    r=c.read(c.MAN);cell=next(x for x in r['cells'] if x['key']==os.environ['VARSITY_CELL'])
    {'proof':proof,'train':train}[os.environ['VARSITY_ACTION']](cell)
