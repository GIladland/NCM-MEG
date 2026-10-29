#!/usr/bin/env python3
"""Gated cross-attention pilots; MEG memory is the sole row-specific input."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm')]
_HASH_CACHE={}


def sha(path):
    path=Path(path);stat=path.stat();key=(str(path),stat.st_ino,stat.st_size,stat.st_mtime_ns)
    if key in _HASH_CACHE:return _HASH_CACHE[key]
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    value=h.hexdigest();_HASH_CACHE[key]=value;return value


def validate(path,pending=False):
    m=json.loads(Path(path).read_text())
    required={'experiment_id','stage','question','baseline','principal_change','parents','data','controls','primary_metric','completion_gate','optimizer','seeds','wandb','artifact_root','trainable_parameters','frozen_parameters','text_exposure_policy','no_exact_generation','test_lock_state','prerequisites'}
    if required-m.keys():raise ValueError('missing fields '+str(required-m.keys()))
    if m['campaign']!='temporal_meg_memory_cross_attention_v1':raise ValueError('campaign')
    if not m['no_exact_generation'] or m['test_lock_state']!='LOCKED_UNAVAILABLE':raise ValueError('forbidden input/test route')
    if m['data']['train_rows']!=11315 or m['data']['validation_rows']!=400:raise ValueError('population changed')
    if m['architecture']!={'memory_tokens':32,'memory_dim':256,'memory_layers':2,'source_dim':192,'generator_dim':768,'cross_attention_blocks':[2,5,8,11],'gate_init':.01,'memory_dropout':0.0,'conditioning':'MEG memory only; shared learned null prefix; no row-specific ADA prefix'}:raise ValueError('architecture changed')
    if m['controls']!=['matched','circular','shuffled','absent','mean_prediction','frequency_prior']:raise ValueError('missing control')
    if m['stage']=='smoke' and m['completion_gate']['updates']!=2:raise ValueError('smoke budget')
    if m['stage']=='capacity4' and m['completion_gate']['updates']!=5000:raise ValueError('capacity4 budget')
    if m['stage']=='capacity32' and m['completion_gate']['updates']!=10000:raise ValueError('capacity32 budget')
    if m['stage'] in ('capacity4','capacity32'):
        expected=(.8,.5) if m['stage']=='capacity4' else (.5,.25)
        if (m['success_gate']['matched_strict_f1_min'],m['success_gate']['worst_control_margin_min'])!=expected:raise ValueError('fitted gate thresholds changed')
    if m['stage']=='pilot' and m['completion_gate']!={'updates':2830,'complete_epochs':2,'evaluation_epochs':[1,2],'early_stopping':False}:raise ValueError('pilot budget')
    if m['stage'] not in ('audit','smoke','capacity4','capacity32','pilot','comparison'):raise ValueError('stage')
    if m['optimizer']['conformer_learning_rate']!=1e-4 or m['optimizer']['ncm_learning_rate']!=1e-6 or m['optimizer']['conditioning_learning_rate']!=3e-4:raise ValueError('optimizer rates changed')
    if m['optimizer']['num_workers']!=(4 if m['stage']=='pilot' else 0):raise ValueError('loader plan changed')
    if m['parents']['warm_snapshot']['sha256']!='7b778f6eca7e16c4cde7f19779238241538aa2c4370e1b9e634bf5e5359febac':raise ValueError('warm snapshot changed')
    for name,r in m['parents'].items():
        if not Path(r['path']).is_file() or sha(r['path'])!=r['sha256']:raise ValueError('parent changed '+name)
    for r in m['prerequisites'].values():
        p=Path(r['marker'])
        if not p.exists():
            if pending:continue
            raise ValueError('prerequisite not completed '+str(p))
        result=json.loads(p.read_text())
        if result.get('status') not in r['allowed_status']:raise ValueError('failed prerequisite '+str(p))
    if m['stage'] not in ('audit',):
        ready=Path(m['data']['selection_root'])/'READY.json'
        if ready.exists():
            audit=json.loads(ready.read_text())
            for name,digest in audit['files'].items():
                if sha(ready.parent/name)!=digest:raise ValueError('selection artifact changed '+name)
        elif not pending:raise ValueError('selection audit missing')
    return m


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--pending',action='store_true');p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    m=validate(a.manifest,pending=a.pending)
    if a.preflight_only:
        print('Temporal-memory preflight passed '+m['experiment_id'],flush=True);return
    if a.pending:raise ValueError('pending preflight cannot train')
    if m['stage'] in ('audit','comparison'):raise ValueError('use the registered audit/comparison entry point')
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from audit_legacy56_corpus import atomic_json
    from train_raw_meg_ncm_60k_dual_held import RawRows,FixedOrderSampler,collate,contrastive,bootstrap_margin,slice_panel
    from train_capacity import load_models,set_seed,make_token_ids,decode_codes,frequency_baseline,derangements
    from train_validation_pilot import encode_codes,inputs_from_codes
    from brainncm.soft_prefix import forward_with_soft_prefix,generate_with_soft_prefix
    from brainncm.temporal_memory import ConformerCapture,MEGMemory,install_cross_attention,use_memory
    from brainncm.strict_content_words import strict_content_overlap_metrics
    from brainncm.generation_diagnostics import secondary_metrics
    from brainncm.collapse_diagnostics import collapse_diagnostics
    sys.path[:0]=[m['environment']['meg2sem_root'],m['environment']['elf_scripts']]
    from brainmagick.brain_model import ConformerBrainModel
    import wandb
    device=torch.device('cuda');torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    manifest_hash=sha(a.manifest);root=Path(m['artifact_root']);root.mkdir(parents=True,exist_ok=True)
    if (root/'result.json').exists():raise FileExistsError('completed scientific run')
    assets=Path(m['data']['assets']);selection=Path(m['data']['selection_root'])
    train_ids=np.load(selection/('train_indices.npy' if m['stage']=='pilot' else 'capacity32_indices.npy' if m['stage']=='capacity32' else 'capacity4_indices.npy'))
    train=RawRows(assets,train_ids)
    if m['stage']!='pilot':
        # Cache only the fixed <=32 training rows; no scientific inputs change.
        source_train=train
        class CachedRows:
            def __init__(self):self.rows=[source_train[i] for i in range(len(source_train))]
            def __len__(self):return len(self.rows)
            def __getitem__(self,i):return self.rows[i]
            @property
            def sentences(self):return source_train.sentences
            @property
            def groups(self):return source_train.groups
        train=CachedRows()
    held=RawRows(assets,np.load(assets/'validation_indices.npy')) if m['stage']=='pilot' else None
    if held is not None:
        if len(held)!=400 or set(train.indices)&set(held.indices) or set(train.groups)&set(held.groups):raise ValueError('split leak/count')
        if set(held.groups)!={'0:11:Sherlock1:2','0:12:Sherlock1:2','0:6:Sherlock8:1'}:raise ValueError('held recording change')
    arm_summaries={}
    for mode in m['arms']:
        set_seed(82)
        out=root/mode if len(m['arms'])>1 else root
        out.mkdir(parents=True,exist_ok=True)
        if len(m['arms'])>1 and (out/'result.json').exists():
            done=json.loads((out/'result.json').read_text())
            if done['status']!='SMOKE_PASSED':raise ValueError('completed arm cannot be retried')
            arm_summaries[mode]=done
            continue
        _,tk,net,old_bridge=load_models(Path(m['environment']['xsum_dir']),device)
        source=torch.load(m['parents']['warm_snapshot']['path'],map_location='cpu',weights_only=False)
        if source['manifest_sha256']!=m['warm_start']['source_manifest_sha256'] or source['update']!=m['warm_start']['update']:raise ValueError('warm-start lineage')
        oldvq=torch.load(m['parents']['ncm034_epoch20']['path'],map_location='cpu',weights_only=False)
        tk.vqvae.load_state_dict(oldvq['models']['vqvae']);del oldvq
        net.load_state_dict(source['ncm']);old_bridge.load_state_dict(source['bridge'])
        for q in net.parameters():q.requires_grad_(True)
        for q in tk.vqvae.parameters():q.requires_grad_(False)
        encoder=ConformerBrainModel(in_channels=306,out_channels=1536,n_subjects=1,dropout=.3,aggregation='attention',attention_heads=4,use_project_head=True,norm_type='batch',conformer_dim=192,conformer_layers=3,conformer_downsample=8,conformer_ff_mult=4,conformer_conv_kernel=31).to(device)
        encoder.load_state_dict(source['conformer']);del source
        base_params=list(net.parameters())
        memory=MEGMemory(old_bridge.null_tokens).to(device);del old_bridge
        wrappers=install_cross_attention(net)
        capture=ConformerCapture(encoder)
        groups={'conformer':list(encoder.parameters()),'ncm':base_params,'conditioning':list(memory.parameters())+[q for w in wrappers for q in w.adapter_parameters()]}
        if len({id(q) for g in groups.values() for q in g})!=sum(map(len,groups.values())):raise ValueError('optimizer overlap')
        counts={k:sum(q.numel() for q in v) for k,v in groups.items()}
        initial=hashlib.sha256()
        for q in groups['conditioning']:initial.update(q.detach().cpu().contiguous().numpy().tobytes())
        init_hash=initial.hexdigest()
        optimizer=torch.optim.AdamW([{'params':v,'lr':m['optimizer'][k+'_learning_rate']} for k,v in groups.items()],weight_decay=.01)
        # The arm is a fresh optimizer warm start, with the same 60k horizon in both arms.
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:.1+.9*.5*(1+math.cos(math.pi*min(s,60000)/60000)))
        components={'conformer':encoder,'ncm':net,'memory':memory}
        run=wandb.init(project='Principled_BrainNCM',group=m['wandb']['group'],name=m['wandb']['run_names'][mode],id=m['wandb']['run_ids'][mode],resume='allow',config=m)
        print('W&B: '+run.url,flush=True)
        atomic_json(out/'runtime.json',{'manifest_sha256':manifest_hash,'wandb_url':run.url,'trainable_parameters':counts,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'gpu':torch.cuda.get_device_name(),'mode':mode,'conditioning_initialization_sha256':init_hash})
        train_codes=encode_codes(tk.vqvae,make_token_ids(tk.pre_tokenizer,train.sentences),device)
        held_codes=encode_codes(tk.vqvae,make_token_ids(tk.pre_tokenizer,held.sentences),device) if held is not None else None
        update=epoch=cursor=0;order=[];history=[];first_norms=None
        resume=out/'resume.pt'
        if resume.exists():
            state=torch.load(resume,map_location='cpu',weights_only=False)
            if state['manifest_sha256']!=manifest_hash or state['mode']!=mode:raise ValueError('resume lineage')
            for k,v in components.items():v.load_state_dict(state['models'][k])
            optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
            update,epoch,cursor,order,history,first_norms=[state[k] for k in ('update','epoch','cursor','order','history','first_norms')]
            random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])

        def save():
            tmp=resume.with_suffix('.tmp.pt')
            torch.save({'manifest_sha256':manifest_hash,'mode':mode,'models':{k:v.state_dict() for k,v in components.items()},'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'update':update,'epoch':epoch,'cursor':cursor,'order':order,'history':history,'first_norms':first_norms,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},tmp);tmp.replace(resume)

        def encode(signals,lengths):
            subjects=torch.zeros(len(signals),dtype=torch.long,device=device)
            semantic=F.normalize(encoder(signals.to(device),subjects,functional=False,segments_length=lengths).float(),dim=-1)
            seq,pooled,mask=capture.take()
            return semantic,memory(seq,pooled,mask,mode)

        @torch.no_grad()
        def predict(dataset,mean_only=False):
            for v in components.values():v.eval()
            rows=[];total=None;count=0
            loader=DataLoader(dataset,batch_size=16,shuffle=False,num_workers=m['optimizer']['num_workers'],collate_fn=collate)
            for signals,_labels,_ids,lengths in loader:
                _,mem=encode(signals,lengths);mem=mem.cpu()
                if mean_only:
                    total=mem.sum(0) if total is None else total+mem.sum(0);count+=len(mem)
                else:rows.append(mem)
            return total[None]/count if mean_only else torch.cat(rows)

        @torch.no_grad()
        def generate(mem,force_null=False):
            outputs=[]
            for start in range(0,len(mem),16):
                batch=memory.condition(mem[start:start+16].to(device),force_null=force_null)
                prefix,mask=memory.prefix(len(batch),net.prefix_len)
                with use_memory(wrappers,batch):
                    codes=generate_with_soft_prefix(net,prefix,mask)
                outputs.extend(decode_codes(tk,codes))
            return outputs

        @torch.no_grad()
        def evaluate(dataset,codes,save_name):
            rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
            try:
                mem=predict(dataset);mean=predict(train,mean_only=True)
                circular,shuffled,perm=derangements(dataset.groups,82)
                outputs={'matched':generate(mem),'circular':generate(mem[circular]),'shuffled':generate(mem[shuffled]),'absent':generate(mem,True),'mean_prediction':generate(mean.expand_as(mem)),'frequency_prior':[frequency_baseline(train.sentences)]*len(dataset)}
                metric={c:strict_content_overlap_metrics(o,dataset.sentences) for c,o in outputs.items()}
                scores={c:v['f1'] for c,v in metric.items()};worst=max([c for c in scores if c!='matched'],key=scores.get)
                loss=0.
                for start in range(0,len(mem),16):
                    batch=mem[start:start+16].to(device);inputs,labels=inputs_from_codes(tk.vqvae,codes[start:start+16].to(device),net)
                    prefix,mask=memory.prefix(len(batch),net.prefix_len)
                    with use_memory(wrappers,batch):logits=forward_with_soft_prefix(net,inputs,prefix,mask)
                    loss+=float(F.cross_entropy(logits.flatten(0,1),labels.flatten()))*len(batch)
                result={'epoch':epoch,'update':update,'mode':mode,'manifest_sha256':manifest_hash,'strict_f1':scores,'strict_precision':{c:v['precision'] for c,v in metric.items()},'strict_recall':{c:v['recall'] for c,v in metric.items()},'margin':scores['matched']-scores[worst],'worst_control':worst,'worst_control_f1':scores[worst],'outputs':outputs,'targets':dataset.sentences,'groups':dataset.groups.tolist(),'circular_index':circular.tolist(),'shuffled_index':shuffled.tolist(),'permutation_mode':perm,'validation_teacher_forced_loss':loss/len(dataset),'secondary_metrics':secondary_metrics(outputs,dataset.sentences),'collapse_diagnostics':collapse_diagnostics(outputs),'evidence_label':'FITTED_CAPACITY' if dataset is train else 'HISTORICALLY_EXPOSED_TWO_EPOCH_ARCHITECTURE_PILOT'}
                result['per_group']={}
                for g in sorted(set(dataset.groups)):
                    ii=np.flatnonzero(dataset.groups==g)
                    s={c:strict_content_overlap_metrics([o[i] for i in ii],[dataset.sentences[i] for i in ii])['f1'] for c,o in outputs.items()}
                    w=max([c for c in s if c!='matched'],key=s.get)
                    result['per_group'][g]={'rows':len(ii),'strict_f1':s,'worst_control':w,'margin':s['matched']-s[w]}
                result['group_count']=len(result['per_group']);result['positive_margin_groups']=sum(x['margin']>0 for x in result['per_group'].values())
                result['bootstrap']=bootstrap_margin(result,82)
                atomic_json(out/save_name,result)
                if held is not None and 'full400' in save_name:
                    positions=np.asarray([i for i,g in enumerate(dataset.groups) if g.split(':')[2]=='Sherlock1' and g.split(':')[1] in ('11','12')])
                    atomic_json(out/save_name.replace('full400','sessions11_12_94'),slice_panel(result,positions,82))
                return result
            finally:
                random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);torch.cuda.set_rng_state_all(rng[3])

        budget=m['completion_gate']['updates'];last=None
        while update<budget:
            if not order or cursor>=len(order):
                epoch+=1;order=torch.randperm(len(train),generator=torch.Generator().manual_seed(82+epoch)).tolist();cursor=0
            loader=DataLoader(train,batch_size=8,sampler=FixedOrderSampler(order[cursor:]),num_workers=m['optimizer']['num_workers'],collate_fn=collate)
            for signals,target,positions,lengths in loader:
                if update>=budget:break
                for v in components.values():v.train()
                tk.vqvae.eval();optimizer.zero_grad(set_to_none=True)
                semantic,mem=encode(signals,lengths)
                drop=torch.rand(len(signals),device=device)<.1
                mem=memory.condition(mem,dropout_mask=drop);prefix,mask=memory.prefix(len(mem),net.prefix_len)
                inputs,labels=inputs_from_codes(tk.vqvae,train_codes[positions].to(device),net)
                if labels.shape[1]!=200:raise ValueError('all nine code levels must be supervised')
                with use_memory(wrappers,mem):logits=forward_with_soft_prefix(net,inputs,prefix,mask)
                code=F.cross_entropy(logits.flatten(0,1),labels.flatten())
                target=target.to(device);cosine=(1-F.cosine_similarity(semantic,F.normalize(target,dim=-1))).mean();cont=contrastive(semantic,target,.07)
                loss=code+3*cosine+2*cont
                if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
                loss.backward()
                norms={k:math.sqrt(sum(float(q.grad.float().square().sum()) for q in pp if q.grad is not None)) for k,pp in groups.items()}
                adapter_norms=[math.sqrt(sum(float(q.grad.float().square().sum()) for q in w.adapter_parameters() if q.grad is not None)) for w in wrappers]
                if any(not math.isfinite(x) or x<=0 for x in list(norms.values())+adapter_norms):raise FloatingPointError('missing/invalid gradient '+str((norms,adapter_norms)))
                first_norms=first_norms or {'groups':norms,'each_cross_attention_adapter':adapter_norms}
                torch.nn.utils.clip_grad_norm_([q for pp in groups.values() for q in pp],1.)
                optimizer.step();scheduler.step();update+=1;cursor+=len(signals)
                if update%50==0:run.log({'train/loss':float(loss),'train/code':float(code),'train/epoch':epoch},step=update)
                if update%250==0:save();print(f"{m['experiment_id']} {mode} update={update}/{budget}",flush=True)
                if m['stage']!='pilot' and (update%500==0 or update==budget):
                    last=evaluate(train,train_codes,f'fitted_update_{update:06d}.json')
                    history.append({'update':update,'matched':last['strict_f1']['matched'],'margin':last['margin']});save()
            if cursor>=len(order) and m['stage']=='pilot':
                last=evaluate(held,held_codes,f'held_full400_epoch_{epoch:03d}.json')
                history.append({'epoch':epoch,'update':update,'matched':last['strict_f1']['matched'],'margin':last['margin']});save()
                run.log({'held/matched':last['strict_f1']['matched'],'held/margin':last['margin']},step=update)
        save()
        if m['stage']=='pilot' and (update!=2830 or epoch!=2 or cursor!=len(train) or [h['epoch'] for h in history]!=[1,2]):raise AssertionError('two complete pilot epochs required')
        if last is None:last=evaluate(train,train_codes,'smoke_generation.json')
        before=last['outputs']
        reloaded=torch.load(resume,map_location='cpu',weights_only=False)
        for k,v in components.items():v.load_state_dict(reloaded['models'][k])
        replay=evaluate(held if held is not None else train,held_codes if held is not None else train_codes,'reload_replay.json')
        if replay['outputs']!=before:raise AssertionError('checkpoint free-generation replay changed')
        if m['stage']=='smoke':status='SMOKE_PASSED'
        elif m['stage']=='pilot':status='COMPLETED_EXPLORATORY'
        else:
            gate=m['success_gate'];passed=last['strict_f1']['matched']>=gate['matched_strict_f1_min'] and last['margin']>=gate['worst_control_margin_min']
            status='PASSED_FITTED' if passed else 'COMPLETED_FAILED_GATE'
        summary={'experiment_id':m['experiment_id'],'mode':mode,'status':status,'update':update,'epoch_cursor':epoch,'complete_additional_epochs':2 if m['stage']=='pilot' else None,'matched':last['strict_f1']['matched'],'margin':last['margin'],'controls':last['strict_f1'],'first_grad_norms':first_norms,'checkpoint_reload_identical':True,'all_nine_levels':True,'no_exact_generation':True,'trainable_parameters':counts,'conditioning_initialization_sha256':init_hash,'history':history,'manifest_sha256':manifest_hash,'wandb_url':run.url,'formal_stage3_pass':False}
        atomic_json(out/'result.json',summary);atomic_json(out/(status+'.json'),summary)
        run.summary.update(summary);run.finish();arm_summaries[mode]=summary
        capture.pre.remove();capture.post.remove()
        del encoder,net,memory,optimizer,scheduler,components,capture,base_params,groups,wrappers
        torch.cuda.empty_cache()
    if len(m['arms'])>1:
        summary={'experiment_id':m['experiment_id'],'status':'SMOKE_PASSED','arms':arm_summaries,'manifest_sha256':manifest_hash}
        atomic_json(root/'result.json',summary);atomic_json(root/'SMOKE_PASSED.json',summary)


if __name__=='__main__':main()
