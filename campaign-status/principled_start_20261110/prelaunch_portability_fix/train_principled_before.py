#!/usr/bin/env python3
"""Manifest-bound PrincipledNCM stages; independent restarts, exact resumes."""
import argparse
import collections
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm'),
              '/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM',
              '/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts']
from brainncm.principled_runtime import Models,LEVELS,evaluation,score_outputs,telemetry_row,tensor_hash
from brainncm.content_word_auxiliary import balanced_presence_loss,word_targets
from brainncm.checkpoint_io import atomic_checkpoint
from brainncm.duration_matched_control import duration_derangement
from train_capacity import derangements,frequency_baseline,set_seed
from train_dataset_indicator import contrastive


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def save(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n');tmp.replace(path)


def verify(path):
    m=json.loads(path.read_text())
    if m['campaign']!='principledNCMtests_v1' or not m['no_exact_generation'] or m['confirmation_path'] is not None:
        raise ValueError('Campaign/input boundary changed')
    for rel,h in m['sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Source changed:'+rel)
    for name,r in m['parents'].items():
        if sha(r['path'])!=r['sha256']:raise ValueError('Ancestor changed:'+name)
    asset=Path(m['data_root']);ready=json.loads((asset/'READY.json').read_text())
    if sha(asset/'READY.json')!=m['asset_ready_sha256'] or ready['status']!='PASSED':
        raise ValueError('Unpassed/changed new split audit')
    for rel,h in ready['files'].items():
        if sha(asset/rel)!=h:raise ValueError('New fitted artifact changed:'+rel)
    audit=json.loads((asset/'audit.json').read_text())
    if audit['recording_role_overlap'] or audit['old_normalizer_reused'] or audit['old_word_frequency_filter_reused'] or audit['held_MEG_values_read']:
        raise ValueError('Data leakage audit failed')
    # Recheck every fitted normalization ancestor's raw physical identity.
    for r in audit['training_recording_identities']:
        p=Path(r['path']).resolve(strict=True);s=p.stat()
        if (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)!=(r['device'],r['inode'],r['bytes'],r['mtime_ns']):
            raise ValueError('Canonical training recording changed')
    # Audit-only canonical identities; protected signals/targets are never
    # handed to a data loader or model. Whole recordings remain exclusive.
    ancestor=json.loads((ROOT/'experiment-manifests/NCM-261.json').read_text())
    raw=json.loads(Path(ancestor['parents']['raw_signals_manifest']['path']).read_text())
    forbidden={'0:11:Sherlock1:2','0:3:Sherlock9:1','0:12:Sherlock1:2','0:6:Sherlock8:1','0:11:Sherlock9:1'}
    train_ids={(r['device'],r['inode']) for r in audit['training_recording_identities']}
    for filename in {r['h5'] for r in raw['rows'] if r['group'] in forbidden}:
        st=Path(filename).resolve(strict=True).stat()
        if (st.st_dev,st.st_ino) in train_ids:raise ValueError('Held raw alias overlaps fitted normalization ancestor')
    if m.get('prerequisite'):
        r=m['prerequisite'];record=json.loads(Path(r['marker']).read_text())
        if record['status']!='PASSED' or record['manifest_sha256']!=sha(ROOT/r['manifest']):
            raise ValueError('Independent stage gate failed')
    return m


class Rows(Dataset):
    def __init__(self,folder,indices=None):
        from brainmosaic_sherlock_chunks import LazySignals
        self.reader=LazySignals(folder/'signals.json',max_cache_gb=2)
        self.indices=np.arange(len(self.reader)) if indices is None else np.asarray(indices)
        with np.load(folder/'metadata.npz',allow_pickle=False) as z:
            self.sentences=z['sentence'][self.indices].astype(str).tolist()
            self.groups=z['group'][self.indices].astype(str).tolist()
        self.ada=np.load(folder/'embeddings_ada.npy',mmap_mode='r')
        self.durations=[(self.reader.rows[int(i)]['end_sample']-self.reader.rows[int(i)]['start_sample'])/250 for i in self.indices]
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        j=int(self.indices[i]);r=self.reader.rows[j]
        return torch.as_tensor(self.reader[j],dtype=torch.float32),torch.from_numpy(np.asarray(self.ada[j]).copy()),i,r['end_sample']-r['start_sample']


def collate(rows):
    s,a,i,l=zip(*rows);return torch.stack(s),torch.stack(a),torch.tensor(i),list(l)


def maps_for(data):
    circular,shuffle,mode=derangements(np.asarray(data.groups),82)
    duration,dmode=duration_derangement(data.durations,data.groups,allow_global=True)
    return {'circular':circular.tolist(),'shuffled':shuffle.tolist(),'duration_matched':duration,
            'mode':mode,'duration_mode':dmode}


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--end-update',type=int,required=True);args=p.parse_args()
    m=verify(args.manifest);identity=sha(args.manifest);asset=Path(m['data_root'])
    out=Path(m['artifact_root']);out.mkdir(parents=True,exist_ok=True)
    lock=(out/'writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    total=m['updates'];end=args.end_update
    if not 0<end<=total or (m['phase']!='full' and end!=total):raise ValueError('Budget/segment changed')
    if (out/'result.json').exists():
        r=json.loads((out/'result.json').read_text())
        if r['manifest_sha256']!=identity:raise ValueError('Other completed experiment')
        print('ALREADY_COMPLETE',flush=True);return
    phase=m['phase'];full=phase=='full';seed=m['seed'];set_seed(seed);torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    device=torch.device('cuda')
    selected=np.load(asset/('train_indices.npy' if full else 'capacity32_indices.npy' if phase=='capacity32' else 'capacity4_indices.npy'))
    train=Rows(asset/'train',selected)
    val=Rows(asset/'validation') if full else None
    if full and len(val)!=278:raise ValueError('Complete validation278 required')
    vocab=json.loads((asset/'vocabulary.json').read_text())['words']
    models=Models(m['family'],seed,ROOT,vocab,device)
    shared=asset/f'fresh_encoder_seed{seed}.json'
    with (asset/'initialization_identity.lock').open('a') as initlock:
        fcntl.flock(initlock,fcntl.LOCK_EX)
        expected={'seed':seed,'encoder_sha256':models.initial_encoder_sha256}
        if shared.exists() and json.loads(shared.read_text())!=expected:raise ValueError('Shared fresh encoder initialization differs')
        if not shared.exists():save(shared,expected)
    labels=models.labels(train.sentences);targets=word_targets(train.sentences,vocab) if models.head is not None else None
    val_labels=models.labels(val.sentences) if full else None
    parameter_groups=[{'params':params,'lr':m['optimizer']['decoder_lr' if group=='decoder' else 'encoder_lr' if group=='conformer' else 'bridge_lr']} for group,params in models.groups.items()]
    optimizer=torch.optim.AdamW(parameter_groups,weight_decay=.01)
    horizon=60000 if full else total
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:.1+.9*.5*(1+math.cos(math.pi*min(step,horizon)/horizon)))
    counts={g:sum(p.numel() for p in ps if p.requires_grad) for g,ps in models.groups.items()}
    state={'update':0,'epoch':0,'cursor':0,'order':[],'epoch_totals':{},'epoch_rows':0,'epoch_tokens':0,'grad_seen':{g:False for g in models.groups}}
    resume=out/'resume.pt'
    if resume.exists():
        s=torch.load(resume,map_location='cpu',weights_only=False)
        if s['manifest_sha256']!=identity:raise ValueError('Resume lineage changed')
        for name,module in [('encoder',models.encoder),('bridge',models.bridge),('decoder',models.decoder),('head',models.head)]:
            if module is not None:module.load_state_dict(s['models'][name],strict=True)
        optimizer.load_state_dict(s['optimizer']);scheduler.load_state_dict(s['scheduler']);state=s['state']
        random.setstate(s['python_rng']);np.random.set_state(s['numpy_rng']);torch.set_rng_state(s['torch_rng']);torch.cuda.set_rng_state_all(s['cuda_rng'])
    else:
        set_seed(20000+seed)
    expected_previous=m['segment_ends'].index(end)
    if expected_previous:
        previous=m['segment_ends'][expected_previous-1];marker=out/f'SEGMENT_{previous:06d}.json'
        record=json.loads(marker.read_text())
        if record['manifest_sha256']!=identity or not previous<=state['update']<=end:raise ValueError('Missing exact segment ancestry')
    import wandb
    run=None;coarse_run=None
    if full:
        w=m['wandb'];run=wandb.init(entity=w['entity'],project=w['project'],id=w['run_id'],name=w['run_name'],group='principledNCMtests_v1',resume='allow',config=m)
        run.define_metric('epoch');run.define_metric('validation278/*',step_metric='epoch')
        run.define_metric('optimizer_update');run.define_metric('train/*',step_metric='optimizer_update');run.define_metric('loss278/*',step_metric='epoch')
        run.define_metric('train_epoch/*',step_metric='epoch')
    save(out/'runtime.json',{'manifest_sha256':identity,'trainable_parameters':counts,'fresh_encoder_sha256':models.initial_encoder_sha256,
         'GPU':torch.cuda.get_device_name(),'job_id':os.environ.get('SLURM_JOB_ID'),'start_update':state['update'],
         'validation_rows':278 if full else 0,'confirmation_opened':False})
    def checkpoint():
        atomic_checkpoint({'manifest_sha256':identity,'models':{name:module.state_dict() for name,module in [('encoder',models.encoder),('bridge',models.bridge),('decoder',models.decoder),('head',models.head)] if module is not None},
            'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'state':state,
            'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},resume)
    def predict(data):
        values=[]
        for signals,_ada,_ix,lengths in DataLoader(data,batch_size=8,collate_fn=collate,shuffle=False,num_workers=0):values.append(models.predict(signals,lengths).cpu())
        return torch.cat(values)
    def generate(prediction,profile,force_null=False):
        return [text for start in range(0,len(prediction),8) for text in models.generate(prediction[start:start+8],force_null=force_null,profile=profile)]
    current_model_identity=None
    def model_identity():
        return hashlib.sha256(':'.join(tensor_hash(module) for module in models.modules).encode()).hexdigest()
    def panel(data,prediction,mean,maps,profile,frequency):
        pool={}
        def texts(values,name,force_null=False):
            if profile=='native':return generate(values,profile,force_null)
            result=[];records=[]
            for start in range(0,len(values),8):
                batch,evidence=models.generate(values[start:start+8],force_null=force_null,profile=profile,audit=True)
                result.extend(batch);records.extend(evidence)
            pool[name]=records
            return result
        matched=texts(prediction,'matched')
        outputs={'matched':matched,**{c:[matched[i] for i in maps[c]] for c in ['circular','shuffled','duration_matched']},
                 'absent':texts(prediction[:1],'absent',True)*len(data),
                 'mean_prediction':texts(mean,'mean_prediction')*len(data),'frequency_prior':[frequency]*len(data)}
        r=score_outputs(outputs,data.sentences,data.groups)
        r.update(epoch=state['epoch'],update=state['update'],manifest_sha256=identity,
                 model_state_sha256=current_model_identity,profile=profile,control_maps=maps)
        if pool:r['candidate_pools']=pool
        return r
    def losses(data,prediction,teacher,mean,maps):
        rows={}
        for condition in ['matched','circular','shuffled','duration_matched','absent','mean_prediction']:
            values=prediction[maps[condition]] if condition in maps else mean.expand(len(data),-1) if condition=='mean_prediction' else prediction
            all_nll=[];all_counts=[]
            for start in range(0,len(data),8):
                logits,_=models.logits(values[start:start+8].to(device),teacher[start:start+8],force_null=condition=='absent')
                nll,ns=models.nll(logits,teacher[start:start+8]);all_nll.append(nll.cpu());all_counts.append(ns.cpu())
                if not torch.isfinite(nll).all():raise FloatingPointError('Nonfinite development teacher loss')
            rows[condition]=(torch.cat(all_nll),torch.cat(all_counts))
        summary={}
        for group in ['pooled',*sorted(set(data.groups))]:
            ix=list(range(len(data))) if group=='pooled' else [i for i,g in enumerate(data.groups) if g==group]
            absolutes={c:{'aggregate':float(models.aggregate_nll(a[ix],n[ix])),
                           'levels_or_token_row_mean':a[ix].mean(0).tolist(),
                           'denominator_positions_or_tokens':int(n[ix].sum())} for c,(a,n) in rows.items()}
            matched=absolutes['matched']
            summary[group]={'rows':len(ix),'absolute_NLL':absolutes,
                'control_minus_matched':{c:{'aggregate':r['aggregate']-matched['aggregate'],
                    'levels_or_token_row_mean':(rows[c][0][ix]-rows['matched'][0][ix]).mean(0).tolist()} for c,r in absolutes.items() if c!='matched'}}
        return summary
    def fitted():
        nonlocal current_model_identity
        current_model_identity=model_identity()
        with evaluation(models.modules):
            pred=predict(train);mapping=maps_for(train);mean=pred.mean(0,keepdim=True)
            return {profile:panel(train,pred,mean,mapping,profile,frequency_baseline(train.sentences)) for profile in m['profiles']}
    def score_epoch():
        nonlocal current_model_identity
        current_model_identity=model_identity()
        with evaluation(models.modules):
            train_prediction=predict(train);prediction=predict(val);mean=train_prediction.mean(0,keepdim=True)
            mapping=json.loads((asset/'validation_controls.json').read_text())
            frequency=json.loads((asset/'frequency_prior.json').read_text())['text']
            profiles=['native']+(['coarse12'] if state['epoch']>=10 and state['epoch']%2==0 and 'coarse12' in m['profiles'] else [])
            for profile in profiles:
                r=panel(val,prediction,mean,mapping,profile,frequency)
                save(out/f'validation278_{profile}_epoch_{state["epoch"]:03d}.json',r)
                if profile=='native':run.log(telemetry_row(r,state['epoch'],state['update']))
                else:
                    # Separate stable profile entry, no extra trained model.
                    w=m['coarse_wandb']
                    with wandb.init(entity=w['entity'],project=w['project'],id=w['run_id'],name=w['run_name'],group='principledNCMtests_v1',resume='allow',reinit='create_new',config={'parent_manifest_sha256':identity,'profile':'coarse12'}) as c_run:
                        c_run.define_metric('epoch');c_run.define_metric('validation278/*',step_metric='epoch')
                        c_run.log(telemetry_row(r,state['epoch'],state['update']))
            held_loss=losses(val,prediction,val_labels,mean,mapping)
            probe_indices=np.load(asset/'capacity32_indices.npy');probe=Rows(asset/'train',probe_indices)
            probe_loss=losses(probe,train_prediction[probe_indices],labels[probe_indices],mean,maps_for(probe))
            loss_record={'epoch':state['epoch'],'update':state['update'],'manifest_sha256':identity,'model_state_sha256':current_model_identity,
                'mode':'eval','NCM_level_positions':None if models.t5 else LEVELS,
                'reduction':'nonpadding_token_mean' if models.t5 else 'all200_code_position_mean',
                'validation278':held_loss,'training32_eval_probe':probe_loss,'frequency_prior_loss':'not applicable: fixed lexical output reference'}
            if state['epoch']>=18 and state['epoch']%2==0:
                earlier=[json.loads((out/f'loss_epoch_{e:03d}.json').read_text())['validation278']['pooled']['absolute_NLL']['matched']['aggregate'] for e in range(state['epoch']-8,state['epoch'],2)]
                values=earlier+[held_loss['pooled']['absolute_NLL']['matched']['aggregate']]
                loss_record['plateau_diagnostic']={'common_grid_CE':values,'relative_best_improvement':(values[0]-min(values[1:]))/abs(values[0]),
                    'flag_less_than_point_one_percent':(values[0]-min(values[1:]))/abs(values[0])<.001,
                    'automatic_budget_change':False}
            save(out/f'loss_epoch_{state["epoch"]:03d}.json',loss_record)
            metrics={'epoch':state['epoch'],'optimizer_update':state['update']}
            metrics['loss278/training32_eval_CE_matched']=probe_loss['pooled']['absolute_NLL']['matched']['aggregate']
            metrics['loss278/eval_generalization_gap']=held_loss['pooled']['absolute_NLL']['matched']['aggregate']-metrics['loss278/training32_eval_CE_matched']
            for c,r in held_loss['pooled']['absolute_NLL'].items():
                metrics[f'loss278/CE_{c}']=r['aggregate']
                if models.t5:
                    metrics[f'loss278/token_CE_{c}']=r['aggregate']
                else:
                    for level,value in enumerate(r['levels_or_token_row_mean']):metrics[f'loss278/level{level}_CE_{c}']=value
            for c,r in held_loss['pooled']['control_minus_matched'].items():
                metrics[f'loss278/gap_{c}']=r['aggregate']
                if models.t5:
                    metrics[f'loss278/token_gap_{c}']=r['aggregate']
                else:
                    for level,value in enumerate(r['levels_or_token_row_mean']):metrics[f'loss278/level{level}_gap_{c}']=value
            run.log(metrics)
        if state['epoch']>=10 and state['epoch']%2==0 or state['epoch']==60:
            atomic_checkpoint({'manifest_sha256':identity,'epoch':state['epoch'],'update':state['update'],
                'models':{name:module.state_dict() for name,module in [('encoder',models.encoder),('bridge',models.bridge),('decoder',models.decoder),('head',models.head)] if module is not None}},out/f'model_epoch_{state["epoch"]:03d}.pt')
    started=time.monotonic();starting_update=state['update']
    while state['update']<end:
        if not state['order']:
            state['epoch']+=1;state['order']=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+state['epoch'])).tolist()
            state['cursor']=0;state['epoch_totals']={};state['epoch_rows']=0;state['epoch_tokens']=0
        order=state['order'][state['cursor']:]
        for signals,ada,positions,lengths in DataLoader(train,batch_size=m['batch_size'],sampler=order,collate_fn=collate,num_workers=0):
            if state['update']>=end:break
            for module in models.modules:module.train()
            if models.vq is not None:models.vq.eval()
            optimizer.zero_grad(set_to_none=True);size=len(signals);components=collections.defaultdict(float)
            batch_labels=labels[positions];token_den=int((batch_labels!=-100).sum()) if models.t5 else size*200
            for start in range(0,size,8):
                stop=min(size,start+8);weight=(stop-start)/size
                prediction=models.predict(signals[start:stop],lengths[start:stop])
                teacher=batch_labels[start:stop];drop=torch.rand(stop-start,device=device)<.1
                logits,prefix=models.logits(prediction,teacher,dropout_mask=drop)
                nll,ns=models.nll(logits,teacher)
                ce=models.aggregate_nll(nll,ns)
                semantic=prediction[:,:1536];target=ada[start:stop].to(device)
                cosine=(1-F.cosine_similarity(semantic,F.normalize(target.float(),dim=-1))).mean()
                cont=contrastive(semantic,target,.07)
                strict=balanced_presence_loss(models.head(prefix),targets[positions[start:stop]].to(device),~drop) if models.head else logits.sum()*0
                ce_weight=float(ns.sum())/token_den if models.t5 else weight
                loss=ce_weight*ce+weight*(3*cosine+2*cont+m['strict_weight']*strict)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                loss.backward()
                for key,value in [('code_CE',ce),('cosine',cosine),('contrastive',cont),('strict_presence',strict)]:
                    components[key]+=(ce_weight if key=='code_CE' else weight)*float(value.detach())
                if models.t5:
                    components['token_CE']+=ce_weight*float(ce.detach())
                else:
                    for level,value in enumerate(nll.mean(0).tolist()):components[f'level{level}_CE']+=weight*value
            norms={g:sum(float(q.grad.detach().float().square().sum()) for q in ps if q.grad is not None)**.5 for g,ps in models.groups.items()}
            if any(not math.isfinite(v) for v in norms.values()):raise FloatingPointError(norms)
            for g,v in norms.items():state['grad_seen'][g]|=v>0
            torch.nn.utils.clip_grad_norm_([p for ps in models.groups.values() for p in ps],1)
            optimizer.step();scheduler.step();state['update']+=1;state['cursor']+=size
            components.update(weighted_code_CE=components['code_CE'],weighted_cosine=3*components['cosine'],weighted_contrastive=2*components['contrastive'],weighted_strict_presence=m['strict_weight']*components['strict_presence'])
            components['total']=sum(components[k] for k in ['weighted_code_CE','weighted_cosine','weighted_contrastive','weighted_strict_presence'])
            for k,v in components.items():
                denominator=token_den if models.t5 and k in ['code_CE','weighted_code_CE','token_CE'] else size
                state['epoch_totals'][k]=state['epoch_totals'].get(k,0)+v*denominator
            state['epoch_rows']+=size;state['epoch_tokens']+=token_den
            if state['update']%50==0 or state['update']==total:
                record={'epoch':state['epoch'],'optimizer_update':state['update'],'mode':'train','sample_rows':size,
                    'sample_tokens_or_positions':token_den,'components':dict(components),'gradient_norms':norms}
                with (out/'training_samples.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                if run:run.log({'optimizer_update':state['update'],**{'train/'+k:v for k,v in components.items()}})
            if state['cursor']==len(state['order']):
                means={k:v/(state['epoch_tokens'] if models.t5 and k in ['code_CE','weighted_code_CE','token_CE'] else state['epoch_rows']) for k,v in state['epoch_totals'].items()}
                means['total']=sum(means[k] for k in ['weighted_code_CE','weighted_cosine','weighted_contrastive','weighted_strict_presence'])
                record={'epoch':state['epoch'],'update':state['update'],'rows':state['epoch_rows'],'tokens_or_positions':state['epoch_tokens'],'mode':'train','complete_epoch_means':means}
                with (out/'training_epoch_means.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                if full:
                    run.log({'epoch':state['epoch'],'optimizer_update':state['update'],**{'train_epoch/'+k:v for k,v in means.items()}})
                    score_epoch()
                state['order']=[];state['cursor']=0
                if full:checkpoint()
            if state['update']%500==0:checkpoint()
            if state['update']>=end:break
    checkpoint()
    if full:
        for epoch in range(1,state['epoch']+(0 if state['order'] else 1)):
            required=[out/f'validation278_native_epoch_{epoch:03d}.json',out/f'loss_epoch_{epoch:03d}.json']
            if epoch>=10 and epoch%2==0 and 'coarse12' in m['profiles']:required.append(out/f'validation278_coarse12_epoch_{epoch:03d}.json')
            for path in required:
                record=json.loads(path.read_text())
                if record['manifest_sha256']!=identity:raise ValueError('Incomplete/foreign epoch trajectory')
    result={'status':'SEGMENT_COMPLETE' if end<total else 'COMPLETED_FIXED60' if full else 'PENDING_GATE_REPLAY',
            'manifest_sha256':identity,'experiment_id':m['experiment_id'],'phase':phase,
            'epoch':state['epoch'],'update':state['update'],'gradient_seen':state['grad_seen'],
            'runtime_seconds':time.monotonic()-started,'updates_this_allocation':state['update']-starting_update,
            'final_test_opened':False,'confirmation_opened':False}
    if end==total and not full:
        before=fitted();checkpoint()
        old=torch.load(resume,map_location='cpu',weights_only=False)
        for name,module in [('encoder',models.encoder),('bridge',models.bridge),('decoder',models.decoder),('head',models.head)]:
            if module is not None:module.load_state_dict(old['models'][name],strict=True)
        after=fitted()
        if any(before[p]['outputs']!=after[p]['outputs'] or before[p].get('candidate_pools')!=after[p].get('candidate_pools') for p in m['profiles']):raise ValueError('Training-only all-control proposal/generation reload failed')
        for profile,r in after.items():save(out/f'fitted_{profile}.json',r)
        gradients=all(state['grad_seen'].values())
        passed=gradients and (phase=='smoke' or all(r['strict_f1']['matched']>=m['gate']['F1_min'] and r['margin']>=m['gate']['margin_min'] for r in after.values()))
        result.update(status='PASSED' if passed else 'COMPLETED_FAILED_GATE',reload_identical=True,
                      profile_metrics={p:{'matched':r['strict_f1']['matched'],'margin':r['margin']} for p,r in after.items()})
        if passed:save(out/'gate_pass.json',result)
    if end==total:save(out/'result.json',result)
    else:save(out/f'SEGMENT_{end:06d}.json',result)
    if run:run.summary.update(result);run.finish()
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
