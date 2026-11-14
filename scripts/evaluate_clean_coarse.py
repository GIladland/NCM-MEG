#!/usr/bin/env python3
"""Frozen, fresh candidate pools from a fully audited clean60k parent."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm'),
    '/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM','/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts']


def assert_native(panel,native):
    if panel['targets']!=native['targets'] or panel['outputs']!=native['outputs']:
        raise ValueError('Native greedy parent outputs changed on the ordered development panel')


def main():
    p=argparse.ArgumentParser();p.add_argument('--pair',choices=['direct','content'],required=True)
    p.add_argument('--previous-attempt',type=int);p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    from clean_contender_support import validate_decoder,registration
    from supervise_registered_overnight import job_states
    from validate_clean_direct import sha
    from submit_joint_lexical import save
    if a.previous_attempt:
        state=job_states([a.previous_attempt]).get(a.previous_attempt,{}).get('state')
        if state not in {'TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL'}:
            print(json.dumps({'status':'RETRY_SKIPPED','previous_state':state}));return
    ids=[206] if a.pair=='direct' else [207,208]
    paths=[ROOT/f'experiment-manifests/NCM-{i}.json' for i in ids]
    manifests=[validate_decoder(path,pending=True)[0] for path in paths]
    if a.preflight_only:print('VALID clean frozen '+str(ids));return
    parent_result=Path(manifests[0]['parent_snapshot']['result'])
    if not parent_result.exists():
        print(json.dumps({'status':'SKIPPED_INCOMPLETE_CLEAN_PARENT','parent':str(parent_result)}));return
    proofs=[validate_decoder(path,pending=False)[1] for path in paths]
    spec=manifests[0]['parent_snapshot'];checkpoint=Path(spec['checkpoint'])
    output=ROOT/f'artifacts/clean_coarse_{a.pair}_v1';output.mkdir(parents=True,exist_ok=True)
    if (output/'COMPLETED.json').exists():print('ALREADY_COMPLETED');return
    seal={'checkpoint_path':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
        'parent_manifest_sha256':spec['manifest_sha256'],'parent_update':60000,
        'decoder_manifest_sha256':[sha(path) for path in paths],
        'implementation_sources':registration()['sources'],'lineage_audit':proofs,
        'candidate_pool_origin':'New generation in this clean lineage; no historical pool loaded.',
        'final_test_opened':False}
    seal_path=output/'seal.json'
    if seal_path.exists() and json.loads(seal_path.read_text())!=seal:raise ValueError('Frozen parent/source seal changed')
    save(seal_path,seal)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset
    from brainncm.coarse_code_branching import BRANCHES,generate_coarse_branch,rank_pool
    from brainncm.soft_prefix import generate_with_soft_prefix,forward_with_soft_prefix
    from brainncm.soft_prefix_cfg import generate_with_soft_prefix_cfg
    from brainncm.joint_lexical_objective import PairedWordHead
    from brainncm.frozen_text_metrics import row_metrics,aggregate
    from brainncm.wandb_validation_contract import panel_metrics
    from evaluate_soft_prefix_cfg import score_panel,subset
    from train_capacity import decode_codes,derangements,frequency_baseline,load_models,set_seed
    from train_validation_pilot import inputs_from_codes
    from train_raw_meg_ncm_saturation_evalmode import predict_dataset
    from brainmagick.brain_model import ConformerBrainModel

    class MEGOnlyRows(Dataset):
        def __init__(self,assets,indices):
            from brainmosaic_sherlock_chunks import LazySignals
            self.reader=LazySignals(assets/'signals.json',max_cache_gb=2.)
            self.indices=np.asarray(indices,dtype=np.int64)
            with np.load(assets/'metadata.npz',allow_pickle=True) as z:
                self.sentences_all=np.asarray(z['sentence']).astype(str);self.groups_all=np.asarray(z['group']).astype(str)
        def __len__(self):return len(self.indices)
        def __getitem__(self,item):
            i=int(self.indices[item]);row=self.reader.rows[i]
            return torch.as_tensor(self.reader[i],dtype=torch.float32),torch.zeros(1),item,int(row['end_sample']-row['start_sample'])
        @property
        def sentences(self):return self.sentences_all[self.indices].tolist()
        @property
        def groups(self):return self.groups_all[self.indices]

    set_seed(82);torch.set_num_threads(4);device=torch.device('cuda')
    _,tk,net,bridge=load_models(ROOT/'artifacts/xsum',device)
    conformer=ConformerBrainModel(in_channels=306,out_channels=1536,n_subjects=1,dropout=.3,
        aggregation='attention',attention_heads=4,use_project_head=True,norm_type='batch',
        conformer_dim=192,conformer_layers=3,conformer_downsample=8,conformer_ff_mult=4,conformer_conv_kernel=31).to(device)
    vocabulary=json.loads(Path(manifests[0]['data']['vocabulary_path']).read_text())['words'] if a.pair=='content' else []
    head=PairedWordHead(len(vocabulary)).to(device) if vocabulary else None
    def reload():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state['manifest_sha256']!=spec['manifest_sha256'] or state['update']!=60000:raise ValueError('Parent checkpoint cursor/lineage changed')
        for module,key in [(conformer,'conformer'),(bridge,'bridge'),(net,'ncm')]:module.load_state_dict(state[key],strict=True)
        if head is not None:
            if state['word_vocabulary']!=vocabulary or state['all_word_vocabulary']:raise ValueError('Strict-only head vocabulary changed')
            head.load_state_dict(state['content_head'],strict=True)
        for module in [conformer,bridge,net,tk.vqvae,head]:
            if module is not None:module.eval();module.requires_grad_(False)
    reload()

    @torch.no_grad()
    def pool(prediction,mean_logits,force_null=False):
        records=[]
        for start in range(0,len(prediction),16):
            values=prediction[start:start+16].to(device)
            prefix,mask=bridge(values,force_null=force_null);null,null_mask=bridge(values,force_null=True)
            evidence=(head.strict_head(prefix)-mean_logits).cpu().tolist() if head is not None else [[] for _ in values]
            texts=[];logps=[];all_codes=[];proposals=[]
            def append(codes,proposal):
                inputs,generated_labels=inputs_from_codes(tk.vqvae,codes,net)
                logits=forward_with_soft_prefix(net,inputs,prefix,mask)
                nll=F.cross_entropy(logits.flatten(0,1),generated_labels.flatten(),reduction='none')
                texts.append(decode_codes(tk,codes));logps.append((-nll.view(len(values),-1).mean(1)).cpu().tolist())
                all_codes.append(codes.cpu().tolist());proposals.append(proposal)
            for scale in [0.,.5,1.,2.]:
                codes=generate_with_soft_prefix_cfg(net,prefix,mask,null,null_mask,guidance_scale=scale)
                if scale==0. and not torch.equal(codes,generate_with_soft_prefix(net,prefix,mask)):raise ValueError('CFG0 changed native greedy')
                if scale==1. and not torch.equal(codes,generate_coarse_branch(net,prefix,mask,null,null_mask,position=0,rank=0)):raise ValueError('Rank0 changed CFG1')
                append(codes,{'anchor_cfg':scale})
            for position,rank in BRANCHES:
                append(generate_coarse_branch(net,prefix,mask,null,null_mask,position=position,rank=rank),
                    {'coarse_position':position,'alternative_rank':rank,'later_cfg':1.})
            for i in range(len(values)):
                first=all_codes[0][i][:4]
                if any(c[i][:4]!=first for c in all_codes[:4]):raise ValueError('Anchor coarse codes differ')
                for code,proposal in zip(all_codes[4:],proposals[4:]):
                    if [j for j,(x,y) in enumerate(zip(code[i][:4],first)) if x!=y]!=[proposal['coarse_position']]:raise ValueError('Unregistered coarse mutation')
                ranked=rank_pool([x[i] for x in texts],[x[i] for x in logps],evidence[i],vocabulary,proposals)
                for candidate,code in zip(ranked['candidates'],all_codes):candidate['generated_codes']=code[i]
                records.append(ranked)
            print(json.dumps({'pool_rows':len(prediction),'completed':min(start+16,len(prediction)),'null':force_null}),flush=True)
        return records

    def routes(prediction,mean,mean_logits,groups):
        circular,shuffled,mode=derangements(np.asarray(groups,dtype=str),82)
        matched=pool(prediction,mean_logits)
        result={'matched':matched,'circular':[matched[int(i)] for i in circular],'shuffled':[matched[int(i)] for i in shuffled],
            'absent':pool(prediction,mean_logits,True),'mean_prediction':pool(mean.expand_as(prediction),mean_logits)}
        if any(r['control_index']!=r['lexical_index'] for r in result['mean_prediction']):raise ValueError('Nonzero training-mean lexical evidence')
        return result,{'circular_index':circular.tolist(),'shuffled_index':shuffled.tolist(),'permutation_mode':mode}

    def panel(route,kind,targets,groups,frequency,maps,manifest_hash):
        texts={c:[r['candidates'][0]['text'] if kind=='greedy' else r[kind+'_text'] for r in rs] for c,rs in route.items()}
        texts['frequency_prior']=[frequency]*len(targets)
        result=score_panel(texts,targets)
        result.update(groups=list(groups),update=60000,manifest_sha256=manifest_hash,**maps,
            evidence_label='CLEAN_FROZEN_DECODING_DEVELOPMENT_EXPOSED_PUBLIC_PRETRAINING_UNKNOWN')
        return result

    assets=Path(manifests[0]['data']['assets']);selection=Path(manifests[0]['data']['selection_root'])
    train=MEGOnlyRows(assets,np.load(selection/'train_indices.npy'))
    fitted=MEGOnlyRows(assets,np.load(selection/'capacity32_indices.npy'))
    train_prediction=predict_dataset(conformer,train,device,16,4);mean=train_prediction.mean(0,keepdim=True)
    with torch.no_grad():mean_logits=head.strict_head(bridge(mean.to(device).expand(16,-1))[0]) if head is not None else None
    before_prediction=predict_dataset(conformer,fitted,device,16,0)
    before,maps=routes(before_prediction,mean,mean_logits,fitted.groups)
    reload();again_prediction=predict_dataset(conformer,fitted,device,16,0)
    with torch.no_grad():again_mean=head.strict_head(bridge(mean.to(device).expand(16,-1))[0]) if head is not None else None
    after,again_maps=routes(again_prediction,mean,again_mean,fitted.groups)
    if before!=after or maps!=again_maps or not torch.equal(before_prediction,again_prediction):raise ValueError('Training-only reload replay failed')
    save(output/'TRAIN_ONLY_REPLAY_PASSED.json',{'status':'SMOKE_PASSED','rows':32,'all_condition_candidates_and_decisions_identical':True,
        'native_greedy_and_rank0_identity':True,'optimizer_updates':0,'trainable_parameters':[],'seal_sha256':sha(seal_path),'final_test_opened':False})
    # Development loaders exist only after the complete training-only replay.
    held=MEGOnlyRows(assets,np.load(assets/'validation_indices.npy'))
    if len(held)!=400 or set(train.indices)&set(held.indices):raise ValueError('Development membership changed')
    prediction=predict_dataset(conformer,held,device,16,4);frequency=frequency_baseline(train.sentences)
    @torch.no_grad()
    def greedy(values,force_null=False):
        texts=[]
        for start in range(0,len(values),16):
            prefix,mask=bridge(values[start:start+16].to(device),force_null=force_null)
            texts.extend(decode_codes(tk,generate_with_soft_prefix(net,prefix,mask)))
        return texts
    circular,shuffled,mode=derangements(held.groups,82)
    matched=greedy(prediction)
    native={'targets':held.sentences,'outputs':{'matched':matched,'circular':[matched[int(i)] for i in circular],
        'shuffled':[matched[int(i)] for i in shuffled],'absent':greedy(prediction,True),
        'mean_prediction':greedy(mean.expand_as(prediction)),'frequency_prior':[frequency]*400}}
    archived=json.loads(Path(spec['native_panel']).read_text());assert_native(native,archived)
    save(output/'NATIVE_GREEDY_PASSED.json',{'status':'PASSED','all_400_rows_all_conditions_identical':True,
        'native_panel_sha256':sha(spec['native_panel']),'final_test_opened':False})
    cache=output/'candidate_pools.json'
    if cache.exists():
        cached=json.loads(cache.read_text())
        if cached['seal_sha256']!=sha(seal_path):raise ValueError('Candidate pool seal changed')
        route,maps=cached['routes'],cached['maps']
    else:
        route,maps=routes(prediction,mean,again_mean,held.groups)
        if maps['permutation_mode']!='within_recording':raise ValueError('Development control permutation changed')
        save(cache,{'seal_sha256':sha(seal_path),'routes':route,'maps':maps})
    anchor=panel(route,'greedy',held.sentences,held.groups,frequency,maps,spec['manifest_sha256']);assert_native(anchor,archived)
    save(output/'greedy_full400.json',anchor)
    positions=np.asarray([i for i,g in enumerate(held.groups) if g.split(':')[2]=='Sherlock1' and g.split(':')[1] in {'11','12'}])
    if len(positions)!=94:raise ValueError('Diagnostic94 subset changed')
    duration=json.loads((ROOT/'artifacts/NCM-172/result.json').read_text())['map']
    if len(duration)!=400 or sorted(duration)!=list(range(400)):raise ValueError('Duration control mapping changed')
    import wandb
    for m,path,kind in zip(manifests,paths,['control'] if len(ids)==1 else ['control','lexical']):
        folder=Path(m['artifact_root']);folder.mkdir(parents=True,exist_ok=True)
        full=panel(route,kind,held.sentences,held.groups,frequency,maps,sha(path));small=subset(full,positions)
        small.update(update=60000,groups=held.groups[positions].tolist())
        row={'checkpoint_update':60000,**panel_metrics(full,'validation400',expected_rows=400),
            **panel_metrics(small,'validation94',expected_rows=94),**panel_metrics(anchor,'greedy400',expected_rows=400)}
        scores={c:aggregate([row_metrics(g,r) for g,r in zip(gs,full['targets'])],range(400)) for c,gs in full['outputs'].items()}
        duration_score=aggregate([row_metrics(full['outputs']['matched'][int(j)],r) for j,r in zip(duration,full['targets'])],range(400))
        scores['duration_matched']=duration_score
        for c,s in scores.items():
            for name,key in [('all_words','f1_words'),('content','f1_content')]:
                row[f'validation400/f1_{name}_{c}']=s[key]
                if c!='matched':row[f'validation400/f1_{name}_uplift_vs_{c}']=scores['matched'][key]-s[key]
        row['validation400/margin_vs_all_registered_controls']=scores['matched']['f1_content']-max(s['f1_content'] for c,s in scores.items() if c!='matched')
        save(folder/'validation400.json',full);save(folder/'validation94.json',small)
        run=wandb.init(project=m['wandb']['project'],entity=m['wandb']['entity'],group=m['wandb']['group'],
            id=m['wandb']['run_id'],name=m['wandb']['run_name'],resume='allow',config=m)
        run.define_metric('checkpoint_update')
        for prefix in ['validation400','validation94','greedy400']:run.define_metric(prefix+'/*',step_metric='checkpoint_update')
        if not run.summary.get('checkpoint_60000_complete',False):run.log(row);run.summary['checkpoint_60000_complete']=True
        result={'experiment_id':m['experiment_id'],'status':'COMPLETED_HISTORICAL_DIAGNOSTIC','update':60000,
            'metrics':row,'manifest_sha256':sha(path),'parent_checkpoint_sha256':seal['checkpoint_sha256'],
            'train_only_replay_passed':True,'native_greedy_identical':True,'formal_scientific_pass':False,
            'wandb_url':run.url,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'final_test_opened':False}
        run.summary.update({'status':result['status'],'trainable_parameters':0,'final_test_opened':False});run.finish()
        save(folder/'result.json',result)
    if sha(checkpoint)!=seal['checkpoint_sha256']:raise ValueError('Frozen parent bytes changed')
    save(output/'COMPLETED.json',{'status':'COMPLETED_HISTORICAL_DIAGNOSTIC','experiments':ids,'update':60000,'final_test_opened':False})


if __name__=='__main__':main()
