#!/usr/bin/env python3
"""Audit actual training-MEG generation; target codes remain loss labels only."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm'),
 '/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM','/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts']
from audit_legacy56_corpus import atomic_json
from evaluate_meg_lexical_rerank import MEGOnlyRows
from evaluate_soft_prefix_cfg import score_panel
from train_capacity import derangements,frequency_baseline,load_models,make_token_ids,set_seed
from train_raw_meg_ncm_saturation_evalmode import predict_dataset
from train_validation_pilot import generate_batched,encode_codes,inputs_from_codes
from brainncm.soft_prefix import forward_with_soft_prefix
from brainncm.strict_content_words import strict_content_overlap_metrics
from brainncm.wandb_validation_contract import panel_metrics
from validate_training_collapse_probe import validate,sha
from brainncm.train_probe_sampling import select_probe


@torch.no_grad()
def generate_controls(net,tk,bridge,prediction,groups,mean_prediction,frequency,device):
    circular,shuffled,mode=derangements(np.asarray(groups,dtype=str),82)
    routes={'matched':(prediction,False),'circular':(prediction[circular],False),
            'shuffled':(prediction[shuffled],False),'absent':(prediction,True),
            'mean_prediction':(mean_prediction.expand_as(prediction),False)}
    outputs={name:generate_batched(net,tk,bridge,pred.to(device),16,force_null=null)
             for name,(pred,null) in routes.items()}
    outputs['frequency_prior']=[frequency]*len(prediction)
    return outputs,{'circular_index':circular.tolist(),'shuffled_index':shuffled.tolist(),'permutation_mode':mode}


@torch.no_grad()
def label_nll(net,tk,bridge,prediction,codes,device):
    losses=[]
    for start in range(0,len(prediction),16):
        inputs,labels=inputs_from_codes(tk.vqvae,codes[start:start+16].to(device),net)
        prefix,mask=bridge(prediction[start:start+16].to(device))
        logits=forward_with_soft_prefix(net,inputs,prefix,mask)
        loss=F.cross_entropy(logits.flatten(0,1),labels.flatten(),reduction='none').view(len(labels),-1).mean(1)
        losses.extend(loss.cpu().tolist())
    return losses


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True,type=Path);a=p.parse_args()
    m=validate(a.manifest);out=Path(m['artifact_root']);out.mkdir(exist_ok=True)
    if (out/'result.json').exists():raise FileExistsError('audit already complete')
    set_seed(82);torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    device=torch.device('cuda')
    from brainmagick.brain_model import ConformerBrainModel
    assets=Path(m['data']['assets']);stage0=Path(m['data']['selection_root'])
    train_indices=np.load(stage0/'train_indices.npy');train=MEGOnlyRows(assets,train_indices)
    if len(train)!=11315:raise ValueError('training population changed')
    positions=select_probe(train.groups);selected=train_indices[positions];probe=MEGOnlyRows(assets,selected)
    if len(probe)!=512 or not set(selected)<=set(train_indices):raise ValueError('probe is not training-only')
    atomic_json(out/'probe_selection.json',{'source_train_indices_sha256':sha(stage0/'train_indices.npy'),
        'training_positions':positions.tolist(),'source_indices':selected.tolist(),
        'groups':probe.groups.tolist(),'final_test_opened':False})
    # No development/test loader is constructed anywhere in this diagnostic.
    _,tk,net,bridge=load_models(ROOT/'artifacts/xsum',device)
    parent=torch.load(m['parents']['ncm034_epoch20']['path'],map_location='cpu',weights_only=False)
    tk.vqvae.load_state_dict(parent['models']['vqvae'],strict=True);del parent
    conformer=ConformerBrainModel(in_channels=306,out_channels=1536,n_subjects=1,dropout=.3,
        aggregation='attention',attention_heads=4,use_project_head=True,norm_type='batch',
        conformer_dim=192,conformer_layers=3,conformer_downsample=8,conformer_ff_mult=4,conformer_conv_kernel=31).to(device)
    codes=encode_codes(tk.vqvae,make_token_ids(tk.pre_tokenizer,probe.sentences),device)
    frequency=frequency_baseline(train.sentences);results={}
    atomic_json(out/'runtime.json',{'manifest_sha256':sha(a.manifest),'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
                'gpu':torch.cuda.get_device_name(),'trainable_parameters':[],'development_loader_constructed':False})
    for name,model in m['models'].items():
        checkpoint=Path(model['checkpoint']['path'])
        if sha(checkpoint)!=model['checkpoint']['sha256']:raise ValueError('frozen checkpoint changed')
        def reload():
            state=torch.load(checkpoint,map_location='cpu',weights_only=False)
            if state['update']!=model['update'] or state['manifest_sha256']!=model['parent_manifest_sha256']:
                raise ValueError('wrong parent state')
            conformer.load_state_dict(state['conformer'],strict=True);bridge.load_state_dict(state['bridge'],strict=True);net.load_state_dict(state['ncm'],strict=True)
            for module in [conformer,bridge,net,tk.vqvae]:module.eval();module.requires_grad_(False)
        reload()
        all_prediction=predict_dataset(conformer,train,device,16,4);mean_prediction=all_prediction.mean(0,keepdim=True)
        prediction=all_prediction[positions]
        before,_=generate_controls(net,tk,bridge,prediction[:32],probe.groups[:32],mean_prediction,frequency,device)
        reload()
        replay_data=MEGOnlyRows(assets,selected[:32]);replay_prediction=predict_dataset(conformer,replay_data,device,16,0)
        replay,_=generate_controls(net,tk,bridge,replay_prediction,replay_data.groups,mean_prediction,frequency,device)
        if before!=replay or not torch.equal(prediction[:32],replay_prediction):raise ValueError('train-only checkpoint replay changed')
        outputs,maps=generate_controls(net,tk,bridge,prediction,probe.groups,mean_prediction,frequency,device)
        if maps['permutation_mode']!='within_recording':raise ValueError('probe lost recording derangements')
        panel=score_panel(outputs,probe.sentences);panel.update(groups=probe.groups.tolist(),**maps)
        panel.update(evidence_label='FITTED_TRAINING_PROBE_NOT_GENERALIZATION',parent_checkpoint_sha256=model['checkpoint']['sha256'])
        nll=label_nll(net,tk,bridge,prediction,codes,device)
        strict=strict_content_overlap_metrics(outputs['matched'],probe.sentences)['per_sample'];counts=Counter(outputs['matched'])
        rows=[{'training_position':int(pos),'target':probe.sentences[i],'generation':outputs['matched'][i],
               'strict_f1':strict[i]['f1'],'code_label_nll':nll[i],
               'mode_multiplicity':counts[outputs['matched'][i]]} for i,pos in enumerate(positions)]
        collided=[i for i,r in enumerate(rows) if r['mode_multiplicity']>=7]
        wrong=[i for i,r in enumerate(rows) if r['strict_f1']==0]
        average=lambda ids:sum(nll[i] for i in ids)/len(ids) if ids else None
        metrics=panel_metrics(panel,'train_probe',expected_rows=512)
        atomic_json(out/(name+'_generations.json'),panel)
        result={'metrics':metrics,'mode_collision_rows_at_least7':len(collided),'zero_content_rows':len(wrong),
                'mean_teacher_forced_code_nll':average(list(range(512))),
                'mean_nll_collided':average(collided),'mean_nll_zero_content':average(wrong),
                'all_condition_reload_identical':True,'rows':rows,'parent_checkpoint_sha256':model['checkpoint']['sha256']}
        atomic_json(out/(name+'_result.json'),result);results[name]=result
        if sha(checkpoint)!=model['checkpoint']['sha256']:raise ValueError('audit modified parent checkpoint')
        print(name,json.dumps(metrics),flush=True)
    atomic_json(out/'result.json',{'experiment_id':'NCM-141','status':'COMPLETED_TRAINING_DIAGNOSTIC',
        'manifest_sha256':sha(a.manifest),'models':results,'optimizer_updates':0,'new_development_generations':0,
        'training_generations_are_fitted':True,'scientific_promotion':False,'final_test_opened':False})


if __name__=='__main__':main()
