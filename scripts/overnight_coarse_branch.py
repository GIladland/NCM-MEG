#!/usr/bin/env python3
"""Frozen NCM174/175 paired coarse-code proposal experiment, never fits the71."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def validate_frozen_identity(m,base):
    from brainncm.wandb_validation_contract import PROJECT,SCHEMA,TRAJECTORY_GROUP
    expected={'project':PROJECT,'group':TRAJECTORY_GROUP,'schema':SCHEMA,'phase':'frozen_decoding_snapshots',
              'entry_role':'shared_experiment_run','resume':'allow_exact_identity_only','trajectory_panel':'validation400',
              'trajectory_frequency':'fixed_checkpoint_updates','step_metric':'checkpoint_update','publish_gate_trajectory':False}
    if any(m['wandb'].get(k)!=v for k,v in expected.items()):raise ValueError('Frozen-decoding W&B contract differs')
    number=m['experiment_id'].split('-')[1];kind='code_repeat' if number=='174' else 'meg_lexical'
    run=f'ncm{number}-coarse-branch-{kind}-s82'
    if m['wandb']['run_id']!=run or m['wandb']['experiment_key']!=run:raise ValueError('One-entry identity differs')
    if m['parent_snapshot']['update']!=60000 or m['parent_snapshot']['source_experiment_id']!='NCM-124':
        raise ValueError('Frozen parent snapshot descriptor differs')


def validate_pair(path,*,update):
    from validate_meg_lexical_rerank import validate
    if update!=60000:raise ValueError('Fixed parent checkpoint differs')
    base=validate(path,update=update)
    eid='NCM-174' if base['experiment_id']=='NCM-136' else 'NCM-175'
    m=json.loads((ROOT/f'experiment-manifests/{eid}.json').read_text())
    for rel,digest in m['sources'].items():
        if sha(ROOT/rel)!=digest:raise ValueError('Registered coarse source changed: '+rel)
    if sha(path)!=m['original_manifest_sha256']:raise ValueError('Original comparator changed')
    for key in ['data','parents','controls','seeds','development_reference']:
        if m[key]!=base[key]:raise ValueError('Original comparator operand changed: '+key)
    validate_frozen_identity(m,base)
    seal=json.loads((ROOT/'artifacts/meg_lexical_rerank_v1/update_060000/seal.json').read_text())
    if seal['checkpoint_sha256']!=m['parent_snapshot']['sha256'] or seal['checkpoint_path']!=m['parent_snapshot']['path']:
        raise ValueError('Selected60k parent differs from immutable seal')
    expected={'anchor_cfg_scales':[0.,.5,1.,2.],'coarse_positions':[0,1,2,3],'alternative_ranks':[1,2],
              'later_level_cfg_scale':1.,'candidate_count':12,'ranking_weights_unchanged':True,
              'tie_break':'Stable descending logit sort; code-index order for ties. Pool ties prefer original order.'}
    if m['proposal_policy']!=expected or m['trainable_parameters'] or m['final_test_opened']:
        raise ValueError('Frozen proposal policy/boundary differs')
    return m


def main():
    p=argparse.ArgumentParser();p.add_argument('--resume-infra-only',type=int);p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    if a.resume_infra_only is not None:
        raw=subprocess.check_output(['sacct','--clusters=htc','-n','-X','-P','-j',str(a.resume_infra_only),'--format=JobIDRaw,State,ExitCode'],text=True)
        states=[line.split('|')[1].split()[0].rstrip('+') for line in raw.splitlines() if line.startswith(str(a.resume_infra_only)+'|')]
        if len(states)!=1:raise ValueError('Previous attempt state ambiguous')
        if states[0] not in {'TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL'}:
            print(json.dumps({'status':'RETRY_SKIPPED','previous_state':states[0],'scientific_retry':False}),flush=True);return
    validate_pair(ROOT/'experiment-manifests/NCM-136.json',update=60000)
    validate_pair(ROOT/'experiment-manifests/NCM-137.json',update=60000)
    if a.preflight_only:print('VALID NCM174/175 frozen parent, sources and policy');return
    source_path=ROOT/'scripts/evaluate_meg_lexical_rerank.py';source=source_path.read_text()
    old="paired = seal_path.parent/'paired_decoding'; paired.mkdir(exist_ok=True)"
    if source.count(old)!=1:raise ValueError('Original paired cache site changed')
    source=source.replace(old,"paired = ROOT/'artifacts/coarse_branch_night_v1'; paired.mkdir(exist_ok=True)")
    site="    greedy = make_panel(routes,'greedy',held.sentences,held.groups,frequency,maps,sha(ROOT/'experiment-manifests/NCM-124.json'),a.update)"
    if source.count(site)!=1:raise ValueError('Original development scoring site changed')
    anchors="""    for anchor_kind,anchor_eid in [('anchor_control',174),('anchor_lexical',175)]:
        anchor_panel=make_panel(routes,anchor_kind,held.sentences,held.groups,frequency,maps,sha(ROOT/f'experiment-manifests/NCM-{anchor_eid}.json'),a.update)
        anchor_panel.update(experiment_id=f'NCM-{anchor_eid}',proposal_variant='original_four_anchor_only')
        atomic_json(paired/(anchor_kind+'_full400.json'),anchor_panel)
"""
    source=source.replace(site,anchors+site)
    ns={'__name__':'registered_overnight_coarse_runtime','__file__':str(Path(__file__).resolve())}
    exec(compile(source,str(source_path),'exec'),ns)
    import torch
    import torch.nn.functional as F
    from brainncm.coarse_code_branching import BRANCHES,generate_coarse_branch,rank_pool
    from brainncm.soft_prefix_cfg import generate_with_soft_prefix_cfg
    original_build=ns['build_pools'];original_make=ns['make_panel'];identity_checked=False

    @torch.no_grad()
    def build(net,tk,bridge,head,predictions,mean_logits,vocabulary,*,force_null=False):
        nonlocal identity_checked
        records=[];device=next(net.parameters()).device
        for start in range(0,len(predictions),16):
            values=predictions[start:start+16].to(device)
            anchors=original_build(net,tk,bridge,head,values,mean_logits,vocabulary,force_null=force_null)
            prefix,mask=bridge(values,force_null=force_null);null,null_mask=bridge(values,force_null=True)
            evidence=(head(prefix)-mean_logits).cpu().tolist()
            if not identity_checked:
                same=generate_coarse_branch(net,prefix,mask,null,null_mask,position=0,rank=0)
                original=generate_with_soft_prefix_cfg(net,prefix,mask,null,null_mask,guidance_scale=1.)
                if not torch.equal(same,original):raise ValueError('Rank0 branch does not preserve original generator')
                identity_checked=True
            additions=[]
            for position,rank in BRANCHES:
                codes=generate_coarse_branch(net,prefix,mask,null,null_mask,position=position,rank=rank)
                inputs,generated_labels=ns['inputs_from_codes'](tk.vqvae,codes,net)
                logits=ns['forward_with_soft_prefix'](net,inputs,prefix,mask)
                nll=F.cross_entropy(logits.flatten(0,1),generated_labels.flatten(),reduction='none')
                additions.append((ns['decode_codes'](tk,codes),(-nll.view(len(values),-1).mean(1)).cpu().tolist(),codes.cpu().tolist(),{'coarse_position':position,'alternative_rank':rank,'later_cfg':1.}))
            for i,anchor in enumerate(anchors):
                texts=[c['text'] for c in anchor['candidates']];logps=[c['code_mean_logp'] for c in anchor['candidates']]
                codes=[c['generated_codes'] for c in anchor['candidates']];proposals=[{'anchor_cfg':c['cfg_scale']} for c in anchor['candidates']]
                first=codes[0][:4]
                if any(c[:4]!=first for c in codes):raise ValueError('Original CFG anchors do not share coarse decisions')
                check=rank_pool(texts,logps,evidence[i],vocabulary,proposals)
                if check['control_text']!=anchor['control_text'] or check['lexical_text']!=anchor['lexical_text']:
                    raise ValueError('Original four-candidate ranking changed')
                for ts,ls,cs,proposal in additions:
                    diff=[j for j,(x,y) in enumerate(zip(cs[i][:4],first)) if x!=y]
                    if diff!=[proposal['coarse_position']]:raise ValueError('Branch changed an unintended coarse choice')
                    texts.append(ts[i]);logps.append(ls[i]);codes.append(cs[i]);proposals.append(proposal)
                ranked=rank_pool(texts,logps,evidence[i],vocabulary,proposals)
                for c,code in zip(ranked['candidates'],codes):c['generated_codes']=code
                ranked.update(anchor_control_text=anchor['control_text'],anchor_lexical_text=anchor['lexical_text'])
                records.append(ranked)
            print(json.dumps({'pool_rows':len(predictions),'completed':min(start+16,len(predictions)),'proposals':12,'null':force_null}),flush=True)
        return records

    def make(*args,**kwargs):
        panel=original_make(*args,**kwargs)
        # The first call is after the complete original training-only replay.
        # Anchor decisions are separately retained on the same allocation.
        return panel

    ns['build_pools']=build;ns['make_panel']=make;ns['validate']=validate_pair
    oldargv=sys.argv;sys.argv=[str(Path(__file__)),'--update','60000']
    try:ns['main']()
    finally:sys.argv=oldargv


if __name__=='__main__':main()
