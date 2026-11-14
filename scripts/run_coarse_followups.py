#!/usr/bin/env python3
"""NCM178/179: frozen conditional-code selection and first-level MEG guidance."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from overnight_coarse_branch import sha, validate_pair

PAIR=ROOT/'artifacts/coarse_followup_v1'


def validate(path, *, update):
    if update != 60000: raise ValueError('Fixed checkpoint differs')
    # This validates all original assets, parents and fitted-stage prerequisites.
    baseline=validate_pair(ROOT/'experiment-manifests/NCM-137.json', update=60000)
    m=json.loads(Path(path).read_text()); eid=m['experiment_id']
    if eid not in {'NCM-178','NCM-179'} or m['campaign']!='coarse_followup_v1':
        raise ValueError('Wrong follow-up registration')
    for rel, digest in m['sources'].items():
        if sha(ROOT/rel)!=digest: raise ValueError('Changed registered source: '+rel)
    for rel, digest in m['fixed_inputs'].items():
        if sha(ROOT/rel)!=digest: raise ValueError('Changed frozen input: '+rel)
    for key in ['data','parents','controls','parent_snapshot','development_reference']:
        if m[key]!=baseline[key]:raise ValueError('Changed baseline operand: '+key)
    if m['trainable_parameters'] or m['optimizer']['optimizer_updates']!=0 or m['final_test_opened']:
        raise ValueError('Frozen/test boundary changed')
    expected=json.loads((ROOT/'experiment-manifests/coarse_followup_v1.contract.json').read_text())
    if m['intervention']!=expected['arms'][eid]:raise ValueError('Intervention differs')
    w=m['wandb']; name=expected['arms'][eid]['run_suffix']; run=f'{eid.lower().replace("-", "")}-{name}-s82'
    for key,value in baseline['wandb'].items():
        if key not in ['run_id','experiment_key','run_name'] and w.get(key)!=value:
            raise ValueError('Frozen W&B contract differs')
    if w['run_id']!=run or w['experiment_key']!=run:raise ValueError('One-entry identity differs')
    if m['parent_snapshot']['update']!=60000:raise ValueError('Parent update differs')
    return m


def main():
    p=argparse.ArgumentParser();p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--resume-infra-only',type=int);a=p.parse_args()
    if a.resume_infra_only:
        raw=subprocess.check_output(['sacct','--clusters=htc','-n','-X','-P','-j',str(a.resume_infra_only),'--format=JobIDRaw,State'],text=True)
        states=[v.split('|')[1].split()[0].rstrip('+') for v in raw.splitlines() if v.startswith(str(a.resume_infra_only)+'|')]
        if len(states)!=1:raise ValueError('Previous attempt state ambiguous')
        if states[0] not in {'TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL'}:
            print(json.dumps({'status':'RETRY_SKIPPED','previous_state':states[0]}));return
    manifests=[validate(ROOT/f'experiment-manifests/NCM-{n}.json',update=60000) for n in [178,179]]
    if a.preflight_only:print('VALID NCM178/179');return
    source_path=ROOT/'scripts/evaluate_meg_lexical_rerank.py'; source=source_path.read_text()
    site="paired = seal_path.parent/'paired_decoding'; paired.mkdir(exist_ok=True)"
    if source.count(site)!=1 or source.count('for i in [136,137]')!=2:
        raise ValueError('Original paired evaluator sites changed')
    source=source.replace(site,"paired = ROOT/'artifacts/coarse_followup_v1'; paired.mkdir(exist_ok=True)")
    source=source.replace('for i in [136,137]','for i in [178,179]')
    ns={'__name__':'registered_coarse_followup_runtime','__file__':str(Path(__file__).resolve())}
    exec(compile(source,str(source_path),'exec'),ns)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from brainncm.coarse_code_branching import BRANCHES,generate_coarse_branch,rank_pool
    from brainncm.coarse_followup import COARSE_STRENGTHS,SCORE_TOLERANCE,generate_coarse_guided,rank_conditional_codes
    from brainncm.soft_prefix_cfg import generate_with_soft_prefix_cfg
    original_build=ns['build_pools']; old_cache=None; identity_checked=False
    original_panel_metrics=ns['panel_metrics']

    @torch.no_grad()
    def build(net,tk,bridge,head,predictions,mean_prediction,mean_logits,vocabulary,*,force_null=False,cached=None):
        nonlocal identity_checked
        records=[];device=next(net.parameters()).device
        for start in range(0,len(predictions),16):
            values=predictions[start:start+16].to(device)
            prefix,mask=bridge(values,force_null=force_null);null,null_mask=bridge(values,force_null=True)
            mean_prefix,mean_mask=bridge(mean_prediction.to(device).expand_as(values))
            evidence=(head(prefix)-mean_logits).cpu().tolist()
            def likelihood(codes, pfx, pmask):
                inputs,generated_labels=ns['inputs_from_codes'](tk.vqvae,codes,net)
                logits=ns['forward_with_soft_prefix'](net,inputs,pfx,pmask)
                nll=F.cross_entropy(logits.flatten(0,1),generated_labels.flatten(),reduction='none')
                return (-nll.view(len(values),-1).mean(1)).cpu().tolist()
            if not identity_checked:
                identity=generate_coarse_guided(net,prefix,mask,null,null_mask,strength=0.)
                original=generate_with_soft_prefix_cfg(net,prefix,mask,null,null_mask,guidance_scale=1.)
                if not torch.equal(identity,original):raise ValueError('Zero coarse guidance changes original generator')
                identity_checked=True
            if cached is None:
                anchors=original_build(net,tk,bridge,head,values,mean_logits,vocabulary,force_null=force_null)
                for position,rank in BRANCHES:
                    codes=generate_coarse_branch(net,prefix,mask,null,null_mask,position=position,rank=rank)
                    texts=ns['decode_codes'](tk,codes);logps=likelihood(codes,prefix,mask)
                    for i,row in enumerate(anchors):
                        row['candidates'].append({'text':texts[i],'code_mean_logp':logps[i],
                            'generated_codes':codes[i].cpu().tolist(),
                            'proposal':{'coarse_position':position,'alternative_rank':rank,'later_cfg':1.}})
            else:anchors=copy.deepcopy(cached[start:start+len(values)])
            # Same original12 pool for both arms. All score labels below are
            # self-generated codes; no reference code/ADA/text enters this path.
            conditional=[];background=[]
            for j in range(12):
                codes=torch.tensor([r['candidates'][j]['generated_codes'] for r in anchors],device=device,dtype=torch.long)
                c=likelihood(codes,prefix,mask);b=likelihood(codes,mean_prefix,mean_mask)
                if cached is not None:
                    error=max(abs(x-r['candidates'][j]['code_mean_logp']) for x,r in zip(c,anchors))
                    if error>SCORE_TOLERANCE:raise ValueError('Cached/current conditional likelihood drift exceeds registered tolerance')
                # Preserve original conditional scores exactly for same-pool comparisons.
                saved=[r['candidates'][j]['code_mean_logp'] for r in anchors]
                conditional.append(saved)
                background.append(saved if torch.equal(prefix,mean_prefix) and torch.equal(mask,mean_mask) else b)
            additions=[]
            for strength in COARSE_STRENGTHS:
                codes=generate_coarse_guided(net,prefix,mask,null,null_mask,strength=strength)
                additions.append((ns['decode_codes'](tk,codes),likelihood(codes,prefix,mask),codes.cpu().tolist(),strength))
            for i,anchor in enumerate(anchors):
                cs=anchor['candidates'];texts=[c['text'] for c in cs];logps=[conditional[j][i] for j in range(12)]
                proposals=[c.get('proposal',{'anchor_cfg':c.get('cfg_scale')}) for c in cs]
                baseline=rank_pool(texts,logps,evidence[i],vocabulary,proposals)
                if cached is not None and baseline['lexical_text']!=anchor['lexical_text']:
                    raise ValueError('Original12 lexical anchor changed')
                selector=rank_conditional_codes(texts,logps,[b[i] for b in background],evidence[i],vocabulary,proposals)
                for c,old in zip(selector['candidates'],cs):c['generated_codes']=old['generated_codes']
                for ts,ls,codes,strength in additions:
                    texts.append(ts[i]);logps.append(ls[i]);proposals.append({'coarse_guidance_strength':strength,'later_cfg':1.})
                guided=rank_pool(texts,logps,evidence[i],vocabulary,proposals)
                for j,c in enumerate(guided['candidates']):
                    c['generated_codes']=cs[j]['generated_codes'] if j<12 else additions[j-12][2][i]
                records.append({'candidates':guided['candidates'],'contrastive_candidates':selector['candidates'],
                    'control_text':selector['lexical_text'],'control_index':selector['lexical_index'],
                    'lexical_text':guided['lexical_text'],'lexical_index':guided['lexical_index'],
                    'baseline_text':baseline['lexical_text'],'baseline_index':baseline['lexical_index']})
            print(json.dumps({'pool_rows':len(predictions),'completed':start+len(values),'held_cache':cached is not None,'null':force_null}),flush=True)
        return records

    def route(net,tk,bridge,head,predictions,mean_prediction,mean_logits,vocabulary,groups):
        nonlocal old_cache
        held=len(predictions)==400
        if len(predictions) not in (32,400):raise ValueError('Wrong replay/development population')
        if held:
            gate=json.loads((PAIR/'TRAIN_ONLY_REPLAY_PASSED.json').read_text())
            if not gate['all_condition_reload_identical']:raise ValueError('Training replay incomplete')
            if old_cache is None:old_cache=json.loads((ROOT/'artifacts/coarse_branch_night_v1/candidate_pools.json').read_text())
        circular,shuffled,mode=ns['derangements'](np.asarray(groups,dtype=str),82)
        maps={'circular_index':circular.tolist(),'shuffled_index':shuffled.tolist(),'permutation_mode':mode}
        if held and maps!=old_cache['maps']:raise ValueError('Original control maps changed')
        routes={}
        for name,values,force_null in [('matched',predictions,False),('absent',predictions,True),('mean_prediction',mean_prediction.expand_as(predictions),False)]:
            rows=build(net,tk,bridge,head,values,mean_prediction,mean_logits,vocabulary,
                       force_null=force_null,cached=old_cache['routes'][name] if held else None)
            routes[name]=rows
        routes['circular']=[routes['matched'][int(i)] for i in circular]
        routes['shuffled']=[routes['matched'][int(i)] for i in shuffled]
        if held:
            original=json.loads((ROOT/'artifacts/NCM-175/update_060000/validation400.json').read_text())
            if any([r['baseline_text'] for r in rows]!=original['outputs'][c] for c,rows in routes.items()):
                raise ValueError('Complete original12 anchor outputs differ')
        return routes,maps

    def metrics(panel,prefix,*,expected_rows):
        row=original_panel_metrics(panel,prefix,expected_rows=expected_rows)
        if prefix=='validation400':
            from brainncm.strict_content_words import strict_content_overlap_metrics
            from brainncm.frozen_text_metrics import aggregate,row_metrics
            mapping=json.loads((ROOT/'artifacts/NCM-172/result.json').read_text())['map']
            texts=[panel['outputs']['matched'][i] for i in mapping]
            s=strict_content_overlap_metrics(texts,panel['targets'])
            wm=aggregate([row_metrics(g,t) for g,t in zip(texts,panel['targets'])],list(range(400)))
            row.update({prefix+'/f1_content_duration_matched':s['f1'],
                prefix+'/f1_content_uplift_vs_duration_matched':panel['strict_f1']['matched']-s['f1'],
                prefix+'/rows_hit_duration_matched':wm['rows_hit'],
                prefix+'/words_hit_duration_matched':wm['words_hit'],
                prefix+'/margin_vs_all_registered_controls':panel['strict_f1']['matched']-max(s['f1'],*(v for k,v in panel['strict_f1'].items() if k!='matched')),
                prefix+'/wer_duration_matched':wm['wer'],
                prefix+'/wer_reduction_vs_duration_matched':wm['wer']-row[prefix+'/wer']})
        return row

    ns.update(build_pools=build,route_pools=route,validate=validate,panel_metrics=metrics)
    oldargv=sys.argv;sys.argv=[str(Path(__file__)),'--update','60000']
    try:ns['main']()
    finally:sys.argv=oldargv


if __name__=='__main__':main()
