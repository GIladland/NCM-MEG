#!/usr/bin/env python3
"""NCM183/184/185: training-IDF lexical selection crossed with20 coarse candidates."""
import argparse,copy,functools,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from overnight_coarse_branch import sha,validate_pair
PAIR=ROOT/'artifacts/lexical_variety_v1'

@functools.lru_cache(maxsize=1)
def baseline():
    return validate_pair(ROOT/'experiment-manifests/NCM-137.json',update=60000)

def validate(path,*,update):
    if update!=60000:raise ValueError('Fixed checkpoint differs')
    base=baseline();m=json.loads(Path(path).read_text());eid=m['experiment_id']
    contract=json.loads((ROOT/'experiment-manifests/lexical_variety_v1.contract.json').read_text())
    if eid not in contract['arms'] or m['campaign']!='lexical_variety_v1':raise ValueError('Wrong variety arm')
    for rel,h in {**m['sources'],**m['fixed_inputs']}.items():
        if sha(ROOT/rel)!=h:raise ValueError('Registered source/input changed: '+rel)
    for key in ['data','parents','controls','parent_snapshot','development_reference']:
        if m[key]!=base[key]:raise ValueError('Baseline operand changed: '+key)
    if m['intervention']!=contract['arms'][eid] or m['trainable_parameters'] or m['optimizer']['optimizer_updates'] or m['final_test_opened']:
        raise ValueError('Intervention/frozen/test boundary differs')
    w=m['wandb'];run=eid.lower().replace('-','')+'-'+m['intervention']['run_suffix']+'-s82'
    for key,value in base['wandb'].items():
        if key not in ['run_id','experiment_key','run_name'] and w.get(key)!=value:raise ValueError('W&B frozen schema differs')
    if w['run_id']!=run or w['experiment_key']!=run:raise ValueError('One-entry identity differs')
    return m

def main():
    p=argparse.ArgumentParser();p.add_argument('--preflight-only',action='store_true');p.add_argument('--resume-infra-only',type=int);a=p.parse_args()
    if a.resume_infra_only:
        raw=subprocess.check_output(['sacct','--clusters=htc','-n','-X','-P','-j',str(a.resume_infra_only),'--format=JobIDRaw,State'],text=True)
        states=[v.split('|')[1].split()[0].rstrip('+') for v in raw.splitlines() if v.startswith(str(a.resume_infra_only)+'|')]
        if len(states)!=1:raise ValueError('Previous attempt state ambiguous')
        if states[0] not in {'TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL'}:
            print(json.dumps({'status':'RETRY_SKIPPED','previous_state':states[0]}));return
    for n in [183,184,185]:validate(ROOT/f'experiment-manifests/NCM-{n}.json',update=60000)
    if a.preflight_only:print('VALID NCM183/184/185');return
    source_path=ROOT/'scripts/evaluate_meg_lexical_rerank.py';source=source_path.read_text()
    replacements={"paired = seal_path.parent/'paired_decoding'; paired.mkdir(exist_ok=True)":"paired = ROOT/'artifacts/lexical_variety_v1'; paired.mkdir(exist_ok=True)",
                  'for i in [136,137]':'for i in [183,184,185]',
                  "zip(manifests,['control','lexical'])":"zip(manifests,['idf12','expanded','idf20'])",
                  '    train_prediction = predict_dataset(conformer,train,device,16,4)':'    prepare_weights(train.sentences,vocabulary,manifests[0])\n    train_prediction = predict_dataset(conformer,train,device,16,4)'}
    for old,new in replacements.items():
        if source.count(old)!=(2 if old=='for i in [136,137]' else 1):raise ValueError('Original runtime site changed: '+old)
        source=source.replace(old,new)
    ns={'__name__':'registered_lexical_variety_runtime','__file__':str(Path(__file__).resolve())};exec(compile(source,str(source_path),'exec'),ns)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from brainncm.coarse_code_branching import BRANCHES,generate_coarse_branch,rank_pool
    from brainncm.lexical_variety import EXTRA_BRANCHES,generate_extended_coarse,rank_weighted_pool,training_idf
    from brainncm.soft_prefix_cfg import generate_with_soft_prefix_cfg
    original_build=ns['build_pools'];original_metrics=ns['panel_metrics'];idf=None;old_cache=None;identity_checked=False

    def prepare_weights(sentences,vocabulary,manifest):
        nonlocal idf
        if len(sentences)!=11315:raise ValueError('Training population changed')
        idf=training_idf(sentences,vocabulary)
        record={**idf,'vocabulary':vocabulary,'vocabulary_sha256':sha(Path(manifest['data']['vocabulary_path'])),
                'train_indices_sha256':manifest['parents']['raw_train_indices']['sha256'],
                'validation_used':False,'test_used':False,'audit182_used':False}
        ns['atomic_json'](PAIR/'training_idf.json',record)
        if json.loads((PAIR/'training_idf.json').read_text())!=record:raise ValueError('Training weights save/reload differs')

    @torch.no_grad()
    def build(net,tk,bridge,head,predictions,mean_logits,vocabulary,*,force_null=False,cached=None):
        nonlocal identity_checked
        records=[];device=next(net.parameters()).device
        for start in range(0,len(predictions),16):
            values=predictions[start:start+16].to(device);prefix,mask=bridge(values,force_null=force_null);null,null_mask=bridge(values,force_null=True)
            evidence=(head(prefix)-mean_logits).cpu().tolist()
            def likelihood(codes):
                inputs,generated_labels=ns['inputs_from_codes'](tk.vqvae,codes,net)
                logits=ns['forward_with_soft_prefix'](net,inputs,prefix,mask)
                loss=F.cross_entropy(logits.flatten(0,1),generated_labels.flatten(),reduction='none')
                return (-loss.view(len(values),-1).mean(1)).cpu().tolist()
            if not identity_checked:
                zero=generate_extended_coarse(net,prefix,mask,null,null_mask,position=0,rank=0)
                if not torch.equal(zero,generate_with_soft_prefix_cfg(net,prefix,mask,null,null_mask,guidance_scale=1.)):raise ValueError('Rank0 changes original generator')
                for position,rank in BRANCHES:
                    old=generate_coarse_branch(net,prefix,mask,null,null_mask,position=position,rank=rank)
                    new=generate_extended_coarse(net,prefix,mask,null,null_mask,position=position,rank=rank)
                    if not torch.equal(old,new):raise ValueError('Original rank2/3 branch changed')
                identity_checked=True
            if cached is None:
                anchors=original_build(net,tk,bridge,head,values,mean_logits,vocabulary,force_null=force_null)
                for position,rank in BRANCHES:
                    codes=generate_coarse_branch(net,prefix,mask,null,null_mask,position=position,rank=rank);texts=ns['decode_codes'](tk,codes);logps=likelihood(codes)
                    for i,row in enumerate(anchors):row['candidates'].append({'text':texts[i],'code_mean_logp':logps[i],'generated_codes':codes[i].cpu().tolist(),'proposal':{'coarse_position':position,'alternative_rank':rank,'later_cfg':1.}})
            else:
                anchors=copy.deepcopy(cached[start:start+len(values)])
                for j in range(12):
                    codes=torch.tensor([r['candidates'][j]['generated_codes'] for r in anchors],device=device,dtype=torch.long)
                    fresh=likelihood(codes)
                    if max(abs(v-r['candidates'][j]['code_mean_logp']) for v,r in zip(fresh,anchors))>1e-4:raise ValueError('Cached conditional score drift exceeds1e-4')
            additions=[]
            for position,rank in EXTRA_BRANCHES:
                codes=generate_extended_coarse(net,prefix,mask,null,null_mask,position=position,rank=rank)
                additions.append((ns['decode_codes'](tk,codes),likelihood(codes),codes.cpu().tolist(),{'coarse_position':position,'alternative_rank':rank,'later_cfg':1.}))
            for i,anchor in enumerate(anchors):
                cs=anchor['candidates'];texts=[c['text'] for c in cs];logps=[c['code_mean_logp'] for c in cs];proposals=[c.get('proposal',{'anchor_cfg':c.get('cfg_scale')}) for c in cs]
                base=rank_pool(texts,logps,evidence[i],vocabulary,proposals)
                uniform=rank_weighted_pool(texts,logps,evidence[i],vocabulary,proposals,[1.]*len(vocabulary))
                if uniform['lexical_index']!=base['lexical_index'] or any(a['lexical_score']!=b['lexical_score'] for a,b in zip(uniform['candidates'],base['candidates'])):raise ValueError('Uniform weights change original ranking')
                if cached is not None and base['lexical_text']!=anchor['lexical_text']:raise ValueError('Original12 anchor changed')
                weighted12=rank_weighted_pool(texts,logps,evidence[i],vocabulary,proposals,idf['weights'])
                first=cs[0]['generated_codes'][:4]
                for ts,ls,codes,proposal in additions:
                    if [j for j,(a,b) in enumerate(zip(codes[i][:4],first)) if a!=b]!=[proposal['coarse_position']]:raise ValueError('New branch changed unintended first-level positions')
                    texts.append(ts[i]);logps.append(ls[i]);proposals.append(proposal)
                expanded=rank_pool(texts,logps,evidence[i],vocabulary,proposals)
                weighted20=rank_weighted_pool(texts,logps,evidence[i],vocabulary,proposals,idf['weights'])
                for j,c in enumerate(expanded['candidates']):
                    c['generated_codes']=cs[j]['generated_codes'] if j<12 else additions[j-12][2][i]
                    c['lexical_idf_mean_delta']=weighted20['candidates'][j]['lexical_idf_mean_delta'];c['idf_score']=weighted20['candidates'][j]['lexical_score']
                records.append({'candidates':expanded['candidates'],'baseline_text':base['lexical_text'],'baseline_index':base['lexical_index'],
                    'idf12_text':weighted12['lexical_text'],'idf12_index':weighted12['lexical_index'],
                    'expanded_text':expanded['lexical_text'],'expanded_index':expanded['lexical_index'],
                    'idf20_text':weighted20['lexical_text'],'idf20_index':weighted20['lexical_index'],
                    'code12_text':base['control_text'],'code20_text':expanded['control_text']})
            print(json.dumps({'pool_rows':len(predictions),'completed':start+len(values),'candidates':20,'cached':cached is not None,'null':force_null}),flush=True)
        return records

    def route(net,tk,bridge,head,predictions,mean_prediction,mean_logits,vocabulary,groups):
        nonlocal old_cache
        held=len(predictions)==400
        if len(predictions) not in (32,400) or idf is None:raise ValueError('Wrong population or absent training weights')
        if held:
            gate=json.loads((PAIR/'TRAIN_ONLY_REPLAY_PASSED.json').read_text())
            if not gate['all_condition_reload_identical']:raise ValueError('Replay gate missing')
            if old_cache is None:old_cache=json.loads((ROOT/'artifacts/coarse_branch_night_v1/candidate_pools.json').read_text())
        circular,shuffled,mode=ns['derangements'](np.asarray(groups,dtype=str),82)
        maps={'circular_index':circular.tolist(),'shuffled_index':shuffled.tolist(),'permutation_mode':mode}
        if held and maps!=old_cache['maps']:raise ValueError('Original control maps changed')
        routes={}
        for c,preds,null in [('matched',predictions,False),('absent',predictions,True),('mean_prediction',mean_prediction.expand_as(predictions),False)]:
            routes[c]=build(net,tk,bridge,head,preds,mean_logits,vocabulary,force_null=null,cached=old_cache['routes'][c] if held else None)
        routes['circular']=[routes['matched'][int(i)] for i in circular];routes['shuffled']=[routes['matched'][int(i)] for i in shuffled]
        if any(r['idf12_text']!=r['code12_text'] or r['idf20_text']!=r['code20_text'] for r in routes['mean_prediction']):raise ValueError('Mean condition has nonzero weighted lexical evidence')
        if held:
            old=json.loads((ROOT/'artifacts/NCM-175/update_060000/validation400.json').read_text())
            if any([r['baseline_text'] for r in rs]!=old['outputs'][c] for c,rs in routes.items()):raise ValueError('Original12 held anchors changed')
        return routes,maps

    def metrics(panel,prefix,*,expected_rows):
        row=original_metrics(panel,prefix,expected_rows=expected_rows)
        if prefix=='validation400':
            from brainncm.frozen_text_metrics import row_metrics,aggregate
            mapping=json.loads((ROOT/'artifacts/NCM-172/result.json').read_text())['map'];texts=[panel['outputs']['matched'][j] for j in mapping]
            s=aggregate([row_metrics(g,r) for g,r in zip(texts,panel['targets'])],list(range(400)))
            row.update({prefix+'/f1_content_duration_matched':s['f1_content'],prefix+'/rows_hit_duration_matched':s['rows_hit'],prefix+'/words_hit_duration_matched':s['words_hit'],
                prefix+'/f1_content_uplift_vs_duration_matched':panel['strict_f1']['matched']-s['f1_content'],prefix+'/margin_vs_all_registered_controls':panel['strict_f1']['matched']-max(s['f1_content'],*(v for c,v in panel['strict_f1'].items() if c!='matched')),
                prefix+'/wer_duration_matched':s['wer'],prefix+'/wer_reduction_vs_duration_matched':s['wer']-row[prefix+'/wer']})
        return row
    ns.update(validate=validate,prepare_weights=prepare_weights,route_pools=route,panel_metrics=metrics)
    oldargv=sys.argv;sys.argv=[str(Path(__file__)),'--update','60000']
    try:ns['main']()
    finally:sys.argv=oldargv

if __name__=='__main__':main()
