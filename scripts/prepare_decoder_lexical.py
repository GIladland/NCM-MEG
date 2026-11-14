#!/usr/bin/env python3
"""Create an isolated trainer and the eight fixed decoder-word registrations."""
import copy
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REMOTE=Path('/data/engs-pnpl/glandau/BrainNCM')


def build_trainer():
    source=(ROOT/'scripts/train_content_word_auxiliary.py').read_text()
    def replace(old,new):
        nonlocal source
        if source.count(old)!=1:raise ValueError('template drift: '+old[:90])
        source=source.replace(old,new)
    replace('from validate_content_word_auxiliary import validate',
            'from validate_decoder_lexical import validate\nfrom brainncm.decoder_word_supervision import DecoderWordHead, forward_decoder_words, audit_word_route')
    replace('    for q in net.parameters(): q.requires_grad_(True)',
            '    frozen_ncm = bool(m["objective"]["freeze_ncm"])\n    for q in net.parameters(): q.requires_grad_(not frozen_ncm)')
    replace('    content_head = ContentWordHead(len(vocabulary)).to(device)',
            '    if int(net.config.n_embd) != m["objective"]["head_width"]: raise ValueError("decoder width changed")\n    content_head = DecoderWordHead(len(vocabulary), width=int(net.config.n_embd)).to(device)')
    replace('    counts = {k: sum(q.numel() for q in v if q.requires_grad) for k,v in groups.items()}',
            '    if frozen_ncm: groups.pop("ncm")\n    counts = {k: sum(q.numel() for q in v if q.requires_grad) for k,v in groups.items()}')
    replace('        {"params": groups["ncm"], "lr": float(m["optimizer"]["ncm_learning_rate"])},',
            '        *([{ "params": groups["ncm"], "lr": float(m["optimizer"]["ncm_learning_rate"]) }] if not frozen_ncm else []),')
    replace('"content_word_auxiliary_weight":.20, "schema":m["wandb"]["schema"]',
            '"objective":m["objective"], "schema":m["wandb"]["schema"]')
    replace('prefix,mask=bridge(condition(predicted,train_domain_ids[positions]),dropout_mask=drop); logits=forward_with_soft_prefix(net,ncm_inputs,prefix,mask)',
            'prefix,mask=bridge(condition(predicted,train_domain_ids[positions]),dropout_mask=drop); logits,word_features=forward_decoder_words(net,ncm_inputs,prefix,mask,forward_with_soft_prefix)')
    replace('            lexical = balanced_presence_loss(content_head(prefix), content_targets[positions].to(device), ~drop)',
            '''            lexical = balanced_presence_loss(content_head(word_features), content_targets[positions].to(device), ~drop)
            if first_norms is None:
                route = audit_word_route(net,ncm_inputs,prefix,mask,content_head,
                    content_targets[positions].to(device),~drop,groups,forward_with_soft_prefix,balanced_presence_loss)
                route.update(manifest_sha256=manifest_hash,frozen_ncm=frozen_ncm)
                atomic_json(a.output_dir/"word_route_audit.json",route)''')
    replace('    summary={"experiment_id":m["experiment_id"],',
            '''    frozen_unchanged = None
    if frozen_ncm:
        frozen_unchanged = all(torch.equal(value.detach().cpu(),states["ncm"][key]) for key,value in net.state_dict().items())
        if not frozen_unchanged: raise ValueError("frozen NCM weights changed")
    summary={"frozen_ncm_weights_unchanged":frozen_unchanged,"experiment_id":m["experiment_id"],''')
    source=source.replace('-content-word-','-decoder-word-')
    return source.replace('Registered Sherlock-only content-word auxiliary arm;',
                          'Registered decoder-connected word-supervision pair;')


def build_files():
    files={'scripts/train_decoder_lexical.py':build_trainer()}
    source_names=['scripts/train_decoder_lexical.py','scripts/validate_decoder_lexical.py',
        'scripts/prepare_decoder_lexical.py','scripts/run_decoder_lexical_stage.py',
        'scripts/decoder_lexical_pacing.py','submit-jobs/decoder_lexical.sbatch',
        'brainncm/decoder_word_supervision.py','experiment-manifests/decoder_lexical_v1.contract.md']
    for number in range(142,150):
        phase=(number-142)%4;frozen=number>=146
        base=json.loads((ROOT/f'experiment-manifests/NCM-{121+phase}.json').read_text());m=copy.deepcopy(base)
        eid=f'NCM-{number}';run='ncm149-frozen-decoder-word-supervision-s82' if frozen else 'ncm145-decoder-word-supervision-s82'
        m.update(experiment_id=eid,campaign='decoder_lexical_v1',registration_date='2026-11-02',status='REGISTERED_NOT_SUBMITTED',
            stage=base['stage'].replace('-content-word-','-decoder-word-'),artifact_root=str(REMOTE/'artifacts'/eid),
            question='Does lexical supervision at target-free NCM generation queries recover content, and does freezing NCM preserve generalization?',
            principal_change='Freeze NCM weights in the otherwise identical decoder-query lexical recipe.' if frozen else 'Move word supervision from pre-NCM prefix features to target-free decoder level0 query hidden features.',
            baseline='NCM-145 matched trainable-NCM decoder-word arm.' if frozen else 'NCM-124 pre-NCM word auxiliary arm; fixed direct44 secondary.',
            user_authorization='2026-11-02 user requests deciding and running next experiments toward strict matches and non-collapse.',
            objective={'kind':'strict_words_at_target_free_NCM_queries','weight':.20,'head_width':768,'head_seed':10082,
                'minimum_document_frequency':2,'dropped_rows':'excluded','feature_pool':'mean_first4_query_hidden_after_final_layernorm',
                'freeze_ncm':frozen,'train_mode_dropout':'same_as_direct_in_both_arms','label_invariance_tolerance':1e-6},
            initialization={'conformer':'fresh seed82','bridge_ncm_vq':'fixed NCM-034 epoch20; independent restart per stage',
                            'auxiliary_head':'private CPU generator10082, width768; no global RNG consumption'},
            trainable_parameters=['fresh conformer','NCM-034 ADASoftPrefix bridge']+
                ([] if frozen else ['NCM-034 next-concept transformer'])+['training-only768-to-vocabulary decoder-query word head'],
            frozen_parameters=base['frozen_parameters']+(['all NCM-034 next-concept transformer parameters'] if frozen else []),
            runtime_sources={'trainer':'scripts/train_decoder_lexical.py','validator':'scripts/validate_decoder_lexical.py'},
            scheduling={'submitted':False,'qos':'standard','requested_wall_times':{'smoke':'00:45:00','capacity4':'12:00:00','capacity32':'12:00:00','full_segment':'06:00:00'}},
            formal_stage3_pass=False)
        for relative in source_names:
            content=files.get(relative,(ROOT/relative).read_text() if (ROOT/relative).exists() else '')
            if not content:raise ValueError('missing source '+relative)
            m['parents']['decoder_'+relative.replace('/','_')]={'path':str(REMOTE/relative),
                'sha256':hashlib.sha256(content.encode()).hexdigest(),'required_now':True}
        previous='NCM-046' if phase==0 else f'NCM-{number-1}'
        marker=['READY.json','SMOKE_PASSED.json','PASSED_FITTED.json','PASSED_FITTED.json'][phase]
        required=['PASSED','SMOKE_PASSED','PASSED_FITTED','PASSED_FITTED'][phase]
        m['runtime_prerequisite']={'experiment_id':previous,'marker':str(REMOTE/'artifacts'/previous/marker),'allowed_status':[required]}
        m['prerequisites']={'previous_stage':copy.deepcopy(m['runtime_prerequisite'])}
        m['scheduler_segments']['max_campaign_gpus']=4
        m['wandb'].update(run_id=run,experiment_key=run,
            run_name='Sherlock | decoder-word supervision | frozen NCM | seed82' if frozen else 'Sherlock | decoder-word supervision | trainable NCM | seed82')
        files[f'experiment-manifests/{eid}.json']=json.dumps(m,indent=2,sort_keys=True)+'\n'
    return files


if __name__=='__main__':
    print('*** Begin Patch')
    for relative,content in build_files().items():
        if (ROOT/relative).exists():raise FileExistsError(relative)
        print('*** Add File: '+relative);print('\n'.join('+'+line for line in content.splitlines()))
    print('*** End Patch')
