"""Frozen route-by-level interventions using only MEG-derived prefixes/codes."""
import hashlib
import inspect
import json
from functools import lru_cache
from pathlib import Path
import torch
from .soft_prefix import generate_with_soft_prefix
from .principled_runtime import LEVELS


def route_prefix(matched, donor, route):
    if matched.shape != donor.shape or matched.ndim != 3 or matched.shape[1:] != (512,384):
        raise ValueError('Expected paired O768 prefixes')
    if route not in {'semantic','temporal','joint'}:raise ValueError('Unknown route')
    result=matched.clone()
    if route in {'semantic','joint'}:result[:,:16]=donor[:,:16]
    if route in {'temporal','joint'}:result[:,16:24]=donor[:,16:24]
    return result


def prefix_schedule(matched, changed, level=None):
    if level is not None and (type(level) is not int or not 0<=level<9):raise ValueError('Invalid level')
    return [changed if level is None or k==level else matched for k in range(9)]


@lru_cache(maxsize=1)
def kernel():
    """Adapt the unchanged native generator at exact sites; never teacher forcing."""
    source=inspect.getsource(generate_with_soft_prefix)
    changes=[('def generate_with_soft_prefix(', 'def scheduled_generate(',1),
      ('    prefix_z: torch.Tensor,','    level_prefixes: list[torch.Tensor],',1),
      ('    if not net.query_level0:', "    if len(level_prefixes)!=9 or any(p.shape!=level_prefixes[0].shape for p in level_prefixes):\n        raise ValueError('Exactly nine same-shaped level prefixes required')\n    prefix_z=level_prefixes[0]\n    recorded_logits=[]\n    if not net.query_level0:",1),
      ('    idx_next = net.lm_heads[0](h[:, net.prefix_len :, :]).argmax(dim=-1)', '    logits=net.lm_heads[0](h[:, net.prefix_len :, :])\n    recorded_logits.append(logits.float())\n    idx_next=logits.argmax(dim=-1)',1),
      ('        logits = net._decode_level_logits(', '        prefix_emb=net.transformer.wte(level_prefixes[head_idx])\n        if not net.use_rope:\n            prefix_emb=prefix_emb+net.wpe(net.wp_prefix)\n        logits = net._decode_level_logits(',1),
      ('        idx_next = logits.argmax(dim=-1)', '        recorded_logits.append(logits.float())\n        idx_next = logits.argmax(dim=-1)',1),
      ('    return torch.cat(generated, dim=1)','    return torch.cat(generated, dim=1), recorded_logits',1)]
    for before,after,count in changes:
        if source.count(before)!=count:raise ValueError('Native generation source drift: '+before)
        source=source.replace(before,after)
    ns=dict(inspect.unwrap(generate_with_soft_prefix).__globals__);exec(compile(source,'<frozen-level-prefix-generator>','exec'),ns)
    return ns['scheduled_generate'],hashlib.sha256(source.encode()).hexdigest()


def save(path,v):
    path=Path(path);tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(path)


@torch.inference_mode()
def technical_replay(models,prediction,mapping,out):
    """Training-only full32 native equivalence, routing, and frozen-prefix invariants."""
    fn,source_sha=kernel();allprefix,mask=models.bridge(prediction)
    assert torch.equal(mask,models.bridge(prediction[mapping])[1])
    records=[]
    for start in range(0,len(prediction),8):
        p=allprefix[start:start+8];pm=mask[start:start+8];donor=allprefix[mapping][start:start+8]
        native=generate_with_soft_prefix(models.decoder,p,pm)
        codes,logits=fn(models.decoder,prefix_schedule(p,p),pm)
        assert torch.equal(codes,native) and [v.shape[1] for v in logits]==list(LEVELS)
        # Choosing the same prefix at a nominated level must be an exact no-op.
        for level in [0,4,8]:
            replay,_=fn(models.decoder,prefix_schedule(p,p,level),pm);assert torch.equal(replay,native)
        joint=route_prefix(p,donor,'joint')
        assert torch.equal(joint,donor)
        shifted,_=fn(models.decoder,prefix_schedule(p,joint),pm)
        assert torch.equal(shifted,generate_with_soft_prefix(models.decoder,donor,pm))
        # An intervention at the last level cannot alter an earlier generated code.
        late,_=fn(models.decoder,prefix_schedule(p,joint,8),pm)
        assert torch.equal(late[:,:152],native[:,:152])
        records.append({'start':start,'rows':len(p),'native_codes_exact':True,'same_prefix_noop_exact':True,'joint_donor_exact':True,'future_cannot_change_past':True})
    save(Path(out)/'TRAIN_ROUTE_REPLAY_PASSED.json',{'status':'PASSED','training_rows':len(prediction),'kernel_sha256':source_sha,'checks':records,'teacher_inputs':False})


@torch.inference_mode()
def run_interventions(models,prediction,archived,out,manifest_sha):
    """Change one prefix route at one generation level; let later codes respond."""
    from train_capacity import decode_codes
    from train_contrastive_code_corruption import score_outputs
    from .soft_prefix import forward_with_soft_prefix
    from .refinement_trace import decode_refinements
    fn,source_sha=kernel();out=Path(out)
    pred=prediction.to(models.device);prefix,mask=models.bridge(pred)
    mapping=archived['control_maps']['shuffled'];donor=prefix[mapping]
    # Prefix routes, not independent encoders: O768 shares its MEG backbone.
    changed={r:route_prefix(prefix,donor,r) for r in ['semantic','temporal','joint']}
    results=[]
    def metrics(logits,other):
        if not torch.isfinite(logits).all() or not torch.isfinite(other).all():raise FloatingPointError('Nonfinite interventional logits')
        logp=logits.log_softmax(-1);logq=other.log_softmax(-1);ids=logits.argmax(-1)
        return {'KL_matched_to_intervention':(logp.exp()*(logp-logq)).sum(-1).mean(-1).cpu().tolist(),
          'matched_chosen_code_logprob_drop':(logp.gather(-1,ids[...,None])-logq.gather(-1,ids[...,None])).squeeze(-1).mean(-1).cpu().tolist(),
          'direct_code_flip_fraction':(ids!=other.argmax(-1)).float().mean(-1).cpu().tolist()}
    # Full-route and one-level interventions are all prespecified; no output selection.
    specs=[(r,None) for r in ['semantic','temporal']]+[(r,k) for r in ['semantic','temporal','joint'] for k in range(9)]
    for route,level in specs:
        name=route+('_all_levels' if level is None else f'_level_{level+1:02d}')
        path=out/(name+'.json')
        if path.exists():
            previous=json.loads(path.read_text())
            if previous['manifest_sha256']!=manifest_sha:raise ValueError('Foreign intervention shard')
            results.append(previous['summary']);continue
        codes_all=[];texts=[];rows=[];partial=[[] for _ in LEVELS] if level is None else None
        for start in range(0,len(pred),8):
            stop=start+8;p=prefix[start:stop];pm=mask[start:stop]
            baseline,logits=fn(models.decoder,prefix_schedule(p,p),pm)
            codes,other=fn(models.decoder,prefix_schedule(p,changed[route][start:stop],level),pm)
            if level is not None:
                width=sum(LEVELS[:level]);assert torch.equal(codes[:,:width],baseline[:,:width])
                direct=metrics(logits[level],other[level])
            else:direct={}
            current=decode_codes(models.tk,codes);texts.extend(current);codes_all.extend(codes.cpu().tolist())
            if partial is not None:
                refinements=decode_refinements(models.tk,codes)
                assert refinements[-1]==current
                for k,v in enumerate(refinements):partial[k].extend(v)
            for i in range(len(codes)):
                rows.append({'row':start+i,'changed_code_fraction':float((codes[i]!=baseline[i]).float().mean()),
                  'changed_code_fraction_by_level':[float(v.float().mean()) for v in (codes[i]!=baseline[i]).split(LEVELS)],
                  **{key:value[i] for key,value in direct.items()}})
        outputs={**archived['outputs'],'matched':texts}
        panel=score_outputs(outputs,archived['targets'],archived['groups'])
        original=archived['outputs']['matched']
        summary={'condition':name,'route':route,'intervened_level':None if level is None else level+1,
          'rows_changed_text':sum(a!=b for a,b in zip(texts,original)),
          'changed_code_fraction':sum(r['changed_code_fraction'] for r in rows)/len(rows),
          'content_F1':panel['strict_f1']['matched'],'content_change_from_matched':panel['strict_f1']['matched']-archived['strict_f1']['matched'],
          'all_word_F1':panel['secondary_metrics']['matched']['all_word_macro_f1'],
          'all_word_change_from_matched':panel['secondary_metrics']['matched']['all_word_macro_f1']-archived['secondary_metrics']['matched']['all_word_macro_f1']}
        for key in ['KL_matched_to_intervention','matched_chosen_code_logprob_drop','direct_code_flip_fraction']:
            if key in rows[0]:summary[key]=sum(r[key] for r in rows)/len(rows)
        value={'manifest_sha256':manifest_sha,'kernel_sha256':source_sha,'summary':summary,'row_diagnostics':rows,
          'generated_codes':codes_all,'panel':panel,'cumulative_partial_outputs':partial,
          'control_note':'Matched is the intervention output; all original archived controls preserved. Change from original matched is the intervention effect, not a new primary endpoint.'}
        save(path,value);results.append(summary);print('INTERVENTION_COMPLETE',json.dumps(summary),flush=True)
    # Teacher labels are constructed ONLY AFTER every free-generation intervention.
    # Separate eval loss route; labels never enter kernel or any generation API.
    teachers=models.labels(archived['targets'])
    from train_validation_pilot import inputs_from_codes
    losses={}
    for name,p in {'matched':prefix,**changed}.items():
        allrows=[]
        for start in range(0,len(pred),8):
            labels=teachers[start:start+8].to(models.device)
            inputs,_=inputs_from_codes(models.vq,labels,models.decoder)
            logits=forward_with_soft_prefix(models.decoder,inputs,p[start:start+8],mask[start:start+8])
            nll,_=models.nll(logits,labels);allrows.extend(nll.cpu().tolist())
        x=torch.tensor(allrows);losses[name]={'level_CE':x.mean(0).tolist(),'all200_position_CE':float((x*torch.tensor(LEVELS)/200).sum(1).mean()),'per_row_level_CE':allrows}
    save(out/'route_teacher_losses.json',{'mode':'eval/inference float32; teacher labels scorer-only, after all generation','epoch':38,'update':52706,'mask':'all200 valid code positions; identical512-prefix padding with24 active tokens','reduction':'mean per level per row, then equal-row mean; global CE code-count weighted','losses':losses,
      'control_minus_matched_level_CE':{k:[a-b for a,b in zip(v['level_CE'],losses['matched']['level_CE'])] for k,v in losses.items() if k!='matched'}})
    save(out/'interventions.json',{'status':'COMPLETED_FROZEN_ROUTE_LEVEL_INTERVENTIONS','manifest_sha256':manifest_sha,'summaries':results,'total_conditions':len(specs),
      'limits':'Effects of perturbing prefix routes in this frozen model, not independent semantic/temporal neural information. Single-level effects include downstream regeneration and need not add to the all-level effect. No protected access or optimization.'})
