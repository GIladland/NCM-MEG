"""Swap individual 66k token groups between equal-length Sherlock8 crops."""
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

import evaluate_t5_held_recordings_20261215 as prior
from brainncm.ada8_t5seq12_temp16_20261205 import Models
from brainncm.content_words_relational_v2 import content_tokens
from brainncm.ncm_t5_failure_metrics_20261203 import words
from brainncm.soft_prefix import generate_with_soft_prefix
from evaluate_scaling_shortspan_holdout_20261215 import ASSET, OUT as DECODE_OUT, summarize
from run_66k_held_contributions_20261215 import encode, swap, ROUTES
from train_capacity import decode_codes

OUT=prior.ROOT/'campaign-status/sh8_exact_duration_contributions_20261215'
GROUP='0:6:Sherlock8:1'


def donor_map(lengths, indices, seed):
    groups=defaultdict(list)
    for i in indices:groups[lengths[i]].append(i)
    rng=np.random.default_rng(seed)
    mapping={}
    for length,group in sorted(groups.items()):
        if len(group)<2:continue
        cycle=rng.permutation(group).tolist()
        mapping.update(zip(cycle,cycle[1:]+cycle[:1]))
    prior.require(set(mapping)==set(mapping.values()) and all(
        i!=j and lengths[i]==lengths[j] for i,j in mapping.items()),'Exact-length assignment differs')
    return mapping


def classify(references,native,shuffled,duration,intervened,tokenize):
    result=Counter()
    per_word=defaultdict(Counter)
    for ref,base,a,b,new in zip(references,native,shuffled,duration,intervened):
        target=Counter(tokenize(ref))
        matched=target & Counter(tokenize(base))
        controls=(target & Counter(tokenize(a))) | (target & Counter(tokenize(b)))
        changed=target & Counter(tokenize(new))
        matched_only=matched-controls
        shared=matched & controls
        for key,baseline in [('matched_only',matched_only),('shared_with_control',shared)]:
            retained=baseline & changed
            lost=baseline-retained
            result[key+'_tokens']+=baseline.total()
            result[key+'_retained']+=retained.total()
            result[key+'_lost']+=lost.total()
            for w in baseline:
                per_word[w][key+'_tokens']+=baseline[w]
                per_word[w][key+'_lost']+=lost[w]
        gained=changed-matched
        result['new_correct_tokens']+=gained.total()
        for w,n in gained.items():per_word[w]['new_correct_tokens']+=n
    return {'counts':dict(result),'per_word':dict(per_word)}


def progress(name,**values):
    prior.write(OUT/'progress.json',{'phase':name,**values})
    print(name,values,flush=True)


@torch.inference_mode()
def main():
    lock=prior.read(Path(sys.argv[1]),sys.argv[2])
    prior.require(prior.sha(Path(__file__))==lock['worker_sha256'],'Worker changed')
    prior.require(os.environ.get('SLURM_JOB_ID') and not torch.cuda.is_available(),'Expected CPU job')
    os.umask(0o077)
    OUT.mkdir(exist_ok=False)
    receipt=prior.read(ASSET/'preparation_receipt.json',lock['preparation_receipt_sha256'])
    source=prior.read(DECODE_OUT/'private_panel.json',lock['panel_sha256'])
    for name in ('signals.json','shortspans.jsonl.gz'):
        prior.require(prior.sha(ASSET/name)==receipt['file_sha256'][name],'Panel input changed')
    signal=prior.read(ASSET/'signals.json')
    with gzip.open(ASSET/'shortspans.jsonl.gz','rt') as stream:
        rows=[json.loads(line) for line in stream]
    prior.require([r['exact_text'] for r in rows]==source['targets']
                  and [r['group'] for r in rows]==source['groups'],'Archived order changed')
    prior.require(len(rows)==len(signal['rows']) and all(
        all(a[k]==b[k] for k in ('group','h5','start_sample','end_sample'))
        for a,b in zip(rows,signal['rows'])),'Frozen crop identity changed')
    indices=[i for i,r in enumerate(rows) if r['group']==GROUP]
    lens=[r['end_sample']-r['start_sample'] for r in rows]
    donors=donor_map(lens,indices,lock['donor_seed'])
    selected=sorted(donors)
    prior.require(len(indices)==1220 and len(selected)==1017,'Exact-length cohort changed')
    positions={i:j for j,i in enumerate(selected)}
    donor=[positions[donors[i]] for i in selected]

    manifest,checkpoint,_=prior.bind(lock['checkpoint'])
    asset=Path(manifest['data_root'])
    ready=prior.read(asset/'READY.json',manifest['asset_ready_sha256'])
    train=prior.read(asset/'train/signals.json',ready['files']['train/signals.json'])
    prior.require(all(signal[k]==train[k] for k in
        ('channel_means','channel_stds','sample_frequency','padded_samples')),'Training normalizer changed')
    torch.set_num_threads(4)
    prior.configure();prior.set_seed(lock['checkpoint']['seed'])
    vocab=prior.read(asset/'vocabulary.json',ready['files']['vocabulary.json'])['words']
    model=Models(manifest['family'],lock['checkpoint']['seed'],prior.ROOT,vocab,torch.device('cpu'))
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)['models']
    prior.require(prior.model_hash(state)==lock['checkpoint']['model_state_sha256'],'Model weights changed')
    prior.load_model_state_exact(model,state)
    del state
    for module in model.modules+[model.vq]:module.eval().requires_grad_(False)

    progress('ENCODING_EXACT_LENGTH_CROPS',rows=len(selected))
    prefixes,masks=encode(model,ASSET/'signals.json',selected)
    prior.require(torch.equal(masks,masks[donor]),'Donor changed fixed prefix mask')
    matched=[source['outputs']['matched'][i] for i in selected]
    shuffled=[source['outputs']['shuffled'][i] for i in selected]
    duration=[source['outputs']['duration_matched'][i] for i in selected]
    refs=[rows[i]['exact_text'] for i in selected]

    def decode(prefix,mask):
        return decode_codes(model.tk,generate_with_soft_prefix(model.decoder,prefix,mask))

    for start in (0,128,512,896):
        lo=slice(start,start+8)
        original=prefixes[lo]; donor_prefix=prefixes[donor[lo]]
        prior.require(decode(original,masks[lo])==matched[lo],'Frozen matched replay failed')
        prior.require(decode(swap(original,donor_prefix,ROUTES,'Joint'),masks[lo])
                      ==[matched[i] for i in donor[lo]],'Joint exact donor replay failed')

    outputs={'matched':matched,'Joint':[matched[i] for i in donor]}
    for route in ('ADA','Contextual T5','Temporal'):
        out=[]
        for start in range(0,len(selected),8):
            sl=slice(start,start+8)
            out.extend(decode(swap(prefixes[sl],prefixes[donor[sl]],ROUTES,route),masks[sl]))
            if len(out)%128==0 or len(out)==len(selected):
                progress('DECODING_ROUTE',route=route,rows=len(selected),completed=len(out))
        outputs[route]=out
    weights={key:getattr(model,key).state_dict() for key in ('encoder','bridge','decoder')}
    prior.require(prior.model_hash(weights)==lock['checkpoint']['model_state_sha256'],'Model weights changed')
    prior.write(OUT/'private_panel.json',{'reference':refs,'outputs':outputs,'exact_length_donor':donor,
                                         'original_indices':selected})
    scores=summarize(outputs,refs)
    results={}
    for route,values in outputs.items():
        if route=='matched':continue
        results[route]={'changed_generations':sum(a!=b for a,b in zip(values,matched)),
                        'content':classify(refs,matched,shuffled,duration,values,content_tokens),
                        'all_words':classify(refs,matched,shuffled,duration,values,words)}
    # Per-word counts stay inside ARC. Export only the aggregate retention and outcome metrics.
    totals={r:{'changed_generations':v['changed_generations'],
               **{k:v[k]['counts'] for k in ('content','all_words')}} for r,v in results.items()}
    prior.write(OUT/'private_word_effects.json',results)
    prior.write(OUT/'aggregate.json',{'status':'COMPLETED_SH8_EXACT_DURATION_CONTRIBUTIONS',
       'rows':len(selected),'source_rows':1220,'job_id':os.environ['SLURM_JOB_ID'],
       'checkpoint':lock['checkpoint'],'protocol_sha256':sys.argv[2],'optimizer_updates':0,
       'exact_matched_replay_rows':32,'exact_joint_donor_replay_rows':32,'scores':scores,'route_effects':totals})


if __name__=='__main__':
    main()
