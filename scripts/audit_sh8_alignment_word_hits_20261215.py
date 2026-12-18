"""Count lexical overlap and test exact MEG crop-length conditioning on held Sherlock8."""

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from brainncm.content_words_relational_v2 import content_tokens
from brainncm.ncm_t5_failure_metrics_20261203 import words
from brainncm.permutation_diagnostic import holm, random_null

ROOT = Path.cwd()
STATUS = ROOT/'campaign-status/scaling_shortspan_holdout_20261215_decode'
ASSET = ROOT/'artifacts/sherlock_shortspans_scaling_holdout_20261215'
GROUP = '0:6:Sherlock8:1'
METRICS = ('content_f1','all_word_f1')
DRAWS = 10000
SEED = 82


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def word_overlap(refs, generated, tokenize):
    left=[Counter(tokenize(r)) for r in refs]
    right=[Counter(tokenize(g)) for g in generated]
    return [a & b for a,b in zip(left,right)]


def describe_fixed(refs, outputs, tokenize):
    overlap={c:word_overlap(refs,out,tokenize) for c,out in outputs.items()}
    matched, shuffled, duration=(overlap[c] for c in ('matched','shuffled','duration_matched'))
    per_type=defaultdict(Counter)
    masks=Counter()
    totals={c:sum(map(Counter.total,values)) for c,values in overlap.items()}
    for i,(a,b,c) in enumerate(zip(matched,shuffled,duration)):
        positive=a-(b|c)
        union=b|c
        masks.update({'matched_hit_rows':bool(a),'matched_only_hit_rows':bool(positive),
                      'matched_only_hit_tokens':positive.total(),
                      'matched_tokens_in_either_control':(a&union).total(),
                      'matched_tokens_in_both_controls':(a&b&c).total(),
                      'matched_tokens_in_shuffled':(a&b).total(),
                      'matched_tokens_in_duration_matched':(a&c).total(),
                      'shuffle_only_hit_tokens':(b-a).total(),
                      'duration_only_hit_tokens':(c-a).total()})
        for condition,values in overlap.items():
            for word,n in values[i].items():per_type[word][condition]+=n
        for word,n in positive.items():per_type[word]['matched_only_vs_both_controls']+=n
    return {'totals':totals,'overlap':dict(masks),'per_type':dict(per_type)}


def matrix_slice(a,b,tokenize):
    left=[Counter(tokenize(s)) for s in a]
    right=[Counter(tokenize(s)) for s in b]
    shape=(len(a),len(b))
    hits=np.zeros(shape,dtype=np.int16)
    refs,gens=defaultdict(list),defaultdict(list)
    for rows,index in ((left,refs),(right,gens)):
        for i,line in enumerate(rows):
            for w,n in line.items():index[w].append((i,n))
    for word in refs.keys() & gens.keys():
        i,x=np.array(refs[word]).T
        j,y=np.array(gens[word]).T
        hits[np.ix_(i,j)] += np.minimum(x[:,None],y[None,:])
    lengths=np.add.outer(list(map(Counter.total,left)),list(map(Counter.total,right)))
    return 2*hits/np.maximum(lengths,1)


def permutation_result(refs, outputs, blocks, ids):
    # Index the analyzed rows locally so random_null can enforce complete block membership.
    ix={i:j for j,i in enumerate(ids)}
    mapped=[np.asarray([ix[i] for i in block]) for block in blocks]
    mat=np.zeros((2,len(ids),len(ids)),dtype=np.float64)
    for block,local in zip(blocks,mapped):
        r=[refs[i] for i in block]
        g=[outputs['matched'][i] for i in block]
        for k,tokenize in enumerate((content_tokens,words)):
            mat[k][np.ix_(local,local)]=matrix_slice(r,g,tokenize)
    diag=np.arange(len(ids))
    observed=mat[:,diag,diag].mean(axis=1)
    null=random_null(mat,mapped,np.full(2,len(ids)),DRAWS,SEED)
    extreme=(null>=observed[None,:]-1e-12).sum(axis=0)
    raw=(extreme+1)/(DRAWS+1)
    adjusted=holm(raw)
    return {'rows':len(ids),'blocks':len(blocks),'permutations':DRAWS,'metrics':{
        name:{'matched':float(observed[k]),'null_mean':float(null[:,k].mean()),
              'uplift':float(observed[k]-null[:,k].mean()),'p_one_sided':float(raw[k]),
              'p_holm_two_metrics':float(adjusted[k]),'as_or_more_extreme':int(extreme[k])}
        for k,name in enumerate(METRICS)}}


def main():
    p=read(STATUS/'private_panel.json')
    a=read(STATUS/'aggregate.json')
    receipt=read(ASSET/'preparation_receipt.json')
    path=ASSET/'shortspans.jsonl.gz'
    assert sha(path)==receipt['file_sha256'][path.name]
    with gzip.open(path,'rt') as stream:rows=[json.loads(line) for line in stream]
    assert [r['exact_text'] for r in rows]==p['targets'] and [r['group'] for r in rows]==p['groups']
    assert a['checkpoint']['experiment']=='NCM-539' and a['checkpoint']['epoch']==28
    ids=[i for i,g in enumerate(p['groups']) if g==GROUP]
    assert len(ids)==a['scopes'][GROUP]['rows']==1220
    for c in ('shuffled','duration_matched'):
        assert [p['outputs']['matched'][j] for j in p['maps'][c]]==p['outputs'][c]
    selected=[rows[i] for i in ids]
    refs=[p['targets'][i] for i in ids]
    outputs={c:[strings[i] for i in ids] for c,strings in p['outputs'].items()}
    word_audit=describe_fixed(refs,outputs,words)
    content_audit=describe_fixed(refs,outputs,content_tokens)
    lengths=[r['end_sample']-r['start_sample'] for r in selected]
    by_length=defaultdict(list)
    for i,n in enumerate(lengths):by_length[n].append(i)
    exact=[v for _,v in sorted(by_length.items()) if len(v)>1]
    exact_ids=sorted(i for group in exact for i in group)
    quintile=np.array_split(sorted(range(len(ids)),key=lambda i:(lengths[i],selected[i]['start_sample'],i)),5)
    fixed_stats=a['scopes'][GROUP]['metrics']['matched']
    broad=permutation_result(refs,outputs,quintile,list(range(len(ids))))
    for m in METRICS:
        assert abs(broad['metrics'][m]['matched']-fixed_stats[m])<1e-12
    strict=permutation_result(refs,outputs,exact,exact_ids)
    # Also use fixed one-minute bins of acquisition time. This holds local narrative position
    # approximately constant wherever an identical crop duration recurs in that minute.
    local=defaultdict(list)
    for i,n in enumerate(lengths):
        local[(selected[i]['start_sample']//(250*60),n)].append(i)
    local_blocks=[v for _,v in sorted(local.items()) if len(v)>1]
    local_ids=sorted(i for b in local_blocks for i in b)
    local_result=permutation_result(refs,outputs,local_blocks,local_ids) if local_ids else None
    print(json.dumps({'status':'COMPLETED_SH8_WORD_ALIGNMENT_AUDIT','group':GROUP,
        'checkpoint':a['checkpoint'],'rows':len(ids),'permutations_per_test':DRAWS,
        'report_sha256':sha(STATUS/'aggregate.json'),
        'fixed_controls':{'content':content_audit,'all_words':word_audit},
        'duration_quintiles':broad,'exact_sample_length':strict,
        'exact_sample_length_within_acquisition_minute':local_result}))


if __name__=='__main__':
    main()
