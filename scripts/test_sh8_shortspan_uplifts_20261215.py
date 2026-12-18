"""Paired block randomization of lexical gains on the fixed Sherlock8 short spans."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from brainncm.content_words_relational_v2 import content_overlap_metrics
from brainncm.generation_diagnostics import edit_counts
from brainncm.ncm_t5_failure_metrics_20261203 import words
from brainncm.permutation_diagnostic import holm

ROOT = Path.cwd()
ASSET = ROOT / 'artifacts/sherlock_shortspans_scaling_holdout_20261215'
STATUS = ROOT / 'campaign-status'
FOLDER_66K = STATUS / 'scaling_shortspan_holdout_20261215_decode'
FOLDER_T5 = STATUS / 'autoregressive_t5_sh8_shortspans_20261215'
GROUP = '0:6:Sherlock8:1'
CONTROLS = ('shuffled','duration_matched')
METRICS = ('content_f1','all_word_f1','wer')
DRAWS = 100_000
SEED = 82


def read(path):
    return json.loads(path.read_bytes())


def scores(generations, references, tokenized_refs):
    content = content_overlap_metrics(generations,references)['per_sample']
    all_words, edits = [], []
    from collections import Counter
    for generation, reference in zip(generations,tokenized_refs):
        g=words(generation)
        all_words.append(2*sum((Counter(reference) & Counter(g)).values()) / max(1,len(g)+len(reference)))
        edits.append(edit_counts(reference,g)[0])
    # Per-row contributions average to corpus WER, keeping its original denominator.
    wer = np.asarray(edits) * len(references) / sum(map(len,tokenized_refs))
    return np.column_stack(([r['f1'] for r in content],all_words,wer))


def effect_rows(panel_outputs, refs, expected):
    tokenized = [words(t) for t in refs]
    observed = {c:scores(panel_outputs[c],refs,tokenized) for c in ('matched',*CONTROLS)}
    for c,matrix in observed.items():
        np.testing.assert_allclose(matrix.mean(axis=0),[expected[c][m] for m in METRICS],
                                   rtol=0,atol=1e-12)
    return np.stack([(observed['matched'] - observed[c]) * [1,1,-1] for c in CONTROLS],axis=1)


def test_block_effects(effects, order, block_size):
    rng=np.random.default_rng(SEED)
    names=list(effects)
    lengths=[]
    block_totals=[]
    for start in range(0,len(order),block_size):
        indices=order[start:start+block_size]
        lengths.append(len(indices))
        block_totals.append(np.stack([effects[n][indices].sum(axis=0) for n in names]))
    sums=np.stack(block_totals)
    # Common signs preserve dependence across models, controls, and metrics.
    signs=2*rng.integers(0,2,size=(DRAWS,len(lengths)),dtype=np.int8)-1
    null=(signs @ sums.reshape(len(lengths),-1)).reshape(DRAWS,len(names),2,3) / len(order)
    results={}
    for k,name in enumerate(names):
        observed=effects[name].mean(axis=0)
        candidate=null[:,k]
        two_sided=name=='66k_minus_t5'
        if two_sided:candidate,threshold=np.abs(candidate),np.abs(observed)
        else:threshold=observed
        counts=(candidate >= threshold[None,:,:] - 1e-12).sum(axis=0)
        p=(counts+1)/(DRAWS+1)
        adjusted=holm(p.ravel()).reshape(2,3)
        results[name]={
            c:{metric:{'uplift':float(observed[i,j]),'p':float(p[i,j]),
                'p_holm_six_tests':float(adjusted[i,j]),'null_at_least_as_extreme':int(counts[i,j])}
               for j,metric in enumerate(METRICS)} for i,c in enumerate(CONTROLS)}
    return {'block_size':block_size,'block_count':len(lengths),'final_block_size':lengths[-1],
            'results':results}


def main():
    report66=read(FOLDER_66K/'aggregate.json')
    report_t5=read(FOLDER_T5/'aggregate.json')
    assert report66['status']=='COMPLETED_SCALING_STYLE_HELD_EVALUATION'
    assert report_t5['status']=='COMPLETED_T5_SH8_SHORTSPANS' and report_t5['group']==GROUP
    p66=read(FOLDER_66K/'private_panel.json')
    t5=read(FOLDER_T5/'private_panel.json')
    with gzip.open(ASSET/'shortspans.jsonl.gz','rt') as stream:
        rows=[json.loads(line) for line in stream]
    assert [r['group'] for r in rows]==p66['groups'] and [r['exact_text'] for r in rows]==p66['targets']
    ids=[i for i,g in enumerate(p66['groups']) if g==GROUP]
    refs=[p66['targets'][i] for i in ids]
    assert len(ids)==1220 and t5['targets']==refs and t5['group']==GROUP
    position={i:j for j,i in enumerate(ids)}
    out66={c:[out[i] for i in ids] for c,out in p66['outputs'].items()}
    for control in CONTROLS:
        donor=[position[p66['maps'][control][i]] for i in ids]
        assert donor==t5['control_maps'][control]
        assert sorted(donor)==list(range(len(ids))) and all(i!=j for i,j in enumerate(donor))
        for out in (out66,t5['outputs']):
            assert [out['matched'][j] for j in donor]==out[control]
    f66=effect_rows(out66,refs,report66['scopes'][GROUP]['metrics'])
    ft5=effect_rows(t5['outputs'],refs,report_t5['metrics'])
    order=sorted(range(len(ids)), key=lambda j:(rows[ids[j]]['start_sample'],ids[j]))
    effects={'66k':f66,'t5_small':ft5,'66k_minus_t5':f66-ft5}
    print(json.dumps({
        'status':'COMPLETED_SH8_PAIRED_BLOCK_TESTS','group':GROUP,'rows':len(ids),'draws':DRAWS,'seed':SEED,
        'comparison':'Matched minus each saved control (control minus matched for WER).',
        'method':'Shared chronological block sign permutations on paired row-level gains. One-sided for each model, two-sided for the difference in gains. Holm across the six metric-by-control tests within each model or comparison.',
        'primary':test_block_effects(effects,order,11),'sensitivity':test_block_effects(effects,order,22),
        'archived_scores_replayed':True,
        'aggregate_sha256':{n:hashlib.sha256((folder/'aggregate.json').read_bytes()).hexdigest()
                            for n,folder in [('66k',FOLDER_66K),('t5_small',FOLDER_T5)]}
    }))


if __name__ == '__main__':
    main()
