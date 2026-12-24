"""Use the frozen SBERT ranker on archived Sherlock 8 generations and common banks."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import AutoModel,AutoTokenizer

from admit_glance_sherlock_proof_20261217 import IB2T, ROOT, read, sha, write
from prepare_glance_sherlock8_test_20261218 import OUT, holdout, plan_identity
from evaluate_scaling_shortspan_holdout_20261215 import summarize

sys.path.insert(0,str(IB2T/'src'))
from ib2t.glance_retrieval import CandidatePanel,CandidateQuery,retrieval_metrics


def stored_generations(key,refs,positions,plan_sha,rows):
    root=ROOT/'campaign-status'
    if key=='ncm66_e28_late_ramp':
        from evaluate_66k_late_guidance_sh8_sharded_20261217 import (
            GROUP, OUT as guided_dir, SHARD_RANGES, panel_signature,
        )
        archive = root/'scaling_shortspan_holdout_20261215_decode/private_panel.json'
        native = read(archive)
        assert native['targets'] == [r['exact_text'] for r in rows]
        assert native['groups'] == [r['group'] for r in rows]
        assert refs == [native['targets'][i] for i in positions]
        assert all(native['groups'][i] == GROUP for i in positions)
        inverse = {position: index for index, position in enumerate(positions)}
        maps = {name: [inverse[native['maps'][name][i]] for i in positions]
                for name in ('circular','shuffled','duration_matched')}
        aggregate = read(guided_dir/'aggregate.json')
        assert aggregate['status'] == 'COMPLETED_FIXED_SH8_LATE_GUIDANCE'
        assert aggregate['new_guided_outputs'] == aggregate['rows'] == len(refs) == 1220
        guided, hashes = [], []
        signature = panel_signature(refs, maps)
        for shard, interval in enumerate(SHARD_RANGES):
            path = guided_dir/f'shard{shard}/private_predictions.json'
            part = read(path)
            assert part['status'] == 'COMPLETED_SHERLOCK8_GUIDANCE_SHARD'
            assert (part['array_job'], part['shard'], part['range'], part['checkpoint'], part['panel_signature']) == (
                aggregate['job_id'], shard, list(interval), aggregate['checkpoint'], signature)
            assert len(part['guided']) == interval[1] - interval[0]
            guided.extend(part['guided'])
            hashes.append(sha(path))
        outputs = {'matched': guided}
        outputs.update({name: [guided[i] for i in donors] for name, donors in maps.items()})
        outputs.update({name: [native['outputs'][name][positions[0]]] * len(refs)
                        for name in ('absent','frequency_prior')})
        assert summarize(outputs, refs) == aggregate['late_ramp']
        return outputs, {'native': sha(archive), 'guided_aggregate': sha(guided_dir/'aggregate.json'),
                         'guided_shards': hashes}
    if key=='ar66_e23':
        path=root/'t5_ar66_e23_sherlock8_shortspans_20261216/private_panel.json'
        payload=read(path)
        assert payload['targets']==refs and payload['group']=='0:6:Sherlock8:1'
        return payload['outputs'],sha(path)
    if key=='ncm66_e28':
        path=root/'scaling_shortspan_holdout_20261215_decode/private_panel.json'
        data=read(path)
        assert data['targets']==[r['exact_text'] for r in rows] and data['groups']==[r['group'] for r in rows]
        return {c:[values[i] for i in positions] for c,values in data['outputs'].items()},sha(path)
    assert key in ('NCM-520','NCM-523','NCM-526','BrainMOSAIC')
    path=OUT/key/'private_panel.json'
    data=read(path)
    assert data['targets']==refs and data['plan_sha256']==plan_sha
    return data['outputs'],sha(path)


def embeddings(strings):
    released=read(ROOT/'experiment-manifests/ncm513_e40_semantics_20261205.json')['metrics']['sbert']
    path=ROOT/'artifacts/frozen_scorers/minilm_1110a243'
    assert all(sha(path/name)==digest for name,digest in released['asset_sha256'].items())
    token=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModel.from_pretrained(path,local_files_only=True).eval()
    values=[]
    with torch.inference_mode():
        for start in range(0,len(strings),32):
            x=token(strings[start:start+32],padding=True,truncation=False,return_tensors='pt')
            assert x['input_ids'].shape[1]<=256
            h=model(**x).last_hidden_state
            mask=x['attention_mask'][:,:,None]
            values.extend(normalize((h*mask).sum(1)/mask.sum(1),dim=-1).double().numpy())
    return dict(zip(strings,values,strict=True))


def main():
    assert Path.cwd()==ROOT and os.environ['SLURM_JOB_ID'].isdecimal()
    os.umask(0o077)
    torch.set_num_threads(4)
    plan,identity=plan_identity()
    rows,positions,_=holdout(plan)
    refs=[rows[i]['exact_text'] for i in positions]
    status=read(OUT/'test_bank_receipt.json')
    assert status['plan_sha256']==identity and sha(OUT/'banks.private.json')==status['banks_file_sha256']
    banks=read(OUT/'banks.private.json')
    assert banks['original_positions']==positions
    local={i:j for j,i in enumerate(positions)}
    fixed=[local[i] for i in banks['fixed_positions']]
    key=sys.argv[1]
    outputs,path_digest=stored_generations(key,refs,positions,identity,rows)
    assert len(outputs['matched'])==len(refs)==1220
    candidates=[refs[i] for i in fixed]
    predictions=[outputs['matched'][i] for i in fixed]
    lookup=embeddings(list(dict.fromkeys([*candidates,*predictions])))
    similarities=np.stack([lookup[s] for s in predictions]) @ np.stack([lookup[s] for s in candidates]).T
    by_id={row:i for i,row in enumerate(banks['row_ids'])}
    scores={}
    for name,value in banks['candidate_panels'].items():
        panel=CandidatePanel(**{**value,'queries':tuple(CandidateQuery(**q) for q in value['queries'])})
        ids=np.asarray([[by_id[j] for j in q.candidates] for q in panel.queries])
        assert [q.row_id for q in panel.queries]==banks['row_ids']
        conditions={'matched':list(range(len(fixed))), **banks['donors']}
        scored={c:retrieval_metrics(panel,similarities[np.asarray(donors)[:,None],ids])['all_queries']
                for c,donors in conditions.items()}
        scores[name]=scored
    output=OUT/'sbert'
    output.mkdir(mode=0o700,exist_ok=True)
    identity_field = 'source_generations_sha256' if isinstance(path_digest, str) else 'source_generations_sha256_by_file'
    result={'case':key,'plan_sha256':identity,identity_field:path_digest,'no_new_generations':True,
            'queries':len(fixed),'retrieval':scores,'full_1220_lexical':summarize(outputs,refs)}
    write(output/f'{key}.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='full_1220_lexical'}),flush=True)


if __name__=='__main__':
    main()
