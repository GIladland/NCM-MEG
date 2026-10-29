#!/usr/bin/env python3
"""Frozen, offline SBERT scoring of immutable legacy epoch43 generations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def validate(path):
    m = json.loads(path.read_text())
    assert m['experiment_id'] == 'NCM-072'
    assert m['selection_role'] == 'diagnostic_only_never_selects_or_stops'
    assert m['test_lock_state'] == 'CLOSED' and m['trainable_parameter_groups'] == []
    assert sha(__file__) == m['source']['sha256']
    assert sha(m['parent_artifact']['path']) == m['parent_artifact']['sha256']
    assert sha(ROOT/'brainncm/strict_content_words.py') == m['strict_definition_sha256']
    for name, digest in m['metric']['asset_sha256'].items():
        assert sha(Path(m['metric']['model_snapshot'])/name) == digest, name
    d = json.loads(Path(m['parent_artifact']['path']).read_text())
    assert (d['experiment_id'], d['epoch'], d['global_step'], len(d['targets'])) == ('NCM-050',43,175268,425)
    assert d['manifest_sha256'] == m['parent_artifact']['generation_manifest_sha256']
    assert {g:d['groups'].count(g) for g in set(d['groups'])} == {'0:11:Sherlock1:2':217,'0:12:Sherlock1:2':208}
    assert set(d['outputs']) == set(m['controls'])
    assert all(len(v) == 425 for v in d['outputs'].values())
    for key, field in [('groups_sha256','groups'),('references_sha256','targets')]:
        assert hashlib.sha256(json.dumps(d[field],sort_keys=True).encode()).hexdigest() == m['data_fingerprints'][key]
    return m, d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--preflight-only',action='store_true')
    args = parser.parse_args()
    m, d = validate(args.manifest)
    if args.preflight_only:
        print('NCM-072 preflight passed',flush=True)
        return
    out = Path(m['artifact_root'])
    result_path = out/'result.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import numpy as np
    import torch
    import sentence_transformers
    import transformers
    from sentence_transformers import SentenceTransformer
    sys.path.insert(0,str(ROOT))
    from brainncm.strict_content_words import strict_content_overlap_metrics

    # This selection is fixed independently of the new SBERT outcomes.
    strict = strict_content_overlap_metrics(d['outputs']['matched'],d['targets'])['per_sample']
    def repeats(i):
        words = d['outputs']['matched'][i].lower().split()
        return sum(a == b for a,b in zip(words,words[1:]))
    indices = sorted((i for i in range(425) if strict[i]['f1'] == 0),key=lambda i:(-repeats(i),i))[:6]
    examples = {'selection':m['bad_example_rule'],'total_zero_content_rows':sum(v['f1']==0 for v in strict),'examples':[
        {'panel_row_zero_based':i,'session':str(d['session'][i]),'reference':d['targets'][i],
         'generation':d['outputs']['matched'][i],'strict_content_f1':strict[i]['f1'],
         'adjacent_repeat_pairs':repeats(i)} for i in indices]}
    (out/'bad_examples.json').write_text(json.dumps(examples,indent=2)+'\n')
    torch.manual_seed(82)
    torch.set_num_threads(m['metric']['cpu_threads'])
    model = SentenceTransformer(m['metric']['model_snapshot'],device='cpu',local_files_only=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    assert not any(module.training for module in model.modules())
    assert model.max_seq_length == m['metric']['max_seq_length']
    assert model.get_sentence_embedding_dimension() == 768
    texts = list(dict.fromkeys(d['targets']+[t for c in m['controls'] for t in d['outputs'][c]]))
    lengths = [len(model.tokenizer.encode(t,add_special_tokens=True,truncation=False)) for t in texts]
    assert max(lengths) <= model.max_seq_length, 'Unexpected scorer truncation'
    print('Encoding '+str(len(texts))+' unique strings offline',flush=True)
    with torch.inference_mode():
        embeddings = model.encode(texts,batch_size=32,show_progress_bar=False,
            normalize_embeddings=True,convert_to_numpy=True,device='cpu')
    assert embeddings.dtype == np.float32 and np.isfinite(embeddings).all()
    assert np.allclose(np.linalg.norm(embeddings,axis=1),1.,atol=1e-5)
    assert not any(module.training for module in model.modules())
    mapping = {text:i for i,text in enumerate(texts)}
    targets = embeddings[[mapping[t] for t in d['targets']]]
    arrays = {c:np.sum(embeddings[[mapping[t] for t in d['outputs'][c]]].astype(np.float64)*targets.astype(np.float64),axis=1) for c in m['controls']}
    assert all(np.isfinite(v).all() and np.max(np.abs(v)) <= 1.00001 for v in arrays.values())
    samples = np.random.default_rng(m['bootstrap']['seed']).integers(0,425,size=(m['bootstrap']['draws'],425))
    bootstrap = {c:v[samples].mean(1) for c,v in arrays.items()}
    result = {'experiment_id':'NCM-072','status':'COMPLETED','epoch':43,'update':175268,'rows':425,
        'evidence_label':m['evidence_label'],'selection_role':m['selection_role'],
        'manifest_sha256':sha(args.manifest),'parent_artifact':m['parent_artifact'],
        'metric':{**m['metric'],'sentence_transformers_version':sentence_transformers.__version__,
            'transformers_version':transformers.__version__,'torch_version':torch.__version__,
            'unique_strings_encoded':len(texts),'max_observed_input_tokens':max(lengths),'truncated_strings':0},
        'scores':{c:{'mean_cosine':float(v.mean()),'median_cosine':float(np.median(v)),
            'descriptive_paired_row_bootstrap_95ci':np.quantile(bootstrap[c],[.025,.975]).tolist()} for c,v in arrays.items()},
        'paired_comparisons':{},'per_recording':{},'no_training_or_generation':True,'formal_held_meg_claim':False}
    for c in m['controls']:
        if c == 'matched':
            continue
        diff = arrays['matched']-arrays[c]
        result['paired_comparisons'][c] = {'difference':float(diff.mean()),
            'descriptive_paired_row_bootstrap_95ci':np.quantile(bootstrap['matched']-bootstrap[c],[.025,.975]).tolist(),
            'rows_matched_greater':int((diff>0).sum())}
    controls = [c for c in m['controls'] if c != 'matched']
    strongest = max(controls,key=lambda c:float(arrays[c].mean()))
    result['sbert_strongest_control_diagnostic'] = {'control':strongest,
        'margin':float(arrays['matched'].mean()-arrays[strongest].mean()),
        'descriptive_paired_row_bootstrap_95ci':np.quantile(bootstrap['matched']-np.stack([bootstrap[c] for c in controls]).max(0),[.025,.975]).tolist(),
        'selection_role':'secondary diagnostic; strict content F1 remains the registered primary endpoint'}
    groups = np.asarray(d['groups'])
    for group in sorted(set(d['groups'])):
        mask = groups == group
        result['per_recording'][group] = {'rows':int(mask.sum()),'scores':{c:float(v[mask].mean()) for c,v in arrays.items()},
            'matched_minus_shuffled':float((arrays['matched']-arrays['shuffled'])[mask].mean())}
    row_path = out/'row_scores.json'
    row_path.write_text(json.dumps({c:v.tolist() for c,v in arrays.items()})+'\n')
    result['row_scores_sha256'] = sha(row_path)
    result['bad_examples_sha256'] = sha(out/'bad_examples.json')
    temp = result_path.with_suffix('.tmp')
    temp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    temp.replace(result_path)
    print(json.dumps({'status':'COMPLETED','scores':result['scores'],
        'matched_minus_shuffled':result['paired_comparisons']['shuffled'],
        'per_recording':result['per_recording'],'strongest':result['sbert_strongest_control_diagnostic']},indent=2),flush=True)


if __name__ == '__main__':
    main()
