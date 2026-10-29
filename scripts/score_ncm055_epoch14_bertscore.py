#!/usr/bin/env python3
"""Manifest-bound post-hoc scoring of existing NCM-055 epoch-14 outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(path):
    m = json.loads(path.read_text())
    assert m['experiment_id'] == 'NCM-070'
    assert m['selection_role'] == 'diagnostic_only_never_selects_or_stops'
    assert m['test_lock_state'] == 'CLOSED'
    assert m['trainable_parameter_groups'] == []
    assert sha(__file__) == m['source']['sha256']
    assert sha(m['parent_artifact']['path']) == m['parent_artifact']['sha256']
    d = json.loads(Path(m['parent_artifact']['path']).read_text())
    assert (d['epoch'], d['update'], len(d['targets'])) == (14, 19810, 400)
    assert d['manifest_sha256'] == m['parent_artifact']['generation_manifest_sha256']
    assert d['panel'] == 'full_historical_development_400'
    assert set(d['outputs']) == set(m['controls'])
    assert all(len(d['outputs'][c]) == 400 for c in m['controls'])
    assert sha(Path(m['metric']['model_snapshot'])/'config.json') == m['metric']['config_sha256']
    assert sha(root_path()/'brainncm/strict_content_words.py') == m['strict_definition_sha256']
    return m, d


def root_path():
    return Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args()
    m, d = validate(a.manifest)
    if a.preflight_only:
        print('NCM-070 preflight passed', flush=True)
        return
    out = Path(m['artifact_root'])/'result.json'
    if out.exists():
        raise FileExistsError(out)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import numpy as np
    import torch
    import bert_score
    import transformers
    from bert_score import BERTScorer
    torch.set_num_threads(m['metric']['cpu_threads'])
    scorer = BERTScorer(model_type='roberta-large', num_layers=17, idf=False,
                        lang='en', rescale_with_baseline=True, device='cpu',
                        batch_size=32, nthreads=m['metric']['cpu_threads'])
    commit = getattr(scorer._model.config, '_commit_hash', None)
    assert commit == m['metric']['model_revision'], commit
    baseline = scorer.baseline_vals.numpy().astype(np.float64)
    arrays = {}
    for c in m['controls']:
        print('Scoring '+c, flush=True)
        values = scorer.score(d['outputs'][c], d['targets'])
        rescaled = np.stack([v.cpu().numpy() for v in values], axis=1).astype(np.float64)
        raw = rescaled*(1-baseline)+baseline
        assert np.isfinite(rescaled).all()
        arrays[c] = {'rescaled': rescaled, 'raw': raw}
    rng = np.random.default_rng(m['bootstrap']['seed'])
    samples = rng.integers(0,400,size=(m['bootstrap']['draws'],400))
    result = {'experiment_id':m['experiment_id'], 'status':'COMPLETED',
              'evidence_label':m['evidence_label'], 'selection_role':m['selection_role'],
              'rows':400, 'epoch':14, 'update':19810, 'parent_artifact':m['parent_artifact'],
              'manifest_sha256':sha(a.manifest), 'metric':{**m['metric'],
              'hash_code':scorer.hash, 'resolved_model_commit':commit,
              'bert_score_version':bert_score.__version__, 'transformers_version':transformers.__version__,
              'torch_version':torch.__version__, 'baseline_values':baseline.tolist(),
              'baseline_sha256':sha(scorer.baseline_path)},
              'scores':{}, 'paired_comparisons':{}, 'per_recording':{},
              'secondary_metrics':d['secondary_metrics'], 'strict_f1':d['strict_f1'],
              'no_training_or_generation':True, 'formal_held_meg_claim':False}
    for c in m['controls']:
        result['scores'][c] = {scale:{name:float(v[:,i].mean()) for i,name in enumerate(['precision','recall','f1'])}
                               for scale,v in arrays[c].items()}
        if c != 'matched':
            result['paired_comparisons'][c] = {}
            for scale in ['raw','rescaled']:
                diff = arrays['matched'][scale][:,2]-arrays[c][scale][:,2]
                boot = diff[samples].mean(1)
                result['paired_comparisons'][c][scale] = {'difference':float(diff.mean()),
                    'paired_row_bootstrap_95ci':np.quantile(boot,[.025,.975]).tolist(),
                    'rows_matched_greater':int((diff>0).sum())}
    groups = np.asarray(d['groups'])
    for g in sorted(set(d['groups'])):
        mask = groups == g
        result['per_recording'][g] = {'rows':int(mask.sum()),
            'scores':{c:{scale:float(v[mask,2].mean()) for scale,v in arrays[c].items()} for c in m['controls']}}
    import sys
    sys.path.insert(0, str(root_path()))
    from brainncm.strict_content_words import strict_content_overlap_metrics
    strict_rows = {c:strict_content_overlap_metrics(d['outputs'][c], d['targets'])['per_sample'] for c in m['controls']}
    result['strict_paired_comparisons'] = {}
    for c in m['controls']:
        if c == 'matched':
            continue
        diff = np.asarray([r['f1'] for r in strict_rows['matched']])-np.asarray([r['f1'] for r in strict_rows[c]])
        result['strict_paired_comparisons'][c] = {'difference':float(diff.mean()),
            'paired_row_bootstrap_95ci':np.quantile(diff[samples].mean(1),[.025,.975]).tolist(),
            'rows_matched_greater':int((diff>0).sum())}
    rows = strict_rows['matched']
    rank = sorted(range(400), key=lambda i:(-rows[i]['f1'],i))
    def repeats(i):
        words = d['outputs']['matched'][i].lower().split()
        return sum(a == b for a,b in zip(words, words[1:]))
    bad = sorted((i for i in range(400) if rows[i]['f1'] == 0), key=lambda i:(-repeats(i),i))[:2]
    examples = {'method':'two highest strict F1; two median ranked; two zero-F1 with most adjacent repeats; ties by row index',
        'positive_rows':sum(r['f1']>0 for r in rows), 'median_f1':float(np.median([r['f1'] for r in rows])), 'examples':[]}
    for category,indices in [('good',rank[:2]),('medium',rank[199:201]),('bad',bad)]:
        for i in indices:
            examples['examples'].append({'category':category,'row':i,'group':d['groups'][i],
                'reference':d['targets'][i],'generation':d['outputs']['matched'][i],
                'strict_f1':rows[i]['f1'],'overlap':rows[i]['overlap_counts']})
    (Path(m['artifact_root'])/'examples.json').write_text(json.dumps(examples,indent=2)+'\n')
    result['matched_positive_content_rows'] = examples['positive_rows']
    result['matched_median_strict_f1'] = examples['median_f1']
    result['generation_caveat'] = m['generation_caveat']
    result['collapse_diagnostics'] = d['collapse_diagnostics']
    row_path = Path(m['artifact_root'])/'row_scores.json'
    row_path.write_text(json.dumps({c:{scale:v.tolist() for scale,v in vv.items()} for c,vv in arrays.items()})+'\n')
    result['row_scores_sha256'] = sha(row_path)
    temp = out.with_suffix('.tmp')
    temp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    temp.replace(out)
    print(json.dumps({'status':result['status'],'scores':result['scores'],'paired_comparisons':result['paired_comparisons']},indent=2),flush=True)


if __name__ == '__main__':
    main()
