#!/usr/bin/env python3
"""Manifest-bound post-hoc scoring of existing NCM-050 epoch-43 outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(path):
    m = json.loads(path.read_text())
    assert m['experiment_id'] == 'NCM-071'
    assert m['selection_role'] == 'diagnostic_only_never_selects_or_stops'
    assert m['test_lock_state'] == 'CLOSED'
    assert m['trainable_parameter_groups'] == []
    assert sha(__file__) == m['source']['sha256']
    assert sha(m['parent_artifact']['path']) == m['parent_artifact']['sha256']
    d = json.loads(Path(m['parent_artifact']['path']).read_text())
    assert (d['epoch'], d['global_step'], len(d['targets'])) == (43, 175268, 425)
    assert d['manifest_sha256'] == m['parent_artifact']['generation_manifest_sha256']
    assert d['experiment_id'] == 'NCM-050'
    assert {g:d['groups'].count(g) for g in set(d['groups'])} == {'0:11:Sherlock1:2':217,'0:12:Sherlock1:2':208}
    for key, field in [('groups_sha256','groups'),('references_sha256','targets')]:
        assert hashlib.sha256(json.dumps(d[field],sort_keys=True).encode()).hexdigest() == m['data_fingerprints'][key]
    assert sha(Path(__file__).resolve().parents[1]/'brainncm/strict_content_words.py') == m['strict_definition_sha256']
    assert set(d['outputs']) == set(m['controls'])
    assert all(len(d['outputs'][c]) == 425 for c in m['controls'])
    assert sha(Path(m['metric']['model_snapshot'])/'config.json') == m['metric']['config_sha256']
    return m, d


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args()
    m, d = validate(a.manifest)
    if a.preflight_only:
        print('NCM-071 preflight passed', flush=True)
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
    samples = rng.integers(0,425,size=(m['bootstrap']['draws'],425))
    result = {'experiment_id':m['experiment_id'], 'status':'COMPLETED',
              'evidence_label':m['evidence_label'], 'selection_role':m['selection_role'],
              'rows':425, 'epoch':43, 'update':175268, 'parent_artifact':m['parent_artifact'],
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
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from brainncm.strict_content_words import strict_content_overlap_metrics
    strict_rows = {c:strict_content_overlap_metrics(d['outputs'][c],d['targets'])['per_sample'] for c in m['controls']}
    result['strict_paired_comparisons'] = {}
    for c in m['controls']:
        assert abs(np.mean([v['f1'] for v in strict_rows[c]])-d['strict_f1'][c]) < 1e-12
        if c == 'matched':
            continue
        diff = np.asarray([v['f1'] for v in strict_rows['matched']])-np.asarray([v['f1'] for v in strict_rows[c]])
        result['strict_paired_comparisons'][c] = {'difference':float(diff.mean()),
            'paired_row_bootstrap_95ci':np.quantile(diff[samples].mean(1),[.025,.975]).tolist()}
    result['matched_positive_content_rows'] = sum(v['f1']>0 for v in strict_rows['matched'])
    result['matched_median_strict_f1'] = float(np.median([v['f1'] for v in strict_rows['matched']]))
    result['per_session_strict'] = d['per_session']
    result['collapse_diagnostics'] = d['collapse_diagnostics']
    result['per_session_collapse'] = d['per_session_collapse']
    result['strict_precision'] = d['strict_precision']
    result['strict_recall'] = d['strict_recall']
    result['archived_strongest_control_bootstrap'] = d['bootstrap']
    result['validation_teacher_forced_loss'] = d['validation_teacher_forced_loss']
    row_path = Path(m['artifact_root'])/'row_scores.json'
    row_path.write_text(json.dumps({c:{scale:v.tolist() for scale,v in vv.items()} for c,vv in arrays.items()})+'\n')
    result['row_scores_sha256'] = sha(row_path)
    temp = out.with_suffix('.tmp')
    temp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    temp.replace(out)
    print(json.dumps({'status':result['status'],'scores':result['scores'],'paired_comparisons':result['paired_comparisons']},indent=2),flush=True)


if __name__ == '__main__':
    main()
