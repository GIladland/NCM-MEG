#!/usr/bin/env python3
"""Frozen60k semantic scoring using the unchanged NCM150 scorer recipe."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args()
    m = json.loads(a.manifest.read_text())
    if m['experiment_id'] != 'NCM-159' or m['wandb']['entry_role'] != 'disabled':
        raise ValueError('scorer-only identity changed')
    base = ROOT / 'scripts/score_candidate_pair_semantics.py'
    if sha(base) != m['upstream_source_sha256']:
        raise ValueError('original scorer changed')
    for v in m['historical_comparators'].values():
        for key in ('input', 'row_scores', 'result'):
            if sha(v[key]['path']) != v[key]['sha256']:
                raise ValueError('historical comparator changed')
        d = json.loads(Path(v['input']['path']).read_text())
        fp = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()
        if any(fp(d[k]) != m['data_fingerprints'][k] for k in ('targets', 'groups')):
            raise ValueError('historical row alignment changed')
    source = base.read_text()
    if source.count('NCM-150') != 3:
        raise ValueError('unexpected original scorer identity sites')
    source = source.replace('NCM-150', 'NCM-159')
    old = "save(out/'result.json',result)"
    if source.count(old) != 1:
        raise ValueError('unexpected original result site')
    source = source.replace(old, "save(out/'scoring_complete.json',result)")
    ns = {'__name__': 'ncm159_frozen_scoring', '__file__': str(Path(__file__).resolve())}
    exec(compile(source, str(base), 'exec'), ns)
    ns['validate'](a.manifest)
    if a.preflight_only:
        print('VALID NCM-159 all panels/scorer/comparators', flush=True)
        return
    out = Path(m['artifact_root'])
    if (out / 'result.json').exists():
        raise FileExistsError('preserve completed report')
    ns['main']()
    import numpy as np
    result = json.loads((out / 'scoring_complete.json').read_text())
    draws = np.random.default_rng(82).integers(0, 400, size=(20000, 400))
    new = json.loads((out / 'lexical60k_row_scores.json').read_text())
    matched = np.asarray(new['matched']['raw'])[:, 2]
    comparisons = {}
    comparator_rows = {}
    for name, v in m['historical_comparators'].items():
        old_rows = json.loads(Path(v['row_scores']['path']).read_text())
        comparator_rows[name] = np.asarray(old_rows['matched']['raw'])[:, 2]
    paired = json.loads((out / 'code_control60k_row_scores.json').read_text())
    comparator_rows['same_parent_code_control60k'] = np.asarray(paired['matched']['raw'])[:, 2]
    groups = json.loads(Path(m['parents']['lexical60k']['path']).read_text())['groups']
    for name, raw in comparator_rows.items():
        if raw.shape != (400,) or not np.isfinite(raw).all():
            raise ValueError('invalid historical rows')
        delta = matched - raw
        comparisons[name] = {'raw_bertscore_f1_uplift': float(delta.mean()),
            'paired_row_bootstrap_95ci': np.quantile(delta[draws].mean(1), [.025, .975]).tolist(),
            'rows_favoring_lexical60k': int((delta > 0).sum()),
            'per_recording_uplift': {g: float(delta[np.array(groups) == g].mean()) for g in sorted(set(groups))}}
    result['lexical60k_minus_historical_matched'] = comparisons
    result['historical_comparators'] = m['historical_comparators']
    result['inference'] += ' Cross-method and cross-update comparisons remain descriptive; all endpoints and negative controls retained.'
    ns['save'](out / 'result.json', result)
    print(json.dumps({'status': 'COMPLETED', 'lexical60k': result['panels']['lexical60k']['matched_minus_control'],
                      'historical_comparisons': comparisons}, indent=2), flush=True)


if __name__ == '__main__':
    main()
