#!/usr/bin/env python3
"""Exact registration, source, mixed-data and scientific-gate preflight."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
REMOTE=Path('/data/engs-pnpl/glandau/BrainNCM')
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_moth_content import build_files
from brainncm.wandb_validation_contract import validate_manifest,validate_manifest_set

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def registered(path,local_sources_only=False):
    m=json.loads(Path(path).read_text());eid=m['experiment_id']
    if eid not in {f'NCM-{n}' for n in range(151,157)}:raise ValueError('unregistered mixed content arm')
    expected=json.loads(build_files()[f'experiment-manifests/{eid}.json'])
    if m!=expected:raise ValueError('registered recipe changed')
    if not m['no_exact_generation'] or m['test_lock_state']!='LOCKED_UNAVAILABLE':raise ValueError('input/test boundary')
    for name,record in m['parents'].items():
        p=Path(record['path'])
        if local_sources_only:
            try:relative=p.relative_to(REMOTE)
            except ValueError:continue
            if relative.parts[0] not in {'scripts','brainncm','submit-jobs','experiment-manifests'}:continue
            p=ROOT/relative
        if not p.is_file() or sha(p)!=record['sha256']:raise ValueError('changed parent: '+name)
    return m

def validate(path,pending=False,local_sources_only=False):
    m=registered(path,local_sources_only);n=int(m['experiment_id'].split('-')[1])
    if not 151<=n<=154:raise ValueError('training stage required')
    validate_manifest(m)
    validate_manifest_set(json.loads((ROOT/f'experiment-manifests/NCM-{i}.json').read_text()) for i in range(151,155))
    if local_sources_only:return m
    from validate_dataset_indicator import validate as validate_mixed_comparator
    validate_mixed_comparator(ROOT/f'experiment-manifests/NCM-{113+n-151}.json',pending=True)
    selection=Path(m['data']['selection_root']);ready=json.loads((selection/'READY.json').read_text())
    if ready['status']!='PASSED':raise ValueError('mixed audit failed')
    for name,digest in ready['files'].items():
        if sha(selection/name)!=digest:raise ValueError('mixed selection changed')
    import numpy as np
    assets=Path(m['data']['assets']);train=np.load(selection/'train_sherlock_indices.npy');held=np.load(assets/'validation_indices.npy')
    moth=np.load(selection/'train_moth_indices.npy')
    if len(train)!=11315 or len(moth)!=2652 or len(set(train)&set(held)) or len(held)!=400:raise ValueError('mixed split changed')
    if not np.array_equal(np.sort(train),np.sort(np.load(assets/'train_indices.npy'))):raise ValueError('Sherlock train population changed')
    if len(set(moth))!=2652 or np.min(moth)<0 or np.max(moth)>=2652:raise ValueError('MOTH training population changed')
    vocab=json.loads(Path(m['data']['vocabulary_path']).read_text())
    if vocab['training_rows']!=11315 or len(vocab['words'])!=4454 or vocab['validation_used_for_vocabulary'] or vocab['test_opened']:raise ValueError('vocabulary exposure changed')
    marker=Path(m['runtime_prerequisite']['marker'])
    if marker.exists():
        r=json.loads(marker.read_text())
        if r['status'] not in m['runtime_prerequisite']['allowed_status']:raise ValueError('failed scientific prerequisite')
        if n>151 and r.get('manifest_sha256')!=sha(ROOT/f'experiment-manifests/NCM-{n-1}.json'):raise ValueError('wrong gate lineage')
    elif not pending:raise ValueError('missing prerequisite')
    return m

def validate_ranking(path,*,update=None,pending=False,local_sources_only=False):
    m=registered(path,local_sources_only)
    if m['experiment_id'] not in {'NCM-155','NCM-156'}:raise ValueError('frozen ranking stage required')
    if m['trainable_parameters'] or m['optimizer']['optimizer_updates']!=0:raise ValueError('ranker must stay frozen')
    if local_sources_only:return m
    validate(ROOT/'experiment-manifests/NCM-154.json',pending=pending)
    for number,status in [(151,'SMOKE_PASSED'),(152,'PASSED_FITTED'),(153,'PASSED_FITTED')]:
        p=ROOT/f'artifacts/NCM-{number}/{status}.json'
        if not p.exists():
            if pending:continue
            raise ValueError('missing parent gate')
        r=json.loads(p.read_text())
        if r['status']!=status or r['manifest_sha256']!=sha(ROOT/f'experiment-manifests/NCM-{number}.json'):raise ValueError('failed/wrong parent gate')
    if update is None:
        if pending:return m
        raise ValueError('fixed checkpoint required')
    if update not in [30000,60000]:raise ValueError('unregistered snapshot')
    p=ROOT/f'artifacts/moth_content_v1/update_{update:06d}/seal.json'
    if not p.exists():
        if pending:return m
        raise ValueError('snapshot not sealed')
    s=json.loads(p.read_text())
    if s['update']!=update or s['parent_manifest_sha256']!=m['parent_manifest_sha256'] or s['source_job_state']!='COMPLETED' or s['final_test_opened']:raise ValueError('wrong snapshot seal')
    if Path(s['checkpoint_path'])!=p.parent/'parent.pt' or sha(s['checkpoint_path'])!=s['checkpoint_sha256'] or sha(s['endpoint_marker'])!=s['endpoint_marker_sha256']:raise ValueError('changed snapshot')
    return m

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True,type=Path);p.add_argument('--pending',action='store_true');p.add_argument('--local-sources-only',action='store_true');a=p.parse_args()
    n=int(json.loads(a.manifest.read_text())['experiment_id'].split('-')[1])
    f=validate_ranking if n>=155 else validate
    print('VALID '+f(a.manifest,pending=a.pending,local_sources_only=a.local_sources_only)['experiment_id'])
