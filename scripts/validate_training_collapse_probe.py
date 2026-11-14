#!/usr/bin/env python3
"""Preflight for NCM-141's fixed, training-only frozen-model diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
REMOTE=Path('/data/engs-pnpl/glandau/BrainNCM')
sys.path.insert(0,str(ROOT))
from brainncm.wandb_validation_contract import validate_manifest


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def validate(path,local_sources_only=False):
    m=json.loads(Path(path).read_text());validate_manifest(m)
    if m['experiment_id']!='NCM-141' or m['stage']!='frozen-training-generation-audit':raise ValueError('wrong audit')
    if (m['probe']!={'rows':512,'seed':82,'minimum_per_recording':2,'selection':'two per training recording, fill remaining uniformly, sort original training order'}
            or m['trainable_parameters'] or m['optimizer']['optimizer_updates']!=0
            or not m['no_exact_generation'] or m['test_lock_state']!='LOCKED_UNAVAILABLE'):
        raise ValueError('training-only/frozen audit boundary changed')
    if m['data']!=json.loads((ROOT/'experiment-manifests/NCM-124.json').read_text())['data']:
        raise ValueError('audited population changed')
    for record in m['parents'].values():
        path=Path(record['path'])
        if local_sources_only:
            try:relative=path.relative_to(REMOTE)
            except ValueError:continue
            if relative.parts[0] not in {'scripts','brainncm','submit-jobs','experiment-manifests'}:continue
            path=ROOT/relative
        if not path.is_file() or sha(path)!=record['sha256']:raise ValueError('changed parent: '+str(path))
    if not local_sources_only:
        from validate_content_word_auxiliary import validate as parent_validate
        parent_validate(ROOT/'experiment-manifests/NCM-124.json')
    return m


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True,type=Path);p.add_argument('--local-sources-only',action='store_true');a=p.parse_args()
    validate(a.manifest,a.local_sources_only);print('VALID NCM-141')
