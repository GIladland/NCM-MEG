#!/usr/bin/env python3
"""Preflight the dataset-indicator pair and all phase prerequisites."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brainncm.wandb_validation_contract import validate_manifest, validate_manifest_set
from validate_sherlock_moth_ncm import require, sha256, validate as baseline_validate

def validate(path, pending=False):
    m=json.loads(Path(path).read_text()); number=int(m['experiment_id'].split('-')[1])
    require(113<=number<=120,'unregistered indicator experiment')
    require(m['campaign']=='sherlock_moth_indicator_v1','wrong campaign')
    offset=(number-113)%4; old_id=f'NCM-{109+offset:03d}'
    baseline_path=Path(m['parents']['registered_comparator_manifest']['path'])
    baseline=baseline_validate(baseline_path,pending=True)
    for key in ['stage','optimizer','seeds','controls','completion_gate','initialization','frozen_parameters','success_gate','scheduler_segments','selection_rule']:
        require(m.get(key)==baseline.get(key),f'paired recipe changed: {key}')
    for key,value in baseline['data'].items():require(m['data'].get(key)==value,f'paired data changed: {key}')
    require(baseline['experiment_id']==old_id,'wrong comparator lineage')
    require(m['no_exact_generation'] is True and m['test_lock_state']=='LOCKED_UNAVAILABLE','forbidden input/test')
    require(m['conditioning']['dataset_indicator'] is (number>=117),'wrong indicator arm')
    require(m['conditioning']['indicator_kept_for_all_controls'] is True,'dataset-only control missing')
    require(isinstance(m['data'].get('text_overlap_audit'),dict),'missing scorer audit metadata')
    validate_manifest(m)
    all_paths=[ROOT/f'experiment-manifests/NCM-{n:03d}.json' for n in range(113,121)]
    require(all(p.is_file() for p in all_paths),'missing paired manifest')
    validate_manifest_set(json.loads(p.read_text()) for p in all_paths)
    for name,record in m['parents'].items():
        source=Path(record['path'])
        require(source.is_file() and sha256(source)==record['sha256'],f'changed parent: {name}')
    selection=Path(m['data']['selection_root'])
    ready=json.loads((selection/'READY.json').read_text())
    require(ready['status']=='PASSED','mixed-data audit not passed')
    for name,digest in ready['files'].items():
        require(sha256(selection/name)==digest,f'changed selection: {name}')
    prerequisite=m['runtime_prerequisite']; marker=Path(prerequisite['marker'])
    if marker.is_file():
        receipt=json.loads(marker.read_text())
        require(receipt.get('status') in prerequisite['allowed_status'],'failed prerequisite')
        if prerequisite['experiment_id']!='NCM-108':
            pred=ROOT/f"experiment-manifests/{prerequisite['experiment_id']}.json"
            require(receipt.get('manifest_sha256')==sha256(pred),'prerequisite lineage mismatch')
    else:require(pending,f'missing prerequisite {marker}')
    return m

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--pending',action='store_true');a=p.parse_args()
    m=validate(a.manifest,pending=a.pending)
    print(json.dumps({'status':'VALID','experiment_id':m['experiment_id'],'manifest_sha256':sha256(a.manifest)}))
