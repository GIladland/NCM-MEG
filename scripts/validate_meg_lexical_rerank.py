#!/usr/bin/env python3
"""Fail-closed preflight for the fixed, frozen NCM-136/137 decoding pair."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path('/data/engs-pnpl/glandau/BrainNCM')
sys.path.insert(0,str(ROOT))
from brainncm.wandb_validation_contract import PROJECT, SCHEMA, TRAJECTORY_GROUP


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def validate(path, *, update=None, local_sources_only=False, pending=False):
    m = json.loads(Path(path).read_text())
    if m['experiment_id'] not in {'NCM-136','NCM-137'} or m['campaign'] != 'meg_lexical_rerank_v1':
        raise ValueError('unregistered candidate-ranking experiment')
    parent_path = ROOT/'experiment-manifests/NCM-124.json'
    parent = json.loads(parent_path.read_text())
    if sha(parent_path) != m['parent_manifest_sha256']: raise ValueError('parent manifest changed')
    if m['data'] != parent['data'] or m['controls'] != parent['controls']: raise ValueError('data/control boundaries changed')
    if not m['no_exact_generation'] or m['test_lock_state'] != 'LOCKED_UNAVAILABLE': raise ValueError('generation/test boundary')
    if m['trainable_parameters'] or m['optimizer']['optimizer_updates'] != 0: raise ValueError('frozen decoding cannot train')
    expected = {'checkpoint_updates':[30000,60000], 'cfg_scales':[0.,.5,1.,2.],
                'code_weight':.25,'repetition_weight':1.,'lexical_weight':1. if m['experiment_id']=='NCM-137' else 0.,
                'lexical_reference':'head_on_training_mean_prediction',
                'pool_size':4,'tie_break':'earliest_scale','prediction_batch_size':16,
                'generation_batch_size':16,'target_inputs':False}
    if m['decoding'] != expected: raise ValueError('unregistered ranking recipe')
    w = m['wandb']
    eid = m['experiment_id'].split('-')[1]
    run_id = f'ncm{eid}-'+('meg-lexical-rank-s82' if eid=='137' else 'code-repeat-rank-s82')
    if any(w[k] != v for k,v in {'project':PROJECT,'group':TRAJECTORY_GROUP,'schema':SCHEMA,
        'run_id':run_id,'experiment_key':run_id,'phase':'frozen_decoding_snapshots',
        'entry_role':'shared_experiment_run','resume':'allow_exact_identity_only',
        'trajectory_panel':'validation400','trajectory_frequency':'fixed_checkpoint_updates',
        'step_metric':'checkpoint_update','publish_gate_trajectory':False}.items()):
        raise ValueError('one-entry decoding W&B contract changed')
    for name, record in m['parents'].items():
        source = Path(record['path'])
        if local_sources_only:
            try: relative = source.relative_to(REMOTE)
            except ValueError: continue
            if relative.parts[0] not in {'scripts','brainncm','submit-jobs','experiment-manifests'}: continue
            source = ROOT/relative
        if not source.is_file() or sha(source) != record['sha256']: raise ValueError('changed parent: '+name)
    if local_sources_only: return m
    from validate_content_word_auxiliary import validate as validate_parent
    validate_parent(parent_path)
    for eid, status in [('NCM-121','SMOKE_PASSED'),('NCM-122','PASSED_FITTED'),('NCM-123','PASSED_FITTED')]:
        receipt = json.loads((ROOT/f'artifacts/{eid}/{status}.json').read_text())
        if receipt['status'] != status or receipt['manifest_sha256'] != sha(ROOT/f'experiment-manifests/{eid}.json'):
            raise ValueError('parent gate missing or wrong lineage')
    if update is None:
        if pending: return m
        raise ValueError('runtime requires a declared checkpoint')
    if update not in expected['checkpoint_updates']: raise ValueError('unregistered parent update')
    seal_path = ROOT/f'artifacts/meg_lexical_rerank_v1/update_{update:06d}/seal.json'
    if not seal_path.is_file():
        if pending: return m
        raise ValueError('parent snapshot is not sealed')
    seal = json.loads(seal_path.read_text())
    if (seal['update'] != update or seal['parent_manifest_sha256'] != m['parent_manifest_sha256']
            or seal['source_job_state'] != 'COMPLETED' or seal['final_test_opened']):
        raise ValueError('wrong parent seal')
    if Path(seal['checkpoint_path']) != seal_path.parent/'parent.pt': raise ValueError('unregistered checkpoint path')
    if sha(Path(seal['checkpoint_path'])) != seal['checkpoint_sha256']: raise ValueError('sealed checkpoint changed')
    if sha(Path(seal['endpoint_marker'])) != seal['endpoint_marker_sha256']: raise ValueError('endpoint marker changed')
    return m


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True,type=Path); p.add_argument('--update',type=int)
    p.add_argument('--pending',action='store_true'); p.add_argument('--local-sources-only',action='store_true')
    a = p.parse_args(); m = validate(a.manifest,update=a.update,pending=a.pending,local_sources_only=a.local_sources_only)
    print('VALID '+m['experiment_id'])
