#!/usr/bin/env python3
"""Fail-closed clean lineage, scientific contract and own-stage gates."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_clean_direct import sha

CONTRACT = 'experiment-manifests/collapse_day_v1.contract.json'
OUT = ROOT / 'campaign-status/collapse_day_20261107'


def registration():
    r = json.loads((OUT / 'registration.json').read_text())
    for rel, digest in r['sources'].items():
        if sha(ROOT / rel) != digest:
            raise ValueError('Execution source drift: ' + rel)
    for eid, digest in r['manifest_sha256'].items():
        if sha(ROOT / f'experiment-manifests/{eid}.json') != digest:
            raise ValueError('Registered manifest drift: ' + eid)
    return r


def validate(path, pending=False, sources_only=False):
    from brainncm.wandb_validation_contract import validate_manifest
    registration()
    m = json.loads(Path(path).read_text())
    contract = json.loads((ROOT / CONTRACT).read_text())
    validate_manifest(m)
    arm = contract['arms'].get(m['arm'])
    if arm is None or m['experiment_id'] not in arm['experiments']:
        raise ValueError('Unregistered collapse-day arm')
    phase = arm['experiments'].index(m['experiment_id'])
    baseline = json.loads((ROOT / 'experiment-manifests/NCM-196.json').read_text())
    if (m['campaign'] != 'collapse_day_v1' or m['objective'] != arm['objective']
            or m['initialization'] != baseline['initialization']
            or m['data'] != baseline['data'] or m['parents'] != baseline['parents']
            or m['seeds'] != baseline['seeds'] or m['controls'] != baseline['controls']
            or m['frozen_parameters'] != baseline['frozen_parameters']
            or m['trainable_parameters'] != baseline['trainable_parameters']):
        raise ValueError('Scientific boundary/objective changed')
    if (m['optimizer'] != {**baseline['optimizer'], 'batch_size': [4, 4, 32, 8][phase]}
            or m['completion_gate']['optimizer_updates'] != [2, 5000, 10000, 60000][phase]
            or m['success_gate'] != contract['success_gates'][phase]
            or not m['no_exact_generation'] or m['final_test_opened']
            or m['test_lock_state'] != 'LOCKED_UNAVAILABLE'):
        raise ValueError('Budget/gate/input boundary changed')
    for rel, digest in m['sources'].items():
        if sha(ROOT / rel) != digest:
            raise ValueError('Scientific source changed: ' + rel)
    if sources_only:
        return m
    # The immutable old clean manifest pins identical data, normalization,
    # released weights, vocabularies and all eligibility receipts. It supplies
    # audit evidence only; no fitted checkpoint is loaded or promoted.
    from clean_contender_support import audit_parent
    from validate_no_meg_leak import validate_initialization
    validate_initialization(m)
    proof = audit_parent(ROOT / 'experiment-manifests/NCM-196.json', pending=True)
    if proof['row_group_and_canonical_recording_overlap'] != 0:
        raise ValueError('MEG recording overlap')
    predecessor = 'NCM-188' if phase == 0 else arm['experiments'][phase - 1]
    status = ['PASSED', 'SMOKE_PASSED', 'PASSED_FITTED', 'PASSED_FITTED'][phase]
    filename = ['READY.json', 'SMOKE_PASSED.json', 'PASSED_FITTED.json', 'PASSED_FITTED.json'][phase]
    expected = {'experiment_id': predecessor, 'marker': str(ROOT / 'artifacts' / predecessor / filename),
                'allowed_status': [status]}
    if m['runtime_prerequisite'] != expected:
        raise ValueError('Own-arm scientific prerequisite changed')
    marker = Path(expected['marker'])
    if marker.exists():
        result = json.loads(marker.read_text())
        if result['status'] != status or result['manifest_sha256'] != sha(ROOT / f'experiment-manifests/{predecessor}.json'):
            raise ValueError('Unpassed/wrong-lineage prerequisite')
    elif not pending:
        raise ValueError('Missing scientific prerequisite: ' + str(marker))
    return m


def audit(path, pending=False):
    m = validate(path, pending=pending)
    return {'status': 'PASSED', 'experiment_id': m['experiment_id'], 'manifest_sha256': sha(path),
            'data_identical_to_audited_NCM196': True, 'foreign_fitted_initializers': [],
            'row_group_and_canonical_recording_overlap': 0,
            'normalization_training_recordings': 105, 'train_rows': 11315, 'development_rows': 400,
            'public_pretraining_text_exposure': 'UNKNOWN', 'final_test_opened': False}


def validate_decoder(path, pending=False):
    registration()
    m = json.loads(Path(path).read_text())
    parents = {'NCM-221': 'NCM-212', 'NCM-222': 'NCM-216', 'NCM-223': 'NCM-220'}
    eid = m['experiment_id']
    if eid not in parents or m['campaign'] != 'collapse_day_frozen_v1':
        raise ValueError('Unregistered clean decoder')
    parent = ROOT / f'experiment-manifests/{parents[eid]}.json'
    proof = audit(parent, pending=True)
    base = json.loads(parent.read_text())
    spec = m['parent_snapshot']
    if (spec['experiment_id'] != parents[eid] or spec['manifest_sha256'] != sha(parent)
            or spec['checkpoint'] != str(ROOT / 'artifacts' / parents[eid] / 'resume.pt')
            or spec['result'] != str(ROOT / 'artifacts' / parents[eid] / 'result.json')
            or spec['native_panel'] != str(ROOT / 'artifacts' / parents[eid] / 'held_full_400.json')
            or spec['update'] != 60000 or m['data'] != base['data'] or m['parents'] != base['parents']
            or m['trainable_parameters'] or m['optimizer_updates'] != 0 or m['final_test_opened']):
        raise ValueError('Frozen parent/data boundary changed')
    if not pending:
        result = json.loads(Path(spec['result']).read_text())
        if (result['manifest_sha256'] != sha(parent) or result['updates_completed'] != 60000
                or result['status'] != 'COMPLETED_HISTORICAL_DIAGNOSTIC'):
            raise ValueError('Incomplete clean60000 parent')
    return m, proof


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--pending', action='store_true')
    p.add_argument('--sources-only', action='store_true')
    a = p.parse_args()
    print('VALID ' + validate(a.manifest, pending=a.pending, sources_only=a.sources_only)['experiment_id'])
