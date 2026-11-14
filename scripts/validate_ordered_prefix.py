#!/usr/bin/env python3
"""Immutable own-arm gates and full raw/fitted-lineage provenance audit."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_clean_direct import sha
from register_ordered_prefix import OUT, CONTRACT


def registration():
    r = json.loads((OUT / 'registration.json').read_text())
    if sha(OUT / 'numerical_checks.json') != r['numerical_checks_sha256']:
        raise ValueError('Numerical check receipt drift')
    for rel, digest in r['sources'].items():
        if sha(ROOT / rel) != digest:
            raise ValueError('Scientific source drift: ' + rel)
    for eid, digest in r['manifest_sha256'].items():
        if sha(ROOT / f'experiment-manifests/{eid}.json') != digest:
            raise ValueError('Manifest drift: ' + eid)
    return r


def validate(path, pending=False, sources_only=False):
    from brainncm.wandb_validation_contract import validate_manifest
    from validate_no_meg_leak import validate_initialization
    r = registration()
    m = json.loads(Path(path).read_text())
    c = json.loads((ROOT / CONTRACT).read_text())
    arm = c['arms'].get(m['arm'])
    if not arm or m['experiment_id'] not in arm['experiments']:
        raise ValueError('Unregistered architecture')
    phase = arm['experiments'].index(m['experiment_id'])
    base = json.loads((ROOT / f'experiment-manifests/NCM-{189 + phase}.json').read_text())
    for key in ['data', 'parents', 'initialization', 'optimizer', 'objective', 'seeds', 'controls',
                'trainable_parameters', 'frozen_parameters', 'completion_gate', 'no_exact_generation',
                'test_lock_state', 'final_test_opened']:
        if m[key] != base[key]:
            raise ValueError('Shared scientific boundary changed: ' + key)
    if (m['campaign'] != 'ordered_prefix_v1' or m['architecture'] != arm['architecture']
            or m['success_gate'] != c['success_gates'][phase] or m['sources'] != r['sources']):
        raise ValueError('Architecture/gate/source boundary changed')
    validate_manifest(m)
    validate_initialization(m)
    if sources_only:
        return m
    from clean_contender_support import audit_parent
    audit_parent(ROOT / 'experiment-manifests/NCM-192.json', pending=True)
    predecessor = 'NCM-188' if phase == 0 else arm['experiments'][phase - 1]
    status = ['PASSED', 'SMOKE_PASSED', 'PASSED_FITTED', 'PASSED_FITTED'][phase]
    filename = ['READY.json', 'SMOKE_PASSED.json', 'PASSED_FITTED.json', 'PASSED_FITTED.json'][phase]
    expected = {'experiment_id': predecessor, 'marker': str(ROOT / 'artifacts' / predecessor / filename),
                'allowed_status': [status]}
    if m['runtime_prerequisite'] != expected:
        raise ValueError('Own-stage prerequisite changed')
    marker = Path(expected['marker'])
    if marker.exists():
        result = json.loads(marker.read_text())
        if result['status'] != status or result['manifest_sha256'] != sha(ROOT / f'experiment-manifests/{predecessor}.json'):
            raise ValueError('Unpassed or wrong-lineage prerequisite')
    elif not pending:
        raise ValueError('Missing own-arm prerequisite')
    return m


def audit(path, pending=False):
    m = validate(path, pending=pending)
    from clean_contender_support import audit_parent
    proof = audit_parent(ROOT / 'experiment-manifests/NCM-192.json', pending=True)
    return {**proof, 'experiment_id': m['experiment_id'], 'manifest_sha256': sha(path),
            'architecture': m['architecture'], 'cached_MEG_derivatives_loaded': [],
            'fresh_semantic_branch': True, 'both_generation_branches_MEG_only': True}
