#!/usr/bin/env python3
"""Fixed coarse decoders for the existing dual-word and full-margin baselines."""
import argparse
import copy
import datetime
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_clean_direct import sha
OUT = ROOT / 'campaign-status/collapse_day_20261107'
PAIRS = {224: 196, 225: 200}


def registration():
    r = json.loads((OUT / 'balanced_coarse_registration.json').read_text())
    for rel, digest in r['sources'].items():
        if sha(ROOT / rel) != digest:
            raise ValueError('Balanced coarse source drift: ' + rel)
    for eid, digest in r['manifest_sha256'].items():
        if sha(ROOT / f'experiment-manifests/{eid}.json') != digest:
            raise ValueError('Balanced coarse manifest drift')
    return r


def validate_decoder(path, pending=False):
    registration()
    from clean_contender_support import audit_parent
    m = json.loads(Path(path).read_text())
    number = int(m['experiment_id'].split('-')[1])
    if number not in PAIRS or m['campaign'] != 'balanced_loss_coarse_v1':
        raise ValueError('Unregistered balanced coarse decoder')
    parent = ROOT / f'experiment-manifests/NCM-{PAIRS[number]}.json'
    proof = audit_parent(parent, pending=pending)
    base = json.loads(parent.read_text()); spec = m['parent_snapshot']
    if (spec['manifest_sha256'] != sha(parent) or spec['update'] != 60000
            or m['data'] != base['data'] or m['parents'] != base['parents']
            or m['optimizer_updates'] != 0 or m['trainable_parameters'] or m['final_test_opened']):
        raise ValueError('Frozen baseline boundary changed')
    if not pending:
        result = json.loads(Path(spec['result']).read_text())
        if (result['manifest_sha256'] != sha(parent) or result['updates_completed'] != 60000
                or result['status'] != 'COMPLETED_HISTORICAL_DIAGNOSTIC'):
            raise ValueError('Incomplete baseline60000 parent')
    return m, proof


def register():
    from clean_contender_support import audit_parent
    template = json.loads((ROOT / 'experiment-manifests/NCM-206.json').read_text())
    files = {**template['sources'], 'scripts/balanced_loss_coarse.py': sha(__file__)}
    for number in PAIRS.values():
        files[f'experiment-manifests/NCM-{number}.json'] = sha(ROOT / f'experiment-manifests/NCM-{number}.json')
    r = {'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'authorization': 'Current user-authorized clean collapse/loss experiments; identical fixed decoding on their existing clean comparators.',
        'sources': files, 'manifest_sha256': {}, 'lineage_audits': [], 'final_test_opened': False}
    target = OUT / 'balanced_coarse_registration.json'
    if target.exists() or any((ROOT / f'experiment-manifests/NCM-{n}.json').exists() for n in PAIRS):
        raise FileExistsError('Immutable registration already exists')
    for number, parent_id in PAIRS.items():
        parent = ROOT / f'experiment-manifests/NCM-{parent_id}.json'
        r['lineage_audits'].append(audit_parent(parent, pending=True))
        base = json.loads(parent.read_text()); m = copy.deepcopy(template)
        m.update(experiment_id=f'NCM-{number}', campaign='balanced_loss_coarse_v1',
            registration_date=r['registered_at_utc'], user_authorization=r['authorization'], sources=files,
            principal_change=f'Apply exactly206 fixed code/repetition decoding to cleanNCM{parent_id}60000, zero updates.',
            baseline=f'NCM-{parent_id} native greedy; identical decoder comparison for clean loss arms.',
            data=base['data'], parents=base['parents'], artifact_root=str(ROOT / f'artifacts/NCM-{number}'),
            protocol_status='All original own-arm fitted prerequisites required; no203 waiver.')
        m['parent_snapshot'] = {**m['parent_snapshot'], 'experiment_id': f'NCM-{parent_id}',
            'manifest_sha256': sha(parent), 'checkpoint': str(ROOT / f'artifacts/NCM-{parent_id}/resume.pt'),
            'result': str(ROOT / f'artifacts/NCM-{parent_id}/result.json'),
            'native_panel': str(ROOT / f'artifacts/NCM-{parent_id}/held_full_400.json')}
        rid = f'ncm{number}-clean-coarse-code-repeat-s82'
        m['wandb'].update(run_id=rid, experiment_key=rid, run_name=f'Sherlock | clean coarse | NCM{parent_id}60k | seed82')
        p = ROOT / f'experiment-manifests/NCM-{number}.json'
        p.write_text(json.dumps(m, indent=2) + '\n'); r['manifest_sha256'][m['experiment_id']] = sha(p)
    target.write_text(json.dumps(r, indent=2) + '\n')
    print(json.dumps({'status': 'REGISTERED', 'frozen_comparators': PAIRS, 'optimizer_updates': 0}))


def build_source():
    s = (ROOT / 'scripts/evaluate_clean_coarse.py').read_text()
    for old, new in {
        "choices=['direct','content']": "choices=['196','200']",
        'from clean_contender_support import validate_decoder,registration':
            'from balanced_loss_coarse import validate_decoder,registration',
        "ids=[206] if a.pair=='direct' else [207,208]": "ids=[{'196':224,'200':225}[a.pair]]",
    }.items():
        if s.count(old) != 1:
            raise ValueError('Frozen decoder source site changed')
        s = s.replace(old, new)
    compile(s, 'balanced_loss_coarse', 'exec')
    return s


if __name__ == '__main__':
    if '--register' in sys.argv:
        register()
    elif '--build-only' in sys.argv:
        build_source(); print('VALID identical206 frozen baseline decoder')
    else:
        ns = {'__name__': 'balanced_loss_coarse_runtime', '__file__': str(__file__)}
        exec(compile(build_source(), 'balanced_loss_coarse_runtime', 'exec'), ns)
        ns['main']()
