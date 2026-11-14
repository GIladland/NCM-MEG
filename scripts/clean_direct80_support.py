"""Exact clean205 continuation from epoch60 to80; fixed original LR floor."""
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_clean_direct import sha
from submit_joint_lexical import save
from supervise_registered_overnight import checkpoint_cursor
from clean_direct_extension_support import original_schedule_ratio, UNCHANGED

OUT = ROOT / 'campaign-status/clean_direct80_20261107'
START, TARGET = 84900, 113200
ENDS = [START, 90000, 95000, 100000, 105000, 110000, TARGET]


def previous_endpoint(end):
    if end not in ENDS[1:]:
        raise ValueError('Unregistered80-epoch segment')
    return ENDS[ENDS.index(end)-1]


def validate(path, pending=False):
    path = Path(path); m = json.loads(path.read_text())
    r = json.loads((OUT / 'registration.json').read_text())
    if sha(path) != r['manifest_sha256']:
        raise ValueError('80-epoch manifest drift')
    for rel, digest in r['source_sha256'].items():
        if sha(ROOT / rel) != digest:
            raise ValueError('80-epoch source drift: ' + rel)
    parent = ROOT / 'experiment-manifests/NCM-205.json'
    if sha(parent) != r['parent_manifest_sha256']:
        raise ValueError('60-epoch parent manifest changed')
    from clean_direct_extension_support import validate as validate60
    base = validate60(parent, pending=False)
    expected = {'experiment_id': 'NCM-205', 'manifest': str(parent), 'manifest_sha256': sha(parent),
        'resume': str(ROOT / 'artifacts/NCM-205/resume.pt'), 'result': str(ROOT / 'artifacts/NCM-205/result.json')}
    if m['lineage_parent'] != expected or m['artifact_root'] != str(ROOT / 'artifacts/NCM-226'):
        raise ValueError('Unapproved fitted parent/output root')
    init = {'kind': 'exact_full_state_continuation', 'parent': 'NCM-205 completed84900-update60-epoch state',
        'ancestral_initialization': base['initialization'], 'foreign_fitted_ancestors_allowed': False}
    if m['initialization'] != init:
        raise ValueError('Continuation ancestry changed')
    for key in UNCHANGED:
        if m[key] != base[key]:
            raise ValueError('Scientific recipe changed: ' + key)
    if (m['experiment_id'] != 'NCM-226' or m['campaign'] != 'clean_direct80_v1'
            or m['stage'] != '3-direct-extension80epochs'
            or m['completion_gate'] != {'optimizer_updates': TARGET, 'early_stopping': False, 'evaluation_updates': []}
            or m['scheduler_segments']['segment_end_updates'] != ENDS[1:]
            or m['extension']['original_cosine_horizon_updates'] != 60000
            or m['extension']['completed_epoch_target'] != 80
            or m['extension']['additional_updates'] != TARGET-START
            or m['extension']['updates_per_complete_epoch'] != 1415
            or 80 * 1415 != TARGET):
        raise ValueError('80-epoch budget/schedule changed')
    from brainncm.wandb_validation_contract import validate_manifest
    validate_manifest(m)
    result = json.loads(Path(expected['result']).read_text())
    if (result['status'] != 'COMPLETED_HISTORICAL_DIAGNOSTIC' or result['updates_completed'] != START
            or result['manifest_sha256'] != sha(parent)):
        raise ValueError('Original60 completed epochs not preserved')
    cursor = checkpoint_cursor(expected['resume'], sha(parent), START, 'updates')
    if cursor['update'] != START or cursor['epoch'] != 60 or cursor['cursor'] != 0:
        raise ValueError('Parent must be exactly the completed60-epoch state')
    return m


def validate_resume_payload(state, manifest_hash, manifest):
    required = {'conformer', 'bridge', 'ncm', 'optimizer', 'scheduler', 'python_rng', 'numpy_rng',
        'torch_rng', 'cuda_rng', 'order', 'cursor', 'update', 'epoch'}
    if not required <= state.keys() or not state['optimizer'].get('state'):
        raise ValueError('Incomplete optimizer/RNG/cursor state')
    own = state.get('manifest_sha256') == manifest_hash and START <= state['update'] <= TARGET
    parent = (state.get('manifest_sha256') == manifest['lineage_parent']['manifest_sha256']
              and state['update'] == START and state['epoch'] == 60 and state['cursor'] == 0)
    if not (own or parent):
        raise ValueError('Wrong continuation lineage/cursor')


def seal_parent_checkpoint(parent, output, parent_hash, extension_hash):
    parent, output = Path(parent), Path(output)
    cursor = checkpoint_cursor(parent, parent_hash, START, 'updates')
    if cursor['update'] != START or cursor['epoch'] != 60 or cursor['cursor'] != 0:
        raise ValueError('Incomplete60-epoch parent')
    digest = sha(parent); output.mkdir(parents=True, exist_ok=True)
    seal_path = output / 'parent_seal.json'; destination = output / 'resume.pt'
    if seal_path.exists():
        seal = json.loads(seal_path.read_text())
        if (seal['parent_checkpoint_sha256'] != digest or seal['parent_manifest_sha256'] != parent_hash
                or seal['extension_manifest_sha256'] != extension_hash):
            raise ValueError('Parent seal changed')
        try:
            child = checkpoint_cursor(destination, parent_hash, START, 'updates')
        except ValueError:
            child = checkpoint_cursor(destination, extension_hash, TARGET, 'updates')
            if child['update'] < START:
                raise ValueError('Continuation regressed')
        else:
            if child['update'] != START or sha(destination) != digest:
                raise ValueError('Initial child state changed')
    else:
        if not destination.exists():
            os.link(parent, destination)
        if sha(destination) != digest or sha(parent) != digest:
            raise ValueError('Exact parent handoff changed')
        seal = {'parent_checkpoint': str(parent), 'parent_checkpoint_sha256': digest,
            'parent_manifest_sha256': parent_hash, 'extension_manifest_sha256': extension_hash,
            'source_cursor': cursor, 'mode': 'Exact bytes; all optimizer/RNG/order/cursor state retained; atomic child saves preserve parent.'}
        save(seal_path, seal)
    marker = output / 'SEGMENT_084900.json'
    if not marker.exists():
        save(marker, {'status': 'SEGMENT_COMPLETE', 'updates_completed': START,
            'manifest_sha256': extension_hash, 'parent_checkpoint_sha256': digest, 'handoff_only': True})
    else:
        d = json.loads(marker.read_text())
        if d['manifest_sha256'] != extension_hash or d['updates_completed'] != START:
            raise ValueError('Handoff marker changed')
    return seal
