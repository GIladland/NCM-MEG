"""Fail-closed preflight for the prepared NCM-128--135 loss pair."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path('/data/engs-pnpl/glandau/BrainNCM')
sys.path.insert(0, str(ROOT))
from brainncm.wandb_validation_contract import validate_manifest, validate_manifest_set


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate(path, pending=False, local_sources_only=False):
    m = json.loads(Path(path).read_text())
    number = int(m['experiment_id'].split('-')[1])
    if not 128 <= number <= 135 or m['campaign'] != 'soft_prefix_loss_pair_v1':
        raise ValueError('unregistered loss-pair experiment')
    phase = (number - 128) % 4
    combined = number >= 132
    base = json.loads((ROOT / f'experiment-manifests/NCM-{121+phase:03d}.json').read_text())
    for key in ['optimizer', 'controls', 'seeds', 'frozen_parameters', 'data',
                'initialization', 'completion_gate', 'success_gate']:
        if m[key] != base[key]:
            raise ValueError(f'paired recipe changed: {key}')
    if m['stage'] != base['stage'].replace('-content-word-', '-soft-prefix-loss-'):
        raise ValueError('unregistered stage')
    expected = {
        'kind': 'soft_prefix_likelihood_margin_with_optional_content',
        'margin_weight': .20, 'nll_gap': .20,
        'content_weight': .20 if combined else 0.,
        'negative_assignment': 'one_position_roll_of_non_dropped_batch_rows',
        'margin_dropout': 'NCM_eval_mode_autograd_enabled_both_branches',
        'minimum_document_frequency': 2, 'head_seed': 10082,
        'dropped_rows': 'excluded',
    }
    if m['objective'] != expected:
        raise ValueError('unregistered loss recipe')
    if m['no_exact_generation'] is not True or m['test_lock_state'] != 'LOCKED_UNAVAILABLE':
        raise ValueError('generation or test boundary changed')
    expected_groups = ['fresh conformer', 'NCM-034 ADASoftPrefix bridge',
                       'NCM-034 next-concept transformer']
    if combined:
        expected_groups += ['training-only384-to-vocabulary strict-word auxiliary head']
    if m['trainable_parameters'] != expected_groups:
        raise ValueError('trainable groups changed')
    if phase == 3 and m['scheduler_segments']['segment_end_updates'] != list(range(5000,60001,5000)):
        raise ValueError('full budget or segments changed')
    validate_manifest(m)
    siblings = [json.loads((ROOT / f'experiment-manifests/NCM-{n:03d}.json').read_text())
                for n in range(128,136)]
    validate_manifest_set(siblings)
    for sibling in siblings:
        n = int(sibling['experiment_id'].split('-')[1])
        endpoint = 131 if n < 132 else 135
        expected_id = ('ncm131-soft-prefix-margin-s82' if n < 132 else
                       'ncm135-soft-prefix-margin-content-s82')
        if sibling['wandb']['run_id'] != expected_id:
            raise ValueError(f'wrong W&B identity for arm ending {endpoint}')
    # Local preparation checks every project source and manifest without reading
    # remote datasets or claiming a runtime data preflight passed.
    for name, record in m['parents'].items():
        source = Path(record['path'])
        if local_sources_only:
            try:
                relative = source.relative_to(REMOTE)
            except ValueError:
                continue
            if relative.parts[0] not in {'brainncm', 'scripts', 'submit-jobs', 'experiment-manifests'}:
                continue
            source = ROOT / relative
        if not source.is_file() or sha(source) != record['sha256']:
            raise ValueError(f'changed parent: {name}')
    if local_sources_only:
        return m
    ready_path = Path(m['data']['selection_root']) / 'READY.json'
    ready = json.loads(ready_path.read_text())
    if ready['status'] != 'PASSED':
        raise ValueError('unpassed original data audit')
    for name, digest in ready['files'].items():
        if sha(ready_path.parent / name) != digest:
            raise ValueError('training selection changed')
    vocabulary = json.loads(Path(m['data']['vocabulary_path']).read_text())
    if (vocabulary['validation_used_for_vocabulary'] or vocabulary['test_opened']
            or vocabulary['training_rows'] != 11315
            or vocabulary['train_indices_sha256'] != m['parents']['raw_train_indices']['sha256']):
        raise ValueError('lexical vocabulary boundary changed')
    prerequisite = m['runtime_prerequisite']
    marker = Path(prerequisite['marker'])
    if marker.exists():
        receipt = json.loads(marker.read_text())
        if receipt.get('status') not in prerequisite['allowed_status']:
            raise ValueError('scientific prerequisite failed')
        if phase and receipt.get('manifest_sha256') != sha(
                ROOT / f'experiment-manifests/NCM-{number-1:03d}.json'):
            raise ValueError('prerequisite lineage changed')
    elif not pending:
        raise ValueError('missing scientific prerequisite')
    return m


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--pending', action='store_true')
    parser.add_argument('--local-sources-only', action='store_true')
    args = parser.parse_args()
    m = validate(args.manifest, args.pending, args.local_sources_only)
    print(json.dumps({'experiment_id': m['experiment_id'],
                     'status': 'PREPARED_LOCAL_SOURCES' if args.local_sources_only else 'VALID'}))
