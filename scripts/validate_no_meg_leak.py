#!/usr/bin/env python3
"""Additional fail-closed audit for the immutable clean-direct registrations."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_clean_direct import sha, validate

RELEASED_WEIGHTS = {
    'generator.pt': 'f152f390253de886e46303654f01b9e7a2586e609ba3d6b5e86d5969903b1fd4',
    'tokenizer.pt': '1f806ddaf8e023d1933e95efeabcaaf99f795576c0a05045f1a0f9389ab34fa7',
}


def validate_initialization(manifest):
    """Reject renamed local checkpoints, not only names containing NCM034."""
    observed = {}
    for record in manifest['parents'].values():
        path = Path(record['path'])
        if path.suffix.lower() in {'.pt', '.pth', '.ckpt', '.safetensors', '.bin'}:
            if (path.name not in RELEASED_WEIGHTS or path.parent.name != 'xsum'
                    or record['sha256'] != RELEASED_WEIGHTS[path.name]):
                raise ValueError('Unapproved fitted ancestor: ' + str(path))
            observed[path.name] = record['sha256']
    if observed != RELEASED_WEIGHTS:
        raise ValueError('Incomplete released generator/VQ initialization')
    if manifest['data'].get('final_test_path') is not None:
        raise ValueError('Protected data route present')


def check_recordings(rows, groups, train, development):
    if set(train) & set(development):
        raise ValueError('MEG row overlap')
    if {groups[i] for i in train} & {groups[i] for i in development}:
        raise ValueError('MEG recording-group overlap')

    def identities(indices):
        values = set()
        for i in indices:
            path = Path(rows[i]['h5']).resolve(strict=True)
            stat = path.stat()
            values.add((stat.st_dev, stat.st_ino))
        return values

    if identities(train) & identities(development):
        # Reject the whole recording, including disjoint or overlapping windows.
        raise ValueError('MEG raw recording alias/window exposure')


def audit(path, *, pending=False):
    import numpy as np
    m = validate(path, pending=pending)
    validate_initialization(m)
    asset = Path(m['data']['assets'])
    stage0 = Path(m['data']['selection_root'])
    with np.load(asset / 'metadata.npz', allow_pickle=True) as meta:
        groups = [str(g) for g in meta['group']]
    train = np.load(stage0 / 'train_indices.npy').astype(int).tolist()
    development = np.load(asset / 'validation_indices.npy').astype(int).tolist()
    signals = json.loads((asset / 'signals.json').read_text())
    check_recordings(signals['rows'], groups, train, development)
    for selection, count in [('capacity4', 4), ('capacity32', 32)]:
        indices = np.load(stage0 / (selection + '_indices.npy')).astype(int).tolist()
        if len(indices) != count or not set(indices) <= set(train):
            raise ValueError('Capacity probe outside audited training split')
    original = json.loads((asset / 'audit.json').read_text())
    provenance = json.loads((stage0 / 'audit.json').read_text())
    if (len(train) != 11315 or len(development) != 400
            or original['normalization_recordings'] != 105
            or provenance['train_recordings'] != 105
            or original.get('confirmation_used_for_fitting') is not False
            or original.get('confirmation_used_for_selection') is not False):
        raise ValueError('Normalization/population/protected-data provenance drift')
    if 'training recordings only' not in signals['normalization']:
        raise ValueError('Unverified normalization source')
    # Normalization preparation is independently pinned by the scientific manifest.
    source = Path(m['parents']['normalization_preparation_source']['path']).read_text()
    if 'recording_paths = sorted({rows[int(index)]["h5"] for index in train})' not in source:
        raise ValueError('Normalization recording membership unverified')
    return {
        'status': 'PASSED', 'experiment_id': m['experiment_id'],
        'manifest_sha256': sha(path), 'train_rows': len(train),
        'development_rows': len(development), 'local_fitted_initialization_ancestors': [],
        'released_weight_sha256': RELEASED_WEIGHTS,
        'row_group_and_canonical_recording_overlap': 0,
        'raw_signal_values_read_by_audit': False,
        'normalization_training_recordings': 105,
        'public_pretraining_text_exposure': 'UNKNOWN',
        'final_test_opened': False,
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--pending', action='store_true')
    a = p.parse_args()
    print(json.dumps(audit(a.manifest, pending=a.pending), indent=2))
