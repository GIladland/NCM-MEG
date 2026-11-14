#!/usr/bin/env python3
"""Bounded, user-authorized removal of obsolete BrainNCM checkpoint files."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path('/data/engs-pnpl/glandau/BrainNCM')
ART = ROOT / 'artifacts'
BASELINES = {
    'NCM-069/resume.pt': 'retained direct baseline lineage endpoint',
    'NCM-050/epoch_040.pt': 'best reusable legacy baseline snapshot',
    'NCM-050/epoch_050.pt': 'legacy fixed endpoint model',
    'NCM-050/resume.pt': 'legacy baseline full state',
}
# Latest valid continuation state is essential to the already authorized work.
ACTIVE = {'NCM-088', 'NCM-094', 'NCM-099', 'NCM-103'}

def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)

def signature(path):
    s = path.lstat()
    return {'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns,
            'inode': s.st_ino, 'device': s.st_dev, 'links': s.st_nlink}

def unchanged(path, row):
    # ARC login hosts assign different local device numbers to the same NFS
    # mount. File identity/size/mtime/link count must agree across hosts.
    current = signature(path)
    return all(current[k] == row[k] for k in current if k != 'device')

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def plan():
    reasons = {str(ART / p): [r] for p, r in BASELINES.items()}
    queue = subprocess.check_output(
        ['squeue', '--clusters=htc', '-h', '-u', 'glandau', '-o', '%i|%j|%T|%R'], text=True)
    active = set(ACTIVE)
    for line in queue.splitlines():
        fields = line.split('|')
        match = re.search(r'[Nn][Cc][Mm]-?(\d{3})', fields[1])
        if match:
            active.add('NCM-' + match.group(1))
    manifests = sorted((ROOT / 'experiment-manifests').glob('NCM-*.json'))
    for path in manifests:
        if path.stem not in active | {'NCM-069', 'NCM-050'}:
            continue
        data = json.loads(path.read_text())
        # Retain every immutable initialization/parent checkpoint, even for an
        # older queued arm. Never rewrite manifests to make deletion pass.
        for key in ('parents', 'lineage_parent', 'initialization', 'warm_start'):
            for value in strings(data.get(key, {})):
                if value.startswith(str(ART) + '/') and value.endswith(('.pt', '.pth', '.ckpt', '.safetensors')):
                    reasons.setdefault(value, []).append(f'{path.name}:{key}')
    keep, delete = [], []
    for directory in sorted(ART.iterdir()):
        if not directory.is_dir() or directory.is_symlink() or not re.fullmatch(r'NCM-\d{3}', directory.name):
            continue
        for p in sorted(directory.rglob('*')):
            if p.is_symlink() or not p.is_file() or p.suffix not in {'.pt', '.pth', '.ckpt', '.safetensors'}:
                continue
            if p.resolve() != p or ART not in p.parents:
                raise RuntimeError(f'unsafe checkpoint path: {p}')
            why = list(reasons.get(str(p), []))
            if directory.name in active:
                why.append('running/queued experiment: preserve all current state')
            row = {'path': str(p), **signature(p)}
            if why:
                row['reasons'] = why
                keep.append(row)
            else:
                delete.append(row)
    return {'schema': 'brainncm_checkpoint_cleanup_v1',
            'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'authorization': 'User: clean all checkpoints other than our baselines',
            'scope': str(ART), 'queue': queue, 'preserve': keep, 'delete': delete,
            'delete_bytes': sum(r['bytes'] for r in delete),
            'policy': 'Only exact inventoried model checkpoint files; preserve baselines, immutable parents, running/queued state, all non-checkpoint artifacts and adjacent ELF.'}

def apply(receipt_path):
    r = json.loads(receipt_path.read_text())
    if r.get('applied') or r['scope'] != str(ART):
        raise RuntimeError('wrong/already applied plan')
    fresh = plan()
    fresh_allowed = {x['path'] for x in fresh['delete']}
    # Validate the complete list before deleting the first byte.
    for row in r['delete']:
        p = Path(row['path'])
        if str(p) not in fresh_allowed or not unchanged(p, row):
            raise RuntimeError(f'changed or newly required: {p}')
    protected = []
    for row in r['preserve']:
        p = Path(row['path'])
        if p.parts[len(ART.parts)] in ACTIVE:
            continue  # These can legitimately be replaced by a running writer.
        protected.append({'path': str(p), 'sha256': sha(p)})
    audit = ROOT / 'campaign-status' / 'checkpoint_cleanup_20261030'
    audit.mkdir(parents=True, exist_ok=True)
    out = audit / 'receipt.json'
    if out.exists():
        raise RuntimeError('existing audit: do not overwrite')
    r['preserved_sha256'] = protected
    r['applied'] = False
    r['deleted'] = []
    out.write_text(json.dumps(r, indent=2) + '\n')
    for row in r['delete']:
        p = Path(row['path'])
        if not unchanged(p, row):
            raise RuntimeError(f'checkpoint changed during cleanup: {p}')
        p.unlink()
        r['deleted'].append(row['path'])
        out.write_text(json.dumps(r, indent=2) + '\n')
    for row in protected:
        if sha(Path(row['path'])) != row['sha256']:
            raise RuntimeError('protected checkpoint changed')
    r['applied'] = True
    r['completed_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    r['df_after'] = subprocess.check_output(['df', '-h', str(ART)], text=True)
    out.write_text(json.dumps(r, indent=2) + '\n')
    print(json.dumps({'deleted_count': len(r['deleted']), 'deleted_bytes': r['delete_bytes'],
                      'preserved_count': len(r['preserve']), 'receipt': str(out),
                      'df_after': r['df_after']}))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply-plan', type=Path)
    args = parser.parse_args()
    if args.apply_plan:
        apply(args.apply_plan)
    else:
        print(json.dumps(plan(), indent=2))
