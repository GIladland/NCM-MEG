#!/usr/bin/env python3
"""Apply the user's existing cleanup policy only to completed fitted-stage weights."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path('/data/engs-pnpl/glandau/BrainNCM')
ART = ROOT / 'artifacts'
OUT = ROOT / 'campaign-status/checkpoint_cleanup_20261104'
CAPACITY = [121, 122, 123, 129, 130, 132, 133, 134, 142, 143, 144, 146, 147, 148, 151, 152, 153, 163, 164, 165]
EXTENSIONS = {'.pt', '.pth', '.ckpt', '.safetensors'}
BASELINES = ['NCM-069/resume.pt', 'NCM-050/epoch_040.pt', 'NCM-050/epoch_050.pt',
             'NCM-050/resume.pt', 'NCM-034/epoch_020.pt', 'NCM-124/resume.pt']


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
    return {'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns, 'inode': s.st_ino, 'links': s.st_nlink}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def inventory():
    queue = subprocess.check_output(['squeue', '--clusters=htc', '-u', 'glandau', '-h', '-o', '%i|%j|%T'], text=True)
    active = {'NCM-' + m.group(1) for row in queue.splitlines() for m in [re.search(r'NCM-?(\d{3})', row)] if m}
    protected = {ART / name for name in BASELINES}
    # Conservative: retain every explicit weight path in every scientific
    # manifest, including completed ancestors and future queued experiments.
    for p in (ROOT / 'experiment-manifests').glob('NCM-*.json'):
        for value in strings(json.loads(p.read_text())):
            if value.startswith(str(ART) + '/') and Path(value).suffix in EXTENSIONS:
                protected.add(Path(value))
    protected_inodes = {p.stat().st_ino for p in protected if p.is_file()}
    delete = []
    eligible = []
    for number in CAPACITY:
        eid = f'NCM-{number}'
        directory = ART / eid
        result = directory / 'result.json'
        if eid in active or not result.exists():
            continue
        d = json.loads(result.read_text())
        if d.get('status') not in {'SMOKE_PASSED', 'PASSED_FITTED'}:
            continue
        manifest = ROOT / f'experiment-manifests/{eid}.json'
        if d.get('manifest_sha256') != sha(manifest):
            raise ValueError('Completed-stage lineage differs: ' + eid)
        eligible.append(eid)
        for p in sorted(directory.rglob('*')):
            if p.is_symlink() or not p.is_file() or p.suffix not in EXTENSIONS:
                continue
            if p.resolve() != p or p in protected or p.stat().st_ino in protected_inodes:
                continue
            delete.append({'path': str(p), **signature(p), 'reason': 'Completed smoke/capacity stage; fresh full training does not promote fitted weights'})
    return {'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'authorization': 'Existing user instruction: clean all checkpoints other than our baselines; binding harness2026-10-30 cleanup policy',
            'scope': str(ART), 'queue': queue, 'eligible_completed_stages': eligible,
            'preserve_baselines': [str(ART / name) for name in BASELINES],
            'preserve_manifest_weight_paths': sorted(str(p) for p in protected),
            'delete': delete, 'delete_path_bytes': sum(x['bytes'] for x in delete),
            'free_bytes_before': shutil.disk_usage(ROOT).free,
            'policy': 'Only explicitly inventoried completed fitted-stage model files. Preserve every manifest weight path/inode, all active/queued stages, baselines and every nonweight artifact.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    a = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    plan = OUT / 'plan.json'
    if not a.apply:
        if plan.exists():
            raise FileExistsError('Plan exists; inspect it')
        r = inventory()
        r['source_sha256'] = sha(Path(__file__))
        plan.write_text(json.dumps(r, indent=2) + '\n')
        print(json.dumps({'plan': str(plan), 'files': len(r['delete']), 'path_GiB': r['delete_path_bytes'] / 2**30,
                          'eligible_stages': r['eligible_completed_stages']}))
        return
    receipt = OUT / 'receipt.json'
    if receipt.exists():
        raise FileExistsError('Cleanup receipt exists; inspect instead of repeating')
    r = json.loads(plan.read_text())
    if r['source_sha256'] != sha(Path(__file__)):
        raise ValueError('Cleanup source changed')
    fresh = {x['path']: x for x in inventory()['delete']}
    for row in r['delete']:
        if fresh.get(row['path']) != row:
            raise ValueError('File or live lineage changed: ' + row['path'])
    # Record and verify baseline hashes; deduplicate shared full-state inodes.
    baseline_hashes = {p: sha(Path(p)) for p in r['preserve_baselines'] if Path(p).exists()}
    latest = {x['path']: x for x in inventory()['delete']}
    if any(latest.get(row['path']) != row for row in r['delete']):
        raise ValueError('Live queue or protected parents changed while hashing baselines')
    r.update(applied=False, deleted=[], baseline_sha256_before=baseline_hashes)

    def save():
        receipt.write_text(json.dumps(r, indent=2) + '\n')

    save()
    for row in r['delete']:
        p = Path(row['path'])
        if signature(p) != {k: row[k] for k in signature(p)}:
            raise ValueError('File changed before unlink: ' + str(p))
        p.unlink()
        r['deleted'].append(row['path'])
        save()
    after = {p: sha(Path(p)) for p in baseline_hashes}
    if after != baseline_hashes:
        raise ValueError('Retained baseline hash changed')
    r.update(applied=True, baseline_sha256_after=after, free_bytes_after=shutil.disk_usage(ROOT).free,
             completed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save()
    print(json.dumps({'deleted': len(r['deleted']), 'path_GiB': r['delete_path_bytes'] / 2**30,
                      'free_GiB_after': r['free_bytes_after'] / 2**30, 'baseline_hashes_unchanged': True}))


if __name__ == '__main__':
    main()
