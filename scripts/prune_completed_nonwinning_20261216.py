"""Prune verified nonwinning epoch weights from explicitly named completed runs."""
from contextlib import ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys

from brainncm.checkpoint_metadata_20261128 import read_metadata
from propose_early_checkpoint_storage_20261211 import metrics, sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'campaign-status/checkpoint_pruning_v3_20261216'
LOCK = ROOT / 'campaign-status/no_ada_20261111/dispatcher.lock'
REF = re.compile(r'(NCM-\d+)/model_epoch_(\d+)\.pt')
EXCLUDED = {'NCM-539'}
SELECTED = {'NCM-479': {38}, 'NCM-520': {31}, 'NCM-523': {32}, 'NCM-526': {28},
            'NCM-527': {35}, 'NCM-528': {22}, 'NCM-529': {40, 41, 50}, 'NCM-530': {38},
            'NCM-531': {34}}


def read(path):
    return json.loads(path.read_text())


def save(name, payload):
    path = OUT / name
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def identity(path):
    info = path.lstat()
    assert stat.S_ISREG(info.st_mode) and path.resolve() == path and info.st_uid == os.getuid(), path
    return [info.st_ino, info.st_size, info.st_mtime_ns, info.st_nlink]


def references():
    folders = [ROOT / key for key in ('experiment-plans', 'experiment-manifests', 'scripts')]
    registrations = sorted(path for pattern in ('*/registration.json', '*/contribution_registration.json',
                           '*/selection.json', '*/protocol.json', '*/submission.json')
                           for path in (ROOT / 'campaign-status').glob(pattern))
    args = ['grep', '-rEoh', '--include=*.json', '--include=*.md', '--include=*.py',
            'NCM-[0-9]+/model_epoch_[0-9]+[.]pt', *map(str, [*folders, *registrations])]
    p = subprocess.run(args, text=True, capture_output=True, timeout=180)
    assert p.returncode in (0, 1), p.stderr
    return {(name, int(epoch)) for name, epoch in REF.findall(p.stdout)}


def scored(panel):
    result = metrics(panel)
    # Preserve maxima on recorded generated/overlap lexical measures even in
    # cohorts whose reports do not use the same full telemetry contract.
    for name, value in panel['secondary_metrics']['matched'].items():
        if isinstance(value, (float, int)) and math.isfinite(value):
            if name in ('rouge1', 'rouge2', 'rougeL', 'bleu1', 'bleu2', 'bleu4',
                        'all_word_macro_precision', 'all_word_macro_recall'):
                result[name] = value
    assert all(math.isfinite(value) for value in result.values())
    return result


def peaks(panels, available):
    keep = set()
    for group in panels[next(iter(panels))]:
        for key in panels[next(iter(panels))][group]:
            series = {epoch: groups[group][key] for epoch, groups in panels.items()}
            if max(series.values()) - min(series.values()) <= 1e-12:
                continue
            for candidates in (set(series), available):
                top = max(series[epoch] for epoch in candidates)
                keep.update(epoch for epoch in candidates if abs(series[epoch] - top) <= 1e-12)
    return keep


def inspect_run(name, references):
    assert re.fullmatch(r'NCM-\d{3}', name) and name not in EXCLUDED
    folder = ROOT / 'artifacts' / name
    manifest = ROOT / 'experiment-manifests' / (name + '.json')
    result = read(folder / 'result.json')
    end = re.fullmatch(r'COMPLETED_FIXED(\d+)', result['status'])
    if not end or not manifest.is_file():
        raise ValueError('Run lacks fixed-budget completion')
    final = int(end.group(1))
    manifest_hash = sha(manifest)
    assert result['manifest_sha256'] == manifest_hash and result['epoch'] == final
    weights = {int(p.stem.rsplit('_', 1)[-1]): p for p in folder.glob('model_epoch_*.pt')}
    if len(weights) < 6:
        raise ValueError('Fewer than six retained weights')
    panel_data, panel_paths = {}, {}
    for path in sorted(folder.glob('validation*_native_epoch_*.json')):
        panel = read(path)
        epoch = panel['epoch']
        assert epoch not in panel_data and panel['manifest_sha256'] == manifest_hash
        panel_data[epoch] = {'pooled': scored(panel), **{g: scored(p) for g, p in panel['per_group'].items()}}
        panel_paths[epoch] = path
    assert set(panel_data) == set(range(1, final + 1)) and final in weights
    first = panel_data[1]
    assert all({g: set(v) for g, v in row.items()} == {g: set(v) for g, v in first.items()}
               for row in panel_data.values())
    keep = peaks(panel_data, set(weights)) | {final, max(weights)} | SELECTED.get(name, set())
    keep.update(epoch for run, epoch in references if run == name)
    candidates = []
    for epoch, path in sorted(weights.items()):
        if epoch in keep:
            continue
        signature = identity(path)
        if signature[-1] != 1:
            continue
        record, inode = read_metadata(path)
        panel = read(panel_paths[epoch])
        assert inode == signature[0] and (record['epoch'], record['manifest_sha256']) == (epoch, manifest_hash)
        assert record['model_state_sha256'] == panel['model_state_sha256']
        row = read(path.with_suffix('.identity.json'))
        assert (row['checkpoint'], row['bytes'], row['model_state_sha256']) == (
            str(path), signature[1], record['model_state_sha256'])
        candidates.append({'run': name, 'epoch': epoch, 'path': str(path), 'signature': signature,
                           'panel_sha256': sha(panel_paths[epoch]), 'panel': str(panel_paths[epoch])})
    protected = {str(path): identity(path) for epoch, path in weights.items() if epoch not in {c['epoch'] for c in candidates}}
    for path in (folder / 'resume.pt', folder / 'result.json'):
        if path.exists():
            protected[str(path)] = identity(path)
    return {'run': name, 'keep_epochs': sorted(keep), 'candidates': candidates, 'protected': protected,
            'manifest': str(manifest), 'manifest_sha256': manifest_hash}


def propose(names):
    OUT.mkdir(exist_ok=False, mode=0o700)
    refs = references()
    runs, skipped = [], {}
    for name in names:
        try:
            run = inspect_run(name, refs)
            runs.append(run)
            print(name, len(run['candidates']), flush=True)
        except (AssertionError, ValueError, OSError, KeyError) as error:
            skipped[name] = f'{type(error).__name__}: {error}'
            print(name, 'skipped', skipped[name], flush=True)
    candidates = [row for run in runs for row in run['candidates']]
    save('proposal.json', {'runs': runs, 'skipped': skipped, 'source_sha256': sha(Path(__file__)),
                           'candidate_count': len(candidates),
                           'candidate_bytes': sum(row['signature'][1] for row in candidates)})


def apply(digest):
    proposal = OUT / 'proposal.json'
    assert sha(proposal) == digest and not (OUT / 'receipt.json').exists()
    plan = read(proposal)
    assert plan['source_sha256'] == sha(Path(__file__))
    entries = [row for run in plan['runs'] for row in run['candidates']]
    assert entries and len(entries) == plan['candidate_count']
    assert sum(row['signature'][1] for row in entries) == plan['candidate_bytes']
    with ExitStack() as stack:
        lock = stack.enter_context(LOCK.open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX)
        refs = references()
        for run in plan['runs']:
            if not run['candidates']:
                continue
            name = run['run']
            assert name not in EXCLUDED
            writer = ROOT / 'artifacts' / name / 'writer.lock'
            file_lock = stack.enter_context(writer.open('r+b'))
            fcntl.flock(file_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert sha(Path(run['manifest'])) == run['manifest_sha256']
            assert all(identity(Path(path)) == sig for path, sig in run['protected'].items())
        for row in entries:
            path = ROOT / 'artifacts' / row['run'] / f'model_epoch_{row["epoch"]:03d}.pt'
            assert str(path) == row['path'] and identity(path) == row['signature']
            assert row['signature'][-1] == 1 and (row['run'], row['epoch']) not in refs
            assert sha(Path(row['panel'])) == row['panel_sha256']
        receipt = {'status': 'APPLYING', 'proposal_sha256': digest, 'removed': [],
                   'free_before_bytes': shutil.disk_usage(ROOT).free}
        save('receipt.json', receipt)
        for row in entries:
            path = Path(row['path'])
            assert identity(path) == row['signature']
            path.unlink()
            receipt['removed'].append({'path': row['path'], 'bytes': row['signature'][1]})
            save('receipt.json', receipt)
        for run in plan['runs']:
            assert all(identity(Path(path)) == sig for path, sig in run['protected'].items())
        receipt.update(status='COMPLETED', removed_bytes=plan['candidate_bytes'],
                       free_after_bytes=shutil.disk_usage(ROOT).free)
        save('receipt.json', receipt)


if __name__ == '__main__':
    assert ROOT == Path('/data/engs-pnpl/glandau/BrainNCM')
    mode, *args = sys.argv[1:]
    if mode == 'propose':
        propose(args)
    elif mode == 'apply':
        apply(*args)
    else:
        raise ValueError('Unknown action')
