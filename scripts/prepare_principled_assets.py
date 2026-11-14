#!/usr/bin/env python3
"""NCM261 isolated training/validation assets and training-only normalization.

This custodian process may inspect held text for fixed eligibility/overlap audits.
It never reads held MEG values, fits on held rows, or emits confirmation targets.
The training interface receives separate train/validation roots only.
"""
import collections
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), '/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts']
from brainncm.strict_content_words import strict_content_tokens, WORD_RE
from brainncm.duration_matched_control import duration_derangement

VALIDATION = {'0:11:Sherlock1:2': 55, '0:3:Sherlock9:1': 223}
CONFIRMATION = {'0:12:Sherlock1:2': 39, '0:6:Sherlock8:1': 306}
EXCLUDED = {'0:11:Sherlock9:1'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def key(row):
    return (row['group'], str(row['sentence_id']))


def exact(text):
    return ' '.join(re.findall('[a-z]+', text.lower()))


def grams(text, width):
    words = exact(text).split()
    return {tuple(words[i:i+width]) for i in range(len(words)-width+1)} if len(words) >= 8 else set()


def purge(rows, held):
    exacts = {exact(r['sentence']) for r in held}
    eightgrams = set().union(*(grams(r['sentence'], 8) for r in held))
    held5 = [grams(r['sentence'], 5) for r in held]
    index = collections.defaultdict(set)
    for j, gs in enumerate(held5):
        for gram in gs:
            index[gram].add(j)
    kept, removed = [], []
    for row in rows:
        text = row['sentence']; gs = grams(text, 5)
        candidates = set().union(*(index[g] for g in gs)) if gs else set()
        reason = ('exact' if exact(text) in exacts else
                  'original_eightgram' if grams(text, 8) & eightgrams else
                  'strong_fivegram' if any(len(gs & held5[j])/len(gs | held5[j]) >= .8 for j in candidates) else None)
        (removed if reason else kept).append({'row_key': list(key(row)), 'reason': reason} if reason else row)
    return kept, removed


def identity(path):
    p = Path(path).resolve(strict=True); s = p.stat()
    return {'path': str(p), 'device': s.st_dev, 'inode': s.st_ino,
            'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}


def moments(path):
    # Always recompute: historical cached H5 channel statistics are ignored.
    import h5py
    before = identity(path)
    with h5py.File(path, 'r') as f:
        data = f['data']
        if data.ndim != 2 or data.shape[0] != 306:
            raise ValueError('Unexpected raw-MEG shape')
        count = data.shape[1]; total = np.zeros(306); squares = np.zeros(306)
        for start in range(0, count, 25000):
            block = np.asarray(data[:, start:start+25000], dtype=np.float64)
            if not np.isfinite(block).all():
                raise ValueError('Nonfinite training recording')
            total += block.sum(1); squares += np.square(block).sum(1)
    if before != identity(path):
        raise ValueError('Recording changed during normalization')
    return count, total, squares, before


def controls(rows):
    groups = np.asarray([r['group'] for r in rows]); n = len(rows)
    circular = np.arange(n); shuffled = np.arange(n); rng = np.random.default_rng(82)
    for g in sorted(set(groups)):
        ix = np.flatnonzero(groups == g)
        if len(ix) < 2:
            raise ValueError('Singleton validation recording')
        circular[ix] = np.roll(ix, 1)
        for _ in range(10000):
            proposal = rng.permutation(ix)
            if np.all(proposal != ix):
                shuffled[ix] = proposal; break
        else:
            raise ValueError('Derangement failed')
    duration, mode = duration_derangement([(r['end_sample']-r['start_sample'])/250 for r in rows], groups.tolist())
    return {'circular': circular.tolist(), 'shuffled': shuffled.tolist(),
            'duration_matched': duration, 'mode': mode, 'seed': 82}


def main():
    manifest_path = ROOT / 'experiment-manifests/NCM-261.json'
    m = json.loads(manifest_path.read_text())
    if m['stage'] != '0-principled-assets' or m['optimizer_updates'] or m['new_generations']:
        raise ValueError('Audit scope changed')
    for rel, digest in m['sources'].items():
        if sha(ROOT/rel) != digest:
            raise ValueError('Changed source: ' + rel)
    for name, record in m['parents'].items():
        if sha(record['path']) != record['sha256']:
            raise ValueError('Changed parent: ' + name)
    output = Path(m['artifact_root'])
    if output.exists():
        raise FileExistsError('Preserve the original audit attempt: ' + str(output))
    output.mkdir(parents=True)
    write(output/'STARTED.json', {'manifest_sha256': sha(manifest_path), 'status': 'AUDIT_RUNNING',
          'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'protected_MEG_values_read': False})
    base = Path(m['source_assets'])
    old_audit = json.loads((base/'audit.json').read_text())
    spec = importlib.util.spec_from_file_location('pnt_upstream_readonly', m['parents']['normalization_preparation_source']['path'])
    upstream = importlib.util.module_from_spec(spec); spec.loader.exec_module(upstream)
    inventory = [json.loads(line) for line in Path(old_audit['inventory']).read_text().splitlines() if line]
    if sha(old_audit['inventory']) != old_audit['inventory_sha256']:
        raise ValueError('Inventory changed')
    old_signals = json.loads((base/'signals.json').read_text())
    old_rows = old_signals['rows']; lookup = {key(r): i for i,r in enumerate(old_rows)}
    if len(lookup) != 11903:
        raise ValueError('Source cohort identity changed')
    timings = {}; prepared = []; dropped = collections.Counter()
    for source in inventory:
        path = Path(source['path'])
        if path not in timings:
            timings[path] = upstream.sentence_times(path)
        item = timings[path].get(str(source['sentence_id']))
        if item is None:
            dropped['missing_timing'] += 1; continue
        observed, start, word_end = item; end = word_end + .5
        if upstream.normalized(observed) != upstream.normalized(source['sentence']):
            dropped['text_mismatch'] += 1; continue
        if not 0 < end-start <= 10:
            dropped['duration'] += 1; continue
        h5 = upstream.h5_for_events(path)
        if not h5.is_file():
            raise FileNotFoundError(h5)
        group = f"{source['subject']}:{source['session']}:{source['task']}:{source['run']}"
        row = {**source, 'domain': 'sherlock', 'group': group, 'h5': str(h5),
               'start_seconds': start, 'end_seconds': end,
               'start_sample': int(round(start*250)), 'end_sample': int(math.ceil(end*250))}
        if key(row) in lookup:
            old = old_rows[lookup[key(row)]]
            if any(row[k] != old[k] for k in ['h5','start_sample','end_sample','sentence']):
                raise ValueError('Canonical crop or text changed')
        prepared.append(row)
    if len(prepared) != old_audit['aligned_rows_before_word_filter']:
        raise ValueError('Raw structural eligibility changed')
    # Fixed historical held cohort is preserved, including OOV references.
    val = [r for r in old_rows if r['group'] in VALIDATION]
    conf = [r for r in old_rows if r['group'] in CONFIRMATION]
    for rows, expected in [(val, VALIDATION), (conf, CONFIRMATION)]:
        if dict(collections.Counter(r['group'] for r in rows)) != expected:
            raise ValueError('Held population changed')
    forbidden_groups = set(VALIDATION) | set(CONFIRMATION) | EXCLUDED
    # Rederive corpus eligibility BEFORE consulting old train-row membership.
    held_for_audit = [r for r in prepared if r['group'] in forbidden_groups]
    candidates = [r for r in prepared if r['group'] not in forbidden_groups]
    candidates, removed = purge(candidates, held_for_audit)
    frequencies = collections.Counter(w for r in candidates for w in set(upstream.content_tokens(r['sentence'])))
    allowed = {w for w, count in frequencies.items() if count >= 5}
    train = [r for r in candidates if set(upstream.content_tokens(r['sentence'])) & allowed]
    if any(key(r) not in lookup for r in train):
        raise ValueError('Freshly eligible rows lack row-independent supervised ADA; register before obtaining new labels')
    if len(train) < 8000:
        raise ValueError('Insufficient audited training population')
    train.sort(key=lambda r: lookup[key(r)])
    val.sort(key=lambda r: lookup[key(r)])
    # Every full recording is exclusive, including aliases and cached windows.
    roles = {'training': train, 'validation': val, 'confirmation': conf,
             'excluded': [r for r in old_rows if r['group'] in EXCLUDED]}
    identities = {}; physical = {}
    for role, rows in roles.items():
        identities[role] = {p: identity(p) for p in sorted({r['h5'] for r in rows})}
        physical[role] = {(r['device'],r['inode']) for r in identities[role].values()}
    for a in roles:
        for b in roles:
            if a != b and physical[a] & physical[b]:
                raise ValueError('Canonical recording alias crosses roles')
    from transformers import AutoTokenizer
    gpt = AutoTokenizer.from_pretrained(ROOT/'artifacts/xsum/gpt2', local_files_only=True)
    t5 = AutoTokenizer.from_pretrained(ROOT/'artifacts/t5-small', local_files_only=True)
    for row in train + val:
        if len(gpt.encode(row['sentence']))+1 > 48 or len(t5.encode(row['sentence'])) > 128:
            raise ValueError('Overlength supervised sentence; no truncation allowed')
    write(output/'PRE_NORMALIZATION_AUDIT.json', {'status': 'PASSED',
          'manifest_sha256': sha(manifest_path), 'training_recordings': list(identities['training'].values()),
          'training_rows': len(train), 'validation_rows': len(val),
          'canonical_recording_role_overlap': 0, 'held_MEG_values_read': False,
          'old_frequency_filter_reused': False, 'old_normalizer_reused': False})
    count = 0; total = np.zeros(306); square = np.zeros(306); normalization_records = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for n, sums, squares, receipt in pool.map(moments, identities['training']):
            count += n; total += sums; square += squares; normalization_records.append(receipt)
            print(f'normalization {len(normalization_records)}/{len(identities["training"])}', flush=True)
    mean = total/count; std = np.sqrt(np.maximum(square/count-mean**2, 0))
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Invalid training normalization')
    embeddings = np.load(base/'embeddings_ada.npy', mmap_mode='r')
    positions = np.load(base/'embedding_positions.npy')
    safe_fields = ['domain','group','h5','start_sample','end_sample']
    for role, rows in [('train',train),('validation',val)]:
        folder = output/role; folder.mkdir()
        source_indices = np.asarray([lookup[key(r)] for r in rows], dtype=np.int64)
        np.save(folder/'source_indices.npy', source_indices)
        np.save(folder/'embedding_positions.npy', np.arange(len(rows),dtype=np.int64))
        # These exact sentence ADA vectors are supervised labels ONLY.
        np.save(folder/'embeddings_ada.npy', np.asarray(embeddings[positions[source_indices]],dtype=np.float32))
        np.savez_compressed(folder/'metadata.npz', sentence=np.asarray([r['sentence'] for r in rows]),
                            group=np.asarray([r['group'] for r in rows]), domain=np.full(len(rows),'sherlock'))
        write(folder/'signals.json', {'rows': [{k:r[k] for k in safe_fields} for r in rows],
              'channel_means': mean.tolist(), 'channel_stds': std.tolist(),
              'normalization': 'Recomputed from canonical training recordings only; no held recording statistics',
              'sample_frequency': 250, 'padded_samples': 2500})
    # Deterministic narrative probes, selected before fitting or generation.
    by_group = collections.defaultdict(list)
    for i,r in enumerate(train):
        if len(set(strict_content_tokens(r['sentence']))) >= 2 and len(WORD_RE.findall(r['sentence'])) >= 5:
            by_group[r['group']].append(i)
    for group, ids in by_group.items():
        ids.sort(key=lambda i: hashlib.sha256(f'82:{lookup[key(train[i])]}:{train[i]["sentence"]}'.encode()).hexdigest())
    group_order = sorted(by_group, key=lambda g: hashlib.sha256(f'82:{g}'.encode()).hexdigest())
    probes = []
    for cursor in range(32):
        for group in group_order:
            if cursor < len(by_group[group]) and len(probes)<32:
                probes.append(by_group[group][cursor])
        if len(probes)==32:
            break
    if len(probes)!=32:
        raise ValueError('Insufficient narrative training probes')
    for name, ids in [('capacity4',probes[:4]),('capacity32',probes),('train',list(range(len(train))))]:
        np.save(output/(name+'_indices.npy'), np.asarray(ids,dtype=np.int64))
    strict = collections.Counter(w for r in train for w in set(strict_content_tokens(r['sentence'])))
    write(output/'vocabulary.json', {'words': sorted(w for w,n in strict.items() if n>=2),
          'minimum_document_frequency': 2, 'training_rows': len(train), 'validation_used': False})
    token_frequency = collections.Counter(w for r in train for w in strict_content_tokens(r['sentence']))
    budget = max(1,int(np.median([len(strict_content_tokens(r['sentence'])) for r in train])))
    write(output/'frequency_prior.json', {'text': ' '.join(w for w,n in token_frequency.most_common(budget)),
          'training_rows': len(train), 'output_budget': budget})
    write(output/'validation_controls.json', controls(val))
    write(output/'confirmation_opaque_inventory.json', {'groups': CONFIRMATION, 'rows': [
          {'group': r['group'], 'opaque_row_id': hashlib.sha256(':'.join(key(r)).encode()).hexdigest()} for r in conf],
          'project_exposed': True, 'untouched_final_test': False})
    write(output/'removed_training_rows.json', removed)
    files = {str(f.relative_to(output)): sha(f) for f in output.rglob('*') if f.is_file() and f.name not in ['STARTED.json']}
    audit = {'status': 'PASSED', 'experiment_id': 'NCM-261', 'manifest_sha256': sha(manifest_path),
             'source_rows': len(old_rows), 'aligned_raw_inventory_rows': len(prepared),
             'train_rows_before_new_purge_expected': 11092, 'train_rows': len(train),
             'train_recordings': len(normalization_records), 'validation_rows': len(val),
             'validation_groups': VALIDATION, 'confirmation_opaque_groups': CONFIRMATION,
             'recording_role_overlap': 0, 'training_recording_identities': normalization_records,
             'old_word_frequency_filter_reused': False, 'old_normalizer_reused': False,
             'normalization_source': 'Streamed training raw recordings; cached H5 channel stats ignored',
             'normalization_samples': count, 'new_optimizer_updates_per_epoch': math.ceil(len(train)/8),
             'full60_updates': 60*math.ceil(len(train)/8), 'eligibility_rebuilt_from_unfiltered_inventory': True,
             'word_embedding_anchor_targets_used': False, 'ADA_role': 'row-independent supervised labels only',
             'local_fitted_model_ancestors': [], 'public_pretraining_text_exposure': 'UNKNOWN',
             'held_MEG_values_read': False, 'new_generations': 0, 'optimizer_updates': 0,
             'final_test_opened': False, 'confirmation_evaluated': False,
             'files': files, 'source_sha256': m['sources']}
    write(output/'audit.json', audit)
    files['audit.json'] = sha(output/'audit.json')
    write(output/'READY.json', {'status': 'PASSED', 'manifest_sha256': sha(manifest_path), 'files': files})
    print(json.dumps({k:v for k,v in audit.items() if k not in ['files','source_sha256','training_recording_identities']},indent=2),flush=True)


if __name__ == '__main__':
    main()
