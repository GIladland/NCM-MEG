"""Prove the native Podcast training path using exact cached labels on training rows."""

from collections import Counter, defaultdict
from functools import partial
import hashlib
import os
from pathlib import Path

import numpy as np

import run_podcast_t5_ncm_20261221 as runner
from brainncm.deterministic_execution_20261210 import configure
from brainncm.strict_content_words import strict_content_tokens
from prepare_podcast_frozen_targets_20261221 import MOTH
from prepare_podcast_normalization_20261221 import DIRECTORY, PLAN_SHA, ROOT
from prepare_principled_assets import identity
from register_code_corruption import read, sha, write_new

WORK = ROOT / 'campaign-status/podcast_t5_ncm_cached_ada_proof_20261221'
SIZE = 32


def release(asset):
    import torch
    from transformers import AutoTokenizer, T5EncoderModel
    from brainncm.ada8_t5seq12_temp16_20261205 import token_sequence_targets
    from prepare_ada_t5_sequence36_targets_20261204 import MODEL, verify_release

    plan_path = ROOT / 'experiment-plans/podcast_t5_ncm_first_run_20261219.json'
    plan = read(plan_path)
    header = DIRECTORY / 'verified/aggregate.json'
    physical = read(header)
    span_path = DIRECTORY / 'verified/spans.private.json'
    norm = read(DIRECTORY / 'training_normalization.json')
    if (sha(plan_path) != PLAN_SHA or physical['plan_sha256'] != PLAN_SHA
            or norm['physical_receipt_sha256'] != sha(header) or physical['held_episode_contents_opened']
            or sha(span_path) != physical['span_ledger_sha256']
            or norm['span_ledger_sha256'] != physical['span_ledger_sha256']):
        raise ValueError('Registered Podcast input identities differ')
    allowed = {f'0:{episode}:TheMoth:1' for episode in plan['training_episodes']}
    rows = [row for row in read(span_path) if row['split'] == 'training']
    if len(rows) != runner.TRAIN or {row['recording_group'] for row in rows} != allowed:
        raise ValueError('Unexpected training scope')
    legacy_meta = MOTH / 'moth_train_metadata.npz'
    legacy_audit = read(MOTH / 'audit.json')
    if (sha(legacy_meta) != plan['legacy_training_metadata_sha256'] or legacy_audit['moth_test26_opened']
            or legacy_audit['moth_train_rows'] != 2652):
        raise ValueError('Legacy cache lineage differs')
    with np.load(legacy_meta, allow_pickle=True) as metadata:
        legacy = metadata['sentence'].astype(str).tolist()
    ada_file = MOTH / 'moth_train_targets_ada_fp32.npy'
    ada = np.load(ada_file, allow_pickle=False)
    bank = {}
    for text, value in zip(legacy, ada, strict=True):
        if text in bank and not np.array_equal(bank[text], value):
            raise ValueError('Legacy label duplicates disagree')
        bank[text] = value
    if ada.shape != (2652, 1536) or not np.allclose(np.linalg.norm(ada, axis=1), 1, atol=2e-4):
        raise ValueError('Invalid ADA labels')
    candidates = defaultdict(list)
    seen = set()
    for row in rows:
        text = row['exact_text']
        if text in bank and text not in seen:
            candidates[row['recording_group']].append(row)
            seen.add(text)

    def rank(row):
        return hashlib.sha256(row['span_id'].encode()).hexdigest()

    groups = {group: sorted(pool, key=rank) for group, pool in candidates.items() if len(pool) >= 2}
    selected = []
    # Allocate at least two per included recording for the paired controls.
    ordered = sorted(groups, key=lambda group: (-len(groups[group]), group))
    for offset in range(0, SIZE, 2):
        for group in ordered:
            pair = groups[group][offset:offset + 2]
            if len(pair) == 2:
                selected.extend(pair)
            if len(selected) == SIZE:
                break
        if len(selected) == SIZE:
            break
    if len(selected) != SIZE:
        raise ValueError('The cache cannot support a paired training32 proof')

    verify_release()
    torch.set_num_threads(4)
    verified_source = {f"0:{record['episode']}:TheMoth:1": record['recording']
                       for record in physical['recordings'] if record['split'] == 'training'}
    texts = [row['exact_text'] for row in selected]
    gpt = AutoTokenizer.from_pretrained(ROOT / 'artifacts/xsum/gpt2', local_files_only=True)
    encoded = gpt(texts, add_special_tokens=False, truncation=False)['input_ids']
    if any(len(row) + 1 > 48 for row in encoded):
        raise ValueError('A selected probe span exceeds the decoder budget')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    teacher = T5EncoderModel.from_pretrained(MODEL, local_files_only=True).float().eval().requires_grad_(False)
    batch = tokenizer(texts, padding=True, truncation=False, return_tensors='pt', return_special_tokens_mask=True)
    special = batch.pop('special_tokens_mask')
    with torch.inference_mode():
        vectors = token_sequence_targets(teacher(**batch).last_hidden_state, batch['attention_mask'], special).numpy()
    del teacher

    train = asset / 'train'
    train.mkdir(parents=True)
    windows = []
    for row in selected:
        name = row['recording_group']
        source = verified_source[name]
        actual = identity(source['path'])
        if any(actual[key] != source[key] for key in ('inode', 'path', 'mtime_ns', 'bytes')):
            raise ValueError('Training recording changed since physical audit')
        start, end = row['meg_start_sample'], row['meg_end_sample']
        if not 0 <= start < end <= source['samples'] or end - start > 1500:
            raise ValueError('Invalid training window')
        windows.append(dict(domain='sherlock', group=name, h5=source['path'], start_sample=start, end_sample=end))
    write_new(train / 'signals.json', {'rows': windows, 'channel_means': norm['channel_means'],
              'channel_stds': norm['channel_stds'], 'sample_frequency': 250, 'padded_samples': 2500})
    np.savez_compressed(train / 'metadata.npz', sentence=np.asarray(texts),
                        group=np.asarray([row['recording_group'] for row in selected]))
    ids = np.arange(SIZE, dtype=np.int64)
    np.save(train / 'embedding_positions.npy', ids)
    np.save(asset / 'train_indices.npy', ids)
    np.save(asset / 'capacity32_indices.npy', ids)
    np.save(train / 'embeddings_ada.npy', np.asarray([bank[text] for text in texts], dtype=np.float32))
    np.save(train / 'contextual_sequence.npy', vectors)
    docs = Counter(word for text in texts for word in set(strict_content_tokens(text)))
    write_new(asset / 'vocabulary.json', {'words': sorted(word for word, n in docs.items() if n >= 2)})
    token_rows = [strict_content_tokens(text) for text in texts]
    counts = Counter(word for words in token_rows for word in words)
    budget = max(1, int(np.median([len(words) for words in token_rows])))
    write_new(asset / 'frequency_prior.json', {'text': ' '.join(word for word, _ in counts.most_common(budget))})
    descriptor = {'path': str(train / 'contextual_sequence.npy'), 'sha256': sha(train / 'contextual_sequence.npy')}
    for key in ('row_ids', 'base_row_ids'):
        descriptor[f'{key}_path'] = str(train / 'embedding_positions.npy')
        descriptor[f'{key}_sha256'] = sha(train / 'embedding_positions.npy')
    write_new(asset / 'semantic_targets.json', {'role': 'labels_only', 'training': descriptor})
    write_new(asset / 'READY.json', {'status': 'PASSED_CACHED_ADA_TRAINING32', 'rows': SIZE,
              'plan_sha256': PLAN_SHA, 'span_ledger_sha256': sha(span_path), 'legacy_ada_sha256': sha(ada_file),
              'external_requests': 0, 'development_opened': False, 'confirmation_opened': False,
              'files': {str(path.relative_to(asset)): sha(path) for path in asset.rglob('*') if path.is_file()}})


def check(asset):
    ready = read(asset / 'READY.json')
    if ready['status'] != 'PASSED_CACHED_ADA_TRAINING32' or ready['rows'] != SIZE:
        raise ValueError('Invalid cached-training probe')
    for name, digest in ready['files'].items():
        if sha(asset / name) != digest:
            raise ValueError(f'Probe artifact changed: {name}')


def main():
    job = os.environ.get('SLURM_JOB_ID', '')
    if not job.isdecimal():
        raise ValueError('Use allocated ARC GPU compute')
    os.umask(0o077)
    job_root = WORK / job
    job_root.mkdir()
    asset = job_root / 'training32'
    release(asset)
    configure()
    runner.ASSET, runner.WORK = asset, job_root
    runner.DEST, runner.MANIFEST = job_root / 'proof_only_never_promote', job_root / 'manifest.json'
    runner.checked_data = partial(check, asset)
    runner.proof()
    proof = read(job_root / 'proof_pass.json')
    if proof['status'] != 'PASSED' or proof['updates'] != 4:
        raise ValueError('The native Podcast smoke test did not pass')
    write_new(job_root / 'cached_training32_pass.json', {**proof, 'train_only': True,
              'no_endpoint_requests': True, 'can_initialize_full_training': False})


if __name__ == '__main__':
    main()
