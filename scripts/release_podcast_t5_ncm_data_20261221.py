"""Assemble the exact Podcast NCM inputs after both target producers pass."""

from collections import Counter, defaultdict
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from brainncm.strict_content_words import strict_content_tokens
from prepare_podcast_normalization_20261221 import DIRECTORY, PLAN_SHA, ROOT
from prepare_principled_assets import identity
from register_code_corruption import read, sha, write_new

ASSET = ROOT / 'artifacts/podcast_t5_ncm_20261221'
EXPECTED = {'training': 5142, 'development': 758}


def release():
    if not os.environ.get('SLURM_JOB_ID', '').isdecimal():
        raise ValueError('Use allocated ARC compute')
    os.umask(0o077)
    if ASSET.exists():
        raise FileExistsError(ASSET)
    plan_path = ROOT / 'experiment-plans/podcast_t5_ncm_first_run_20261219.json'
    plan, norm = read(plan_path), read(DIRECTORY / 'training_normalization.json')
    physical = read(DIRECTORY / 'verified/aggregate.json')
    ledger_path = DIRECTORY / 'verified/spans.private.json'
    ledger_sha = sha(ledger_path)
    spans = read(ledger_path)
    teacher = DIRECTORY / 'frozen_local_targets'
    ada = DIRECTORY / 'ada_targets'
    if (sha(plan_path) != PLAN_SHA or physical['plan_sha256'] != PLAN_SHA
            or physical['held_episode_contents_opened'] or norm['span_ledger_sha256'] != ledger_sha
            or physical['span_ledger_sha256'] != ledger_sha
            or Counter(row['split'] for row in spans) != EXPECTED):
        raise ValueError('The frozen Podcast development and training inputs changed')
    for folder, required in ((teacher, 'LOCAL_TEACHER_AND_TOKENIZER_VERIFIED'), (ada, 'EXACT_PODCAST_ADA_LABELS')):
        ready = read(folder / 'READY.json')
        if ready['status'] != required or ready['span_ledger_sha256'] != ledger_sha:
            raise ValueError('Foreign label release')
        for name, digest in ready['files'].items():
            if Path(name).name != name or sha(folder / name) != digest:
                raise ValueError('Changed label payload')
    ordered_t5 = np.load(teacher / 'contextual_sequence.npy', mmap_mode='r', allow_pickle=False)
    ada_values = np.load(ada / 'values.npy', mmap_mode='r', allow_pickle=False)
    count = len(spans)
    if (ordered_t5.shape != (count, 12, 512) or ada_values.shape != (count, 1536)
            or read(ada / 'span_ids.private.json') != [row['span_id'] for row in spans]
            or not np.allclose(np.linalg.norm(ordered_t5, axis=2), 1, atol=1e-4)
            or not np.allclose(np.linalg.norm(ada_values, axis=1), 1, atol=1e-4)):
        raise ValueError('Invalid Podcast label alignment or model dimensions')

    by_group = {}
    for record in physical['recordings']:
        episode, role, source = record['episode'], record['split'], record['recording']
        if episode not in plan[f'{role}_episodes']:
            raise ValueError('Unexpected recording episode')
        current = identity(source['path'])
        if any(current[key] != source[key] for key in ('inode', 'path', 'mtime_ns', 'bytes')):
            raise ValueError('Audited Podcast recording changed')
        by_group[f'0:{episode}:TheMoth:1'] = (role, current, source['samples'])
    if len({(item[1]['device'], item[1]['inode']) for item in by_group.values()}) != len(by_group):
        raise ValueError('Aliased Podcast recordings')

    with TemporaryDirectory(prefix='.podcast-release-', dir=ASSET.parent) as temporary:
        output = Path(temporary)
        descriptors = {}
        for role, folder_name in (('training', 'train'), ('development', 'validation')):
            positions = [i for i, row in enumerate(spans) if row['split'] == role]
            rows = [spans[i] for i in positions]
            texts = [row['exact_text'] for row in rows]
            groups = [row['recording_group'] for row in rows]
            folder = output / folder_name
            folder.mkdir()
            signals = []
            for row, group in zip(rows, groups, strict=True):
                expected_role, source, samples = by_group[group]
                lo, hi = row['meg_start_sample'], row['meg_end_sample']
                if expected_role != role or not (0 <= lo < hi <= samples and hi - lo <= 1500):
                    raise ValueError('Foreign Podcast signal window')
                # The inherited HDF5 reader uses its Sherlock-format branch for this same layout.
                signals.append(dict(domain='sherlock', group=group, h5=source['path'], start_sample=lo, end_sample=hi))
            write_new(folder / 'signals.json', {'rows': signals, 'channel_means': norm['channel_means'],
                      'channel_stds': norm['channel_stds'], 'padded_samples': 2500, 'sample_frequency': 250})
            np.savez_compressed(folder / 'metadata.npz', sentence=np.asarray(texts), group=np.asarray(groups),
                                domain=np.full(len(rows), 'podcast'))
            np.save(folder / 'embedding_positions.npy', np.arange(len(rows), dtype=np.int64))
            np.save(folder / 'embeddings_ada.npy', ada_values[positions])
            np.save(folder / 'contextual_sequence.npy', ordered_t5[positions])
            descriptors[role] = {
                'path': str(ASSET / folder_name / 'contextual_sequence.npy'),
                'sha256': sha(folder / 'contextual_sequence.npy'),
                'row_ids_path': str(ASSET / folder_name / 'embedding_positions.npy'),
                'row_ids_sha256': sha(folder / 'embedding_positions.npy'),
                'base_row_ids_path': str(ASSET / folder_name / 'embedding_positions.npy'),
                'base_row_ids_sha256': sha(folder / 'embedding_positions.npy'),
            }
            if role == 'training':
                tokens = [list(strict_content_tokens(text)) for text in texts]
                docs = Counter(word for row in tokens for word in set(row))
                counts = Counter(word for row in tokens for word in row)
                budget = max(1, int(np.median([len(row) for row in tokens])))
                write_new(output / 'vocabulary.json', {'words': sorted(word for word, n in docs.items() if n >= 2)})
                write_new(output / 'frequency_prior.json', {'text': ' '.join(word for word, _ in counts.most_common(budget))})
                pool = defaultdict(list)
                for i, (row, words) in enumerate(zip(rows, tokens, strict=True)):
                    if len(set(words)) >= 2:
                        pool[row['recording_group']].append(i)
                rank = lambda value: hashlib.sha256(value.encode()).hexdigest()
                chosen = sorted((g for g in pool if len(pool[g]) >= 4), key=rank)[:8]
                probe = [i for group in chosen for i in
                         sorted(pool[group], key=lambda i: rank(rows[i]['span_id']))[:4]]
                if len(probe) != 32:
                    raise ValueError('Incomplete training-only technical panel')
                np.save(output / 'capacity32_indices.npy', np.asarray(probe, dtype=np.int64))
                np.save(output / 'train_indices.npy', np.arange(len(rows), dtype=np.int64))
        write_new(output / 'validation_controls.json', norm['development_controls'])
        write_new(output / 'semantic_targets.json', {'role': 'labels_only', **descriptors})
        write_new(output / 'READY.json', {'status': 'PASSED', 'rows': EXPECTED, 'span_ledger_sha256': ledger_sha,
                  'confirmation_opened': False, 'files': {str(path.relative_to(output)): sha(path)
                  for path in output.rglob('*') if path.is_file()}})
        output.rename(ASSET)
    print(f'Podcast native NCM data release ready at {ASSET}', flush=True)


if __name__ == '__main__':
    release()
