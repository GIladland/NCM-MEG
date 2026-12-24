"""Seal podcast development and training spans without reading held episodes."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from build_sherlock_shortspans_v1 import boundary, disjoint_candidates, duplicate_audit, parse_word, stats


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def assign_episodes(plan):
    train = set(plan['training_episodes'])
    development = set(plan['development_episodes'])
    confirmation = set(plan['confirmation_episodes'])
    excluded = set(plan['excluded_legacy_episodes'])
    assert set.union(train, development, confirmation, excluded) == set(range(1, 31))
    assert sum(map(len, (train, development, confirmation, excluded))) == 30
    pilot = {1, 14, 28}
    assert pilot <= train
    order = sorted((train | development | confirmation) - pilot,
                   key=lambda episode: digest(f'themoth_episode_holdout_v1:{episode}'.encode()))
    assert set(order[:3]) == development and set(order[3:6]) == confirmation
    return [('training', sorted(train)), ('development', sorted(development))]


def pause_runs(words, pause):
    run = []
    for word in words:
        if word['invalid_reason']:
            if run:
                yield run
            run = []
            continue
        if run:
            prev = run[-1]
            same_sentence = word['sentenceidx'] == prev['sentenceidx']
            broken = (word['onset'] < prev['onset'] or word['offset'] < prev['offset']
                      or word['onset'] - prev['offset'] > pause
                      or same_sentence and Decimal(word['wordidx']) <= Decimal(prev['wordidx']))
            if broken:
                yield run
                run = []
        run.append(word)
    if run:
        yield run


def partition(words, cfg):
    """Retain the most words, preferring sentence and natural clause boundaries."""
    n = len(words)
    best = [((0, 0, 0, 0), ())] * (n + 1)
    max_samples = cfg['max_window_seconds'] * cfg['sample_frequency']
    for i in range(n - 1, -1, -1):
        score, spans = best[i + 1]
        length = 0
        for j in range(i + 1, n + 1):
            last = words[j - 1]
            length += last['word_count']
            if (length > cfg['max_words'] or last['end_sample'] - words[i]['start_sample'] > max_samples
                    or last['offset'] - words[i]['onset'] > cfg['max_window_seconds'] + 1e-9):
                break
            if length < cfg['min_words']:
                continue
            quality, _ = boundary(words, j, cfg)
            if j < n and last['sentenceidx'] != words[j]['sentenceidx']:
                quality += cfg['boundary_weights']['terminal_punctuation']
            suffix_score, suffix = best[j]
            candidate = (suffix_score[0] + length, suffix_score[1] + quality,
                         suffix_score[2] - 1, suffix_score[3] - abs(length - cfg['preferred_words']))
            positions = ((i, j),) + suffix
            if candidate > score or candidate == score and positions < spans:
                score, spans = candidate, positions
        best[i] = score, spans
    return best[0][1]


def recording_metadata(path, expected_frequency):
    import h5py
    import numpy as np

    with h5py.File(path, 'r') as handle:
        shape = handle['data'].shape
        assert len(shape) == 2 and shape[0] == 306 and shape[1] > 0
        assert handle['times'].shape == (shape[1],) and int(handle.attrs['n_times']) == shape[1]
        assert float(handle.attrs['sample_frequency']) == expected_frequency
        clock = handle['times'][:]
        tolerance = max(1e-8, 2 * np.finfo(clock.dtype).eps * shape[1] / expected_frequency)
        expected_clock = np.arange(shape[1], dtype=np.float64) / expected_frequency
        if (tolerance >= .25 / expected_frequency or not np.isfinite(clock).all()
                or np.any(np.diff(clock) <= 0)
                or np.max(np.abs(clock - expected_clock)) > tolerance):
            raise ValueError(f"Serialized clock does not match event samples: {path.name}")
        layout = handle.attrs['channel_names']
        if isinstance(layout, bytes):
            layout = layout.decode('utf-8')
        if isinstance(layout, str):
            layout = layout.split(',')
        names = tuple(name.decode('utf-8').strip() if isinstance(name, bytes) else str(name).strip()
                      for name in layout)
        assert all(names) and len(set(names)) == len(names) == 306
    st = path.stat()
    return {'samples': shape[1], 'device': st.st_dev, 'inode': st.st_ino,
            'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns, 'path': str(path.resolve(strict=True)),
            'channel_order_sha256': digest(json.dumps(names).encode())}


def segment_episode(event, episode, split, cfg, recording):
    group = f'0:{episode}:TheMoth:1'
    bound = recording['samples'] if recording else 10**10
    words = []
    with event.open(encoding='utf-8', newline='') as stream:
        for i, row in enumerate(csv.DictReader(stream, delimiter='\t'), 2):
            if row['kind'] == 'word':
                words.append(parse_word(dict(row, event_row=i), {'recording_samples': bound}, cfg))
    candidates = []
    for run in pause_runs(words, cfg['hard_pause_seconds']):
        for lo, hi in partition(run, cfg):
            chunk = run[lo:hi]
            first, last = chunk[0], chunk[-1]
            event_rows = [word['event_row'] for word in chunk]
            span_id = digest(f'{group}:{event_rows[0]}:{event_rows[-1]}'.encode())
            candidates.append({'span_id': span_id, 'canonical_recording_id': group, 'recording_group': group,
                               'split': split, 'exact_text': ' '.join(word['segment'] for word in chunk),
                               'parent_sentence_id': first['sentenceidx'], 'original_event_rows': event_rows,
                               'word_count': sum(word['word_count'] for word in chunk),
                               'meg_start_sample': first['start_sample'], 'meg_end_sample': last['end_sample']})
    accepted, rejected = disjoint_candidates(candidates)
    invalid = Counter(word['invalid_reason'] for word in words if word['invalid_reason'])
    assert not invalid['invalid_sample_interval'], (group, invalid)
    return accepted, {'episode': episode, 'split': split, 'event_sha256': digest(event.read_bytes()),
                      'source_word_events': len(words), 'invalid_word_events': dict(invalid),
                      'overlapping_candidates_rejected': len(rejected), 'recording': recording}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--events', required=True, type=Path)
    parser.add_argument('--recordings', type=Path)
    parser.add_argument('--event-receipt', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    base = json.loads((Path(__file__).resolve().parents[1] / 'experiment-plans/sherlock_shortspans_v1.json').read_bytes())
    cfg = dict(base, **plan['segmentation'])
    event_hashes = None
    if args.event_receipt:
        pilot = json.loads(args.event_receipt.read_bytes())
        assert pilot['status'] == 'EVENT_ONLY_PILOT' and pilot['plan_sha256'] == digest(plan_bytes)
        event_hashes = {(row['split'], row['episode']): row['event_sha256'] for row in pilot['recordings']}
    prepared, headers = [], []
    for split, episodes in assign_episodes(plan):
        for episode in episodes:
            name = f'sub-0_ses-{episode}_task-TheMoth_run-1'
            recording = None
            if args.recordings:
                h5 = args.recordings / f'{name}_proc-bads+headpos+sss+notch+bp+ds_meg.h5'
                recording = recording_metadata(h5, cfg['sample_frequency'])
            event = args.events / f'{name}_events.tsv'
            if event_hashes is not None and digest(event.read_bytes()) != event_hashes[split, episode]:
                raise ValueError(f"Registered event snapshot changed: {event.name}")
            spans, header = segment_episode(event, episode, split, cfg, recording)
            prepared.extend(spans)
            headers.append(header)
    if args.recordings:
        bindings = [header['recording'] for header in headers]
        assert len({(r['device'], r['inode']) for r in bindings}) == len(bindings)
        assert len({r['channel_order_sha256'] for r in bindings}) == 1
    overlaps = duplicate_audit(prepared)['policy_matches']
    excluded = {item['training_span_id'] for item in overlaps}
    retained = [row for row in prepared if row['span_id'] not in excluded]
    assert len({row['span_id'] for row in retained}) == len(retained)
    assert not duplicate_audit(retained)['policy_matches']
    for header in headers:
        group = f"0:{header['episode']}:TheMoth:1"
        rows = [row for row in retained if row['recording_group'] == group]
        assert rows and all(a['meg_end_sample'] <= b['meg_start_sample'] for a, b in zip(rows, rows[1:]))
        header['sealed_rows'] = len(rows)
        header['retained_lexical_words'] = sum(row['word_count'] for row in rows)
        header['duration_seconds'] = stats([(row['meg_end_sample'] - row['meg_start_sample']) / cfg['sample_frequency']
                                             for row in rows])
    args.out.mkdir(mode=0o700)
    receipt = {'status': 'PHYSICAL_HEADER_SEGMENTATION_PASSED' if args.recordings else 'EVENT_ONLY_PILOT',
               'plan_sha256': digest(plan_bytes), 'worker_sha256': digest(Path(__file__).read_bytes()),
               'rows': dict(Counter(row['split'] for row in retained)),
               'train_spans_removed_for_cross_split_overlap': len(excluded),
               'overlap_reason_counts': dict(Counter(item['reason'] for item in overlaps)),
               'recordings': headers, 'meg_values_read': False, 'held_episode_contents_opened': False,
               'model_ready': False}
    if args.recordings:
        ledger = args.out / 'spans.private.json'
        write(ledger, retained)
        receipt['span_ledger_sha256'] = digest(ledger.read_bytes())
    write(args.out / 'aggregate.json', receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != 'recordings'}, sort_keys=True))


if __name__ == '__main__':
    main()
