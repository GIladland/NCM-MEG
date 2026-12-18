"""Prepare the scaling-style retrospective holdout in the ARC custodian workspace."""

from collections import Counter
import gzip
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

import build_sherlock_shortspans_v1 as segmentation
from build_scaling_cohorts_20261206 import held_index, interval_stats, overlap_reason
from prepare_principled_assets import controls, sha, write

ROOT = Path.cwd()
OUT = ROOT / 'artifacts/sherlock_shortspans_scaling_holdout_20261215'
GROUPS = {'0:12:Sherlock1:2', '0:6:Sherlock8:1'}
TAIL = 125


def read(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Input changed: {path.name}')
    return json.loads(path.read_text())


def identity(path):
    stat = Path(path).resolve(strict=True).stat()
    return stat.st_dev, stat.st_ino


def describe(rows):
    if not rows:
        return {'rows': 0}
    return {**interval_stats(rows),
            'word_count': segmentation.stats([r['word_count'] for r in rows])}


def encode_rows(spans, recordings):
    rows = []
    for span in spans:
        group = span['recording_group']
        start, speech_end = span['meg_start_sample'], span['meg_end_sample']
        end = speech_end + TAIL
        if not 0 <= start < speech_end < end <= recordings[group]['recording_samples']:
            raise ValueError('A frozen response tail would extend beyond its recording')
        rows.append({**span, 'group': group, 'h5': span['canonical_recording_path'],
                     'start_sample': start, 'speech_end_sample': speech_end, 'end_sample': end,
                     'response_tail_samples': TAIL, 'response_tail_seconds': 0.5})
    return rows


def write_rows(path, rows):
    with path.open('xb') as stream:
        stream.write(gzip.compress(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n'
                                           for r in rows).encode(), mtime=0))


def main():
    protocol_path = Path(sys.argv[1])
    lock = read(protocol_path, sys.argv[2])
    if sha(Path(__file__)) != lock['worker_sha256']:
        raise ValueError('Preparation worker changed')
    cfg = read(ROOT / lock['configuration']['path'], lock['configuration']['sha256'])
    if sha(Path(segmentation.__file__)) != lock['segmenter_sha256']:
        raise ValueError('Original segmenter changed')
    manifest = read(ROOT / 'experiment-manifests/NCM-539.json', lock['66k_manifest_sha256'])
    asset = Path(manifest['data_root'])
    ready = read(asset / 'READY.json', manifest['asset_ready_sha256'])
    train = read(asset / 'train/signals.json', ready['files']['train/signals.json'])
    dev = read(asset / 'validation/signals.json', ready['files']['validation/signals.json'])
    if manifest['validation_rows'] != len(dev['rows']) or len(dev['rows']) != 1026:
        raise ValueError('Scaling validation membership changed')

    events = ROOT / lock['held_events']['path']
    if sha(events) != lock['held_events']['sha256']:
        raise ValueError('Held word-event source changed')
    with gzip.open(events, 'rt') as stream:
        source = json.load(stream)
    records = {r['group']: r for r in source['records']}
    if set(records) != GROUPS or len(records) != len(source['records']):
        raise ValueError('Wrong held recording groups')
    if len(source['legacy_compatibility']) != 345 or source['MEG_values_read']:
        raise ValueError('Unexpected custodian source provenance')
    for rec in records.values():
        recording = Path(rec['recording']['path'])
        current = recording.stat()
        if (current.st_ino, current.st_size, current.st_mtime_ns) != tuple(
            rec['recording'][key] for key in ('inode', 'bytes', 'mtime_ns')
        ):
            raise ValueError('Held recording identity changed')
        if sha(Path(rec['event_path'])) != rec['event_sha256']:
            raise ValueError('Original held events changed')
    held_ids = {identity(r['recording']['path']) for r in records.values()}
    for split in (train, dev):
        paths = {row['h5'] for row in split['rows']}
        if len(held_ids) != 2 or held_ids & {identity(p) for p in paths}:
            raise ValueError('Physical recording alias crossed a fitted or development split')
        if GROUPS & {r['group'] for r in split['rows']}:
            raise ValueError('Recording role changed')

    all_spans = []
    for rec in records.values():
        spans, _, _, _ = segmentation.build_record(rec, cfg)
        all_spans.extend(spans)
    spans, conflicts = segmentation.disjoint_candidates(all_spans)
    # The release validator accepts the development role. Use that label only on its in-memory inputs.
    segmentation.validate([{**r, 'split': 'development'} for r in spans],
                          [{**r, 'split': 'development'} for r in records.values()], cfg)
    closing = re.compile(r'^end of (?:the )?adventure of\b', re.I)
    boilerplate = re.compile(cfg['boilerplate_regex'], re.I)
    primary, marked = [], []
    for row in encode_rows(spans, records):
        target = marked if boilerplate.search(row['exact_text']) or closing.search(row['exact_text']) else primary
        target.append(row)

    # Count the original parent boilerplate separately, using the same partitioner.
    extra = []
    for rec in records.values():
        candidates, _, parents, _ = segmentation.build_record(rec, {**cfg, 'boilerplate_regex': '(?!)'})
        excluded_parents = {p['parent_sentence_id'] for p in parents if boilerplate.search(p['original_text'])}
        extra.extend(r for r in candidates if r['parent_sentence_id'] in excluded_parents)
    extra, _ = segmentation.disjoint_candidates(extra)
    marked.extend(encode_rows(extra, records))
    if set(r['group'] for r in primary) != GROUPS:
        raise ValueError('Missing held recording after segmentation')
    if len({r['span_id'] for r in primary + marked}) != len(primary) + len(marked):
        raise ValueError('Duplicate span ID across outputs')

    train_metadata = asset / 'train/metadata.npz'
    if sha(train_metadata) != ready['files']['train/metadata.npz']:
        raise ValueError('Training transcript pack changed')
    with np.load(train_metadata, allow_pickle=False) as data:
        training = data['sentence'].tolist()
    if len(training) != manifest['training_rows']:
        raise ValueError('Training transcript population changed')
    # Report exposure on the new reference segments without filtering the evaluation panel.
    index = held_index(training)
    exposure = Counter(overlap_reason(r['exact_text'], index) or 'none' for r in primary)
    old = source['legacy_compatibility']
    same_crop = {(r['group'], r['start_sample'], r['end_sample']) for r in old}
    old_by_group = {g: [r for r in old if r['group'] == g] for g in GROUPS}
    overlap_count = sum(any(r['start_sample'] < old_row['end_sample']
                            and old_row['start_sample'] < r['speech_end_sample']
                            for old_row in old_by_group[r['group']]) for r in primary)
    signal_rows = [{'domain': 'sherlock', **{key: r[key] for key in
                    ('group', 'h5', 'start_sample', 'end_sample')}} for r in primary]
    maps = controls(signal_rows)
    for condition in ('circular', 'shuffled', 'duration_matched'):
        donors = maps[condition]
        if sorted(donors) != list(range(len(primary))) or any(
            i == j or primary[i]['group'] != primary[j]['group'] for i, j in enumerate(donors)
        ):
            raise ValueError('A new donor assignment crossed recordings or kept an original pair')

    os.umask(0o077)
    OUT.mkdir(exist_ok=False)
    write_rows(OUT / 'shortspans.jsonl.gz', primary)
    write_rows(OUT / 'boilerplate.jsonl.gz', marked)
    write(OUT / 'signals.json', {**{k: train[k] for k in
          ('channel_means','channel_stds','sample_frequency','padded_samples','normalization')},
          'rows': signal_rows})
    write(OUT / 'controls.json', maps)
    files = {p.name: sha(p) for p in OUT.iterdir() if p.is_file()}
    receipt = {'status': 'PREPARED_RETROSPECTIVE_SCALING_STYLE_HOLDOUT',
               'protocol_sha256': sys.argv[2], 'primary': describe(primary),
               'boilerplate': describe(marked), 'legacy_345': describe([
                   {**r, 'word_count': len(segmentation.WORD.findall(r['exact_text']))} for r in old]),
               'new_primary_same_crop_as_legacy': sum(
                   (r['group'], r['start_sample'], r['end_sample']) in same_crop for r in primary),
               'new_primary_overlapping_legacy_audio': overlap_count,
               'spoken_overlap_conflicts_discarded': len(conflicts), 'training_text_overlap': dict(exposure),
               'file_sha256': files, 'new_generation': False, 'meg_values_read': False}
    write(OUT / 'preparation_receipt.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
