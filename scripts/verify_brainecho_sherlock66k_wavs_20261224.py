"""Verify original WAV bytes and report frozen Sherlock span boundary evidence."""

from collections import Counter
from fractions import Fraction
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat

import audit_brainecho_sherlock66k_20261224 as audit


def inventory(asset, files, chapter):
    selected = {}
    exceptions = []
    split_counts = {}
    for split, count in (('train', 66842), ('validation', 1026)):
        name = f'{split}/source_spans.jsonl.gz'
        rows = [json.loads(line) for line in gzip.decompress(audit.read(asset / name, files[name])).splitlines()]
        name = f'{split}/signals.json'
        signals = json.loads(audit.read(asset / name, files[name]))
        groups = {row['group'] for row in rows}
        if (len(rows) != count or len(signals['rows']) != count or groups & audit.HELD
                or len({row['span_id'] for row in rows}) != count
                or (groups != audit.DEV if split == 'validation' else bool(groups & audit.DEV))):
            raise ValueError(f'Unexpected frozen {split} population')
        by_group = {}
        for group in sorted(groups):
            source = chapter['native_source_pins'][group]
            record = chapter['chapter_audits'][group]
            if record['status'] != 'PASSED_ALL_NATIVE_CHAPTER_ANCHORS' or record['native_sha256'] != source['sha256']:
                raise ValueError('Chapter audit does not bind to the native events')
            headers = {h['path']: h for h in chapter['prefix_header_inventory'][group]}
            events = audit.audio.event_rows(Path(source['path']), source['sha256'])
            by_group[group] = source, events, record['mappings'], headers
        selected[split] = {}
        matched = 0
        for row, signal in zip(rows, signals['rows'], strict=True):
            source, events, mappings, headers = by_group[row['group']]
            if (row['source_event_path'], row['source_event_sha256']) != (source['path'], source['sha256']):
                raise ValueError('Row native event source mismatch')
            if any(row[key] != signal[key] for key in ('group', 'h5', 'start_sample', 'end_sample')):
                raise ValueError('MEG crop identity mismatch')
            mapping = mappings[str(audit.audio.mapping.sentence_id(row['parent_sentence_id']))]
            path = mapping['candidate_wav']
            header = headers[path]
            selected[split][path] = header
            try:
                audit.audio.native_interval(row, events, mapping, header)
            except ValueError as error:
                if str(error) != 'Speech interval lies outside the source WAV within tolerance':
                    raise
                words = [events[i] for i in row['original_event_rows']]
                offset = Fraction(str(mapping['clock_offset_seconds']))
                extent = Fraction(header['frames'], header['sample_rate'])
                start = Fraction(words[0]['timesentence']) + offset
                end = Fraction(words[-1]['timesentence']) + Fraction(words[-1]['duration']) + offset
                exceptions.append({
                    'split': split, 'span_id': row['span_id'], 'group': row['group'],
                    'wav': path, 'event_rows': row['original_event_rows'],
                    'start_seconds': float(start), 'end_seconds': float(end), 'wav_seconds': float(extent),
                    'leading_overrun_ms': float(1000 * max(0, -start)),
                    'trailing_overrun_ms': float(1000 * max(0, end - extent)),
                    'chapter_origin_max_error_ms': 1000 * mapping['max_abs_origin_error_seconds'],
                    'overlapping_source_audio': start < extent and end > 0,
                })
            else:
                matched += 1
        split_counts[split] = {'rows': count, 'metadata_aligned_spans': matched}
    if set(selected['train']) & set(selected['validation']):
        raise ValueError('Train and validation share an audio path')
    if Counter(row['split'] for row in exceptions) != {'train': 14}:
        raise ValueError('Boundary exceptions differ from the completed audit')
    return selected, split_counts, exceptions


def wav_fingerprint(path, expected, parse_header):
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError('WAV path is not canonical')
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size != expected['bytes']:
            raise ValueError('Source WAV extent changed')
        header = parse_header(stream, before.st_size)
        keys = ('header_sha256', 'sample_rate', 'frames', 'data_offset_bytes', 'data_bytes')
        if any(header[key] != expected[key] for key in keys):
            raise ValueError('Source WAV header differs from the chapter audit')
        whole = hashlib.sha256()
        pcm = hashlib.sha256()
        begin = header['data_offset_bytes']
        end = begin + header['data_bytes']
        position = 0
        stream.seek(0)
        for data in iter(lambda: stream.read(1024**2), b''):
            whole.update(data)
            lo, hi = max(0, begin - position), min(len(data), end - position)
            if lo < hi:
                pcm.update(data[lo:hi])
            position += len(data)
        if position != before.st_size:
            raise ValueError('Unexpected WAV byte count')
        after = path.stat()
        if any(getattr(before, key) != getattr(after, key)
               for key in ('st_dev', 'st_ino', 'st_size', 'st_ctime_ns', 'st_mtime_ns')):
            raise ValueError('Source WAV changed during verification')
    return {**{key: header[key] for key in keys}, 'bytes': before.st_size,
            'sha256': whole.hexdigest(), 'pcm_sha256': pcm.hexdigest()}


def write_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def main():
    if not os.environ.get('SLURM_JOB_ID', '').isdecimal():
        raise RuntimeError('Run WAV verification on a CPU allocation')
    os.umask(0o077)
    manifest = json.loads(audit.read(audit.MANIFEST, audit.MANIFEST_SHA))
    if manifest['confirmation_path'] is not None or manifest['final_test_opened']:
        raise ValueError('Expected a training and checkpoint-selection manifest')
    asset = Path(manifest['data_root'])
    files = json.loads(audit.read(asset / 'READY.json', manifest['asset_ready_sha256']))['files']
    chapter = json.loads(gzip.decompress(audit.read(audit.CHAPTER, audit.CHAPTER_SHA)))
    selected, counts, exceptions = inventory(asset, files, chapter)
    parser = audit.audio.load_header_worker().riff_header
    output = audit.OUT / f'wav_verification_{os.environ["SLURM_JOB_ID"]}'
    output.mkdir()
    write_json(output / 'private_boundary_cases.json', exceptions)
    print(f'Bound {sum(map(len, selected.values()))} path entries and diagnosed {len(exceptions)} boundary cases',
          flush=True)
    fingerprints = {}
    old_pins = chapter['observed_file_pins']
    for split, paths in selected.items():
        fingerprints[split] = {path: wav_fingerprint(Path(path), header, parser)
                               for path, header in sorted(paths.items())}
        prior = set(paths) & old_pins.keys()
        if any(fingerprints[split][path][key] != old_pins[path][key]
               for path in prior for key in ('sha256', 'pcm_sha256', 'bytes')):
            raise ValueError('Source WAV bytes differ from the earlier original-source audit')
        counts[split]['wav_files_matched_to_prior_byte_pins'] = len(prior)
        counts[split]['wav_files_verified'] = len(paths)
        counts[split]['wav_bytes_verified'] = sum(pin['bytes'] for pin in fingerprints[split].values())
        print(json.dumps({split: counts[split]}), flush=True)
    pcm_aliases = (set(pin['pcm_sha256'] for pin in fingerprints['train'].values())
                   & set(pin['pcm_sha256'] for pin in fingerprints['validation'].values()))
    write_json(output / 'private_wav_fingerprints.json', fingerprints)
    write_json(output / 'verification.json', {
        'status': 'COMPLETED_WAV_IDENTITY_AUDIT', 'job_id': os.environ['SLURM_JOB_ID'],
        'manifest_sha256': audit.MANIFEST_SHA, 'chapter_audit_sha256': audit.CHAPTER_SHA,
        'held_out_opened': False, 'pcm_decoded': False, 'optimizer_updates': 0,
        'physical_clock_independently_calibrated': False, 'boundary_cases': len(exceptions),
        'max_leading_overrun_ms': max(row['leading_overrun_ms'] for row in exceptions),
        'max_trailing_overrun_ms': max(row['trailing_overrun_ms'] for row in exceptions),
        'boundary_cases_with_wav_overlap': sum(row['overlapping_source_audio'] for row in exceptions),
        'cross_split_pcm_alias_count': len(pcm_aliases), **counts,
    })


if __name__ == '__main__':
    main()
