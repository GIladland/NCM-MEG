"""Audit acoustic-target metadata coverage for the frozen 66k Sherlock cohort."""

from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path

import audit_sh8_shortspan_audio_bound_20261215 as audio

ROOT = audio.ROOT
OUT = ROOT / 'campaign-status/brainecho_sherlock66k_20261224'
MANIFEST = ROOT / 'experiment-manifests/NCM-539.json'
MANIFEST_SHA = 'cdccf26fffbde6247733555aebaae821cebd6e2dfebff6ece09a80c00ba00400'
CHAPTER = audio.MAS / 'artifacts/MAS-296/chapter_mapping_audit.json.gz'
CHAPTER_SHA = '72c67f95ccd9e12b248dbe717d3c136251974aca7767ac253e6b1b36994e38d2'
DEV = {'0:11:Sherlock1:2', '0:3:Sherlock9:1'}
HELD = {'0:12:Sherlock1:2', '0:6:Sherlock8:1', '0:11:Sherlock9:1'}


def read(path, digest=None):
    data = path.read_bytes()
    if digest and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Changed frozen file: {path.name}')
    return data


def audit_split(asset, files, folder, count, chapter):
    name = f'{folder}/signals.json'
    signals = json.loads(read(asset / name, files[name]))
    name = f'{folder}/source_spans.jsonl.gz'
    spans = [json.loads(line) for line in gzip.decompress(read(asset / name, files[name])).splitlines()]
    assert len(spans) == len(signals['rows']) == count
    groups = {row['group'] for row in spans}
    assert not groups.intersection(HELD)
    assert groups == DEV if folder == 'validation' else not groups.intersection(DEV)
    assert len({row['span_id'] for row in spans}) == count
    assert signals['sample_frequency'] == 250
    for signal, row in zip(signals['rows'], spans, strict=True):
        assert all(signal[k] == row[k] for k in ('group', 'h5', 'start_sample', 'end_sample'))
    bindings = {}
    failures = Counter()
    for group in sorted(groups):
        record = chapter['chapter_audits'].get(group)
        if not record or record['status'] != 'PASSED_ALL_NATIVE_CHAPTER_ANCHORS':
            continue
        pin = chapter['native_source_pins'][group]
        assert record['native_sha256'] == pin['sha256']
        event = audio.event_rows(Path(pin['path']), pin['sha256'])
        headers = {h['path']: h for h in chapter['prefix_header_inventory'][group]}
        bindings[group] = event, record['mappings'], headers, pin

    matched = 0
    for row in spans:
        bound = bindings.get(row['group'])
        if bound is None:
            failures['missing_chapter_audit'] += 1
            continue
        events, mappings, headers, pin = bound
        if (row['source_event_path'], row['source_event_sha256']) != (pin['path'], pin['sha256']):
            failures['event_source_pin_differs'] += 1
            continue
        try:
            mapping = mappings[str(audio.mapping.sentence_id(row['parent_sentence_id']))]
            header = headers[mapping['candidate_wav']]
            audio.native_interval(row, events, mapping, header)
        except KeyError:
            failures['missing_sentence_or_wav_header'] += 1
        except ValueError as error:
            failures[str(error)] += 1
        else:
            matched += 1
    assert matched + sum(failures.values()) == count
    return {'rows': count, 'recordings': len(groups), 'recordings_with_chapter_audit': len(bindings),
            'metadata_aligned_spans': matched, 'unresolved': dict(sorted(failures.items()))}


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal()
    assert hashlib.sha256(Path(audio.__file__).read_bytes()).hexdigest() == (
        '58c6e39ef9eb98bc161ad29342a740d5fcd9637d2e7681f4a2e830ecef603778')
    os.umask(0o077)
    manifest = json.loads(read(MANIFEST, MANIFEST_SHA))
    assert (manifest['training_rows'], manifest['validation_rows']) == (66842, 1026)
    assert manifest['confirmation_path'] is None and not manifest['final_test_opened']
    asset = Path(manifest['data_root'])
    files = json.loads(read(asset/'READY.json', manifest['asset_ready_sha256']))['files']
    chapter = json.loads(gzip.decompress(read(CHAPTER, CHAPTER_SHA)))
    result = {
        'status': 'COMPLETED_METADATA_ONLY_BRAINECHO_PREFLIGHT',
        'job_id': os.environ['SLURM_JOB_ID'], 'manifest_sha256': MANIFEST_SHA,
        'physical_clock_independently_calibrated': False,
        'held_out_opened': False, 'waveform_payloads_read': False, 'optimizer_updates': 0,
        'train': audit_split(asset, files, 'train', 66842, chapter),
        'validation': audit_split(asset, files, 'validation', 1026, chapter),
    }
    with (OUT / 'coverage.json').open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
