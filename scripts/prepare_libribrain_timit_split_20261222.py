"""Audit LibriBrain100 TIMIT and seal a prompt-disjoint train/development ledger."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import tempfile
import unicodedata

CORE = frozenset("""
mdab0 mwbt0 felc0 mtas1 mwew0 fpas0 mjmp0 mlnt0 fpkt0 mlll0 mtls0 fjlm0
mbpm0 mklt0 fnlp0 mcmj0 mjdh0 fmgd0 mgrt0 mnjm0 fdhc0 mjln0 mpam0 fmld0
""".split())
DEVELOPMENT = frozenset("""
faks0 fdac1 fjem0 mgwt0 mjar0 mmdb1 mmdm2 mpdf0 fcmh0 fkms0 mbdg0 mbwm0 mcsh0 fadg0 fdms0
fedw0 mgjf0 mglb0 mrtk0 mtaa0 mtdt0 mthc0 mwjg0 fnmr0 frew0 fsem0 mbns0 mmjr0 mdls0 mdlf0
mdvc0 mers0 fmah0 fdrw0 mrcs0 mrjm4 fcal1 mmwh0 fjsj0 majc0 mjsw0 mreb0 fgjd0 fjmg0 mroa0
mteb0 mjfc0 mrjr0 fmml0 mrws1
""".split())
STIMULUS = re.compile(r'([fm][a-z]{3}[0-9])_(s[axi][0-9]+)\.wav', re.I)
PADDED_SAMPLES = 2500


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recording_metadata(path):
    import h5py
    import numpy as np

    with h5py.File(path, 'r') as source:
        channels, samples = source['data'].shape
        clock = source['times'][:]
        rate = float(source.attrs['sample_frequency'])
        layout = source.attrs['channel_names']
        if isinstance(layout, bytes):
            layout = layout.decode()
        if isinstance(layout, str):
            layout = json.loads(layout) if layout.lstrip().startswith('[') else layout.split(',')
        names = tuple(name.decode().strip() if isinstance(name, bytes) else str(name).strip() for name in layout)
        if (channels != 306 or len(names) != 306 or len(set(names)) != 306 or rate != 250
                or samples != int(source.attrs['n_times']) or clock.shape != (samples,)
                or not np.all(np.isfinite(clock)) or not np.all(np.diff(clock) > 0)
                or not np.allclose(clock, np.arange(samples) / rate, rtol=0, atol=.00075)):
            raise ValueError(f'Unexpected channel layout or clock in {path.name}')
    observed = path.stat()
    return {'samples': samples, 'path': str(path.resolve(strict=True)), 'inode': observed.st_ino,
            'bytes': observed.st_size, 'mtime_ns': observed.st_mtime_ns,
            'channel_order_sha256': hashlib.sha256(json.dumps(names).encode()).hexdigest()}


def normalize(text):
    text = unicodedata.normalize('NFKC', text).casefold().replace('’', "'")
    return ' '.join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text))


def intervals(path, source, session):
    groups = defaultdict(list)
    group = f'0:{session}:TIMIT:1'
    with path.open(encoding='utf-8', newline='') as stream:
        for line, row in enumerate(csv.DictReader(stream, delimiter='\t'), 2):
            if row['kind'] == 'word':
                groups[row['sentenceidx']].append((line, row))
    rows = []
    for sentence, tokens in groups.items():
        line_ids, words = zip(*tokens)
        name, = {Path(word['wavile']).name for word in words}
        match = STIMULUS.fullmatch(name)
        if not match or not sentence.isdigit():
            raise ValueError(f'Unexpected stimulus identity in session {session}')
        speaker, prompt = match.group(1).lower(), match.group(2).lower()
        onsets = [float(word['timeds']) for word in words]
        ends = [float(word['timeds']) + float(word['duration']) for word in words]
        indices = [int(word['wordidx']) for word in words]
        if (indices != list(range(len(words))) or sorted(onsets) != onsets
                or any(not (0 <= onset < end and abs(float(word['timemeg']) - onset) <= .004001)
                       for word, onset, end in zip(words, onsets, ends))):
            raise ValueError(f'Unaligned words in session {session}, sentence {sentence}')
        start, stop = round(250 * onsets[0]), round(250 * max(ends))
        text = ' '.join(word['segment'].strip() for word in words)
        if not 0 <= start < stop <= source['samples'] or not normalize(text):
            raise ValueError('Missing sentence text or crop outside recording')
        uid = hashlib.sha256(f'TIMIT:{session}:{sentence}:{speaker}:{prompt}'.encode()).hexdigest()
        rows.append({'span_id': uid, 'recording_group': group, 'speaker': speaker, 'prompt': prompt,
                     'exact_text': text, 'source_word_rows': list(line_ids),
                     'meg_start_sample': start, 'meg_end_sample': stop, 'h5': source['path']})
    rows.sort(key=lambda row: row['meg_start_sample'])
    if any(a['meg_end_sample'] > b['meg_start_sample'] for a, b in zip(rows, rows[1:])):
        raise ValueError(f'Overlapping sentence crops in TIMIT session {session}')
    return rows


def keys(rows, identity):
    return {identity(row) for row in rows}


def split(rows):
    if (len(CORE), len(DEVELOPMENT), bool(CORE & DEVELOPMENT)) != (24, 50, False):
        raise ValueError('Invalid published speaker inventories')
    eval_rows = {role: [row for row in rows if row['speaker'] in speakers and not row['prompt'].startswith('sa')]
                 for role, speakers in (('development', DEVELOPMENT), ('core_test', CORE))}
    development, test = eval_rows['development'], eval_rows['core_test']
    test_ids = keys(test, lambda row: row['prompt'])
    candidate = [row for row in rows if row['speaker'] not in (CORE | DEVELOPMENT)]
    excluded_speakers = {row['speaker'] for row in candidate if row['prompt'] in test_ids}
    paper = [row for row in candidate if row['speaker'] not in excluded_speakers]
    excluded_ids = keys(test + development, lambda row: row['prompt'])
    excluded_text = keys(test + development, lambda row: normalize(row['exact_text']))
    training = [row for row in paper if row['prompt'] not in excluded_ids
                and normalize(row['exact_text']) not in excluded_text]
    return {'training': training, **eval_rows}, paper, excluded_speakers


def describe(rows):
    repeats = Counter(row['prompt'] for row in rows)
    duration = [(row['meg_end_sample'] - row['meg_start_sample']) / 250 for row in rows]
    return {'rows': len(rows), 'speakers': len({row['speaker'] for row in rows}),
            'distinct_prompts': len(repeats), 'distinct_normalized_texts': len(keys(rows, lambda row: normalize(row['exact_text']))),
            'rows_by_prompt_type': dict(Counter(row['prompt'][:2].upper() for row in rows)),
            'rows_with_repeated_prompt': sum(n for n in repeats.values() if n > 1),
            'most_repeated_prompt_count': max(repeats.values()),
            'max_seconds': max(duration), 'median_seconds': statistics.median(duration),
            'over_10_seconds': sum(seconds > 10 for seconds in duration)}


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--disjoint-selection', action='store_true')
    args = parser.parse_args()
    rows, recordings = [], []
    for session in range(1, 15):
        stem = f'sub-0_ses-{session}_task-TIMIT_run-1'
        event = args.source / 'derivatives/events' / f'{stem}_events.tsv'
        signal, = (args.source / 'derivatives/serialised').glob(f'{stem}_*_meg.h5')
        source = recording_metadata(signal)
        current = intervals(event, source, session)
        rows.extend(current)
        recordings.append({'session': session, 'word_events_sha256': digest(event),
                           'recording': source, 'rows': len(current)})
    identities = {(row['speaker'], row['prompt']) for row in rows}
    if len(rows) != 6300 or len(identities) != 6300 or set(Counter(row['speaker'] for row in rows).values()) != {10}:
        raise ValueError('Unexpected TIMIT speaker/utterance inventory')
    if len({row['recording']['channel_order_sha256'] for row in recordings}) != 1:
        raise ValueError('Channel ordering varies across TIMIT recordings')
    cohorts, paper, excluded = split(rows)
    if (len(cohorts['development']), len(cohorts['core_test'])) != (400, 192):
        raise ValueError('Unexpected published development or core set size')
    intersections = []
    comparisons = (('paper_training', paper, 'development', cohorts['development']),
                   ('paper_training', paper, 'core_test', cohorts['core_test']),
                   ('training', cohorts['training'], 'development', cohorts['development']),
                   ('training', cohorts['training'], 'core_test', cohorts['core_test']),
                   ('development', cohorts['development'], 'core_test', cohorts['core_test']))
    for left, a, right, b in comparisons:
        shared_prompts = len(keys(a, lambda row: row['prompt']) & keys(b, lambda row: row['prompt']))
        shared_texts = len(keys(a, lambda row: normalize(row['exact_text'])) & keys(b, lambda row: normalize(row['exact_text'])))
        intersections.append({'left': left, 'right': right, 'shared_prompt_ids': shared_prompts,
                              'shared_normalized_texts': shared_texts})
        if left == 'training' and (shared_prompts or shared_texts):
            raise ValueError('Training overlaps evaluation')
    if args.disjoint_selection:
        test = cohorts['core_test']
        prompts = keys(test, lambda row: row['prompt'])
        texts = keys(test, lambda row: normalize(row['exact_text']))
        cohorts['official_development'] = cohorts['development']
        cohorts['development'] = [row for row in cohorts['development'] if row['prompt'] not in prompts
                                  and normalize(row['exact_text']) not in texts]
        if len(cohorts['development']) < 2:
            raise ValueError('No usable development subset disjoint from the core test')
        intersections.append({'left': 'checkpoint_selection', 'right': 'core_test',
                              'shared_prompt_ids': 0, 'shared_normalized_texts': 0})
    if any(row['meg_end_sample'] - row['meg_start_sample'] > PADDED_SAMPLES
           for role in ('training', 'development') for row in cohorts[role]):
        raise ValueError('A training or development sentence exceeds the input window')
    private_rows = [{**row, 'split': role} for role in ('training', 'development') for row in cohorts[role]]
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix='.timit-') as scratch:
        folder = Path(scratch) / 'audited'
        folder.mkdir(mode=0o700)
        ledger = folder / 'train_development.private.json'
        write(ledger, private_rows)
        write(folder / 'aggregate.json', {
            'status': 'TRAIN_DEVELOPMENT_METADATA_SEALED', 'full_release': describe(rows),
            'paper_training': describe(paper), 'cohorts': {role: describe(value) for role, value in cohorts.items()},
            'speaker_exclusions_for_core_prompt_overlap': len(excluded),
            'train_rows_purged_for_development_or_core_prompt_or_text_overlap': len(paper) - len(cohorts['training']),
            'overlap_audit': intersections, 'recordings': recordings, 'train_dev_ledger_sha256': digest(ledger),
            'runner_sha256': digest(Path(__file__)), 'sample_frequency': 250, 'padded_samples': PADDED_SAMPLES,
            'development_disjoint_from_core_test': args.disjoint_selection,
            'meg_signal_values_read': False, 'core_test_ledger_written': False,
            'external_endpoint_requests': 0, 'training_started': False,
        })
        if args.output.exists():
            raise FileExistsError(args.output)
        folder.rename(args.output)


if __name__ == '__main__':
    main()
