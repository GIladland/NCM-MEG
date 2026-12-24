"""Seal the published LibriBrain100 MOCHA-TIMIT split and prepare local training targets."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import FunctionType

import numpy as np

from prepare_libribrain_timit_inputs_20261222 import ROOT, cached_labels, dev_controls, local_targets, train_moments
from prepare_libribrain_timit_split_20261222 import describe, digest, intervals, normalize, recording_metadata, write

SOURCE = Path('/data/engs-pnpl/datasets/LibriBrain2/MOCHATIMIT')
WORK = ROOT / 'campaign-status/libribrain_mocha_timit_20261222'
STIMULUS = re.compile(r'(fsew0|msak0)_(\d{3})\.wav', re.I)


def audit():
    read_intervals = FunctionType(intervals.__code__, {**intervals.__globals__, 'STIMULUS': STIMULUS})
    sessions, recordings = {}, []
    for session in range(1, 5):
        stem = f'sub-0_ses-{session}_task-MOCHATIMIT_run-1'
        events = SOURCE / 'derivatives/events' / f'{stem}_events.tsv'
        signal, = (SOURCE / 'derivatives/serialised').glob(f'{stem}_*_meg.h5')
        recording = recording_metadata(signal)
        rows = read_intervals(events, recording, session)
        for row in rows:
            row['recording_group'] = f'0:{session}:MOCHATIMIT:1'
            row['span_id'] = hashlib.sha256(f"MOCHATIMIT:{session}:{row['span_id']}".encode()).hexdigest()
        if len(rows) != 230 or len({stimulus(row) for row in rows}) != 230:
            raise ValueError(f'Expected 230 distinct stimuli in session {session}')
        sessions[session] = rows
        recordings.append({'session': session, 'recording': recording,
                           'word_events_sha256': digest(events), 'rows': len(rows)})
    if len({item['recording']['channel_order_sha256'] for item in recordings}) != 1:
        raise ValueError('Sensor order changed between sessions')
    inventory = {index: {row['prompt']: row for row in rows} for index, rows in sessions.items()}
    if (inventory[1].keys() != inventory[4].keys() or inventory[2].keys() != inventory[3].keys()
            or inventory[1].keys() & inventory[2].keys()):
        raise ValueError('Repeated stimulus inventory differs from the published four-session protocol')
    pair_stats = []
    for a, b in ((1, 4), (2, 3)):
        pairs = [(row, inventory[b][prompt]) for prompt, row in inventory[a].items()]
        if not all(left['speaker'] != right['speaker'] for left, right in pairs):
            raise ValueError('Expected repeats read by different speakers')
        pair_stats.append({'sessions': [a, b], 'prompt_pairs': len(pairs),
                           'same_normalized_transcript': sum(normalize(left['exact_text']) == normalize(right['exact_text'])
                                                             for left, right in pairs)})
    validation = sessions[2][:115]
    selected = {row['prompt'] for row in validation}
    roles = {'training': sessions[1] + sessions[4],
             'development': validation,
             'test': [row for row in sessions[3] if row['prompt'] not in selected]}
    for key in (stimulus, lambda row: row['prompt'], lambda row: normalize(row['exact_text'])):
        train, dev, test = ({key(row) for row in rows} for rows in roles.values())
        if train & dev or train & test or dev & test:
            raise ValueError('A stimulus, prompt or normalized transcript is shared across splits')
    duration = {}
    for role, rows in roles.items():
        summary = describe(rows)
        summary.pop('rows_by_prompt_type')
        duration[role] = summary
    summary = {'status': 'MOCHA_TIMIT_SPLIT_VERIFIED', 'cohorts': duration,
               'recordings': recordings, 'paired_repeat_groups': pair_stats,
               'train_development_test_prompt_disjoint': True, 'test_signals_read': False,
               'external_endpoint_requests': 0}
    return roles, summary


def stimulus(row):
    return row['speaker'], row['prompt']


def main():
    job = os.environ['SLURM_JOB_ID']
    os.umask(0o077)
    if (WORK / 'prepared').exists() or (WORK / 'split.json').exists():
        raise FileExistsError('Existing MOCHA-TIMIT artifacts require readback')
    roles, summary = audit()
    rows = [{**row, 'split': role} for role in ('training', 'development') for row in roles[role]]
    indices, values, coverage = cached_labels(rows)
    summary = {**summary, 'job_id': job, 'ada_cache_audit': coverage}
    ledger = WORK / 'train_development.private.json'
    write(ledger, rows)
    write(WORK / 'split.json', {**summary, 'train_dev_ledger_sha256': digest(ledger)})
    print(json.dumps({key: summary[key] for key in ('status', 'cohorts', 'ada_cache_audit')}), flush=True)
    with TemporaryDirectory(dir=WORK, prefix='.prepare-') as temp:
        folder = Path(temp) / 'prepared'
        folder.mkdir(mode=0o700)
        np.save(folder / 'cached_ada_indices.npy', np.asarray(indices, dtype=np.int64))
        np.save(folder / 'cached_ada_values.npy', values)
        write(folder / 'normalization.json', train_moments(rows, summary['recordings']))
        write(folder / 'development_controls.json', dev_controls(rows))
        local_targets(rows, folder)
        write(folder / 'READY.json', {'status': 'MOCHA_TIMIT_LOCAL_INPUTS_PREPARED', 'job': job,
                                      'ledger_sha256': digest(ledger), 'test_signals_read': False,
                                      'ada_cache_audit': coverage,
                                      'files': {p.name: digest(p) for p in folder.iterdir()}})
        folder.rename(WORK / 'prepared')
    print('Completed MOCHA-TIMIT local target preparation', flush=True)


if __name__ == '__main__':
    main()
