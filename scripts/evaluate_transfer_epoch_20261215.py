"""Evaluate the one retained checkpoint changed by the frozen development selector."""

from collections import Counter
import os
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace

import evaluate_t5_held_recordings_20261215 as prior

OUT = prior.ROOT / 'campaign-status/varsity_transfer_epoch_selection_20261215'


def paired_means(reports):
    return {metric: {condition: mean(report[metric][condition] for report in reports)
                     for condition in reports[0][metric]}
            for metric in ('content_f1', 'all_word_f1', 'wer')}


def main():
    path = Path(sys.argv[1])
    execution = prior.read(path, sys.argv[2])
    prior.require(execution['worker_sha256'] == prior.sha(Path(__file__))
                  and execution['original_worker_sha256'] == prior.sha(Path(prior.__file__)),
                  'Worker changed')
    prior.require(os.environ.get('SLURM_JOB_ID') and not prior.torch.cuda.is_available(),
                  'Expected CPU evaluation job')
    selection = prior.read(OUT / 'selection.json', execution['selection_sha256'])
    cell = execution['checkpoint']
    for key in ('epoch', 'update', 'manifest_sha256', 'model_state_sha256'):
        prior.require(cell[key] == selection['results'][cell['experiment']]['selected'][key],
                      'New checkpoint differs from the frozen selector')
    for exp, result in selection['results'].items():
        prior.require((result['selected']['epoch'] != result['previous']['epoch'])
                      == (exp == cell['experiment']), 'Unexpected additional checkpoint change')
    manifest, checkpoint, archived = prior.bind(cell)

    original = prior.read(prior.ROOT / 'experiment-plans/t5_held_recordings_20261215.json',
                          execution['original_lock_sha256'])
    aggregate = prior.read(prior.OUT / 'aggregate.json', execution['original_aggregate_sha256'])
    prior.require(aggregate['lock_sha256'] == execution['original_lock_sha256']
                  and aggregate['status'] == 'COMPLETED_RETROSPECTIVE_RECORDING_TRANSFER',
                  'Original result changed')
    rows = prior.held_rows(original)
    groups = [r['group'] for r in rows]
    targets = [r['sentence'] for r in rows]
    durations = [(r['end_sample'] - r['start_sample']) / 250 for r in rows]
    maps = prior.maps_for(SimpleNamespace(groups=groups, durations=durations))
    for old in original['checkpoints']:
        p = prior.read(prior.OUT / f"{old['experiment']}_private_panel.json")
        prior.require(p['cell'] == old and p['rows'] == 345 and p['targets'] == targets
                      and p['groups'] == groups and p['control_maps'] == maps,
                      'Paired rows or controls changed')
    prior.require(len(rows) == 345 and dict(Counter(groups)) == aggregate['groups'],
                  'Recording counts changed')

    os.umask(0o077)
    with (OUT / 'start.json').open('x') as handle:
        handle.write(str(os.environ['SLURM_JOB_ID']) + '\n')
    prior.torch.set_num_threads(4)
    prior.configure()
    prior.OUT = OUT
    updated = prior.evaluate(cell, manifest, checkpoint, archived, rows, maps)
    old_reports = aggregate['report']
    updated_groups = {g: prior.summarize(p) for g, p in updated['per_group'].items()}
    updated_summary = {'pooled': prior.summarize(updated), 'per_recording': updated_groups}
    prior.write(OUT / 'aggregate.json', {
        'status': 'COMPLETED_RETROSPECTIVE_EPOCH_SELECTION_FOLLOWUP',
        'groups': aggregate['groups'],
        'previous_seed85': old_reports['NCM-523'],
        'selected_seed85': updated_summary,
        'previous_three_seed_mean': aggregate['native_three_seed_mean'],
        'selected_three_seed_mean': paired_means([old_reports['NCM-520']['pooled'],
                                                  updated_summary['pooled'],
                                                  old_reports['NCM-526']['pooled']]),
        'previous_three_seed_mean_by_recording': {
            g: paired_means([old_reports[e]['per_recording'][g]
                             for e in ('NCM-520', 'NCM-523', 'NCM-526')]) for g in aggregate['groups']},
        'selected_three_seed_mean_by_recording': {
            g: paired_means([old_reports['NCM-520']['per_recording'][g],
                             updated_groups[g], old_reports['NCM-526']['per_recording'][g]])
            for g in aggregate['groups']},
        'same_rows_targets_and_controls': True,
        'development_replays': updated['development_replays'],
        'optimizer_updates': 0,
        'execution_sha256': prior.sha(path),
    })


if __name__ == '__main__':
    main()
