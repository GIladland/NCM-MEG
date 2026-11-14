#!/usr/bin/env python3
"""Bounded overnight smoke/capacity work, preserving four global GPU lanes."""
import datetime
import json
from pathlib import Path
import re
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from submit_joint_lexical import run, live, save
from validate_clean_direct import sha
from validate_ordered_prefix import registration, audit, validate, OUT
from start_ncm204_early_transition import graph


def main():
    if str(ROOT) != '/data/engs-pnpl/glandau/BrainNCM':
        raise ValueError('ARC only')
    reg = registration()
    path = OUT / 'execution.json'
    if path.exists():
        raise FileExistsError('Inspect prior execution; never duplicate submissions')
    if sha(OUT / 'numerical_checks.json') != reg['numerical_checks_sha256']:
        raise ValueError('Numerical receipt changed')
    for n in range(230, 242):
        validate(ROOT / f'experiment-manifests/NCM-{n}.json', pending=True, sources_only=True)
    proof = audit(ROOT / 'experiment-manifests/NCM-230.json', pending=True)
    if shutil.disk_usage(ROOT / 'artifacts').free < 12 * 1024**3:
        raise ValueError('Less than12GiB free for six small-stage exact resumes and atomic headroom')
    prior = live(9297395)
    retry = live(9297396)
    if retry['JobState'] != 'PENDING':
        raise ValueError('Repair lane has advanced; inspect its terminal state before attaching')
    before = graph()
    if before['maximum_gpu_antichain'] > 4:
        raise ValueError('Existing campaign exceeds fourGPU lanes')
    receipt = {'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'registration_sha256': sha(OUT / 'registration.json'), 'lineage_audit': proof,
        'graph_before': before, 'repair_primary_before': prior, 'repair_retry_before': retry,
        'new_jobs': [], 'released': False, 'scheduled_stages': ['smoke', 'capacity4'],
        'capacity32_and_full_submitted': False, 'final_test_opened': False,
        'storage_free_bytes': shutil.disk_usage(ROOT / 'artifacts').free}
    save(path, receipt)
    def persist():
        save(path, receipt)
    def pair(eid, endpoint, wall, deps):
        first = None
        for attempt in (1, 2):
            env = f'ALL,NCM_ORDERED_ID={eid},NCM_ORDERED_END={endpoint}'
            if first:
                env += ',NCM_ORDERED_PREVIOUS=' + str(first)
            cmd = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--time=' + wall,
                '--job-name=' + eid.replace('-', '') + f'_ordered_{endpoint}_a{attempt}', '--export=' + env]
            if deps:
                cmd += ['--dependency=afterany:' + ':'.join(map(str, deps))]
            cmd += ['submit-jobs/ordered_prefix.sbatch']
            jid = int(run(cmd).split(';')[0])
            row = {'job_id': jid, 'experiment_id': eid, 'end_update': endpoint, 'wall': wall,
                   'dependencies': deps, 'retry_of': first, 'released': False}
            receipt['new_jobs'].append(row); persist()
            state = live(jid)
            if state['JobState'] != 'PENDING' or state['RunTime'] != '00:00:00' or 'gres/gpu=1' not in state.get('TRES', ''):
                raise ValueError('Unexpected held resources')
            row['held_audit'] = state; persist()
            first = first or jid
            deps = [jid]
        return jid
    held_old = False
    try:
        current = live(9297395)
        prioritize = current['JobState'] == 'PENDING' and current['RunTime'] == '00:00:00'
        if prioritize:
            run(['scontrol', '--clusters=htc', 'hold', '9297395'])
            held_old = True
            current = live(9297395)
            if current['JobState'] != 'PENDING' or current['RunTime'] != '00:00:00':
                raise ValueError('Repair started during hold; no writer modification allowed')
            deps = []
        else:
            deps = [9297396]
        for n in [230, 234, 238]:
            tail = pair(f'NCM-{n}', 2, '00:45:00', deps)
            deps = [tail]
        if prioritize:
            old = current.get('Dependency', '(null)')
            if old != '(null)' and ('afterok' in old or 'afternotok' in old or '?' in old):
                raise ValueError('Unexpected original dependency semantics')
            original_dependencies = '' if old == '(null)' else re.sub(r'\([^)]*\)', '', old)
            new = (original_dependencies + ',' if original_dependencies else '') + 'afterany:' + str(tail)
            run(['scontrol', '--clusters=htc', 'update', 'JobId=9297395', 'Dependency=' + new])
            receipt['repair_resource_edge'] = {'before': old, 'after': live(9297395)['Dependency'],
                'scientific_settings_unchanged': True}
            deps = [9297396]
            persist()
        for n in [231, 235, 239]:
            tail = pair(f'NCM-{n}', 5000, '08:00:00', deps)
            deps = [tail]
        after = graph()
        receipt['graph_held'] = after; persist()
        if after['maximum_gpu_antichain'] > 4:
            raise ValueError('New graph exceeds fourGPU lanes')
        for row in receipt['new_jobs']:
            run(['scontrol', '--clusters=htc', 'release', str(row['job_id'])])
            row['released'] = True; persist()
        if held_old:
            run(['scontrol', '--clusters=htc', 'release', '9297395'])
            held_old = False
        receipt['released'] = True; persist()
        print(json.dumps({'status': 'RELEASED', 'first_job': receipt['new_jobs'][0]['job_id'],
            'maximum_gpu_antichain': after['maximum_gpu_antichain'], 'smoke_arms': [230, 234, 238],
            'capacity4_arms': [231, 235, 239], 'larger_gates_submitted': False}))
    except Exception as exc:
        receipt['operator_failure'] = repr(exc)
        receipt['repair_held_for_inspection'] = held_old
        persist()
        raise


if __name__ == '__main__':
    main()
