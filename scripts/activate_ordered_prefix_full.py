#!/usr/bin/env python3
"""Advance the existing ordered-prefix study after passed capacity4/storage review."""
import datetime
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from submit_joint_lexical import live, run, save
from validate_clean_direct import sha
from validate_ordered_prefix import audit, registration, validate
from start_ncm204_early_transition import graph

OUT = ROOT / 'campaign-status/ordered_prefix_20261108/full_activation_20261108'
LANES = [
    {'arm': 'ordered768', 'capacity': 236, 'full': 237, 'capacity4': 235,
     'resource_predecessor': None, 'successor': None},
    {'arm': 'ordered3072', 'capacity': 240, 'full': 241, 'capacity4': 239,
     'resource_predecessor': 9291417, 'successor': 9294417},
    {'arm': 'pooled768', 'capacity': 232, 'full': 233, 'capacity4': 231,
     'resource_predecessor': 9291434, 'successor': 9291435},
]


def clean_dependency(value):
    return '' if value == '(null)' else re.sub(r'\([^)]*\)', '', value)


def pending(state):
    return state['JobState'] == 'PENDING' and state['RunTime'] == '00:00:00'


def main():
    if str(ROOT) != '/data/engs-pnpl/glandau/BrainNCM':
        raise ValueError('ARC only')
    path = OUT / 'execution.json'
    if path.exists():
        raise FileExistsError('Existing activation record; inspect it before any further submission')
    study = registration()
    free = shutil.disk_usage(ROOT / 'artifacts').free
    if free < 30 * 1024**3:
        raise ValueError('Less than30GiB headroom for three full states and concurrent atomic saves')
    old = {lane['successor']: live(lane['successor']) for lane in LANES if lane['successor']}
    if not all(pending(state) for state in old.values()):
        raise ValueError('Proposed resource successor already started; replan before mutation')
    for lane in LANES:
        gate_path = ROOT / f"artifacts/NCM-{lane['capacity4']}/result.json"
        gate = json.loads(gate_path.read_text())
        if (gate['status'] != 'PASSED_FITTED' or gate['updates_completed'] != 5000
                or gate['manifest_sha256'] != sha(ROOT / f"experiment-manifests/NCM-{lane['capacity4']}.json")
                or not gate['checkpoint_reload_identical']):
            raise ValueError('Incomplete/wrong-lineage capacity4 result')
        for number in [lane['capacity'], lane['full']]:
            validate(ROOT / f'experiment-manifests/NCM-{number}.json', pending=True, sources_only=True)
            if (ROOT / f'artifacts/NCM-{number}/runtime.json').exists():
                raise ValueError('Stage already executed; prevent duplicate writer')
    reg = {
        'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'authorization': 'User2026-11-08 requests progress on semantic+temporal concatenation, pooled/nonpooled and bottleneck arms, with results tomorrow; earlier authorization covers this study and fitted gates.',
        'change': 'After completed capacity4 and storage review, schedule existing capacity32 and full60k stages. Three lanes replace current196/200 boundary slots and use the free fourth lane.',
        'study_registration_sha256': sha(ROOT / 'campaign-status/ordered_prefix_20261108/registration.json'),
        'source_sha256': sha(__file__), 'lanes': LANES, 'storage_free_bytes': free,
        'manifest_sha256': {f'NCM-{n}': study['manifest_sha256'][f'NCM-{n}']
            for lane in LANES for n in [lane['capacity'], lane['full']]},
        'capacity32_updates': 10000, 'full_updates': 60000,
        'capacity32_wall': '12:00:00', 'full_segment_wall': '06:00:00',
        'infrastructure_only_retries_per_segment': 1, 'max_campaign_gpus': 4,
        'qos': 'standard', 'scientific_gates_waived': 0,
        'fresh_restart_each_stage': True, 'final_test_opened': False,
        'resource_successors_before': old,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'registration.json').exists():
        raise FileExistsError('Preserve prior activation registration')
    save(OUT / 'registration.json', reg)
    receipt = {'registration_sha256': sha(OUT / 'registration.json'), 'held_existing': [],
        'rewired_existing': [], 'new_jobs': [], 'released': False, 'final_test_opened': False}
    save(path, receipt)
    def persist():
        save(path, receipt)
    try:
        # Reserve only the two still-pending future boundaries before auditing.
        for job in old:
            if not pending(live(job)):
                raise ValueError('Future boundary advanced before hold')
            run(['scontrol', '--clusters=htc', 'hold', str(job)])
            receipt['held_existing'].append(job)
            persist()
        receipt['lineage_audits'] = {f"NCM-{lane['capacity']}": audit(
            ROOT / f"experiment-manifests/NCM-{lane['capacity']}.json", pending=False) for lane in LANES}
        from run_ordered_prefix import build_source
        source = build_source()
        receipt['generated_runtime_source_sha256'] = __import__('hashlib').sha256(source.encode()).hexdigest()
        receipt['graph_before'] = graph()
        if receipt['graph_before']['maximum_gpu_antichain'] > 3:
            raise ValueError('Fourth lane is no longer free; held jobs require a new resource plan')
        persist()

        for lane in LANES:
            predecessor = lane['resource_predecessor']
            plan = [(lane['capacity'], 10000, '12:00:00')]
            plan += [(lane['full'], endpoint, '06:00:00') for endpoint in range(5000, 60001, 5000)]
            for number, endpoint, wall in plan:
                primary = None
                for attempt in [1, 2]:
                    env = f'ALL,NCM_ORDERED_ID=NCM-{number},NCM_ORDERED_END={endpoint}'
                    if primary:
                        env += ',NCM_ORDERED_PREVIOUS=' + str(primary)
                    command = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--time=' + wall,
                        '--job-name=' + f'NCM{number}_hybrid_{endpoint}_a{attempt}', '--export=' + env]
                    if predecessor:
                        command += ['--dependency=afterany:' + str(predecessor)]
                    command += ['submit-jobs/ordered_prefix.sbatch']
                    job = int(run(command).split(';')[0])
                    row = {'job_id': job, 'experiment_id': f'NCM-{number}', 'arm': lane['arm'],
                        'end_update': endpoint, 'attempt': attempt, 'predecessor': predecessor,
                        'released': False}
                    receipt['new_jobs'].append(row)
                    persist()
                    state = live(job)
                    if (not pending(state) or state['QOS'] != 'standard'
                            or 'gres/gpu=1' not in state.get('TRES', '')):
                        raise ValueError('Held resource check failed')
                    row['held_audit'] = state
                    primary = primary or job
                    predecessor = job
                    persist()
            if lane['successor']:
                job = lane['successor']
                if not pending(live(job)):
                    raise ValueError('Held successor advanced')
                dependency = clean_dependency(old[job]['Dependency'])
                dependency = (dependency + ',' if dependency else '') + 'afterany:' + str(predecessor)
                run(['scontrol', '--clusters=htc', 'update', f'JobId={job}', 'Dependency=' + dependency])
                receipt['rewired_existing'].append({'job_id': job, 'before': old[job]['Dependency'],
                    'after': live(job)['Dependency']})
                persist()
        registration()
        receipt['graph_held'] = graph()
        persist()
        if receipt['graph_held']['maximum_gpu_antichain'] > 4:
            raise ValueError('Global GPU graph exceeds four')
        for row in receipt['new_jobs']:
            run(['scontrol', '--clusters=htc', 'release', str(row['job_id'])])
            row['released'] = True
            persist()
        for job in list(receipt['held_existing']):
            run(['scontrol', '--clusters=htc', 'release', str(job)])
            receipt['held_existing'].remove(job)
            persist()
        receipt['released'] = True
        receipt['completed_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        persist()
        print(json.dumps({'status': 'RELEASED', 'new_jobs': len(receipt['new_jobs']),
            'maximum_gpu_antichain': receipt['graph_held']['maximum_gpu_antichain'],
            'capacity32_roots': [row['job_id'] for row in receipt['new_jobs']
                if row['end_update'] == 10000 and row['attempt'] == 1 and row['experiment_id'] in ['NCM-232', 'NCM-236', 'NCM-240']]}), flush=True)
    except Exception as exc:
        receipt['error'] = repr(exc)
        receipt['requires_operator_inspection'] = True
        persist()
        raise


if __name__ == '__main__':
    main()
