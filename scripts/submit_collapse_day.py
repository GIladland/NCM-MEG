#!/usr/bin/env python3
"""Hold, audit and release bounded work on existing four-GPU resource lanes."""
import datetime
import json
from pathlib import Path
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from submit_joint_lexical import run, live, save
from validate_clean_direct import sha
from validate_collapse_day import OUT, registration, validate, audit, validate_decoder, CONTRACT
from start_ncm204_early_transition import graph


def plans():
    initial = [(n, 2, '00:45:00') for n in [209, 213, 217]]
    initial += [(n, 5000, '08:00:00') for n in [210, 214, 218]]
    remaining = [(n, 10000, '12:00:00') for n in [211, 215, 219]]
    remaining += [(n, end, '06:00:00') for end in range(5000, 60001, 5000) for n in [212, 216, 220]]
    return initial, remaining


def main():
    if str(ROOT) != '/data/engs-pnpl/glandau/BrainNCM':
        raise ValueError('ARC only')
    reg = registration()
    receipt_path = OUT / 'execution.json'
    if receipt_path.exists():
        raise FileExistsError('Inspect existing execution; never duplicate jobs')
    for n in range(209, 221):
        validate(ROOT / f'experiment-manifests/NCM-{n}.json', pending=True, sources_only=True)
    proof = audit(ROOT / 'experiment-manifests/NCM-209.json', pending=True)
    for n in [221, 222, 223]:
        validate_decoder(ROOT / f'experiment-manifests/NCM-{n}.json', pending=True)
    from run_collapse_day import build_source
    from evaluate_collapse_day import build_source as frozen_source
    build_source(); frozen_source()
    cleanup = json.loads((OUT / 'storage_cleanup/receipt.json').read_text())
    if not cleanup.get('applied') or shutil.disk_usage(ROOT / 'artifacts').free < 22 * 1024**3:
        raise ValueError('Less than registered22GiB headroom or cleanup incomplete')
    if any((ROOT / f'artifacts/NCM-{n}').exists() for n in range(209, 224)):
        raise ValueError('A new scientific artifact root already exists')
    old200 = live(9291418)
    if old200['JobState'] != 'PENDING' or old200['RunTime'] != '00:00:00':
        raise ValueError('NCM200 resource successor already started; preserve writer')
    extension = live(9288737)
    if extension['JobState'] not in {'PENDING', 'RUNNING'}:
        raise ValueError('Inspect completed/purged205 resource predecessor before submission')
    before = graph()
    if before['maximum_gpu_antichain'] > 4:
        raise ValueError('Existing campaign graph exceeds4')
    receipt = {'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'registration_sha256': sha(OUT / 'registration.json'), 'lineage_audit': proof,
        'graph_before': before, 'old_NCM200_root': old200, 'NCM205_resource_tail': extension,
        'new_jobs': [], 'observer_jobs': [], 'released': False, 'active_writer_mutations': 0,
        'storage_free_bytes': shutil.disk_usage(ROOT / 'artifacts').free, 'final_test_opened': False}
    save(receipt_path, receipt)
    def persist():
        save(receipt_path, receipt)
    def submit(number, endpoint, wall, deps, previous=None, parent=None):
        env = f'ALL,NCM_DAY_PARENT={parent}' if parent else f'ALL,NCM_DAY_ID=NCM-{number},NCM_DAY_END={endpoint}'
        if previous:
            env += ',NCM_DAY_PREVIOUS=' + str(previous)
        command = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--time=' + wall,
            f'--job-name=NCM{number}_day_{endpoint}_' + ('retry' if previous else 'primary'), '--export=' + env]
        if deps:
            command += ['--dependency=afterany:' + ':'.join(map(str, deps))]
        command += ['submit-jobs/collapse_day_coarse.sbatch' if parent else 'submit-jobs/collapse_day.sbatch']
        jid = int(run(command).split(';')[0])
        row = {'job_id': jid, 'experiment_id': f'NCM-{number}', 'end_update': endpoint,
               'dependencies': list(deps), 'retry_of': previous, 'parent': parent, 'wall': wall, 'released': False}
        receipt['new_jobs'].append(row); persist()
        state = live(jid)
        if state['JobState'] != 'PENDING' or state['RunTime'] != '00:00:00' or 'gres/gpu=1' not in state.get('TRES', ''):
            raise ValueError('Held GPU resource verification failed')
        row['held_audit'] = state; persist()
        return jid
    def pair(number, endpoint, wall, deps, parent=None):
        first = submit(number, endpoint, wall, deps, parent=parent)
        return submit(number, endpoint, wall, [first], previous=first, parent=parent)
    try:
        run(['scontrol', '--clusters=htc', 'hold', '9291418'])
        initial, remaining = plans()
        tail = None
        for number, endpoint, wall in initial:
            tail = pair(number, endpoint, wall, [tail] if tail else [])
        receipt['initial_new_lane_tail'] = tail; persist()
        # Add a resource wait; preserve every original scientific/resource edge.
        # The root is held and has never begun, so no training writer changes.
        current = live(9291418)
        dependency = current.get('Dependency', '(null)')
        import re
        ids = [int(x) for x in re.findall(r'(?:afterany|afterok|afternotok):(\d+)', dependency)]
        if not ids or 'afterok' in dependency or 'afternotok' in dependency or '?' in dependency:
            raise ValueError('Unexpected original200 resource dependency semantics')
        desired = 'afterany:' + ':'.join(map(str, [*ids, tail]))
        run(['scontrol', '--clusters=htc', 'update', 'JobId=9291418', 'Dependency=' + desired])
        receipt['NCM200_resource_override'] = {'before': dependency, 'after': live(9291418)['Dependency'],
            'scientific_prerequisite_unchanged': 'NCM199 PASSED_FITTED required by original worker'}
        persist()
        deps = [tail, 9288737]
        for number, endpoint, wall in remaining:
            tail = pair(number, endpoint, wall, deps)
            deps = [tail]
        for number, parent in [(221, 212), (222, 216), (223, 220)]:
            tail = pair(number, 60000, '04:00:00', [tail], parent=parent)
        receipt['remaining_new_lane_tail'] = tail
        held = graph()
        if held['maximum_gpu_antichain'] > 4:
            raise ValueError('Held graph exceeds four GPUs')
        # graph()'s ancestor recursion also fails closed on cycles.
        receipt['graph_held'] = held; receipt['graph_verified'] = True; persist()
        previous = None
        contract = json.loads((ROOT / CONTRACT).read_text())
        for window in range(contract['observer']['windows']):
            cmd = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--time=01:10:00',
                f'--job-name=NCMday_track_{window}', '--export=ALL,NCM_DAY_WINDOW=' + str(window)]
            if previous:
                cmd += ['--dependency=afterany:' + str(previous)]
            cmd += ['submit-jobs/watch_collapse_day.sbatch']
            jid = int(run(cmd).split(';')[0]); previous = jid
            row = {'job_id': jid, 'window': window, 'released': False}
            receipt['observer_jobs'].append(row); persist()
            state = live(jid)
            if state['JobState'] != 'PENDING' or 'gres/gpu=' in state.get('TRES', ''):
                raise ValueError('Observer must be CPU-only')
        for row in receipt['new_jobs'] + receipt['observer_jobs']:
            run(['scontrol', '--clusters=htc', 'release', str(row['job_id'])])
            row['released'] = True; persist()
        run(['scontrol', '--clusters=htc', 'release', '9291418'])
        receipt['released'] = True; persist()
        print(json.dumps({'status': 'RELEASED', 'new_gpu_allocations': len(receipt['new_jobs']),
            'full_training_arms': [212, 216, 220], 'first_job': receipt['new_jobs'][0]['job_id'],
            'maximum_gpu_antichain': held['maximum_gpu_antichain'], 'final_test_opened': False}))
    except Exception as exc:
        receipt['operator_failure'] = repr(exc); persist(); raise


if __name__ == '__main__':
    main()
