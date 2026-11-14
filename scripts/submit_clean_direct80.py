#!/usr/bin/env python3
"""Insert a fourth resource lane before pending200, preserve all active writers."""
import datetime
import json
from pathlib import Path
import re
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from clean_direct80_support import OUT, ENDS, validate
from submit_joint_lexical import run, live, save
from start_ncm204_early_transition import graph
from validate_clean_direct import sha


def main():
    if str(ROOT) != '/data/engs-pnpl/glandau/BrainNCM': raise ValueError('ARC only')
    path = OUT / 'jobs.json'
    if path.exists(): raise FileExistsError('Inspect existing80-epoch jobs; never duplicate')
    m = validate(ROOT / 'experiment-manifests/NCM-226.json')
    from run_clean_direct80 import build_source
    build_source()
    reg = json.loads((OUT / 'registration.json').read_text())
    if shutil.disk_usage(ROOT / 'artifacts').free < reg['resources']['minimum_submission_free_GiB'] * 1024**3:
        raise ValueError('Insufficient registered12GiB headroom')
    old = live(9291418)
    if old['JobState'] != 'PENDING' or old['RunTime'] != '00:00:00':
        raise ValueError('200 has started; preserve writer and inspect resource graph')
    before = graph()
    if before['maximum_gpu_antichain'] > 4: raise ValueError('Existing graph exceeds4')
    receipt = {'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'registration_sha256': sha(OUT / 'registration.json'), 'graph_before': before,
        'original200_root': old, 'new_jobs': [], 'observers': [], 'released': False,
        'active_writer_mutations': 0, 'final_test_opened': False}
    save(path, receipt)
    try:
        run(['scontrol', '--clusters=htc', 'hold', '9291418'])
        predecessor = None
        for end in ENDS[1:]:
            primary = None
            for attempt in [1, 2]:
                env = 'ALL,NCM_DIRECT80_END=' + str(end)
                if attempt == 2: env += ',NCM_DIRECT80_PREVIOUS=' + str(primary)
                cmd = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--time=06:00:00',
                    f'--job-name=NCM226_ext{end}_a{attempt}', '--export=' + env]
                if predecessor: cmd += ['--dependency=afterany:' + str(predecessor)]
                cmd += ['submit-jobs/clean_direct80.sbatch']
                jid = int(run(cmd).split(';')[0]); state = live(jid)
                row = {'job_id': jid, 'end_update': end, 'attempt': attempt,
                    'predecessor': predecessor, 'held_state': state, 'released': False}
                receipt['new_jobs'].append(row); save(path, receipt)
                if state['JobState'] != 'PENDING' or state['RunTime'] != '00:00:00' or 'gres/gpu=1' not in state.get('TRES', ''):
                    raise ValueError('Held80-epoch resource mismatch')
                if attempt == 1: primary = jid
                predecessor = jid
        current = live(9291418); dependency = current['Dependency']
        if '?' in dependency or 'afterok' in dependency or 'afternotok' in dependency:
            raise ValueError('Unexpected original200 dependency semantics')
        ids = [int(x) for x in re.findall(r'afterany:(\d+)', dependency)]
        if not ids: raise ValueError('Original200 resource prerequisite missing')
        desired = 'afterany:' + ':'.join(map(str, [*ids, predecessor]))
        run(['scontrol', '--clusters=htc', 'update', 'JobId=9291418', 'Dependency=' + desired])
        receipt['resource_override'] = {'job_id': 9291418, 'before': dependency, 'after': live(9291418)['Dependency'],
            'original199_scientific_gate_preserved': True}
        proof = graph(); receipt['graph_held'] = proof; save(path, receipt)
        if proof['maximum_gpu_antichain'] > 4: raise ValueError('80-epoch extension exceeds4 GPU lanes')
        previous = None
        command = ('cd /data/engs-pnpl/glandau/BrainNCM && PYTHONNOUSERSITE=1 PYTHONPATH=.:scripts '
            '/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/watch_clean_direct80.py --window ')
        for i in range(reg['observer']['windows']):
            deps = ('afterany:' + str(previous)) if previous else ('after:' + str(receipt['new_jobs'][0]['job_id']))
            args = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--partition=short', '--qos=standard',
                '--account=engs-pnpl', '--time=01:10:00', '--cpus-per-task=1', '--mem=2G',
                f'--job-name=NCM226_track_{i}', '--dependency=' + deps,
                '--output=submit-jobs/%x-%j.out', '--error=submit-jobs/%x-%j.err', '--wrap', command + str(i)]
            jid = int(run(args).split(';')[0]); state = live(jid)
            receipt['observers'].append({'job_id': jid, 'released': False}); save(path, receipt)
            if state['JobState'] != 'PENDING' or 'gres/gpu' in state.get('TRES', ''):
                raise ValueError('Observer must be CPU-only')
            previous = jid
        for row in receipt['new_jobs'] + receipt['observers']:
            run(['scontrol', '--clusters=htc', 'release', str(row['job_id'])]); row['released'] = True; save(path, receipt)
        run(['scontrol', '--clusters=htc', 'release', '9291418'])
        receipt['released'] = True; save(path, receipt)
        print(json.dumps({'status': 'RELEASED', 'experiment_id': 'NCM-226', 'target_epochs': 80,
            'target_updates': 113200, 'first_job': receipt['new_jobs'][0]['job_id'], 'gpu_width': proof['maximum_gpu_antichain'],
            'same_wandb_run': m['wandb']['run_id']}))
    except Exception as exc:
        receipt['operator_failure'] = repr(exc); save(path, receipt); raise


if __name__ == '__main__':
    main()
