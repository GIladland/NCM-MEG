#!/usr/bin/env python3
"""Replace only zero-runtime CPU continuations after no-ADA preflight passes."""
import datetime
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'campaign-status/no_ada_20261111'
OLD = ROOT / 'campaign-status/principled_start_20261110'


def run(args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def main():
    receipt = OUT / 'routing_adoption.json'
    if receipt.exists():
        raise FileExistsError('Routing already adopted; inspect receipt')
    if json.loads((OUT / 'preflight.json').read_text())['status'] != 'PASSED':
        raise ValueError('CPU/provenance preflight must pass first')
    records = []
    for family in ['O768', 'O3072', 'DIRECT', 'T5O768']:
        ledger = json.loads((OLD / f'lane_{family}.json').read_text())
        prior = ledger['jobs'][-1]
        cid = prior['controller_job_id']
        detail = run(['scontrol', '--clusters=htc', 'show', 'job', str(cid), '-o'])
        if f'JobName=PNT_route_{family} ' not in detail or 'JobState=PENDING ' not in detail or 'RunTime=00:00:00 ' not in detail or 'UserId=glandau(' not in detail:
            raise ValueError('Controller is not an unused registered continuation: ' + str(cid))
        records.append({'family': family, 'finished_job': prior['job_id'],
                        'old_controller': cid, 'old_details': detail})
    # Preserve all identities before any scheduling mutation.
    (OUT / 'routing_adoption_prelaunch.json').write_text(json.dumps(records, indent=2) + '\n')
    for record in records:
        run(['scontrol', '--clusters=htc', 'hold', str(record['old_controller'])])
        detail = run(['scontrol', '--clusters=htc', 'show', 'job', str(record['old_controller']), '-o'])
        if 'JobState=PENDING ' not in detail or 'RunTime=00:00:00 ' not in detail:
            raise ValueError('Controller started during adoption; inspect preserved held graph')
    for record in records:
        cmd = ['sbatch', '--clusters=htc', '--hold', '--parsable',
               '--dependency=afterany:' + str(record['finished_job']),
               '--job-name=NAD_adopt_' + record['family'], 'submit-jobs/no_ada_dispatch.sbatch']
        record['new_controller'] = int(run(cmd).split(';')[0])
    adoption = {'status': 'HELD_REPLACEMENTS_REGISTERED',
        'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'records': records,
        'scientific_jobs_cancelled': 0, 'model_checkpoints_modified': 0,
        'original_scientific_sources_modified': False, 'maximum_GPU_jobs': 4,
        'maximum_no_ADA_GPU_jobs': 1, 'confirmation_opened': False}
    receipt.write_text(json.dumps(adoption, indent=2) + '\n')
    for record in records:
        ledger_path = OLD / f'lane_{record["family"]}.json'
        ledger = json.loads(ledger_path.read_text())
        ledger['jobs'][-1]['original_controller_job_id'] = record['old_controller']
        ledger['jobs'][-1]['controller_job_id'] = record['new_controller']
        ledger['operational_routing_amendment'] = str(receipt)
        ledger_path.write_text(json.dumps(ledger, indent=2) + '\n')
    adoption['status'] = 'APPLIED_VERIFIED'
    receipt.write_text(json.dumps(adoption, indent=2) + '\n')
    for record in records:
        run(['scancel', '--clusters=htc', str(record['old_controller'])])
    for record in records:
        run(['scontrol', '--clusters=htc', 'release', str(record['new_controller'])])
    print(receipt.read_text())


if __name__ == '__main__':
    main()
