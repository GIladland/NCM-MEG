"""Schedule the BrainMOSAIC pilot preflight and admit its first GPU fit."""

import fcntl
import os
from pathlib import Path
import shlex
import shutil
import sys
import time

from admit_glance_sherlock_proof_20261217 import ROOT, STATUS, read, run, sha, write
from brainncm.slurm_inventory_20261201 import gpu_inventory

OUT = STATUS/'brainmosaic_sherlock11k_20261218'
PLAN = ROOT/'experiment-plans/brainmosaic_sherlock11k_fit_20261218.json'
SCRIPT = Path(__file__).resolve()
WORKER = SCRIPT.with_name('train_brainmosaic_sherlock11k_20261218.py')
PYTHON = '/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python'
NAME = 'PNT_BrainMOSAIC_Sherlock11k'


def load_plan():
    plan = read(PLAN)
    assert sha(SCRIPT) == plan['admission_sha256'] and sha(WORKER) == plan['worker_sha256']
    assert sha(ROOT/'experiment-manifests/NCM-520.json') == plan['baseline_manifest_sha256']
    assert sha(OUT/'training_units.unembedded.json') == plan['inventory_sha256']
    return plan


def submit(arguments, *, name, duration, memory, gpu=False, dependency=None, hold=False):
    wrapper = ('export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 '
               'CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=.:scripts:vendor/ncm '
               'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; exec '+shlex.join(arguments))
    job = run(['sbatch','-M','htc','--parsable','--partition=short','--account=engs-pnpl',
               '--qos=standard',f'--time={duration}',f'--mem={memory}',
               '--cpus-per-task='+('4' if not name.endswith('_ctl') else '1'),
               *(['--gres=gpu:l40s:1','--constraint=gpu_sku:L40S&os:redhat9&os_version:9.4&os_flavour:AlmaLinux'] if gpu else []),
               *(['--dependency='+dependency, '--kill-on-invalid-dep=yes'] if dependency else []),
               *(['--hold'] if hold else []), '--no-requeue', f'--job-name={name}',
               '--output=submit-jobs/%x-%j.out','--error=submit-jobs/%x-%j.err','--wrap='+wrapper]).split(';')[0]
    assert job.isdecimal()
    return job


def schedule(plan, retry=False):
    with (OUT/'pilot_schedule.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = OUT/('fit_schedule_path_recovery.json' if retry else 'fit_schedule.json')
        if receipt.exists():
            print(read(receipt), flush=True)
            return
        assert not (OUT/'fit_preflight.json').exists()
        if retry:
            old=read(OUT/'fit_schedule.json')
            assert (old['proof_job_id'],old['controller_job_id'])==('9716203','9716204')
            accounting=run(['sacct','-M','htc','-X','-j','9716203,9716204','-nP','-o','JobIDRaw,State,ExitCode'])
            assert {'9716203|FAILED|1:0','9716204|CANCELLED|0:0'}.issubset(accounting.splitlines())
            error=ROOT/'submit-jobs/PNT_BrainMOSAIC_Sherlock11k_proof-9716203.err'
            assert error.read_text().rstrip().endswith("ModuleNotFoundError: No module named 'brainmosaic_sherlock_chunks'")
            assert not (OUT/'minilm_concept_bank.pt').exists()
        # 8,534 float32 vectors of width 384 take under 13 MiB, with room for
        # the tensor container, receipts and batch logs.
        assert shutil.disk_usage(ROOT).free >= plan['minimum_free_bytes'] + 20*2**20
        identity = sha(PLAN)
        proof = submit([PYTHON,str(WORKER),identity,'prepare'], name=NAME+'_proof',
                       duration='01:15:00', memory='16G')
        controller = submit(['python3',str(SCRIPT),'admit'], name=NAME+'_ctl', duration='04:00:00',
                            memory='1G', dependency=f'afterok:{proof}')
        result = {'proof_job_id': proof, 'controller_job_id': controller, 'plan_sha256': identity,
                  'earlier_controllers': plan['earlier_controllers']}
        write(receipt, result)
        print(result, flush=True)


def admit(plan):
    assert read(OUT/'fit_preflight.json')['plan_sha256'] == sha(PLAN)
    deadline = time.monotonic() + 3.75 * 3600
    receipt = OUT/'fit_admission.json'
    while time.monotonic() < deadline:
        with (STATUS/'no_ada_20261111/dispatcher.lock').open('r+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if receipt.exists():
                print(read(receipt), flush=True)
                return
            active = run(['squeue','-M','htc','-h','-u','glandau','-o','%i']).splitlines()
            waiting = set(active).intersection(plan['earlier_controllers'])
            inventory = gpu_inventory(ROOT, runner=run)
            if (not waiting and len(inventory) < 4 and all(name != NAME for _,name in inventory)
                    and shutil.disk_usage(ROOT).free >= plan['minimum_free_bytes'] + 112*2**20):
                identity = sha(PLAN)
                job = submit([PYTHON,str(WORKER),identity], name=NAME, duration='08:00:00',
                             memory='40G', gpu=True, hold=True)
                try:
                    detail = run(['scontrol','-M','htc','show','job',job,'-o'])
                    assert all(val in detail for val in ('Reason=JobHeldUser',f'WorkDir={ROOT}',
                                                        'QOS=standard','TresPerNode=gpu:l40s:1'))
                    assert len(gpu_inventory(ROOT, runner=run)) <= 4
                    run(['scontrol','-M','htc','release',job])
                    result = {'gpu_job_id': job, 'plan_sha256': identity, 'epochs': plan['epochs'],
                              'gpu_requests_before': inventory}
                    write(receipt, result)
                    print(result, flush=True)
                    return
                except Exception:
                    current = run(['squeue','-M','htc','-h','-j',job,'-o','%i|%j|%T|%R'])
                    if current == f'{job}|{NAME}|PENDING|(JobHeldUser)':
                        run(['scancel','-M','htc','-t','PENDING','-n',NAME,job])
                    raise
        time.sleep(60)
    write(OUT/'fit_admission_waited.json', {'status': 'WAITING_FOR_EARLIER_CONTROLLERS_GPU_OR_STORAGE',
                                            'plan_sha256': sha(PLAN)})


def main():
    plan = load_plan()
    assert ROOT.cwd() == ROOT
    os.umask(0o077)
    if sys.argv[1] in ('schedule','retry-path'):
        schedule(plan, retry=sys.argv[1]=='retry-path')
    else:
        assert sys.argv[1] == 'admit' and os.environ['SLURM_JOB_ID'].isdecimal()
        admit(plan)


if __name__ == '__main__':
    main()
