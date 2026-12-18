"""Submit exactly one shared-cap-aware NCM weighting pilot allocation."""
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil

from admit_glance_sherlock_proof_20261217 import run, sha, write
from brainncm.slurm_inventory_20261201 import gpu_inventory

ROOT = Path('/data/engs-pnpl/glandau/BrainNCM')
STATUS = ROOT / 'campaign-status'
RECEIPT = STATUS / 'ncm520_meg_objective_pilot_20261217_submission.json'
WORKER = ROOT / 'scripts/train_ncm520_meg_objective_pilot_20261217.py'
PLAN = ROOT / 'experiment-plans/ncm520_meg_objective_pilot_20261217.json'
NAME = 'PNT_NCM520_meg_objectives'


def metrics_floor():
    # The pilot claims no model or resume space. Keep the 34-GiB free-space
    # floor and all existing legacy reservations in place.
    paths = (
        't5_scaling_20261207/training_state.json',
        't5_scaling_44k_20261208/training_state.json',
        'scaling_armeni_admission_20261210/state.json',
        'boilerplate_train_clean_dev_20261211/binding_v2/scale_55750/training_state.json',
        'boilerplate_train_clean_dev_20261211/binding_v2/scale_66842/training_state.json',
        'new_contenders_full_report_20261211/contribution_state.json',
    )
    free_required = 34 * 2**30
    for rel in paths:
        reserved = json.loads((STATUS / rel).read_text())['outstanding_bytes']
        assert type(reserved) is int and reserved >= 0
        free_required += reserved
    return free_required


def main():
    assert ROOT.cwd() == ROOT
    os.umask(0o077)
    assert json.loads(PLAN.read_text())['worker_sha256'] == sha(WORKER)
    assert not (STATUS / 'ncm520_meg_objective_pilot_20261217').exists()
    with (STATUS / 'no_ada_20261111/dispatcher.lock').open('r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        inventory = gpu_inventory(ROOT, runner=run)
        assert not RECEIPT.exists()
        assert len(inventory) < 4 and all(name != NAME for _, name in inventory), inventory
        assert shutil.disk_usage(ROOT).free >= metrics_floor() + 2**20
        identity = sha(PLAN)
        execute = shlex.join(['/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python',
                              str(WORKER), str(PLAN), identity])
        wrapper = ('export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 '
                   'CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=.:scripts:vendor/ncm '
                   'HF_HOME=artifacts/huggingface-cache XDG_CACHE_HOME=artifacts/runtime-cache '
                   'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; exec ' + execute)
        job = run(['sbatch', '-M','htc','--hold','--parsable','--partition=short',
                   '--account=engs-pnpl','--qos=standard','--gres=gpu:l40s:1',
                   '--constraint=gpu_sku:L40S&os:redhat9&os_version:9.4&os_flavour:AlmaLinux',
                   '--cpus-per-task=4','--mem=48G','--time=04:00:00','--time-min=02:15:00',
                   '--no-requeue',f'--job-name={NAME}','--output=submit-jobs/%x-%j.out',
                   '--error=submit-jobs/%x-%j.err','--wrap='+wrapper]).split(';')[0]
        assert job.isdecimal()
        try:
            detail = run(['scontrol','-M','htc','show','job',job,'-o'])
            fields = dict(part.split('=',1) for part in detail.split() if '=' in part)
            assert fields['Reason']=='JobHeldUser' and fields['WorkDir']==str(ROOT)
            assert fields['TresPerNode']=='gpu:l40s:1' and fields['QOS']=='standard'
            assert len(gpu_inventory(ROOT,runner=run))<=4
            assert shutil.disk_usage(ROOT).free >= metrics_floor() + 2**20
            result = {'job_id':job,'plan_sha256':identity,'worker_sha256':sha(WORKER),
                      'active_project_GPU_requests_before':inventory,'epochs_per_arm':2,
                      'persistent_model_bytes':0,'shared_metrics_allowance_bytes':2**20}
            write(RECEIPT,result)
            run(['scontrol','-M','htc','release',job])
            print(json.dumps(result),flush=True)
        except Exception:
            current = run(['squeue','-M','htc','-h','-j',job,'-o','%i|%j|%T|%R'])
            if current == f'{job}|{NAME}|PENDING|(JobHeldUser)':
                run(['scancel','-M','htc','-t','PENDING','-n',NAME,job])
            raise


if __name__=='__main__':
    main()
