"""Follow the GLANCE stop receipt and admit the frozen Sherlock 8 evaluation."""

import fcntl
import os
from pathlib import Path
import shlex
import sys

from admit_glance_sherlock_proof_20261217 import ROOT, run, sha, read, write
from prepare_glance_sherlock8_test_20261218 import OUT, PLAN, plan_identity, select_checkpoint

SCRIPT = Path(__file__).resolve()
TASKS = ROOT/'experiment-plans/sherlock8_test_evaluators_20261218.json'
GENERATE = SCRIPT.with_name('evaluate_generators_sherlock8_test_20261218.py')
PYTHON = '/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python'


def submit(cmd, job_name, time, mem, cpus=1, extra=()):
    wrapper = ('export PYTHONPATH=.:scripts:vendor/ncm OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 '
               'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false; exec '
               +shlex.join(cmd))
    job = run(['sbatch','-M','htc','--parsable','--partition=short','--account=engs-pnpl',
               '--qos=standard',f'--job-name={job_name}',f'--time={time}',f'--mem={mem}',
               f'--cpus-per-task={cpus}',*extra,
               '--output=submit-jobs/%x-%j.out','--error=submit-jobs/%x-%j.err','--wrap='+wrapper])
    job = job.split(';')[0]
    assert job.isdecimal()
    return job


def register_follow(training_job, observer_job):
    assert training_job.isdecimal() and observer_job.isdecimal()
    path=OUT/f'watch_after_{training_job}.json'
    if path.exists():
        return read(path)
    job=submit(['python3', str(SCRIPT),'follow',training_job],'PNT_GLANCE_SH8_loss_lock',
               '00:20:00','1G',extra=(f'--dependency=afterany:{observer_job}',))
    note={'training_job':training_job,'training_observer':observer_job,'selection_job':job}
    write(path,note)
    return note


def follow(training_job,plan):
    from continue_glance_to_loss_plateau_20261218 import OBSERVER

    path=OBSERVER/f'after_{training_job}.json'
    if not path.exists():
        raise RuntimeError('The GLANCE training controller did not publish a decision')
    state=read(path)
    status=state['status']
    if status=='CONTINUATION_SUBMITTED':
        print(register_follow(state['gpu_job'],state['observer_job']),flush=True)
        return
    if status not in ('LOSS_PLATEAU','BUDGET_REACHED_WITHOUT_PLATEAU'):
        write(OUT/f'wait_after_{training_job}.json',{'status':'AWAITING_GLANCE_REPAIR_OR_CONTINUATION',
                                                    'last_controller_status':status})
        return
    chosen=select_checkpoint(plan)
    selection=OUT/'glance_selection.json'
    if selection.exists():
        assert read(selection)==chosen
    else:
        write(selection,chosen)
    receipt=OUT/'t5_ncm_test_submission.json'
    if not receipt.exists():
        job=submit([PYTHON,str(GENERATE),'ncm'],'PNT_T5_NCM_SH8_fixed_cells','08:00:00','20G',4,
                   extra=('--array=0-2%2',))
        write(receipt,{'job_id':job,'glance_selection_sha256':sha(selection),'preselected_cells':3})
    print(chosen,read(receipt),flush=True)


def main():
    assert ROOT.cwd()==ROOT
    os.umask(0o077)
    plan,plan_sha=plan_identity()
    release=read(TASKS)
    assert release['comparison_plan_sha256']==plan_sha==sha(PLAN)
    assert all(sha(ROOT/name)==d for name,d in release['source_sha256'].items())
    assert read(OUT/'test_bank_receipt.json')['plan_sha256']==plan_sha
    with (OUT/'test_dispatch.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if sys.argv[1]=='schedule':
            print(register_follow(sys.argv[2],sys.argv[3]),flush=True)
        else:
            assert sys.argv[1]=='follow'
            follow(sys.argv[2],plan)


if __name__=='__main__':
    main()
