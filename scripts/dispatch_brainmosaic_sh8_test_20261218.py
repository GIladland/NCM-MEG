"""Admit the locked BrainMOSAIC test once both independent training stages finish."""

import fcntl
import os
import sys

from admit_glance_sherlock_proof_20261217 import STATUS, read, run, sha, write
from dispatch_sherlock8_comparison_20261218 import GENERATE, PYTHON, TASKS, submit
from prepare_glance_sherlock8_test_20261218 import OUT, plan_identity

SCRIPT = sys.argv[0]


def main():
    os.umask(0o077)
    _,identity=plan_identity()
    eval_plan=read(TASKS)
    assert eval_plan['comparison_plan_sha256']==identity
    assert sha(GENERATE)==eval_plan['source_sha256'][str(GENERATE.relative_to(STATUS.parent))]
    base=STATUS/'brainmosaic_sherlock11k_20261218'
    renderer=read(base/'renderer_submission.json')['job_id']
    concept=read(base/'fit_schedule_path_recovery.json')['controller_job_id']
    with (OUT/'test_dispatch.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if sys.argv[1]=='schedule':
            receipt=OUT/'brainmosaic_test_controller.json'
            if not receipt.exists():
                job=submit(['python3',SCRIPT,'admit'],'PNT_BrainMOSAIC_SH8_ctl','00:15:00','1G',
                           extra=(f'--dependency=afterok:{renderer}:{concept}','--kill-on-invalid-dep=yes'))
                write(receipt,{'job_id':job,'renderer_job':renderer,'concept_controller':concept})
        else:
            assert sys.argv[1]=='admit'
            receipt=OUT/'brainmosaic_test_submission.json'
            if not receipt.exists():
                fit=read(base/'fit_admission.json')
                assert fit['epochs']==4
                job=submit([PYTHON,str(GENERATE),'brainmosaic'],'PNT_BrainMOSAIC_SH8_render','02:00:00','20G',4,
                           extra=(f"--dependency=afterok:{fit['gpu_job_id']}",'--kill-on-invalid-dep=yes'))
                write(receipt,{'job_id':job,'concept_gpu_job':fit['gpu_job_id'],'renderer_job':renderer})
        print(read(receipt),flush=True)


if __name__=='__main__':
    main()
