#!/usr/bin/env python3
"""Submit registered CPU-only preflight, two frozen workers and report dependency."""
import json
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
from diagnose_meg_properties import validate
from diagnose_varsity_level_loss import sha, save


def main():
    m,_=validate()
    receipt=ROOT/'artifacts/NCM-294/submission.json'
    if receipt.exists():raise FileExistsError('Submission already attempted; inspect exact jobs')
    def run(args):return subprocess.check_output(args,cwd=ROOT,text=True).strip()
    record={'status':'SUBMITTING_HELD','manifest_sha256':sha(ROOT/'experiment-manifests/NCM-294.json'),'jobs':[],'GPUs':0}
    def submit(args,role):
        jid=int(run(['sbatch','--clusters=htc','--parsable','--hold','--account=engs-pnpl','--qos=standard',
            '--partition=short,interactive','--output=submit-jobs/%x-%j.out','--error=submit-jobs/%x-%j.err',*args]).split(';')[0])
        record['jobs'].append({'job_id':jid,'role':role});save(receipt,record)
        return jid
    py='/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python'
    env=f'cd {ROOT} && export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH={ROOT}:{ROOT}/scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && '
    pre=submit(['--job-name=NCM294_preflight','--cpus-per-task=1','--mem=4G','--time=00:10:00',
        '--wrap='+env+f"{py} -m unittest discover -s tests -p 'test_meg_property*.py' && {py} -m unittest discover -s tests -p test_varsity_level_loss.py"],'preflight')
    workers=[]
    for model in m['models']:
        workers.append(submit(['--job-name=NCM294_'+model,'--dependency=afterok:'+str(pre),
            '--export=ALL,NCM_PROPERTY_MODEL='+model,'submit-jobs/meg_properties.sbatch'],model))
    submit(['--job-name=NCM294_report','--cpus-per-task=1','--mem=4G','--time=00:20:00',
        '--dependency=afterok:'+':'.join(map(str,workers)),
        '--wrap='+env+f'{py} scripts/report_meg_properties.py'],'report')
    for item in record['jobs']:
        info=run(['scontrol','--clusters=htc','show','job',str(item['job_id']),'-o'])
        if 'JobState=PENDING' not in info or 'gres/gpu' in info or 'TresPerNode=gres:gpu' in info:
            raise RuntimeError('Held CPU audit failed: '+info)
        if item['role'] in m['models'] and ('NumCPUs=8' not in info or 'MinMemoryNode=24G' not in info):
            raise RuntimeError('Worker resource mismatch: '+info)
        item['held_resource_audit']=info
    record['status']='HELD_VERIFIED';save(receipt,record)
    for item in record['jobs']:
        run(['scontrol','--clusters=htc','release',str(item['job_id'])]);item['released']=True;save(receipt,record)
    record['status']='RELEASED';save(receipt,record)
    print(json.dumps(record))


if __name__=='__main__':main()
