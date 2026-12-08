"""Manual one-site proof preparation repair; scientific production unchanged."""
import argparse
import ast
import fcntl
import inspect
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import varsity_campaign_20261205 as c
import varsity_storage_accounting_20261205 as storage

OUT=c.OUT/'proof_prepare_repair_v1'
AMEND=OUT/'registration.json'
CPU='submit-jobs/varsity_proof_repair_cpu_20261205.sbatch'
GPU='submit-jobs/varsity_proof_repair_gpu_20261205.sbatch'
FILES=['scripts/varsity_proof_prepare_repair_20261205.py',CPU,GPU,'tests/test_varsity_proof_prepare_repair_20261205.py']

def compose_proof(source):
    before="n['prepare_training'](model,data,m,work,cell['manifest_sha256'])"
    after="n['prepare_training'](model,data,{**m,'phase':'technical_training32'},work,cell['manifest_sha256'])"
    if source.count(before)!=1:raise ValueError('Exact zero-update prepare site drift')
    changed=source.replace(before,after)
    if ast.dump(ast.parse(changed.replace(after,before)))!=ast.dump(ast.parse(source)):raise ValueError('Nonreversible prepare-role composition')
    return changed

def proof_source():
    # Inspect the function without importing GPU libraries: AST source segment.
    source=(ROOT/'scripts/varsity_worker_20261205.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='proof')
    return compose_proof(ast.get_source_segment(source,node))

def verify():
    a=c.read(AMEND)
    if a['registration_sha256']!=c.sha(c.MAN) or a['scientific_production_sha256']!=c.read(c.MAN)['training_sources'] or a['proof_prepare_sha256']!=c.digest(proof_source()):raise ValueError('Repair binding changed')
    for p,h in a['sources'].items():
        if c.sha(ROOT/p)!=h:raise ValueError('Proof repair source drift: '+p)
    return a

def install_controller():
    verify();storage.install();original_tick=c.tick
    def tick():verify();original_tick()
    c.tick=tick;c.CPU=CPU;c.GPU=GPU

def register():
    OUT.mkdir(parents=True,exist_ok=True)
    if AMEND.exists():raise FileExistsError('Preserve repair registration')
    r=c.read(c.MAN);c.check_sources(r)
    with c.LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);s=c.read(c.STATE)
        for job in s['jobs']:
            if job['action']!='proof':raise ValueError('Full training exists; isolated pre-full repair only')
            if c.account(job['job_id'])[0] not in c.TERMINAL:raise ValueError('Original proof still live')
        for jid in s['watch_jobs']:
            if c.account(jid)[0] not in c.TERMINAL:raise ValueError('Original CPU controller still live')
        c.write_new(OUT/'state_before.json',s)
        archive=OUT/'stopped_attempts';archive.mkdir()
        for cell in r['cells']:
            old=c.OUT/cell['key']
            if old.exists():old.rename(archive/cell['key'])
        sources={p:c.sha(ROOT/p) for p in FILES}
        sources['scripts/varsity_worker_20261205.py']=c.sha(ROOT/'scripts/varsity_worker_20261205.py')
        c.write_new(AMEND,{'status':'MANUAL_TRAINING_ONLY_PREPARATION_ROLE_REPAIR_BEFORE_FULL',
            'utc':c.now(),'registration_sha256':c.sha(c.MAN),'sources':sources,
            'scientific_production_sha256':r['training_sources'],'proof_prepare_sha256':c.digest(proof_source()),
            'prior_stop_sha256':c.sha(c.OUT/'proof_prepare_repair_stop.json'),
            'principal_change':'Initial zero-update prepare receives technical_training32 phase; it loads training teacher caches only. Actual four-update fixture, exact reload equality, scientific numerical source and fresh full initialization unchanged.',
            'prior_attempt':'Preserved; never used as a passing proof. Development teacher cache may have been loaded into memory in the old initial prepare but was not used as a training target. No development MEG loader was opened by the train32 fixture.',
            'no_scientific_gate_relaxed':True,'no_full_writer_preempted':True,'protected_opened':False})
        for job in s['jobs']:
            job.update(processed=True,manual_technical_stop=True,accounting=list(c.account(job['job_id'])))
            spec=s['cells'][job['cell']];spec.update(status='READY_PROOF');spec.pop('job_id',None)
        s['events'].append({'utc':c.now(),'event':'MANUAL_PROOF_PREPARATION_ROLE_REPAIR','amendment_sha256':c.sha(AMEND)})
        c.save(c.STATE,s)
    print(json.dumps({'status':'REGISTERED_MANUAL_REPAIR','sha256':c.sha(AMEND)}))

def worker():
    verify();r=c.read(c.MAN);cell=next(x for x in r['cells'] if x['key']==os.environ['VARSITY_CELL'])
    import torch
    if not torch.cuda.is_available() or not os.environ.get('SLURM_JOB_ID'):raise ValueError('Allocated CUDA worker required')
    torch.set_num_threads(4)
    import varsity_worker_20261205 as original
    if os.environ['VARSITY_ACTION']=='proof':
        namespace=dict(vars(original));exec(compile(proof_source(),'<training-only-proof-prepare-role>','exec'),namespace)
        namespace['proof'](cell)
        c.write_new(c.OUT/cell['key']/'proof_prepare_execution.json',{'status':'PASSED_WITH_TRAINING_ONLY_PREPARATION',
            'amendment_sha256':c.sha(AMEND),'initial_prepare_phase':'technical_training32','manifest_sha256':cell['manifest_sha256'],'job_id':os.environ['SLURM_JOB_ID']})
    elif os.environ['VARSITY_ACTION']=='train':original.train(cell)
    else:raise ValueError('Unknown repaired worker action')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['register','start','watch','worker']);a=parser.parse_args()
    if a.action=='register':register()
    elif a.action=='worker':worker()
    else:
        install_controller()
        if a.action=='watch':c.watch()
        else:
            with c.LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX);s=c.read(c.STATE)
                if any(c.account(jid)[0] not in c.TERMINAL for jid in s['watch_jobs']):raise ValueError('Live own CPU controller; no duplicate')
                print(c.submit_watch(s))
