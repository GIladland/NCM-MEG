#!/usr/bin/env python3
"""Registered I/O-only execution wrapper around immutable capacity trainers."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm')]
from supervise_registered_overnight import checkpoint_cursor,digest

def validate(eid,pending=False):
    registration=ROOT/'campaign-status/capacity_checkpoint_cadence_v1/registration.json'
    r=json.loads(registration.read_text());spec=r['experiments'][eid]
    for name,expected in r['source_sha256'].items():
        if digest(ROOT/name)!=expected:raise ValueError('cadence wrapper/source changed: '+name)
    p=ROOT/f'experiment-manifests/{eid}.json'
    if digest(p)!=spec['manifest_sha256']:raise ValueError('scientific manifest changed')
    module=importlib.import_module('validate_moth_content' if spec['family']=='moth' else 'validate_decoder_lexical')
    m=module.validate(p,pending=pending)
    if m['wandb']['phase'] not in {'capacity4','capacity32'}:raise ValueError('capacity-only I/O change')
    if m['checkpoint_interval_updates']!=250 or m['completion_gate']['optimizer_updates']!=spec['target']:raise ValueError('cadence/budget changed')
    if spec['evaluation_updates']!=m['completion_gate']['evaluation_updates']:raise ValueError('evaluation schedule changed')
    return r,spec,m

def startup_directory(output,eid,job_id):
    # A fresh original trainer requires its scientific output root not to exist.
    # Keep technical proof files beside it until that trainer creates the root.
    setup=Path(output).parent/'capacity_checkpoint_cadence_setup'/f'{eid}_{job_id}'
    setup.mkdir(parents=True,exist_ok=True)
    return setup

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path);p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    eid=json.loads(a.manifest.read_text())['experiment_id'] if a.manifest else os.environ['NCM_CADENCE_EXPERIMENT_ID']
    r,spec,m=validate(eid,pending=a.preflight_only)
    if a.preflight_only:print('VALID cadence '+eid,flush=True);return 0
    out=Path(m['artifact_root']);resume=out/'resume.pt';initial=0
    if (out/'result.json').exists():raise FileExistsError('preserve completed scientific endpoint')
    if resume.exists():initial=checkpoint_cursor(resume,spec['manifest_sha256'],spec['target'],'updates')['update']
    from brainncm.checkpoint_cadence import CapacityCheckpointWriter
    trainer=importlib.import_module(spec['trainer_module'])
    import pickle
    import random
    import numpy as np
    import torch
    setup=startup_directory(out,eid,os.environ.get('SLURM_JOB_ID',str(os.getpid())))
    # Verify the unchanged serializer is RNG-neutral on the actual GPU before
    # the original main resets its seed and restores the scientific checkpoint.
    torch.cuda.init()
    def rng_state():return (pickle.dumps(random.getstate()),pickle.dumps(np.random.get_state()),torch.get_rng_state(),torch.cuda.get_rng_state_all())
    before=rng_state();trainer.atomic_checkpoint({'io_probe':torch.zeros(4,device='cuda')},setup/'checkpoint_cadence_io_probe.pt');after=rng_state()
    if before[:2]!=after[:2] or not torch.equal(before[2],after[2]) or any(not torch.equal(a,b) for a,b in zip(before[3],after[3])):
        raise ValueError('serializer changed RNG state; refuse cadence amendment')
    writer=CapacityCheckpointWriter(trainer.atomic_checkpoint,manifest_sha256=spec['manifest_sha256'],initial_update=initial,
        target=spec['target'],interval=250,evaluation_updates=spec['evaluation_updates'],progress_path=out/'checkpoint_cadence_progress.json')
    trainer.atomic_checkpoint=writer
    args=[spec['trainer_module'],'--manifest',str(ROOT/f'experiment-manifests/{eid}.json'),
          '--assets-dir',m['data']['assets'],'--stage0-dir',m['data']['selection_root'],'--xsum-dir',str(ROOT/'artifacts/xsum'),
          '--meg2sem-root','/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM','--elf-scripts','/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts','--output-dir',str(out)]
    if resume.exists():args.append('--resume')
    # The original trainer still constructs every complete state and queries RNG
    # at every save site. Only its synchronous file write is conditionally skipped.
    runtime=setup/'checkpoint_cadence_runtime.json'
    runtime.write_text(json.dumps({'experiment_id':eid,'manifest_sha256':spec['manifest_sha256'],
        'registration_sha256':digest(ROOT/'campaign-status/capacity_checkpoint_cadence_v1/registration.json'),
        'initial_update':initial,'target':spec['target'],'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
        'original_trainer_source_sha256':digest(ROOT/f"scripts/{spec['trainer_module']}.py"),'scientific_sources_modified':False,
        'actual_gpu_serializer_rng_neutral':True},indent=2)+'\n')
    sys.argv=args
    try:trainer.main()
    finally:
        if out.is_dir():
            for name in ['checkpoint_cadence_runtime.json','checkpoint_cadence_io_probe.pt']:
                shutil.copyfile(setup/name,out/name)
    result=json.loads((out/'result.json').read_text())
    if result['status']=='COMPLETED_FAILED_GATE':
        stop(eid,spec['target'],spec['family'],'SCIENTIFIC_FAILED_GATE_PRESERVED');return 4
    if result['status']!='PASSED_FITTED':raise ValueError('invalid fitted endpoint')
    return 0

def stop(eid,target,family,classification):
    if family=='moth':
        from moth_content_control import stop_followups
        return stop_followups(eid,target,classification)
    from decoder_lexical_pacing import stop_arm
    return stop_arm(eid,target,classification)

if __name__=='__main__':
    try:sys.exit(main())
    except Exception:
        if '--preflight-only' not in sys.argv and os.environ.get('NCM_CADENCE_EXPERIMENT_ID'):
            eid=os.environ['NCM_CADENCE_EXPERIMENT_ID']
            registration=json.loads((ROOT/'campaign-status/capacity_checkpoint_cadence_v1/registration.json').read_text())
            spec=registration['experiments'][eid]
            stop(eid,spec['target'],spec['family'],'IMPLEMENTATION_CADENCE_OR_TRAINER_FAILED')
        raise
