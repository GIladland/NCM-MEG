#!/usr/bin/env python3
"""Exact clean-loss execution with audited training-only cache and capacity I/O."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm')]


def build_source():
    from run_joint_lexical import build_source as original
    source=original()
    old='        final=json.loads((a.output_dir/f"eval_{total_updates:06d}.json").read_text())'
    if source.count(old)!=1:raise ValueError('Endpoint completion site changed')
    # A timeout after the last save but before its fixed evaluation must not
    # strand an otherwise complete exact-state capacity run.
    source=source.replace(old,'        if not (a.output_dir/f"eval_{total_updates:06d}.json").exists():\n'
        '            evaluate_fitted(f"eval_{total_updates:06d}.json")\n'+old)
    compile(source,'clean_loss_guarded','exec');return source


def main():
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--end-update',type=int,required=True)
    p.add_argument('--previous-attempt',type=int);p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    from clean_contender_support import registration,audit_parent,OUT
    from submit_joint_lexical import save
    from supervise_registered_overnight import checkpoint_cursor,job_states
    from validate_clean_direct import sha
    reg=registration()
    if a.previous_attempt:
        state=job_states([a.previous_attempt]).get(a.previous_attempt,{}).get('state')
        if state not in {'TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL'}:
            print(json.dumps({'status':'RETRY_SKIPPED','previous_state':state}));return
    path=ROOT/f'experiment-manifests/{a.experiment}.json';m=json.loads(path.read_text())
    if a.experiment not in ['NCM-191','NCM-192','NCM-195','NCM-196','NCM-199','NCM-200']:
        raise ValueError('Unregistered guarded loss arm')
    proof=audit_parent(path,pending=True);source=build_source()
    if a.preflight_only:print(json.dumps(proof));return
    if not Path(m['runtime_prerequisite']['marker']).is_file():
        print(json.dumps({'status':'SKIPPED_UNPASSED_PREREQUISITE'}));return
    proof=audit_parent(path,pending=False);out=Path(m['artifact_root']);full=m['stage'].startswith('3-')
    if a.experiment in reg['storage']['new_artifact_directories']:
        if out.parent.resolve(strict=True)!=Path(reg['storage']['root']).resolve(strict=True) or out.is_symlink():
            raise ValueError('Registered project artifact storage changed')
    if (out/'result.json').exists():
        d=json.loads((out/'result.json').read_text())
        if d['manifest_sha256']!=sha(path):raise ValueError('Other completed lineage')
        print(json.dumps({'status':'ALREADY_COMPLETED'}));return
    total=m['completion_gate']['optimizer_updates']
    if a.end_update!=total and (not full or a.end_update not in range(5000,60001,5000)):
        raise ValueError('Unregistered endpoint')
    setup=OUT/'workers'/os.environ.get('SLURM_JOB_ID',str(os.getpid()));setup.mkdir(parents=True,exist_ok=True)
    save(setup/'no_meg_leak_audit.json',proof)
    ns={'__name__':'clean_loss_runtime','__file__':str(ROOT/'scripts/run_joint_lexical.py')}
    exec(compile(source,'clean_loss_guarded','exec'),ns)
    original_init=None
    if not full:
        import pickle,random,numpy as np,torch
        from brainncm.capacity_cache import warm_capacity_cache
        from brainncm.checkpoint_cadence import CapacityCheckpointWriter
        from train_dataset_indicator import RawRows
        resume=out/'resume.pt';initial=checkpoint_cursor(resume,sha(path),total,'updates')['update'] if resume.exists() else 0
        torch.cuda.init()
        def rng():return (pickle.dumps(random.getstate()),pickle.dumps(np.random.get_state()),torch.get_rng_state(),torch.cuda.get_rng_state_all())
        before=rng();ns['atomic_checkpoint']({'probe':torch.zeros(4,device='cuda')},setup/'rng_probe.pt');after=rng()
        if before[:2]!=after[:2] or not torch.equal(before[2],after[2]) or any(not torch.equal(x,y) for x,y in zip(before[3],after[3])):
            raise ValueError('Serializer changes RNG')
        if initial<total:
            ns['atomic_checkpoint']=CapacityCheckpointWriter(ns['atomic_checkpoint'],manifest_sha256=sha(path),
                initial_update=initial,target=total,interval=m['checkpoint_interval_updates'],
                evaluation_updates=m['completion_gate']['evaluation_updates'],progress_path=setup/'checkpoint_progress.json')
        original_init=RawRows.__init__
        def initialize(self,assets,indices):
            original_init(self,assets,indices)
            proof=warm_capacity_cache(self,np.load(Path(m['data']['selection_root'])/'capacity32_indices.npy'))
            save(setup/'training_cache_warmup.json',proof)
        RawRows.__init__=initialize
        save(setup/'execution_proof.json',{'initial_update':initial,'serializer_rng_neutral':True,
            'original_scientific_manifest_unchanged':True,'loader_workers':m['optimizer']['num_workers']})
    sys.argv=['clean_loss','--manifest',str(path),'--assets-dir',m['data']['assets'],'--stage0-dir',m['data']['selection_root'],
        '--xsum-dir',str(ROOT/'artifacts/xsum'),'--meg2sem-root','/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM',
        '--elf-scripts','/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts','--output-dir',str(out),
        '--segment-end-update',str(a.end_update)]
    if (out/'resume.pt').exists():sys.argv.append('--resume')
    try:ns['main']()
    finally:
        if original_init is not None:RawRows.__init__=original_init


if __name__=='__main__':main()
