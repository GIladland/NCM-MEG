#!/usr/bin/env python3
"""User-authorized seed82-only dispatch; preserve registered scientific sources.

Exact seed82 stages, gates, segments and retries continue. Terminal seed82
chains do not auto-start seed83. A second submission guard rejects every model
manifest whose seed is not82, even if a stale ready request reaches submission.
"""
import inspect
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import dispatch_no_ada as base
import dispatch_ada_ablation_v2 as previous

POLICY=ROOT/'experiment-manifests/seed82_focus_execution_v1.json'
OUT=ROOT/'campaign-status/seed82_focus_20261112'


def next_request_seed82(prior,state,exitcode,sequences):
    source=inspect.getsource(base.next_request)
    before="eid = sequences['83'][0]"
    if source.count(before)!=1:
        raise ValueError('Frozen replication transition changed')
    source=source.replace(before,'return None, record')
    namespace=dict(vars(base))
    exec(compile(source,__file__,'exec'),namespace)
    return namespace['next_request'](prior,state,exitcode,sequences)


def guarded_run(args):
    if args and args[0]=='sbatch':
        exports=[arg for arg in args if arg.startswith('--export=')]
        for export in exports:
            for item in export.split(','):
                if item.startswith('PNT_MANIFEST='):
                    manifest=base.read(ROOT/item.split('=',1)[1])
                    if manifest['seed']!=82:
                        raise ValueError('Replication deferred by user: model submission seed must be82')
    return base.run(args)


def callback(job):
    cmd=['sbatch','--clusters=htc','--hold','--parsable',
         f'--dependency=afterany:{job}','--job-name=PNT_seed82_route',
         'submit-jobs/seed82_focus_route.sbatch']
    cid=int(guarded_run(cmd).split(';')[0])
    guarded_run(['scontrol','--clusters=htc','release',str(cid)])
    return cid


def verify_policy():
    policy=base.read(POLICY)
    if policy['allowed_training_seeds']!=[82] or policy['deferred_training_seeds']!=[83]:
        raise ValueError('User replication policy changed')
    for rel,expected in policy['sources'].items():
        if base.sha(ROOT/rel)!=expected:
            raise ValueError('Seed82 routing source drift:'+rel)
    if not (OUT/'preflight.json').exists() or base.read(OUT/'preflight.json')['status']!='PASSED':
        raise ValueError('Routing preflight missing')
    if not (OUT/'routing_adoption.json').exists():
        raise ValueError('Current CPU callbacks must be adopted first')


def main():
    verify_policy()
    previous.verify_extra()
    source=previous.transformed_dispatch()
    before="ledger['status'] = 'READY_FOR_GLOBAL_SLOT' if ledger.get('next_request') else 'LANE_FINISHED'"
    after="ledger['status'] = 'READY_FOR_GLOBAL_SLOT' if ledger.get('next_request') else 'SEED82_TERMINAL_REPLICATION_DEFERRED'; ledger['deferred_training_seeds'] = [83]; ledger['focus_policy'] = str(POLICY)"
    if source.count(before)!=1:
        raise ValueError('Frozen lane status site changed')
    source=source.replace(before,after)
    namespace=dict(vars(base))
    namespace.update(read=previous.read,run=guarded_run,callback=callback,
                     next_request=next_request_seed82,POLICY=POLICY)
    exec(compile(source,__file__,'exec'),namespace)
    namespace['main']()
    import select_contrastive_epochs
    select_contrastive_epochs.main()


if __name__=='__main__':
    main()
