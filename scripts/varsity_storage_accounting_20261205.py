"""Execution-only accounting for completed reservations and deferred cleanup.

Numerical workers, manifests, sources and admission limits remain immutable.
Release unused future-history reserve only after a cell is terminal; its actual
files remain charged by filesystem free space. Finish the user's below20 cleanup
on original513/517 only after their original full40 completion audits succeed.
"""
import argparse
import ast
import inspect
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import varsity_campaign_20261205 as c

CPU='submit-jobs/varsity_storage_cpu_20261205.sbatch'
AMEND=c.OUT/'storage_accounting_amendment.json'
FILES=['scripts/varsity_storage_accounting_20261205.py',CPU,
       'scripts/cleanup_below20_user_20261205.py','tests/test_cleanup_below20_user_20261205.py']

def composed_tick():
    source=inspect.getsource(c.tick)
    before="if spec['reserved']:"
    after="if spec['reserved'] and spec['status'] not in ['COMPLETED_FIXED40','STOPPED_EXECUTION_FAILURE']:"
    if source.count(before)!=1:raise ValueError('Reservation accounting site drift')
    changed=source.replace(before,after)
    if ast.dump(ast.parse(changed.replace(after,before)))!=ast.dump(ast.parse(source)):raise ValueError('Nonreversible accounting composition')
    return changed

def old_complete():
    for eid,stem in [(513,'ada8_t5seq12_temp16_20261205'),(517,'ada12_t5seq12_temp16_20261205')]:
        state=c.read(ROOT/'campaign-status'/stem/'state.json')
        if not state.get('arms') or any(v.get('status')!='COMPLETED_FIXED40' for v in state['arms'].values()):return False
        p=ROOT/f'artifacts/NCM-{eid}/result.json'
        if not p.exists():return False
        r=c.read(p)
        if r['status']!='COMPLETED_FIXED40' or r['update']!=55480 or r['manifest_sha256']!=c.sha(ROOT/f'experiment-manifests/NCM-{eid}.json'):raise ValueError('Original full40 identity mismatch')
    return True

def install():
    a=c.read(AMEND)
    if a['registration_sha256']!=c.sha(c.MAN) or a['tick_sha256']!=c.digest(composed_tick()):raise ValueError('Accounting amendment drift')
    for p,h in a['sources'].items():
        if c.sha(ROOT/p)!=h:raise ValueError('Accounting/cleanup source drift: '+p)
    ns=dict(vars(c));exec(compile(composed_tick(),'<terminal-reservation-accounting>','exec'),ns)
    actual_tick=ns['tick'];original_audit=c.storage_audit
    def audit(parents):
        result=original_audit(parents)
        if old_complete():result['existing_active_reserve_bytes']=0
        return result
    # The composed function resolves globals through its copied namespace.
    ns['storage_audit']=audit
    def tick():
        for p,h in a['sources'].items():
            if c.sha(ROOT/p)!=h:raise ValueError('Execution source drift')
        actual_tick()
        if old_complete():
            import cleanup_below20_user_20261205 as cleanup
            destination=ROOT/'campaign-status/user_below20_cleanup_20261205/deferred_after_old_full40'
            if not (destination/'receipt.json').exists():
                destination.mkdir(parents=True,exist_ok=True);original_out=cleanup.OUT;cleanup.OUT=destination
                previous=sys.argv
                try:
                    if not (destination/'inventory.json').exists():sys.argv=['cleanup','inventory'];cleanup.main()
                    sys.argv=['cleanup','apply'];cleanup.main()
                finally:sys.argv=previous;cleanup.OUT=original_out
            elif c.read(destination/'receipt.json')['status']!='COMPLETED_USER_AUTHORIZED_CLEANUP':
                raise ValueError('Deferred cleanup incomplete; no automatic deletion retry')
    c.tick=tick;c.CPU=CPU

def register():
    c.check_sources(c.read(c.MAN))
    c.write_new(AMEND,{'status':'REGISTERED_BEFORE_FIRST_GPU_ADMISSION','registration_sha256':c.sha(c.MAN),
        'utc':c.now(),'sources':{p:c.sha(ROOT/p) for p in FILES},'tick_sha256':c.digest(composed_tick()),
        'principal_change':'Stop reserving unspent future writes after terminal completion/failure; existing bytes remain charged. Deferred user below20 cleanup only after old full40 completion checks.',
        'scientific_sources_manifests_math_or_limits_changed':False,'storage_floor_bytes':c.FLOOR,'protected_opened':False})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['register','start','watch']);args=p.parse_args()
    if args.action=='register':register()
    else:
        install()
        if args.action=='watch':c.watch()
        else:
            import fcntl
            with c.LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX);s=c.read(c.STATE)
                if s['watch_jobs']:raise ValueError('Existing controller; do not duplicate')
                print(c.submit_watch(s))
