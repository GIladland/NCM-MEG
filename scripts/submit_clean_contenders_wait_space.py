#!/usr/bin/env python3
"""Wait for the genuine registered free-space threshold; never lower or fake it."""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from clean_contender_support import OUT,registration
from submit_joint_lexical import save
from validate_clean_direct import sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--register-only',action='store_true');a=p.parse_args()
    reg=registration();ops=OUT/'bounded_storage_wait';target=ops/'registration.json'
    identity={'parent_registration_sha256':sha(OUT/'registration.json'),'wrapper_source_sha256':sha(__file__),
        'original_controller_source_sha256':sha(ROOT/'scripts/submit_clean_contenders.py'),
        'minimum_free_bytes':reg['storage']['minimum_project_free_bytes'],'max_wait_seconds':120,
        'all_original_scientific_sources_unchanged':True,'scientific_gates_or_budgets_changed':False,
        'authorization':'Current user clean-contender request; wait through transient existing checkpoint writes at the original registered20GiB threshold.',
        'final_test_opened':False}
    if target.exists():
        stored=json.loads(target.read_text())
        if any(stored[k]!=v for k,v in identity.items()):raise ValueError('Bounded storage-wait registration changed')
    else:save(target,{'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**identity})
    if a.register_only:print('REGISTERED bounded120s actual20GiB wait; scientific sources/thresholds/budgets unchanged');return
    if (OUT/'execution.json').exists() or (ops/'attempt.json').exists():raise FileExistsError('Inspect prior controller execution; never duplicate')
    save(ops/'attempt.json',{'started_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'registration_sha256':sha(target)})
    import submit_clean_contenders as controller
    original=shutil.disk_usage;storage=Path(reg['storage']['root']).resolve(strict=True)
    def wait_for_actual_space(path):
        if Path(path).resolve(strict=True)!=storage:return original(path)
        start=time.monotonic();deadline=start+identity['max_wait_seconds']
        while True:
            value=original(path)
            if value.free>=identity['minimum_free_bytes'] or time.monotonic()>=deadline:
                save(ops/'space_observation.json',{'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    'actual_free_bytes':value.free,'required_bytes':identity['minimum_free_bytes'],
                    'waited_seconds':time.monotonic()-start,'threshold_lowered':False})
                return value
            time.sleep(1)
    shutil.disk_usage=wait_for_actual_space
    try:controller.main()
    finally:shutil.disk_usage=original


if __name__=='__main__':main()
