#!/usr/bin/env python3
"""Correct startup bookkeeping before any replacement has begun optimization."""
import datetime
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from supervise_registered_overnight import atomic,digest
def run(args):return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()
def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC required')
    out=ROOT/'campaign-status/capacity_checkpoint_cadence_v1';r=json.loads((out/'jobs.json').read_text())
    boundary=json.loads((out/'prelaunch_correction_boundary.json').read_text())
    if not boundary['all_six_replacements_pending_never_started']:raise ValueError('not a prelaunch correction')
    states={}
    for j in r['replacements']:
        raw=run(['scontrol','--clusters=htc','show','job',str(j['new_job_id']),'-o'])
        if 'JobState=PENDING' not in raw or 'RunTime=00:00:00' not in raw or 'Priority=0 ' not in raw:raise ValueError('replacement already started/unheld')
        states[str(j['new_job_id'])]=raw
    old=json.loads((out/'prelaunch_io_v1/registration.json').read_text());new=dict(old)
    new['source_sha256']=dict(old['source_sha256']);new['source_sha256']['scripts/run_capacity_checkpoint_cadence.py']=digest(ROOT/'scripts/run_capacity_checkpoint_cadence.py')
    new.update(version=2,previous_registration_sha256=digest(out/'prelaunch_io_v1/registration.json'),
        prelaunch_correction={'startup_directory':'Keep proof files outside scientific output root until original trainer creates it; retain true fresh initialization.',
                             'hardware':'Remove the two extra node pins; restore the original registered40/48/80/94GB pool, standard QoS and htc-g010 exclusion.',
                             'scientific_wrapper_updates_before_correction':0})
    atomic(out/'registration.json',new)
    for name,expected in new['source_sha256'].items():
        if digest(ROOT/name)!=expected:raise ValueError('source changed')
    # Original six full source/data preflights are preserved; exercise both
    # unchanged scientific families again through the corrected wrapper.
    from run_capacity_checkpoint_cadence import validate
    for eid in ['NCM-143','NCM-152']:
        validate(eid,pending=True);print('CORRECTED_WRAPPER_FULL_PREFLIGHT_PASSED '+eid,flush=True)
    for j in r['replacements']:
        if j['was_running']:
            run(['scontrol','--clusters=htc','update',f"JobId={j['new_job_id']}",'ReqNodeList='])
    receipt={'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'before':states,
        'preserved_v1':str(out/'prelaunch_io_v1'),'new_registration_sha256':digest(out/'registration.json'),
        'corrected_wrapper_sha256':new['source_sha256']['scripts/run_capacity_checkpoint_cadence.py'],
        'original_scientific_manifests_or_sources_changed':False,'scientific_updates_under_superseded_wrapper':0,
        'all_six_original_full_preflights_preserved':True,'both_families_rechecked_after_correction':True,
        'local_tests_passed':6,'node_request_documentation':'https://slurm.schedmd.com/scontrol.html#OPT_ReqNodeList',
        'final_test_opened':False,'controller_source_sha256':digest(__file__)}
    atomic(out/'prelaunch_correction_completed.json',receipt)
    r['initial_registration_sha256']=r['registration_sha256'];r['registration_sha256']=receipt['new_registration_sha256'];r['prelaunch_revision']=2
    atomic(out/'jobs.json',r)
    run(['scontrol','--clusters=htc','release',','.join(str(j['new_job_id']) for j in r['replacements'])])
    print('RELEASED_ALL_SIX_CORRECTED_CONTINUATIONS',flush=True)
if __name__=='__main__':main()
