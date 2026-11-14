#!/usr/bin/env python3
"""Resume clean direct arm after original60k, to exactly60 completed epochs."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm')]


def build_source():
    from run_clean_direct import build_source as base_source
    source = base_source()
    def replace(old,new):
        nonlocal source
        if source.count(old) != 1: raise ValueError('Extension kernel site changed: '+old)
        source = source.replace(old,new)
    replace('from validate_clean_direct import validate',
        'from clean_direct_extension_support import validate, validate_resume_payload, previous_endpoint, original_schedule_ratio')
    replace('"3-direct-fixed60k"','"3-direct-extension60epochs"')
    replace('lambda step: min_ratio + (1-min_ratio)*.5*(1+math.cos(math.pi*min(step,total_updates)/total_updates))',
        'lambda step: original_schedule_ratio(step,min_ratio)')
    replace('        if state["manifest_sha256"] != manifest_hash: raise ValueError("resume lineage mismatch")',
        '        validate_resume_payload(state,manifest_hash,m)')
    replace('        previous = segment_end_update - 5000','        previous = previous_endpoint(segment_end_update)')
    replace('"objective":m["objective"], "schema":m["wandb"]["schema"]',
        '"objective":m["objective"], "extension":m["extension"], "manifest_sha256":manifest_hash, "schema":m["wandb"]["schema"]')
    compile(source,'clean_direct_extension','exec')
    return source


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--end-update',type=int,required=True);p.add_argument('--previous-attempt',type=int)
    p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    from clean_direct_extension_support import validate,seal_parent_checkpoint,ENDS
    from validate_clean_direct import sha
    if a.previous_attempt:
        from supervise_registered_overnight import job_states
        state=job_states([a.previous_attempt]).get(a.previous_attempt,{}).get('state')
        if state not in {'TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL'}:
            print(json.dumps({'status':'RETRY_SKIPPED','previous_state':state}));return
    m=validate(a.manifest,pending=True)
    if a.end_update not in ENDS[1:]:raise ValueError('Unregistered extension endpoint')
    source=build_source()
    if a.preflight_only:
        print(json.dumps({'status':'PENDING_PREFLIGHT_PASSED','parent_endpoint_required':60000,'target':84900}));return
    if not Path(m['lineage_parent']['result']).is_file():
        print(json.dumps({'status':'SKIPPED_INCOMPLETE_PARENT'}));return
    m=validate(a.manifest,pending=False);out=Path(m['artifact_root'])
    if (out/'result.json').exists():
        result=json.loads((out/'result.json').read_text())
        if result['manifest_sha256']!=sha(a.manifest):raise ValueError('Other completed extension lineage')
        print(json.dumps({'status':'ALREADY_COMPLETED'}));return
    seal_parent_checkpoint(m['lineage_parent']['resume'],out,m['lineage_parent']['manifest_sha256'],sha(a.manifest))
    ns={'__name__':'clean_direct_extension_runtime','__file__':str(ROOT/'scripts/run_clean_direct_extension.py')}
    exec(compile(source,'clean_direct_extension','exec'),ns)
    sys.argv=['clean_direct_extension','--manifest',str(a.manifest),'--assets-dir',m['data']['assets'],
        '--stage0-dir',m['data']['selection_root'],'--xsum-dir',str(ROOT/'artifacts/xsum'),
        '--meg2sem-root','/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM',
        '--elf-scripts','/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts',
        '--output-dir',str(out),'--segment-end-update',str(a.end_update),'--resume']
    ns['main']()


if __name__=='__main__':main()
