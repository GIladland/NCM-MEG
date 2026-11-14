#!/usr/bin/env python3
"""Seal a predeclared stopped NCM-124 segment without importing model code."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from supervise_registered_overnight import checkpoint_cursor


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--update', type=int, choices=[30000,60000], required=True)
    p.add_argument('--source-job', type=int, required=True)
    a = p.parse_args()
    if ROOT != Path('/data/engs-pnpl/glandau/BrainNCM'): raise ValueError('ARC project required')
    manifests = [json.loads((ROOT/f'experiment-manifests/NCM-{i}.json').read_text()) for i in [136,137]]
    for m in manifests:
        if a.update not in m['decoding']['checkpoint_updates']: raise ValueError('unregistered checkpoint')
        if sha(ROOT/'experiment-manifests/NCM-124.json') != m['parent_manifest_sha256']: raise ValueError('parent manifest changed')
        if sha(Path(__file__)) != m['parents']['snapshot_source']['sha256']: raise ValueError('snapshot source changed')
    source_job = a.source_job
    active = ROOT/'campaign-status/overnight_20261102/supervision/active_config.json'
    if active.exists():
        specs = [s for s in json.loads(active.read_text())['jobs'] if s['experiment_id']=='NCM-124' and s['target']==a.update]
        if len(specs)!=1 or a.source_job not in [specs[0]['job_id'],*specs[0].get('attempts',[])]:
            raise ValueError('source allocation is not the registered exact-resume lineage')
        source_job = specs[0]['job_id']
    states = subprocess.check_output(['sacct','--clusters=htc','-n','-X','-P','-j',str(source_job),'--format=JobIDRaw,State'],text=True)
    state = [row.split('|')[1] for row in states.splitlines() if row.startswith(str(source_job)+'|')]
    if state != ['COMPLETED']: raise ValueError('source allocation has not completed successfully')
    parent = ROOT/'artifacts/NCM-124'
    marker = parent/(f'SEGMENT_{a.update:06d}.json' if a.update == 30000 else 'result.json')
    record = json.loads(marker.read_text())
    parent_hash = manifests[0]['parent_manifest_sha256']
    if record['manifest_sha256'] != parent_hash or record['updates_completed'] != a.update: raise ValueError('wrong endpoint receipt')
    if a.update == 60000 and record['status'] != 'COMPLETED_HISTORICAL_DIAGNOSTIC': raise ValueError('uncompleted full endpoint')
    source = parent/'resume.pt'
    cursor = checkpoint_cursor(source,parent_hash,a.update,'updates')
    if cursor['update'] != a.update: raise ValueError('next writer already advanced the checkpoint')
    output = ROOT/f'artifacts/meg_lexical_rerank_v1/update_{a.update:06d}'
    output.mkdir(parents=True,exist_ok=True)
    seal = output/'seal.json'
    if seal.exists():
        saved = json.loads(seal.read_text())
        if saved['update'] != a.update or sha(output/'parent.pt') != saved['checkpoint_sha256']: raise ValueError('existing seal changed')
        print('VALID existing '+str(seal)); return
    before = source.stat()
    temporary = output/'parent.tmp.pt'
    shutil.copyfile(source,temporary)
    original_hash = sha(source)
    if sha(temporary) != original_hash: raise ValueError('snapshot copy differs')
    after = source.stat()
    if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns): raise ValueError('source writer advanced during snapshot')
    temporary.replace(output/'parent.pt')
    receipt = {'parent_experiment_id':'NCM-124','parent_manifest_sha256':parent_hash,
               'registered_source_job':a.source_job,'source_job':source_job,'source_job_state':'COMPLETED','update':a.update,'cursor':cursor,
               'checkpoint_path':str(output/'parent.pt'),'checkpoint_sha256':original_hash,
               'endpoint_marker':str(marker),'endpoint_marker_sha256':sha(marker),
               'sealed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'final_test_opened':False}
    tmp = seal.with_suffix('.tmp.json'); tmp.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n'); tmp.replace(seal)
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__': main()
