#!/usr/bin/env python3
"""Resume the registered handoff after rejecting an unrelated array-job queue ID."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import activate_capacity_checkpoint_cadence as original

def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC required')
    out=ROOT/'campaign-status/capacity_checkpoint_cadence_v1'
    r=json.loads((out/'jobs.json').read_text());registration=json.loads((out/'registration.json').read_text())
    if r['released'] or r['replacements'] or r['held_science_jobs'] or r['stopped_writers']:
        raise ValueError('not the exact pre-writer array-parsing failure boundary')
    for name,digest in registration['source_sha256'].items():
        if original.digest(ROOT/name)!=digest:raise ValueError('registered source changed')
    for eid,spec in registration['experiments'].items():
        if original.digest(ROOT/f'experiment-manifests/{eid}.json')!=spec['manifest_sha256']:raise ValueError('manifest changed')
    original.atomic(out/'before_array_id_repair.json',r)
    source=(ROOT/'scripts/activate_capacity_checkpoint_cadence.py').read_text()
    start=source.index('    allids=');end=source.index("\nif __name__=='__main__':main()")
    tail=source[start:end]
    old='{int(j) for j,n,s in rows}'
    if tail.count(old)!=1:raise ValueError('guarded controller tail changed')
    tail=tail.replace(old,'{int(j) for j,n,s in rows if j.isdigit()}')
    code='def finish(config,rows):\n'+tail
    repair={'reason':'An unrelated compressed Slurm array ID is not an integer job ID; skip it when intersecting with our non-array registered jobs.',
            'repair_source_sha256':original.digest(__file__),'registered_original_controller_sha256':registration['source_sha256']['scripts/activate_capacity_checkpoint_cadence.py'],
            'guarded_controller_tail_sha256':hashlib.sha256(code.encode()).hexdigest(),
            'scientific_writers_stopped_before_repair':False,'scientific_recipe_changed':False,'test_opened':False}
    original.atomic(out/'array_id_repair.json',repair)
    base=ROOT/'campaign-status/overnight_20261102'
    config=json.loads((base/'supervision/active_config.json').read_text())
    queue=original.run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T'])
    rows=[line.split('|') for line in queue.splitlines() if len(line.split('|'))==3]
    def save():original.atomic(out/'jobs.json',r)
    namespace=dict(vars(original));namespace.update(out=out,r=r,base=base,save=save,
        experiments=registration['experiments'],controller=lambda name:bool(original.re.match(r'^NCM_.*_supervisor_\d+$',name)))
    exec(compile(code,__file__+':registered_controller_tail','exec'),namespace)
    namespace['finish'](config,rows)

if __name__=='__main__':main()
