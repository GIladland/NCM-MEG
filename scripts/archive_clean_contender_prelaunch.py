#!/usr/bin/env python3
"""Preserve the unlaunched home-storage registration before correcting quota failure."""
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from clean_contender_support import registration,OUT
from submit_joint_lexical import save
from validate_clean_direct import sha


def main():
    r=registration();dest=OUT/'prelaunch_home_storage_v1'
    if dest.exists() or (OUT/'execution.json').exists():raise ValueError('Prior launch/archive exists')
    if any((ROOT/f'artifacts/NCM-{n}').exists() for n in [206,207,208]):raise ValueError('Decoder work already exists')
    dest.mkdir()
    for rel in r['sources']:
        target=dest/'sources'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,target)
        if sha(target)!=r['sources'][rel]:raise ValueError('Archived source changed')
    for n in [206,207,208]:
        source=ROOT/f'experiment-manifests/NCM-{n}.json';target=dest/'experiment-manifests'/source.name;target.parent.mkdir(parents=True,exist_ok=True);source.replace(target)
    (OUT/'registration.json').replace(dest/'registration.json')
    save(dest/'NOT_LAUNCHED.json',{'status':'REGISTERED_NOT_LAUNCHED_IMPLEMENTATION_STORAGE_FAILURE',
        'reason':'ARC home quota exceeded despite filesystem free space. Replace with project storage after narrowly scoped redundant-export cleanup.',
        'scientific_updates':0,'development_generations':0,'scientific_gates_unchanged':True,'final_test_opened':False})
    print('ARCHIVED unlaunched home-storage registration; no scientific job was submitted')


if __name__=='__main__':main()
