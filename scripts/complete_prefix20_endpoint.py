#!/usr/bin/env python3
"""Finish NCM-103 endpoint replay/receipt from its sealed completed state."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from supervise_registered_overnight import checkpoint_cursor


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):value.update(block)
    return value.hexdigest()


def completion_source(source):
    """Reuse only the exact original trainer with three guarded substitutions."""
    changes={
        '        last=None\n':'''        if (m['experiment_id'] != 'NCM-103' or m['stage'] != 'full20'
                or update != 28300 or epoch != 20 or cursor != len(train)):
            raise ValueError('completion-only recovery requires the exact epoch20 endpoint')
        last=json.loads((out/'held_full400_epoch_020.json').read_text())
        if (last['manifest_sha256'] != manifest_hash or last['update'] != update
                or last['epoch'] != epoch or len(last['targets']) != 400):
            raise ValueError('saved endpoint panel is not the checkpoint boundary')
''',
        '        while update<budget:\n':'''        if update != budget:
            raise ValueError('completion-only recovery cannot enter optimization')
        while update<budget:
''',
        "        save()\n        if m['stage']=='full20' and (epoch!=segment_end or cursor!=len(train)):\n":
        "        # Completion-only recovery keeps the sealed checkpoint byte-identical.\n        if m['stage']=='full20' and (epoch!=segment_end or cursor!=len(train)):\n",
    }
    for old,new in changes.items():
        if source.count(old)!=1:raise ValueError('registered trainer template changed')
        source=source.replace(old,new)
    return source


def validate_seal(path):
    record=json.loads(path.read_text())
    if record['experiment_id']!='NCM-103' or record['target_update']!=28300:
        raise ValueError('wrong completion registration')
    for item in record['files'].values():
        p=Path(item['path'])
        if sha(p)!=item['sha256']:raise ValueError(f'changed sealed input: {p}')
    manifest=Path(record['files']['manifest']['path'])
    checkpoint=Path(record['files']['checkpoint']['path'])
    cursor=checkpoint_cursor(checkpoint,sha(manifest),20,'epochs')
    if {k:cursor[k] for k in ['update','epoch','cursor']}!={'update':28300,'epoch':20,'cursor':11315}:
        raise ValueError('checkpoint is not the exact completed epoch20 state')
    full=json.loads(Path(record['files']['full400']['path']).read_text())
    subset=json.loads(Path(record['files']['subset94']['path']).read_text())
    controls={'matched','circular','shuffled','absent','mean_prediction','frequency_prior'}
    if set(full['outputs'])!=controls or len(full['targets'])!=400:
        raise ValueError('incomplete endpoint controls/panel')
    if any(len(v)!=400 for v in full['outputs'].values()):raise ValueError('partial condition')
    indices=[i for i,g in enumerate(full['groups']) if g.split(':')[2]=='Sherlock1'
             and g.split(':')[1] in {'11','12'}]
    if len(indices)!=94 or subset['targets']!=[full['targets'][i] for i in indices]:
        raise ValueError('subset is not the registered exact94 projection')
    for condition in controls:
        if subset['outputs'][condition]!=[full['outputs'][condition][i] for i in indices]:
            raise ValueError('subset generations differ')
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal',required=True,type=Path)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    record=validate_seal(args.seal)
    source=Path(record['files']['trainer']['path'])
    compiled=completion_source(source.read_text())
    compile(compiled,str(source),'exec')
    if args.preflight_only:
        print('VALID NCM-103 completion-only seal');return
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):
        raise ValueError('registered ARC project required')
    out=ROOT/'artifacts/NCM-103'
    if (out/'result.json').exists():raise FileExistsError('completion already exists')
    import torch
    if torch.cuda.get_device_name()!='Quadro RTX 8000':
        raise ValueError('completion replay must use the original RTX8000 hardware class')
    before_step=torch.optim.AdamW.step
    def forbidden_step(*a,**k):
        raise RuntimeError('optimizer updates are prohibited in endpoint completion')
    torch.optim.AdamW.step=forbidden_step
    before_argv=sys.argv
    sys.argv=[str(source),'--manifest',record['files']['manifest']['path'],
              '--segment-end-epoch','20']
    try:
        exec(compile(compiled,str(source),'exec'),{'__name__':'__main__','__file__':str(source)})
    finally:
        torch.optim.AdamW.step=before_step
        sys.argv=before_argv
    if sha(out/'resume.pt')!=record['files']['checkpoint']['sha256']:
        raise ValueError('sealed completed checkpoint changed')
    result=json.loads((out/'result.json').read_text())
    if result['status']!='COMPLETED_EXPLORATORY' or result['checkpoint_reload_identical'] is not True:
        raise ValueError('registered all-condition replay did not pass')
    receipt={'classification':'COMPLETION_ONLY_INFRASTRUCTURE_RECOVERY',
             'optimizer_updates_performed':0,'checkpoint_byte_identical':True,
             'all_condition_reload_identical':True,'manifest_sha256':sha(Path(record['files']['manifest']['path'])),
             'seal':str(args.seal),'final_test_opened':False}
    temporary=out/'completion_guard.tmp.json'
    temporary.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    temporary.replace(out/'completion_guard.json')


if __name__=='__main__':main()
