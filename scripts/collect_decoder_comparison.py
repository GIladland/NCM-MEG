#!/usr/bin/env python3
"""Read existing PNT validation278 panels; no inference or protected data."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
KEYS = ['epoch','update','rows','profile','manifest_sha256','model_state_sha256',
        'strict_f1','secondary_metrics','collapse_diagnostics',
        'whole_sentence_concentration','vocabulary','per_group','worst_control','worst_control_f1','margin']


def read(path):
    return json.loads(path.read_text())


def last_line(path):
    if not path.exists():
        return None
    with path.open('rb') as handle:
        handle.seek(max(0,path.stat().st_size-65536))
        rows=handle.read().splitlines()
    for row in reversed(rows):
        try:
            return json.loads(row)
        except (ValueError,UnicodeDecodeError):
            pass


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    out={'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'new_inference':False,'confirmation_opened':False,'families':{},'ablations':{}}
    for family,eid in [('O768',265),('O3072',273),('DIRECT',281),('T5',289)]:
        folder=ROOT/f'artifacts/NCM-{eid}'
        m=read(ROOT/f'experiment-manifests/NCM-{eid}.json')
        record={'experiment':f'NCM-{eid}','wandb':m['wandb'],'profiles':{},
            'latest_training_sample':last_line(folder/'training_samples.jsonl'),
            'latest_training_epoch':last_line(folder/'training_epoch_means.jsonl'),
            'full_budget':m['updates']}
        for profile in m['profiles']:
            panels={}
            for path in sorted(folder.glob(f'validation278_{profile}_epoch_*.json')):
                raw=path.read_bytes()
                d=json.loads(raw)
                if d['rows']!=278 or len(d['targets'])!=278 or any(len(v)!=278 for v in d['outputs'].values()):
                    raise ValueError('Incomplete validation278 panel:'+str(path))
                panels[str(d['epoch'])]={**{k:d[k] for k in KEYS},'path':str(path),
                    'sha256':hashlib.sha256(raw).hexdigest()}
            record['profiles'][profile]=panels
        losses=sorted(folder.glob('loss_epoch_*.json'))
        record['latest_loss']=read(losses[-1]) if losses else None
        segments=sorted(folder.glob('SEGMENT_*.json'))
        record['latest_segment']=read(segments[-1]) if segments else None
        out['families'][family]=record
    for family,ids in {'NAD_COMBINED':[295,296,297,298],
            'NAD_POOLED':[303,304,305,306], 'NAD_TEMPORAL':[311,312,313,314],
            'NAD_CONTRASTIVE':[319,320,321,322]}.items():
        stages=[]
        for eid in ids:
            folder=ROOT/f'artifacts/NCM-{eid}'
            stages.append({'experiment':f'NCM-{eid}',
                'result':read(folder/'result.json') if (folder/'result.json').exists() else None,
                'latest_training_sample':last_line(folder/'training_samples.jsonl')})
        out['ablations'][family]=stages
    common=set.intersection(*[{int(e) for e in r['profiles']['native']} for r in out['families'].values()])
    out['latest_common_native_epoch']=max(common) if common else None
    out['queue']=subprocess.check_output(['squeue','--clusters=htc','-h','-u','glandau',
        '-o','%i|%j|%T|%r|%M|%Z'],text=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'observed_at_utc':out['observed_at_utc'],'latest_common_native_epoch':out['latest_common_native_epoch'],
        'latest_native_epochs':{f:max(map(int,r['profiles']['native'])) for f,r in out['families'].items()}}))


if __name__=='__main__':
    main()
