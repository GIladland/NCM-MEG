#!/usr/bin/env python3
"""Repeat the immutable read-only observer, preserving each window's snapshots."""
import argparse,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--registration',required=True,type=Path);a=p.parse_args()
    reg=json.loads(a.registration.read_text())
    if sha(__file__)!=reg['wrapper_sha256'] or sha(ROOT/'scripts/observe_joint_lexical.py')!=reg['observer_sha256']:raise ValueError('Observer source changed')
    if reg['observations']!=36 or reg['interval_seconds']!=600:raise ValueError('Observation budget differs')
    from observe_joint_lexical import snapshot,save,OUT
    window=OUT/'observations'/reg['window_key'];window.mkdir(exist_ok=False)
    for i in range(reg['observations']):
        r=snapshot();save(window/f'observation_{i:03d}.json',r);save(OUT/'observations/latest.json',r)
        print(json.dumps({'observation':i,'observed_at_utc':r['observed_at_utc'],'alerts':len(r['alerts'])}),flush=True)
        if i+1<reg['observations']:time.sleep(reg['interval_seconds'])
if __name__=='__main__':main()
