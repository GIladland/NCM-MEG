#!/usr/bin/env python3
"""Bounded local mirroring of result reports only; no checkpoints or MEG transfer."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--iterations',type=int,default=48);p.add_argument('--interval-seconds',type=int,default=600);a=p.parse_args()
    if not 1<=a.iterations<=48 or a.interval_seconds<600:raise ValueError('Unbounded report mirror')
    status=ROOT/'campaign-status/collapse_night_20261104/report_sync_status.json'
    base=['rsync','-az','--timeout=120','-e','ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=2']
    filters=['--include=/NCM-173/','--include=/NCM-176/','--include=/NCM-177/','--include=/collapse_night_20261104/',
             '--include=result.json','--include=report.html','--include=index.html','--include=decision.json','--include=wandb_publication.json','--include=cache_audit.json','--exclude=*']
    for i in range(a.iterations):
        r={'iteration':i,'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'checkpoint_or_signal_transfer':False}
        try:
            proc=subprocess.run([*base,*filters,'arc:/data/engs-pnpl/glandau/BrainNCM/artifacts/',str(ROOT/'artifacts')+'/'],capture_output=True,text=True,timeout=180)
            r.update(exit_code=proc.returncode,error=proc.stderr[-1200:] if proc.returncode else None)
        except Exception as error:r['error']=repr(error)
        decision=ROOT/'artifacts/NCM-176/decision.json';publication=ROOT/'artifacts/NCM-176/wandb_publication.json';coverage=ROOT/'artifacts/NCM-177/result.json'
        complete=False
        if decision.exists() and publication.exists() and coverage.exists():
            try:complete=json.loads(publication.read_text()).get('status')=='COMPLETED_READBACK_VERIFIED' and json.loads(coverage.read_text()).get('status')=='COMPLETED_SCORER_ONLY_COVERAGE'
            except (ValueError,OSError):pass
        r['overnight_reports_complete']=complete;status.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
        if complete:return
        if i+1<a.iterations:time.sleep(a.interval_seconds)


if __name__=='__main__':main()
