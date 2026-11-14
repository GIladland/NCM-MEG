#!/usr/bin/env python3
"""Eight-hour report-only mirror for the two registered coarse follow-ups."""
import datetime
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]

def main():
    status=ROOT/'campaign-status/coarse_followup_20261104/report_sync_status.json'
    command=['rsync','-az','--timeout=120','-e','ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=2',
             '--include=/NCM-178/','--include=/NCM-179/','--include=/NCM-180/','--include=/NCM-181/',
             '--include=update_060000/','--include=result.json','--include=report.html','--include=examples.html',
             '--include=wandb_publication.json','--include=cache_audit.json','--exclude=*',
             'arc:/data/engs-pnpl/glandau/BrainNCM/artifacts/',str(ROOT/'artifacts')+'/']
    for i in range(48):
        row={'iteration':i,'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'checkpoint_or_signal_transfer':False}
        try:
            p=subprocess.run(command,capture_output=True,text=True,timeout=180)
            row.update(exit_code=p.returncode,error=p.stderr[-1200:] if p.returncode else None)
        except Exception as error:row['error']=repr(error)
        publication=ROOT/'artifacts/NCM-180/wandb_publication.json';coverage=ROOT/'artifacts/NCM-181/result.json'
        done=False
        if publication.exists() and coverage.exists():
            done=(json.loads(publication.read_text()).get('status')=='COMPLETED_READBACK_VERIFIED'
                  and json.loads(coverage.read_text()).get('status')=='COMPLETED_SCORER_ONLY_COVERAGE')
        row['complete']=done;status.write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True)
        if done:return
        if i<47:time.sleep(600)

if __name__=='__main__':main()
