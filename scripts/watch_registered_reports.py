#!/usr/bin/env python3
"""Bounded report-only local mirror for registered model/comparison IDs."""
import argparse,datetime,json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--arms',type=int,nargs='+',required=True);p.add_argument('--comparison',type=int,required=True);p.add_argument('--coverage',type=int,required=True);p.add_argument('--status-dir',type=Path,required=True);a=p.parse_args()
    if len(a.arms)>8 or not all(0<n<10000 for n in [*a.arms,a.comparison,a.coverage]):raise ValueError('Unbounded report scope')
    status=a.status_dir.resolve()
    if ROOT not in status.parents:raise ValueError('Status directory outside project')
    status.mkdir(exist_ok=True)
    command=['rsync','-az','--timeout=120','-e','ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=2',
             *[f'--include=/NCM-{n:03d}/' for n in [*a.arms,a.comparison,a.coverage]],'--include=update_060000/',
             '--include=result.json','--include=report.html','--include=examples.html','--include=wandb_publication.json','--include=cache_audit.json','--exclude=*',
             'arc:/data/engs-pnpl/glandau/BrainNCM/artifacts/',str(ROOT/'artifacts')+'/']
    for i in range(48):
        row={'iteration':i,'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'checkpoint_or_signal_transfer':False}
        try:
            r=subprocess.run(command,capture_output=True,text=True,timeout=180);row.update(exit_code=r.returncode,error=r.stderr[-1200:] if r.returncode else None)
        except Exception as error:row['error']=repr(error)
        pub=ROOT/f'artifacts/NCM-{a.comparison:03d}/wandb_publication.json';cov=ROOT/f'artifacts/NCM-{a.coverage:03d}/result.json';complete=False
        if pub.exists() and cov.exists():complete=(json.loads(pub.read_text()).get('status')=='COMPLETED_READBACK_VERIFIED' and json.loads(cov.read_text()).get('status')=='COMPLETED_SCORER_ONLY_COVERAGE')
        row['complete']=complete;(status/'report_sync_status.json').write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True)
        if complete:return
        if i<47:time.sleep(600)
if __name__=='__main__':main()
