#!/usr/bin/env python3
"""One exact mixed-content training segment with scientific failure propagation."""
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from validate_moth_content import validate
from moth_content_control import stop_followups
def main():
    eid=os.environ['NCM_MOTH_CONTENT_ID'];p=ROOT/f'experiment-manifests/{eid}.json';m=json.loads(p.read_text())
    target=int(os.environ.get('NCM_MOTH_CONTENT_END_UPDATE') or m['completion_gate']['optimizer_updates'])
    try:validate(p)
    except Exception:stop_followups(eid,target,'IMPLEMENTATION_PREFLIGHT_FAILED');raise
    out=Path(m['artifact_root']);args=[sys.executable,str(ROOT/'scripts/train_moth_content.py'),'--manifest',str(p),
        '--assets-dir',m['data']['assets'],'--stage0-dir',m['data']['selection_root'],'--xsum-dir',str(ROOT/'artifacts/xsum'),
        '--meg2sem-root','/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM','--elf-scripts','/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts','--output-dir',str(out)]
    if (out/'resume.pt').exists():args.append('--resume')
    if os.environ.get('NCM_MOTH_CONTENT_END_UPDATE'):args+=['--segment-end-update',str(target)]
    code=subprocess.call(args)
    if code:
        if code<0 or code in {137,143}:return code if code>0 else 128-code
        stop_followups(eid,target,'IMPLEMENTATION_TRAINER_FAILED');return code
    if (out/'result.json').exists():
        r=json.loads((out/'result.json').read_text())
        if r['status']=='COMPLETED_FAILED_GATE':stop_followups(eid,target,'SCIENTIFIC_FAILED_GATE_PRESERVED');return 4
        if m['wandb']['phase']!='full' and r['status'] not in {'SMOKE_PASSED','PASSED_FITTED'}:raise ValueError('invalid endpoint')
    elif m['wandb']['phase']!='full':raise ValueError('missing gate endpoint')
    return 0
if __name__=='__main__':sys.exit(main())
