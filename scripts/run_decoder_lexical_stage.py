#!/usr/bin/env python3
"""Run one exact stage, preserving negative gates and unrelated pacing."""
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from validate_decoder_lexical import validate
from decoder_lexical_pacing import stop_arm


def main():
    eid=os.environ['NCM_DECODER_ID'];manifest=ROOT/f'experiment-manifests/{eid}.json'
    raw=json.loads(manifest.read_text());target=int(os.environ.get('NCM_DECODER_END_UPDATE') or raw['completion_gate']['optimizer_updates'])
    try:validate(manifest)
    except Exception:
        stop_arm(eid,target,'IMPLEMENTATION_PREFLIGHT_FAILED');raise
    output=Path(raw['artifact_root'])
    args=[sys.executable,str(ROOT/'scripts/train_decoder_lexical.py'),'--manifest',str(manifest),
        '--assets-dir',raw['data']['assets'],'--stage0-dir',raw['data']['selection_root'],
        '--xsum-dir',str(ROOT/'artifacts/xsum'),'--meg2sem-root','/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM',
        '--elf-scripts','/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts','--output-dir',str(output)]
    if (output/'resume.pt').exists():args.append('--resume')
    if os.environ.get('NCM_DECODER_END_UPDATE'):args+=['--segment-end-update',str(target)]
    code=subprocess.call(args)
    if code:
        # Killed/preempted/timeout children keep all afterok edges for exact recovery.
        if code<0 or code in {137,143}:return code if code>0 else 128-code
        stop_arm(eid,target,'IMPLEMENTATION_TRAINER_FAILED');return code
    result_path=output/'result.json'
    if result_path.exists():
        result=json.loads(result_path.read_text())
        if result['status']=='COMPLETED_FAILED_GATE':
            stop_arm(eid,target,'SCIENTIFIC_FAILED_GATE_PRESERVED');return 4
        if raw['wandb']['phase']!='full' and result['status'] not in {'SMOKE_PASSED','PASSED_FITTED'}:
            raise ValueError('unrecognized scientific endpoint')
    elif raw['wandb']['phase']!='full':raise ValueError('missing fitted endpoint')
    return 0


if __name__=='__main__':sys.exit(main())
