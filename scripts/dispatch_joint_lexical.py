#!/usr/bin/env python3
"""One bounded allocation: same-lineage resume, infrastructure-only retry, gates."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
def main():
    from validate_joint_lexical import validate,sha
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--end-update',type=int,required=True);p.add_argument('--previous-attempt',type=int);a=p.parse_args()
    path=ROOT/f'experiment-manifests/{a.experiment}.json';m=validate(path,pending=True)
    if a.previous_attempt:
        raw=subprocess.check_output(['sacct','--clusters=htc','-n','-X','-P','-j',str(a.previous_attempt),'--format=JobIDRaw,State'],text=True)
        states=[line.split('|')[1].split()[0].rstrip('+') for line in raw.splitlines() if line.startswith(str(a.previous_attempt)+'|')]
        if len(states)!=1:raise ValueError('Previous allocation state ambiguous')
        if states[0] not in ['TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL']:
            print(json.dumps({'status':'RETRY_SKIPPED','previous_state':states[0]}));return
    out=Path(m['artifact_root']);marker=Path(m['runtime_prerequisite']['marker'])
    if not marker.is_file():
        print(json.dumps({'status':'SKIPPED_UNPASSED_PREREQUISITE','experiment_id':a.experiment,'required':str(marker)}));return
    if (out/'result.json').exists():
        d=json.loads((out/'result.json').read_text())
        if d['manifest_sha256']!=sha(path):raise ValueError('Different completed lineage')
        print(json.dumps({'status':'ALREADY_COMPLETED','result_status':d['status']}));return
    total=m['completion_gate']['optimizer_updates']
    if a.end_update!=total and (not m['stage'].startswith('3-') or a.end_update not in range(5000,60001,5000)):raise ValueError('Unregistered segment')
    if m['stage'].startswith('3-') and a.end_update>5000 and not (out/f'SEGMENT_{a.end_update-5000:06d}.json').is_file():
        print(json.dumps({'status':'SKIPPED_INCOMPLETE_PREVIOUS_SEGMENT','experiment_id':a.experiment,'end_update':a.end_update}));return
    validate(path)
    args=[sys.executable,str(ROOT/'scripts/run_joint_lexical.py'),'--manifest',str(path),
          '--assets-dir',m['data']['assets'],'--stage0-dir',m['data']['selection_root'],
          '--xsum-dir',str(ROOT/'artifacts/xsum'),'--meg2sem-root','/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM',
          '--elf-scripts','/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts','--output-dir',str(out),
          '--segment-end-update',str(a.end_update)]
    if (out/'resume.pt').exists():args.append('--resume')
    os.execv(sys.executable,args)
if __name__=='__main__':main()
