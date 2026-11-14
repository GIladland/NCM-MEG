#!/usr/bin/env python3
"""Renew unchanged bounded observers even after their prior job leaves live Slurm."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    path=ROOT/'scripts/extend_registered_observers.py';source=path.read_text()
    old="""    predecessor=reg['after_job'];old=live(predecessor)
    if old['JobState'] not in {'RUNNING','COMPLETING','COMPLETED'}:raise ValueError('Existing terminal window needs review')"""
    new="""    predecessor=reg['after_job']
    accounting=run(['sacct','--clusters=htc','-n','-X','-P','-j',str(predecessor),'--format=JobIDRaw,State,ExitCode'])
    states=[x.split('|') for x in accounting.splitlines() if x.startswith(str(predecessor)+'|')]
    if len(states)!=1:raise ValueError('Previous observer state ambiguous')
    if states[0][1:3]==['COMPLETED','0:0']:
        old={'JobId':str(predecessor),'JobState':'COMPLETED','accounting':accounting,'dependency_already_fulfilled':True}
        predecessor=None
    elif states[0][1] in {'RUNNING','COMPLETING'}:
        old=live(predecessor)
    else:raise ValueError('Previous observer requires review; no automatic duplicate')"""
    dependency="'--dependency=afterany:'+str(predecessor),'--wrap='+cmd"
    replacement="*(['--dependency=afterany:'+str(predecessor)] if predecessor is not None else []),'--wrap='+cmd"
    receipt="'dependency':'afterany:'+str(predecessor)"
    receipt_new="'dependency':('afterany:'+str(predecessor) if predecessor is not None else None)"
    for a,b in [(old,new),(dependency,replacement),(receipt,receipt_new)]:
        if source.count(a)!=1:raise ValueError('Original observer submitter site changed')
        source=source.replace(a,b)
    namespace={'__name__':'registered_observer_renewal','__file__':str(Path(__file__).resolve())}
    exec(compile(source,str(path),'exec'),namespace);namespace['main']()

if __name__=='__main__':main()
