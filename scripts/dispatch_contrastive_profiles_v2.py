#!/usr/bin/env python3
"""Original exact stage/segment router, with resumed profile workers."""
import hashlib,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import dispatch_noada_priority_v3 as module

def main():
    reg=json.loads((ROOT/'campaign-status/direct_contrastive_20261115/adoption.json').read_text())
    for rel,h in reg['execution_sources'].items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=h:raise ValueError('Execution source drift')
    backend=module.base;original=backend.run
    def run(args):
        if args and args[0]=='sbatch':
            if args[-1]=='submit-jobs/contrastive_only_model.sbatch':args[-1]='submit-jobs/contrastive_profiles_v2_model.sbatch'
            elif args[-1]=='submit-jobs/noada_priority_v3.sbatch':args[-1]='submit-jobs/contrastive_profiles_v2_route.sbatch'
        return original(args)
    backend.run=run;module.main()
if __name__=='__main__':main()
