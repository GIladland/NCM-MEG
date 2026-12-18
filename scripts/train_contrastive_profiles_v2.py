#!/usr/bin/env python3
"""Re-enable future coarse12 while preserving the original training lineage."""
import hashlib,json,os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from brainncm.contrastive_only_source import transformed_main as original_source

def source(first_coarse_epoch):
    text=original_source()
    before="if epoch>=10 and epoch%2==0 and 'coarse12' in m['profiles']:required.append"
    after=f"if epoch>={first_coarse_epoch} and epoch%2==0 and 'coarse12' in m['profiles']:required.append"
    if text.count(before)!=1:raise ValueError('Frozen historical-profile coverage guard changed')
    return text.replace(before,after)

def main():
    import train_contrastive_only as trainer
    registration=json.loads((ROOT/'campaign-status/direct_contrastive_20261115/adoption.json').read_text())
    for rel,h in registration['execution_sources'].items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=h:raise ValueError('Profile execution source drift: '+rel)
    old_verify=trainer.verify
    def verify(path):
        m=old_verify(path)
        if m['experiment_id']!='NCM-322' or hashlib.sha256(path.read_bytes()).hexdigest()!=registration['NCM322_manifest_sha256']:
            raise ValueError('Only exact NCM322 resumes authorized')
        return m
    base=trainer.original;save=base.save;checkpoint=base.atomic_checkpoint
    amendment={**registration['profile_amendment'],'execution_registration_sha256':hashlib.sha256((ROOT/'campaign-status/direct_contrastive_20261115/adoption.json').read_bytes()).hexdigest()}
    def annotate(value,path):
        if Path('/data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-322') in Path(path).resolve().parents and isinstance(value,dict):
            return {**value,'coarse12_resumption_amendment':amendment}
        return value
    base.save=lambda path,value:save(path,annotate(value,path))
    base.atomic_checkpoint=lambda value,path,*a,**kw:checkpoint(annotate(value,path),path,*a,**kw)
    ns=dict(vars(base));ns.update(Models=trainer.models,verify=verify)
    exec(compile(source(amendment['coarse_required_from_epoch']),__file__,'exec'),ns);ns['main']()
if __name__=='__main__':main()
