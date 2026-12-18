"""Bind manifest source identity to the new1026 production composition."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import clean_development1026_campaign_20261211 as parent
from brainncm import clean_development1026_20261211 as runtime
FILES=['scripts/clean_development1026_bound_campaign_20261211.py','submit-jobs/clean_development1026_bound_cpu_20261211.sbatch','submit-jobs/clean_development1026_bound_gpu_20261211.sbatch']
def composed_source():
 source=parent.composed_source();changes={
 "BASE=ROOT/'campaign-status/boilerplate_train_clean_dev_20261211'":"BASE=ROOT/'campaign-status/boilerplate_train_clean_dev_20261211/binding_v2'",
 'submit-jobs/clean_development1026_cpu_20261211.sbatch':'submit-jobs/clean_development1026_bound_cpu_20261211.sbatch',
 'submit-jobs/clean_development1026_gpu_20261211.sbatch':'submit-jobs/clean_development1026_bound_gpu_20261211.sbatch',
 "**c.read(BASE/'preparation_registration.json')['sources']}":"**c.read(BASE/'preparation_registration.json')['sources'],**{p:c.sha(ROOT/p) for p in "+repr(FILES)+"}}",
 "'experiment_id':eid,'artifact_root'":"'experiment_id':eid,'transformed_main_sha256':c.digest(production_source(1026)),'artifact_root'",
 'cleandev1026-s84-v1':'cleandev1026-s84-v2'}
 for before,after in changes.items():assert before in source,before;source=source.replace(before,after)
 # Explicitly check the on-disk manifest field as part of independent root review.
 needle="if m['wandb']['run_id']!="
 assert needle in source
 source=source.replace(needle,"if m['transformed_main_sha256']!=r['production']['1026']:raise ValueError('Manifest production identity mismatch')\n "+needle)
 return source

def namespace():
 runtime.install();ns={'__file__':__file__,'__name__':'clean1026_source_bound_campaign'};exec(compile(composed_source(),'<clean1026-source-bound-campaign>','exec'),ns);return ns
if __name__=='__main__':namespace()[sys.argv[1]]()
