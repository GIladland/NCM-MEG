"""Restored training + primary1026 without boilerplate; report panel separate."""
import json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import boilerplate_restored_campaign_20261211 as previous
from brainncm import clean_development1026_20261211 as runtime

def composed_source():
 source=previous.composed_source()
 changes={
 'import prepare_boilerplate_restored_training_20261211 as prep':'import prepare_clean_development1026_20261211 as prep',
 'campaign-status/boilerplate_restored_training_20261211':'campaign-status/boilerplate_train_clean_dev_20261211',
 'experiment-plans/boilerplate_restored_training_20261211.json':'experiment-plans/boilerplate_train_clean_dev_20261211.json',
 'submit-jobs/boilerplate_restored_cpu_20261211.sbatch':'submit-jobs/clean_development1026_cpu_20261211.sbatch',
 'submit-jobs/boilerplate_restored_gpu_20261211.sbatch':'submit-jobs/clean_development1026_gpu_20261211.sbatch',
 'from brainncm.t5_scaling_runtime_20261207 import production_source':'from brainncm.clean_development1026_20261211 import production_source',
 'from t5_scaling_worker_20261207 import proof_source':'from brainncm.clean_development1026_20261211 import proof_source',
 '1027':'1026',
 't5-scaling-{N}-boilerplate-s84-v1':'t5-scaling-{N}-boilerplate-cleandev1026-s84-v1',
 "'wandb':{**m['wandb'],'run_id'":"'wandb':{**m['wandb'],'namespace':'validation1026','expected_rows':1026,'run_id'",
 }
 for before,after in changes.items():assert before in source,before;source=source.replace(before,after)
 site="flags=c.read(ROOT/'campaign-status/scaling_armeni_reference_flags_20261210.json');dest="
 assert site in source
 source=source.replace(site,"flags=c.read(ROOT/'campaign-status/scaling_armeni_reference_flags_20261210.json');keep=__import__('numpy').load(BASE/'parent_development_indices.npy').tolist();flags=[dict(flags[i],row=j) for j,i in enumerate(keep)];dest=")
 return source

def namespace():
 runtime.install();source=composed_source();ns={'__file__':__file__,'__name__':'clean1026_bound_campaign'};exec(compile(source,'<clean1026-bound-campaign>','exec'),ns);return ns
if __name__=='__main__':
 action=sys.argv[1];assert action in ['register','review','watch','worker','start','tick'];namespace()[action]()
