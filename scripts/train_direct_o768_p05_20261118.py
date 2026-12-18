#!/usr/bin/env python3
"""Fresh independently gated p05 architectures; original trainer remains immutable."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import train_principled as original
from brainncm.direct_o768_p05_runtime import Models
from brainncm.contrastive_code_corruption_source import transformed_main
# The pinned transformation already installs this instrumentation; bind its
# dependency explicitly just as the original DIRECT trainer does.
from brainncm.loss_dynamics_source import instrument_main
from brainncm.loss_dynamics_v2 import define_run_metrics,epoch_loss_dynamics_row,sampled_loss_dynamics_row,validate_future_manifest
from train_contrastive_code_corruption import score_outputs

def verify(path):
    m=original.verify(path);plan=json.loads((ROOT/'experiment-plans/direct_o768_p05_20261118_v1.json').read_text())
    if m['arm_set']!=plan['campaign']or m['family']not in plan['arms']or m['seed']!=82:raise ValueError('Wrong arm/seed')
    if m['experiment_id']not in [f'NCM-{n}'for n in plan['arms'][m['family']]['ids']]:raise ValueError('Unregistered arm ID')
    if m['strict_weight']!=0 or m['profiles']!=['native']or m['trainable_parameter_groups']!=['conformer','bridge','decoder']:raise ValueError('Loss/interface groups changed')
    if m['ADA_supervision']!={'cosine_weight':0,'contrastive_weight':2,'load_target_ADA':True,'fitted_ADA_encoder_ancestor':False}:raise ValueError('Objective drift')
    if m['conditioning_code_corruption']!=plan['conditioning_code_corruption']:raise ValueError('Corruption changed')
    if hashlib.sha256(transformed_main().encode()).hexdigest()!=m['transformed_main_sha256']:raise ValueError('Trainer source drift')
    validate_future_manifest(m,ROOT)
    return m

def main():
    path=Path(sys.argv[sys.argv.index('--manifest')+1]);verify(path)
    ns=dict(vars(original));ns.update(Models=Models,verify=verify,score_outputs=score_outputs,define_loss_dynamics_metrics=define_run_metrics,epoch_loss_dynamics_row=epoch_loss_dynamics_row,sampled_loss_dynamics_row=sampled_loss_dynamics_row)
    exec(compile(transformed_main(),__file__,'exec'),ns);ns['main']()
if __name__=='__main__':main()
