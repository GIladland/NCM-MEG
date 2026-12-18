#!/usr/bin/env python3
import hashlib,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import train_principled as original
from brainncm.direct_contrastive_runtime import Models
from brainncm.direct_contrastive_source import transformed_main
from brainncm.loss_dynamics_source import instrument_main
from brainncm.loss_dynamics_v2 import define_run_metrics,epoch_loss_dynamics_row,sampled_loss_dynamics_row,validate_future_manifest
from train_contrastive_code_corruption import score_outputs

def verify(path):
    m=original.verify(path)
    plan=json.loads((ROOT/'experiment-plans/direct_contrastive_v1.json').read_text())
    if m['arm_set']!=plan['campaign'] or m['family'] not in plan['arms'] or m['seed']!=82:
        raise ValueError('Wrong arm or seed')
    if m['strict_weight']!=0 or m['profiles']!=['native']:
        raise ValueError('DIRECT interface or decoding changed')
    if m['ADA_supervision']!={'cosine_weight':0,'contrastive_weight':2,'load_target_ADA':True,'fitted_ADA_encoder_ancestor':False}:
        raise ValueError('Wrong ADA objective')
    corrupt=plan['arms'][m['family']]['corruption']
    if m.get('conditioning_code_corruption')!=(plan['conditioning_code_corruption'] if corrupt else None):
        raise ValueError('Corruption policy changed')
    if hashlib.sha256(transformed_main(corrupt).encode()).hexdigest()!=m['transformed_main_sha256']:
        raise ValueError('Trainer source drift')
    validate_future_manifest(m,ROOT)
    return m

def main():
    arg=Path(sys.argv[sys.argv.index('--manifest')+1]);m=json.loads(arg.read_text())
    ns=dict(vars(original));ns.update(Models=Models,verify=verify,score_outputs=score_outputs,
        define_loss_dynamics_metrics=define_run_metrics,epoch_loss_dynamics_row=epoch_loss_dynamics_row,sampled_loss_dynamics_row=sampled_loss_dynamics_row)
    exec(compile(transformed_main(m['family'].endswith('_CC10')),__file__,'exec'),ns);ns['main']()
if __name__=='__main__':main()
