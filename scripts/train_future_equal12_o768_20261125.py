#!/usr/bin/env python3
"""Future 12/12 p05 trainer: requires its own registration and worker proof."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import train_principled as original
from brainncm.future_o768_equal_12_20261125 import Models
from brainncm.future_equal12_o768_guard_20261125 import verify_manifest
from brainncm.equal12_validation_objective_20261125 import calculate as calculate_dev_objective
from brainncm.equal12_objective_source_20261125 import transformed_main
from brainncm.loss_dynamics_source import instrument_main
from brainncm.loss_dynamics_v2 import define_run_metrics,epoch_loss_dynamics_row,sampled_loss_dynamics_row,validate_future_manifest
from train_contrastive_code_corruption import score_outputs

def verify(path):
    manifest=original.verify(path);reference=ROOT/'experiment-manifests/NCM-384.json'
    if manifest.get('balanced_reference_manifest_sha256')!=original.sha(reference):raise ValueError('Reference changed')
    baseline=json.loads(reference.read_text());verify_manifest(manifest,ROOT,baseline,transformed_main());validate_future_manifest(manifest,ROOT)
    for rel in ('brainncm/equal12_validation_objective_20261125.py','brainncm/equal12_objective_source_20261125.py'):
        if manifest['sources'].get(rel)!=original.sha(ROOT/rel):raise ValueError('Development objective source drift '+rel)
    return manifest

def main():
    path=Path(sys.argv[sys.argv.index('--manifest')+1]);verify(path)
    ns=dict(vars(original));ns.update(Models=Models,verify=verify,score_outputs=score_outputs,calculate_dev_objective=calculate_dev_objective,
        define_loss_dynamics_metrics=define_run_metrics,epoch_loss_dynamics_row=epoch_loss_dynamics_row,sampled_loss_dynamics_row=sampled_loss_dynamics_row)
    exec(compile(transformed_main(),__file__,'exec'),ns);ns['main']()
if __name__=='__main__':main()
