"""Additive source composition: original11k training, all-epoch retention/fixed40."""
from .equal12_objective_source_20261125 import transformed_main as parent

def transformed_main():
    s=parent()
    changes=[
      ('val_labels=models.labels(val.sentences) if full else None','val_labels=models.labels(val.sentences) if full else None\n    prepare_training(models,train,m,out,identity)'),
      ("if state['epoch']>=10 and state['epoch']%2==0 or state['epoch']==60:",'if True:'),
      ('COMPLETED_FIXED60','COMPLETED_FIXED40'),
      ("passed=gradients and (phase=='smoke' or all(","passed=gradients and legacy_gate_pass(after,m) and (phase=='smoke' or all(")]
    for before,after in changes:
        if s.count(before)!=1:raise ValueError('Frozen11k site changed: '+before)
        s=s.replace(before,after)
    compile(s,'<qwen11k-equal12-fixed40>','exec');return s
